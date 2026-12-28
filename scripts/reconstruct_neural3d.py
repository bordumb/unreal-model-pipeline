"""True Neural 3D Face Reconstruction (MICA + FLAME 2020 -> MetaHuman topology wrapper).

Uses a clean TWO-STAGE RESIDUAL architecture so dense 3D neural bone structure NEVER conflicts
with sparse 2D contour or side-profile constraints (preventing ridges or cheek hollows):

  Stage 1 — MICA 3D Scan-Trained Bone Structure:
    Weighted Umeyama 3D Procrustes + rigid ICP aligns MICA's metric 3D FLAME 2020 face
    (1,787 masked face+forehead vertices) onto MetaHuman's eye sockets & nasal root.
    Cavity-safe normal-dominant surface projection + heavily regularized 3D TPS (smoothing=1.8)
    transfers true 3D cheekbone arch, orbital rim, temple curvature, nasal bridge/wings, and
    jaw volume smoothly onto MetaHuman's 24,049 head vertices while locking neck/ears/cranium.

  Stage 2 — High-Precision Multi-View Residual Polish (on top of Stage 1):
    Computes ONLY the residual deltas from Stage 1 to:
      - Unreal neural tracked eyelids & lips (front aperture precision)
      - Explicit front nostril/subnasale anchors
      - Front chin bottom & bilateral lower jaw silhouette
      - Real side-profile sagittal curve with WIDE lateral brow/forehead Gaussian support
        (moves the entire forehead/brow bone as one smooth anatomical curve — zero midline ridges!)

Writes out/<char>/target_head.obj, out/<char>/target_head_verts.json (keyed by exact 2D UV),
and out/<char>/reconstruct_debug.json.
"""
import json, pathlib
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import camera_math as cm
from reconstruct_head import laplacian_smooth_selective, write_part0_obj


CANONICAL_LMK_PAIRS = [
    (22, 263, 2.5),  # subject Left eye outer
    (18,  33, 2.5),  # subject Right eye outer
    (33, 362, 2.5),  # subject Left eye inner
    (19, 133, 2.5),  # subject Right eye inner
    (59, 168, 2.0),  # nasion / nasal root
    (64,   4, 1.0),  # nose tip
    (48, 291, 1.0),  # subject Left mouth corner
    (32,  61, 1.0),  # subject Right mouth corner
]


def umeyama_similarity(src, dst, weights=None, scale_bounds=(0.93, 1.07)):
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    w = np.ones(len(src), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)

    mu_s = np.sum(src * w[:, None], axis=0)
    mu_d = np.sum(dst * w[:, None], axis=0)
    xc = src - mu_s
    yc = dst - mu_d

    cov = (yc * w[:, None]).T @ xc
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.sum(w * np.sum(xc ** 2, axis=1)))
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-9))
    s = float(np.clip(s, scale_bounds[0], scale_bounds[1]))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def build_dense_flame_surface(verts_aligned, faces, face_mask_idx):
    mask_set = set(int(i) for i in face_mask_idx)
    v_normals = cm.compute_vertex_normals(verts_aligned, faces)
    face_tris = np.asarray(
        [tri for tri in faces if int(tri[0]) in mask_set and int(tri[1]) in mask_set and int(tri[2]) in mask_set],
        dtype=np.int32,
    )
    pts_list = [verts_aligned[face_mask_idx]]
    nrm_list = [v_normals[face_mask_idx]]
    if len(face_tris):
        v0, v1, v2 = verts_aligned[face_tris[:, 0]], verts_aligned[face_tris[:, 1]], verts_aligned[face_tris[:, 2]]
        n0, n1, n2 = v_normals[face_tris[:, 0]], v_normals[face_tris[:, 1]], v_normals[face_tris[:, 2]]
        cn = n0 + n1 + n2
        cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-8)
        pts_list.append((v0 + v1 + v2) / 3.0)
        nrm_list.append(cn)
        for a, b, na, nb in ((v0, v1, n0, n1), (v1, v2, n1, n2), (v2, v0, n2, n0)):
            en = na + nb
            en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-8)
            pts_list.append(0.5 * (a + b))
            nrm_list.append(en)
    return np.vstack(pts_list), np.vstack(nrm_list)


def _cluster_controls(pts, deltas, radius_cm=0.25):
    pts = np.asarray(pts, dtype=np.float64)
    deltas = np.asarray(deltas, dtype=np.float64)
    uniq_p, uniq_d = [], []
    used = np.zeros(len(pts), dtype=bool)
    ct = cKDTree(pts)
    for i in range(len(pts)):
        if used[i]:
            continue
        grp = ct.query_ball_point(pts[i], radius_cm)
        used[grp] = True
        uniq_p.append(pts[grp].mean(axis=0))
        uniq_d.append(deltas[grp].mean(axis=0))
    return np.asarray(uniq_p, dtype=np.float64), np.asarray(uniq_d, dtype=np.float64)


def _zero_anchors(verts, top_z_cm, chin_z_approx, max_n=200):
    anchor_mask = (
        (verts[:, 2] < chin_z_approx - 2.2)
        | (verts[:, 1] < -1.0)
        | (verts[:, 2] > top_z_cm - 1.2)
        | ((np.abs(verts[:, 0]) > 7.2) & (verts[:, 1] < 3.5))
    )
    anchor_ids = np.where(anchor_mask)[0]
    step = max(1, len(anchor_ids) // max_n)
    pts = verts[anchor_ids[::step]]
    return pts, np.zeros_like(pts)


def reconstruct_from_mica(
    mica_npz_path,
    head_obj_path,
    points_json_path,
    out_obj_path,
    debug_json_path=None,
    ref_albedo_path=None,
    side_spec=None,
    tracked_json_path=None,
    ren_front_path=None,
    nose_anchors=True,
    symmetrize=True,
    feedback_report_path=None,
    lm106_json_path=None,
):
    feedback = {}
    if feedback_report_path and pathlib.Path(feedback_report_path).exists():
        try:
            feedback = json.loads(pathlib.Path(feedback_report_path).read_text())
        except Exception:
            feedback = {}

    # Feedback-weighted gains (when Pass 1 audit still had residual FAILs, amplify only failing zones
    # to overcome Unreal ImportFromTemplate PCA manifold damping!)
    chin_fb_err = abs(float(feedback.get("silhouette", {}).get("chin_y_err_mm", 0.0)))
    chin_gain = 1.48 if chin_fb_err > 1.8 else 1.24
    slice_fb = feedback.get("silhouette", {}).get("slices", {})
    side_fb = feedback.get("side_profile", {}).get("zones", {})
    is_pass2 = bool(feedback)

    mica = np.load(mica_npz_path, allow_pickle=True)
    backend_name = str(mica["backend"].item()) if "backend" in mica else "mica_flame2020"
    fl_verts = mica["verts_cm"].astype(np.float64)
    fl_faces = mica["faces"].astype(np.int32)
    fl_mask = mica["face_mask_idx"].astype(np.int32)
    # Unified Neural 3D Port: accept either pre-mapped `canon_lmk_cm` (8 canonical anchors, e.g. 3DDFA-V3)
    # OR FLAME MediaPipe embedding (`mediapipe_lmk_cm` + `landmark_indices`, e.g. MICA).
    has_canon_lmk = "canon_lmk_cm" in mica
    if has_canon_lmk:
        canon_src_lmk = mica["canon_lmk_cm"].astype(np.float64)
        fl_mp_lmk, mp_map = None, {}
    else:
        canon_src_lmk = None
        fl_mp_lmk = mica["mediapipe_lmk_cm"].astype(np.float64)
        fl_mp_idx = mica["landmark_indices"].astype(np.int32)
        mp_map = {int(m): i for i, m in enumerate(fl_mp_idx)}

    verts_raw, uvs, tris_v_raw, tris_vt, top_z_cm = cm.load_head_part0(head_obj_path)
    verts0, tris_v_welded, old_to_new = cm.weld_vertices(verts_raw, tris_v_raw)
    normals0 = cm.compute_vertex_normals(verts0, tris_v_welded)
    mh_pts = np.asarray(json.loads(pathlib.Path(points_json_path).read_text()), dtype=np.float64)

    eye_l_c = 0.5 * (mh_pts[22] + mh_pts[33])
    eye_r_c = 0.5 * (mh_pts[18] + mh_pts[19])
    mouth_c = 0.5 * (mh_pts[48] + mh_pts[32])
    chin_z_approx = float(mh_pts[8, 2]) if len(mh_pts) > 8 else float(top_z_cm - 22.0)

    env_z = np.clip((verts0[:, 2] - (chin_z_approx - 2.2)) / 2.6, 0.0, 1.0)
    env_y = np.clip((verts0[:, 1] - (-1.0)) / 3.5, 0.0, 1.0)
    envelope = (env_z * env_y)[:, None]

    # ==================================================================
    # STAGE 1: MICA Metric 3D Bone-Structure Transfer (Pass 1 only!)
    #   On Pass 2 (feedback-weighted residual refinement), verts0 is ALREADY
    #   conformed with MICA's 3D bone structure, so skip re-applying Stage 1!
    # ==================================================================
    if is_pass2:
        verts_s1 = verts0.copy()
        s = 1.0
        mica_pts = np.zeros((0, 3))
    else:
        src_l, dst_l, w_l = [], [], []
        if has_canon_lmk:
            for ci, (mh_i, _, w) in enumerate(CANONICAL_LMK_PAIRS):
                if mh_i < len(mh_pts) and ci < len(canon_src_lmk):
                    src_l.append(canon_src_lmk[ci])
                    dst_l.append(mh_pts[mh_i])
                    w_l.append(w)
        else:
            for mh_i, mp_i, w in CANONICAL_LMK_PAIRS:
                if mh_i < len(mh_pts) and mp_i in mp_map:
                    src_l.append(fl_mp_lmk[mp_map[mp_i]])
                    dst_l.append(mh_pts[mh_i])
                    w_l.append(w)
        s, R, t = umeyama_similarity(src_l, dst_l, weights=w_l, scale_bounds=(0.90, 1.12))
        fl_aligned = s * (fl_verts @ R.T) + t

        # Rigid ICP polish on rigid upper/mid-face core (subsample dense BFM masks for speed)
        fl_face_pts = fl_aligned[fl_mask]
        icp_step = max(1, len(fl_face_pts) // 2500)
        fl_icp_pts = fl_face_pts[::icp_step]
        mh_front_idx = np.where((normals0[:, 1] > 0.25) & (verts0[:, 1] > 2.5) & (verts0[:, 2] > top_z_cm - 25.0))[0]
        mh_tree = cKDTree(verts0[mh_front_idx])
        eye_z = 0.5 * (mh_pts[22, 2] + mh_pts[18, 2])
        for _ in range(3):
            dists, nn = mh_tree.query(fl_icp_pts)
            inliers = (dists < 1.2) & (fl_icp_pts[:, 2] > eye_z - 5.5)
            if np.sum(inliers) < 100:
                break
            _, R_icp, t_icp = umeyama_similarity(fl_icp_pts[inliers], verts0[mh_front_idx[nn[inliers]]], scale_bounds=(1.0, 1.0))
            fl_aligned = (fl_aligned @ R_icp.T) + t_icp
            fl_face_pts = fl_aligned[fl_mask]
            fl_icp_pts = fl_face_pts[::icp_step]

        fl_surf_pts, fl_surf_nrm = build_dense_flame_surface(fl_aligned, fl_faces, fl_mask)
        fl_tree = cKDTree(fl_surf_pts)

        mh_cand = np.where(
            (normals0[:, 1] > 0.15)
            & (verts0[:, 1] > 2.2)
            & (verts0[:, 2] > chin_z_approx - 0.8)
            & (verts0[:, 2] < top_z_cm - 3.2)
            & (np.abs(verts0[:, 0]) < 7.2)
        )[0]
        dists, nn = fl_tree.query(verts0[mh_cand])
        matched_pts = fl_surf_pts[nn]
        matched_nrm = fl_surf_nrm[nn]
        nrm_dot = np.sum(normals0[mh_cand] * matched_nrm, axis=1)

        fl_y_min = float(np.percentile(fl_face_pts[:, 1], 5))
        fl_z_min = float(np.percentile(fl_face_pts[:, 2], 2))
        fl_z_max = float(np.percentile(fl_face_pts[:, 2], 98))

        raw_m_pts, raw_m_del = [], []
        for k, vid in enumerate(mh_cand):
            p = verts0[vid]
            if dists[k] > 1.25 or nrm_dot[k] < 0.60:
                continue
            if p[1] < fl_y_min + 0.4 or p[2] < fl_z_min + 0.3 or p[2] > fl_z_max - 0.4:
                continue
            if (np.linalg.norm(p[[0, 2]] - eye_l_c[[0, 2]]) < 1.65) or (np.linalg.norm(p[[0, 2]] - eye_r_c[[0, 2]]) < 1.65):
                continue
            if abs(p[2] - mouth_c[2]) < 0.60 and abs(p[0] - mouth_c[0]) < 2.5:
                continue
            diff = matched_pts[k] - p
            n_dir = normals0[vid]
            delta = (float(np.dot(diff, n_dir)) * n_dir) * 0.75
            delta = np.clip(delta, -0.75, 0.75)
            raw_m_pts.append(p)
            raw_m_del.append(delta)

        mica_pts, mica_del = _cluster_controls(raw_m_pts, raw_m_del, radius_cm=0.80)
        if symmetrize and len(mica_pts) > 10:
            mir = mica_pts.copy()
            mir[:, 0] *= -1.0
            md, mnn = cKDTree(mica_pts).query(mir)
            sym_d = mica_del.copy()
            for i in range(len(mica_pts)):
                if md[i] < 0.9:
                    mir_d = mica_del[mnn[i]].copy()
                    mir_d[0] *= -1.0
                    sym_d[i] = 0.85 * 0.5 * (mica_del[i] + mir_d) + 0.15 * mica_del[i]
            mica_del = sym_d

        anc_pts, anc_del = _zero_anchors(verts0, top_z_cm, chin_z_approx, max_n=200)
        s1_pts, s1_del = _cluster_controls(np.vstack([mica_pts, anc_pts]), np.vstack([mica_del, anc_del]), radius_cm=0.35)
        rbf_s1 = RBFInterpolator(s1_pts, s1_del, kernel="thin_plate_spline", smoothing=1.8)
        disp_s1 = np.clip(rbf_s1(verts0) * envelope, -0.85, 0.85)
        verts_s1 = verts0 + disp_s1
        verts_s1 = laplacian_smooth_selective(verts_s1, tris_v_welded, np.clip(0.35 * envelope[:, 0], 0.0, 0.35), iterations=2, lam=0.25)

    # ==================================================================
    # STAGE 2: High-Precision Multi-View Residual Polish on top of Stage 1
    #   (Zero conflict with Stage 1! Wide lateral brow/forehead support!)
    # ==================================================================
    normals1 = cm.compute_vertex_normals(verts_s1, tris_v_welded)
    front_mask = (normals1[:, 1] > 0.15) & (verts_s1[:, 1] > 0.0) & (verts_s1[:, 2] > top_z_cm - 28.0)
    front_idx = np.where(front_mask)[0]

    s2_pts, s2_del = [], []
    chin_dz_cm = 0.0
    stats = {
        "reconstructor": f"{backend_name}_two_stage",
        "mica_images": list(mica["used_images"].tolist()) if "used_images" in mica else [],
        "procrustes_scale": round(s, 4),
        "mica_surface_controls": int(len(mica_pts)),
        "stage1_mica_mean_mm": round(float(np.linalg.norm(verts_s1 - verts0, axis=1)[front_mask].mean() * 10.0), 2),
    }

    if tracked_json_path and pathlib.Path(tracked_json_path).exists() and ref_albedo_path and pathlib.Path(ref_albedo_path).exists():
        tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
        ref_curves = tracked["ref"]["curves"]
        ren_curves = tracked["render"]["curves"]
        ren_w, ren_h = tracked["render"]["width"], tracked["render"]["height"]
        if ren_front_path is None:
            ren_front_path = tracked["render"]["path"]

        # Note: ren_curves were tracked on baseline verts0, so compute total target from verts0,
        # then take RESIDUAL (target - verts_s1) so Stage 1 & Stage 2 compose cleanly without double-shifting!
        uv_px0, depth_m0 = cm.project_unreal_to_hs0(verts0, top_z_cm, ren_w, ren_h)
        front_tree0 = cKDTree(uv_px0[front_idx])

        paired_curves = [
            ("crv_eyelid_upper_l", "crv_eyelid_upper_r", 1.00),
            ("crv_eyelid_lower_l", "crv_eyelid_lower_r", 1.00),
            ("crv_lip_upper_outer_l", "crv_lip_upper_outer_r", 0.90),
            ("crv_lip_lower_outer_l", "crv_lip_lower_outer_r", 0.90),
            ("crv_lip_upper_inner_l", "crv_lip_upper_inner_r", 0.75),
            ("crv_lip_lower_inner_l", "crv_lip_lower_inner_r", 0.75),
            ("crv_lip_philtrum_l", "crv_lip_philtrum_r", 0.55),
        ]
        for kl, kr, w_c in paired_curves:
            if kl not in ref_curves or kr not in ref_curves or kl not in ren_curves or kr not in ren_curves:
                continue
            side_data = {}
            for k in (kl, kr):
                p_ref = np.asarray(ref_curves[k], dtype=np.float64)
                p_ren = np.asarray(ren_curves[k], dtype=np.float64)
                n_samp = 9
                s_ref = np.column_stack([np.interp(np.linspace(0, len(p_ref) - 1, n_samp), np.arange(len(p_ref)), p_ref[:, 0]),
                                         np.interp(np.linspace(0, len(p_ref) - 1, n_samp), np.arange(len(p_ref)), p_ref[:, 1])])
                s_ren = np.column_stack([np.interp(np.linspace(0, len(p_ren) - 1, n_samp), np.arange(len(p_ren)), p_ren[:, 0]),
                                         np.interp(np.linspace(0, len(p_ren) - 1, n_samp), np.arange(len(p_ren)), p_ren[:, 1])])
                if abs(s_ren[0, 0] - ren_w * 0.5) > abs(s_ren[-1, 0] - ren_w * 0.5):
                    s_ren, s_ref = s_ren[::-1], s_ref[::-1]
                s_ref_in_ren = cm.map_ref_to_render_pixels(s_ref, ref_curves, ren_curves)
                _, nn_c = front_tree0.query(s_ren)
                v_ids = front_idx[nn_c]
                du = (s_ref_in_ren[:, 0] - s_ren[:, 0]) * w_c
                dv = (s_ref_in_ren[:, 1] - s_ren[:, 1]) * w_c
                d_total = np.clip(cm.hs0_pixel_delta_to_unreal_cm(du, dv, depth_m0[v_ids], top_z_cm, ren_w, ren_h), -1.0, 1.0)
                # Residual in X and Z relative to Stage 1 position (leave Stage 1's 3D Y depth untouched!)
                d_res = (verts0[v_ids] + d_total) - verts_s1[v_ids]
                d_res[:, 1] = 0.0
                side_data[k] = (v_ids, d_res)
            v_l, d_l = side_data[kl]
            v_r, d_r = side_data[kr]
            if symmetrize:
                sym_dx = 0.5 * (d_l[:, 0] - d_r[:, 0])
                sym_dz = 0.5 * (d_l[:, 2] + d_r[:, 2])
                d_l[:, 0] = 0.85 * sym_dx + 0.15 * d_l[:, 0]
                d_r[:, 0] = -0.85 * sym_dx + 0.15 * d_r[:, 0]
                d_l[:, 2] = 0.85 * sym_dz + 0.15 * d_l[:, 2]
                d_r[:, 2] = 0.85 * sym_dz + 0.15 * d_r[:, 2]
            for vid, dc in zip(v_l, d_l):
                s2_pts.append(verts_s1[vid]); s2_del.append(dc)
            for vid, dc in zip(v_r, d_r):
                s2_pts.append(verts_s1[vid]); s2_del.append(dc)

        ref_clean_rgb, _ = cm.clean_albedo_reference(ref_albedo_path)
        ref_sil = cm.extract_front_face_silhouette(ref_clean_rgb, ref_curves)
        ren_el, ren_er = cm.eye_centers_from_curves(ren_curves)
        ren_sim = cm.similarity_from_eyes(ren_el, ren_er, target_ipd=63.0)

        # Deterministic 106-point Neural Anatomical Landmarks (InsightFace 2d106det — lighting-invariant!):
        # Locks the ENTIRE 15-pt nose (bridge, tip, alar wings, subnasale), 33-pt face/cheek/jawline
        # (strictly on the face — never touches ears!), and eyebrow height/arch cleanly for every face!
        used_lm106 = False
        if lm106_json_path and pathlib.Path(lm106_json_path).exists():
            lm106 = json.loads(pathlib.Path(lm106_json_path).read_text())
            ref_lm = np.asarray(lm106["ref"]["lm106"], dtype=np.float64)
            ren_lm = np.asarray(lm106["render"]["lm106"], dtype=np.float64)
            ref_lm_in_ren = cm.map_ref_to_render_pixels(ref_lm, ref_curves, ren_curves)

            from landmarks_106 import (
                LEFT_RIGHT_BROW_PAIRS,
                LEFT_RIGHT_JAW_PAIRS,
                LEFT_RIGHT_NOSE_PAIRS,
                NOSE_MIDLINE,
            )

            # 1. Nose midline (nasion, upper/mid bridge, tip, subnasale) — catches upturned/short noses!
            nose_tip_dz_mm = 0.0
            for idx in NOSE_MIDLINE:
                _, nn_i = front_tree0.query(ren_lm[idx])
                vid = front_idx[nn_i]
                du = float(ref_lm_in_ren[idx, 0] - ren_lm[idx, 0]) * 0.85
                dv = float(ref_lm_in_ren[idx, 1] - ren_lm[idx, 1]) * 0.95
                d_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(np.array([du]), np.array([dv]), np.array([depth_m0[vid]]), top_z_cm, ren_w, ren_h)[0], -0.85, 0.85)
                if idx == 86:
                    nose_tip_dz_mm = round(float(d_tot[2] * 10.0), 2)
                d_res = (verts0[vid] + d_tot) - verts_s1[vid]
                d_res[1] = 0.0
                if symmetrize:
                    d_res[0] *= 0.25  # keep midline straight
                s2_pts.append(verts_s1[vid]); s2_del.append(d_res)
            stats["lm106_nose_tip_dz_mm"] = nose_tip_dz_mm

            # 2. Bilateral nose walls, alar wings & nostril bases (symmetrized X & Z)
            for il, ir in LEFT_RIGHT_NOSE_PAIRS:
                _, nn_l = front_tree0.query(ren_lm[il])
                _, nn_r = front_tree0.query(ren_lm[ir])
                vl, vr = front_idx[nn_l], front_idx[nn_r]
                dl_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[il, 0] - ren_lm[il, 0]) * 0.90]),
                    np.array([(ref_lm_in_ren[il, 1] - ren_lm[il, 1]) * 0.90]),
                    np.array([depth_m0[vl]]), top_z_cm, ren_w, ren_h,
                )[0], -0.75, 0.75)
                dr_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[ir, 0] - ren_lm[ir, 0]) * 0.90]),
                    np.array([(ref_lm_in_ren[ir, 1] - ren_lm[ir, 1]) * 0.90]),
                    np.array([depth_m0[vr]]), top_z_cm, ren_w, ren_h,
                )[0], -0.75, 0.75)
                dl = (verts0[vl] + dl_tot) - verts_s1[vl]
                dr = (verts0[vr] + dr_tot) - verts_s1[vr]
                dl[1] = 0.0; dr[1] = 0.0
                if symmetrize:
                    sx = 0.5 * (dl[0] - dr[0])
                    sz = 0.5 * (dl[2] + dr[2])
                    dl[0], dr[0] = 0.85 * sx + 0.15 * dl[0], -0.85 * sx + 0.15 * dr[0]
                    dl[2], dr[2] = 0.85 * sz + 0.15 * dl[2], 0.85 * sz + 0.15 * dr[2]
                s2_pts.append(verts_s1[vl]); s2_del.append(dl)
                s2_pts.append(verts_s1[vr]); s2_del.append(dr)

            # 3. Bilateral 32-pt cheek/jaw/chin face contour (ZERO ears! Fixes broad/puffy jaws cleanly!)
            jaw_face_mask = (verts0[:, 1] > 1.8) & (verts0[:, 2] > top_z_cm - 26.0)
            jf_idx = np.where(jaw_face_mask)[0]
            jf_tree0 = cKDTree(uv_px0[jf_idx])
            jaw_dx_list = []
            for il, ir in LEFT_RIGHT_JAW_PAIRS:
                _, nn_l = jf_tree0.query(ren_lm[il])
                _, nn_r = jf_tree0.query(ren_lm[ir])
                vl, vr = jf_idx[nn_l], jf_idx[nn_r]
                # Slightly stronger weight on cheek/jaw (1.05x) to overcome MetaHuman PCA mean-reversion!
                dl_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[il, 0] - ren_lm[il, 0]) * 1.05]),
                    np.array([(ref_lm_in_ren[il, 1] - ren_lm[il, 1]) * 0.90]),
                    np.array([depth_m0[vl]]), top_z_cm, ren_w, ren_h,
                )[0], -0.95, 0.95)
                dr_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[ir, 0] - ren_lm[ir, 0]) * 1.05]),
                    np.array([(ref_lm_in_ren[ir, 1] - ren_lm[ir, 1]) * 0.90]),
                    np.array([depth_m0[vr]]), top_z_cm, ren_w, ren_h,
                )[0], -0.95, 0.95)
                dl = (verts0[vl] + dl_tot) - verts_s1[vl]
                dr = (verts0[vr] + dr_tot) - verts_s1[vr]
                dl[1] = 0.0; dr[1] = 0.0
                if symmetrize:
                    sx = 0.5 * (dl[0] - dr[0])
                    sz = 0.5 * (dl[2] + dr[2])
                    dl[0], dr[0] = 0.88 * sx + 0.12 * dl[0], -0.88 * sx + 0.12 * dr[0]
                    dl[2], dr[2] = 0.88 * sz + 0.12 * dl[2], 0.88 * sz + 0.12 * dr[2]
                jaw_dx_list.append(abs(float(dl[0] * 10.0)))
                s2_pts.append(verts_s1[vl]); s2_del.append(dl)
                s2_pts.append(verts_s1[vr]); s2_del.append(dr)
            stats["lm106_jaw_mean_dx_mm"] = round(float(np.mean(jaw_dx_list)), 2) if jaw_dx_list else 0.0

            # 4. Bilateral eyebrow lower & upper arch (moves brow bone smoothly to match reference!)
            for il, ir in LEFT_RIGHT_BROW_PAIRS[:5]:  # lower brow ridge directly above eye socket
                _, nn_l = front_tree0.query(ren_lm[il])
                _, nn_r = front_tree0.query(ren_lm[ir])
                vl, vr = front_idx[nn_l], front_idx[nn_r]
                dl_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[il, 0] - ren_lm[il, 0]) * 0.50]),
                    np.array([(ref_lm_in_ren[il, 1] - ren_lm[il, 1]) * 0.70]),
                    np.array([depth_m0[vl]]), top_z_cm, ren_w, ren_h,
                )[0], -0.55, 0.55)
                dr_tot = np.clip(cm.hs0_pixel_delta_to_unreal_cm(
                    np.array([(ref_lm_in_ren[ir, 0] - ren_lm[ir, 0]) * 0.50]),
                    np.array([(ref_lm_in_ren[ir, 1] - ren_lm[ir, 1]) * 0.70]),
                    np.array([depth_m0[vr]]), top_z_cm, ren_w, ren_h,
                )[0], -0.55, 0.55)
                dl = (verts0[vl] + dl_tot) - verts_s1[vl]
                dr = (verts0[vr] + dr_tot) - verts_s1[vr]
                dl[1] = 0.0; dr[1] = 0.0
                if symmetrize:
                    sx = 0.5 * (dl[0] - dr[0])
                    sz = 0.5 * (dl[2] + dr[2])
                    dl[0], dr[0] = 0.85 * sx + 0.15 * dl[0], -0.85 * sx + 0.15 * dr[0]
                    dl[2], dr[2] = 0.85 * sz + 0.15 * dl[2], 0.85 * sz + 0.15 * dr[2]
                s2_pts.append(verts_s1[vl]); s2_del.append(dl)
                s2_pts.append(verts_s1[vr]); s2_del.append(dr)
            used_lm106 = True

        elif nose_anchors and ren_front_path and pathlib.Path(ren_front_path).exists():
            ren_rgb = np.asarray(Image.open(ren_front_path).convert("RGB"))
            nos_ref = cm.detect_nostril_centers(ref_clean_rgb, ref_curves)
            nos_ren = cm.detect_nostril_centers(ren_rgb, ren_curves)
            ref_nw = 0.5 * (abs(nos_ref["l"][0]) + abs(nos_ref["r"][0]))
            ren_nw = 0.5 * (abs(nos_ren["l"][0]) + abs(nos_ren["r"][0]))
            dnx_cm = float(np.clip((ref_nw - ren_nw) / 10.0, -0.45, 0.45))
            dnz_cm = float(np.clip(-(nos_ref["subnasale"][1] - nos_ren["subnasale"][1]) / 10.0, -0.50, 0.50))
            for canon_pt, dc in (
                (nos_ren["l"], np.array([-dnx_cm, 0.0, dnz_cm])),
                (nos_ren["r"], np.array([+dnx_cm, 0.0, dnz_cm])),
                (nos_ren["subnasale"], np.array([0.0, 0.0, dnz_cm])),
            ):
                px = ren_sim["from_canon"](canon_pt[None, :])[0]
                _, nn_n = front_tree0.query(px)
                vid = front_idx[nn_n]
                d_res = (verts0[vid] + dc) - verts_s1[vid]
                d_res[1] = 0.0
                s2_pts.append(verts_s1[vid]); s2_del.append(d_res)

        # On Pass 2 (feedback-weighted residual refinement), start directly from the already-conformed
        # verts0 so MICA Stage 1 doesn't re-pull Pass 1's conformed geometry back!
        # On Pass 1, compose Stage 1 (MICA 3D bone structure) + Stage 2 (multi-view residual polish).
        uv_px1, _ = cm.project_unreal_to_hs0(verts_s1, top_z_cm, ren_w, ren_h)
        face_no_ear = (verts_s1[:, 1] > 1.8) & (verts_s1[:, 2] > top_z_cm - 26.0)
        fne_idx = np.where(face_no_ear)[0]
        fne_c = ren_sim["to_canon"](uv_px1[fne_idx])
        mesh_mid_face = fne_idx[(np.abs(verts_s1[fne_idx, 0]) < 1.2) & (verts_s1[fne_idx, 1] > 7.2)]
        mesh_chin_idx = mesh_mid_face[np.argmin(verts_s1[mesh_mid_face, 2])]
        if used_lm106:
            # Exact neural chin bottom (2d106det landmark 0) — immune to bare-neck silhouette confusion!
            _, nn_c0 = jf_tree0.query(ren_lm[0])
            vc0 = jf_idx[nn_c0]
            dc0_tot = cm.hs0_pixel_delta_to_unreal_cm(
                np.array([0.0]),
                np.array([float(ref_lm_in_ren[0, 1] - ren_lm[0, 1])]),
                np.array([depth_m0[vc0]]),
                top_z_cm, ren_w, ren_h,
            )[0]
            raw_chin_dz = float((verts0[vc0, 2] + dc0_tot[2]) - verts_s1[vc0, 2])
        else:
            mesh_chin_c = ren_sim["to_canon"](uv_px1[mesh_chin_idx:mesh_chin_idx + 1])[0]
            raw_chin_dz = -(ref_sil["chin_y_mm"] - mesh_chin_c[1]) / 10.0
        chin_dz_cm = float(np.clip(raw_chin_dz * chin_gain, -1.15, 1.15))
        # Anchor a 5-point chin-bottom strip (|x| <= 1.2 cm) so the entire chin moves cleanly through PCA!
        chin_z_min = float(verts_s1[mesh_chin_idx, 2])
        chin_strip = fne_idx[(np.abs(verts_s1[fne_idx, 0]) <= 1.25) & (verts_s1[fne_idx, 1] > 6.8) & (verts_s1[fne_idx, 2] <= chin_z_min + 0.45)]
        if len(chin_strip) == 0:
            chin_strip = np.array([mesh_chin_idx])
        step_c = max(1, len(chin_strip) // 5)
        for cid in chin_strip[::step_c]:
            s2_pts.append(verts_s1[cid]); s2_del.append(np.array([0.0, 0.0, chin_dz_cm]))
        stats["chin_vertical_delta_mm"] = round(chin_dz_cm * 10.0, 2)

        # Background-silhouette width slices are ONLY a legacy fallback when 106-pt neural face
        # contour landmarks are unavailable. When `used_lm106` is True, the 32-pt neural cheek/jaw
        # contour already tracks the true face edge (strictly inside the ears & above the neck);
        # running background-silhouette slices on top pulls the pre-auricular cheeks outward toward
        # the outer ear edge (+10..12 mm!) and widens the lower chin toward the neck contour!
        if not used_lm106:
            chin_cut_mm = float(ref_sil.get("chin_y_mm", 95.0)) - 10.0
            for ym, xl_ref, xr_ref in zip(ref_sil["ys_mm"], ref_sil["left_mm"], ref_sil["right_mm"]):
                if ym < 58.0 or ym > chin_cut_mm:
                    continue
                band = np.where((np.abs(fne_c[:, 1] - ym) < 2.2) & (verts_s1[fne_idx, 1] > 2.2))[0]
                if len(band) < 6:
                    continue
                i_l, i_r = band[np.argmin(fne_c[band, 0])], band[np.argmax(fne_c[band, 0])]
                t_chin = np.clip((ym - 34.0) / max(ref_sil["chin_y_mm"] - 34.0, 20.0), 0.0, 1.0)
                dz_slice = chin_dz_cm * (t_chin ** 1.35)
                dxl = float(np.clip((xl_ref - float(fne_c[i_l, 0])) / 10.0, -0.9, 0.9))
                dxr = float(np.clip((xr_ref - float(fne_c[i_r, 0])) / 10.0, -0.9, 0.9))
                w_boost = 1.25 if any(abs(v.get("width_err_mm", 0.0)) > 2.5 for v in slice_fb.values()) else 0.95
                sym_dx = 0.5 * (dxr - dxl) * w_boost
                s2_pts.append(verts_s1[fne_idx[i_l]]); s2_del.append(np.array([-sym_dx, 0.0, dz_slice]))
                s2_pts.append(verts_s1[fne_idx[i_r]]); s2_del.append(np.array([+sym_dx, 0.0, dz_slice]))

    # Side-profile sagittal residual on top of Stage 1 — WITH WIDE LATERAL FOREHEAD/BROW/CHIN SUPPORT!
    if isinstance(side_spec, (str, pathlib.Path)):
        side_path, side_crop, side_facing = pathlib.Path(side_spec), (0.64, 1.0), "right"
    elif side_spec and side_spec[0]:
        side_path, side_crop, side_facing = pathlib.Path(side_spec[0]), side_spec[1], side_spec[2]
    else:
        side_path, side_crop, side_facing = None, None, None

    if side_path and side_path.exists():
        side_prof = cm.extract_side_profile_from_image(side_path, crop_x_frac=side_crop, facing=side_facing)
        mesh_prof = cm.extract_mesh_midline_profile(verts_s1)
        clay_y_cm, clay_z_cm, pitch_deg = cm.align_side_profile_to_mesh(
            side_prof, mesh_prof, target_chin_z_cm=mesh_prof["chin_z_cm"] + chin_dz_cm
        )
        stats["side_profile_source"] = str(side_path.name)
        stats["side_profile_pitch_align_deg"] = round(pitch_deg, 2)
        order = np.argsort(clay_z_cm)
        cz_s, cy_s = clay_z_cm[order], clay_y_cm[order]
        # Cap upper forehead profile sampling at nasion + 2.8 cm (strictly below bangs/hairline)
        # and clamp any forward hair protrusion above the brow ridge (nasion + 1.4 cm): real human
        # forehead bone slopes gently backward toward the crown and never juts forward past the brow!
        brow_band = (cz_s >= mesh_prof["nasion_z_cm"] + 0.6) & (cz_s <= mesh_prof["nasion_z_cm"] + 1.6)
        brow_y_cap = float(np.max(cy_s[brow_band])) + 0.15 if np.any(brow_band) else float(mesh_prof["nasion_y_cm"] + 0.55)
        sample_zs = np.unique(np.concatenate([
            np.linspace(mesh_prof["chin_z_cm"] - 0.2, mesh_prof["nasion_z_cm"] - 0.2, 16),
            np.linspace(mesh_prof["nasion_z_cm"] - 0.2, mesh_prof["nasion_z_cm"] + 2.8, 10),
        ]))
        mid_cand = np.where((np.abs(verts_s1[:, 0]) < 0.45) & (verts_s1[:, 1] > 4.0))[0]
        raw_dys, valid_pairs = [], []
        for zq in sample_zs:
            y_t = float(np.interp(zq, cz_s, cy_s))
            if zq > mesh_prof["nasion_z_cm"] + 1.4 and y_t > brow_y_cap:
                y_t = brow_y_cap
            band = mid_cand[np.abs(verts_s1[mid_cand, 2] - zq) < 0.35]
            if len(band) == 0:
                continue
            vid = band[np.argmax(verts_s1[band, 1])]
            raw_dys.append(float(np.clip(y_t - verts_s1[vid, 1], -0.80, 0.80)))
            valid_pairs.append((zq, vid))
        if raw_dys:
            sm_dys = gaussian_filter1d(np.asarray(raw_dys, dtype=np.float64), sigma=1.0)
            for (zq, vid), dy_cm in zip(valid_pairs, sm_dys):
                rel_z = zq - mesh_prof["nasion_z_cm"]
                # Zone-specific feedback gain when Pass 1 side-profile zones still lagged (>1.6 mm RMS)
                z_gain = 1.18
                if rel_z >= 1.4 and side_fb.get("forehead", {}).get("rms_mm", 0.0) > 1.8:
                    z_gain = 1.38
                elif 0.2 <= rel_z < 1.4 and side_fb.get("brow_glabella", {}).get("rms_mm", 0.0) > 1.6:
                    z_gain = 1.42
                elif -4.4 < rel_z <= -1.6 and side_fb.get("nose_tip", {}).get("rms_mm", 0.0) > 1.6:
                    z_gain = 1.50
                elif -6.2 <= rel_z <= -4.4 and side_fb.get("upper_lip", {}).get("rms_mm", 0.0) > 1.8:
                    z_gain = 1.44
                elif -7.6 <= rel_z < -6.2 and side_fb.get("lower_lip", {}).get("rms_mm", 0.0) > 1.8:
                    z_gain = 1.44
                elif rel_z < -7.6 and side_fb.get("chin", {}).get("rms_mm", 0.0) > 1.8:
                    z_gain = 1.40
                dy_adj = float(np.clip(dy_cm * z_gain, -0.95, 0.95))
                s2_pts.append(verts_s1[vid])
                s2_del.append(np.array([0.0, dy_adj, 0.0]))
                # Wide lateral Gaussian support across forehead, brow ridge, nose tip, lips, and chin
                # so every anatomical feature moves smoothly as a cohesive 3D unit through MetaHuman PCA!
                if rel_z >= 0.2:
                    lat_xs = ((-3.4, 0.55), (-1.7, 0.88), (1.7, 0.88), (3.4, 0.55))
                elif -4.4 < rel_z <= -2.0:  # nose tip & alar projection support
                    lat_xs = ((-0.65, 0.82), (0.65, 0.82), (-1.25, 0.48), (1.25, 0.48))
                elif rel_z <= -4.4:  # upper lip, lower lip & chin forward depth
                    lat_xs = ((-1.8, 0.78), (1.8, 0.78))
                else:
                    lat_xs = ()
                for sx, w_lat in lat_xs:
                    lat = np.where((np.abs(verts_s1[:, 0] - sx) < 0.55) & (np.abs(verts_s1[:, 2] - zq) < 0.45) & (verts_s1[:, 1] > 4.5))[0]
                    if len(lat):
                        lvid = lat[np.argmax(verts_s1[lat, 1])]
                        s2_pts.append(verts_s1[lvid])
                        s2_del.append(np.array([0.0, float(dy_adj * w_lat), 0.0]))

    anc2_pts, anc2_del = _zero_anchors(verts_s1, top_z_cm, chin_z_approx, max_n=200)
    if s2_pts:
        all_s2_pts = np.vstack([np.asarray(s2_pts, dtype=np.float64), anc2_pts])
        all_s2_del = np.vstack([np.asarray(s2_del, dtype=np.float64), anc2_del])
        u2_pts, u2_del = _cluster_controls(all_s2_pts, all_s2_del, radius_cm=0.22)
        s2_smooth = 0.48 if is_pass2 else 0.65
        rbf_s2 = RBFInterpolator(u2_pts, u2_del, kernel="thin_plate_spline", smoothing=s2_smooth)
        disp_s2 = np.clip(rbf_s2(verts_s1) * envelope, -1.10, 1.10)
        deformed = verts_s1 + disp_s2
    else:
        u2_pts = anc2_pts
        deformed = verts_s1.copy()

    # Final selective Taubin smoothing keeping forehead, cheeks, and jaw 100% organic
    deformed = laplacian_smooth_selective(deformed, tris_v_welded, np.clip(0.32 * envelope[:, 0], 0.0, 0.32), iterations=2, lam=0.25)

    deformed_raw = deformed[old_to_new]
    write_part0_obj(out_obj_path, deformed_raw, uvs, tris_v_raw, tris_vt)
    per_v_uv = np.zeros((len(deformed_raw), 2), dtype=np.float64)
    for tri_v, tri_vt in zip(tris_v_raw, tris_vt):
        for a, b in zip(tri_v, tri_vt):
            per_v_uv[a] = uvs[b]
    verts_json_path = pathlib.Path(out_obj_path).with_name("target_head_verts.json")
    verts_json_path.write_text(json.dumps({
        "uv": [[round(float(u[0]), 6), round(float(u[1]), 6)] for u in per_v_uv],
        "target": [[round(float(c), 5) for c in row] for row in deformed_raw],
    }))

    disp_mm = np.linalg.norm(deformed - verts0, axis=1) * 10.0
    stats["num_unique_verts"] = int(len(verts0))
    stats["num_control_points"] = int(len(u2_pts))
    stats["mean_face_disp_mm"] = round(float(disp_mm[front_mask].mean()), 2)
    stats["max_face_disp_mm"] = round(float(disp_mm[front_mask].max()), 2)
    if debug_json_path:
        pathlib.Path(debug_json_path).write_text(json.dumps(stats, indent=2) + "\n")
    return stats
