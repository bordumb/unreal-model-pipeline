"""3D Head Surface Reconstruction for Unreal 5.8 MetaHuman conforming.

Deforms the character's baseline MetaHuman head mesh (part_0, 24,049 unique DNA vertices)
using regularized, bilaterally-symmetrized Thin-Plate Spline RBF interpolation driven by:
  1. Dense 2D facial contour curves tracked by UE 5.8's neural tracker (eyelids, lips, philtrum, nasolabial)
  2. Explicit front nose-base / nostril-center / subnasale anchors (preventing upturned nostrils or philtrum pinch!)
  3. Bilateral front lower-cheek & jawline silhouette + chin bottom height from reference/albedo_prop.*
  4. Pitch-aligned sagittal side-profile depth curve (preferring reference/side_profile.* over reference/matte_clay.*)
  5. Strict zero-displacement anchors across the entire neck, ears, and cranium so the neck stays 100% smooth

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


def write_part0_obj(out_path, verts, uvs, tris_v, tris_vt):
    with open(out_path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for vt in uvs:
            f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
        f.write("usemtl part_0\n")
        for tv, tvt in zip(tris_v, tris_vt):
            f.write(f"f {tv[0]+1}/{tvt[0]+1} {tv[1]+1}/{tvt[1]+1} {tv[2]+1}/{tvt[2]+1}\n")


def laplacian_smooth_selective(verts, tris_v, weights, iterations=2, lam=0.30):
    n = len(verts)
    adj = [set() for _ in range(n)]
    for a, b, c in tris_v:
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    v = verts.copy()
    for _ in range(iterations):
        for step_lam in (lam, -lam * 0.96):
            nxt = v.copy()
            for i in range(n):
                if weights[i] < 1e-3 or not adj[i]:
                    continue
                nb = list(adj[i])
                avg = v[nb].mean(axis=0)
                nxt[i] = v[i] + step_lam * weights[i] * (avg - v[i])
            v = nxt
    return v


def reconstruct(head_obj_path, ref_albedo_path, side_spec, tracked_json_path, out_obj_path, debug_json_path=None, ren_front_path=None, nose_anchors=True, symmetrize=True, feedback_report_path=None):
    """side_spec: tuple (side_img_path, crop_x_frac, facing) or a path to matte_clay.
    feedback_report_path: optional previous review_report JSON to auto-boost failing zone weights!
    """
    feedback = {}
    if feedback_report_path and pathlib.Path(feedback_report_path).exists():
        try:
            feedback = json.loads(pathlib.Path(feedback_report_path).read_text())
        except Exception:
            feedback = {}
    if isinstance(side_spec, (str, pathlib.Path)):
        side_path, side_crop, side_facing = pathlib.Path(side_spec), (0.64, 1.0), "right"
    elif side_spec and side_spec[0]:
        side_path, side_crop, side_facing = pathlib.Path(side_spec[0]), side_spec[1], side_spec[2]
    else:
        side_path, side_crop, side_facing = None, None, None

    verts_raw, uvs, tris_v_raw, tris_vt, top_z_cm = cm.load_head_part0(head_obj_path)
    verts, tris_v_welded, old_to_new = cm.weld_vertices(verts_raw, tris_v_raw)
    normals = cm.compute_vertex_normals(verts, tris_v_welded)

    tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
    ref_curves = tracked["ref"]["curves"]
    ren_curves = tracked["render"]["curves"]
    ren_w, ren_h = tracked["render"]["width"], tracked["render"]["height"]
    if ren_front_path is None:
        ren_front_path = tracked["render"]["path"]

    uv_px, depth_m = cm.project_unreal_to_hs0(verts, top_z_cm, ren_w, ren_h)
    front_mask = (normals[:, 1] > 0.15) & (verts[:, 1] > 0.0) & (verts[:, 2] > top_z_cm - 28.0)
    front_idx = np.where(front_mask)[0]
    front_tree = cKDTree(uv_px[front_idx])

    ctrl_pts = []
    ctrl_deltas = []
    stats = {}

    # ------------------------------------------------------------------
    # 1. Bilaterally-Symmetrized Dense Unreal Neural Contour Curves
    #    (Eyelids, Outer/Inner Lips, Philtrum, gentle Nasolabial)
    # ------------------------------------------------------------------
    paired_curves = [
        ("crv_eyelid_upper_l", "crv_eyelid_upper_r", 1.00),
        ("crv_eyelid_lower_l", "crv_eyelid_lower_r", 1.00),
        ("crv_lip_upper_outer_l", "crv_lip_upper_outer_r", 0.90),
        ("crv_lip_lower_outer_l", "crv_lip_lower_outer_r", 0.90),
        ("crv_lip_upper_inner_l", "crv_lip_upper_inner_r", 0.75),
        ("crv_lip_lower_inner_l", "crv_lip_lower_inner_r", 0.75),
        ("crv_lip_philtrum_l", "crv_lip_philtrum_r", 0.55),
        ("crv_nasolabial_l", "crv_nasolabial_r", 0.40),
    ]
    curve_err_mm = {}
    for kl, kr, w_c in paired_curves:
        if kl not in ref_curves or kr not in ref_curves or kl not in ren_curves or kr not in ren_curves:
            continue
        side_data = {}
        for k in (kl, kr):
            p_ref = np.asarray(ref_curves[k], dtype=np.float64)
            p_ren = np.asarray(ren_curves[k], dtype=np.float64)
            n_samp = 9
            t_ref = np.linspace(0, len(p_ref) - 1, n_samp)
            t_ren = np.linspace(0, len(p_ren) - 1, n_samp)
            s_ref = np.column_stack([np.interp(t_ref, np.arange(len(p_ref)), p_ref[:, 0]),
                                     np.interp(t_ref, np.arange(len(p_ref)), p_ref[:, 1])])
            s_ren = np.column_stack([np.interp(t_ren, np.arange(len(p_ren)), p_ren[:, 0]),
                                     np.interp(t_ren, np.arange(len(p_ren)), p_ren[:, 1])])
            # Sort from inner (closest to face midline) -> outer so L & R correspond 1-to-1!
            mid_ren_x = ren_w * 0.5
            if abs(s_ren[0, 0] - mid_ren_x) > abs(s_ren[-1, 0] - mid_ren_x):
                s_ren = s_ren[::-1]
                s_ref = s_ref[::-1]
            s_ref_in_ren = cm.map_ref_to_render_pixels(s_ref, ref_curves, ren_curves)
            _, nn = front_tree.query(s_ren)
            v_ids = front_idx[nn]
            du = (s_ref_in_ren[:, 0] - s_ren[:, 0]) * w_c
            dv = (s_ref_in_ren[:, 1] - s_ren[:, 1]) * w_c
            d_cm = np.clip(cm.hs0_pixel_delta_to_unreal_cm(du, dv, depth_m[v_ids], top_z_cm, ren_w, ren_h), -1.1, 1.1)
            d_cm[:, 1] = 0.0
            side_data[k] = (v_ids, d_cm)

        # Symmetrize 85% across left/right when enabled to prevent lopsided lips/cleft twist
        v_l, d_l = side_data[kl]
        v_r, d_r = side_data[kr]
        if symmetrize:
            sym_dx = 0.5 * (d_l[:, 0] - d_r[:, 0])
            sym_dz = 0.5 * (d_l[:, 2] + d_r[:, 2])
            d_l_s, d_r_s = d_l.copy(), d_r.copy()
            d_l_s[:, 0] = 0.85 * sym_dx + 0.15 * d_l[:, 0]
            d_r_s[:, 0] = -0.85 * sym_dx + 0.15 * d_r[:, 0]
            d_l_s[:, 2] = 0.85 * sym_dz + 0.15 * d_l[:, 2]
            d_r_s[:, 2] = 0.85 * sym_dz + 0.15 * d_r[:, 2]
        else:
            d_l_s, d_r_s = d_l, d_r

        for vid, dc in zip(v_l, d_l_s):
            ctrl_pts.append(verts[vid]); ctrl_deltas.append(dc)
        for vid, dc in zip(v_r, d_r_s):
            ctrl_pts.append(verts[vid]); ctrl_deltas.append(dc)
        curve_err_mm[kl] = round(float(np.linalg.norm(d_l_s[:, [0, 2]], axis=1).mean() * 10.0), 2)
        curve_err_mm[kr] = round(float(np.linalg.norm(d_r_s[:, [0, 2]], axis=1).mean() * 10.0), 2)
    stats["front_curve_mean_delta_mm"] = curve_err_mm

    # ------------------------------------------------------------------
    # 2. Explicit Front Nose-Base / Nostril-Center / Subnasale Anchors
    #    (Locks nostrils & columella cleanly so chin lift NEVER tilts nostrils open!)
    # ------------------------------------------------------------------
    ref_clean_rgb, _ = cm.clean_albedo_reference(ref_albedo_path)
    ren_rgb = np.asarray(Image.open(ren_front_path).convert("RGB"))
    nos_ref = cm.detect_nostril_centers(ref_clean_rgb, ref_curves)
    nos_ren = cm.detect_nostril_centers(ren_rgb, ren_curves)

    ren_el, ren_er = cm.eye_centers_from_curves(ren_curves)
    ren_sim = cm.similarity_from_eyes(ren_el, ren_er, target_ipd=63.0)

    # Compute symmetric nostril horizontal & vertical correction (cm)
    ref_nw = 0.5 * (abs(nos_ref["l"][0]) + abs(nos_ref["r"][0]))
    ren_nw = 0.5 * (abs(nos_ren["l"][0]) + abs(nos_ren["r"][0]))
    dnx_cm = float(np.clip((ref_nw - ren_nw) / 10.0, -0.45, 0.45))
    # +y_canon is DOWN -> -Z_unreal
    dny_mm = float(nos_ref["subnasale"][1] - nos_ren["subnasale"][1])
    dnz_cm = float(np.clip(-dny_mm / 10.0, -0.50, 0.50))
    stats["nose_base_anchor_mm"] = {"half_width_delta": round(dnx_cm * 10.0, 2), "vertical_delta": round(dnz_cm * 10.0, 2)}

    # Pin left nostril, right nostril, subnasale (septum base), and alar wings directly!
    nose_anchors_list = [
        (nos_ren["l"], np.array([-dnx_cm, 0.0, dnz_cm])),
        (nos_ren["r"], np.array([+dnx_cm, 0.0, dnz_cm])),
        (nos_ren["subnasale"], np.array([0.0, 0.0, dnz_cm])),
        # Alar outer wings sit ~7 mm outside nostril centers
        (np.array([nos_ren["l"][0] - 7.0, nos_ren["l"][1] - 1.5]), np.array([-dnx_cm, 0.0, dnz_cm])),
        (np.array([nos_ren["r"][0] + 7.0, nos_ren["r"][1] - 1.5]), np.array([+dnx_cm, 0.0, dnz_cm])),
    ]
    if nose_anchors:
        for canon_pt, dc in nose_anchors_list:
            px = ren_sim["from_canon"](canon_pt[None, :])[0]
            _, nn = front_tree.query(px)
            ctrl_pts.append(verts[front_idx[nn]])
            ctrl_deltas.append(dc)

    # ------------------------------------------------------------------
    # 3. Front Bilateral Lower-Cheek & Jawline Silhouette + Chin Bottom
    # ------------------------------------------------------------------
    ref_sil = cm.extract_front_face_silhouette(ref_clean_rgb, ref_curves)

    face_no_ear = (verts[:, 1] > 1.8) & (verts[:, 2] > top_z_cm - 26.0)
    fne_idx = np.where(face_no_ear)[0]
    fne_px = uv_px[fne_idx]
    fne_c = ren_sim["to_canon"](fne_px)

    mesh_mid_face = fne_idx[(np.abs(verts[fne_idx, 0]) < 1.2) & (verts[fne_idx, 1] > 7.2)]
    mesh_chin_idx = mesh_mid_face[np.argmin(verts[mesh_mid_face, 2])]
    mesh_chin_c = ren_sim["to_canon"](uv_px[mesh_chin_idx:mesh_chin_idx + 1])[0]
    chin_dy_mm = float(ref_sil["chin_y_mm"] - mesh_chin_c[1])
    chin_dz_cm = float(np.clip(-chin_dy_mm / 10.0, -1.1, 1.1))
    ctrl_pts.append(verts[mesh_chin_idx])
    ctrl_deltas.append(np.array([0.0, 0.0, chin_dz_cm]))
    stats["chin_vertical_delta_mm"] = round(chin_dz_cm * 10.0, 2)

    sil_deltas_mm = []
    for ym, xl_ref, xr_ref in zip(ref_sil["ys_mm"], ref_sil["left_mm"], ref_sil["right_mm"]):
        if ym < 32.0:
            continue
        band = np.where(np.abs(fne_c[:, 1] - ym) < 2.2)[0]
        if len(band) < 6:
            continue
        i_l = band[np.argmin(fne_c[band, 0])]
        i_r = band[np.argmax(fne_c[band, 0])]
        vid_l, vid_r = fne_idx[i_l], fne_idx[i_r]
        xl_mesh = float(fne_c[i_l, 0])
        xr_mesh = float(fne_c[i_r, 0])
        t_chin = np.clip((ym - 32.0) / max(ref_sil["chin_y_mm"] - 32.0, 20.0), 0.0, 1.0)
        dz_slice = chin_dz_cm * (t_chin ** 1.5)
        dxl_cm = float(np.clip((xl_ref - xl_mesh) / 10.0, -0.9, 0.9))
        dxr_cm = float(np.clip((xr_ref - xr_mesh) / 10.0, -0.9, 0.9))
        # Dampen narrowing slightly (0.85x) on Pass 1 so raising the chin doesn't double-narrow the lower jaw
        sym_dx = 0.5 * (dxr_cm - dxl_cm) * 0.85
        ctrl_pts.append(verts[vid_l]); ctrl_deltas.append(np.array([-sym_dx, 0.0, dz_slice]))
        ctrl_pts.append(verts[vid_r]); ctrl_deltas.append(np.array([+sym_dx, 0.0, dz_slice]))
        sil_deltas_mm.append((round(float(ym), 1), round(sym_dx * 10.0, 2)))
    stats["silhouette_half_width_delta_mm"] = sil_deltas_mm

    # ------------------------------------------------------------------
    # 4. Pitch-Aligned Sagittal Side-Profile Depth Curve
    #    (Smoothed gently; ignores headband/hair above forehead + keeps nose base organic!)
    # ------------------------------------------------------------------
    if side_path and side_path.exists():
        side_prof = cm.extract_side_profile_from_image(side_path, crop_x_frac=side_crop, facing=side_facing)
        mesh_prof = cm.extract_mesh_midline_profile(verts)

        clay_y_cm, clay_z_cm, pitch_deg = cm.align_side_profile_to_mesh(
            side_prof, mesh_prof, target_chin_z_cm=mesh_prof["chin_z_cm"] + chin_dz_cm
        )
        stats["side_profile_source"] = str(side_path.name)
        stats["side_profile_pitch_align_deg"] = round(pitch_deg, 2)

        order = np.argsort(clay_z_cm)
        cz_s, cy_s = clay_z_cm[order], clay_y_cm[order]

        # Extend upper forehead up to +4.4 cm above nasion (safely below headbands/hairline!)
        # and pack extra stations across brow/glabella (-0.4..+2.2 cm) so the brow ridge never lags recessed!
        z_hi = mesh_prof["nasion_z_cm"] + 4.4
        z_lo = mesh_prof["chin_z_cm"] - 0.2
        sample_zs = np.unique(np.concatenate([
            np.linspace(z_lo, mesh_prof["nasion_z_cm"] - 0.2, 18),
            np.linspace(mesh_prof["nasion_z_cm"] - 0.2, mesh_prof["nasion_z_cm"] + 2.2, 10),
            np.linspace(mesh_prof["nasion_z_cm"] + 2.2, z_hi, 8),
        ]))

        # Auto-boost brow/forehead depth gain if previous review flagged brow_glabella or forehead > 1.5 mm
        side_zones_fb = feedback.get("side_profile", {}).get("zones", {})
        brow_boost = 1.25 if side_zones_fb.get("brow_glabella", {}).get("rms_mm", 0.0) > 1.5 else 1.05
        fore_boost = 1.20 if side_zones_fb.get("forehead", {}).get("rms_mm", 0.0) > 1.5 else 1.0

        mid_candidates = np.where((np.abs(verts[:, 0]) < 0.45) & (verts[:, 1] > 4.0))[0]
        raw_dys = []
        valid_pairs = []
        for zq in sample_zs:
            y_target = float(np.interp(zq, cz_s, cy_s))
            band = mid_candidates[np.abs(verts[mid_candidates, 2] - zq) < 0.35]
            if len(band) == 0:
                continue
            vid = band[np.argmax(verts[band, 1])]
            dy_cm = float(np.clip(y_target - verts[vid, 1], -0.75, 0.75))
            rel_z = zq - mesh_prof["nasion_z_cm"]
            if 0.2 <= rel_z <= 1.8:
                dy_cm = float(np.clip(dy_cm * brow_boost, -0.75, 0.75))
            elif rel_z > 1.8:
                dy_cm = float(np.clip(dy_cm * fore_boost, -0.75, 0.75))
            raw_dys.append(dy_cm)
            valid_pairs.append((zq, vid))

        # Smooth depth deltas lightly along Z so nose-tip -> subnasale -> philtrum -> lip stays organic
        if raw_dys:
            sm_dys = gaussian_filter1d(np.asarray(raw_dys, dtype=np.float64), sigma=0.9)
            prof_deltas_mm = []
            for (zq, vid), dy_cm in zip(valid_pairs, sm_dys):
                ctrl_pts.append(verts[vid])
                ctrl_deltas.append(np.array([0.0, float(dy_cm), 0.0]))
                # Also anchor lateral brow ridge (+/- 1.6 cm X) so the brow bone moves cleanly with glabella
                rel_z = zq - mesh_prof["nasion_z_cm"]
                if 0.3 <= rel_z <= 2.4:
                    for sx in (-1.6, 1.6):
                        lat = np.where((np.abs(verts[:, 0] - sx) < 0.5) & (np.abs(verts[:, 2] - zq) < 0.4) & (verts[:, 1] > 5.0))[0]
                        if len(lat):
                            lvid = lat[np.argmax(verts[lat, 1])]
                            ctrl_pts.append(verts[lvid])
                            ctrl_deltas.append(np.array([0.0, float(dy_cm * 0.75), 0.0]))
                prof_deltas_mm.append((round(float(rel_z), 2), round(float(dy_cm * 10.0), 2)))
            stats["side_profile_depth_delta_mm"] = prof_deltas_mm

    # ------------------------------------------------------------------
    # 5. Rigid Zero-Displacement Anchors (ENTIRE neck, back of skull, ears)
    # ------------------------------------------------------------------
    chin_z_approx = float(verts[mesh_chin_idx, 2])
    anchor_mask = (
        (verts[:, 2] < chin_z_approx - 2.2)   # lock entire neck strictly below jaw/chin!
        | (verts[:, 1] < -1.0)                # back of cranium & behind ears
        | (verts[:, 2] > top_z_cm - 2.5)      # crown of skull
        | ((np.abs(verts[:, 0]) > 7.2) & (verts[:, 1] < 3.5))  # ears
    )
    anchor_ids = np.where(anchor_mask)[0]
    step = max(1, len(anchor_ids) // 180)
    for vid in anchor_ids[::step]:
        ctrl_pts.append(verts[vid])
        ctrl_deltas.append(np.zeros(3, dtype=np.float64))

    ctrl_pts = np.asarray(ctrl_pts, dtype=np.float64)
    ctrl_deltas = np.asarray(ctrl_deltas, dtype=np.float64)
    uniq_pts, uniq_del = [], []
    used = np.zeros(len(ctrl_pts), dtype=bool)
    ct = cKDTree(ctrl_pts)
    for i in range(len(ctrl_pts)):
        if used[i]:
            continue
        grp = ct.query_ball_point(ctrl_pts[i], 0.15)
        used[grp] = True
        uniq_pts.append(ctrl_pts[grp].mean(axis=0))
        uniq_del.append(ctrl_deltas[grp].mean(axis=0))
    uniq_pts = np.asarray(uniq_pts, dtype=np.float64)
    uniq_del = np.asarray(uniq_del, dtype=np.float64)

    # ------------------------------------------------------------------
    # 6. Solve Smoothly Regularized 3D Thin-Plate Spline RBF Deformation
    # ------------------------------------------------------------------
    rbf = RBFInterpolator(uniq_pts, uniq_del, kernel="thin_plate_spline", smoothing=0.55)
    disp = rbf(verts)

    # Smooth spatial envelope locking neck & back of skull cleanly
    env_z = np.clip((verts[:, 2] - (chin_z_approx - 2.4)) / 2.6, 0.0, 1.0)
    env_y = np.clip((verts[:, 1] - (-1.0)) / 3.5, 0.0, 1.0)
    envelope = (env_z * env_y)[:, None]
    disp = np.clip(disp * envelope, -1.2, 1.2)

    deformed = verts + disp
    smooth_w = np.clip(0.35 * envelope[:, 0], 0.0, 0.35)
    deformed = laplacian_smooth_selective(deformed, tris_v_welded, smooth_w, iterations=2, lam=0.25)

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

    disp_mm = np.linalg.norm(deformed - verts, axis=1) * 10.0
    stats["num_unique_verts"] = int(len(verts))
    stats["num_control_points"] = int(len(uniq_pts))
    stats["mean_face_disp_mm"] = round(float(disp_mm[front_mask].mean()), 2)
    stats["max_face_disp_mm"] = round(float(disp_mm[front_mask].max()), 2)
    if debug_json_path:
        pathlib.Path(debug_json_path).write_text(json.dumps(stats, indent=2) + "\n")
    return stats
