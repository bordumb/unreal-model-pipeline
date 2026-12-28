"""Deterministic Mathematical Review & Metrology Engine for MetaHuman likeness verification.

Computes repeatable, strictly quantitative geometric and colorimetric errors in millimeters,
degrees, and CIE Lab Delta-E between:
  - Reference portrait (reference/albedo_prop.*, cyan guide lines removed)
  - Reference clay side profile (reference/matte_clay.*, right third)
  - Rendered Unreal MetaHuman front (out/<char>/hs_0.png) & side (out/<char>/hs_90.png)

Outputs:
  - Structured JSON report (review_report_<tag>.json) with PASS / WARN / FAIL per metric
    and deterministic ranked corrective actions.
  - High-resolution 3-panel visual diagnostic (review_visual_<tag>.png):
      Panel 1: Pupil-aligned front face overlay with cyan (reference) vs red (render) contours
      Panel 2: Side-profile depth overlay in mm (cyan = clay ref, red = render)
      Panel 3: Deterministic quantitative metrology scorecard
"""
import json, math, pathlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

import camera_math as cm


# ---------------------------------------------------------------------------
# Colorimetry (sRGB -> CIE Lab & Delta-E76)
# ---------------------------------------------------------------------------

def srgb_to_lab(rgb_01):
    """Convert (..., 3) sRGB in [0, 1] to CIE L*a*b* (D65)."""
    rgb = np.clip(rgb_01, 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    xyz_n = xyz / np.array([0.95047, 1.00000, 1.08883])
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def sample_patch_lab(rgb_u8, sim, x_mm, y_mm, radius_mm=5.0):
    arr = rgb_u8.astype(np.float64) / 255.0
    xs = np.linspace(x_mm - radius_mm, x_mm + radius_mm, 11)
    ys = np.linspace(y_mm - radius_mm, y_mm + radius_mm, 11)
    gx, gy = np.meshgrid(xs, ys)
    pts_px = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
    cols = np.column_stack([
        map_coordinates(arr[..., c], [pts_px[:, 1], pts_px[:, 0]], order=1, mode="nearest")
        for c in range(3)
    ])
    med = np.median(cols, axis=0)
    return srgb_to_lab(med), med


# ---------------------------------------------------------------------------
# Curve & Feature Metrics (canonical IPD = 63.0 mm)
# ---------------------------------------------------------------------------

def resample_curve(pts, n=25):
    pts = np.asarray(pts, dtype=np.float64)
    # Arc-length parameterization for true geometric correspondence
    diffs = np.diff(pts, axis=0)
    seglen = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seglen)])
    total = s[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    tq = np.linspace(0.0, total, n)
    return np.column_stack([np.interp(tq, s, pts[:, 0]), np.interp(tq, s, pts[:, 1])])


def curve_error_mm(ref_c, ren_c):
    a = resample_curve(ref_c, 25)
    b = resample_curve(ren_c, 25)
    # Match direction (in case one curve runs left->right and the other right->left)
    d_fwd = np.linalg.norm(a - b, axis=1)
    d_rev = np.linalg.norm(a - b[::-1], axis=1)
    d = d_fwd if d_fwd.mean() <= d_rev.mean() else d_rev
    return {
        "rms_mm": round(float(np.sqrt(np.mean(d ** 2))), 2),
        "mean_mm": round(float(np.mean(d)), 2),
        "max_mm": round(float(np.max(d)), 2),
    }


def grade(val, pass_t, warn_t):
    v = abs(val)
    if v <= pass_t:
        return "PASS"
    if v <= warn_t:
        return "WARN"
    return "FAIL"


def eye_metrics(curves, sim, side):
    up = sim["to_canon"](curves[f"crv_eyelid_upper_{side}"])
    lo = sim["to_canon"](curves[f"crv_eyelid_lower_{side}"])
    both = np.vstack([up, lo])
    # Inner canthus is closer to x=0; outer canthus is farther from x=0
    i_inner = int(np.argmin(np.abs(both[:, 0])))
    i_outer = int(np.argmax(np.abs(both[:, 0])))
    p_in, p_out = both[i_inner], both[i_outer]
    width = float(np.hypot(p_out[0] - p_in[0], p_out[1] - p_in[1]))
    # Positive tilt = outer canthus higher (smaller y_canon) than inner canthus
    tilt_deg = float(math.degrees(math.atan2(-(p_out[1] - p_in[1]), abs(p_out[0] - p_in[0]))))
    # Opening height near mid-x of eye
    mid_x = 0.5 * (p_in[0] + p_out[0])
    y_up = float(np.interp(mid_x, up[np.argsort(up[:, 0]), 0], up[np.argsort(up[:, 0]), 1]))
    y_lo = float(np.interp(mid_x, lo[np.argsort(lo[:, 0]), 0], lo[np.argsort(lo[:, 0]), 1]))
    height = float(max(0.0, y_lo - y_up))
    return {"width_mm": width, "height_mm": height, "tilt_deg": tilt_deg}


def detect_forehead_height_mm(rgb_u8, sim):
    """Measure eye-line to hairline vertical distance (mm, positive upward) along the midline.

    Detects the sharp transition from clean forehead skin to hair (or bangs!) going upward from y=-20 mm to y=-92 mm.
    """
    arr = rgb_u8.astype(np.float64)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Baseline forehead skin luminance around y ∈ [-26, -18] mm
    ys_base = np.linspace(-26.0, -18.0, 9)
    xs_mid = np.linspace(-8.0, 8.0, 11)
    gx, gy = np.meshgrid(xs_mid, ys_base)
    pts_b = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
    skin_luma = float(np.median(map_coordinates(luma, [pts_b[:, 1], pts_b[:, 0]], order=1, mode="nearest")))

    ys_scan = np.linspace(-20.0, -95.0, 151)  # moving UPWARD from brow into hairline
    prof = np.empty_like(ys_scan)
    for k, ym in enumerate(ys_scan):
        pts = sim["from_canon"](np.column_stack([xs_mid, np.full_like(xs_mid, ym)]))
        prof[k] = float(np.median(map_coordinates(luma, [pts[:, 1], pts[:, 0]], order=1, mode="nearest")))
    # Hairline = first sustained drop below 78% of forehead skin luminance
    dark = prof < (skin_luma * 0.78)
    for k in range(len(dark) - 3):
        if dark[k] and dark[k + 1] and dark[k + 2]:
            return float(-ys_scan[k])
    # Fallback: steepest luminance drop
    from scipy.ndimage import gaussian_filter1d
    d = np.gradient(gaussian_filter1d(prof, 2.0))
    return float(-ys_scan[int(np.argmin(d))])


def sample_eyebrow_metrics(rgb_u8, sim):
    """Sample eyebrow arch color & contrast strictly in the brow band (y in [-21.5, -13.0] mm),
    staying cleanly above the upper eyelid / orbital socket shadow so faint brows never falsely pass.
    """
    arr = rgb_u8.astype(np.float64) / 255.0
    cols = []
    for sx in (-1.0, 1.0):
        xs = np.linspace(sx * 16.0, sx * 38.0, 19)
        ys = np.linspace(-21.5, -13.0, 11)
        gx, gy = np.meshgrid(xs, ys)
        pts = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
        c_arr = np.column_stack([map_coordinates(arr[..., ch], [pts[:, 1], pts[:, 0]], order=1, mode="nearest") for ch in range(3)])
        luma = 0.299 * c_arr[:, 0] + 0.587 * c_arr[:, 1] + 0.114 * c_arr[:, 2]
        cols.append(np.median(c_arr[luma <= np.percentile(luma, 35)], axis=0))
    brow_srgb = np.median(cols, axis=0)
    brow_lab = srgb_to_lab(brow_srgb)
    skin_lab, _ = sample_patch_lab(rgb_u8, sim, 0.0, -27.0, 5.0)
    contrast_L = float(skin_lab[0] - brow_lab[0])
    return brow_lab, brow_srgb, contrast_L


def measure_nape_flare_mm(rgb_u8, curves, chin_y_mm):
    """Measure max horizontal foreground width in the lower-neck / nape zone (chin+10..chin+30 mm)
    to detect stray hair tips flaring out behind the neck (e.g., flipped bob ends)."""
    sil = cm.extract_front_face_silhouette(rgb_u8, curves)
    fg, sim = sil["fg_mask"], sil["sim"]
    xs = np.linspace(0.0, 95.0, 381)
    widths = []
    for ym in np.linspace(chin_y_mm + 10.0, chin_y_mm + 28.0, 7):
        pr = sim["from_canon"](np.column_stack([xs, np.full_like(xs, ym)]))
        pl = sim["from_canon"](np.column_stack([-xs, np.full_like(xs, ym)]))
        ir = map_coordinates(fg.astype(float), [pr[:, 1], pr[:, 0]], order=0, mode="constant", cval=0.0)
        il = map_coordinates(fg.astype(float), [pl[:, 1], pl[:, 0]], order=0, mode="constant", cval=0.0)
        br = np.where(ir < 0.5)[0]
        bl = np.where(il < 0.5)[0]
        xr = float(xs[br[0]]) if len(br) else 95.0
        xl = float(xs[bl[0]]) if len(bl) else 95.0
        widths.append(xr + xl)
    return float(np.max(widths))


def run_review(ref_albedo_path, side_spec, render_front_path, render_side_path, tracked_json_path, out_report_path, out_visual_path, head_obj_path=None):
    if isinstance(side_spec, (str, pathlib.Path)):
        ref_side_path, side_crop, side_facing = pathlib.Path(side_spec), (0.64, 1.0), "right"
    elif side_spec and side_spec[0]:
        ref_side_path, side_crop, side_facing = pathlib.Path(side_spec[0]), side_spec[1], side_spec[2]
    else:
        ref_side_path, side_crop, side_facing = None, None, None
    tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
    ref_curves = tracked["ref"]["curves"]
    ren_curves = tracked["render"]["curves"]

    ref_clean, _ = cm.clean_albedo_reference(ref_albedo_path)
    ren_rgb = np.asarray(Image.open(render_front_path).convert("RGB"))

    rl, rr = cm.eye_centers_from_curves(ref_curves)
    cl, cr = cm.eye_centers_from_curves(ren_curves)
    sim_ref = cm.similarity_from_eyes(rl, rr, target_ipd=63.0)
    sim_ren = cm.similarity_from_eyes(cl, cr, target_ipd=63.0)

    # ------------------------------------------------------------------
    # 1. Per-curve front geometric errors (mm)
    # ------------------------------------------------------------------
    groups = {
        "eyelids": ["crv_eyelid_upper_l", "crv_eyelid_upper_r", "crv_eyelid_lower_l", "crv_eyelid_lower_r"],
        "lips_outer": ["crv_lip_upper_outer_l", "crv_lip_upper_outer_r", "crv_lip_lower_outer_l", "crv_lip_lower_outer_r"],
        "lips_inner": ["crv_lip_upper_inner_l", "crv_lip_upper_inner_r", "crv_lip_lower_inner_l", "crv_lip_lower_inner_r"],
        "philtrum": ["crv_lip_philtrum_l", "crv_lip_philtrum_r"],
        "nasolabial": ["crv_nasolabial_l", "crv_nasolabial_r"],
    }
    curve_report = {}
    group_rms = {}
    for gname, keys in groups.items():
        errs = []
        for k in keys:
            if k in ref_curves and k in ren_curves:
                e = curve_error_mm(sim_ref["to_canon"](ref_curves[k]), sim_ren["to_canon"](ren_curves[k]))
                curve_report[k] = e
                errs.append(e["rms_mm"])
        g_rms = round(float(np.mean(errs)), 2) if errs else None
        group_rms[gname] = {"rms_mm": g_rms, "grade": grade(g_rms, 1.2, 2.2) if g_rms is not None else "N/A"}

    # Eye morphology (width, height, canthal tilt)
    eye_rep = {}
    for side in ("l", "r"):
        er_m = eye_metrics(ref_curves, sim_ref, side)
        en_m = eye_metrics(ren_curves, sim_ren, side)
        eye_rep[side] = {
            "ref_width_mm": round(er_m["width_mm"], 2),
            "ren_width_mm": round(en_m["width_mm"], 2),
            "width_err_mm": round(en_m["width_mm"] - er_m["width_mm"], 2),
            "ref_height_mm": round(er_m["height_mm"], 2),
            "ren_height_mm": round(en_m["height_mm"], 2),
            "height_err_mm": round(en_m["height_mm"] - er_m["height_mm"], 2),
            "ref_tilt_deg": round(er_m["tilt_deg"], 2),
            "ren_tilt_deg": round(en_m["tilt_deg"], 2),
            "tilt_err_deg": round(en_m["tilt_deg"] - er_m["tilt_deg"], 2),
            "grade": grade(en_m["tilt_deg"] - er_m["tilt_deg"], 1.5, 3.0),
        }

    # Mouth geometry (width, upper/lower lip thickness, vertical position from eye line)
    def mouth_geom(curves, sim):
        up = np.vstack([sim["to_canon"](curves["crv_lip_upper_outer_l"]), sim["to_canon"](curves["crv_lip_upper_outer_r"])])
        lo = np.vstack([sim["to_canon"](curves["crv_lip_lower_outer_l"]), sim["to_canon"](curves["crv_lip_lower_outer_r"])])
        ui = np.vstack([sim["to_canon"](curves["crv_lip_upper_inner_l"]), sim["to_canon"](curves["crv_lip_upper_inner_r"])])
        li = np.vstack([sim["to_canon"](curves["crv_lip_lower_inner_l"]), sim["to_canon"](curves["crv_lip_lower_inner_r"])])
        all_o = np.vstack([up, lo])
        width = float(all_o[:, 0].max() - all_o[:, 0].min())
        mid_cleft = float(0.5 * (np.median(ui[:, 1]) + np.median(li[:, 1])))
        up_h = float(mid_cleft - np.percentile(up[:, 1], 10))
        lo_h = float(np.percentile(lo[:, 1], 90) - mid_cleft)
        return {"width_mm": width, "cleft_y_mm": mid_cleft, "upper_lip_mm": up_h, "lower_lip_mm": lo_h}

    mr = mouth_geom(ref_curves, sim_ref)
    mn = mouth_geom(ren_curves, sim_ren)
    mouth_rep = {
        "width_err_mm": round(mn["width_mm"] - mr["width_mm"], 2),
        "cleft_y_err_mm": round(mn["cleft_y_mm"] - mr["cleft_y_mm"], 2),
        "upper_lip_err_mm": round(mn["upper_lip_mm"] - mr["upper_lip_mm"], 2),
        "lower_lip_err_mm": round(mn["lower_lip_mm"] - mr["lower_lip_mm"], 2),
        "ref": {k: round(v, 2) for k, v in mr.items()},
        "ren": {k: round(v, 2) for k, v in mn.items()},
        "grade": grade(max(abs(mn["width_mm"] - mr["width_mm"]), abs(mn["cleft_y_mm"] - mr["cleft_y_mm"])), 1.5, 3.0),
    }

    # ------------------------------------------------------------------
    # 2. Outer Face / Cheekbone / Jawline Widths & Chin Bottom (mm)
    # ------------------------------------------------------------------
    sil_ref = cm.extract_front_face_silhouette(ref_clean, ref_curves)

    # For the Unreal render, extract the EXACT hair-free, ear-free face silhouette directly from head_0.obj
    # projected through the exact front camera (eliminating ear/hair-card interference!).
    verts_mesh = None
    if head_obj_path and pathlib.Path(head_obj_path).exists():
        verts_raw, _, tris_v_raw, _, top_z_cm = cm.load_head_part0(head_obj_path)
        verts_mesh, _, _ = cm.weld_vertices(verts_raw, tris_v_raw)
        uv_m, _ = cm.project_unreal_to_hs0(verts_mesh, top_z_cm, ren_rgb.shape[1], ren_rgb.shape[0])
        face_no_ear = (verts_mesh[:, 1] > 1.8) & (verts_mesh[:, 2] > top_z_cm - 26.0)
        fne_c = sim_ren["to_canon"](uv_m[face_no_ear])
        mid_face = face_no_ear & (np.abs(verts_mesh[:, 0]) < 1.2) & (verts_mesh[:, 1] > 7.2)
        chin_vid = np.where(mid_face)[0][np.argmin(verts_mesh[mid_face, 2])]
        ren_chin_y_mm = float(sim_ren["to_canon"](uv_m[chin_vid:chin_vid + 1])[0, 1])

        def ren_width_at(ym):
            band = fne_c[np.abs(fne_c[:, 1] - ym) < 2.5]
            return float(band[:, 0].max() - band[:, 0].min()) if len(band) >= 6 else None
    else:
        sil_ren = cm.extract_front_face_silhouette(ren_rgb, ren_curves)
        ren_chin_y_mm = float(sil_ren["chin_y_mm"])
        ren_width_at = lambda ym: float(np.interp(ym, sil_ren["ys_mm"], sil_ren["right_mm"] - sil_ren["left_mm"]))

    slice_defs = [
        ("lower_cheek", 34.0),
        ("buccal_mid", 48.0),
        ("mouth_jaw", 62.0),
        ("lower_jaw", 76.0),
    ]
    sil_slices = {}
    for sname, ym in slice_defs:
        if ym > min(sil_ref["chin_y_mm"], ren_chin_y_mm) - 6.0:
            continue
        w_ref = float(np.interp(ym, sil_ref["ys_mm"], sil_ref["right_mm"] - sil_ref["left_mm"]))
        w_ren = ren_width_at(ym)
        if w_ren is None:
            continue
        err = w_ren - w_ref
        sil_slices[sname] = {
            "y_mm": ym,
            "ref_width_mm": round(w_ref, 2),
            "ren_width_mm": round(w_ren, 2),
            "width_err_mm": round(err, 2),
            "grade": grade(err, 2.5, 4.5),
        }
    chin_err_mm = round(float(ren_chin_y_mm - sil_ref["chin_y_mm"]), 2)
    silhouette_rep = {
        "ref_chin_y_mm": round(float(sil_ref["chin_y_mm"]), 2),
        "ren_chin_y_mm": round(float(ren_chin_y_mm), 2),
        "chin_y_err_mm": chin_err_mm,
        "chin_grade": grade(chin_err_mm, 1.8, 3.2),
        "slices": sil_slices,
    }

    # ------------------------------------------------------------------
    # 3. Side-Profile Depth Comparison (real side photo or matte_clay vs hair-free 3D mesh midline, pitch-aligned!)
    # ------------------------------------------------------------------
    side_rep = {}
    side_plot_data = None
    if ref_side_path and ref_side_path.exists() and verts_mesh is not None:
        p_ref = cm.extract_side_profile_from_image(ref_side_path, crop_x_frac=side_crop, facing=side_facing)
        mesh_prof = cm.extract_mesh_midline_profile(verts_mesh)
        clay_y_cm, clay_z_cm, pitch_deg = cm.align_side_profile_to_mesh(p_ref, mesh_prof)

        y_ref_mm = (mesh_prof["nasion_z_cm"] - clay_z_cm) * 10.0
        x_ref_mm = (clay_y_cm - mesh_prof["nasion_y_cm"]) * 10.0
        y_ren_mm = (mesh_prof["nasion_z_cm"] - mesh_prof["zs_cm"]) * 10.0
        x_ren_mm = (mesh_prof["ys_cm"] - mesh_prof["nasion_y_cm"]) * 10.0

        ord_r = np.argsort(y_ref_mm)
        ord_n = np.argsort(y_ren_mm)
        nc_mm = float((mesh_prof["nasion_z_cm"] - mesh_prof["chin_z_cm"]) * 10.0)
        # Keep forehead upper bound at -30 mm above nasion so any headband/hairline is excluded!
        grid_y = np.linspace(-30.0, nc_mm + 2.0, 120)
        xr_g = np.interp(grid_y, y_ref_mm[ord_r], x_ref_mm[ord_r])
        xn_g = np.interp(grid_y, y_ren_mm[ord_n], x_ren_mm[ord_n])
        diff_g = xn_g - xr_g

        zones = {
            "forehead": (-32.0, -14.0),
            "brow_glabella": (-14.0, -3.0),
            "nose_bridge": (2.0, 22.0),
            "nose_tip": (22.0, 38.0),
            "upper_lip": (45.0, 62.0),
            "lower_lip": (62.0, 76.0),
            "chin": (76.0, nc_mm),
        }
        zone_err = {}
        for zname, (y0, y1) in zones.items():
            m = (grid_y >= y0) & (grid_y <= y1)
            if np.any(m):
                mean_e = float(diff_g[m].mean())
                rms_e = float(np.sqrt(np.mean(diff_g[m] ** 2)))
                zone_err[zname] = {
                    "signed_err_mm": round(mean_e, 2),
                    "rms_mm": round(rms_e, 2),
                    "grade": grade(rms_e, 1.8, 3.0),
                }
        # Brow-to-forehead slope angle (nasion 0 mm -> upper forehead -26 mm)
        def slope_deg(xg):
            x_brow = float(np.interp(-10.0, grid_y, xg))
            x_top = float(np.interp(-26.0, grid_y, xg))
            return float(math.degrees(math.atan2(x_top - x_brow, 16.0)))
        ref_slope = slope_deg(xr_g)
        ren_slope = slope_deg(xn_g)
        slope_err = round(ren_slope - ref_slope, 2)

        overall_rms = round(float(np.sqrt(np.mean(diff_g ** 2))), 2)
        side_rep = {
            "overall_rms_mm": overall_rms,
            "pitch_align_deg": round(pitch_deg, 2),
            "forehead_slope_ref_deg": round(ref_slope, 2),
            "forehead_slope_ren_deg": round(ren_slope, 2),
            "forehead_slope_err_deg": slope_err,
            "forehead_slope_grade": grade(slope_err, 3.5, 6.5),
            "grade": grade(overall_rms, 1.8, 3.0),
            "nose_tip_proj_ref_mm": round(float(x_ref_mm[p_ref["nose_tip_i"]]), 2),
            "nose_tip_proj_ren_mm": round(float(x_ren_mm[mesh_prof["nose_tip_i"]]), 2),
            "chin_proj_ref_mm": round(float(x_ref_mm[p_ref["chin_i"]]), 2),
            "chin_proj_ren_mm": round(float(x_ren_mm[mesh_prof["chin_i"]]), 2),
            "zones": zone_err,
        }
        side_plot_data = (grid_y, xr_g, xn_g)

    # ------------------------------------------------------------------
    # 3B. Universal Forehead Height, Eyebrow Color/Visibility, & Nape Hair Flare Checks
    # ------------------------------------------------------------------
    ref_fh = detect_forehead_height_mm(ref_clean, sim_ref)
    ren_fh = detect_forehead_height_mm(ren_rgb, sim_ren)
    fh_err = round(ren_fh - ref_fh, 2)
    forehead_rep = {
        "ref_height_mm": round(ref_fh, 2),
        "ren_height_mm": round(ren_fh, 2),
        "height_err_mm": fh_err,
        "grade": grade(fh_err, 4.5, 8.0),
    }

    ref_brow_lab, ref_brow_srgb, ref_brow_c = sample_eyebrow_metrics(ref_clean, sim_ref)
    ren_brow_lab, ren_brow_srgb, ren_brow_c = sample_eyebrow_metrics(ren_rgb, sim_ren)
    brow_de = float(np.linalg.norm(ren_brow_lab - ref_brow_lab))
    brow_de_ab = float(np.hypot(ren_brow_lab[1] - ref_brow_lab[1], ren_brow_lab[2] - ref_brow_lab[2]))
    # Lighting-invariant eyebrow darkness error: contrast relative to forehead skin!
    # Positive = rendered brows are darker/stronger than ref; negative = rendered brows are paler/fainter than ref.
    brow_contrast_err = round(float(ren_brow_c - ref_brow_c), 2)
    brow_missing = ren_brow_c < 7.0 and ref_brow_c > 12.0
    brow_eff_err = float(np.hypot(brow_contrast_err, brow_de_ab))
    brow_grade = "FAIL" if brow_missing else grade(brow_eff_err, 6.5, 11.5)
    eyebrow_rep = {
        "ref_contrast_L": round(ref_brow_c, 1),
        "ren_contrast_L": round(ren_brow_c, 1),
        "contrast_err_L": brow_contrast_err,
        "missing_or_faint": bool(brow_missing),
        "delta_e76": round(brow_de, 2),
        "delta_e_chroma": round(brow_de_ab, 2),
        "effective_err": round(brow_eff_err, 2),
        "dL": round(float(ren_brow_lab[0] - ref_brow_lab[0]), 2),
        "recommended_linear_rgb": [round(float(np.clip((c ** 2.2) * 0.65, 0.008, 0.45)), 4) for c in ref_brow_srgb],
        "grade": brow_grade,
    }

    ref_nape_w = measure_nape_flare_mm(ref_clean, ref_curves, sil_ref["chin_y_mm"])
    ren_nape_w = measure_nape_flare_mm(ren_rgb, ren_curves, ren_chin_y_mm)
    nape_flare_err = round(ren_nape_w - ref_nape_w, 2)
    nape_rep = {
        "ref_neck_zone_w_mm": round(ref_nape_w, 2),
        "ren_neck_zone_w_mm": round(ren_nape_w, 2),
        "flare_err_mm": nape_flare_err,
        "grade": grade(max(0.0, nape_flare_err), 12.0, 22.0),
    }

    # ------------------------------------------------------------------
    # 4. Deterministic Colorimetry (CIE Lab Delta-E on skin & lips)
    # ------------------------------------------------------------------
    patches = {
        "forehead": (0.0, -24.0, 6.0),
        "left_cheek": (-24.0, 22.0, 6.0),
        "right_cheek": (24.0, 22.0, 6.0),
        "nose_bridge": (0.0, 14.0, 3.5),
        "lower_lip": (0.0, mr["cleft_y_mm"] + mr["lower_lip_mm"] * 0.45, 2.5),
    }
    color_rep = {}
    skin_de_ab = []
    for pname, (xm, ym, rm) in patches.items():
        l_ref, _ = sample_patch_lab(ref_clean, sim_ref, xm, ym, rm)
        l_ren, _ = sample_patch_lab(ren_rgb, sim_ren, xm, ym, rm)
        dL, da, db = float(l_ren[0] - l_ref[0]), float(l_ren[1] - l_ref[1]), float(l_ren[2] - l_ref[2])
        de76 = float(np.sqrt(dL * dL + da * da + db * db))
        de_ab = float(np.sqrt(da * da + db * db))
        color_rep[pname] = {
            "dL": round(dL, 2), "da": round(da, 2), "db": round(db, 2),
            "delta_e76": round(de76, 2),
            "delta_e_chroma": round(de_ab, 2),
            "grade": grade(de_ab, 4.0, 7.0),
        }
        if pname != "lower_lip":
            skin_de_ab.append(de_ab)
    mean_skin_chroma = round(float(np.mean(skin_de_ab)), 2)

    # ------------------------------------------------------------------
    # 5. Deterministic Corrective Actions (ranked by severity)
    # ------------------------------------------------------------------
    actions = []
    if abs(chin_err_mm) > 1.8:
        direction = "too long/low (shorten upward)" if chin_err_mm > 0 else "too short/high (extend downward)"
        actions.append({"severity": abs(chin_err_mm), "feature": "chin_vertical", "delta_mm": chin_err_mm,
                        "action": f"Chin is {abs(chin_err_mm):.1f} mm {direction}."})
    for sname, sdata in sil_slices.items():
        if abs(sdata["width_err_mm"]) > 2.5:
            direction = "too wide (narrow inward)" if sdata["width_err_mm"] > 0 else "too narrow (widen outward)"
            actions.append({"severity": abs(sdata["width_err_mm"]), "feature": f"face_width_{sname}", "delta_mm": sdata["width_err_mm"],
                            "action": f"{sname} face width is {abs(sdata['width_err_mm']):.1f} mm {direction}."})
    if group_rms["eyelids"]["rms_mm"] and group_rms["eyelids"]["rms_mm"] > 1.2:
        actions.append({"severity": group_rms["eyelids"]["rms_mm"] * 1.5, "feature": "eyelids", "delta_mm": group_rms["eyelids"]["rms_mm"],
                        "action": f"Eyelid contour RMS error is {group_rms['eyelids']['rms_mm']:.2f} mm (L tilt err {eye_rep['l']['tilt_err_deg']:+.1f} deg, R {eye_rep['r']['tilt_err_deg']:+.1f} deg)."})
    if group_rms["lips_outer"]["rms_mm"] and group_rms["lips_outer"]["rms_mm"] > 1.2:
        actions.append({"severity": group_rms["lips_outer"]["rms_mm"] * 1.4, "feature": "lips", "delta_mm": group_rms["lips_outer"]["rms_mm"],
                        "action": f"Outer lip RMS error is {group_rms['lips_outer']['rms_mm']:.2f} mm (width err {mouth_rep['width_err_mm']:+.1f} mm, cleft Y err {mouth_rep['cleft_y_err_mm']:+.1f} mm)."})
    if side_rep:
        for zname, zdata in side_rep["zones"].items():
            if zdata["rms_mm"] > 1.8:
                direction = "protrudes too far forward" if zdata["signed_err_mm"] > 0 else "is too recessed"
                actions.append({"severity": zdata["rms_mm"], "feature": f"profile_{zname}", "delta_mm": zdata["signed_err_mm"],
                                "action": f"Side profile {zname} {direction} by {abs(zdata['signed_err_mm']):.1f} mm (RMS {zdata['rms_mm']:.1f} mm)."})
    if mean_skin_chroma > 4.0:
        actions.append({"severity": mean_skin_chroma * 0.5, "feature": "skin_chromaticity", "delta_e": mean_skin_chroma,
                        "action": f"Mean skin chromaticity error Delta-E(a*b*) is {mean_skin_chroma:.1f} (target <= 4.0)."})
    if abs(fh_err) > 4.5:
        direction = "too tall (high hairline or skull height)" if fh_err > 0 else "too short (low hairline or bangs)"
        actions.append({"severity": abs(fh_err) * 0.9, "feature": "forehead_height", "delta_mm": fh_err,
                        "action": f"Forehead height is {abs(fh_err):.1f} mm {direction}."})
    if brow_missing:
        actions.append({"severity": 10.0, "feature": "eyebrows_missing", "delta_e": brow_de,
                        "action": f"Eyebrows are missing or too faint in preview (contrast {ren_brow_c:.1f} vs ref {ref_brow_c:.1f}); use a card-backed brow preset."})
    elif brow_eff_err > 6.5:
        tone = "too dark" if brow_contrast_err > 4.0 else ("too pale" if brow_contrast_err < -4.0 else "off-hue")
        actions.append({"severity": brow_eff_err * 0.45, "feature": "eyebrow_color", "delta_e": round(brow_eff_err, 2),
                        "action": f"Eyebrows are {tone} (contrast {ren_brow_c:.1f} vs ref {ref_brow_c:.1f}, err {brow_contrast_err:+.1f} L*, chroma dE {brow_de_ab:.1f})."})
    if nape_flare_err > 12.0:
        actions.append({"severity": nape_flare_err * 0.3, "feature": "hair_nape_flare", "delta_mm": nape_flare_err,
                        "action": f"Hair silhouette flares +{nape_flare_err:.1f} mm wider behind the neck than reference."})
    actions.sort(key=lambda a: -a["severity"])

    # Compute overall composite geometric score (mean RMS across key regions in mm)
    key_rms = [v["rms_mm"] for v in group_rms.values() if v["rms_mm"] is not None]
    if side_rep:
        key_rms.append(side_rep["overall_rms_mm"])
    composite_mm = round(float(np.mean(key_rms)), 2)

    report = {
        "canonical_ipd_mm": 63.0,
        "composite_geometric_rms_mm": composite_mm,
        "mean_skin_chroma_de": mean_skin_chroma,
        "front_curve_groups": group_rms,
        "eyes": eye_rep,
        "mouth": mouth_rep,
        "silhouette": silhouette_rep,
        "forehead": forehead_rep,
        "eyebrows": eyebrow_rep,
        "hair_nape": nape_rep,
        "side_profile": side_rep,
        "colorimetry": color_rep,
        "per_curve": curve_report,
        "corrective_actions": actions,
    }
    pathlib.Path(out_report_path).write_text(json.dumps(report, indent=2) + "\n")

    # ------------------------------------------------------------------
    # 6. Render 3-Panel Diagnostic Figure (review_visual.png)
    # ------------------------------------------------------------------
    W, H = ren_rgb.shape[1], ren_rgb.shape[0]
    p1 = Image.fromarray(ren_rgb.copy())
    d1 = ImageDraw.Draw(p1)
    # Draw cyan reference curves mapped into render coords & red render curves
    for k, pts_ref in ref_curves.items():
        if k not in ren_curves:
            continue
        pr = cm.map_ref_to_render_pixels(np.asarray(pts_ref), ref_curves, ren_curves)
        pn = np.asarray(ren_curves[k])
        for i in range(len(pr) - 1):
            d1.line([(pr[i, 0], pr[i, 1]), (pr[i + 1, 0], pr[i + 1, 1])], fill=(0, 240, 255), width=2)
        for i in range(len(pn) - 1):
            d1.line([(pn[i, 0], pn[i, 1]), (pn[i + 1, 0], pn[i + 1, 1])], fill=(255, 60, 60), width=2)
    # Draw bilateral silhouette dots (cyan = ref, red = render)
    for ym, xl_r, xr_r in zip(sil_ref["ys_mm"], sil_ref["left_mm"], sil_ref["right_mm"]):
        if -4.0 < ym < 24.0:
            continue
        pts = sim_ren["from_canon"](np.array([[xl_r, ym], [xr_r, ym]]))
        for pt in pts:
            d1.ellipse((pt[0] - 2, pt[1] - 2, pt[0] + 2, pt[1] + 2), fill=(0, 240, 255))
    # Draw chin horizontal tick
    c_ref_pt = sim_ren["from_canon"](np.array([[-18.0, sil_ref["chin_y_mm"]], [18.0, sil_ref["chin_y_mm"]]]))
    c_ren_pt = sim_ren["from_canon"](np.array([[-18.0, ren_chin_y_mm], [18.0, ren_chin_y_mm]]))
    d1.line([(c_ref_pt[0, 0], c_ref_pt[0, 1]), (c_ref_pt[1, 0], c_ref_pt[1, 1])], fill=(0, 240, 255), width=2)
    d1.line([(c_ren_pt[0, 0], c_ren_pt[0, 1]), (c_ren_pt[1, 0], c_ren_pt[1, 1])], fill=(255, 60, 60), width=2)
    d1.rectangle((8, 8, 355, 42), fill=(20, 20, 24))
    d1.text((16, 16), "FRONT METROLOGY  CYAN=Ref  RED=Unreal", fill=(240, 240, 240))

    # Panel 2: Side-profile plot (mm)
    p2 = Image.new("RGB", (W, H), (26, 28, 32))
    d2 = ImageDraw.Draw(p2)
    d2.text((16, 16), "SIDE PROFILE OVERLAY (mm, aligned at nasion)", fill=(240, 240, 240))
    d2.text((16, 36), "CYAN = Matte Clay Ref   RED = Unreal Side", fill=(180, 220, 230))
    if side_plot_data is not None:
        gy, xr_g, xn_g = side_plot_data
        # Map x_mm in [-25..+40] -> [100..W-60], y_mm in [-40..120] -> [90..H-50]
        def to_p2(xm, ym):
            px = 180.0 + (xm + 20.0) * 6.5
            py = 140.0 + (ym + 35.0) * 4.2
            return px, py
        # Draw 10 mm grid
        for xm in range(-20, 45, 10):
            x_g, _ = to_p2(xm, 0)
            d2.line([(x_g, 80), (x_g, H - 40)], fill=(45, 48, 55), width=1)
        for ym in range(-30, 120, 20):
            _, y_g = to_p2(0, ym)
            d2.line([(60, y_g), (W - 30, y_g)], fill=(45, 48, 55), width=1)
        for i in range(len(gy) - 1):
            d2.line([to_p2(xr_g[i], gy[i]), to_p2(xr_g[i + 1], gy[i + 1])], fill=(0, 240, 255), width=3)
            d2.line([to_p2(xn_g[i], gy[i]), to_p2(xn_g[i + 1], gy[i + 1])], fill=(255, 70, 70), width=3)
        d2.text((16, H - 30), f"Profile RMS: {side_rep['overall_rms_mm']:.2f} mm ({side_rep['grade']})", fill=(255, 220, 120))

    # Panel 3: Deterministic Scorecard
    p3 = Image.new("RGB", (W, H), (22, 24, 28))
    d3 = ImageDraw.Draw(p3)
    y_cur = 18
    d3.text((18, y_cur), f"DETERMINISTIC SCORECARD (IPD = 63.0 mm)", fill=(255, 255, 255)); y_cur += 26
    d3.text((18, y_cur), f"Composite Geom RMS: {composite_mm:.2f} mm | Skin Chroma dE: {mean_skin_chroma:.2f}", fill=(120, 230, 255)); y_cur += 30

    col_for = {"PASS": (80, 230, 120), "WARN": (255, 200, 70), "FAIL": (255, 85, 85), "N/A": (160, 160, 160)}
    def row(label, val_str, g):
        nonlocal y_cur
        d3.text((18, y_cur), f"{label:<22} {val_str:<20}", fill=(225, 225, 230))
        d3.text((W - 75, y_cur), f"[{g}]", fill=col_for.get(g, (200, 200, 200)))
        y_cur += 20

    d3.text((18, y_cur), "--- FRONT CONTOURS ---", fill=(140, 180, 210)); y_cur += 20
    for gname, gdata in group_rms.items():
        row(gname, f"RMS {gdata['rms_mm']} mm", gdata["grade"])
    row("eye_tilt_L / R", f"{eye_rep['l']['tilt_err_deg']:+.1f} / {eye_rep['r']['tilt_err_deg']:+.1f} deg",
        eye_rep["l"]["grade"] if abs(eye_rep["l"]["tilt_err_deg"]) >= abs(eye_rep["r"]["tilt_err_deg"]) else eye_rep["r"]["grade"])
    row("mouth_width / Y", f"{mouth_rep['width_err_mm']:+.1f} / {mouth_rep['cleft_y_err_mm']:+.1f} mm", mouth_rep["grade"])
    row("chin_vertical", f"{chin_err_mm:+.1f} mm", silhouette_rep["chin_grade"])
    for sname, sdata in sil_slices.items():
        row(f"width_{sname}", f"{sdata['width_err_mm']:+.1f} mm", sdata["grade"])
    row("forehead_height", f"{fh_err:+.1f} mm", forehead_rep["grade"])
    row("eyebrows_color", f"dE {brow_de:.1f} (dL {eyebrow_rep['dL']:+.1f})", eyebrow_rep["grade"])
    row("hair_nape_flare", f"{nape_flare_err:+.1f} mm", nape_rep["grade"])

    if side_rep:
        y_cur += 8
        d3.text((18, y_cur), "--- SIDE PROFILE DEPTH (signed mm) ---", fill=(140, 180, 210)); y_cur += 20
        for zname, zdata in side_rep["zones"].items():
            row(zname, f"{zdata['signed_err_mm']:+.1f} (RMS {zdata['rms_mm']:.1f})", zdata["grade"])

    y_cur += 8
    d3.text((18, y_cur), "--- COLORIMETRY (CIE Lab Chroma dE) ---", fill=(140, 180, 210)); y_cur += 20
    for pname, cdata in color_rep.items():
        row(pname, f"dEab {cdata['delta_e_chroma']:.1f} (dL {cdata['dL']:+.1f})", cdata["grade"])

    if actions:
        y_cur += 10
        d3.text((18, y_cur), "--- TOP CORRECTIVE ACTIONS ---", fill=(255, 190, 90)); y_cur += 20
        for act in actions[:5]:
            d3.text((18, y_cur), f"* {act['action'][:64]}", fill=(240, 210, 160))
            y_cur += 18

    sheet = Image.new("RGB", (W * 3, H))
    sheet.paste(p1, (0, 0))
    sheet.paste(p2, (W, 0))
    sheet.paste(p3, (W * 2, 0))
    sheet.save(out_visual_path)
    return report
