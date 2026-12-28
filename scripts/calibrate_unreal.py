"""Closed-loop lighting-invariant native Unreal appearance calibrator.

Compares the character's native Unreal 5.8 studio render (hs_0.png) against their flat-lit
delit reference (reference/albedo_prop.*) in canonical IPD=63mm coordinates and computes
bounded corrective updates for:
  1. Diffuse-cheek weighted Native Unreal Skin u (fairness/melanin), v (rosiness/undertone),
     and regional accents (cheeks, nose, ears, under-eye) using background-normalized skin
     lightness (dL_rel) and CIE Lab chromaticity (da, db). Heavily weights diffuse cheeks (70%)
     over specular forehead/bridge (30%) so warm/olive subjects never blow out pale while
     porcelain subjects still calibrate accurately!
  2. Automatic Lip Accent calibration (`accents.lips`: redness, saturation, lightness) from
     tracked lower-lip CIE Lab error — fixes overly pink/rosy lips deterministically!
  3. Automatic translucent porcelain Foundation overflow (ONLY when skin.u hits 0.00 and
     the subject's real cheeks are still genuinely fairer/cooler than Epic's built-in LUT floor).
  4. Automatic Reference Iris Color Matching — samples the real iris ring around both pupils
     and maps perceptual hue/chroma directly onto Epic's `T_iris_color_picker` UV coordinates!
  5. Eyebrow, Hair, Beard & Mustache Groom Melanin/Redness driven by lighting-invariant
     skin-relative contrast.

Applied natively inside scripts/unreal/conform_head.py during the conform pass (zero extra
Unreal launches!).
"""
import json, pathlib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

import camera_math as cm
import review_metrics as rm


def _sample_bg_lab(rgb_u8):
    """Median CIE Lab of the upper studio backdrop corners (top-left & top-right 8% patches)."""
    h, w = rgb_u8.shape[:2]
    bh, bw = max(12, int(h * 0.08)), max(12, int(w * 0.08))
    tl = rgb_u8[:bh, :bw].reshape(-1, 3)
    tr = rgb_u8[:bh, w - bw:].reshape(-1, 3)
    bg_srgb = np.median(np.vstack([tl, tr]), axis=0) / 255.0
    return rm.srgb_to_lab(bg_srgb)


def _sample_hair_contrast(rgb_u8, sim):
    """Sample hair color & skin-relative contrast in the upper hairline/crown band."""
    arr = rgb_u8.astype(np.float64) / 255.0
    xs = np.linspace(-26.0, 26.0, 27)
    ys = np.linspace(-92.0, -70.0, 13)
    gx, gy = np.meshgrid(xs, ys)
    pts = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
    h, w = rgb_u8.shape[:2]
    valid = (pts[:, 0] >= 2) & (pts[:, 0] < w - 2) & (pts[:, 1] >= 2) & (pts[:, 1] < h - 2)
    pts = pts[valid]
    if len(pts) < 20:
        return None
    cols = np.column_stack([map_coordinates(arr[..., ch], [pts[:, 1], pts[:, 0]], order=1, mode="nearest") for ch in range(3)])
    luma = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
    sat = cols.max(axis=1) - cols.min(axis=1)
    cand = cols[(luma < 0.72) & ((sat > 0.03) | (luma < 0.35))]
    if len(cand) < 12:
        cand = cols
    c_luma = 0.299 * cand[:, 0] + 0.587 * cand[:, 1] + 0.114 * cand[:, 2]
    hair_srgb = np.median(cand[c_luma <= np.percentile(c_luma, 35)], axis=0)
    hair_lab = rm.srgb_to_lab(hair_srgb)
    skin_lab, _ = rm.sample_patch_lab(rgb_u8, sim, -24.0, 22.0, 5.0)
    return {
        "lab": hair_lab,
        "contrast_L": float(skin_lab[0] - hair_lab[0]),
        "rel_a": float(hair_lab[1] - skin_lab[1]),
        "rel_b": float(hair_lab[2] - skin_lab[2]),
    }


def _sample_lip_center_canon(curves, sim):
    """Compute canonical (x, y) center of the lower lip from tracked curves (fallback y=58 mm)."""
    pts = []
    for k in ("crv_lip_lower_outer_l", "crv_lip_lower_outer_r", "crv_lip_lower_inner_l", "crv_lip_lower_inner_r"):
        if k in curves and len(curves[k]):
            pts.append(np.asarray(curves[k], dtype=np.float64))
    if not pts:
        return 0.0, 58.0
    c = sim["to_canon"](np.vstack(pts))
    return float(np.median(c[:, 0])), float(np.median(c[:, 1]))


def _sample_iris_uv(ref_raw_path, ref_curves, picker_path):
    """Sample real iris pigment strictly inside tracked eyelid apertures (excluding cyan grid lines)
    and map perceptual hue/chroma directly onto Epic's T_iris_color_picker UV."""
    if not picker_path or not pathlib.Path(picker_path).exists():
        return None
    from PIL import ImageDraw
    raw = np.asarray(Image.open(ref_raw_path).convert("RGB"), dtype=np.float64) / 255.0
    h, w = raw.shape[:2]

    iris_px = []
    for side in ("l", "r"):
        uk, lk = f"crv_eyelid_upper_{side}", f"crv_eyelid_lower_{side}"
        if uk not in ref_curves or lk not in ref_curves:
            continue
        up = np.asarray(ref_curves[uk], dtype=np.float64)
        lo = np.asarray(ref_curves[lk], dtype=np.float64)
        up_s = up[np.argsort(up[:, 0])]
        lo_s = lo[np.argsort(lo[:, 0])[::-1]]
        ctr = 0.5 * (up_s.mean(axis=0) + lo_s.mean(axis=0))
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).polygon([(float(p[0]), float(p[1])) for p in np.vstack([up_s, lo_s])], fill=255)
        yy, xx = np.where(np.asarray(mask) > 0)
        if len(yy) < 20:
            continue
        ew = float(np.linalg.norm(up_s[-1] - up_s[0]))
        dist = np.hypot(xx - ctr[0], yy - ctr[1])
        ring = (dist >= ew * 0.08) & (dist <= ew * 0.20)
        cols = raw[yy[ring], xx[ring]]
        is_cyan_grid = (cols[:, 0] < 0.40) & (cols[:, 1] > 0.65) & (cols[:, 2] > 0.65)
        cmax, cmin = cols.max(axis=1), cols.min(axis=1)
        sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
        keep = (~is_cyan_grid) & (cmax >= 0.14) & (cmax <= 0.68) & (sat >= 0.10)
        if np.any(keep):
            iris_px.append(cols[keep])
    if not iris_px:
        return None
    cand = np.vstack(iris_px)
    if len(cand) < 15:
        return None

    cand_sat = (cand.max(axis=1) - cand.min(axis=1)) / np.maximum(cand.max(axis=1), 1e-4)
    iris_srgb = np.median(cand[cand_sat >= np.percentile(cand_sat, 50)], axis=0)
    iris_lab = rm.srgb_to_lab(iris_srgb)

    picker_im = Image.open(picker_path).convert("RGB").resize((128, 64), Image.LANCZOS)
    p_arr = np.asarray(picker_im, dtype=np.float64) / 255.0
    ph, pw = p_arr.shape[:2]

    best_dist = 1e9
    best_u, best_v = 0.5, 0.5
    for iy in range(2, ph - 2):
        for ix in range(2, pw - 2):
            plab = rm.srgb_to_lab(p_arr[iy, ix])
            d = float(np.sqrt(0.45 * (plab[0] - iris_lab[0]) ** 2 + 2.2 * (plab[1] - iris_lab[1]) ** 2 + 2.2 * (plab[2] - iris_lab[2]) ** 2))
            if d < best_dist:
                best_dist = d
                best_u = (ix + 0.5) / pw
                best_v = (iy + 0.5) / ph

    sec_u = float(np.clip(best_u + 0.08, 0.05, 0.95))
    sec_v = float(np.clip(best_v + 0.06, 0.05, 0.95))
    mean_sat = float(np.clip((iris_srgb.max() - iris_srgb.min()) / max(iris_srgb.max(), 1e-4), 0.0, 1.0))
    ue_sat = round(float(np.clip(1.0 + mean_sat * 2.2, 1.05, 2.45)), 2)

    return {
        "primary_u": round(float(best_u), 3),
        "primary_v": round(float(best_v), 3),
        "secondary_u": round(sec_u, 3),
        "secondary_v": round(sec_v, 3),
        "saturation": ue_sat,
        "sampled_srgb": [round(float(c), 3) for c in iris_srgb],
    }


def compute_unreal_calibration(recipe_path, ref_albedo_path, render_front_path, tracked_json_path, out_calib_path, prev_calib_path=None, picker_path=None):
    """Compute bounded closed-loop updates to Unreal Skin, Lips, Iris, Foundation & Grooms."""
    rec = json.loads(pathlib.Path(recipe_path).read_text())
    prev = {}
    if prev_calib_path and pathlib.Path(prev_calib_path).exists():
        try:
            prev = json.loads(pathlib.Path(prev_calib_path).read_text())
        except Exception:
            prev = {}

    tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
    ref_curves = tracked["ref"]["curves"]
    ren_curves = tracked["render"]["curves"]

    ref_clean, _ = cm.clean_albedo_reference(ref_albedo_path)
    ren_rgb = np.asarray(Image.open(render_front_path).convert("RGB"))

    rl, rr = cm.eye_centers_from_curves(ref_curves)
    cl, cr = cm.eye_centers_from_curves(ren_curves)
    sim_ref = cm.similarity_from_eyes(rl, rr, target_ipd=63.0)
    sim_ren = cm.similarity_from_eyes(cl, cr, target_ipd=63.0)

    # Current active values (from prev pass if present, else recipe)
    cur_skin_u = float(prev.get("skin", {}).get("u", rec.get("skin", {}).get("u", 0.12)))
    cur_skin_v = float(prev.get("skin", {}).get("v", rec.get("skin", {}).get("v", 0.18)))
    cur_brow_mel = float(prev.get("eyebrows", {}).get("Melanin", rec.get("grooms", {}).get("eyebrows", {}).get("params", {}).get("Melanin", 0.55)))
    cur_brow_red = float(prev.get("eyebrows", {}).get("Redness", rec.get("grooms", {}).get("eyebrows", {}).get("params", {}).get("Redness", 0.20)))
    cur_hair_mel = float(prev.get("hair", {}).get("Melanin", rec.get("grooms", {}).get("hair", {}).get("params", {}).get("Melanin", 0.55)))
    cur_hair_red = float(prev.get("hair", {}).get("Redness", rec.get("grooms", {}).get("hair", {}).get("params", {}).get("Redness", 0.22)))
    cur_found_int = float(prev.get("foundation", {}).get("intensity", 0.0))

    # 1. Lighting-invariant Eyebrow Melanin & Redness calibration (skin-relative contrast!)
    ref_b_lab, _, ref_b_c = rm.sample_eyebrow_metrics(ref_clean, sim_ref)
    ren_b_lab, _, ren_b_c = rm.sample_eyebrow_metrics(ren_rgb, sim_ren)
    d_brow_c = float(ref_b_c - ren_b_c)  # >0 = rendered brows too pale -> increase Melanin
    d_brow_mel = float(np.clip(d_brow_c * 0.016, -0.22, 0.22))
    new_brow_mel = round(float(np.clip(cur_brow_mel + d_brow_mel, 0.18, 0.94)), 3)

    ref_skin_f, _ = rm.sample_patch_lab(ref_clean, sim_ref, 0.0, -24.0, 5.0)
    ren_skin_f, _ = rm.sample_patch_lab(ren_rgb, sim_ren, 0.0, -24.0, 5.0)
    d_brow_a = float((ref_b_lab[1] - ref_skin_f[1]) - (ren_b_lab[1] - ren_skin_f[1]))
    new_brow_red = round(float(np.clip(cur_brow_red + np.clip(d_brow_a * 0.010, -0.10, 0.10), 0.08, 0.45)), 3)

    # 2. Lighting-invariant Hair Melanin calibration
    ref_h = _sample_hair_contrast(ref_clean, sim_ref)
    ren_h = _sample_hair_contrast(ren_rgb, sim_ren)
    if ref_h and ren_h:
        d_hair_c = float(ref_h["contrast_L"] - ren_h["contrast_L"])
        d_hair_mel = float(np.clip(d_hair_c * 0.012, -0.18, 0.18))
        new_hair_mel = round(float(np.clip(cur_hair_mel + d_hair_mel, 0.15, 0.94)), 3)
        d_hair_a = float(ref_h["rel_a"] - ren_h["rel_a"])
        new_hair_red = round(float(np.clip(cur_hair_red + np.clip(d_hair_a * 0.008, -0.08, 0.08), 0.08, 0.45)), 3)
    else:
        d_hair_c = 0.0
        new_hair_mel = cur_hair_mel
        new_hair_red = cur_hair_red

    # 3. Diffuse-Cheek Weighted Background-Normalized Skin u/v + Accents + Porcelain Foundation
    #    Heavily weight diffuse cheeks (0.35 + 0.35 = 70%) over specular forehead/bridge (15% + 15% = 30%)
    #    so studio glare on the forehead never tricks warm/olive subjects into turning chalky pale!
    bg_ref = _sample_bg_lab(ref_clean)
    bg_ren = _sample_bg_lab(ren_rgb)

    patch_specs = [
        (-24.0, 22.0, 6.0, 0.35),  # left diffuse cheek
        (24.0, 22.0, 6.0, 0.35),   # right diffuse cheek
        (0.0, -24.0, 6.0, 0.15),   # center forehead
        (0.0, 14.0, 3.5, 0.15),    # nose bridge
    ]
    dLs_rel, das, dbs, wts = [], [], [], []
    ref_cheek_srgbs = []
    for xm, ym, rad, wt in patch_specs:
        lr, srgb_r = rm.sample_patch_lab(ref_clean, sim_ref, xm, ym, rad)
        ln, _ = rm.sample_patch_lab(ren_rgb, sim_ren, xm, ym, rad)
        dLs_rel.append(float((ln[0] - bg_ren[0]) - (lr[0] - bg_ref[0])))
        das.append(float(ln[1] - lr[1]))
        dbs.append(float(ln[2] - lr[2]))
        wts.append(wt)
        if wt >= 0.30:
            ref_cheek_srgbs.append(srgb_r)

    wts_arr = np.asarray(wts, dtype=np.float64)
    mean_dL_rel = float(np.sum(np.asarray(dLs_rel) * wts_arr))  # <0 = rendered cheeks genuinely darker/tanner
    mean_da = float(np.sum(np.asarray(das) * wts_arr))          # >0 = rendered skin too rosy/red
    mean_db = float(np.sum(np.asarray(dbs) * wts_arr))          # >0 = rendered skin too warm/yellow

    # Drive skin.u gently by diffuse background-normalized lightness (clamped to +-0.08/pass so a single
    # pre-conform shot never slams warm/tan skin to 0.000!)
    du = float(np.clip(mean_dL_rel * 0.011, -0.08, 0.08))
    dv = float(np.clip(-mean_da * 0.011, -0.08, 0.08))
    new_skin_u = round(float(np.clip(cur_skin_u + du, 0.00, 0.92)), 3)
    new_skin_v = round(float(np.clip(cur_skin_v + dv, 0.04, 0.92)), 3)

    # Regional accents nudge (lightness up/down cleanly based on dL_rel; damp excess redness/warmth)
    acc_light = round(float(np.clip(0.50 - mean_dL_rel * 0.012, 0.40, 0.72)), 3)
    acc_sat = round(float(np.clip(0.50 - max(0.0, mean_da + mean_db) * 0.009, 0.34, 0.56)), 3)
    acc_red = round(float(np.clip(0.50 - mean_da * 0.010, 0.36, 0.58)), 3)

    # 4. Gentle Lip Accent Calibration (softens neon-pink lips WITHOUT draining lips gray-pale!)
    lx_r, ly_r = _sample_lip_center_canon(ref_curves, sim_ref)
    lx_n, ly_n = _sample_lip_center_canon(ren_curves, sim_ren)
    lip_ref_lab, _ = rm.sample_patch_lab(ref_clean, sim_ref, lx_r, ly_r, 3.0)
    lip_ren_lab, _ = rm.sample_patch_lab(ren_rgb, sim_ren, lx_n, ly_n, 3.0)
    lip_dL = float((lip_ren_lab[0] - bg_ren[0]) - (lip_ref_lab[0] - bg_ref[0]))
    lip_da = float(lip_ren_lab[1] - lip_ref_lab[1])  # >0 = rendered lips too pink/red
    lip_db = float(lip_ren_lab[2] - lip_ref_lab[2])
    lip_red = round(float(np.clip(0.50 - lip_da * 0.014, 0.34, 0.64)), 3)
    lip_sat = round(float(np.clip(0.50 - max(0.0, lip_da - 0.35 * lip_db) * 0.012, 0.36, 0.64)), 3)
    lip_light = round(float(np.clip(0.50 - lip_dL * 0.010, 0.38, 0.62)), 3)

    # 5. Automatic Translucent Porcelain Foundation overflow:
    #    ONLY activates for genuinely porcelain-fair subjects (ref cheek L* >= 73.5) when skin.u hits floor (<= 0.02)!
    #    Never fires on warm/olive/tan subjects!
    ref_med_srgb = np.median(np.asarray(ref_cheek_srgbs, dtype=np.float64), axis=0)
    ref_cheek_L = float(rm.srgb_to_lab(ref_med_srgb)[0])
    found_lin = np.clip((ref_med_srgb ** 2.2) * np.array([1.06, 1.08, 1.12]), 0.05, 0.95)
    porcelain_deficit = max(0.0, -mean_dL_rel - 2.5) + max(0.0, mean_da + mean_db - 6.5) * 0.40
    if ref_cheek_L >= 73.5 and new_skin_u <= 0.02 and mean_dL_rel < -2.0 and porcelain_deficit > 1.5:
        step_int = float(np.clip(porcelain_deficit * 0.032, 0.08, 0.34))
        new_found_int = round(float(np.clip(cur_found_int + step_int, 0.0, 0.42)), 3)
        new_found_conc = round(float(np.clip(new_found_int * 0.70, 0.0, 0.30)), 3)
        foundation = {
            "apply": True,
            "color": [round(float(c), 4) for c in found_lin],
            "intensity": new_found_int,
            "concealer": new_found_conc,
            "roughness": 0.48,
        }
    else:
        foundation = {"apply": False, "intensity": 0.0}

    # 6. Automatic Reference Iris Color Matching (only when recipe doesn't explicitly pin primary_u/v)
    eyes_calib = None
    if "primary_u" not in rec.get("eyes", {}):
        if picker_path is None:
            cand_picker = pathlib.Path(recipe_path).resolve().parents[2] / "out/styles/iris_color_picker.png"
            if cand_picker.exists():
                picker_path = cand_picker
        eyes_calib = _sample_iris_uv(ref_albedo_path, ref_curves, picker_path)

    calib = {
        "skin": {
            "u": new_skin_u, "v": new_skin_v,
            "prev_u": cur_skin_u, "prev_v": cur_skin_v,
            "mean_dL_rel": round(mean_dL_rel, 2),
            "mean_da": round(mean_da, 2),
            "mean_db": round(mean_db, 2),
            "lip_da": round(lip_da, 2),
            "lip_db": round(lip_db, 2),
            "accents": {
                "cheeks": [acc_red, acc_sat, acc_light],
                "nose": [acc_red, acc_sat, acc_light],
                "ears": [acc_red, acc_sat, acc_light],
                "lips": [lip_red, lip_sat, lip_light],
                "under_eye": [acc_red, acc_sat, min(0.76, round(acc_light + 0.04, 3))],
            },
        },
        "foundation": foundation,
        "eyebrows": {
            "Melanin": new_brow_mel, "Redness": new_brow_red,
            "prev_Melanin": cur_brow_mel,
            "ref_contrast_L": round(ref_b_c, 1),
            "ren_contrast_L": round(ren_b_c, 1),
        },
        "hair": {
            "Melanin": new_hair_mel, "Redness": new_hair_red,
            "prev_Melanin": cur_hair_mel,
            "d_contrast_L": round(d_hair_c, 1),
        },
        "beard": {
            "Melanin": round(min(0.94, max(0.72, new_brow_mel)), 3),
            "Redness": round(new_brow_red, 3),
        },
    }
    if eyes_calib:
        calib["eyes"] = eyes_calib

    pathlib.Path(out_calib_path).write_text(json.dumps(calib, indent=2) + "\n")
    return calib
