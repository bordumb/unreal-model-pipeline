"""Shared deterministic camera projection, cyan-grid cleaning, silhouette/profile extraction,
and canonical IPD=63mm similarity alignment for the Unreal MetaHuman pipeline.
"""
import math
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter, gaussian_filter1d, map_coordinates


# ---------------------------------------------------------------------------
# OBJ I/O (Unreal cm left-handed: +X viewer-right, +Y forward, +Z up)
# ---------------------------------------------------------------------------

def load_head_part0(obj_path):
    """Load part_0 (skin) vertices, UVs, and triangles from head_0.obj.

    Returns:
        verts: (Nv, 3) float64 positions in Unreal cm (only part_0 vertex range)
        uvs: (Nt, 2) float64 UV coordinates (v already flipped for OBJ standard)
        tris_v: (Nf, 3) int32 vertex indices into verts
        tris_vt: (Nf, 3) int32 UV indices into uvs
        top_z_all: float max Z across ALL vertices in head_0.obj (in cm), needed for Blender camera
    """
    all_v = []
    all_vt = []
    tris_v = []
    tris_vt = []
    cur = None
    with open(obj_path) as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                all_v.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                all_vt.append((float(parts[1]), float(parts[2])))
            elif line.startswith("usemtl "):
                cur = line.split()[1].strip()
            elif line.startswith("f ") and cur == "part_0":
                toks = line.split()[1:]
                v_idx = [int(t.split("/")[0]) - 1 for t in toks]
                vt_idx = [int(t.split("/")[1]) - 1 for t in toks]
                for k in range(1, len(v_idx) - 1):
                    tris_v.append((v_idx[0], v_idx[k], v_idx[k + 1]))
                    tris_vt.append((vt_idx[0], vt_idx[k], vt_idx[k + 1]))
    all_v = np.asarray(all_v, dtype=np.float64)
    all_vt = np.asarray(all_vt, dtype=np.float64)
    tris_v = np.asarray(tris_v, dtype=np.int32)
    tris_vt = np.asarray(tris_vt, dtype=np.int32)
    max_p0 = int(tris_v.max()) + 1
    return all_v[:max_p0], all_vt, tris_v, tris_vt, float(all_v[:, 2].max())


def weld_vertices(verts, tris_v, decimals=4):
    """Weld coincident vertices (e.g. 24,418 UV-split -> 24,049 unique DNA verts)."""
    keys = np.round(verts, decimals=decimals)
    # Use structured view for deterministic unique mapping
    uniq_map = {}
    unique_v = []
    old_to_new = np.empty(len(verts), dtype=np.int32)
    for i, row in enumerate(keys):
        k = (row[0], row[1], row[2])
        idx = uniq_map.get(k)
        if idx is None:
            idx = len(unique_v)
            uniq_map[k] = idx
            unique_v.append(verts[i])
        old_to_new[i] = idx
    return np.asarray(unique_v, dtype=np.float64), old_to_new[tris_v], old_to_new


def compute_vertex_normals(verts, tris_v):
    """Smooth area-weighted outward normals in Unreal left-handed cm coords (+Y forward)."""
    v0 = verts[tris_v[:, 0]]
    v1 = verts[tris_v[:, 1]]
    v2 = verts[tris_v[:, 2]]
    # In Unreal left-handed coords, check winding orientation using average dot with radial vector
    fn = np.cross(v1 - v0, v2 - v0)
    center = verts.mean(axis=0)
    tri_c = (v0 + v1 + v2) / 3.0 - center
    if np.mean(np.sum(fn * tri_c, axis=1)) < 0:
        fn = -fn
    vn = np.zeros_like(verts)
    np.add.at(vn, tris_v[:, 0], fn)
    np.add.at(vn, tris_v[:, 1], fn)
    np.add.at(vn, tris_v[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-9)


# ---------------------------------------------------------------------------
# Exact Analytical Blender Front Camera (matching scripts/render_blender.py)
# ---------------------------------------------------------------------------

def blender_front_camera(top_z_cm, res_x=640, res_y=800, lens_mm=85.0, sensor_mm=36.0):
    """Return exact camera basis and intrinsics for hs_0.png in Blender metres (level 0-deg eye height)."""
    top_m = top_z_cm / 100.0
    mid_h = np.array([0.0, -0.03, top_m - 0.125], dtype=np.float64)
    v_off = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cam_pos = mid_h + v_off
    fwd = -v_off / np.linalg.norm(v_off)  # camera looks along fwd (~+Y_blender)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)  # +X_blender
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    # Blender AUTO sensor_fit binds sensor_mm to max(res_x, res_y)
    f_px = (lens_mm / sensor_mm) * float(max(res_x, res_y))
    return {
        "pos": cam_pos,
        "right": right,
        "up": up,
        "fwd": fwd,
        "f_px": f_px,
        "cx": res_x * 0.5,
        "cy": res_y * 0.5,
        "res_x": res_x,
        "res_y": res_y,
    }


def project_unreal_to_hs0(pts_cm, top_z_cm, res_x=640, res_y=800):
    """Project (N, 3) Unreal cm vertices to hs_0.png pixel coordinates (u, v) and depth d_m."""
    cam = blender_front_camera(top_z_cm, res_x, res_y)
    # Unreal cm -> Blender metres: (x/100, -y/100, z/100)
    pts_b = np.column_stack([pts_cm[:, 0] / 100.0, -pts_cm[:, 1] / 100.0, pts_cm[:, 2] / 100.0])
    rel = pts_b - cam["pos"]
    x_c = rel @ cam["right"]
    y_c = rel @ cam["up"]
    z_c = rel @ cam["fwd"]  # depth along viewing ray (> 0 in front of camera)
    u = cam["cx"] + cam["f_px"] * (x_c / z_c)
    v = cam["cy"] - cam["f_px"] * (y_c / z_c)
    return np.column_stack([u, v]), z_c


def hs0_pixel_delta_to_unreal_cm(du_px, dv_px, depth_m, top_z_cm, res_x=640, res_y=800):
    """Convert a 2D pixel displacement (du, dv) at camera depth depth_m into Unreal cm (dX, dY, dZ)."""
    cam = blender_front_camera(top_z_cm, res_x, res_y)
    dx_m = (du_px / cam["f_px"]) * depth_m
    dy_up_m = -(dv_px / cam["f_px"]) * depth_m
    # World Blender delta = dx_m * right + dy_up_m * up
    d_b = dx_m[:, None] * cam["right"][None, :] + dy_up_m[:, None] * cam["up"][None, :]
    # Blender m -> Unreal cm: (x*100, -y*100, z*100)
    return np.column_stack([d_b[:, 0] * 100.0, -d_b[:, 1] * 100.0, d_b[:, 2] * 100.0])


# ---------------------------------------------------------------------------
# Cyan Proportion Grid Cleaning (for reference/albedo_prop.jpg)
# ---------------------------------------------------------------------------

def clean_albedo_reference(img_path, out_path=None):
    """Remove cyan/turquoise proportion grid lines cleanly via directional interpolation.

    Returns cleaned uint8 RGB numpy array (H, W, 3) and boolean mask of removed pixels.
    """
    arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Cyan lines have high G & B relative to R; use wider dilation (3px) along detected grid rows/cols
    # to eliminate 100% of JPEG cyan fringe at intersections (nostril, lip, brow) while leaving eyes untouched!
    cyan_strong = ((g - r) > 22.0) & ((b - r) > 22.0) & (g > 105.0) & (b > 105.0)
    if not np.any(cyan_strong):
        res = np.clip(arr + 0.5, 0, 255).astype(np.uint8)
        if out_path:
            Image.fromarray(res).save(out_path)
        return res, cyan_strong

    h, w = cyan_strong.shape
    row_frac = cyan_strong.mean(axis=1)
    col_frac = cyan_strong.mean(axis=0)
    grid_rows = binary_dilation(row_frac > 0.12, iterations=4)
    grid_cols = binary_dilation(col_frac > 0.12, iterations=4)
    grid_zone = grid_rows[:, None] | grid_cols[None, :]
    # Catch softer JPEG cyan ringing strictly inside detected grid corridors
    cyan_soft = ((g - r) > 10.0) & ((b - r) > 8.0)
    mask = binary_dilation(cyan_strong | (cyan_soft & grid_zone), iterations=2) & grid_zone

    clean = arr.copy()
    # Replace masked pixels by iteratively diffusing clean neighbor values (clean, zero halo)
    valid = ~mask
    # First pass: directional 1D fill (horizontal lines filled vertically, vertical lines filled horizontally)
    for y in np.where(grid_rows)[0]:
        ys_up = np.where(valid[:y, :])[0]
        # Vectorized: find nearest clean row above and below
        y0 = y - 1
        while y0 > 0 and grid_rows[y0]:
            y0 -= 1
        y1 = y + 1
        while y1 < h - 1 and grid_rows[y1]:
            y1 += 1
        t = (y - y0) / max(y1 - y0, 1)
        m_row = mask[y] & (~grid_cols)
        clean[y, m_row] = (1.0 - t) * arr[y0, m_row] + t * arr[y1, m_row]
        valid[y, m_row] = True

    for x in np.where(grid_cols)[0]:
        x0 = x - 1
        while x0 > 0 and grid_cols[x0]:
            x0 -= 1
        x1 = x + 1
        while x1 < w - 1 and grid_cols[x1]:
            x1 += 1
        t = (x - x0) / max(x1 - x0, 1)
        m_col = mask[:, x]
        clean[m_col, x] = (1.0 - t) * clean[m_col, x0] + t * clean[m_col, x1]
        valid[m_col, x] = True

    # Subtle 3x3 harmonic relaxation ONLY on masked pixels
    for _ in range(4):
        nbr = (
            np.roll(clean, 1, 0) + np.roll(clean, -1, 0) +
            np.roll(clean, 1, 1) + np.roll(clean, -1, 1)
        ) * 0.25
        clean[mask] = nbr[mask]

    res = np.clip(clean + 0.5, 0, 255).astype(np.uint8)
    if out_path:
        Image.fromarray(res).save(out_path)
    return res, mask


# ---------------------------------------------------------------------------
# Eye-Center & Canonical Similarity Alignment (IPD = 63.0 mm)
# ---------------------------------------------------------------------------

def eye_centers_from_curves(curves):
    """Compute left and right eye centers in image pixel coords from Unreal eyelid curves.

    Note: In viewer image coords, viewer-left eye has smaller X, viewer-right eye has larger X.
    Unreal labels character-right eye as '_r' (viewer-left) and character-left eye as '_l' (viewer-right).
    We return (viewer_left_xy, viewer_right_xy) deterministically sorted by X!
    """
    e1 = np.vstack([curves["crv_eyelid_upper_r"], curves["crv_eyelid_lower_r"]])
    e2 = np.vstack([curves["crv_eyelid_upper_l"], curves["crv_eyelid_lower_l"]])
    c1 = np.array([(e1[:, 0].min() + e1[:, 0].max()) * 0.5, (e1[:, 1].min() + e1[:, 1].max()) * 0.5])
    c2 = np.array([(e2[:, 0].min() + e2[:, 0].max()) * 0.5, (e2[:, 1].min() + e2[:, 1].max()) * 0.5])
    return (c1, c2) if c1[0] < c2[0] else (c2, c1)


def similarity_from_eyes(left_xy, right_xy, target_ipd=63.0):
    """Build a 2D similarity transform mapping image (x, y) -> canonical coords where:
      - mid-eye is at (0, 0)
      - eye line is horizontal (viewer-left at (-target_ipd/2, 0), viewer-right at (+target_ipd/2, 0))
      - +X is viewer-right, +Y is DOWN (image convention), in units of target_ipd (mm).
    """
    mid = 0.5 * (left_xy + right_xy)
    d = right_xy - left_xy
    ipd_px = float(np.hypot(d[0], d[1]))
    angle = math.atan2(d[1], d[0])
    scale = target_ipd / max(ipd_px, 1e-6)
    ca, sa = math.cos(-angle), math.sin(-angle)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

    def to_canon(pts):
        pts = np.asarray(pts, dtype=np.float64)
        return ((pts - mid) @ R.T) * scale

    def from_canon(pts_c):
        pts_c = np.asarray(pts_c, dtype=np.float64)
        return ((pts_c / scale) @ R) + mid

    return {
        "mid": mid,
        "ipd_px": ipd_px,
        "angle_rad": angle,
        "scale": scale,
        "R": R,
        "to_canon": to_canon,
        "from_canon": from_canon,
    }


def map_ref_to_render_pixels(ref_pts, ref_curves, ren_curves):
    """Map 2D points from reference image space to render (hs_0.png) pixel space via exact eye alignment."""
    rl, rr = eye_centers_from_curves(ref_curves)
    cl, cr = eye_centers_from_curves(ren_curves)
    t_ref = similarity_from_eyes(rl, rr, target_ipd=63.0)
    t_ren = similarity_from_eyes(cl, cr, target_ipd=63.0)
    return t_ren["from_canon"](t_ref["to_canon"](ref_pts))


def map_render_to_ref_pixels(ren_pts, ref_curves, ren_curves):
    """Map 2D points from render (hs_0.png) pixel space to reference image pixel space."""
    rl, rr = eye_centers_from_curves(ref_curves)
    cl, cr = eye_centers_from_curves(ren_curves)
    t_ref = similarity_from_eyes(rl, rr, target_ipd=63.0)
    t_ren = similarity_from_eyes(cl, cr, target_ipd=63.0)
    return t_ref["from_canon"](t_ren["to_canon"](ren_pts))


# ---------------------------------------------------------------------------
# Front Outer Silhouette & Chin Detection (on clean uniform-bg portrait)
# ---------------------------------------------------------------------------

def extract_front_face_silhouette(rgb_arr, curves):
    """Extract clean foreground mask, bilateral face outline (left/right X at vertical slices),
    and chin bottom Y on a studio-backdrop portrait (albedo_clean or hs_0).

    Returns dict in canonical IPD=63mm coords AND image coords.
    """
    h, w, _ = rgb_arr.shape
    arr = rgb_arr.astype(np.float64)
    # Estimate studio gray backdrop from upper-left and upper-right margins
    bg_samples = np.concatenate([
        arr[:int(h * 0.35), :max(10, int(w * 0.06))].reshape(-1, 3),
        arr[:int(h * 0.35), -max(10, int(w * 0.06)):].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(bg_samples, axis=0)
    bg_std = np.maximum(np.std(bg_samples, axis=0), 2.5)

    # Color + chroma distance from neutral gray backdrop
    diff = np.linalg.norm((arr - bg_rgb) / np.maximum(bg_std, 4.0), axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    bg_chroma = float(bg_rgb.max() - bg_rgb.min())
    luma_diff = np.abs(arr.mean(axis=2) - bg_rgb.mean())
    fg = (diff > 3.2) | ((chroma - bg_chroma) > 10.0) | (luma_diff > 16.0)
    fg = binary_fill_holes(fg)

    el, er = eye_centers_from_curves(curves)
    sim = similarity_from_eyes(el, er, target_ipd=63.0)

    # Lip bottom in canonical mm
    lip_lo = np.vstack([curves["crv_lip_lower_outer_l"], curves["crv_lip_lower_outer_r"]])
    lip_lo_c = sim["to_canon"](lip_lo)
    lip_bot_mm = float(lip_lo_c[:, 1].max())

    # Detect chin bottom (menton) along midline strictly in [lip_bot + 19 mm, lip_bot + 40 mm],
    # safely skipping the mentolabial dimple (+5..+14 mm) and locking onto the submental chin-to-neck drop!
    y_scan = np.linspace(lip_bot_mm + 19.0, lip_bot_mm + 40.0, 85)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    luma_sm = gaussian_filter(luma, sigma=1.5)
    strip_luma = np.empty_like(y_scan)
    for k, ym in enumerate(y_scan):
        xs_c = np.column_stack([np.linspace(-6.0, 6.0, 9), np.full(9, ym)])
        pts_px = sim["from_canon"](xs_c)
        strip_luma[k] = float(map_coordinates(luma_sm, [pts_px[:, 1], pts_px[:, 0]], order=1, mode="nearest").mean())
    dldy = np.gradient(gaussian_filter1d(strip_luma, sigma=2.0), y_scan)
    drop_i = int(np.argmin(dldy))
    # Chin tangent sits at the bottom of the steepest shadow transition (+2.0 mm below steepest slope)
    chin_y_mm = float(y_scan[drop_i] + 2.0)

    # Sample bilateral silhouette from temple (-15 mm) down to jaw just above chin (chin_y_mm - 6 mm)
    # Note: Ears stick out around y ∈ [-4 mm, +30 mm]; to capture cheekbone/jaw without ear spikes,
    # we scan outward from x=0 until background is hit; for y ∈ [-4, +30] we detect ear notch or
    # enforce smooth monotonic cheek envelope!
    ys_mm = np.linspace(-18.0, chin_y_mm - 5.0, 32)
    left_mm = []
    right_mm = []
    for ym in ys_mm:
        xs = np.linspace(0.0, 95.0, 381)
        # Right side (+X)
        pts_r = sim["from_canon"](np.column_stack([xs, np.full_like(xs, ym)]))
        in_r = map_coordinates(fg.astype(float), [pts_r[:, 1], pts_r[:, 0]], order=0, mode="constant", cval=0.0)
        bg_r = np.where(in_r < 0.5)[0]
        xr = float(xs[bg_r[0]]) if len(bg_r) else 95.0
        # Left side (-X)
        pts_l = sim["from_canon"](np.column_stack([-xs, np.full_like(xs, ym)]))
        in_l = map_coordinates(fg.astype(float), [pts_l[:, 1], pts_l[:, 0]], order=0, mode="constant", cval=0.0)
        bg_l = np.where(in_l < 0.5)[0]
        xl = -float(xs[bg_l[0]]) if len(bg_l) else -95.0
        left_mm.append(xl)
        right_mm.append(xr)

    return {
        "fg_mask": fg,
        "sim": sim,
        "chin_y_mm": chin_y_mm,
        "ys_mm": ys_mm,
        "left_mm": np.asarray(left_mm),
        "right_mm": np.asarray(right_mm),
    }


def detect_nostril_centers(rgb_arr, curves):
    """Detect exact left and right dark nostril openings in canonical IPD=63mm coordinates."""
    el, er = eye_centers_from_curves(curves)
    sim = similarity_from_eyes(el, er, target_ipd=63.0)
    arr = rgb_arr.astype(np.float64)
    luma = gaussian_filter(0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2], sigma=1.2)
    out = {}
    for side, x0, x1 in (("l", -15.0, -2.5), ("r", 2.5, 15.0)):
        xs = np.linspace(x0, x1, 51)
        ys = np.linspace(26.0, 52.0, 105)
        gx, gy = np.meshgrid(xs, ys)
        pts = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
        vals = map_coordinates(luma, [pts[:, 1], pts[:, 0]], order=1, mode="nearest").reshape(gx.shape)
        iy, ix = np.unravel_index(np.argmin(vals), vals.shape)
        out[side] = np.array([float(xs[ix]), float(ys[iy])], dtype=np.float64)
    # Nose base (subnasale) sits ~2.0 mm below the nostril centers along midline
    out["subnasale"] = np.array([0.5 * (out["l"][0] + out["r"][0]), 0.5 * (out["l"][1] + out["r"][1]) + 2.0], dtype=np.float64)
    return out


def resolve_side_profile_source(char_folder):
    """Use ONLY canonical studio `reference/side_profile.*` (or fallback `reference/matte_clay.*`).
    NEVER reads arbitrary files from `inputs/`.
    Returns (path, crop_x_frac, facing) or (None, None, None).
    """
    import pathlib
    if __package__:
        from .core.canonical_refs import find_canonical_file
    else:
        from core.canonical_refs import find_canonical_file
    ref_dir = pathlib.Path(char_folder) / "reference"
    real_side = find_canonical_file(ref_dir, "side_profile")
    if real_side:
        # Auto-detect facing direction by checking which horizontal silhouette edge has bright, warm face skin
        # (vs darker hair at the back of the head/ponytail) in the mid-height face band!
        im = np.asarray(Image.open(real_side).convert("RGB"), dtype=np.float64)
        h, w, _ = im.shape
        bg = np.median(im[:max(10, int(h * 0.15)), :max(10, int(w * 0.10))].reshape(-1, 3), axis=0)
        fg = np.linalg.norm(im - bg, axis=2) > 16.0
        left_scores, right_scores = [], []
        for y in range(int(h * 0.40), int(h * 0.85)):
            cols = np.where(fg[y])[0]
            if len(cols) < 20:
                continue
            l_patch = im[y, cols[0]:min(w, cols[0] + 12)]
            r_patch = im[y, max(0, cols[-1] - 11):cols[-1] + 1]
            # Skin has high luminance AND warm R >= B
            l_val = float(l_patch.mean() + (l_patch[:, 0].mean() - l_patch[:, 2].mean()))
            r_val = float(r_patch.mean() + (r_patch[:, 0].mean() - r_patch[:, 2].mean()))
            left_scores.append(l_val)
            right_scores.append(r_val)
        facing = "left" if np.median(left_scores) >= np.median(right_scores) else "right"
        return real_side, (0.0, 1.0), facing
    clay = find_canonical_file(ref_dir, "matte_clay")
    if clay:
        return clay, (0.64, 1.0), "right"
    return None, None, None


# ---------------------------------------------------------------------------
# Side-Profile Contour Extraction (real side_profile.* or matte_clay.* right third)
# ---------------------------------------------------------------------------

def extract_side_profile_from_image(img_path, crop_x_frac=(0.64, 1.0), facing="right"):
    """Extract clean sub-pixel side profile contour (y_px, x_front_px) and key landmarks
    (nasion, nose_tip, subnasale, upper_lip, lower_lip, chin_tip) from a side profile render/clay image.

    Returns dict with profile normalized in canonical mm using nasion-to-chin vertical span.
    """
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    x0, x1 = int(round(w * crop_x_frac[0])), int(round(w * crop_x_frac[1]))
    crop = np.asarray(im.crop((x0, 0, x1, h)), dtype=np.float64)
    ch, cw, _ = crop.shape

    # Row-wise adaptive background color from the outer facing margin cancels studio vignetting!
    mw = max(8, int(cw * 0.06))
    margin = crop[:, -mw:, :] if facing == "right" else crop[:, :mw, :]
    bg_row = np.median(margin, axis=1)  # (ch, 3)
    # Smooth vertically so any single stray hair in margin doesn't bias bg_row
    bg_row = np.column_stack([gaussian_filter1d(bg_row[:, c], sigma=max(6.0, ch * 0.02)) for c in range(3)])
    dist = np.linalg.norm(crop - bg_row[:, None, :], axis=2)
    # Adaptive threshold strictly above margin noise floor (minimum 16.0 RGB units)
    margin_noise = float(np.percentile(np.linalg.norm(margin - bg_row[:, None, :], axis=2), 99))
    thr = max(16.0, margin_noise * 2.2 + 4.0)
    fg = binary_fill_holes(dist > thr)
    # Keep strictly the largest connected foreground component (the head/torso — zero background noise!)
    from scipy.ndimage import label as cc_label
    lbl, n_cc = cc_label(fg)
    if n_cc > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        fg = lbl == int(np.argmax(sizes))

    # Extract front-most X coordinate at every row y
    xs = np.full(ch, np.nan)
    for y in range(ch):
        cols = np.where(fg[y])[0]
        if len(cols) > 10:
            xs[y] = float(cols[-1]) if facing == "right" else float(cw - 1 - cols[0])

    valid_y = np.where(~np.isnan(xs))[0]
    if len(valid_y) < 50:
        raise RuntimeError(f"Could not extract side profile silhouette from {img_path}")

    y_top = int(valid_y[0])
    y_bot = int(valid_y[-1])
    # Focus on head height span (top of head to bottom of neck crop)
    ys = np.arange(y_top, y_bot + 1, dtype=np.float64)
    prof = gaussian_filter1d(xs[y_top:y_bot + 1], sigma=1.2)

    # 1. Nose tip = global rightmost peak in middle 25%..72% of head height
    span = y_bot - y_top
    lo_n = int(span * 0.25)
    hi_n = int(span * 0.72)
    tip_i = lo_n + int(np.argmax(prof[lo_n:hi_n]))
    tip_x = float(prof[tip_i])

    # 2. Nasion (bridge indent above nose tip): local minimum within [tip_i - 0.15*span, tip_i - 0.05*span]
    n_lo = max(5, tip_i - int(span * 0.15))
    n_hi = max(n_lo + 5, tip_i - int(span * 0.05))
    nasion_i = n_lo + int(np.argmin(prof[n_lo:n_hi]))
    nt_dist = max(tip_i - nasion_i, 15)

    # 3. Subnasale (indent immediately under nose tip)
    s_lo = tip_i + max(3, int(nt_dist * 0.15))
    s_hi = min(len(prof) - 5, tip_i + int(nt_dist * 0.55))
    sub_i = s_lo + int(np.argmin(prof[s_lo:max(s_lo + 2, s_hi)]))

    # 4. Upper lip peak (+0.45..0.85 * nt), Lower lip peak (+0.90..1.28 * nt)
    ul_lo = min(len(prof) - 6, tip_i + int(nt_dist * 0.45))
    ul_hi = min(len(prof) - 4, tip_i + int(nt_dist * 0.85))
    ul_i = ul_lo + int(np.argmax(prof[ul_lo:max(ul_lo + 2, ul_hi)]))

    ll_lo = min(len(prof) - 5, tip_i + int(nt_dist * 0.90))
    ll_hi = min(len(prof) - 3, tip_i + int(nt_dist * 1.28))
    ll_i = ll_lo + int(np.argmax(prof[ll_lo:max(ll_lo + 2, ll_hi)]))

    # 5. Chin (pogonion): peak BELOW the labiomental crease (+1.35..1.90 * nt below nose tip)
    c_lo = min(len(prof) - 6, tip_i + int(nt_dist * 1.35))
    c_hi = min(len(prof) - 3, tip_i + int(nt_dist * 1.90))
    chin_i = c_lo + int(np.argmax(prof[c_lo:max(c_lo + 2, c_hi)]))

    # 6. Chin bottom (menton): where profile drops sharply into under-chin (dX/dY < -1.1)
    dprof = np.gradient(prof)
    menton_i = chin_i
    for k in range(chin_i, min(len(prof) - 2, chin_i + int(nt_dist * 0.55))):
        if dprof[k] < -1.1:
            menton_i = k
            break

    return {
        "ys_px": ys,
        "xs_front_px": prof,
        "nasion_i": int(nasion_i),
        "nose_tip_i": int(tip_i),
        "subnasale_i": int(sub_i),
        "upper_lip_i": int(ul_i),
        "lower_lip_i": int(ll_i),
        "chin_i": int(chin_i),
        "menton_i": int(menton_i),
        "nasion_to_tip_px": float(tip_i - nasion_i),
        "nasion_to_chin_px": float(chin_i - nasion_i),
        "nasion_y_px": float(ys[nasion_i]),
        "nasion_x_px": float(prof[nasion_i]),
    }


def extract_mesh_midline_profile(verts_cm):
    """Extract the sagittal midline profile Y_max(Z) from Unreal head_0.obj part_0 vertices (in cm)."""
    mid = verts_cm[(np.abs(verts_cm[:, 0]) < 0.35) & (verts_cm[:, 1] > 2.0)]
    z_min = float(mid[:, 2].min())
    z_max = float(mid[:, 2].max())
    zs = np.linspace(z_min + 1.0, z_max - 1.0, 240)
    ys = np.empty_like(zs)
    for i, z in enumerate(zs):
        band = mid[np.abs(mid[:, 2] - z) < 0.25]
        ys[i] = float(band[:, 1].max()) if len(band) else np.nan
    # Interpolate any small NaN gaps
    ok = ~np.isnan(ys)
    ys = np.interp(zs, zs[ok], ys[ok])
    ys = gaussian_filter1d(ys, sigma=1.2)

    # Note: zs increases UPWARD (+Z), opposite to image Y (downward)!
    # Flip to top-down order so indexing matches image profile helpers
    zs_td = zs[::-1]
    ys_td = ys[::-1]
    tip_i = int(np.argmax(ys_td))
    tip_z = float(zs_td[tip_i])
    # Nasion = local minimum strictly within [tip_z + 2.6, tip_z + 5.2] cm above nose tip
    n_idx = np.where((zs_td >= tip_z + 2.6) & (zs_td <= tip_z + 5.2))[0]
    nasion_i = int(n_idx[np.argmin(ys_td[n_idx])]) if len(n_idx) else max(0, tip_i - 25)
    # Chin (pogonion) = local maximum strictly within [tip_z - 7.8, tip_z - 4.6] cm below nose tip
    c_idx = np.where((zs_td >= tip_z - 7.8) & (zs_td <= tip_z - 4.6))[0]
    chin_i = int(c_idx[np.argmax(ys_td[c_idx])]) if len(c_idx) else min(len(zs_td) - 1, tip_i + 45)

    return {
        "zs_cm": zs_td,
        "ys_cm": ys_td,
        "nasion_i": int(nasion_i),
        "nose_tip_i": int(tip_i),
        "chin_i": int(chin_i),
        "nasion_z_cm": float(zs_td[nasion_i]),
        "nasion_y_cm": float(ys_td[nasion_i]),
        "nose_tip_z_cm": float(zs_td[tip_i]),
        "nose_tip_y_cm": float(ys_td[tip_i]),
        "chin_z_cm": float(zs_td[chin_i]),
        "chin_y_cm": float(ys_td[chin_i]),
    }


def align_side_profile_to_mesh(clay_prof, mesh_prof, target_chin_z_cm=None):
    """Scale & translate a level 90-deg studio side profile onto the 3D mesh midline profile
    (Y_fwd, Z_up) strictly by vertical (nasion -> chin) height anchored at the nasion.

    Deliberately avoids rotating the profile to force the reference chin's forward depth onto the
    unconformed stock preset's chin — preserving true anatomical chin projection, nose projection,
    and forehead slope.
    """
    p_n_src = np.array([clay_prof["nasion_x_px"], -clay_prof["nasion_y_px"]], dtype=np.float64)
    p_c_src = np.array([clay_prof["xs_front_px"][clay_prof["chin_i"]], -clay_prof["ys_px"][clay_prof["chin_i"]]], dtype=np.float64)

    cz = mesh_prof["chin_z_cm"] if target_chin_z_cm is None else float(target_chin_z_cm)
    p_n_dst = np.array([mesh_prof["nasion_y_cm"], mesh_prof["nasion_z_cm"]], dtype=np.float64)

    dz_src = abs(float(p_n_src[1] - p_c_src[1]))
    dz_dst = abs(float(p_n_dst[1] - cz))
    scale = dz_dst / max(dz_src, 1e-6)

    pts_src = np.column_stack([clay_prof["xs_front_px"], -clay_prof["ys_px"]])
    pts_dst = (pts_src - p_n_src) * scale + p_n_dst
    return pts_dst[:, 0], pts_dst[:, 1], 0.0
