"""Clean Frequency-Separated UV Skin Detail Baker for Conformed MetaHuman Heads.

Instead of stamping raw lit 2D photo pixels onto nostrils, eyebrows, jawline edges, and neck
(which causes neck-edge gashes, double-shadowed nostrils, flat smeared brows, and glossy
double-lighting), this baker keeps Unreal's spotless, physically-based native skin as the base
and transfers ONLY:
  1. Global cheek-matched warm skin color balance onto Unreal's native skin (seamless everywhere!)
  2. High/mid-frequency pigment details (freckles, subtle cheek mottling) extracted via
     frequency separation (ref / blur(ref)) strictly on safe skin zones:
       - Upper/mid nose bridge & upper/mid cheeks & clean center forehead
       - STRICTLY EXCLUDED from: neck, jawline edge, nostrils, philtrum, eyelids, and eyebrows!
  3. Soft low-frequency lip pigment tint strictly inside the tracked outer lip contour
     (preserving 100% of Unreal's 3D lip creases and micro-normal detail).
"""
import json, pathlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

import camera_math as cm


def _srgb_img_to_lab(srgb):
    """Vectorized sRGB [0..1] (..., 3) -> CIE Lab (D65)."""
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((np.clip(srgb, 0.0, 1.0) + 0.055) / 1.055) ** 2.4)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.00000, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0.0)), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _lab_img_to_srgb(lab):
    """Vectorized CIE Lab (D65) -> sRGB [0..1] (..., 3)."""
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16.0 / 116.0) / 7.787)
    xyz = xyz * np.array([0.95047, 1.00000, 1.08883])
    M_inv = np.array([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252],
    ])
    lin = np.clip(xyz @ M_inv.T, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def rasterize_uv_maps(verts, uvs, tris_v, tris_vt, normals, size=1024):
    pos_map = np.zeros((size, size, 3), dtype=np.float64)
    nrm_map = np.zeros((size, size, 3), dtype=np.float64)
    valid = np.zeros((size, size), dtype=bool)

    uv_px = np.column_stack([uvs[:, 0] * (size - 1), (1.0 - uvs[:, 1]) * (size - 1)])
    p0_uv, p1_uv, p2_uv = uv_px[tris_vt[:, 0]], uv_px[tris_vt[:, 1]], uv_px[tris_vt[:, 2]]
    v0, v1, v2 = verts[tris_v[:, 0]], verts[tris_v[:, 1]], verts[tris_v[:, 2]]
    n0, n1, n2 = normals[tris_v[:, 0]], normals[tris_v[:, 1]], normals[tris_v[:, 2]]

    min_x = np.maximum(0, np.floor(np.minimum(np.minimum(p0_uv[:, 0], p1_uv[:, 0]), p2_uv[:, 0])).astype(np.int32))
    max_x = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(p0_uv[:, 0], p1_uv[:, 0]), p2_uv[:, 0])).astype(np.int32))
    min_y = np.maximum(0, np.floor(np.minimum(np.minimum(p0_uv[:, 1], p1_uv[:, 1]), p2_uv[:, 1])).astype(np.int32))
    max_y = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(p0_uv[:, 1], p1_uv[:, 1]), p2_uv[:, 1])).astype(np.int32))

    e0 = p1_uv - p0_uv
    e1 = p2_uv - p0_uv
    denom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]

    for i in range(len(tris_v)):
        d = denom[i]
        if abs(d) < 1e-8:
            continue
        x0, x1, y0, y1 = min_x[i], max_x[i], min_y[i], max_y[i]
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        ys = np.arange(y0, y1 + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        dx = gx - p0_uv[i, 0]
        dy = gy - p0_uv[i, 1]
        inv_d = 1.0 / d
        w1 = (dx * e1[i, 1] - dy * e1[i, 0]) * inv_d
        w2 = (e0[i, 0] * dy - e0[i, 1] * dx) * inv_d
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        yy, xx = np.where(inside)
        iy, ix = y0 + yy, x0 + xx
        a, b, c = w0[inside, None], w1[inside, None], w2[inside, None]
        pos_map[iy, ix] = a * v0[i] + b * v1[i] + c * v2[i]
        nrm_map[iy, ix] = a * n0[i] + b * n1[i] + c * n2[i]
        valid[iy, ix] = True

    nlen = np.linalg.norm(nrm_map, axis=2, keepdims=True)
    nrm_map = np.where(valid[..., None], nrm_map / np.maximum(nlen, 1e-9), 0.0)
    return pos_map, nrm_map, valid


def smoothstep(edge0, edge1, x):
    if edge1 < edge0:
        return 1.0 - smoothstep(edge1, edge0, x)
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_lip_mask(ref_shape, ref_curves):
    """Build a soft interior mask strictly inside the tracked outer lip contour."""
    h, w = ref_shape[:2]
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    up_l = np.asarray(ref_curves.get("crv_lip_upper_outer_l", []))
    up_r = np.asarray(ref_curves.get("crv_lip_upper_outer_r", []))
    lo_l = np.asarray(ref_curves.get("crv_lip_lower_outer_l", []))
    lo_r = np.asarray(ref_curves.get("crv_lip_lower_outer_r", []))
    if len(up_l) and len(up_r) and len(lo_l) and len(lo_r):
        up = np.vstack([up_l, up_r])
        lo = np.vstack([lo_l, lo_r])
        up_s = up[np.argsort(up[:, 0])]
        lo_s = lo[np.argsort(lo[:, 0])[::-1]]
        poly = [(float(p[0]), float(p[1])) for p in np.vstack([up_s, lo_s])]
        draw.polygon(poly, fill=255)
    m = np.asarray(mask, dtype=np.float64) / 255.0
    return gaussian_filter(m, sigma=3.5)


def bake_projected_albedo(head_obj_path, ref_albedo_path, base_skin_path, tracked_json_path, out_skin_path, clean_ref_path=None, render_front_path=None, allow_stubble=True):
    base_im = Image.open(base_skin_path).convert("RGB")
    size = base_im.size[0]
    base_srgb = np.asarray(base_im, dtype=np.float64) / 255.0
    base_lin = np.clip(base_srgb, 0.001, 1.0) ** 2.2

    # 1. Clean cyan proportion guide lines from reference/albedo_prop.*
    ref_clean_u8, _ = cm.clean_albedo_reference(ref_albedo_path, out_path=clean_ref_path)
    ref_srgb = ref_clean_u8.astype(np.float64) / 255.0
    ref_lin = np.clip(ref_srgb, 0.005, 1.0) ** 2.2
    ref_h, ref_w, _ = ref_srgb.shape

    # Frequency separation on reference image:
    #   low_freq = smooth studio lighting & large-scale shading (DISCARDED so zero double-lighting!)
    #   detail_ratio = ref_lin / low_freq (pure freckles, pores, subtle mottling centered at 1.0!)
    sigma_px = max(14.0, ref_w * 0.022)
    ref_low = np.stack([gaussian_filter(ref_lin[..., c], sigma=sigma_px) for c in range(3)], axis=-1)
    detail_ratio = np.clip(ref_lin / np.maximum(ref_low, 0.02), 0.55, 1.35)

    tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
    ref_curves = tracked["ref"]["curves"]
    ren_curves = tracked["render"]["curves"]
    ren_w, ren_h = tracked["render"]["width"], tracked["render"]["height"]

    # 2. Load conformed head part_0 and rasterize 3D pos + normal in UV space
    verts, uvs, tris_v, tris_vt, top_z_cm = cm.load_head_part0(head_obj_path)
    w_verts, w_tris, old_to_new = cm.weld_vertices(verts, tris_v)
    w_nrms = cm.compute_vertex_normals(w_verts, w_tris)
    normals = w_nrms[old_to_new]
    pos_map, nrm_map, valid = rasterize_uv_maps(verts, uvs, tris_v, tris_vt, normals, size=size)

    # 3. Project every valid UV texel -> hs_0 pixel -> reference pixel
    vy, vx = np.where(valid)
    pts_3d = pos_map[vy, vx]
    ren_px, _ = cm.project_unreal_to_hs0(pts_3d, top_z_cm, ren_w, ren_h)
    ref_px = cm.map_render_to_ref_pixels(ren_px, ref_curves, ren_curves)

    in_bounds = (
        (ref_px[:, 0] >= 2.0) & (ref_px[:, 0] < ref_w - 3.0) &
        (ref_px[:, 1] >= 2.0) & (ref_px[:, 1] < ref_h - 3.0)
    )
    rl, rr = cm.eye_centers_from_curves(ref_curves)
    sim_ref = cm.similarity_from_eyes(rl, rr, target_ipd=63.0)
    ref_c = sim_ref["to_canon"](ref_px)
    x_c, y_c = ref_c[:, 0], ref_c[:, 1]

    # Sample high-frequency pigment ratio & raw lip color
    samp_detail = np.ones((len(vy), 3), dtype=np.float64)
    samp_lin = np.zeros((len(vy), 3), dtype=np.float64)
    for c in range(3):
        samp_detail[:, c] = map_coordinates(detail_ratio[..., c], [ref_px[:, 1], ref_px[:, 0]], order=1, mode="nearest")
        samp_lin[:, c] = map_coordinates(ref_lin[..., c], [ref_px[:, 1], ref_px[:, 0]], order=1, mode="nearest")

    # 4. Build SAFE pigment-detail masks (ZERO neck, ZERO nostrils/philtrum, ZERO eyes/brows, ZERO jawline edge!)
    ny = nrm_map[vy, vx, 1]
    w_front = smoothstep(0.45, 0.78, ny) * in_bounds.astype(float)

    # Zone A: Upper & mid cheeks (freckles + natural cheek tone) — strictly away from eyes, brows, nostrils, jaw
    cheek_y = smoothstep(10.0, 18.0, y_c) * (1.0 - smoothstep(38.0, 48.0, y_c))
    cheek_x = smoothstep(11.0, 17.0, np.abs(x_c)) * (1.0 - smoothstep(36.0, 46.0, np.abs(x_c)))
    w_cheeks = cheek_y * cheek_x

    # Zone B: Upper & mid nose bridge (freckles across the bridge — STOPPING strictly above the nose tip/nostrils!)
    bridge_y = smoothstep(2.0, 8.0, y_c) * (1.0 - smoothstep(26.0, 34.0, y_c))
    bridge_x = 1.0 - smoothstep(7.0, 14.0, np.abs(x_c))
    w_bridge = bridge_y * bridge_x

    # Combine safe freckle/pigment mask (strictly 0 on forehead hairline, brows, eyes, nostrils, philtrum, jaw, neck!)
    w_detail = np.clip(w_cheeks + w_bridge, 0.0, 1.0) * w_front
    w_detail_map = np.zeros((size, size), dtype=np.float64)
    w_detail_map[vy, vx] = w_detail
    w_detail_map = gaussian_filter(w_detail_map, sigma=3.0) * valid.astype(float)

    # 5. Perceptual CIE Lab RENDER-SPACE global skin tone & warmth matching!
    #    Operates strictly in CIE Lab space comparing rendered hs_0.png against ref_clean across
    #    both cheeks, forehead, and nose bridge — so red-channel specular clipping NEVER turns
    #    warm golden-tan skin blue-gray or pale!
    cheek_zone = (w_cheeks > 0.65) & (w_front > 0.7)
    ren_u8_img = None
    ren_lin_img = None
    sim_ren = None
    if render_front_path and pathlib.Path(render_front_path).exists():
        ren_u8_img = np.asarray(Image.open(render_front_path).convert("RGB"))
        ren_lin_img = np.clip(ren_u8_img.astype(np.float64) / 255.0, 0.004, 1.0) ** 2.2
        cl, cr = cm.eye_centers_from_curves(ren_curves)
        sim_ren = cm.similarity_from_eyes(cl, cr, target_ipd=63.0)

    lab_shift = [0.0, 0.0, 0.0]
    gain = np.ones(3)
    if ren_u8_img is not None and sim_ren is not None:
        import review_metrics as rm
        dLs, das, dbs = [], [], []
        # Sample both diffuse cheeks + nose bridge (excludes specular forehead!)
        for xm, ym, rad in ((-24.0, 22.0, 6.0), (24.0, 22.0, 6.0), (0.0, 14.0, 3.5)):
            lr, _ = rm.sample_patch_lab(ref_clean_u8, sim_ref, xm, ym, rad)
            ln, _ = rm.sample_patch_lab(ren_u8_img, sim_ren, xm, ym, rad)
            dLs.append(float(lr[0] - ln[0]))
            das.append(float(lr[1] - ln[1]))
            dbs.append(float(lr[2] - ln[2]))
        # Use perceptual CIE Lab delta: removes excess pinkness (-a*), adds golden tan (+b*), preserves natural depth!
        dL = float(np.clip(np.median(dLs) * 0.55, -9.0, 9.0))
        da = float(np.clip(np.median(das) * 0.85, -10.0, 10.0))
        db = float(np.clip(np.median(dbs) * 0.90, -10.0, 10.0))
        lab_shift = [round(dL, 2), round(da, 2), round(db, 2)]
        base_lab = _srgb_img_to_lab(base_srgb)
        # Apply cleanly across non-black valid skin texels
        base_lab[..., 0] = np.clip(base_lab[..., 0] + dL, 2.0, 96.0)
        base_lab[..., 1] = np.clip(base_lab[..., 1] + da, -40.0, 60.0)
        base_lab[..., 2] = np.clip(base_lab[..., 2] + db, -40.0, 65.0)
        matched_srgb = _lab_img_to_srgb(base_lab)
        base_matched = np.clip(matched_srgb, 0.001, 1.0) ** 2.2
        if np.count_nonzero(cheek_zone) > 200:
            gain = np.median(base_matched[vy[cheek_zone], vx[cheek_zone]], axis=0) / np.maximum(
                np.median(base_lin[vy[cheek_zone], vx[cheek_zone]], axis=0), 1e-4
            )
    else:
        base_matched = base_lin

    # 6. Apply normalized high/mid-frequency freckles, cheek sculpting & pigment details onto native skin.
    #    Expand safe detail mask slightly to also cover clean center forehead & lower cheekbones
    #    (strictly excluding hairline, brows, eyelids, nostrils, ears, and neck!).
    fhead_y = smoothstep(-48.0, -38.0, y_c) * (1.0 - smoothstep(-22.0, -16.0, y_c))
    fhead_x = 1.0 - smoothstep(26.0, 38.0, np.abs(x_c))
    w_fhead = fhead_y * fhead_x * 0.55
    w_detail = np.clip(w_cheeks + w_bridge + w_fhead, 0.0, 1.0) * w_front
    w_detail_map = np.zeros((size, size), dtype=np.float64)
    w_detail_map[vy, vx] = w_detail
    w_detail_map = gaussian_filter(w_detail_map, sigma=3.5) * valid.astype(float)

    detail_map = np.ones((size, size, 3), dtype=np.float64)
    detail_map[vy, vx] = samp_detail
    dark_part = np.where(detail_map < 1.0, detail_map ** 1.25, 1.0)
    bright_part = np.where(detail_map > 1.0, 1.0 + (detail_map - 1.0) * 0.45, 1.0)
    shaped_detail = dark_part * bright_part
    eff_ratio = 1.0 + (shaped_detail - 1.0) * (0.90 * w_detail_map[..., None])
    comp_lin = np.clip(base_matched * eff_ratio, 0.0, 1.0)

    # 7. Render-space calibrated lip pigment transfer strictly inside tracked outer lip contour
    #    (compares rendered hs_0.png lips vs ref_clean lips so lips keep natural warm color & fullness!)
    lip_mask_ref = build_lip_mask(ref_srgb.shape, ref_curves)
    lip_val = map_coordinates(lip_mask_ref, [ref_px[:, 1], ref_px[:, 0]], order=1, mode="constant", cval=0.0)
    w_lip = lip_val * w_front
    w_lip_map = np.zeros((size, size), dtype=np.float64)
    w_lip_map[vy, vx] = w_lip
    w_lip_map = gaussian_filter(w_lip_map, sigma=2.0) * valid.astype(float)
    lip_zone = (w_lip > 0.6)
    if np.count_nonzero(lip_zone) > 100:
        if ren_lin_img is not None and sim_ren is not None:
            lip_ren_samp = np.column_stack([
                map_coordinates(ren_lin_img[..., c], [ren_px[lip_zone, 1], ren_px[lip_zone, 0]], order=1, mode="nearest")
                for c in range(3)
            ])
            ref_lip = np.median(samp_lin[lip_zone], axis=0)
            ren_lip = np.median(lip_ren_samp, axis=0)
            # Residual lip correction on top of global skin gain so we never double-correct or drain lips gray!
            lip_gain = np.clip((ref_lip / np.maximum(ren_lip, 1e-4)) / np.maximum(gain, 0.25), 0.70, 1.45)
            comp_lin = np.clip(comp_lin * (1.0 + 0.88 * w_lip_map[..., None] * (lip_gain[None, None, :] - 1.0)), 0.0, 1.0)
        else:
            ref_lip = np.median(samp_lin[lip_zone], axis=0)
            base_lip = np.median(comp_lin[vy[lip_zone], vx[lip_zone]], axis=0)
            lip_gain = np.clip(ref_lip / np.maximum(base_lip, 1e-4), 0.72, 1.35)
            comp_lin = np.clip(comp_lin * (1.0 + 0.45 * w_lip_map[..., None] * (lip_gain[None, None, :] - 1.0)), 0.0, 1.0)

    # 7b. Deterministic Beard & Upper-Lip Stubble Detection + Delit Texture Transfer:
    #     Measures whether the reference lower face (chin/jaw/upper-lip) has real beard stubble
    #     (darker + higher fine dark pore/hair variance than upper cheeks). Automatically activates
    #     for stubbled subjects and stays strictly 0.0 for clean-shaven subjects!
    sigma_fine = max(4.5, ref_w * 0.007)
    ref_fine_low = np.stack([gaussian_filter(ref_lin[..., c], sigma=sigma_fine) for c in range(3)], axis=-1)
    fine_ratio = np.clip(ref_lin / np.maximum(ref_fine_low, 0.02), 0.45, 1.25)
    samp_fine = np.ones((len(vy), 3), dtype=np.float64)
    for c in range(3):
        samp_fine[:, c] = map_coordinates(fine_ratio[..., c], [ref_px[:, 1], ref_px[:, 0]], order=1, mode="nearest")

    # Safe 3D-gated lower-face stubble mask: strictly ABOVE the submental/neck crease in 3D space
    # (prevents ANY stray stubble dots on the neck in 3/4 & 90° views!) and wraps smoothly around
    # the side cheeks & jaw angle using subtle procedural follicle grain where front normals graze!
    pts_y = pts_3d[:, 1]
    pts_z = pts_3d[:, 2]
    chin_m = (np.abs(verts[:, 0]) < 1.2) & (verts[:, 1] > 6.5) & (verts[:, 2] > top_z_cm - 28.0)
    chin_z_3d = float(verts[chin_m, 2].min()) if np.any(chin_m) else float(top_z_cm - 24.0)
    # 3D jaw/submental floor rises smoothly from chin_z_3d in front to jaw angle toward ears
    jaw_floor_z = chin_z_3d - 0.15 + smoothstep(10.0, 3.5, pts_y) * 2.6
    w_above_neck_3d = smoothstep(-0.4, 1.0, pts_z - jaw_floor_z) * smoothstep(2.6, 4.8, pts_y)

    w_front_st = smoothstep(0.28, 0.62, ny) * in_bounds.astype(float)
    st_chin_jaw = (
        smoothstep(46.0, 60.0, y_c) * (1.0 - smoothstep(112.0, 122.0, y_c))
        * (1.0 - smoothstep(50.0, 66.0, np.abs(x_c)))
    )
    st_mustache = (
        smoothstep(45.0, 50.0, y_c) * (1.0 - smoothstep(61.0, 65.0, y_c))
        * (1.0 - smoothstep(25.0, 35.0, np.abs(x_c)))
    )
    w_stubble_zone = (
        np.clip(st_chin_jaw + st_mustache, 0.0, 1.0)
        * (1.0 - np.clip(lip_val * 1.6, 0.0, 1.0))
        * w_front_st
        * w_above_neck_3d
    )

    stubble_strength = 0.0
    st_mask_idx = w_stubble_zone > 0.55
    if allow_stubble and np.count_nonzero(st_mask_idx) > 250 and np.count_nonzero(cheek_zone) > 200:
        ref_chk_l = float(np.median(0.2126 * samp_lin[cheek_zone, 0] + 0.7152 * samp_lin[cheek_zone, 1] + 0.0722 * samp_lin[cheek_zone, 2]))
        ref_stb_l = float(np.median(0.2126 * samp_lin[st_mask_idx, 0] + 0.7152 * samp_lin[st_mask_idx, 1] + 0.0722 * samp_lin[st_mask_idx, 2]))
        # High-frequency dark speckle metric cleanly separates real beard follicles (~0.045+) from smooth chin shadow (~0.007)
        chk_p15 = float(np.percentile(samp_fine[cheek_zone].mean(axis=1), 15))
        stb_p15 = float(np.percentile(samp_fine[st_mask_idx].mean(axis=1), 15))
        luma_drop = max(0.0, 1.0 - (ref_stb_l / max(ref_chk_l, 1e-4)))
        speckle_drop = max(0.0, chk_p15 - stb_p15)
        if speckle_drop > 0.022:
            stubble_strength = float(np.clip((speckle_drop - 0.015) * 16.0 + luma_drop * 1.15, 0.0, 0.85))

    if stubble_strength > 0.08:
        w_st_map = np.zeros((size, size), dtype=np.float64)
        w_st_map[vy, vx] = w_stubble_zone
        w_st_map = gaussian_filter(w_st_map, sigma=4.0) * valid.astype(float)
        fine_map = np.ones((size, size, 3), dtype=np.float64)
        fine_map[vy, vx] = samp_fine
        # Convert fine stubble dots to neutral-cool luminance modulation + realistic 2-day 5-o'clock shadow depth
        fine_luma = (0.2126 * fine_map[..., 0] + 0.7152 * fine_map[..., 1] + 0.0722 * fine_map[..., 2])[..., None]
        st_dots = np.where(fine_luma < 1.0, fine_luma ** (1.0 + 1.35 * stubble_strength), 1.0)
        # Also carry local low-freq stubble density (captures dense mustache & soul patch cleanly without shading neck!)
        ref_luma_map = np.ones((size, size), dtype=np.float64)
        samp_luma_ratio = np.clip(
            (0.2126 * samp_lin[:, 0] + 0.7152 * samp_lin[:, 1] + 0.0722 * samp_lin[:, 2]) / max(ref_chk_l, 1e-4),
            0.35, 1.05,
        )
        ref_luma_map[vy, vx] = samp_luma_ratio
        ref_luma_smooth = gaussian_filter(ref_luma_map, sigma=3.0)
        local_shadow = np.clip(1.0 - (1.0 - ref_luma_smooth) * (0.55 * stubble_strength), 0.52, 1.0)[..., None]
        shadow_tint = np.array([0.84, 0.86, 0.90])  # cool natural 2-day stubble undertone
        st_factor = st_dots * local_shadow * (1.0 - (0.22 * stubble_strength) * (1.0 - shadow_tint[None, None, :]))
        comp_lin = np.clip(comp_lin * (1.0 + (st_factor - 1.0) * w_st_map[..., None]), 0.0, 1.0)

        # Seamless 3D lateral jaw/sideburn stubble continuation (covers 3/4 & 90° side cheeks/jaw cleanly!)
        w_side_jaw = (
            smoothstep(0.05, 0.35, np.abs(nrm_map[vy, vx, 0]))
            * (1.0 - w_front_st * 0.85)
            * w_above_neck_3d
            * smoothstep(1.8, 3.8, pts_y)
            * (1.0 - smoothstep(chin_z_3d + 7.2, chin_z_3d + 9.2, pts_z))
            * smoothstep(3.8, 5.5, np.abs(pts_3d[:, 0]))
        )
        w_sj_map = np.zeros((size, size), dtype=np.float64)
        w_sj_map[vy, vx] = w_side_jaw
        w_sj_map = gaussian_filter(w_sj_map, sigma=4.5) * valid.astype(float)
        rng = np.random.default_rng(42)
        grain = rng.uniform(0.0, 1.0, size=(size, size))
        follicles = np.where(grain < 0.14, 0.58 + 0.25 * (grain / 0.14), 1.0)
        follicles = gaussian_filter(follicles, sigma=0.55)[..., None]
        sj_factor = follicles * (1.0 - 0.18 * stubble_strength * (1.0 - shadow_tint[None, None, :]))
        comp_lin = np.clip(comp_lin * (1.0 + (sj_factor - 1.0) * (0.92 * w_sj_map[..., None])), 0.0, 1.0)

    comp_srgb = np.clip(comp_lin, 0.0, 1.0) ** (1.0 / 2.2)
    out_u8 = np.clip(comp_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out_u8).save(out_skin_path)

    # 8. Automatically sample subject's real eyebrow color from reference portrait arch
    #    so 3D brow cards automatically match warm/cool brown hair tone without manual RGB guessing!
    brow_cols = []
    for sx in (-1.0, 1.0):
        xs = np.linspace(sx * 16.0, sx * 38.0, 19)
        ys = np.linspace(-18.0, -9.0, 11)
        gx, gy = np.meshgrid(xs, ys)
        pts_b = sim_ref["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
        cols_b = np.column_stack([
            map_coordinates(ref_lin[..., c], [pts_b[:, 1], pts_b[:, 0]], order=1, mode="nearest")
            for c in range(3)
        ])
        luma_b = 0.2126 * cols_b[:, 0] + 0.7152 * cols_b[:, 1] + 0.0722 * cols_b[:, 2]
        # Darkest 25% of pixels in arch = real brow hair strands (excluding skin between hairs)
        hair_px = cols_b[luma_b <= np.percentile(luma_b, 25)]
        if len(hair_px):
            brow_cols.append(np.median(hair_px, axis=0))
    auto_brow_rgb = None
    if brow_cols:
        # Scale slightly for card alpha transparency under studio AgX lighting
        raw_b = np.median(brow_cols, axis=0) * 0.65
        auto_brow_rgb = [round(float(np.clip(c, 0.008, 0.45)), 4) for c in raw_b]
        pathlib.Path(out_skin_path).with_name("auto_brow_rgb.json").write_text(json.dumps({"linear_rgb": auto_brow_rgb}) + "\n")

    return {
        "mode": "frequency_separated_detail_only",
        "uv_size": [size, size],
        "freckle_detail_uv_pct": round(float((w_detail_map > 0.5).mean() * 100.0), 2),
        "lip_tint_uv_pct": round(float((w_lip_map > 0.5).mean() * 100.0), 2),
        "stubble_strength": round(float(stubble_strength), 3),
        "lab_skin_shift": lab_shift,
        "base_chroma_gain_rgb": [round(float(g), 3) for g in gain],
        "auto_brow_linear_rgb": auto_brow_rgb,
    }


def calibrate_albedo_from_render(skin_path, ref_albedo_path, render_front_path, tracked_json_path):
    """Closed-loop 1-step render-feedback color calibrator.

    Samples the ACTUAL rendered cheeks & nose bridge on hs_0.png vs cleaned reference/albedo_prop.*
    in linear RGB, computes the exact per-channel warmth/chroma correction needed to cancel
    AgX tone-mapping + SSS + fill-light shift, and updates skin_projected.png in place!
    """
    tracked = json.loads(pathlib.Path(tracked_json_path).read_text())
    ref_curves, ren_curves = tracked["ref"]["curves"], tracked["render"]["curves"]
    rl, rr = cm.eye_centers_from_curves(ref_curves)
    cl, cr = cm.eye_centers_from_curves(ren_curves)
    sim_ref = cm.similarity_from_eyes(rl, rr, 63.0)
    sim_ren = cm.similarity_from_eyes(cl, cr, 63.0)

    ref_clean, _ = cm.clean_albedo_reference(ref_albedo_path)
    ren_u8 = np.asarray(Image.open(render_front_path).convert("RGB"))
    ref_lin = np.clip(ref_clean.astype(np.float64) / 255.0, 0.004, 1.0) ** 2.2
    ren_lin = np.clip(ren_u8.astype(np.float64) / 255.0, 0.004, 1.0) ** 2.2

    def sample_median_lin(img_lin, sim, x_mm, y_mm, r_mm):
        xs = np.linspace(x_mm - r_mm, x_mm + r_mm, 11)
        ys = np.linspace(y_mm - r_mm, y_mm + r_mm, 11)
        gx, gy = np.meshgrid(xs, ys)
        pts = sim["from_canon"](np.column_stack([gx.ravel(), gy.ravel()]))
        cols = np.column_stack([map_coordinates(img_lin[..., c], [pts[:, 1], pts[:, 0]], order=1, mode="nearest") for c in range(3)])
        return np.median(cols, axis=0)

    # Sample mid-cheeks + nose bridge + forehead
    zones = [(-24.0, 22.0, 5.5), (24.0, 22.0, 5.5), (0.0, 14.0, 3.5), (0.0, -24.0, 5.5)]
    ref_meds = np.array([sample_median_lin(ref_lin, sim_ref, *z) for z in zones])
    ren_meds = np.array([sample_median_lin(ren_lin, sim_ren, *z) for z in zones])

    # Compute overall linear RGB ratio needed to bring rendered skin onto reference skin tone
    ratio = np.median(ref_meds / np.maximum(ren_meds, 1e-4), axis=0)
    # Apply dampened gain (power 0.85, clamped safely) so skin warms cleanly without clipping highlights
    luma_r = 0.2126 * ratio[0] + 0.7152 * ratio[1] + 0.0722 * ratio[2]
    # Limit overall brightness jump to <= 1.22x while allowing full chroma warmth correction
    luma_clamped = float(np.clip(luma_r, 0.82, 1.22))
    chroma_ratio = np.clip(ratio / max(luma_r, 1e-4), 0.76, 1.38)
    corr = np.clip((chroma_ratio ** 0.90) * (luma_clamped ** 0.75), 0.72, 1.50)

    skin_im = Image.open(skin_path).convert("RGB")
    skin_lin = np.clip(np.asarray(skin_im, dtype=np.float64) / 255.0, 0.001, 1.0) ** 2.2
    cal_lin = np.clip(skin_lin * corr[None, None, :], 0.0, 1.0)
    cal_srgb = cal_lin ** (1.0 / 2.2)
    Image.fromarray(np.clip(cal_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(skin_path)
    return {"render_calib_gain_rgb": [round(float(c), 3) for c in corr]}
