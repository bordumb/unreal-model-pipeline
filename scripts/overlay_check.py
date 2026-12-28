"""Pupil-aligned face overlay and hip-to-ankle silhouette verification."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel


def find_pupil(img, x0, y0, x1, y1):
    arr = np.asarray(img.crop((x0, y0, x1, y1)).convert("L"), dtype=float)
    sm = gaussian_filter(arr, 2.0)
    iy, ix = np.unravel_index(sm.argmin(), sm.shape)
    return x0 + ix, y0 + iy


def face_overlay(render_path, ref_path, out_path):
    ren = Image.open(render_path).convert("RGB")
    ref = Image.open(ref_path).convert("RGB")
    cw, ch = ren.size
    rw, rh = ref.size

    cl = find_pupil(ren, int(cw * 0.30), int(ch * 0.38), int(cw * 0.48), int(ch * 0.52))
    cr = find_pupil(ren, int(cw * 0.52), int(ch * 0.38), int(cw * 0.70), int(ch * 0.52))
    rl = find_pupil(ref, int(rw * 0.26), int(rh * 0.30), int(rw * 0.46), int(rh * 0.46))
    rr = find_pupil(ref, int(rw * 0.52), int(rh * 0.30), int(rw * 0.72), int(rh * 0.46))

    c_mid = ((cl[0] + cr[0]) / 2, (cl[1] + cr[1]) / 2)
    r_mid = ((rl[0] + rr[0]) / 2, (rl[1] + rr[1]) / 2)
    scale = np.hypot(cr[0] - cl[0], cr[1] - cl[1]) / max(np.hypot(rr[0] - rl[0], rr[1] - rl[1]), 1.0)
    ref_scaled = ref.resize((int(round(rw * scale)), int(round(rh * scale))), Image.LANCZOS)
    ox = int(round(c_mid[0] - r_mid[0] * scale))
    oy = int(round(c_mid[1] - r_mid[1] * scale))

    aligned = Image.new("RGB", ren.size, (80, 80, 80))
    aligned.paste(ref_scaled, (ox, oy))
    blend = Image.blend(ren, aligned, 0.5)

    gray = np.asarray(aligned.convert("L"), dtype=float)
    mag = np.hypot(sobel(gray, 0), sobel(gray, 1))
    mag = np.clip((mag - np.percentile(mag, 85)) / (np.percentile(mag, 99) - np.percentile(mag, 85) + 1e-6), 0, 1)
    r_arr = np.asarray(ren, dtype=float)
    edge_col = np.array([255.0, 50.0, 220.0])
    outline = Image.fromarray(np.clip(r_arr * (1 - 0.85 * mag[..., None]) + edge_col * (0.85 * mag[..., None]), 0, 255).astype(np.uint8))

    sheet = Image.new("RGB", (cw * 4, ch))
    for i, im in enumerate([ren, aligned, blend, outline]):
        sheet.paste(im, (i * cw, 0))
    sheet.save(out_path)
    return {"render_ipd_px": round(float(np.hypot(cr[0] - cl[0], cr[1] - cl[1])), 1), "scale": round(float(scale), 4)}
