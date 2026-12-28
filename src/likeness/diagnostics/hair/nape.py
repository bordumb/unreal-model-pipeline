"""Locate sustained dark coverage and faint texture near the nape on a fixed photo grid."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from likeness.diagnostics.shared import capture
from likeness.diagnostics.shared.compare import at_size
from likeness.photos.page import photos


def patch(a, rect):
    left, top, right, bottom = rect
    if not (0 <= left < right <= a.shape[1] and 0 <= top < bottom <= a.shape[0]):
        raise ValueError(f"bad measurement rectangle {rect}")
    return a[top:bottom, left:right]


def last_run(mask, start_row, run=4):
    """Last dark row in a run of consecutive dark pixels, separately per column."""
    if len(mask) <= run:
        raise ValueError("measurement window too short")
    ok = np.logical_and.reduce([mask[i : len(mask) - run + 1 + i] for i in range(run)])
    ys = np.where(ok.any(0), len(mask) - 1 - ok[::-1].argmax(0), -1)
    end = ys[ys >= 0] + start_row
    return dict(
        median=float(np.median(end)) if end.size else None,
        p10_p90=np.percentile(end, [10, 90]).tolist() if end.size else [],
        columns=len(ys),
        missing=int((ys < 0).sum()),
        clipped=int((ys == len(mask) - 1).sum()),
        y=[None if y == -1 else int(y + start_row) for y in ys],
    )


def texture(lightness, dense, floor):
    """Weak dark ridges in open areas, away from the boundary of a solid mass."""
    near = cv2.dilate(dense.astype(np.uint8), np.ones((9, 9), np.uint8)) != 0
    low = cv2.GaussianBlur(lightness, (0, 0), 1.6)
    ridge = ~near & (lightness < floor - 1.5) & (low - lightness > 2)
    return ridge


def direction(lum, mask):
    """Unsigned texture axis, clockwise from image-right. Refuse incoherent gradients."""
    img = cv2.GaussianBlur(lum, (0, 0), 0.6)
    dx = cv2.Sobel(img, cv2.CV_32F, 1, 0)[mask]
    dy = cv2.Sobel(img, cv2.CV_32F, 0, 1)[mask]
    tensor = -np.sum((dx + 1j * dy) ** 2)
    coherence = float(abs(tensor) / max(float(np.sum(dx**2 + dy**2)), 1e-8))
    valid = len(dx) >= 30 and coherence > 0.4
    return dict(
        pixels=len(dx),
        coherence=coherence,
        axis_deg=float(np.angle(tensor, deg=True) / 2 % 180) if valid else None,
    )


def luminance(im):
    return cv2.cvtColor(np.asarray(im, np.float32) / 255, cv2.COLOR_RGB2Lab)[:, :, 0]


def anchors(lum, plan):
    return {k: float(np.median(patch(lum, plan[k]))) for k in ("dark", "wall", "bare")}


def analyze(lum, plan, ref):
    dark, wall = ref["dark"], ref["wall"]
    if wall - dark < 20:
        raise ValueError("need clearly distinct dark hair and neutral background references")
    thresholds = [dark + (wall - dark) * fraction for fraction in (0.4, 0.5, 0.6)]
    dense = lum < thresholds[1]
    ridge = texture(lum, dense, wall)
    stats = {}
    for name, rect in plan["regions"].items():
        part = patch(lum, rect)
        edges = [last_run(part < limit, rect[1]) for limit in thresholds]
        stats[name] = dict(
            box=rect,
            density=float(patch(dense, rect).mean()),
            count=part.size,
            thresholds_median_y=[e["median"] for e in edges],
            dense_end=edges[1],
            faint=direction(part, patch(ridge, rect)),
            mean_L=float(part.mean()),
        )
    return dict(controls_L=anchors(lum, plan), thresholds_L=thresholds, regions=stats), dense, ridge


def run(home, folder, plan, out):
    key = plan["view"]
    photo = Image.open(home / photos(home)[key]["photo"]).convert("RGB")
    raw = capture(folder, key)
    if raw.size != tuple(v * plan["times"] for v in photo.size):
        raise ValueError("render and photograph must share the requested pixel grid")
    images = {"photo": photo, "render": at_size(raw, photo.size)}
    ref = anchors(luminance(photo), plan)
    results = {"plan": plan}
    panels = []
    out.mkdir(parents=True, exist_ok=False)
    for name, image in images.items():
        result, dense, ridge = analyze(luminance(image), plan, ref)
        results[name] = result
        for tag, mask in (("dense", dense), ("ridge", ridge)):
            Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{name}_{tag}.png")
        orig = image.crop(plan["crop"])
        overlay = np.asarray(image, np.float32).copy()
        overlay[dense] = 0.5 * overlay[dense] + [0, 95, 113]
        overlay[ridge] = [255, 175, 60]
        marked = Image.fromarray(overlay.astype(np.uint8))
        draw = ImageDraw.Draw(marked)
        for rect in plan["regions"].values():
            draw.rectangle(rect, outline="#dedede")
        panels.append((orig, marked.crop(plan["crop"])))
    w, h = panels[0][0].size
    board = Image.new("RGB", (2 * w + 3, 2 * h + 38), "#202328")
    draw = ImageDraw.Draw(board)
    for i, (title, pair) in enumerate(zip(("Photo", "Render"), panels)):
        draw.text((i * (w + 3) + 5, 1), title, fill="white")
        for j, im in enumerate(pair):
            board.paste(im, (i * (w + 3), 17 + j * (h + 3)))
    draw.text(
        (5, 2 * h + 21), "Cyan  dense darkness       Gold  weak dark ridges       2x photo scale", fill="white"
    )
    board.resize((2 * board.width, 2 * board.height), Image.Resampling.NEAREST).save(out / "nape.png")
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "render", "plan", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.home, args.render, json.loads(args.plan.read_text()), args.out)
