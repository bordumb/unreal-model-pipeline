"""Optional one-pass brow refinement from an existing matched studio capture.

The front photograph owns the brow. Detail is restored only to existing hairs.
An independently projected profile can attenuate over-dark hairs but cannot
deposit a second brow. This command never captures or replaces an input.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from likeness import native
from likeness.light import match, skin
from likeness.look.studio import camera
from likeness.photos import areas
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear


def support(size, marks, px):
    """Use the measured hull with a small falloff. Keep a separate hard lid exclusion."""
    def distance(regions):
        mask = np.maximum.reduce([areas.patch(size, marks[s]) for s in regions])
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / px

    brow = distance(areas.BROWS)
    lid = distance(areas.LIDS)
    return np.clip(1 - brow / .24, 0, 1) * np.clip((lid - .58) / .18, 0, 1)


def signal(target, current, region, px):
    """Photometric residual in log light, with full weight only on overlapping pigment."""
    def luma(im):
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255

    def blur(im, cm):
        return cv2.GaussianBlur(im, (0, 0), max(.6, cm * px))

    def dark(im):
        # Estimate surrounding skin, favouring lighter neighbours over existing hairs.
        r = max(1, round(.45 * px))
        baseline = blur(cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))), .15)
        return np.clip((baseline - im - .045) / .16, 0, 1)

    a, b = luma(target), luma(current)
    error = 2 * np.log((a + .08) / (b + .08))
    # Guard against shadows in just one view. Darkening needs pigment on both sides.
    pigment = dark(b)
    overlap = np.minimum(pigment, dark(a))
    details = error - blur(error, .07)
    front = np.clip(.42 * error + .62 * details, -.32, .32)
    front = np.clip(front, np.minimum(0., error), np.maximum(0., error))
    front *= np.where(front < 0, overlap, pigment)
    return region * np.stack([front, np.clip(error, 0, .35) * pigment], axis=0)


def project(home, view, cam, maps, stand, shape, size):
    """Splat screen residuals onto the visible triangles of the matching pose."""
    p = stand.back(wear.read(home / f"shape/posed_{view}_head.bin"))
    face, weight, _ = clay.raster(cam, p, shape.faces)
    hit = (face >= 0) & (shape.kinds[face] == heads.SKIN) & np.any(maps != 0, axis=0)
    uv = (shape.uv[face[hit]] * weight[hit, :, None]).sum(axis=1) * size - .5
    whole = np.floor(uv).astype(int)
    residual = maps[:, hit]
    sums = np.zeros((3, size, size), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            x, y = (whole + [dx, dy]).T
            take = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            share = (1 - np.abs(uv - (whole + [dx, dy]))).prod(1)
            for out, val in zip(sums, (*residual, np.ones_like(share))):
                np.add.at(out, (y[take], x[take]), share[take] * val[take])
    return sums[:2] / np.maximum(1., sums[2])


def combine(front, side):
    """Never change the sign of the front residual, nor paint a profile-only streak."""
    return np.where(front > 0, front + np.minimum(.15, np.minimum(front, side)), front)


def apply(home, captures):
    page = photos(home)
    cams = json.loads((home / "shape/cameras.json").read_text())
    views = json.loads((captures / "studio.json").read_text())["views"]
    stand = wear.stand(home / "shape")
    mesh = heads.Shape().only(heads.SKIN, *heads.EYES)
    raw = cv2.imread(str(captures / "skin.png"))
    if raw is None or raw.shape[:2] != (skin.SIZE, skin.SIZE):
        raise ValueError("expected the original studio head texture")
    per_view = {}
    for view, cam in cams.items():
        expected = camera(cam, stand)
        if any(not np.allclose(views[view][k], v, rtol=0, atol=1e-8) for k, v in expected.items()):
            raise ValueError(f"camera mismatch for {view}")
        with native.span("brows.project", view=view):
            photo = cv2.imread(str(home / page[view]["photo"]))
            frame = cv2.imread(str(captures / f"render_{view}.png"))
            w, h = cam["size"]
            times = views[view]["times"]
            if times < 1 or photo is None or frame is None or photo.shape[:2] != (h,w) or frame.shape[:2] != (h*times,w*times):
                raise ValueError(f"wrong or missing photo/render for {view}")
            marks = np.asarray(page[view]["places"]["marks"]["at"], float)
            px = skin.near(cam)
            region = support((h, w), marks, px)
            current = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            maps = signal(photo, current, region, px)
            per_view[view] = project(home, view, cam, maps, stand, mesh, skin.SIZE)[0 if view == "front" else 1]
    log_change = combine(per_view["front"], per_view.get("side", 0))
    if not np.isfinite(log_change).all():
        raise ValueError("invalid brow correction")
    active = log_change != 0
    out = raw.copy()
    out[active] = match.picture(match.linear(raw[active][None]) * np.exp(log_change[active, None]))[0]
    return out


def main(home, captures, output):
    if output.suffix.lower() != ".png":
        raise ValueError("expected a fresh output PNG")
    with native.span("brows.refine"):
        corrected = apply(home, captures)
        ok, data = cv2.imencode(".png", corrected)
        if not ok:
            raise OSError("cannot encode brow refinement")
        with output.open("xb") as stream:
            stream.write(data.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character")
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(ROOT / "characters" / args.character, args.captures, args.output)
