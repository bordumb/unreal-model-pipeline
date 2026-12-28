"""Refine the backing of dark temple locks from a matched, hairless studio capture.

This explicit FRINGE=groups pass writes a fresh head map. It takes no pictures.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from likeness import native
from likeness.hair import comb, ground, groups
from likeness.light import match, skin
from likeness.look import brows, coat
from likeness.look.studio import camera
from likeness.photos import areas
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear


def ramp(x, low, high):
    return skin.ramp(x, (low, high))


def support(view, places):
    """Only covered, visible scalp away from the face, central part and isolated wisps."""
    h, w = view.cover.shape
    p = np.asarray(places["marks"]["at"])
    near = view.near
    protected = np.maximum.reduce(
        [areas.patch((h, w), p[s]) for s in (*areas.BROWS, *areas.LIDS, areas.LIPS)]
    )
    for ear in ("ear_l", "ear_r"):
        if ear in places:
            protected |= areas.patch((h, w), places[ear]["at"])
    away = cv2.distanceTransform(np.uint8(~protected), cv2.DIST_L2, 5) / near
    gate = (
        ramp(away, 0.55, 0.9)
        * ramp(view.cover, 0.47, 0.84)
        * view.clear
        * (view.far < 1e4)
    )
    if view.name == "front":
        x = np.arange(w)
        centers = np.array([p[j, 0].mean() for j in areas.BROWS])
        side = ramp(np.maximum(centers.min() - x, x - centers.max()) / near, 0.0, 0.65)
        brow = min(p[s, 1].min() for s in areas.BROWS)
        above = ramp((brow - np.arange(h)) / near, 0.5, 1.15)
        gate *= side[None, :] * above[:, None]
    return gate


def signal(photo, bare, gate, near):
    """Bound the log diffuse change, keeping the measured fine lines and their sign."""
    a, b = [im.astype(np.float32).mean(-1) for im in (photo, bare)]
    raw = 2.1 * np.log((a + 9) / (b + 9))
    # Do not turn an isolated bright or dark pixel into a new strand.
    median = cv2.medianBlur(raw, 3)
    clipped = np.clip(raw, median - 0.6, median + 0.6)
    tone = cv2.GaussianBlur(clipped, (0, 0), 0.19 * near)
    detail = clipped - tone
    effect = np.clip(
        0.95 * tone + 1.58 * detail,
        np.minimum(0.0, 1.17 * raw),
        np.maximum(0.0, 1.17 * raw),
    )
    dark = ramp(b, 15, 38) * ramp(146 - b, 0, 35) * ramp(111 - a, 0, 48)
    dark *= ramp(94 - cv2.GaussianBlur(a, (0, 0), near * 0.22), 0, 45)
    return np.clip(effect, -2.10, 0.30) * dark * gate


def gather(image, points, method=cv2.INTER_LINEAR):
    """cv2.remap accepts at most 32766 rows per call."""
    return np.concatenate(
        [
            cv2.remap(
                image, points[i : i + 32000, None].astype(np.float32), None, method
            ).ravel()
            for i in range(0, len(points), 32000)
        ]
    )


def contribution(view, vertices, shape, triangles, weights, paint, mirrored):
    """Estimate the contribution of a view to the backing at the front samples."""
    here = (vertices[triangles] * weights).sum(1)
    normals = clay.normals(vertices, shape.faces) * clay.facing(vertices, shape.faces)
    n = (normals[triangles] * weights).sum(1)
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    xy, depth = view.at(here)
    nearest = cv2.erode(view.far.astype(np.float32), np.ones((5, 5), np.uint8))
    seen = depth < gather(nearest, xy) + 0.25
    valid = gather(np.float32(view.area != areas.WALL), xy)
    weight = skin.ramp(view.front(here, n), skin.LOW) * seen * valid
    if mirrored:
        weight *= coat.HALF
    return weight**coat.OWNER, gather(paint, xy, cv2.INTER_CUBIC)


def project(shape, vertices, views, tone, delta):
    """Fill only the pigment shortfall where side or mirrored support diluted the front."""
    front = views["front"]
    face, bary, _ = clay.raster(front.cam, vertices["front"], shape.faces)
    hit = (
        (face >= 0)
        & (shape.kinds[face] == heads.SKIN)
        & (front.cover > 0.28)
        & (front.clear > 0)
    )
    size = skin.SIZE
    grid = np.zeros((size, size), np.float32)
    if not hit.any():
        return grid
    indices, weights = face[hit], bary[hit, :, None]
    uv = (shape.uv[indices] * weights).sum(1) * size - 0.5
    tri = shape.faces[indices]
    twin = skin.other(vertices["front"])[tri]
    paint = {k: coat.wisps(comb.split(v, tone)[1], v.near) for k, v in views.items()}
    parts = [
        contribution(views[k], vertices[k], shape, t, weights, paint[k], mirrored)
        for k, t, mirrored in (
            ("front", tri, False),
            ("side", tri, False),
            ("side", twin, True),
        )
    ]
    weight, pigment = np.array(parts).transpose(1, 0, 2)
    share = weight / np.maximum(weight.sum(0), 1e-8)
    mixed = np.clip((share * pigment).sum(0), 0, 1)
    accept = ramp(pigment[0] - mixed, 0.01, 0.135) * ramp(mixed, 0.12, 0.38)
    change = delta[hit] * accept
    # Count unmodified neighbouring samples, to avoid spreading pigment across an edge.
    counts = grid.copy()
    for dx in (0, 1):
        for dy in (0, 1):
            corner = np.floor(uv).astype(int) + [dx, dy]
            x, y = np.clip(corner, 0, size - 1).T
            mass = (1 - np.abs(uv - corner)).prod(1)
            np.add.at(grid, (y, x), change * mass)
            np.add.at(counts, (y, x), mass)
    return blend(grid) / np.maximum(0.12, blend(counts))


def blend(a):
    return cv2.GaussianBlur(a, (0, 0), 0.78)


def combine(raw, effect, guard):
    """The profile may veto a shared texel but never add a second hairline."""
    effect = effect * np.clip(
        1 - blend(guard[0]) * 1.65 + blend(guard[1]) * np.sign(effect) * 2, 0, 1
    )
    if not np.isfinite(effect).all():
        raise ValueError("invalid temple adjustment")
    active = (abs(effect) > 0.006) & (raw.mean(2) < 155)
    new = raw.copy()
    if active.any():
        new[active] = match.picture(
            (match.linear(raw)[active] * np.exp(effect[active, None]))[None]
        )[0]
    return new


def residual(home, captures, view, row, manifest, stand):
    name, cam = view.name, view.cam
    meta = manifest["views"][name]
    if any(
        not np.allclose(meta[k], value, rtol=0, atol=1e-8)
        for k, value in camera(cam, stand).items()
    ):
        raise ValueError(f"camera mismatch for {name}")
    photo = cv2.imread(str(home / row["photo"]))
    frame = cv2.imread(str(captures / f"render_{name}.png"))
    w, h = cam["size"]
    n = meta["times"]
    if (
        not isinstance(n, int)
        or n < 1
        or photo is None
        or frame is None
        or photo.shape[:2] != (h, w)
        or frame.shape[:2] != (h * n, w * n)
    ):
        raise ValueError(f"wrong or missing photo/render for {name}")
    bare = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return signal(photo, bare, support(view, row["places"]), view.near)


def apply(home, captures):
    if not groups.ENABLED:
        raise ValueError("temple treatment requires FRINGE=groups")
    manifest = json.loads((captures / "studio.json").read_text())
    if manifest.get("hair") or set(manifest["views"]) != {"front", "side"}:
        raise ValueError("expected a paired studio capture with the groom hidden")
    raw = cv2.imread(str(captures / "skin.png"))
    if raw is None or raw.shape != (skin.SIZE, skin.SIZE, 3):
        raise ValueError("expected the matching head map")
    page = photos(home)
    pose = home / "shape"
    stand = wear.stand(pose)
    mesh = heads.Shape().only(heads.SKIN, *heads.EYES)
    views = ground.look(home)
    if set(views) != {"front", "side"}:
        raise ValueError("both fitted views are required")
    with native.span("hairline.residual"):
        delta = {
            k: residual(home, captures, v, page[k], manifest, stand)
            for k, v in views.items()
        }
    side = delta["side"]
    with native.span("hairline.transfer"):
        g = ground.Ground(
            np.load(pose / "worn.npy"), views, stand.back(wear.read(pose / "body.bin"))
        )
        points = {k: stand.back(wear.read(pose / f"posed_{k}_head.bin")) for k in views}
        effect = project(mesh, points, views, g.tone, delta["front"])
        guard = brows.project(
            home,
            "side",
            views["side"].cam,
            np.stack([np.ones_like(side), side]),
            stand,
            mesh,
            skin.SIZE,
        )
        return combine(raw, effect, guard)


def main(home, captures, output):
    if output.suffix.lower() != ".png" or output.exists():
        raise ValueError("choose a new head PNG")
    with native.span("hairline.refine"):
        ok, data = cv2.imencode(".png", apply(home, captures))
        if not ok:
            raise OSError("cannot encode head PNG")
        with output.open("xb") as stream:
            stream.write(data.tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.home, args.captures, args.output)
