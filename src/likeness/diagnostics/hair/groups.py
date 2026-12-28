"""Project packed strands into a fixed photo crop to separate shaft occlusion and backing."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from likeness import native
from likeness.diagnostics.shared.compare import at_size
from likeness.hair import clearance
from likeness.shape import clay, wear


def project(home, view, crop, far, scale=6):
    """Subpixel coverage by packed width and distance along the strand, before any shading."""
    x, y, w, h = crop
    stand = wear.stand(home / "shape")
    cam = json.loads((home / "shape/cameras.json").read_text())[view]
    if min(x, y) < 0 or min(w, h, scale) <= 0 or far.shape[::-1] != tuple(cam["size"]):
        raise ValueError("incompatible camera grid")
    if y + h > len(far) or x + w > far.shape[1]:
        raise ValueError("crop outside camera grid")
    limit = far[y : y + h, x : x + w].repeat(scale, 0).repeat(scale, 1)
    layers = {
        key: np.zeros(limit.shape, bool)
        for key in ("fibres", "backing", "root", "length")
    }
    for name in ("Hair", f"Nape_{view}"):
        for xyz, faces in clearance.meshes(home / "hair" / f"{name}.glb"):
            points = stand.back(xyz)
            xy, depth = clay.seen(cam, points)
            xy -= (x, y)
            # Discard only a triangle wholly beyond one edge. A long segment
            # can cross the crop without a single vertex inside it.
            u, v = xy.T
            code = (u < -0.5).astype(np.uint8)
            code |= (u > w - 0.5).astype(np.uint8) << 1
            code |= (v < -0.5).astype(np.uint8) << 2
            code |= (v > h - 0.5).astype(np.uint8) << 3
            # Each segment comprises six triangles between consecutive three-vertex rings.
            ring = faces[::6, 2] // 3
            start = np.maximum.accumulate(
                np.where(np.r_[True, np.diff(ring) != 1], ring, 0)
            )
            hit = np.flatnonzero(
                (code[faces[:, 0]] & code[faces[:, 1]] & code[faces[:, 2]]) == 0
            )
            if not len(hit):
                continue
            index = hit // 6
            first = 3 * start[index]
            width = (
                np.linalg.norm(points[first] - points[first + 1], axis=1)
                * 2
                / np.sqrt(3)
            )
            thick = width >= 0.025
            root = ring[index] - start[index] < 3
            for key, keep in [
                ("fibres", ~thick),
                ("backing", thick),
                ("root", root),
                ("length", ~root),
            ]:
                ids = faces[hit[keep]]
                if len(ids):
                    triangles = (xy[ids] + 0.5) * scale - 0.5
                    if native.ENABLED:
                        z = native.raster(
                            triangles, depth[ids], (w * scale, h * scale), "depth"
                        )[2]
                    else:
                        z = clay.fill(triangles, depth[ids], (w * scale, h * scale))[2]
                    layers[key] |= z < limit
    layers["all"] = layers["fibres"] | layers["backing"]
    return {k: v.reshape(h, scale, w, scale).mean((1, 3)) for k, v in layers.items()}


def contrast(photo, render, polygon, crop, layers):
    """Report a photo-traced region against a fixed ring on the source pixel grid."""
    x, y, w, h = crop
    vertices = np.asarray(polygon)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 2
        or len(vertices) < 3
        or vertices.dtype.kind not in "iu"
    ):
        raise ValueError("expected at least three integer photo coordinates")
    local = vertices - np.array([x, y])
    if (
        (local < 9).any()
        or (local >= np.array([w, h]) - 9).any()
        or cv2.contourArea(local.astype(np.int32)) == 0
    ):
        raise ValueError("need a nonempty polygon inside crop with a nine-pixel margin")
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [local.astype(np.int32)], 1)
    region = mask > 0
    outer = cv2.dilate(mask, np.ones((19, 19), np.uint8))
    inner = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    ring = outer > inner
    result = dict(
        pixels=int(region.sum()),
        ring_pixels=int(ring.sum()),
        coverage={k: float(v[region].mean()) for k, v in layers.items()},
    )
    for key, image in [("photo", photo), ("render", at_size(render, photo.size))]:
        rgb = np.asarray(image.crop((x, y, x + w, y + h)), np.float32)
        lab = cv2.cvtColor(rgb / 255.0, cv2.COLOR_RGB2Lab)
        centre = lab[region].mean(0)
        result[key] = dict(
            lab=centre.tolist(), contrast_lab=(centre - lab[ring].mean(0)).tolist()
        )
        if key == "photo":
            target, reference = rgb[region], lab[region]
    result["delta_e76"] = float(np.linalg.norm(lab[region] - reference, axis=1).mean())
    result["rgb_mae"] = float(np.abs(rgb[region] - target).mean())
    return result


def edge(photo, render, mask):
    """Compare transitions and streaks on a fixed source edge in an original-grid crop."""
    if mask.shape != photo.size[::-1] or not mask.any() or mask.dtype != bool:
        raise ValueError("need a nonempty boolean edge mask on the photo grid")

    def light(im):
        rgb = np.asarray(im.convert("RGB"), np.float32) / 255
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[..., 0]

    source = light(photo)
    aligned = at_size(render, photo.size)
    test = light(aligned)
    diff = test - source

    # Paired first differences detect hard boundaries. A second difference
    # also penalizes alternating dark/light errors that cancel in the mean.
    def jumps(order):
        samples = []
        for axis in (0, 1):
            m = np.moveaxis(mask, axis, 0)
            selected = np.logical_and.reduce(
                [m[i : len(m) - order + i] for i in range(order + 1)]
            )
            samples.append(
                np.abs(np.diff(np.moveaxis(diff, axis, 0), n=order, axis=0)[selected])
            )
        values = np.concatenate(samples)
        if not len(values):
            raise ValueError("edge too narrow for adjacent samples")
        return dict(
            count=len(values),
            mean=float(values.mean()),
            p95=float(np.percentile(values, 95)),
        )

    def texture(im):
        # Report the fluctuation itself and its correspondence to the photo.
        # Matching contrast with unrelated speckle is still an error.
        a = np.asarray(im.convert("RGB"), np.float32).mean(2)
        return (a - cv2.GaussianBlur(a, (0, 0), 2.2))[mask]

    measured = texture(photo)
    captured = texture(aligned)
    return dict(
        texture=dict(
            photo_sd=float(measured.std()),
            render_sd=float(captured.std()),
            mae=float(np.abs(captured - measured).mean()),
        ),
        pixels=int(mask.sum()),
        l_mae=float(np.mean(np.abs(diff[mask]))),
        l_bias=float(diff[mask].mean()),
        too_dark=int((diff[mask] < -8).sum()),
        too_light=int((diff[mask] > 8).sum()),
        jumps=jumps(1),
        oscillation=jumps(2),
    )


def save_fit(destination, knot):
    """Store the selected turn's complete 3D envelope, independently of the next run."""
    if knot is None:
        raise ValueError("the selected hairstyle has no fitted knot")
    keys = ("mid", "axis", "high", "wide", "swell", "plane")
    state = {k: np.asarray(getattr(knot, k)).tolist() for k in keys}
    with Path(destination).open("x") as output:
        json.dump(state, output, allow_nan=False, indent=2)


def envelope(state, paths):
    """Sample exported centrelines relative to the fitted knot, surface at one."""
    from likeness.hair.ground import Knot, WAYS

    def vector(name, shape):
        v = np.asarray(state[name], dtype=float)
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"invalid knot {name}")
        return v

    mid, axis = vector("mid", (3,)), vector("axis", (3,))
    high, wide = float(vector("high", ())), float(vector("wide", ()))
    if min(high, wide) <= 0 or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("invalid knot radius or axis")
    knot = Knot(mid, axis, high, wide, None, None)
    knot.swell = vector("swell", (WAYS,))
    if np.any(knot.swell <= 0):
        raise ValueError("invalid directional radius")
    if state["plane"] is not None:
        knot.plane = vector("plane", (2, 3))
    regions = {name: [] for name in paths["plan"]["regions"]}
    for row in paths["strands"]:
        xyz = np.asarray(row.get("canonical_cm"), float)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or len(xyz) < 2
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("need the matching packed bridge export with --paths")
        # A chord can enter and leave the bun even if both endpoints are clear.
        spans = np.diff(xyz, axis=0)
        q = xyz[:-1, None] + spans[:, None] * np.linspace(0, 1, 65)[None, :, None]
        deep = knot.deep(q)
        regions[row["region"]].append((deep.min(), deep[-1, -1], row["over_air"]))

    def stats(rows):
        if not rows:
            return dict(count=0, enters=0, tips_inside=0, minimum=None)
        depth, tip, _ = np.asarray(rows).T
        return dict(
            count=len(rows),
            enters=int((depth <= 1).sum()),
            tips_inside=int((tip <= 1).sum()),
            minimum=float(depth.min()),
        )

    return {
        key: {"all": stats(rows), "air": stats([r for r in rows if r[2]])}
        for key, rows in regions.items()
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("view")
    p.add_argument(
        "depth", type=Path, help="NPZ with photo-grid head and body depth named far"
    )
    p.add_argument("out", type=Path)
    p.add_argument(
        "--crop", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H")
    )
    p.add_argument("--scale", type=int, default=6)
    p.add_argument("--part", nargs=3, type=Path, metavar=("PHOTO", "RENDER", "POLYGON"))
    p.add_argument("--edge", nargs=3, type=Path, metavar=("PHOTO", "RENDER", "MASK"))
    args = p.parse_args(argv)
    with np.load(args.depth) as data:
        far = data["far"]
    layers = project(args.home, args.view, args.crop, far, args.scale)
    summary = {key: float(a.mean()) for key, a in layers.items()}
    if args.part:
        photo, render, polygon = args.part
        with Image.open(photo) as src, Image.open(render) as shot:
            if src.size != far.shape[::-1]:
                raise ValueError("photo and depth must share a pixel grid")
            summary["part"] = contrast(
                src.convert("RGB"),
                shot.convert("RGB"),
                json.loads(polygon.read_text()),
                args.crop,
                layers,
            )
    if args.edge:
        photo, render, mask = args.edge
        x, y, w, h = args.crop
        box = x, y, x + w, y + h
        with (
            Image.open(photo) as src,
            Image.open(render) as shot,
            Image.open(mask) as region,
        ):
            if src.size != far.shape[::-1] or region.size != src.size:
                raise ValueError("edge inputs must share a pixel grid")
            summary["edge"] = edge(
                src.crop(box),
                at_size(shot.convert("RGB"), src.size).crop(box),
                np.asarray(region.convert("L").crop(box)) > 0,
            )
    with args.out.open("xb") as output:
        np.savez(output, crop=args.crop, scale=args.scale, **layers)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
