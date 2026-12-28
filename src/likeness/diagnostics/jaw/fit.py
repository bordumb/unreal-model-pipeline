"""Measure signed jaw silhouette changes at each step on the original photos' pixel grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from likeness.diagnostics.jaw.outline import marked, measure
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear


def boundary(pixels, edges, plan, name):
    """Intersect projected mesh edges with scanlines without raster rounding."""
    axis = 0 if name == "profile" else 1
    start, end = plan[name][axis::2]
    u, v = pixels[:, axis], pixels[:, 1 - axis]
    a, b = edges.T
    low, high = np.minimum(u[a], u[b]), np.maximum(u[a], u[b])
    valid = (low < high) & (low <= end - 1) & (high >= start)
    a, b, low, high = a[valid], b[valid], low[valid], high[valid]
    xs = []
    for k in range(start, end):
        hits = (low <= k) & (high >= k)
        i, j = a[hits], b[hits]
        if not len(i):
            raise ValueError(f"No {name} edge at scanline {k}")
        x = v[i] + (k - u[i]) * ((v[j] - v[i]) / (u[j] - u[i]))
        lower, upper = plan[name][1 - axis :: 2]
        x = x[(x >= lower) & (x < upper)]
        if not len(x):
            raise ValueError(f"No {name} skin in diagnostic window at {k}")
        xs.append(x.min() if name == "left" else x.max())
    return np.array(xs)


def project(cameras, mesh, faces, plan):
    edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    result = {}
    for view, names in (("front", ("left", "right")), ("side", ("profile",))):
        xy, _ = clay.seen(cameras[view], mesh[view])
        for name in names:
            result[name] = boundary(xy, edges, plan, name)
    result["width"] = result["right"] - result["left"]
    return result


def report(home, plan, candidate=None, plot=None):
    shape = home / "shape"
    page = photos(home)
    cameras = json.loads((shape / "cameras.json").read_text())
    sources = {v: Image.open(home / page[v]["photo"]).convert("RGB") for v in ("front", "side")}
    ref = measure(sources["front"], sources["side"], plan)
    stand = wear.stand(shape)
    faces = heads.Shape().only(heads.SKIN).faces
    states = {}
    for label, mesh in [
        ("fit", np.load(shape / "head.npy")),
        ("requested", stand.back(wear.read(shape / "wanted.bin"))),
        ("conformed", np.load(shape / "worn.npy")),
    ]:
        states[label] = {view: mesh for view in cameras}
    states["posed"] = {v: stand.back(wear.read(shape / f"posed_{v}_head.bin")) for v in cameras}
    cams = dict.fromkeys(states, cameras)
    if candidate:
        cams["candidate"] = json.loads((candidate / "cameras.json").read_text())
        states["candidate"] = dict.fromkeys(cams["candidate"], np.load(candidate / "head.npy"))
    results, curves = {}, {}
    for view in sources:
        if tuple(cameras[view]["size"]) != sources[view].size:
            raise ValueError(f"{view} is on a different pixel grid")
    for label, mesh in states.items():
        if any(tuple(cams[label][v]["size"]) != sources[v].size for v in sources):
            raise ValueError(f"{label} has changed framing dimensions")
        outline = project(cams[label], mesh, faces, plan)
        curves[label] = {name: edge[:, None].repeat(3, axis=1) for name, edge in outline.items()}
        result = {}
        for name, edge in outline.items():
            delta = edge - ref[name][:, 1]
            result[name] = dict(
                median=float(np.median(delta)),
                rms=float(np.sqrt((delta**2).mean())),
                range=np.percentile(delta, [10, 90]).tolist(),
                edges=edge.tolist(),
            )
            print(
                f"{label} {name} {np.median(delta):+.3f} rms={result[name]['rms']:.3f}",
                np.percentile(delta, [10, 90]).round(3),
            )
        results[label] = result
    if plot:
        compare = ("fit", "candidate") if candidate else ("fit", "posed")
        names = ("left", "right", "profile")
        zoom = 2
        row_height = max((plan[k][3] - plan[k][1]) * zoom for k in names) + 24
        width = sum((plan[k][2] - plan[k][0]) * zoom + 12 for k in names)
        page = Image.new("RGB", (width, row_height * 2 + 32), "#171a1d")
        d = ImageDraw.Draw(page)
        d.text(
            (10, 6),
            "Teal   photograph      Orange   projected mesh      2x photo scale      No relighting or warp",
            fill="white",
        )
        for i, label in enumerate(compare):
            x = 6
            for k in names:
                image = sources["side" if k == "profile" else "front"]
                tile = marked(image, plan[k], k, ref, curves[label], ("#28f9cf", "#ff8449"), zoom)
                y = 30 + i * row_height
                d.text((x, y), f"{label.capitalize()}     {k}", fill="white")
                page.paste(tile, (x, y + 17))
                x += tile.width + 12
        page.save(plot)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            report(args.home, json.loads(args.plan.read_text())["jaw"], args.candidate, args.plot),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
