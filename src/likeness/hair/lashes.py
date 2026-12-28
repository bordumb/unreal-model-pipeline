"""Eyelashes, from the edges of the lids as they are on the head.

  .venv_mica/bin/python3 src/likeness/hair/lashes.py <character id>      after shape/wear.py; writes characters/<id>/hair/Lashes.glb
"""
import json, pathlib, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.hair import clearance, solid, strands
from likeness.shape import clay, heads, wear

MANY, LONG, WIDE = {1: 210, -1: 90}, {1: 0.82, -1: 0.42}, {1: 0.0068, -1: 0.005}      # upper lid 1, lower lid -1; cm
DARK = np.array([0.010, 0.007, 0.006])
SHARP = 4                                      # times the photo's own size: so finely the lids' edges are looked for


def edges(home, cam):
    """{(side, 1 upper or -1 lower): line on the lid's edge, from the nose outwards}, {side: middle of the eyeball}, and a depth map per eye. side: +1 is the person's left"""
    p, shape = np.load(home / "worn.npy"), heads.Shape().only(heads.SKIN, *heads.EYES)
    out, balls, rasters = {}, {}, {}
    for kind in heads.EYES:
        ball = p[np.unique(shape.faces[shape.kinds == kind])].mean(0)
        side = 1 if ball[0] > 0 else -1
        balls[side] = ball
        (x, y), _ = clay.seen(cam, ball)
        size = int(5.0 * SHARP * cam["zoom"] / np.linalg.norm(ball - cam["at"]))
        near = {**cam, "zoom": cam["zoom"] * SHARP, "size": [size, size], "mid": [size / 2 + (cam["mid"][0] - x) * SHARP, size / 2 + (cam["mid"][1] - y) * SHARP]}
        face, weight, depth = clay.raster(near, p, shape.faces)
        rasters[side] = near, depth
        eye = (face >= 0) & (shape.kinds[face] == kind)
        cols = np.flatnonzero(eye.sum(0) > 2)
        for up in (1, -1):
            row = np.array([np.flatnonzero(eye[:, c])[0] - 2 if up > 0 else np.flatnonzero(eye[:, c])[-1] + 2 for c in cols])
            line = (p[shape.faces[face[row, cols]]] * weight[row, cols][..., None]).sum(1)
            line = line[np.argsort(np.abs(line[:, 0]))]
            keep = np.linspace(0, len(line) - 1, 40).astype(int)
            wide = max(3, len(line) // 20)
            out[side, up] = np.stack([np.convolve(np.pad(line[:, i], wide, mode="edge"), np.ones(2 * wide + 1) / (2 * wide + 1), "valid") for i in range(3)], 1)[keep]
    return out, balls, rasters


def lift(points, cam, depth):
    """Leave clearance for the tube, even where a lash curls back towards the lower lid."""
    xy, z = clay.seen(cam, points)
    x, y = np.moveaxis(np.rint(xy).astype(int), -1, 0)
    # The nearest surface within a pixel covers the root's width and subpixel rounding.
    first = np.minimum.reduce([depth[(y + i).clip(0, len(depth) - 1), (x + j).clip(0, depth.shape[1] - 1)]
                               for i in (-1, 0, 1) for j in (-1, 0, 1)])
    return points - np.maximum(0, z - first + solid.LIES)[..., None] * clay.axes(cam)[2]


def grow(lines, balls, rasters, seed=3):
    """Upper ones in three rows, curving forward and up and spreading towards the temple; lower ones thin and short."""
    c, out = np.random.default_rng(seed), []
    for (side, up), line in lines.items():
        many = MANY[up]
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        u = np.sort(c.uniform(0.12 if up > 0 else 0.25, 0.98 if up > 0 else 0.92, many))
        root = np.stack([np.interp(u * far[-1], far, line[:, i]) for i in range(3)], 1)
        away = root - balls[side]
        away /= np.linalg.norm(away, axis=1, keepdims=True)
        root = root + away * 0.05 * c.random((many, 1)) + np.array([0, 0, up]) * c.random((many, 1)) * 0.03
        fan = np.stack([side * (u - 0.36) * 1.25, 0 * u, 0 * u], 1)
        ahead = away * [0.35, 1, 0.15] + fan
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        size = LONG[up] * np.interp(u, [0, 0.3, 0.75, 1], [0.3, 0.7, 1.0, 0.95]) * c.uniform(0.6, 1.08, many)
        first = np.stack([0 * u, 0 * u, -0.5 - 0.3 * u if up > 0 else -0.55 + 0 * u], 1)
        clump = c.normal(size=(many // 4 + 1, 3))[np.arange(many) // 4] * 0.09 + c.normal(size=(many, 3)) * 0.06
        t = np.linspace(0, 1, 9)[None, :, None]
        hairs = root[:, None] + size[:, None, None] * ((ahead + first + clump)[:, None] * t * 0.8 + np.array([0, 0, 0.70 if up > 0 else -0.35]) * 0.45 * t ** 2.2)
        out.append((lift(hairs, *rasters[side]), WIDE[up] * c.uniform(0.8, 1.15, many), np.tile(DARK, (many, 1))))
    return out


def extension(green, depth, centre, scale, leading, direction):
    """Measure the far lash peeking past the bridge. A dark wall, long hair
    or a poor profile is no evidence that a longer lash is needed."""
    h, w = green.shape
    radius, outside = round(0.5 * scale), round(1.2 * scale)
    if not (12 <= scale and radius < centre < h - radius and outside < w):
        return 0.
    rows = []
    for y in range(centre - radius, centre + radius + 1):
        row = np.flatnonzero(np.isfinite(depth[y, ::direction]))
        if not len(row) or row[0] < outside:
            return 0.
        edge = row[0]
        strip = green[y, ::direction][edge - outside:edge][::-1]
        wall = strip[round(.75 * scale):]
        if wall.mean() < 48 or np.ptp(wall) > 20:
            return 0.
        # Permit up to 2 pixels of disagreement at the nose. Reject marks
        # separated from it and require a clean background above and below.
        if strip[:2].min() >= .8 * wall.mean():
            continue
        stop = np.flatnonzero(strip[2:] >= .8 * wall.mean())
        reach = int(stop[0]) + 2 if len(stop) else outside
        if reach > .65 * scale:
            return 0.
        if reach > max(2, .22 * scale):
            rows.append((y, leading - (edge - reach)))
    if (len(rows) < 3 or rows[-1][0] - rows[0][0] >= .6 * scale
            or any(y - x > 2 for (x, _), (y, _) in zip(rows, rows[1:]))
            or rows[0][0] <= centre - radius + 1 or rows[-1][0] >= centre + radius - 1):
        return 0.
    # One thin, stray extremum should never decide length for both eyes.
    gap = sorted(dx for _, dx in rows)[-2]
    return float(np.clip(gap / scale, 0, .5))


def profile(home, cameras, bundles):
    """Only an actual measured profile can request an extension."""
    from likeness.photos.page import photos
    cam = cameras.get("side")
    pose = home / "shape/posed_side_head.bin"
    if not cam or not pose.is_file() or not (home / "measured.json").is_file():
        return 0.
    forward = clay.axes(cam)[0, 1]
    if abs(forward) < .96:
        return 0.
    import cv2
    page = photos(home)
    if "side" not in page:
        return 0.
    image = cv2.imread(str(home / page["side"]["photo"]))
    if image is None or image.shape[1::-1] != tuple(cam["size"]):
        raise ValueError("profile size differs from the fitted camera")
    p = wear.stand(home / "shape").back(wear.read(pose))
    mesh = heads.Shape().only(heads.SKIN, *heads.EYES)
    depth = clay.raster(cam, p, mesh.faces)[2]
    xy, z = max((clay.seen(cam, q) for q, _, _ in bundles[::2]), key=lambda view: view[1].mean())
    scale = cam["zoom"] / z.mean()
    centre = round(xy[:, 0, 1].min() + .1 * scale)
    side = 1 if forward < 0 else -1
    leading = xy[:, -1, 0] if side > 0 else image.shape[1] - 1 - xy[:, -1, 0]
    return extension(image[..., 1], depth, centre, scale, leading.min(), side)


def lengthen(bundle, reach, lid):
    """Transfer the curved upper rim to the shaft as well as the roots.
    A sparse set of leading hairs reaches forward, with shorter fibres in
    between. All coordinates are in the head's frame, in centimetres.
    """
    if not reach:
        return bundle
    p, width, shade = bundle
    end = p[:, -1] - p[:, 0]
    forward = end[:, 1]
    guard = np.zeros(len(p), bool)
    for i in np.argsort(-forward, kind="stable"):
        if forward[i] > .20 and not guard[max(0, i - 2):i + 3].any():
            guard[i] = True
    # The two lids are sampled from the nasal corner towards the temple.
    # Transfer their individual heights before curl or tip length is added.
    x, root = np.abs(lid[:, 0]), np.abs(p[:, 0, 0])
    if x[-1] - x[0] < 1e-6:
        return bundle
    along = np.clip((root - x[0]) / (x[-1] - x[0]), 0, 1)
    height = np.interp(root, x, lid[:, 2])
    fall = height.max() - height
    room = np.clip(1.55 - 2.7 * np.abs(along - .45), 0, 1)
    strength = room * np.clip((forward - .10) / .16, 0, 1)
    rise = np.clip(.80 * (-.02 - .55 * fall - end[:, 2]), -.12, .08) * strength
    # Within the high part of the arch, guards inserted in the top row
    # turn upward. The lower row reaches forward. Both retain the tangent
    # variation of their original clumps instead of sharing a target tip.
    span = .60 * np.ptp(lid[:, 2])
    u = np.clip((span - fall) / max(span, 1e-6), 0, 1)
    layer = np.clip((p[:, 0, 2] - height) / .035, 0, 1)
    arch = u * u * (3 - 2 * u) * np.clip(forward / .38, 0, 1)
    curl = arch * strength * np.where(guard, .03 + .44 * layer, .035 * layer)
    extra = reach * strength * np.where(guard, 1 - .92 * layer, 0.)
    # Turning up shortens forward travel. Cap the bend so even the
    # shortest guard retains positive forward speed at the tip.
    bend = np.minimum(.48 * np.maximum(forward, 0), curl * curl / (2 * np.maximum(.18, forward + extra)))
    t = np.linspace(0, 1, p.shape[1])
    out = p.copy()
    out[..., 1] += extra[:, None] * t - bend[:, None] * t ** 2
    out[..., 2] += rise[:, None] * (t * (2 - t)) + curl[:, None] * t ** 2
    if span < 1e-6:
        return out, width * (1 - .75 * np.maximum(extra, curl)), shade
    return separate(out, width, shade, forward, guard, fall, np.ptp(lid[:, 2]))


def separate(points, width, shade, forward, guard, fall, height):
    """Give long, separated guards enough width to survive the tip taper.
    Shorten and thin the backing row rather than thickening the entire band.
    """
    lengths = np.linalg.norm(points[:, -1] - points[:, 0], axis=1)
    leading = np.zeros(len(width), bool)
    for i in np.argsort(-lengths, kind="stable"):
        neighbours = leading[max(0, i - 4):i + 5]
        if guard[i] and forward[i] > .26 and not neighbours.any():
            leading[i] = True
    u = np.clip(1 - fall / height / .8, 0, 1)
    strength = u * u * (3 - 2 * u) * np.clip((forward - .12) / .16, 0, 1)
    backing = strength * ~leading
    # Preserve forward travel on the final straight segment of the
    # exported tube, even if the tip is turning almost vertically.
    step = points[:, -1, 1] - points[:, -2, 1]
    spare = .96 * (points.shape[1] - 1) * np.maximum(step, 0)
    shorter = np.minimum(.36 * backing * np.maximum(forward, 0), spare)
    points[..., 1] -= shorter[:, None] * np.linspace(0, 1, points.shape[1])
    widths = width * (1 - .57 * backing + 1.05 * leading * strength)
    return points, widths, shade


def surface(points):
    """Triangles of the face and both eyes. Each mesh has its own winding."""
    shape = heads.Shape()
    parts = [shape.faces[shape.kinds == k] for k in (heads.SKIN, *heads.EYES)]
    way = np.concatenate([np.full(len(f), clay.facing(points, f)) for f in parts])
    return solid.Solid(points[np.concatenate(parts)], way)


def checked(bundles, head, poses=()):
    """Lashes stay fixed to the head. Lift them once, then check the same strands against every pose."""
    out = []
    for points, width, shade in bundles:
        fixed, kept = solid.outside(points, lambda p: {"": p}, {"": head})
        for mesh in (head, *poses):
            mesh.clear(fixed, "lashes")
        out.append((fixed, width[kept], shade[kept]))
    return out


def main(who):
    home = ROOT / f"characters/{who}"
    shape = home / "shape"
    cameras = json.loads((shape / "cameras.json").read_text())
    lines, balls, rasters = edges(shape, cameras["front"])
    stand = wear.stand(shape)
    poses = [surface(stand.back(wear.read(p))) for p in sorted(shape.glob("posed_*_head.bin"))]
    head = surface(np.load(shape / "worn.npy"))
    bundles = grow(lines, balls, rasters)
    recipe = home / "recipe.json"
    request = json.loads(recipe.read_text()).get("lashes", {}) if recipe.is_file() else {}
    reach = profile(home, cameras, bundles) if isinstance(request, dict) and request.get("profile") is True else 0.
    upper = [line for (_, up), line in lines.items() if up > 0]
    bundles[::2] = [lengthen(one, reach, line) for one, line in zip(bundles[::2], upper, strict=True)]
    bundles = checked(bundles, head, poses)
    print(f"{who}: upper lash extension {10 * reach:.2f} mm")
    # Verify the actual float32 tube walls, including the change to glTF's axes and metres.
    groups = [strands.buffers(group, stand.there) for group in strands.pieces(bundles)]
    for packed in groups:
        vertices = packed[0][:, (0, 2, 1)].astype(float) * 100
        for mesh in (head, *poses):
            obstacles = stand.there(mesh.t)
            # The containment probe needs outward faces in body coordinates.
            backward = (np.cross(obstacles[:, 1] - obstacles[:, 0], obstacles[:, 2] - obstacles[:, 0])
                        * (mesh.out @ stand.turn)).sum(1) < 0
            obstacles[backward] = obstacles[backward, ::-1]
            clearance.check(vertices, packed[-1].reshape(-1, 3), obstacles, "lashes")
    many = strands.write_meshes(home / "hair/Lashes.glb", groups)
    print(f"{who}: lashes, {many} triangles; lids {', '.join(f'{np.linalg.norm(np.diff(l, axis=0), axis=1).sum():.1f}' for l in lines.values())} cm long")


if __name__ == "__main__":
    main(*sys.argv[1:])
