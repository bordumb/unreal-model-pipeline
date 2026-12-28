"""Audit strands projecting from the nape into a tied hairstyle on one fitted camera grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from likeness.hair import clearance
from likeness.photos.page import photos
from likeness.shape import clay, wear

COLORS = dict(straight="#ef4537", curved="#e89414", free="#02b19a", uncertain="#9f80bf")


def inside(xy, rect, border=0):
    return ((xy >= np.subtract(rect[:2], border)) & (xy < np.add(rect[2:], border))).all(-1)


def check_plan(plan, far, cam):
    if far.shape[::-1] != tuple(cam["size"]) or np.isnan(far).any() or (far <= 0).any():
        raise ValueError("invalid wearer depth")
    if not plan["regions"] or "bun" in plan["regions"] or not (0 < plan["straight"] < 1):
        raise ValueError("need regions and a straightness limit between zero and one")
    for rect in (plan["crop"], plan["bun"], *plan["regions"].values()):
        lft, top, right, btm = rect
        if not all(isinstance(v, int) for v in rect) or not (
            0 <= lft < right <= far.shape[1] and 0 <= top < btm <= far.shape[0]
        ):
            raise ValueError("invalid camera rectangle")
        if (np.subtract(rect[:2], plan["crop"][:2]) < 0).any() or (
            np.subtract(rect[2:], plan["crop"][2:]) > 0
        ).any():
            raise ValueError("all boxes must fit in crop")


def slices(vertices, faces):
    """Read every separate tube, regardless of the number of rings per strand."""
    if len(vertices) % 3 or len(faces) % 6 or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("invalid packed geometry")
    rings = faces[::6, 2].astype(np.int64) // 3
    steps = np.diff(rings)
    if rings[0] or rings[-1] + 2 != len(vertices) // 3 or not ((steps == 1) | (steps == 2)).all():
        raise ValueError("nonconsecutive packed rings")
    for start in range(0, len(rings), 65536):
        group = faces[6 * start : 6 * (start + 65536)].reshape(-1, 18)
        if (
            not (group.min(1) == rings[start : start + len(group)] * 3).all()
            or not (group.max(1) == group.min(1) + 5).all()
        ):
            raise ValueError("invalid triangle strip")
    return np.r_[0, rings[1:][steps == 2], len(vertices) // 3]


def samples(xy, z):
    """Half-pixel steps plus the exact tip. Inverse depth interpolates in screen space."""
    delta = np.diff(xy, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(length).all() or not np.isfinite(z).all() or length.sum() > 1e5 or min(z) <= 0:
        raise ValueError("invalid strand projection")
    count = np.maximum(np.ceil(2 * length).astype(int), 1)
    i = np.repeat(np.arange(len(count)), count)
    u = (np.arange(len(i)) - (np.cumsum(count) - count)[i]) / count[i]
    q = np.vstack((xy[i] + u[:, None] * delta[i], xy[-1]))
    d = np.r_[1 / ((1 - u) / z[i] + u / z[i + 1]), z[-1]]
    return q, d


def classify(xy, z, far, plan):
    q, d = samples(xy, z)
    x, y = np.rint(q).astype(int).T
    valid = (x >= 0) & (x < far.shape[1]) & (y >= 0) & (y < far.shape[0])
    depth = np.zeros_like(d)
    depth[valid] = far[y[valid], x[valid]]
    seen = d < depth
    air = depth >= 1e5
    walk = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    ratio = float(np.linalg.norm(xy[-1] - xy[0]) / max(walk, 1e-8))
    bun = plan["bun"]
    for region, rect in plan["regions"].items():
        hit = inside(q, rect) & seen
        if not hit.any():
            continue
        before = np.flatnonzero(hit)[0]
        # Paths entering the tie then leaving it cannot establish a free wisp here.
        if seen[-1] and inside(q[-1], bun) and not inside(q[0], bun):
            kind = "straight" if ratio > plan["straight"] else "curved"
        elif seen[-1] and inside(q[-1], plan["crop"]) and not inside(q, bun, 1).any():
            kind = "free"
        else:
            kind = "uncertain"
        info = dict(
            region=region,
            kind=kind,
            straightness=ratio,
            over_air=bool((hit & air).any()),
            over_skin=bool((hit & ~air).any()),
            tip_visible=bool(seen[-1]),
            tip_near_bun_boundary=bool(inside(q[-1], bun, 1) != inside(q[-1], bun, -1)),
            grazes=bool(np.linalg.norm(np.diff(q, axis=0), axis=1)[hit[:-1] & hit[1:]].sum() < 1),
            entry_xy=q[before].tolist(),
        )
        yield info, q[hit]


def inspect(home, plan, far, cam, paths=False):
    stand = wear.stand(home / "shape")
    for name in ("Hair", f"Nape_{plan['view']}"):
        for chunk, (points, faces) in enumerate(clearance.meshes(home / "hair" / f"{name}.glb")):
            start = slices(points, faces)
            rings = points.reshape(-1, 3, 3)
            centres = rings.mean(axis=1)
            canonical = stand.back(centres)
            xy, z = clay.seen(cam, canonical)
            low = np.minimum.reduceat(xy, start[:-1], axis=0)
            high = np.maximum.reduceat(xy, start[:-1], axis=0)
            possible = np.zeros(len(low), bool)
            for rect in plan["regions"].values():
                possible |= ((low < rect[2:]) & (high >= rect[:2])).all(1)
            for j in np.flatnonzero(possible):
                a, b = start[j : j + 2]
                for stats, hit in classify(xy[a:b], z[a:b], far, plan):
                    width = np.linalg.norm(rings[[a, b - 1], 0] - rings[[a, b - 1], 1], axis=1) * 20 / np.sqrt(3)
                    if width[0] <= 0:
                        raise ValueError("zero-width root")
                    stats.update(
                        part=name,
                        mesh=chunk,
                        strand=int(j),
                        length_mm=float(np.linalg.norm(np.diff(centres[a:b], axis=0), axis=1).sum() * 10),
                        root_mm=float(width[0]),
                        tip_mm=float(width[1]),
                        taper=float(width[1] / width[0]),
                        tip_xy=xy[b - 1].tolist(),
                    )
                    if paths:
                        stats["canonical_cm"] = canonical[a:b].tolist()
                    yield stats, hit


def summary(rows):
    def counts(group):
        return {k: sum(s["kind"] == k for s in group) for k in COLORS}

    def spread(group):
        return {
            k: np.percentile([s[k] for s in group], [10, 50, 90]).tolist() if group else None
            for k in ("length_mm", "taper", "root_mm", "tip_mm", "straightness")
        }

    return dict(
        paths=len(rows),
        counts=counts(rows),
        air=counts([s for s in rows if s["over_air"]]),
        skin=counts([s for s in rows if s["over_skin"]]),
        graze=sum(s["grazes"] for s in rows),
        tip_near_bun_boundary=sum(s["tip_near_bun_boundary"] for s in rows),
        by_part={
            name: counts([r for r in rows if r["part"] == name]) for name in sorted({s["part"] for s in rows})
        },
        p10_median_p90={k: spread([s for s in rows if s["kind"] == k]) for k in COLORS},
    )


def run(home, plan, far, out, paths=False):
    view = plan["view"]
    cam = json.loads((home / "shape/cameras.json").read_text())[view]
    check_plan(plan, far, cam)
    photo = Image.open(home / photos(home)[view]["photo"]).convert("RGB")
    if photo.size != tuple(cam["size"]):
        raise ValueError("photo and camera grids differ")
    left, top, right, bottom = plan["crop"]
    scale = 3
    w, h = (right - left) * scale, (bottom - top) * scale
    board = Image.new("RGB", (max(504, w * 2 + 8), h + 62), "#20242a")
    pic = photo.crop(plan["crop"]).resize((w, h), Image.Resampling.NEAREST)
    board.paste(pic, (0, 24))
    board.paste(pic, (w + 8, 24))
    draw = ImageDraw.Draw(board)
    draw.text((6, 5), "Source", fill="white")
    draw.text((w + 14, 5), "Packed paths in window", fill="white")
    for i, (key, c) in enumerate(COLORS.items()):
        draw.text((5 + i * 120, h + 34), key, fill=c)
    origin = np.array([w + 8, 24])

    def local(q):
        return ((q - np.array([left, top]) + 0.5) * scale + origin).astype(int)

    for key, box in {"bun": plan["bun"], **plan["regions"]}.items():
        a, b = local(np.array(box).reshape(2, 2))
        draw.rectangle([tuple(a), tuple(b - 1)], outline="#bbbbbb")
        draw.text((int(a[0]), int(a[1]) - 13), key, fill="white", stroke_width=1, stroke_fill="black")
    rows = []
    for info, hit in inspect(home, plan, far, cam, paths):
        draw.point([tuple(p) for p in local(hit)], fill=COLORS[info["kind"]])
        if info["kind"] == "free":
            x, y = local(info["tip_xy"])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=COLORS["free"])
        rows.append(info)
    result = dict(
        plan=plan,
        regions={k: summary([s for s in rows if s["region"] == k]) for k in plan["regions"]},
        strands=rows,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "bridges.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    board.save(out / "bridges.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "plan", "depth", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--paths", action="store_true", help="Include canonical XYZ root-to-tip centreline in cm")
    args = p.parse_args()
    run(args.home, json.loads(args.plan.read_text()), np.load(args.depth)["far"], args.out, args.paths)
