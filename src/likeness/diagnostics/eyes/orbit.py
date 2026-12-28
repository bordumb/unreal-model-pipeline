"""Check the visible brow arch against the outer lid and the fitted orbit, without re-registering images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from likeness.diagnostics.shared import capture
from likeness.diagnostics.shared.compare import at_size
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear


def window(light, rect, pad=0):
    x0, y0, x1, y1 = rect
    if not (0 <= x0 <= x1 - 3 and x1 <= light.shape[1] and pad <= y0 <= y1 - 3 and y1 <= light.shape[0] - pad):
        raise ValueError("window or sampling margins exceed photo")
    return rect


def trace_brow(light, rect, contrast):
    """Centroid of dark pigment relative to a slope through clean margins."""
    x0, y0, x1, y1 = window(light, rect)
    cols = cv2.GaussianBlur(light, (5, 5), 1.15)[y0:y1, x0:x1]
    if len(cols) < 24 or cols.shape != (y1 - y0, x1 - x0):
        raise ValueError("need a brow window with two clean margins")
    base = np.linspace(cols[:9].mean(0), cols[-9:].mean(0), len(cols))
    depth = base - cols
    weight = np.maximum(depth - 15, 0.0) ** 1.5
    valid = depth.max(0) > contrast
    center = np.arange(y0, y1) @ weight / np.maximum(1, weight.sum(0))
    # Require a continuous run to suppress single-pixel dark flecks.
    runs = np.split(np.flatnonzero(valid), np.where(np.diff(np.flatnonzero(valid)) > 1)[0] + 1)
    main = max(runs, key=len)
    if len(main) < 9:
        raise ValueError("no continuous brow trace")
    return np.column_stack((x0 + main, center[main]))


def outer_lid(light, rect, contrast):
    """Visible end of a dark upper-lid band. This can include outer lashes."""
    x0, y0, x1, y1 = window(light, rect, 4)
    row = cv2.GaussianBlur(light, (3, 3), 0.65)
    x = np.arange(x0, x1)
    y = y0 + row[y0:y1, x].argmin(0)
    strength = (row[y - 4, x] + row[y + 4, x]) * 0.5 - row[y, x]
    valid = (strength >= contrast) & (y > y0) & (y < y1 - 1)
    ends = np.flatnonzero(np.convolve(valid.astype(int), np.ones(3, int), "valid") == 3) + 2
    if not len(ends):
        raise ValueError("no stable outer lid")
    end = ends[-1]
    return np.column_stack((x[: end + 1], y[: end + 1]))


def sample(points, x):
    return np.interp(x, points[:, 0], points[:, 1], left=np.nan, right=np.nan)


def describe(light, plan, threshold):
    brow = {v: trace_brow(light[v], plan[v], threshold + 5) for v in ("front", "side")}
    lid = outer_lid(light["side"], plan["lid"], threshold)
    side = brow["side"]
    apex = side[np.argmin(np.convolve(side[:, 1], np.ones(7) / 7, "valid")) + 3]
    x = lid[-1, 0] - np.arange(4, 21)
    distance = sample(lid, x) - sample(side, x)
    valid = np.isfinite(distance)
    if valid.sum() < 5:
        raise ValueError("insufficient brow/lid overlap")
    ends = lid[-1].astype(float)
    # Three-column medians at fixed distances from the endpoint. Positive bow is above the chord.
    bands = sample(lid, ends[0] - np.array([20, 12, 4])[:, None] + np.arange(-1, 2))
    if not np.isfinite(bands).all():
        raise ValueError("need at least 22 columns up to the outer lid")
    left, mid, right = np.median(bands, axis=1)
    return (
        dict(
            lid_fall_px=float(right - left),
            lid_bow_px=float((left + right) * 0.5 - mid),
            corner=ends.tolist(),
            apex=apex.tolist(),
            tail=side[-1].tolist(),
            tail_from_corner=(side[-1] - ends).tolist(),
            apex_from_corner=(apex - ends).tolist(),
            lid_gap_median=float(np.median(distance[valid])),
            lid_samples=int(valid.sum()),
            front_tail=brow["front"][-1].tolist(),
        ),
        brow,
        lid,
    )


def wrap(home, plan, front):
    """Carry the front trace through skin triangles into the posed side view."""
    shape = home / "shape"
    cams = json.loads((shape / "cameras.json").read_text())
    st = wear.stand(shape)
    faces = heads.Shape().only(heads.SKIN).faces
    posed = {v: st.back(wear.read(shape / f"posed_{v}_head.bin")) for v in ("front", "side")}

    def tile(view):
        left, top, right, bottom = plan[view]
        cam = cams[view]
        return clay.raster(
            dict(cam, size=(right - left, bottom - top), mid=np.subtract(cam["mid"], [left, top])),
            posed[view],
            faces,
        )

    face, w, _ = tile("front")
    x, y = (np.rint(front).astype(int) - plan["front"][:2]).T
    on = face[y, x] >= 0
    x, y = x[on], y[on]
    q = (posed["side"][faces[face[y, x]]] * w[y, x, :, None]).sum(axis=1)
    uv, z = clay.seen(cams["side"], q)
    depth = tile("side")[2]
    u, v = (np.rint(uv).astype(int) - plan["side"][:2]).T
    ok = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    ok[ok] = abs(depth[v[ok], u[ok]] - z[ok]) < 0.12
    f = (posed["front"][faces[face[y, x]]] * w[y, x, :, None]).sum(axis=1)
    return uv[ok], f[ok], q[ok], cams


def depth_limit(front_xyz, side_xyz, cams, target, limit_mm):
    """Allow independent motion on each frontal ray. This deliberately relaxes mesh continuity."""
    if not np.isfinite(limit_mm) or limit_mm <= 0:
        raise ValueError("depth limit must be positive")
    ray = front_xyz - cams["front"]["at"]
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    moves = np.linspace(-limit_mm, limit_mm, 201)[None, :, None] * ray[:, None, :] / 10
    side, _ = clay.seen(cams["side"], side_xyz[:, None, :] + moves)
    delta = side[:, :, 1] - sample(target, side[:, :, 0])
    keep = np.isfinite(delta[:, 100])
    if keep.sum() < 5:
        raise ValueError("not enough projected brow samples")
    chosen = np.argmin(np.where(np.isfinite(delta), np.abs(delta), np.inf), axis=1)
    best = side[np.arange(len(chosen)), chosen]
    unchanged = clay.seen(cams["front"], front_xyz)[0]
    varied = clay.seen(cams["front"], front_xyz[:, None, :] + moves)[0]
    return dict(
        limit_mm=limit_mm,
        observed=residual(side[keep, 100], target),
        optimistic=residual(best[keep], target),
        front_drift_px=float(np.max(np.linalg.norm(varied - unchanged[:, None], axis=2))),
        side_motion_px=np.max(abs(side - side[:, 100:101]), axis=(0, 1)).tolist(),
        at_limit=int(np.isin(chosen[keep], [0, 200]).sum()),
        best_projection=best[keep].tolist(),
    )


def residual(a, b):
    delta = a[:, 1] - sample(b, a[:, 0])
    values = delta[np.isfinite(delta)]
    if len(values) < 5:
        raise ValueError("insufficient common trace")
    return dict(
        n=len(values),
        median_px=float(np.median(values)),
        median_abs_px=float(np.median(abs(values))),
        p10_p90_px=np.percentile(values, [10, 90]).tolist(),
    )


def levels(side, lids, band):
    """Compare the same columns of the two images. This distinguishes shared eye drift from spacing."""
    xs = np.arange(*band)

    def delta(rows):
        return sample(rows["render"], xs) - sample(rows["photo"], xs)

    brow = delta(side)
    lid = delta(lids)
    keep = np.isfinite(brow) & np.isfinite(lid)
    if keep.sum() < 5:
        raise ValueError("not enough overlap to compare brow and lid at the same x")
    return dict(
        n=int(keep.sum()),
        brow_px=float(np.median(brow[keep])),
        lid_px=float(np.median(lid[keep])),
        relative_px=float(np.median((brow - lid)[keep])),
    )


def pose_checks(home, page):
    """Use fitted skin correspondences outside the eye and compare the posed lid to the solved head."""
    from likeness.shape.solve import PLACES

    shape = home / "shape"
    cam = json.loads((shape / "cameras.json").read_text())["side"]
    marks = page["side"]["places"]
    st = wear.stand(shape)
    posed = st.back(wear.read(shape / "posed_side_head.bin"))
    before = np.load(shape / "head.npy")
    anchors = {}
    for tag in ("nose", "ear_l", "ear_r"):
        region = marks.get(tag, {})
        if "points" not in region:
            continue
        valid = np.array(region["sure"]) >= 0.5
        if valid.sum() < 5:
            continue
        uv, _ = clay.seen(cam, posed[np.asarray(region["points"])[valid]])
        delta = uv - np.asarray(region["at"])[valid]
        anchors[tag] = dict(
            n=len(delta),
            delta_xy_px=np.median(delta, axis=0).tolist(),
            y_10_90=np.percentile(delta[:, 1], [10, 90]).tolist(),
        )
    lids = {}
    for tag in ("lid_up_l", "lid_up_r"):
        if tag not in marks:
            continue
        ids, share = PLACES[tag]
        fit, final = [clay.seen(cam, (p[ids] * share[:, :, None]).sum(axis=1))[0] for p in (before, posed)]
        lids[tag] = dict(
            min_sure=float(min(marks[tag]["sure"])),
            fit_to_pose_px=np.median(final - fit, axis=0).tolist(),
            max_fit_to_pose_px=float(np.max(np.linalg.norm(final - fit, axis=1))),
        )
    return dict(anchors=anchors, lids=lids)


def evaluate(home, render, plan, out):
    page = photos(home)
    groups = {"photo": {}, "render": {}}
    for v in ("front", "side"):
        pic = Image.open(home / page[v]["photo"]).convert("RGB")
        raw = capture(render, v)
        if raw.size != tuple(a * plan["times"] for a in pic.size):
            raise ValueError("raw render dimensions changed")
        groups["photo"][v] = pic
        groups["render"][v] = at_size(raw, pic.size)
    if "depth_mm" in plan and "wrap_band" not in plan:
        raise ValueError("a depth study requires wrap_band")
    arches = {}
    results = {"plan": plan}
    lids = {}
    for name, pics in groups.items():
        light = {v: cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY).astype(float) for v, img in pics.items()}
        res, brow, lid = describe(light, plan, 25)
        projected, front_xyz, side_xyz, cams = wrap(home, plan, brow["front"])
        res["sensitivity"] = [describe(light, plan, t)[0] for t in (20, 30)]
        res["wrap_to_side"] = residual(projected, brow["side"])
        if "wrap_band" in plan:
            left, right = plan["wrap_band"]
            region = (left <= projected[:, 0]) & (projected[:, 0] < right)
            res["wrap_band_to_side"] = residual(projected[region], brow["side"])
            if "depth_mm" in plan:
                res["depth_limit"] = depth_limit(
                    front_xyz[region], side_xyz[region], cams, brow["side"], plan["depth_mm"]
                )
        res["projection"] = projected.tolist()
        res["traces"] = {k: a.tolist() for k, a in brow.items()}
        res["lid"] = lid.tolist()
        arches[name] = brow
        lids[name] = lid
        results[name] = res
    for k in ("front", "side"):
        results[k + "_delta"] = residual(arches["render"][k], arches["photo"][k])
    results["lid_delta"] = residual(lids["render"], lids["photo"])
    if "wrap_band" in plan:
        results["relative_level"] = levels(
            {k: rows["side"] for k, rows in arches.items()}, lids, plan["wrap_band"]
        )
        if (home / "shape/head.npy").is_file():
            results["pose_checks"] = pose_checks(home, page)
    out.mkdir(parents=True, exist_ok=False)
    (out / "measurements.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    left, t, r, _ = plan["side"]
    bottom = plan["lid"][3] + 10
    scale = 6
    w, h = (r - left + 24) * scale, (bottom - t) * scale
    board = Image.new("RGB", (2 * w + 12, h + 70), "#1c2229")
    d = ImageDraw.Draw(board)
    for i, name in enumerate(groups):
        x = i * (w + 12)
        d.text((x + 8, 8), name.capitalize(), fill="white")
        crop = groups[name]["side"].crop((left - 12, t, r + 12, bottom))
        board.paste(crop.resize((w, h), Image.Resampling.NEAREST), (x, 28))

        def point(q):
            return (x + (q[0] - left + 12.5) * scale, 28 + (q[1] - t + 0.5) * scale)

        for chain, c in [(arches[name]["side"], "#63f3ea"), (lids[name], "#fff3b3")]:
            d.line([point(p) for p in chain], fill=c, width=2)
        for p in results[name]["projection"]:
            u, v = point(p)
            d.ellipse((u - 1, v - 1, u + 1, v + 1), fill="#ff7755")
        for p in results[name].get("depth_limit", {}).get("best_projection", []):
            u, v = point(p)
            d.ellipse((u - 2, v - 2, u + 2, v + 2), outline="#d198ff")
    if "depth_mm" in plan:
        d.text(
            (8, h + 54),
            f"Violet   best independent displacement within ±{plan['depth_mm']:g} mm along each front camera ray",
            fill="#d198ff",
        )
    d.text(
        (8, h + 40),
        "Teal   side brow     /     Orange   front brow projected through the mesh     /     Cream   visible upper lid band",
        fill="white",
    )
    board.save(out / "orbit.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "render", "plan", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    evaluate(args.home, args.render, json.loads(args.plan.read_text()), args.out)
