"""The hair drawn over the photo's bare skin, without Unreal: the hairline can be judged in about a minute.

  .venv_mica/bin/python3 src/likeness/hair/preview.py <character id> <out.png>      FRINGE=strands before it: the hairline as strands and not on the skin

Above the photo, below ours: the parting, before the ear, the nape. Strands are flat lines here, without light: it shows where they lie, how thick and how dense, not how they shine.
"""
import pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.hair import comb as grow
from likeness.hair.ground import step
from likeness.light import match

PARTS = {"front": [(0.36, 0.10, 0.72, 0.26)], "side": [(0.28, 0.30, 0.66, 0.50), (0.45, 0.50, 0.72, 0.66)]}          # shares of the photo: left, top, right, bottom
FINE, WIDE = 5, 800                            # so many times finer it is drawn than shown; pixels that each part is wide


def strands(im, view, bundles, name, corner, scale):
    """Every hair as a line on im, the farthest first."""
    chance = np.random.default_rng(0)
    for points, held, width, colour in bundles:
        xy, z = view.at(held[name].reshape(-1, 3))
        seen = (z < view.read(view.far, xy, 1e5) + 0.1).reshape(points.shape[:2])
        xy = ((xy.reshape(*points.shape[:2], 2) - corner + 0.5) * scale * 16).round().astype(int)
        near = ((xy > -3200) & (xy < np.array(im.shape[1::-1]) * 16 + 3200)).all(-1).any(1) & (seen.sum(1) > 1)
        order = np.flatnonzero(near)
        for i in order[np.argsort(-z.reshape(points.shape[:2])[order].mean(1))]:
            some = np.flatnonzero(seen[i])
            shade = (np.asarray(colour[i, :3]) * (1 + 2.2 * chance.random() ** 3)).tolist()
            cv2.polylines(im, [xy[i, some[0]:some[-1] + 1].reshape(-1, 1, 2)], False, shade, max(1, int(round(width[i] * view.near * scale))), cv2.LINE_AA, 4)


def main(who, out):
    comb = grow.Comb(ROOT / f"characters/{who}")
    tone = comb.ground.tone
    bundles = grow.grown(comb, grow.chosen(comb, comb.roots(grow.POOL[comb.kind])))
    bundles = grow.finish(bundles, comb.traits, comb.ground.ears, tubes=False)
    if not grow.GRAFT:
        bundles.append((*comb.traced, np.tile(tone, (len(comb.traced[0]), 1))))
    bundles = [(p, comb.in_views(p), np.broadcast_to(w, len(p)), c) for p, w, c in comb.outside(bundles)]
    rows = []
    for name, parts in PARTS.items():
        view = comb.views[name]
        high, wide = view.cover.shape
        painted = grow.split(view, tone)[1] if grow.GRAFT else comb.rest[name] * (1 - step(comb.rest[name], *grow.FLAT))
        for left, top, right, bottom in parts:
            part = np.s_[int(top * high):int(bottom * high), int(left * wide):int(right * wide)]
            scale = FINE * max(1, round(500 / (part[1].stop - part[1].start)))
            larger = lambda a: cv2.resize(np.asarray(a)[part].astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            on = np.clip(larger(painted), 0, 1)[..., None]
            ours = larger(view.bare) * (1 - on) + tone.astype(np.float32) * on
            strands(ours, view, bundles, name, [part[1].start, part[0].start], scale)
            size = (WIDE, int(WIDE * ours.shape[0] / ours.shape[1]))
            rows.append(np.vstack([cv2.resize(match.picture(a), size, interpolation=cv2.INTER_AREA) for a in (larger(view.colour), ours)]))
    most = max(len(a) for a in rows)
    cv2.imwrite(out, np.hstack([np.vstack([a, np.full((most - len(a), WIDE, 3), 255, np.uint8)]) for a in rows]))
    print(f"{who}: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
