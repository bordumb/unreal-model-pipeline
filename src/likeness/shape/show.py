"""The solved head as grey clay beside its photos, for the eye to judge.

  .venv_mica/bin/python3 src/likeness/shape/show.py <character id>      writes characters/<id>/shape/seen.png: each photo, the head through the same camera, and the head's outline, lids and lips on the photo
"""
import json, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.shape import clay, heads, solve
from likeness.shape.rim import Rim

TINT = {3: 0.55, 4: 0.55, 8: 0.6}
HIGH = 900


def lamp(cam):
    """From above the camera's shoulder."""
    a = clay.axes(cam)
    d = -a[2] - 0.8 * a[1] - 0.6 * a[0]
    return tuple(d / np.linalg.norm(d))


def grey(p, cam, k=2):
    big = {**cam, "zoom": cam["zoom"] * k, "size": [s * k for s in cam["size"]], "mid": [(m + 0.5) * k - 0.5 for m in cam["mid"]]}
    im = clay.draw(big, p, heads.Shape(), light=lamp(cam), tint=TINT)[0]
    im = (im * 0.78).astype(np.uint8)
    return cv2.resize(im[..., ::-1], tuple(cam["size"]), interpolation=cv2.INTER_AREA)


def drawn(im, p, cam):
    out, k = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2
    put = lambda q: tuple(int(round(v)) for v in (np.asarray(q) + 0.5) * k * 1.0)
    edges = Rim(heads.Shape().only(heads.SKIN).faces, np.ones(len(p), bool)).seen(cam, p)[0]
    for a, b in clay.seen(cam, p[edges])[0]:
        cv2.line(out, put(a), put(b), (0, 255, 255), 2, cv2.LINE_AA)
    for name, (ids, share) in solve.PLACES.items():
        if len(ids) > 1 and (cam["yaw"] * (1 if name.endswith("l") else -1) > -20):
            xy = clay.seen(cam, solve.spot(p, ids, share))[0]
            for a, b in zip(xy[:-1], xy[1:]):
                cv2.line(out, put(a), put(b), (255, 255, 0), 2, cv2.LINE_AA)
    return out


def main(who):
    home = ROOT / f"characters/{who}"
    p, cams, page = np.load(home / "shape/head.npy"), json.loads((home / "shape/cameras.json").read_text()), json.loads((home / "measured.json").read_text())
    rows = []
    for name, cam in cams.items():
        im = cv2.imread(str(home / page[name]["photo"]))
        xy = clay.seen(cam, p[np.unique(heads.Shape().only(heads.SKIN).faces)])[0]
        top, low = max(0, int(xy[:, 1].min() - 60)), min(im.shape[0], int(clay.seen(cam, [0, 8, 160.0])[0][1] + 40))
        three = [one[top * f:low * f] for one, f in ((im, 1), (grey(p, cam), 1), (drawn(im, p, cam), 2))]
        rows.append(np.hstack([cv2.resize(one, (int(one.shape[1] * HIGH / one.shape[0]), HIGH), interpolation=cv2.INTER_AREA) for one in three]))
    wide = max(r.shape[1] for r in rows)
    cv2.imwrite(str(home / "shape/seen.png"), np.vstack([cv2.copyMakeBorder(r, 0, 8, 0, wide - r.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for r in rows]))
    print(home / "shape/seen.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
