"""Finds iris and pupil in a photo from the front.

  .venv_mica/bin/python3 src/likeness/photos/irises.py <character id> [out folder]      the front photo, with the circles it found drawn on

An iris is round, darker than the white around it, and about as large in everybody. So every circle near the middle of the eye is tried, and the one wins whose edge
steps most evenly from dark to light. Only the part of the edge that no lid covers counts. The pupil is looked for the same way inside it.
"""
import pathlib, sys

import cv2
import numpy as np
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from likeness import native

MIDDLE = {"r": 38, "l": 88}                                             # the pupils among the 106 marks
LARGE = (0.062, 0.105)                                                  # radius of an iris, in distances from pupil to pupil
AROUND = np.radians(np.arange(0, 360, 4))
CLEAR = 0.02                                                            # an edge weaker than this is not to be believed


def step(grey, x, y, r, open_, wide):
    """How much lighter it gets across the edge of the circle, the same all round: the middle of the steps minus how they differ. open_: 1 where no lid is in the way."""
    ways = np.c_[np.cos(AROUND), np.sin(AROUND)]
    look = lambda far: cv2.remap(grey, (x + ways[:, 0] * far).astype(np.float32)[None], (y + ways[:, 1] * far).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
    free = cv2.remap(open_, (x + ways[:, 0] * r).astype(np.float32)[None], (y + ways[:, 1] * r).astype(np.float32)[None], cv2.INTER_LINEAR)[0] > 0.5
    if free.sum() < 18:
        return 0.0
    up = (look(r + wide) - look(r - wide))[free]
    return float(np.mean(np.clip(up, -0.02, np.median(up) + 0.05)) - 0.3 * np.std(up))


def circles(grey, at, radii, reach, open_, wide):
    """The best circle in each eye, both of one size: nobody has two sizes. at: where to begin, one place per eye. -> [(x, y, r, how clear its edge is)]"""
    if native.ENABLED:
        return native.circles(grey, at, radii, reach, open_, wide)
    shifts = np.linspace(-reach, reach, 11)
    tried = [[max((step(grey, x + dx, y + dy, r, one, wide), x + dx, y + dy, r) for dx in shifts for dy in shifts) for (x, y), one in zip(at, open_)] for r in np.linspace(*radii, 11)]
    best = max(tried, key=lambda eyes: sum(eye[0] for eye in eyes))
    first = np.array([best[0][1], best[0][2], best[1][1], best[1][2], best[0][3]])
    size = np.array([reach / 10] * 4 + [(radii[1] - radii[0]) / 11])
    both = lambda q: -step(grey, q[0], q[1], q[4], open_[0], wide) - step(grey, q[2], q[3], q[4], open_[1], wide)
    q = minimize(both, first, method="Nelder-Mead", options=dict(initial_simplex=first + np.vstack([np.zeros(5), np.diag(size)]), xatol=0.02, fatol=1e-5, maxiter=2000)).x
    return [(q[i], q[i + 1], q[4], step(grey, q[i], q[i + 1], q[4], one, wide)) for i, one in ((0, open_[0]), (2, open_[1]))]


def between(shape, up, low, less):
    """1 between the lids, `less` pixels away from them."""
    big = 4
    room = np.zeros((shape[0] * big, shape[1] * big), np.uint8)
    put = lambda q: ((np.asarray(q) + 0.5) * big - 0.5).round().astype(np.int32)
    ring = np.r_[up, low[::-1] if np.linalg.norm(up[-1] - low[-1]) < np.linalg.norm(up[-1] - low[0]) else low]
    cv2.fillPoly(room, [put(ring)], 1)
    n = int(2 * less * big) | 1
    room = cv2.erode(room, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    return cv2.resize(room.astype(np.float32), shape[1::-1], interpolation=cv2.INTER_AREA)


def read(im, marks, lids):
    """name -> {at, r, sure} for iris_l, iris_r, pupil_l, pupil_r. lids: what lids.read gave."""
    far = np.linalg.norm(marks[MIDDLE["l"]] - marks[MIDDLE["r"]])
    grey = cv2.GaussianBlur(np.sqrt(im.astype(np.float32).mean(2) / 255), (0, 0), max(0.6, far * 0.004))
    open_ = [between(grey.shape, lids[f"lid_up_{s}"]["at"], lids[f"lid_low_{s}"]["at"], far * 0.008) for s in MIDDLE]
    irises = circles(grey, [marks[k] for k in MIDDLE.values()], (LARGE[0] * far, LARGE[1] * far), far * 0.045, open_, far * 0.008)
    r = irises[0][2]
    pupils = circles(grey, [one[:2] for one in irises], (0.22 * r, 0.62 * r), 0.12 * r, open_, far * 0.006)
    return {f"{name}_{s}": dict(at=np.array(one[:2]), r=float(one[2]), sure=float(one[3] > CLEAR)) for name, eyes in (("iris", irises), ("pupil", pupils)) for s, one in zip(MIDDLE, eyes)}


def main(who, out=None):
    import check_photos
    from likeness.photos import epic, lids
    photo = (ROOT / f"characters/{who}/reference/albedo_prop.jpg").resolve()
    im, app = cv2.imread(str(photo)), check_photos.finder()
    marks = check_photos.face(app, im)["marks"]
    got = read(im, marks, lids.read(im, epic.lines([photo])[photo]))
    folder = pathlib.Path(out or ROOT / f"out/{who}/irises")
    folder.mkdir(parents=True, exist_ok=True)
    eyes, k = [], 10
    for s in "rl":
        (x, y), r = got[f"iris_{s}"]["at"], got[f"iris_{s}"]["r"]
        x0, y0 = int(x) - 36, int(y) - 24
        big = cv2.resize(im[y0:y0 + 48, x0:x0 + 72], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        lined = big.copy()
        for name, ink in ((f"iris_{s}", (0, 255, 255)), (f"pupil_{s}", (255, 255, 0))):
            one = got[name]
            cv2.circle(lined, tuple(int(round(c)) for c in (one["at"] - [x0, y0] + 0.5) * k), int(round(one["r"] * k)), ink if one["sure"] else (0, 120, 255), 1, cv2.LINE_AA)
        eyes.append(np.vstack([big, lined]))
        print(who, s, *(f"{n} {got[f'{n}_{s}']['at'].round(1)} r {got[f'{n}_{s}']['r']:.1f} {'sure' if got[f'{n}_{s}']['sure'] else 'UNSURE'};" for n in ("iris", "pupil")), flush=True)
    cv2.imwrite(str(folder / "irises.png"), np.hstack(eyes))


if __name__ == "__main__":
    main(*sys.argv[1:])
