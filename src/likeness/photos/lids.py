"""Finds the eyelids in a photo, and the fold of skin above each eye.

  .venv_mica/bin/python3 src/likeness/photos/lids.py <character id> [out folder]      front and side photo, with the lines it found drawn on

The lids come from Epic's face tracker (epic.py). It knows nothing of the fold, so that is looked for here: the skin above the lid is unrolled into a strip, and through the strip
goes the smoothest path along the darkest line that has bright skin right above it. The eyebrow, where the face finder marks it, is the ceiling.
Where the fold can't be seen for a short stretch the line is a smooth guess, and says so. Longer stretches are left out. Only for photos from the front.
"""
import pathlib, sys

import cv2
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.spatial import ConvexHull

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.photos import epic

BROW = {"r": slice(43, 52), "l": slice(97, 106)}                        # the eyebrows among the 106 marks
MANY, OUT, IN = 121, 24, 24                                             # places along the lid, and how many more beyond its corners
STEP = 1 / 160                                                          # everything below is in widths of the eye, so the size of the photo does not matter: an eye here is 80 pixels wide
LOW, HIGH = -0.14, 0.34                                                 # the strip, below and above the lid
FLOOR = 0.045                                                           # nearer than this to the lid there are only lashes
SEEN = 0.4                                                              # clearer than this counts as seen
GAP = 40                                                                # a hole of more places than this (a third of the eye) is left open


def strip(im, lid):
    """The skin above the lid, unrolled: (rows, places) of brightness, the place of row 0 for every column, and the step from row to row in the photo."""
    lid = epic.even(lid, MANY)
    lid = lid if lid[0, 0] < lid[-1, 0] else lid[::-1]
    wide = np.linalg.norm(lid[-1] - lid[0])
    along = (lid[-1] - lid[0]) / wide
    up = np.array([along[1], -along[0]])
    more = np.arange(1, OUT + 1)[:, None] * along * wide / (MANY - 1)
    base = np.r_[lid[0] - more[::-1], lid, lid[-1] + more]
    soft = cv2.getGaussianKernel(31, 6).ravel()
    base = np.stack([np.convolve(np.pad(base[:, i], 15, "edge"), soft, "valid") for i in (0, 1)], 1)
    rows = np.arange(LOW, HIGH, STEP)
    at = (base[None] + (rows * wide)[:, None, None] * up).astype(np.float32)
    grey = np.sqrt(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    return cv2.GaussianBlur(cv2.remap(grey, at[..., 0], at[..., 1], cv2.INTER_CUBIC), (0, 0), sigmaX=3.0, sigmaY=2.0), rows, base, along, up, wide


def ceiling(brow, base, along, up, wide):
    """How high above the lid the eyebrow begins, for every column."""
    turn = lambda q: (q - base[0]) @ np.c_[along, up]
    corner, foot = turn(np.asarray(brow, float)), turn(base)
    corner = corner[ConvexHull(corner).vertices]
    top = np.full(len(base), np.inf)
    for (x0, y0), (x1, y1) in zip(corner, np.roll(corner, -1, 0)):
        over = (foot[:, 0] - x0) * (foot[:, 0] - x1) < 0
        top[over] = np.minimum(top[over], y0 + (foot[over, 0] - x0) * (y1 - y0) / (x1 - x0) - foot[over, 1])
    return top / wide


def clear(soft, rows):
    """How much every place in the strip looks like the fold, 0 to 1: a dark line, or at least dark with light above it, and skin above that is not hair."""
    n, m = soft.shape
    q = 4
    line, edge = np.zeros_like(soft), np.zeros_like(soft)
    line[q:-q] = np.minimum(soft[2 * q:] - soft[q:-q], soft[:-2 * q] - soft[q:-q])
    edge[:-q] = np.clip(soft[q:] - soft[:-q], 0, None)
    above = np.max([np.vstack([soft[k:], np.repeat(soft[-1:], k, 0)]) for k in range(2, 10)], 0)
    body = soft[rows > FLOOR]
    skin = np.maximum([np.percentile(body[:, max(j - 20, 0):j + 21], 90) for j in range(m)], 0.8 * np.percentile(body, 90))
    much = np.clip(line, 0, None) + 0.35 * edge * (line > -0.02)
    return much / (much + 0.012) * np.clip((above / skin - 0.72) / 0.12, 0, 1), line


def path(good, rows, top):
    """The cheapest way through the strip from side to side."""
    n, m = good.shape
    good = np.where(rows[:, None] > top[None], 0, good)
    cost = 1 - good + 1.9 * np.maximum(rows, 0)[:, None]
    cost[np.ix_(rows < FLOOR, np.arange(OUT, m - OUT))] = 9
    cost[rows[:, None] > top[None]] = 9
    if native.ENABLED:
        way = native.fold(cost)
        return way, good[way, np.arange(m)]
    best, back, jumps = cost[:, 0].copy(), np.zeros((n, m), int), np.arange(-3, 4)
    for j in range(1, m):
        ways = np.stack([np.r_[np.full(max(-d, 0), np.inf), best[max(d, 0):n + min(d, 0)], np.full(max(d, 0), np.inf)] + 0.1 * abs(d) for d in jumps])
        k = ways.argmin(0)
        back[:, j] = np.clip(np.arange(n) + jumps[k], 0, n - 1)
        best = ways.min(0) + cost[:, j]
    way = [int(best.argmin())]
    for j in range(m - 1, 0, -1):
        way.append(back[way[-1], j])
    way = np.array(way[::-1])
    return way, good[way, np.arange(m)]


def fold(im, lid, brow, side):
    """The fold above one eye, from its outer end to its inner: (places, sure 0 to 1). sure is 0 where it is only guessed. None if it is seen nowhere."""
    soft, rows, base, along, up, wide = strip(im, lid)
    good, line = clear(soft, rows)
    way, sure = path(good, rows, ceiling(brow, base, along, up, wide))
    i, j = np.clip(way, 1, len(rows) - 2), np.arange(len(way))
    bow = np.minimum(2 * (line[i - 1, j] - 2 * line[i, j] + line[i + 1, j]), -1e-9)
    part = np.where(line[i, j] > 0.004, np.clip((line[i - 1, j] - line[i + 1, j]) / bow, -1, 1), 0)              # between two rows
    high = rows[0] + (way + part) * STEP
    if side == "l":
        high, sure, base = high[::-1], sure[::-1], base[::-1]
    seen = (sure > SEEN) & (np.abs(np.gradient(high)) < 0.9 * 2 * STEP)
    seen[:4] = seen[-(IN + 2):] = False
    k = np.flatnonzero(seen & (np.convolve(seen, np.ones(13), "same") >= 9))                                        # single places are chance
    if len(k) < 10:
        return None
    x = np.arange(k[0], k[-1] + 1)
    smooth = make_smoothing_spline(k, high[k], lam=60.0)(x)
    hole = k[np.searchsorted(k, x)] - k[np.searchsorted(k, x, "right") - 1]                      # from the last place that was seen to the next
    keep = hole <= GAP
    return (base[x] + (smooth * wide)[:, None] * up)[keep], np.where(np.isin(x, k), sure[x], 0.0)[keep]


def read(im, lines, marks=None):
    """name -> {at, sure}: lid_up_l, lid_low_l, fold_l and the same for r. marks: the 106 marks; without them no fold is looked for (side views)."""
    out = {}
    size = np.ptp(np.concatenate([v["at"] for v in lines.values()]), axis=0).max() / 250 if lines else 1.0                          # eyes and mouth together are half a face high
    for s in "lr":
        for name, theirs in ((f"lid_up_{s}", f"crv_eyelid_upper_{s}"), (f"lid_low_{s}", f"crv_eyelid_lower_{s}")):
            if theirs in lines:
                one = lines[theirs]
                out[name] = dict(at=one["at"], sure=np.full(len(one["at"]), float(one["off"] <= epic.SURE * size)))
        if marks is not None and f"lid_up_{s}" in out:
            got = fold(im, out[f"lid_up_{s}"]["at"], marks[BROW[s]], s)
            if got:
                out[f"fold_{s}"] = dict(at=got[0], sure=got[1])
    return out


def drawn(im, got, s, k=6):
    """One eye, plain above and with its lines below: yellow is seen, orange guessed."""
    every = np.concatenate([v["at"] for name, v in got.items() if name.endswith(s)])
    (x0, y0), (x1, y1) = (every.min(0) - 14).astype(int).clip(0), (every.max(0) + 14).astype(int)
    big = cv2.resize(im[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    lined = big.copy()
    for name, v in got.items():
        if name.endswith(s):
            for q, sure in zip(v["at"], v["sure"]):
                cv2.circle(lined, tuple(int(round(c)) for c in (q - [x0, y0] + 0.5) * k), 1, (0, 255, 255) if sure else (0, 120, 255), -1)
    return cv2.resize(np.vstack([big, lined]), (720, 960), interpolation=cv2.INTER_AREA)


def said(name, v):
    if name.startswith("fold"):
        return f"seen over {min((v['sure'] > 0).sum() / MANY, 1):.0%} of the eye"
    return "sure" if v["sure"].all() else "UNSURE"


def main(who, out=None):
    import check_photos
    home = ROOT / f"characters/{who}/reference"
    photos = [home / "albedo_prop.jpg", home / "side_profile.jpg"]
    lines, app = epic.lines(photos), check_photos.finder()
    folder = pathlib.Path(out or ROOT / f"out/{who}/lids")
    folder.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        im, front = cv2.imread(str(photo)), photo == photos[0]
        got = read(im, lines[photo.resolve()], check_photos.face(app, im)["marks"] if front else None)
        print(who, photo.stem, ", ".join(f"{name} {said(name, v)}" for name, v in got.items()), flush=True)
        np.savez(folder / f"{photo.stem}.npz", **{f"{name}_{k}": v[k] for name, v in got.items() for k in v})
        cv2.imwrite(str(folder / f"{photo.stem}.png"), np.hstack([drawn(im, got, s) for s in "rl"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
