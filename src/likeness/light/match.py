"""The light matcher: finds the lamps a photo was taken with from the bare skin in it, and divides their light out of the photo.

Light adds up. So every place where a lamp might stand is tried on the solved head, one lamp at a time, and the mix that shades the skin as the photo does is one small sum to solve.
Nobody types in where the skin is bare: the head says where lips, eyes and brows are, and spots that no light explains, such as shine or a mole, count for little.

  .venv_mica/bin/python3 src/likeness/light/match.py <character id>      after shape/solve.py; half a minute; writes characters/<id>/light/: lamps.json and seen.jpg
"""
import json, os, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import nnls

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.light.lamps import Scene
from likeness.photos.page import photos
from likeness.shape import clay, heads

AIM = [0, 8, 174]
RINGS = {-30: range(-60, 61, 30), 8: range(-180, 180, 30), 40: range(-180, 180, 30), 70: range(-180, 180, 60)}          # degrees up: degrees round, 0 is in front of the face, 90 at its left
FAR, SIZE = 170.0, 80.0                        # cm: where the lamps are tried, and how large
HOLD = 0.02                                    # how strongly the mix is kept even and small
THROAT = 165.0                                 # cm: below this is neck and chest, which are Epic's and held another way than the person's
RIM = (0.3, 0.7)                               # skin seen at a low angle shines: below the first it counts for nothing, above the second in full (cosine)
DARK = 0.3                                     # of the usual brightness: darker is hair, a nostril or a deep fold
BOUNCE = 0.35                                  # skin throws so much of its light on to the skin beside it
PARTS = 16                                     # the even light is 160 shadows: cut up, or one processor works while the others wait
FEW = 6                                        # as many lamps are kept, beside the even light from all sides


def tries():
    out = {}
    for up, round_ in RINGS.items():
        for a in round_:
            e, b = np.radians(up), np.radians(a)
            out[f"a{a}_{up}"] = {"at": (np.array(AIM) + FAR * np.array([np.cos(e) * np.sin(b), np.cos(e) * np.cos(b), np.sin(e)])).round(1).tolist(), "to": AIM, "size": [SIZE, SIZE], "strength": 1.0}
    return out


def shrink(cam, times):
    """The same camera for a picture so many times smaller."""
    return {**cam, "zoom": cam["zoom"] / times, "size": [s // times for s in cam["size"]], "mid": [(m + 0.5) / times - 0.5 for m in cam["mid"]]}


def oval(x, z, cx, cz, wx, wz):
    return ((x - cx) / wx) ** 2 + ((z - cz) / wz) ** 2 < 1


def usual(scene, shape):
    """Where each spot lies on the average head, as if all were on its left half. The body is nowhere on it."""
    mean, f = heads.basis()[0], shape.faces[scene.face[scene.hit]]
    x, y, z = (np.where((f < len(mean))[..., None], mean[np.minimum(f, len(mean) - 1)], 0) * scene.weight[scene.hit][..., None]).sum(1).T
    return np.abs(x), y, z


def brows(scene, shape):
    x, y, z = usual(scene, shape)
    return (y > 4) & oval(x, z, 3.3, 181.6, 3.4, 1.2)


def bare(scene, shape):
    """Which spots may be bare skin of the face: not lips, lids, brows, ears and nostrils, and nothing below the throat."""
    x, y, z = usual(scene, shape)
    no = brows(scene, shape) | (y > 4) & (oval(x, z, 3.3, 179.4, 2.7, 1.5) | oval(x, z, 0, 171.2, 3.4, 1.6) | oval(x, z, 0.9, 174.2, 1.3, 0.9))          # eyes, mouth, nostrils
    no |= (x > 7.0) & (y < 3) & (z > 172) & (z < 182.5)                                       # ears
    return ~no & (y > 2) & (z > THROAT) & (shape.kinds[scene.face[scene.hit]] == heads.SKIN)


def _have(scenes):
    global SCENES
    SCENES = scenes


def _one(what):
    return [s.around(what, PARTS) if isinstance(what, int) else s.falls(what) for s in SCENES]


def columns(scenes, lamps):
    """What each lamp alone brings to every spot, and last the even light from all sides: for each scene, straight from the lamp (spots, lamps + 1), and off the skin beside it (the same)."""
    if native.ENABLED:
        out = []
        for scene, lit in zip(scenes, native.light_groups(scenes, lamps)):
            out.append((lit, BOUNCE * (1 - lit[:, -1:]) * nearby(scene, lit)))
        return out
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_have, initargs=(scenes,)) as pool:
        got = list(pool.map(_one, (*range(PARTS), *lamps)))
    out = []
    for i, scene in enumerate(scenes):
        own = [one[i] for one in got]
        lit = np.stack([*own[PARTS:], sum(own[:PARTS])], 1)
        out.append((lit, BOUNCE * (1 - lit[:, -1:]) * nearby(scene, lit)))
    return out


def nearby(scene, lit):
    """How bright the skin round each spot is: in a fold that skin stands in the way of the lamps, but gives back some of their light."""
    wide = 1.5 * scene.near                                    # cm to pixels
    known = cv2.GaussianBlur(scene.hit.astype(np.float32), (0, 0), wide)
    return np.stack([(cv2.GaussianBlur(scene.picture(one).astype(np.float32), (0, 0), wide) / np.maximum(known, 1e-3))[scene.hit] for one in lit.T], 1)


def mix(lit, seen, much, rounds=25):
    """lit: (spots, lamps). seen: red of the photo, linear: blood and tan change red least. much: how much each spot counts.
    -> strength of each lamp, how far each spot is off (a share of its brightness). Spots that no mix explains, such as shine, stubble or a mole, count less each time."""
    if native.ENABLED:
        return native.lamps(lit, seen, much, lit.shape[1], rounds, HOLD)[1:]
    even = 1 / (seen + 0.05 * np.median(seen[much > 0.3]))
    w = much.astype(float)
    for _ in range(rounds):
        a = lit * (w * even ** 2)[:, None]
        g = a.T @ lit                                                                        # the same sum over all spots, folded into one row per lamp
        g += np.eye(len(g)) * HOLD ** 2 * np.trace(g) / len(g)
        low = np.linalg.cholesky(g)
        m, _ = nnls(low.T, np.linalg.solve(low, a.T @ seen))
        off = (lit @ m - seen) * even
        w = much / (1 + (off / (3 * np.median(np.abs(off[much > 0.3])) + 0.01)) ** 2)
    return m, off


def fewer(lit, seen, much):
    """The same with only FEW lamps: those that do least go, a few at a time, and the rest are matched anew. The last column, the even light, always stays. -> which columns, their strength, how far off"""
    if native.ENABLED:
        return native.lamps(lit, seen, much, FEW + 1, 25, HOLD)
    use = np.arange(lit.shape[1])
    while True:
        m, off = mix(lit[:, use], seen, much)
        power = m * (lit[:, use] * much[:, None]).sum(0)
        power[-1] = np.inf
        if len(use) <= FEW + 1:
            return use, m, off
        go = max(1, min(len(use) - FEW - 1, len(use) // 4))
        use = np.delete(use, np.argsort(power)[:go])


def linear(im):
    """An 8 bit picture (blue green red) as light, red green blue."""
    if native.ENABLED and im.dtype == np.uint8:
        return native.srgb(im, True)
    a = im[..., ::-1] / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def picture(a):
    if native.ENABLED:
        return native.srgb(a, False)
    a = np.clip(a, 0, 1)
    a = np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)
    return (a[..., ::-1] * 255 + 0.5).astype(np.uint8)


def find(photo, cam, p, shape, areas=None, times=4):
    """photo: linear, red green blue. areas: photos/areas.py's, 1 is skin. The light is looked for in a picture so many times smaller.
    -> {lamps: {name: lamp}, sky: even light from all sides, off: how far bare skin is from one colour under this light, (half, 9 of 10), skin: its usual colour beside its red}. The usual red of the skin counts as 1."""
    small = cv2.resize(photo.astype(np.float32), None, fx=1 / times, fy=1 / times, interpolation=cv2.INTER_AREA).astype(float)
    cam = shrink(cam, times)
    scene = Scene(cam, p, shape)
    good = scene.hit
    if areas is not None:
        good = good & (cv2.resize((areas == 1).astype(np.float32), good.shape[::-1], interpolation=cv2.INTER_AREA) > 0.99)
    good = cv2.erode(good.astype(np.uint8), np.ones((3, 3)))[scene.hit] > 0
    seen = small[scene.hit][:, 0]
    much = (good & bare(scene, shape)) * np.clip((scene.front - RIM[0]) / (RIM[1] - RIM[0]), 0, 1)
    much *= seen > DARK * np.median(seen[much > 0.5])
    lamps = tries()
    use, m, off = fewer(sum(columns([scene], lamps.values())[0]), seen, much)
    names, off = list(lamps), np.abs(off[much > 0.5])
    return {"lamps": {names[k]: {**lamps[names[k]], "strength": float(s)} for k, s in zip(use[:-1], m[:-1])}, "sky": float(m[-1]), "off": [float(np.percentile(off, q)) for q in (50, 90)],
            "skin": np.median(small[scene.hit][much > 0.5] / seen[much > 0.5, None], 0).round(4).tolist()}


def light(found, *scenes):
    """For each scene the light that the found lamps bring to every spot, (spots, 3) for red, green and blue. What comes off other skin has that skin's colour: less green, still less blue."""
    lamps = found["lamps"].values()
    much = np.array([one["strength"] for one in lamps] + [found["sky"]])
    return [(straight @ much)[:, None] + (off_skin @ much)[:, None] * np.array(found["skin"]) for straight, off_skin in columns(scenes, lamps)]


def main(who):
    home = ROOT / f"characters/{who}"
    page, cams, p, shape = photos(home), json.loads((home / "shape/cameras.json").read_text()), np.load(home / "shape/head.npy"), heads.Shape().only(heads.SKIN, *heads.EYES)
    out, rows = {}, []
    (home / "light").mkdir(exist_ok=True)
    for view, cam in cams.items():
        photo = linear(cv2.imread(str(home / page[view]["photo"])))
        found = out[view] = find(photo, cam, p, shape, cv2.imread(str(home / page[view]["areas"]), cv2.IMREAD_GRAYSCALE))
        scene = Scene(cam, p, shape)
        arrives, = light(found, scene)
        print(f"{who} {view}: {len(found['lamps'])} lamps; under them bare skin has one colour to within {100 * found['off'][0]:.1f} %, 9 of 10 places {100 * found['off'][1]:.1f} %")
        level, without = np.median(arrives[bare(scene, shape)], 0), photo.copy()
        without[scene.hit] = photo[scene.hit] / np.maximum(arrives / level, 0.2)
        rows.append(np.hstack([picture(photo), picture(scene.picture(0.4 * arrives / level)), picture(without)]))
    (home / "light/lamps.json").write_text(json.dumps(out, indent=1) + "\n")
    wide = max(r.shape[1] for r in rows)
    cv2.imwrite(str(home / "light/seen.jpg"), np.vstack([cv2.copyMakeBorder(r, 0, 8, 0, wide - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]))


if __name__ == "__main__":
    main(*sys.argv[1:])
