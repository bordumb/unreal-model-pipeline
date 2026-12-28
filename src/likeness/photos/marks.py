"""Which spot of a head each of the face finder's 106 points means, and how sure it is of it.

  .venv_mica/bin/python3 src/likeness/photos/marks.py        learns it anew (about 2 minutes) and writes models/heads/marks_106.npz

The finder reads drawings of Epic's heads from several sides. What lies under each point is known there, so its habits are learned with it: seen from the side it puts the far cheek on the outline.
"""
import pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.shape import clay, heads

FILE = heads.HOME / "marks_106.npz"
TURNS = (0, 45, 60, 75, 90, -45, -60, -75, -90)
PX = 24.0                                     # pixels per cm of the drawings
BROWS, NOSE = [*range(43, 52), *range(97, 106)], range(72, 87)
TINT = {3: 0.55, 4: 0.55, 8: 0.6}


def drawn(job):
    name, turn = job
    p, shape = heads.points(name), heads.Shape()
    top = p[p[:, 2] > p[:, 2].max() - 24]
    cam = clay.orbit(turn, top.mean(0), 200, 200 * PX, [800, 900])
    return cam, *clay.draw(cam, p, shape, light=(np.sin(np.radians(turn)), np.cos(np.radians(turn)), 0.5), tint=TINT)


def learn(every=2):
    import check_photos
    app, mean, shape = check_photos.finder(), heads.basis()[0], heads.Shape()
    jobs = [(n, t) for t in TURNS for n in heads.names()[::every]]
    at, read, met = ({t: [] for t in TURNS} for _ in range(3))
    with ProcessPoolExecutor(6) as pool:
        for (name, turn), (cam, im, face, weight) in zip(jobs, pool.map(drawn, jobs)):
            f = check_photos.face(app, im[..., ::-1].copy())
            if f is None or abs(abs(f["yaw"]) - abs(turn)) > 15:
                continue
            rows, cols = np.nonzero(face >= 0)
            near = ((f["marks"][:, None] - np.stack([cols, rows], 1)[None, ::7]) ** 2).sum(-1).argmin(1)
            r, c = rows[::7][near], cols[::7][near]
            at[turn].append((mean[shape.faces[face[r, c]]] * weight[r, c][..., None]).sum(1))
            read[turn].append(-f["yaw"])
            met[turn].append((name, cam, f["marks"]))
    out = {}
    for turn, some in at.items():
        ids, share = nearest(np.median(np.stack(some), 0))
        off = np.stack([(clay.seen(cam, (heads.points(name)[ids] * share[..., None]).sum(1))[0] - found) / PX for name, cam, found in met[turn]])          # across the picture only: how far a point wanders in depth no camera sees
        out |= {f"ids_{turn}": ids, f"share_{turn}": share, f"spread_{turn}": np.sqrt((off ** 2).sum(-1).mean(0)), f"read_{turn}": np.array([np.mean(read[turn]), np.std(read[turn])])}
        print(turn, len(some), "heads read as %.1f +- %.1f degrees; points uncertain by %.2f cm in the middle, the worst %.2f" % (*out[f"read_{turn}"], np.median(out[f"spread_{turn}"]), out[f"spread_{turn}"].max()), flush=True)
    np.savez(FILE, **out)


def nearest(places):
    """The three points of the skin nearest to each place on the average head, and their shares."""
    from scipy.spatial import cKDTree
    mean, skin = heads.basis()[0], np.unique(heads.Shape().only(heads.SKIN).faces)
    far, ids = cKDTree(mean[skin]).query(places, k=3)
    share = 1 / np.maximum(far, 1e-3)
    return skin[ids], share / share.sum(1, keepdims=True)


def turn(yaw):
    """How far the camera really stands round the head when the finder says `yaw`, and how sure that is, in degrees. The finder counts the head's turn, so the sign changes; near a full side view it always says about 83."""
    data = np.load(FILE)
    side = np.sign(-yaw) or 1.0
    turns = np.array([t for t in TURNS if t * side >= 0 or t == 0])
    turns = turns[np.argsort(np.abs(turns))]
    reads = np.array([abs(data[f"read_{t}"][0]) if t else 0.0 for t in turns])
    reads = np.maximum.accumulate(reads + 1e-6 * np.arange(len(reads)))
    true = np.interp(abs(yaw), reads, np.abs(turns))
    slope = np.interp(abs(yaw) + 1, reads, np.abs(turns)) - np.interp(abs(yaw) - 1, reads, np.abs(turns))
    return side * true, max(1.5, 1.5 * slope / 2)


def known(yaw):
    """(points of the skin nearest to each mark, shares, spread in cm) as learned at the turn nearest to this one."""
    data = np.load(FILE)
    t = min(TURNS, key=lambda v: abs(v - yaw))
    spread = data[f"spread_{t}"].copy()
    spread[BROWS] = np.hypot(spread[BROWS], 0.6)                        # the drawings had no eyebrows; in a photo these points keep to the hair, wherever it grows
    return data[f"ids_{t}"], data[f"share_{t}"], spread


if __name__ == "__main__":
    learn()
