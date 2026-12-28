"""The scorecard: how close is a render to its photo, what is wrong with it, and is another run worth it?

  .venv_mica/bin/python3 src/likeness/score/card.py --view front PHOTO RENDER --view side PHOTO RENDER --out FOLDER      measure one run
  .venv_mica/bin/python3 src/likeness/score/card.py --compare FOLDER FOLDER ...                                          the runs in order: which is best, go on or stop?

It writes score.json and score_<view>.png into FOLDER. Code 0: all checks pass. 1: something fails. A check that can't be made says so and is never counted as passed.
"""
import argparse, json, pathlib, sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]          # scripts: check_photos.py finds the face
from likeness import label
from likeness.score import measure

LIMITS = {          # name: (at most, unit, what it means)
    "shift": (0.10, "px", "the whole render lies beside the photo"),
    "outline": (1.00, "px", "the outline is too wide or too narrow (worst part, middle value)"),
    "softness": (0.75, "px", "edges are sharper or softer than in the photo (worst part, middle value)"),
    "colour": (2.00, "of 255", "mean difference of the whole picture"),
    "holes": (0, "pixels", "the wall shines through at the edge, mostly in the hair"),
    "eyes": (0.15, "share", "the eyes have another colour"),
}
BETTER = 0.02        # a check counts as improved from 2 % on
FEW = 12             # fewer places than this in a part of the outline say nothing


def find_eyes(photo):
    """The eyes that can be seen, and half the width of one."""
    import check_photos
    f = check_photos.face(check_photos.finder(), photo[..., ::-1].astype(np.uint8).copy())
    if f is None:
        return [], 0.0, None
    m = f["marks"]
    each = [m[33:43], m[87:97]]
    half = max(np.ptp(e[:, 0]) for e in each) / 2
    seen = [e.mean(0) for e in each if np.ptp(e[:, 0]) / 2 > 0.6 * half]
    return seen, half, (float((m[38][1] + m[88][1]) / 2), float(m[0][1]))


def parts(rows, mid, lines):
    """Which part of him each place of the outline belongs to: height and side."""
    eye, chin = lines if lines else (0.35 * rows[:, 1].max(), 0.65 * rows[:, 1].max())
    y, x = rows[:, 1], rows[:, 0]
    high = np.select([y < eye - 0.25 * (chin - eye), y < chin - 0.15 * (chin - eye), y < chin + 0.35 * (chin - eye)], ["top of the head", "face", "jaw and neck"], "shoulder")
    return np.char.add(high.astype(str), np.where(x < mid, ", left in the picture", ", right in the picture"))


def score(photo, render, seen=None):
    """{check: {value, limit, ok, note}} for one view. seen: (eyes, half width, lines) if known already."""
    wall = measure.wall_of(photo)
    him = measure.person(photo, wall)
    spots, half, lines = find_eyes(photo) if seen is None else seen
    move = measure.shift(photo, render, him)
    places, clear = measure.edge(photo, render, him)
    out = {"shift": (float(np.hypot(*move)), f"the render has to go {move[0]:+.2f} right, {move[1]:+.2f} down")}
    if len(places) >= FEW:
        name = parts(places, np.nonzero(him)[1].mean(), lines)
        by = {n: places[name == n] for n in np.unique(name) if (name == n).sum() >= FEW}
        far = {n: float(np.median(p[:, 2])) for n, p in by.items()}
        soft = {n: float(np.median(p[:, 4]) - np.median(p[:, 3])) for n, p in by.items()}
        for key, some, words in (("outline", far, ("too far out", "too far in")), ("softness", soft, ("too soft", "too sharp"))):
            worst = max(some, key=lambda n: abs(some[n]))
            out[key] = (abs(some[worst]), f"{worst}: {words[0] if some[worst] > 0 else words[1]}; {clear:.0%} of the outline is clear enough to measure", some)
    else:
        out["outline"] = out["softness"] = (None, "he can't be told from the wall")
    out["colour"] = (measure.colour(photo, render, np.ones(him.shape, bool)), f"on him alone {measure.colour(photo, render, him):.2f}")
    hole, told = measure.holes(photo, render, wall)
    where = "around x %d, y %d" % tuple(np.median(np.argwhere(hole), 0)[::-1]) if hole.any() else "none"
    out["holes"] = (int(hole.sum()) if told > 0.2 else None, f"{where}; {told:.0%} of the edge can be judged")
    out["eyes"] = (measure.eyes(photo, render, spots, half), f"{len(spots)} seen") if spots else (None, "no eyes found")
    return {k: {"value": None if v[0] is None else round(v[0], 3), "limit": LIMITS[k][0], "ok": None if v[0] is None else bool(v[0] <= LIMITS[k][0]), "note": v[1], **({"parts": {n: round(x, 2) for n, x in v[2].items()}} if len(v) > 2 else {})}
            for k, v in out.items()}


def picture(photo, render, path):
    """Photo, render and where they differ, each with its label."""
    off = np.clip(np.abs(photo - render).max(-1) * 6, 0, 255)
    three = [(photo, label.PHOTO), (render, label.unreal()), (np.repeat(off[..., None], 3, -1), "Difference, 6 times stronger")]
    label.row([(Image.fromarray(p.round().astype(np.uint8)), words) for p, words in three]).save(path)


def values(card):
    return {(view, k): c["value"] for view, checks in card["views"].items() for k, c in checks.items() if c["value"] is not None}


def total(card):
    """One number for a run, only to choose the best of several: every check against its limit, none counting more than three times its limit. Less is better."""
    return float(np.mean([min(v / (LIMITS[k][0] or 20), 3) for (_, k), v in values(card).items()]))


def improved(old, new):
    """Which checks got better by more than 2 %, and by more than nothing."""
    a, b = values(old), values(new)
    return [k for k in b if k in a and a[k] - b[k] > max(BETTER * a[k], 1e-3) and a[k] > 0.5 * LIMITS[k[1]][0]]          # far below its limit nothing is left to gain


def advise(cards):
    """(number of the best run, go on?, why)."""
    best = min(range(len(cards)), key=lambda i: (failed(cards[i]), total(cards[i])))
    if failed(cards[best]) == 0:
        return best, False, "every check passes"
    if len(cards) < 3:
        return best, True, "too few runs to tell"
    gains = [improved(cards[i - 1], cards[i]) for i in (-2, -1)]
    if not any(gains):
        return best, False, "two runs in a row improved nothing by more than 2 %"
    return best, True, "still getting better: " + ", ".join(sorted({f"{k} ({view})" for g in gains for view, k in g}))


def failed(card):
    return sum(c["ok"] is False for checks in card["views"].values() for c in checks.values())


def load(path, size=None):
    im = Image.open(path).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.BOX)          # plain averages: any other way of shrinking sharpens
    return np.asarray(im, float)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--view", nargs=3, action="append", metavar=("NAME", "PHOTO", "RENDER"))
    ask.add_argument("--out", type=pathlib.Path)
    ask.add_argument("--compare", nargs="+", type=pathlib.Path)
    a = ask.parse_args()
    if a.compare:
        cards = [json.loads((p / "score.json" if p.is_dir() else p).read_text()) for p in a.compare]
        for p, c in zip(a.compare, cards):
            print(f"{p.name}: {failed(c)} failed, total {total(c):.2f}")
        best, on, why = advise(cards)
        print(f"best: {a.compare[best].name}. {'GO ON' if on else 'STOP'}: {why}")
        return
    if not a.view:
        ask.error("give --view or --compare")
    card = {"views": {}}
    for name, photo, render in a.view:
        p = load(photo)
        r = load(render, (p.shape[1], p.shape[0]))
        card["views"][name] = score(p, r)
        for k, c in card["views"][name].items():
            state = "CAN'T TELL" if c["ok"] is None else "PASS" if c["ok"] else "FAIL"
            print(f"{state:10s} {name} {k}: {c['value']} {LIMITS[k][1]} (at most {c['limit']}); {c['note']}")
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            picture(p, r, a.out / f"score_{name}.png")
    if a.out:
        (a.out / "score.json").write_text(json.dumps(card, indent=2) + "\n")
    bad = failed(card)
    print(f"\n{bad} failed, total {total(card):.2f}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
