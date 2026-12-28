"""The hair's gloss: takes pictures in Unreal and changes how strongly hair shines until it is as bright as in the photos.

  .venv_mica/bin/python3 src/likeness/look/gloss.py <character id> [ROUNDS=3]      after hair/comb.py, look/coat.py and `ue.py strands`; about half a minute a round; writes look/hair.json

Dark hair has hardly any colour of its own: what a photo shows of it is gloss, and that depends on the lamps of that photo. So every view gets its own strength, and `any` is the one to use in every other light.
"""
import json, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.look.studio import Studio
from likeness.photos import areas

START = {"Shine": 0.5, "Rough": 0.32, "Scatter": 0.04}
SPAN = (0.05, 1.0)                             # Unreal takes no more


def inside(area, near):
    """Deep in the hair, where nothing else shows."""
    return cv2.distanceTransform((area == areas.HAIR).astype(np.uint8), cv2.DIST_L2, 5) > 0.5 * near


def bright(im, where):
    """As the eye takes it: the few brightest spots do not decide."""
    return float(np.sqrt(np.clip(im.mean(-1), 0, 1))[where].mean())


def main(who, *words):
    ask = dict(w.split("=", 1) for w in words)
    s = Studio(who)
    names = sorted({f.stem for f in (s.home / "hair").glob("*.glb") if "_" not in f.stem})
    look = {v: dict(START) for v in s.cams}
    for turn in range(int(ask.get("ROUNDS", 3))):
        s.shoot(2, hair=names, hairlook=look)
        for v in s.cams:
            where = inside(s.area[v], s.scene[v].near)
            want, have = bright(s.photo[v], where), bright(s.render(v), where)
            print(f"{who} gloss round {turn + 1}, {v}: photo {want:.3f}, picture {have:.3f} at {look[v]['Shine']:.2f}", flush=True)
            look[v]["Shine"] = float(np.clip(look[v]["Shine"] * np.clip((want / max(have, 1e-3)) ** 1.6, 0.3, 3), *SPAN))
    look["any"] = {k: float(np.mean([look[v][k] for v in s.cams])) for k in START}
    (s.look / "hair.json").write_text(json.dumps(look, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
