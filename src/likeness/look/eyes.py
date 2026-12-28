"""Colours the eyes as in the front photo: the iris, the white, and how wide the pupil stands.

  .venv_mica/bin/python3 src/likeness/look/eyes.py <character id> [ROUNDS=4]      after look/studio.py; about 6 seconds a round; writes look/eyes.json

Epic's eye keeps its own pattern of threads. Only its settings are turned, so the eyes are right from every side and in every light. What is compared lies below the pupil: above it lamps are mirrored and the lid throws its shadow.
"""
import json, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.look.studio import Studio
from likeness.photos import areas

START = {"Iris Color Multiply": [1.0, 1.0, 1.0], "Sclera Color Multiply": [1.0, 1.0, 1.0], "Iris Global Saturation": 1.0, "Pupil Dilation": 1.0}
# Reflect the fitted lamps. The stock window overlay stays fixed when the light changes.
# A broad enough lobe joins the individual rectangular emitters of the softbox.
CORNEA = {"Fake Reflection Intensity": 0.0, "Cornea Roughness": 0.28}
RING, WHITE = (0.45, 0.8), 1.25                # of the iris' radius: from here to there it is surely iris, from here on surely white
DOWN = (20, 160)                               # degrees: the part of the iris that counts, 90 is straight below the pupil
COLOUR, WIDE = (0.02, 8.0), (0.6, 1.6)         # what the settings may become


def spots(page, area, shape):
    """Which pixels show iris and white, of both eyes, and the circles: [(x, y, radius)]."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    iris, white, circles = np.zeros(shape, bool), np.zeros(shape, bool), []
    inside = cv2.erode((area == areas.EYE).astype(np.uint8), np.ones((3, 3))) > 0
    for one in ("iris_l", "iris_r"):
        (cx, cy), r = page["places"][one]["at"][0], page["places"][one]["r"]
        far, turn = np.hypot(x - cx, y - cy) / r, np.degrees(np.arctan2(y - cy, x - cx))
        iris |= inside & (far > RING[0]) & (far < RING[1]) & (turn > DOWN[0]) & (turn < DOWN[1])
        white |= inside & (far > WHITE) & (far < 2.2) & (y > cy - 0.2 * r)
        circles.append((cx, cy, r))
    return iris, white, circles


def pupil(im, circles):
    """How far the pupil reaches, as a share of the iris: where the way from the iris to its middle gets half as dark. It is walked inwards: a lamp mirrored in the middle of the pupil is bright too."""
    base = im.mean(-1).astype(np.float32)
    out, grey = [], native.gaussian(base, 0.7) if native.ENABLED else cv2.GaussianBlur(base, (0, 0), 0.7)
    far, turn = np.linspace(0, 0.8, 33), np.radians(np.linspace(35, 145, 23))
    for cx, cy, r in circles:
        line = np.median(cv2.remap(grey, *(np.float32(c) for c in (cx + r * np.outer(far, np.cos(turn)), cy + r * np.outer(far, np.sin(turn)))), cv2.INTER_LINEAR), 1)
        low, high = line[far < 0.4].min(), np.median(line[far > 0.6])
        dark = np.flatnonzero(line < (low + high) / 2)
        out.append(far[dark[dark < 24][-1]] if (dark < 24).any() else 0.05)
    return float(np.mean(out))


def main(who, *words):
    ask = dict(w.split("=", 1) for w in words)
    studio = Studio(who)
    file, photo = studio.look / "eyes.json", studio.photo["front"]
    iris, white, circles = spots(studio.page["front"], studio.area["front"], photo.shape[:2])
    if min(iris.sum(), white.sum()) < 40:
        raise SystemExit(f"{who}: the front photo shows too little of the eyes")
    now, his = json.loads(file.read_text()) if file.exists() else dict(START), pupil(photo, circles)
    now.update(CORNEA)                           # also refresh fits made before these controls were set
    for turn in range(int(ask.get("ROUNDS", 4))):
        file.write_text(json.dumps(now, indent=1) + "\n")
        studio.shoot(1, ["front"])
        ours, said = studio.render("front"), []
        for name, spot in (("Iris Color Multiply", iris), ("Sclera Color Multiply", white)):
            ratio = np.median(photo[spot], 0) / np.maximum(np.median(ours[spot], 0), 1e-3)
            said.append(f"{name.split()[0].lower()} {' '.join(f'{r:.2f}' for r in ratio)}")
            now[name] = np.clip(np.array(now[name]) * np.clip(ratio, 0.3, 3), *COLOUR).round(4).tolist()
        own = pupil(ours, circles)
        said.append(f"pupil {his:.2f} and {own:.2f} of the iris")
        now["Pupil Dilation"] = float(np.clip(now["Pupil Dilation"] * np.clip(his / max(own, 0.05), 0.8, 1.25), *WIDE).round(3))
        print(f"{who} round {turn + 1}: photo to picture, red green blue: {'; '.join(said)}", flush=True)
    file.write_text(json.dumps(now, indent=1) + "\n")
    studio.shoot(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
