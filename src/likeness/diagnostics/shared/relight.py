"""Isolate skin relief from painted detail, with the same two fitted cameras and no 3D hair.

  .venv_mica/bin/python3 src/likeness/diagnostics/shared/relight.py ID --out out/controls --times 2

Without --shoot this only prepares studio jobs. Use --shoot explicitly when you own
the shared Unreal slot. --diffuse adds even lighting and --reverse adds two opposing
raking lights. Each capture directory contains studio.json, front.png and side.png.
"""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native, ue
from likeness.light import match
from likeness.look.studio import SHINE, SKY, SKIN, Studio
from likeness.photos.page import photos
from likeness.shape import wear

VIEWS = ("front", "side")
ALBEDO = (127, 153, 202)  # BGR, fixed across people so a change in paint cannot masquerade as relief.


class Controls(Studio):
    """Only the inputs needed by Studio.view. Building the regular studio rewrites the character's walls."""

    def __init__(self, who):
        self.home = ROOT / "characters" / who
        if self.home.resolve().parent != ROOT / "characters" or self.home.name != who:
            raise ValueError("expected a character id")
        self.who = who
        self.look = self.home / "look"
        self.cams = json.loads((self.home / "shape/cameras.json").read_text())
        self.stand = wear.stand(self.home / "shape")
        self.found = json.loads((self.home / "light/lamps.json").read_text())
        self.level = json.loads((self.look / "level.json").read_text())
        shine = self.look / "shine.json"
        self.shine = json.loads(shine.read_text()) if shine.exists() else dict.fromkeys(VIEWS, SHINE)
        self.photo, self.area = {}, {}
        page = photos(self.home)
        for name in VIEWS:
            row = page[name]
            wall = self.look / f"wall_{name}.png"
            if not wall.is_file():
                raise FileNotFoundError(wall)
            self.photo[name] = match.linear(cv2.imread(str(self.home / row["photo"])))
            self.area[name] = cv2.imread(str(self.home / row["areas"]), cv2.IMREAD_GRAYSCALE)

    def plan(self, folder, times):
        """Keep the fitted eyes and body. Both head material slots read the same flat map."""
        skin = self.home / "light/skin.png"
        body = self.home / "light/body.png"
        if not body.is_file():
            raise FileNotFoundError(body)
        flat = folder / "constant.png"
        with Image.open(skin) as source:
            Image.new("RGB", source.size, ALBEDO[::-1]).save(flat)
        page = {"views": {v: self.view(v, times) for v in VIEWS}, "hair": [],
                "skin": {"head": dict.fromkeys(SKIN["head"], str(flat)), "body": dict.fromkeys(SKIN["body"], str(body))}}
        eyes = self.look / "eyes.json"
        if eyes.exists():
            page["eyes"] = json.loads(eyes.read_text())
        return page


def lighting(base, case):
    """A fixed material with the fitted light, even light, or a left/right pair in camera space."""
    page = deepcopy(base)
    for view in page["views"].values():
        if case == "relief":
            continue
        if case == "diffuse":
            view.update(mask=None, lamps={}, sky=SKY)
            continue
        sign = {"rake": 1, "reverse": -1}[case]
        ahead, up = np.asarray(view["ahead"]), np.asarray(view["up"])
        target = np.array([0., 0., view["middle"]])
        source = target + sign * 125 * np.cross(up, ahead) + 70 * up - 60 * ahead
        key = dict(at=source.tolist(), to=target.tolist(), size=[65., 65.], strength=9., shine=0.8)
        view.update(mask=None, lamps={"key": key}, sky=10.)
    return page


def capture(who, folder, page):
    """Use the same editor queue as Studio.shoot with a separate job and output directory."""
    times = page["views"]["front"]["times"]
    with native.span("capture", views=list(VIEWS), scale=times, control=folder.name):
        if not ue.main("studio", who, f"CAPTURE_DIR={folder}"):
            raise RuntimeError(f"Unreal did not finish {folder.name}")
    for name, view in page["views"].items():
        path = folder / f"render_{name}.png"
        with Image.open(path) as frame:
            if frame.size != tuple(x * times for x in view["size"]):
                raise ValueError(f"wrong capture size for {path}")
            frame.verify()
        path.rename(folder / f"{name}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("character")
    parser.add_argument("--out", required=True, type=Path, help="A new directory under out/")
    parser.add_argument("--times", type=int, default=2, choices=range(1, 7))
    parser.add_argument("--diffuse", action="store_true", help="Also capture shadowless fill")
    parser.add_argument("--reverse", action="store_true", help="Also capture opposing raking lights")
    parser.add_argument("--shoot", action="store_true", help="Run Unreal now. Reserve the shared editor first.")
    args = parser.parse_args(argv)
    folder = args.out.resolve()
    if ROOT / "out" not in folder.parents:
        parser.error("--out must be a new subfolder of out/")
    if args.shoot and (ue.OUT / ".turn").exists():
        # Don't queue a diagnostic behind someone else's active editor work.
        with (ue.OUT / ".turn").open() as turn:
            try:
                fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("the Unreal editor is busy")
    control = Controls(args.character)
    folder.mkdir(parents=True, exist_ok=False)
    base = control.plan(folder, args.times)
    cases = ["relief"]
    if args.diffuse:
        cases.append("diffuse")
    if args.reverse:
        cases.extend(("rake", "reverse"))
    for case in cases:
        dest = folder / case
        dest.mkdir()
        page = lighting(base, case)
        (dest / "studio.json").write_text(json.dumps(page, indent=1))
        if args.shoot:
            capture(args.character, dest, page)
        print("Captured" if args.shoot else "Planned", dest, flush=True)


if __name__ == "__main__":
    main()
