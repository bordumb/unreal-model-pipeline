"""Photograph a fixed character from the training cameras and independent inspection views."""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from likeness import label, native, ue
from likeness.hair import facial, repair
from likeness.look import deliver, pullover
from likeness.look.studio import Studio, camera, lamps, SKY
from likeness.shape import clay, rough


PORTRAITS = ("portrait_front", "portrait_turn")


def softboxes():
    """One neutral studio for comparing people independently of the source photographs."""
    return {name: dict(at=at, to=[0, 5, 173], size=[size, size], strength=power)
            for name, at, size, power in (("key", [-90, 145, 242], 115., 5.4),
                                          ("fill", [115, 128, 194], 150., 2.7),
                                          ("rim", [54, -135, 235], 90., 3.8))}


class Review(Studio):
    def __init__(self, who):
        super().__init__(who)
        self.extra = {}
        self.holdout = self.home / "reference/three_quarter.jpg"
        if self.holdout.exists():
            if any((self.home / row["photo"]).samefile(self.holdout) for row in self.page.values()):
                raise ValueError("The holdout has already been used for fitting")
            subprocess.run([native.BUILD / "likeness", "stage", "holdout", who, "--native-only",
                            "--backend", native.BACKEND or "cpu"], cwd=ROOT, check=True)
            self.extra["three_quarter"] = json.loads((self.look / "holdout.json").read_text())
        head = np.load(self.home / "shape/worn.npy")
        top = head[:, 2].max()
        for name, yaw in [("back", 180), ("opposite", -np.sign(self.cams["side"]["yaw"]) * 90)]:
            self.extra[name] = clay.orbit(yaw, [0, 0, top - 17], 170, 170 * 14, [576, 640])
        for name, yaw in zip(PORTRAITS, (0, 35)):
            self.extra[name] = clay.orbit(yaw, [0, 0, top - 23], 185, 185 * 14, [672, 840])
        cv2.imwrite(str(self.look / "neutral.png"), np.full((32, 32, 3), 128, np.uint8))

    def view(self, v, times):
        if v in self.cams:
            return super().view(v, times)
        # Rotate the front studio with the inspection camera. No fitted masks or held-out colour.
        cam = self.extra[v]
        level = self.level["front"]
        rig = lamps(self.found["front"], self.stand, level, self.shine["front"])
        turn = clay.axes(self.cams["front"]).T @ clay.axes(cam)
        for lamp in rig.values():
            for key in ("at", "to"):
                delta = self.stand.back(np.asarray(lamp[key])) - rough.MIDDLE
                lamp[key] = self.stand.there(rough.MIDDLE + delta @ turn).tolist()
        portrait = v in PORTRAITS
        sky = self.found["front"]["sky"] * float(np.mean(level))
        if portrait:
            rig = lamps({"lamps": softboxes()}, self.stand, [1.] * 3)
            sky = .28
        return {**camera(cam, self.stand), "lamps": rig, "pullover": portrait,
                "sky": SKY * sky,
                "middle": float(self.stand.there(rough.MIDDLE)[2]), "times": times, "mask": None,
                "wall": {"picture": str(self.look / "neutral.png"), "times": 1., "plus": 0.}}

    def capture(self, target, views, times):
        target.mkdir(parents=True, exist_ok=True)
        self.shoot(times, only=views, hair=deliver.groom(facial.enabled(self.home)))
        for v in views:
            raw = target / f"{v}.png"
            shutil.copyfile(self.look / f"render_{v}.png", raw)
            cam = self.cams.get(v) or self.extra[v]
            with Image.open(raw) as original:
                render = original.convert("RGB").resize(cam["size"], Image.Resampling.LANCZOS)
            pictures = []
            if v in self.cams or v == "three_quarter":
                path = self.holdout if v == "three_quarter" else self.home / self.page[v]["photo"]
                pictures.append((Image.open(path), label.PHOTO))
            pictures.append((render, label.unreal()))
            label.row(pictures).save(target / f"{v}_labelled.png")

    def score(self, target):
        command = [native.BUILD / "likeness", "stage", "score", self.who,
                   "--native-only", "--backend", native.BACKEND or "cpu"]
        for v in [*self.cams, *(["three_quarter"] if self.holdout.exists() else [])]:
            photo = self.holdout if v == "three_quarter" else self.home / self.page[v]["photo"]
            command.extend(["--view", v, photo, target / f"{v}.png"])
        folder = target / "score"
        with (target / "score.log").open("w") as log:
            result = subprocess.run([*command, "--out", folder], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode not in (0, 1) or not (folder / "score.json").exists():
            raise RuntimeError(f"scorecard did not complete, see {target / 'score.log'}")
        return result.returncode

    def run(self, target):
        target = target.resolve()
        if (ROOT / "out").resolve() not in target.parents:
            raise ValueError("Diagnostic captures belong under out/. Use pipeline.py deliver for a package.")
        if target.exists():
            raise FileExistsError(target)
        repair.verify(self.home, self.cams)
        pullover.checked(self.home)
        target.mkdir(parents=True, exist_ok=False)
        # Check the same files the editor reads. Reuse imported assets only when
        # their file digests match, even when the previous session used this id.
        deliver.import_groom(self.home, self.cams)
        if not ue.main("pullover", self.who):
            raise RuntimeError("could not import the pullover")
        # Limit GPU memory on machines sharing memory with the editor.
        self.capture(target, [*self.cams], 6)
        self.capture(target, [v for v in self.extra if v not in PORTRAITS], 6)
        self.capture(target, PORTRAITS, 6)
        photos = [(Image.open(target / f"{v}.png").convert("RGB").resize((1344, 1680),
                    Image.Resampling.LANCZOS), label.unreal()) for v in PORTRAITS]
        label.row(photos).save(target / "scene.png")
        return self.score(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character")
    parser.add_argument("output", type=pathlib.Path, help="New diagnostic folder under out/")
    args = parser.parse_args()
    if (ROOT / "out").resolve() not in args.output.resolve().parents:
        parser.error("Choose a diagnostic directory under out/. Use pipeline.py deliver for a package.")
    raise SystemExit(Review(args.character).run(args.output.resolve()))
