"""Puts the solved head on a MetaHuman with the person's measurements.

  .venv_mica/bin/python3 src/likeness/shape/wear.py <character id>      after shape/solve.py; needs recipe.json; about 20 seconds once Unreal runs

The solved head stands where Epic's heads stand on the body they were read from. A smaller person's head is smaller and sits lower, and its neck has to meet another body. So the solved head is moved there, and its neck passes into the person's own.
Writes shape/stands.json, how to get from the one place to the other, and shape/worn.npy, the head as the MetaHuman then has it, back where the cameras are.
"""
import json, pathlib, sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]
from likeness import ue
from likeness.shape import heads

PRESET = "Ada"


FACE = 169.0                                   # cm on the average head: above this a preset's face is the same on every body
NECK = (159.0, 168.0)                          # from here down, where the hem to the body is, the neck is the body's own, from there up the photo's


class Stand:
    """The turn, scale and step from Epic's place to the person's own."""

    def __init__(self, turn, scale, start, end):
        self.turn, self.scale, self.start, self.end = np.asarray(turn), float(scale), np.asarray(start), np.asarray(end)

    def there(self, p):
        return (p - self.start) @ self.turn * self.scale + self.end

    def back(self, p):
        return (p - self.end) @ self.turn.T / self.scale + self.start

    def page(self):
        return {"turn": self.turn.tolist(), "scale": self.scale, "start": self.start.tolist(), "end": self.end.tolist()}


def stand(home):
    return Stand(**json.loads((home / "stands.json").read_text()))


def between(a, b):
    """The stand that lays points a on points b."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, v = np.linalg.svd((a - ma).T @ (b - mb))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
    return Stand(u @ flip @ v, (s * np.diag(flip)).sum() / ((a - ma) ** 2).sum(), ma, mb)


def read(path):
    return np.fromfile(path, np.float32).reshape(-1, 3).astype(float)


def calibration(who, home):
    """Use the same rigid-fit check on a second stock head if the first includes moving neck vertices."""
    skin = np.unique(heads.Shape().only(heads.SKIN).faces)
    errors = []
    for name in (PRESET, "Jelena"):
        if not ue.main("body", who, f"PRESET={name}"):
            raise SystemExit("the body could not be made")
        here, preset = read(home / "preset.bin"), heads.points(name)
        face = np.zeros(len(preset), bool)
        face[skin] = True
        face &= (preset[:, 1] > 4) & (preset[:, 2] > FACE)
        st = between(preset[face], here[face])
        off = 10 * np.linalg.norm(st.there(preset[face]) - here[face], axis=1).max()
        print(f"{who}: {name} calibration worst {off:.4f} mm")
        if off <= 0.5:
            return here, preset, face, st
        errors.append(f"{name} {off:.2f} mm")
    raise SystemExit("no rigid face calibration within 0.5 mm on this body: " + ", ".join(errors))


def main(who, *words):
    home = ROOT / f"characters/{who}/shape"
    here, preset, face, st = calibration(who, home)
    solved = np.load(home / "head.npy")
    up = np.clip((heads.basis()[0][:, 2] - NECK[0]) / (NECK[1] - NECK[0]), 0, 1)
    own = (here - st.there(preset)) * (1 - up * up * (3 - 2 * up))[:, None]                  # how the neck of this body differs from the one the heads were read from
    (st.there(solved) + own).astype(np.float32).tofile(home / "wanted.bin")
    face.astype(np.uint8).tofile(home / "face.bin")
    if not ue.main("shape", who, *words):
        raise SystemExit("the MetaHuman did not take the head")
    np.save(home / "worn.npy", st.back(read(home / "worn.bin")))
    (home / "stands.json").write_text(json.dumps(st.page()) + "\n")
    print(f"{who}: head {st.scale:.3f} times Epic's size, {(st.end - st.start)[2]:.1f} cm higher; worn")


if __name__ == "__main__":
    main(*sys.argv[1:])
