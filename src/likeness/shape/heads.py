"""Epic's 29 heads: their average, and the ways people differ from it. All share the same points and triangles.

The files in models/heads are read out of Epic's MetaHuman presets. They stay on this machine (models/ is not in the repository).
"""
import functools, pathlib

import numpy as np
from scipy.spatial import cKDTree

HOME = pathlib.Path(__file__).resolve().parents[3] / "models/heads"
SKIN, EYES, BODY = 0, (3, 4), 10          # kinds of triangles; body and shoulders are a second mesh with a picture map of its own


class Shape:
    """Triangles, what each belongs to, and its place in the skin's picture map. Part: head or body."""

    def __init__(self, part="head"):
        self.faces = np.fromfile(HOME / f"{part}_faces.bin", np.int32).reshape(-1, 3)
        self.kinds = np.fromfile(HOME / f"{part}_kinds.bin", np.int32)
        self.uv = np.fromfile(HOME / f"{part}_uv.bin", np.float32).reshape(-1, 3, 2)

    def only(self, *kinds):
        keep = np.isin(self.kinds, kinds)
        other = object.__new__(Shape)
        other.faces, other.kinds, other.uv = self.faces[keep], self.kinds[keep], self.uv[keep]
        return other


def whole():
    """Head, eyes and body as one: the body's points come after the head's."""
    head, body = Shape().only(SKIN, *EYES), Shape("body")
    one = object.__new__(Shape)
    one.faces = np.concatenate([head.faces, body.faces + len(basis()[0])])
    one.kinds = np.concatenate([head.kinds, np.full(len(body.faces), BODY)])
    one.uv = np.concatenate([head.uv, body.uv - np.array([1.0, 0.0], np.float32)])
    return one


def names():
    return sorted(f.stem for f in HOME.glob("[A-Z]*.bin"))


def points(name):
    return np.fromfile(HOME / f"{name}.bin", np.float32).reshape(-1, 3).astype(float)


@functools.lru_cache(1)
def basis(leave_out=()):
    """The average head and the ways Epic's heads differ from it, strongest first. Every head counts mirrored as well, so the first ways are even ones. One unit is one usual difference between people."""
    heads = np.stack([points(n) for n in names() if n not in leave_out])
    mean = heads.mean(0)
    other = cKDTree(mean).query(mean * [-1, 1, 1])[1]
    flip = heads[:, other] * [-1, 1, 1]
    mean = (mean + flip.mean(0)) / 2
    skin = np.unique(Shape().only(SKIN).faces)
    parts = []
    for group, many in (((heads + flip) / 2 - mean, 24), ((heads - flip) / 2, 4)):
        u = np.linalg.svd(group[:, skin].reshape(len(group), -1), full_matrices=False)[0]
        parts.append((u[:, :many].T @ group.reshape(len(group), -1) / np.sqrt(len(group))).reshape(many, -1, 3))
    return mean, np.concatenate(parts)
