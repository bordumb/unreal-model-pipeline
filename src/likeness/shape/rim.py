"""The outline of a head as a camera sees it, and which piece of it belongs to which piece of an outline traced in a photo."""
import numpy as np

from likeness.shape import clay
from likeness import native


class Rim:
    def __init__(self, faces, use):
        """faces: the whole head's. use: which points take part."""
        self.whole = faces
        f = faces[use[faces].all(1)]
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        t = np.tile(np.arange(len(f)), 3)
        key = np.sort(e, 1)
        order = np.lexsort((key[:, 1], key[:, 0]))
        key, t = key[order], t[order]
        two = np.flatnonzero((key[1:] == key[:-1]).all(1))
        self.faces, self.edges, self.sides = f, key[two], np.stack([t[two], t[two + 1]], 1)

    def seen(self, cam, p):
        """-> edges on the outline (n, 2 points), where they are in the photo, and which way is out there. Only edges with nothing behind them: not the cheek before the ear, nor the inside of the mouth."""
        n = np.cross(p[self.faces[:, 1]] - p[self.faces[:, 0]], p[self.faces[:, 2]] - p[self.faces[:, 0]]) * clay.facing(p, self.faces)
        to = (n * (p[self.faces].mean(1) - cam["at"])).sum(1) < 0
        rim = to[self.sides[:, 0]] != to[self.sides[:, 1]]
        out = (n[self.sides[rim, 0]] + n[self.sides[rim, 1]]) @ clay.axes(cam)[:2].T
        edges, out = self.edges[rim], out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        at = clay.seen(cam, p[edges].mean(1))[0]
        k = 12 * np.linalg.norm(np.subtract(cam["at"], p.mean(0))) / cam["zoom"]                          # drawn small, at 12 pixels per cm: this is asked often
        small = {**cam, "zoom": cam["zoom"] * k, "size": [int(np.ceil(s * k)) for s in cam["size"]], "mid": [(m + 0.5) * k - 0.5 for m in cam["mid"]]}
        bare = ~native.silhouette(small, p, self.whole)
        x, y = np.moveaxis(((at + 0.5) * k - 0.5)[None] + out[None] * np.array([1.5, 2.5])[:, None, None], -1, 0).round().astype(int)
        inside = (x >= 0) & (y >= 0) & (x < bare.shape[1]) & (y < bare.shape[0])
        free = np.where(inside, bare[y * inside, x * inside], True).all(0)
        return edges[free], at[free], out[free]

    def match(self, cam, p, line, out, reach):
        """For every traced place the nearest piece of outline that faces the same way. -> (which places, edges)"""
        edges, at, faces_out = self.seen(cam, p)
        d = at[None] - line[:, None]
        away = np.abs((d * out[:, None]).sum(-1))
        along = np.abs(d[..., 1] * out[:, None, 0] - d[..., 0] * out[:, None, 1])
        far = away + 0.5 * along + np.where((out @ faces_out.T > 0.55) & (along < reach / 4) & (away < reach), 0, np.inf)
        best = far.argmin(1)
        ok = np.isfinite(far[np.arange(len(line)), best])
        return np.flatnonzero(ok), edges[best[ok]]


def outward(line, inside):
    """Which way is out, for each place of a traced line. inside: (h, w) true where the person is."""
    d = np.gradient(line, axis=0)
    d = np.stack([np.convolve(np.pad(d[:, i], 2, mode="edge"), np.ones(5) / 5, "valid") for i in (0, 1)], 1)
    n = np.stack([d[:, 1], -d[:, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    x, y = (line + 5 * n).round().astype(int).T
    in_ = inside[np.clip(y, 0, inside.shape[0] - 1), np.clip(x, 0, inside.shape[1] - 1)]
    return np.where(in_[:, None], -n, n)
