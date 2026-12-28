"""Skin that can be pulled to measured places as a hand pulls clay: the pull is smooth, so the fine shapes that Epic modelled stay."""
import sys
from likeness import native
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

BEND, STRETCH, HOLD, EVEN = 0.012, 0.004, 2e-4, 2e-3                    # what bending, stretching and moving the skin costs, and a difference between left and right


def laplace(p, faces):
    """Differences between each point and its neighbours, by the angles of the triangles; and each point's share of the skin."""
    n, rows, cols, vals = len(p), [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        i, j, k = faces[:, a], faces[:, b], faces[:, c]
        u, v = p[i] - p[k], p[j] - p[k]
        w = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-9), 0.05, 5) / 2
        rows += [i, j]
        cols += [j, i]
        vals += [w, w]
    m = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr()
    big = np.linalg.norm(np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]), axis=1) / 6
    area = np.bincount(faces.ravel(), np.repeat(big, 3), n)
    return sp.diags(np.asarray(m.sum(1)).ravel()) - m, np.maximum(area, 1e-6)


class Skin:
    """The skin of a head at rest. It knows how all of it gives way when a few of its points are pulled."""

    def __init__(self, p, faces, still, other, soft=1.0):
        """still: how firmly each point is held besides (0: free). other: for every point the one on the other side."""
        n = len(p)
        L, area = laplace(p, faces)
        lone = np.ones(n, bool)
        lone[faces] = False
        cost = (L @ sp.diags(1 / area) @ L * BEND + L * STRETCH) / soft + sp.diags(np.where(lone, 1.0, HOLD + still))
        twin = sp.csr_matrix((np.ones(n), (np.arange(n), other)), (n, n))
        self.back = []
        for s in (1, -1):                                               # left to right is mirrored, the other two directions are the same on both sides
            q = sp.eye(n) + s * twin
            matrix = (cost + EVEN * (q.T @ q)).tocsc()
            if native.ENABLED and sys.platform == "darwin":
                self.back.append(native.Factor(matrix))
            else:
                self.back.append(splu(matrix, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True), diag_pivot_thresh=0.0))
        self.n, self.place, self.give = n, np.full(n, -1), [np.zeros((n, 0), np.float32)] * 2

    def know(self, points):
        """Learns how the skin gives way under these points. Each is learned once."""
        new = np.setdiff1d(points, np.flatnonzero(self.place >= 0))
        if len(new):
            if isinstance(self.back[0], native.Factor):
                offset = self.give[0].shape[1]
                responses = [b.responses(new) for b in self.back]
                need = offset + len(new)
                if not hasattr(self, "_space") or self._space[0].shape[0] < need:
                    capacity = max(need, int(offset * 1.5))
                    self._space = [np.empty((capacity, self.n), np.float32) for _ in responses]
                    for store, old in zip(self._space, self.give):
                        store[:offset] = old.T
                for store, columns in zip(self._space, responses):
                    store[offset:need] = columns.T
                self.give = [store[:need].T for store in self._space]
                self.place[new] = offset + np.arange(len(new))
                return
            pull = np.zeros((self.n, len(new)))
            pull[new, np.arange(len(new))] = 1
            self.place[new] = self.give[0].shape[1] + np.arange(len(new))
            self.give = [np.concatenate([g, b.solve(pull).astype(np.float32)], 1) for g, b in zip(self.give, self.back)]


class Pull:
    """Many small pulls at once: at spots (points (k, m), shares (k, m)), each along its own direction (k, 3)."""

    def __init__(self, skin, ids, share, way):
        skin.know(np.unique(ids))
        k = len(ids)
        self.skin, self.points = skin, np.unique(ids)
        col = np.searchsorted(self.points, ids)
        rows = np.repeat(np.arange(k), ids.shape[1])
        self.parts = [sp.csr_matrix(((share * way[:, [i]]).ravel(), (rows, col.ravel())), (k, len(self.points))) for i in range(3)]
        cols = skin.place[self.points]
        self.near = [g[np.ix_(self.points, cols)].astype(float) for g in skin.give]

    def common(self):
        """How much every pull moves the spot of every other one: (k, k)."""
        return sum(np.asarray(b @ (b @ self.near[int(i > 0)].T).T) for i, b in enumerate(self.parts))

    def move(self, force):
        """How far every point of the skin moves under these forces."""
        cols = self.skin.place[self.points]
        if native.ENABLED:
            # Gather the short force vector instead of copying the large response matrix.
            moved = []
            for i, b in enumerate(self.parts):
                g = self.skin.give[int(i > 0)]
                load = np.zeros(g.shape[1], np.float32)
                load[cols] = b.T @ force
                moved.append(g @ load)
            return np.stack(moved, 1).astype(float)
        return np.stack([self.skin.give[int(i > 0)][:, cols] @ (b.T @ force).astype(np.float32) for i, b in enumerate(self.parts)], 1).astype(float)

    def there(self, moved):
        """How far each spot moves along its direction, if the skin moves like this."""
        return sum(b @ moved[self.points, i] for i, b in enumerate(self.parts))
