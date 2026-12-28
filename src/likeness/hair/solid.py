"""Hair never goes through anything solid: not through an ear, not through skin, not through whatever else stands there.

Three things keep it out. The flow is led round what stands out of the skin, an ear for one, before it gets there (past). A strand that dips into the skin is lifted onto it, and one that still goes through something ends in front of it (outside).
At last clear() holds every strand that is about to be written against every triangle and stops the run if a single one goes through.
A Solid is made of any triangles. What a person wears, or a wall beside them, is one more of them.
"""
import numpy as np
from scipy.spatial import cKDTree

ROUND = (1.4, 0.3)                             # cm from what stands out: hair begins to turn at the first and runs along it at the second
GO = 0.4                                       # how strongly hair is sent on along it where it would come to a stand
OFF = 0.35                                     # how strongly hair that is nearer than the second still turns away
SHY = 0.6                                      # pieces of a strand: so far before what is in its way it ends
LIES = 0.02                                    # cm: so high a hair lies on skin
DEEP = 1.0                                     # cm: deeper in the skin than this nothing is lifted out
SIZES = (0.25, 0.6, 1.2)                       # cm: triangles are looked up together with others of their size
MANY = 1_000_000                               # pairs that are looked at together
TURNS = 6                                      # a mended strand has its points elsewhere, so it is looked at again, so many times at the most


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def cut(hairs, last, many=None):
    """Every hair ends at its own step, with so many points, or as many as before."""
    n, k, _ = hairs.shape
    t = np.linspace(0, 1, many or k)[None] * np.maximum(last, 0.3)[:, None]
    i = np.minimum(t.astype(int), k - 2)
    f, row = (t - i)[..., None], np.arange(n)[:, None]
    return hairs[row, i] * (1 - f) + hairs[row, i + 1] * f


def coplanar(a, d, t, later):
    """A segment in the triangle's plane must have some part inside all three edges at once."""
    dot = lambda p, q: (p * q).sum(-1)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    tol = 1e-10 * np.linalg.norm(n, axis=1)
    start = dot(a - t[:, 0], n)
    same = (tol > 0) & (np.abs(start) <= tol) & (np.abs(start + dot(d, n)) <= tol)
    first, last = np.zeros(len(a)), np.ones(len(a))
    for i in range(3):
        inward = np.cross(n, t[:, i] - t[:, i - 1])
        side, speed = dot(a - t[:, i - 1], inward), dot(d, inward)
        same &= (speed != 0) | (side >= 0)
        at = np.divide(-side, speed, out=np.zeros_like(side), where=speed != 0)
        first = np.where(speed > 0, np.maximum(first, at), first)
        last = np.where(speed < 0, np.minimum(last, at), last)
    return same & (first <= last) & (later | (last > 0))


class Solid:
    def __init__(self, triangles, way=1.0, stands=None, scalp=None):
        """triangles: (n, 3, 3). way: 1 where the corners run so that the normal points out of it, else -1, for all or each. stands: which of them stand out, so that hair goes round and not over them"""
        # A first segment may emerge only through an explicitly marked scalp face.
        self.scalp = np.zeros(len(triangles), bool) if scalp is None else np.asarray(scalp, bool)
        if self.scalp.shape != (len(triangles),):
            raise ValueError("expected a scalp mask per triangle")
        self.t, self.mid = triangles, triangles.mean(1)
        self.out = unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) * np.reshape(way, (-1, 1)))
        stands = np.zeros(len(triangles), bool) if stands is None else stands
        size = np.linalg.norm(triangles - self.mid[:, None], axis=-1).max(1)
        self.sorts = []
        for low, high in zip((0, *SIZES), (*SIZES, np.inf)):
            some = np.flatnonzero((size > low) & (size <= high))
            if len(some):
                self.sorts.append((some, cKDTree(self.mid[some]), size[some].max()))
        self.high = cKDTree(self.mid[stands]) if stands.any() else None
        self.flat = np.flatnonzero(~stands)
        self.skin = cKDTree(self.mid[self.flat]) if len(self.flat) else None

    def past(self, p, n, flow):
        """The flow at these spots of the skin (their normals: n), led round what stands out: what points into it is taken away, and what is left runs along it."""
        if self.high is None:
            return flow
        far, i = self.high.query(p, 12, workers=-1)
        w = 1 / np.maximum(far, 0.05) ** 2
        beside = (self.high.data[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)          # not the nearest alone: the way round has no corners
        far = far[:, :1]
        flat = lambda v: v - (v * n).sum(-1, keepdims=True) * n
        close, out = np.clip((ROUND[0] - far) / (ROUND[0] - ROUND[1]), 0, 1), unit(flat(p - beside))
        into, along = np.minimum((flow * out).sum(-1, keepdims=True), 0), np.cross(n, out)
        side = (flow * along).sum(-1, keepdims=True)
        way = np.where(np.abs(side) > 0.05, np.sign(side), np.sign(along[:, 2:]))              # where it comes straight at it, it goes over the top
        away = OFF * np.clip(1 - far / ROUND[1], 0, 1) * out
        return unit(flat(flow - close * into * out - close * into * GO * way * along + away))

    def meets(self, points):
        """For each strand the first of its pieces that goes through something; as many as it has points where none does. Its root may come out of the skin, for there it grows."""
        n, k, _ = points.shape
        first = np.full(n, k)
        if not n:
            return first
        a, go = points[:, :-1].reshape(-1, 3), np.diff(points, axis=1).reshape(-1, 3)
        half = np.linalg.norm(go, axis=1) / 2
        for some, tree, size in self.sorts:
            near = np.flatnonzero(np.isfinite(tree.query(a + go / 2, distance_upper_bound=half.max() + size, workers=-1)[0]))
            for s in range(0, len(near), MANY // 8):
                row = near[s:s + MANY // 8]
                beside = tree.query_ball_point(a[row] + go[row] / 2, half[row] + size + 1e-6, workers=-1)
                many = np.fromiter((len(x) for x in beside), int, len(row))
                if many.sum():
                    row, tri = np.repeat(row, many), some[np.concatenate([np.asarray(x, int) for x in beside if len(x)])]
                    hit = row[self.through(a[row], go[row], tri, row % (k - 1) > 0)]
                    np.minimum.at(first, hit // (k - 1), hit % (k - 1))
        return first

    def through(self, a, go, tri, later):
        """Which of these pieces, from a so far on, go through these triangles. later: whether a strand has left its root"""
        hit = np.zeros(len(a), bool)
        for s in range(0, len(a), MANY):
            w = slice(s, s + MANY)
            t, d = self.t[tri[w]], go[w]
            e, f, q = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], a[w] - t[:, 0]
            h = np.cross(d, f)
            det = (e * h).sum(-1)
            parallel = np.abs(det) < 1e-12
            # Division by infinity would make u, v and at all zero, a spurious hit at the root.
            det = np.where(det == 0, np.inf, det)
            u, r = (q * h).sum(-1) / det, np.cross(q, e)
            v, at = (d * r).sum(-1) / det, (f * r).sum(-1) / det
            blocked = later[w] | ~self.scalp[tri[w]]
            hit[w] = np.isfinite(det) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (at >= 0) & (at <= 1) & (blocked | ((d * self.out[tri[w]]).sum(-1) < 0))
            if parallel.any():
                hit[w][parallel] |= coplanar(a[w][parallel], d[parallel], t[parallel], blocked[parallel])
        return hit

    def lifted(self, points):
        """The same strands with whatever lies in the skin laid onto it, but not their roots."""
        if self.skin is None:
            return points
        p = points[:, 1:].reshape(-1, 3)
        _, i = self.skin.query(p, 8, workers=-1)
        i = self.flat[i]
        foot = nearest(p[:, None], self.t[i])                                                  # on each of the triangles beside it
        far = np.linalg.norm(p[:, None] - foot, axis=-1)
        best, row = far.argmin(1), np.arange(len(p))
        w = 1 / np.maximum(far, 1e-3) ** 2
        n = unit((self.out[i] * w[..., None]).sum(1))
        foot = foot[row, best]
        high = ((p - foot) * n).sum(1)
        low = (high < LIES) & (high > -DEEP)
        p = np.where(low[:, None], foot + LIES * 1.5 * n, p)
        return np.concatenate([points[:, :1], p.reshape(len(points), -1, 3)], 1)

    def clear(self, points, what):
        """Nothing gets past this: a single strand through anything ends the run."""
        bad = int((self.meets(points) < points.shape[1]).sum())
        if bad:
            raise SystemExit(f"{bad} strands of {what}: hair can't go through anything solid")


def nearest(p, t):
    """The place on each triangle that is nearest to p."""
    a, b, c = t[..., 0, :], t[..., 1, :], t[..., 2, :]
    dot = lambda x, y: (x * y).sum(-1, keepdims=True)
    ab, ac, ap = b - a, c - a, p - a
    aa, bb, ab_ac, d1, d2 = dot(ab, ab), dot(ac, ac), dot(ab, ac), dot(ab, ap), dot(ac, ap)
    det = np.maximum(aa * bb - ab_ac ** 2, 1e-15)
    v, w = (bb * d1 - ab_ac * d2) / det, (aa * d2 - ab_ac * d1) / det
    line = lambda x, y: x + (y - x) * np.clip(dot(p - x, y - x) / np.maximum(dot(y - x, y - x), 1e-15), 0, 1)
    edges = np.stack([line(a, b), line(b, c), line(c, a)])
    best = np.linalg.norm(edges - p, axis=-1).argmin(0)
    rim = np.take_along_axis(edges, best[None, ..., None], 0)[0]
    return np.where((v >= 0) & (w >= 0) & (v + w <= 1), a + v * ab + w * ac, rim)


def outside(points, held, solids):
    """These strands so that they go through nothing. held(points) -> {pose: the same strands as they lie then}, solids: {pose: Solid}. A strand is lifted out of the skin; what still goes through something then ends before it.
    -> (points, which of the strands are left)"""
    kept, watch = np.arange(len(points)), np.arange(len(points))                               # only what was mended has to be looked at again
    points = points.copy()
    for turn in range(TURNS):
        now = held(points[watch])
        first = np.min([solids[v].meets(p) for v, p in now.items()], 0)
        bad = first < points.shape[1]
        if not bad.any():
            break
        watch, first = watch[bad], first[bad]
        if turn < 2:
            for v, p in now.items():                                                           # each pose lifts by what is lacking in it
                points[watch] += solids[v].lifted(p[bad]) - p[bad]
        else:
            points[watch] = cut(points[watch], np.maximum(first - SHY, 0))
            gone = watch[first < 2]
            stay = np.ones(len(points), bool)
            stay[gone] = False
            points, kept, watch = points[stay], kept[stay], (np.cumsum(stay) - 1)[watch[first >= 2]]
        if not len(watch):
            break
    return points, kept
