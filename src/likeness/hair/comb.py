"""Grows a person's hair from the photos and combs it the way they show it.

  .venv_mica/bin/python3 src/likeness/hair/comb.py <character id>      after shape/pose.py; writes characters/<id>/hair/*.glb

Which way hair lies: the grain of the photo where it is clear, and between and behind that what such hair does. Tied hair runs to its knot, loose short hair away from the whorl at the back of the crown.
Tied hair is long: every hair is followed from its root over the skull into the knot. Loose hair ends after its own length, and nowhere far outside the photos' outline.
Under it all lies a closed dark coat, or wall and skin would sparkle through the gaps.
"""
import os, pathlib, sys
from contextlib import nullcontext
from copy import copy

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from core import hair_traits
from likeness import native
from likeness.hair import grain, groups, nape, pigment, repair, solid, strands, trace
from likeness.hair.solid import cut
from likeness.hair.ground import FINE, SOFT, SOME, Ground, beyond, lay, look, outline, round_, step
from likeness.photos.matte import fringe
from likeness.shape import clay, wear

FIRST = 0.45                                   # where hair begins, single hairs are so much thinner than elsewhere
MANY = {"tied": 30000, "loose": 60000}
GRAFT = os.environ.get("FRINGE") != "strands"    # the hairline is the photo's own, painted on the skin (look/coat.py). FRINGE=strands makes strands of it instead: that looks drawn on
DEPTH = 8                                      # exponent: reserve strands for hair dense both here and nearby
FLAT = (0.04, 0.2)                             # share of the skin: what hides less than the first is painted on it, above the second it is hair of its own
CLING = (0.3, 2.0)                             # cm from the hairline: from the first on hairs cling together in locks, from the second on fully. At a parting each lies for itself
UNDER = 0.05                                   # cm: the hairs of the closed dark layer below
MOVED = 0.03                                   # cm: hairs that a turned neck carries along further than this are kept in a mesh of their own for each photo
LONG = {"tied": 30.0, "loose": 3.2}            # cm at the most
STEPS = {"tied": 34, "loose": 10}
CELL = 0.1                                     # cm: over cells of this size it is compared how thick hair stands
MOST = 0.97                                    # hair that hides this much is as thick as can be
ANSWERS = 1.2                                  # cm from its root: so far a hair is asked whether more or fewer like it are needed
ROUNDS = 12                                    # times that their number is mended
POOL, LIMIT = {"tied": 50000, "loose": 60000}, {"tied": 55000, "loose": 110000}          # roots to choose from, some of them more than once; hairs at the most
CHOOSE = (0, 3)                                # the turns in which roots are chosen
MEND, ALIKE = 6, 0.12                          # times at the most that the coat is mended; cm: so near to the photo's outline the hair's has to come
TORN = 1.8                                     # times as long as it was: no piece of a hair is pulled out farther by the neck
EARLY = 0.2                                    # the first step of a hair is so much shorter than its last
INTO, FINER = 0.12, 3                          # cm: a hair that comes about so far into skin that is bare in a photo ends there; it is looked at in steps so many times shorter than its own
DRAWN = {"tied": 22, "loose": 10}               # points of a hair in Unreal: with so many none strays 0.02 cm from its curve
LEAVE = 1.5                                    # cm from a knot or its foot: there tied hair leaves the skull and goes into it
SPREAD = 0.15                                   # cm round its spot that a hair may grow: many from one spot would make a tuft
LOCK = 0.35                                    # cm between the middles of two locks
ONE_LINE = 0.8                                  # cosine: hairs side by side at a smaller angle than this belong together
CLEAR = 0.35                                   # how clear the grain must be to count
WHORL = np.array([1.0, -8.5, 190.0])           # where loose hair turns, back on top of the head


def split(view, tone):
    """Strand target before scattering, and the cover still needed on the skin after thinning."""
    local = trace.thick(view.cover, view.clear, view.near, 0, 1)
    cover = fringe(view.colour, view.bare, view.cover, tone)
    opening = None
    if groups.ENABLED and hasattr(view, "grain"):
        # Use the same observed opening for the strand population, the thick
        # backing and the skin. Never darken an already visible part.
        opening = groups.openings(view)
        cover = np.minimum(cover, 1 - opening)
    strands = np.minimum(np.minimum(cover, local) ** DEPTH, MOST)
    # A scattered hair survives with at most the local probability used in feather().
    # Uncovered shares multiply. Subtracting the unthinned target would leave pale holes.
    expected = strands * (strands / MOST)
    paint = (cover - expected) / (1 - expected)
    if opening is not None:
        # Long lengths from other roots can still cross the lock, so the
        # local root probability understates actual foreground coverage.
        # Expose the underlying scalp only where a parting was measured.
        paint *= 1 - .8 * step(opening, .012, .055)
        paint = groups.boundary(view, tone, cover, paint, opening)
    return strands, paint


class Comb:
    def __init__(self, home):
        self.traits = hair_traits.load(home)
        if self.traits.representation != "strands":
            raise ValueError(f"{self.traits.representation} needs a separate geometry generator (spec 0003)")
        stand = wear.stand(home / "shape")
        self.diameter = self.traits.on_head(stand.scale)
        self.home, self.views = home, look(home)
        self.ground = g = Ground(np.load(home / "shape/worn.npy"), self.views, stand.back(wear.read(home / "shape/body.bin")))
        self.chance, self.kind = g.chance, "tied" if g.knot else "loose"
        self.scalp = None
        self.flow = g.solid[""].past(g.p, g.n, self.combed())
        if GRAFT:
            self.rest = {v: split(one, g.tone)[0] for v, one in self.views.items()}
        else:
            *self.traced, self.rest = trace.hairs(g, self.views, self.flow, np.random.default_rng(17))

    def plan(self):
        """Which way hair would lie if nobody had looked."""
        g = self.ground
        if g.knot:
            foot = g.knot.mid - g.knot.axis * g.knot.high * 0.9
            return lay(foot - g.p, g.n)
        down = step(g.n[:, 2], 0.75, 0.25)[:, None]
        return lay(lay(g.p - WHORL, g.n) * (1 - down) + lay(np.broadcast_to([0, 0.25, -1.0], g.p.shape), g.n) * down, g.n)

    def combed(self):
        """Which way hair lies at every spot. A photo shows the line that hair lies on, not which way along it: that is told by the hairs beside, and in the end by the hairline, for hair grows away from it, and by the plan."""
        g, plan = self.ground, self.plan()
        lines, sure = np.zeros((len(plan), 3, 3)), np.zeros(len(plan))
        for v in self.views.values():
            for p, n, share in ((*g.held[v.name], 1.0),) + (((*g.twin(v.name), 0.25),) if v.name == "side" else ()):
                flip = [-1, 1, 1] if share < 1 else [1, 1, 1]
                new, clear = v.along(p + n * g.coat[:, None], n, plan * flip)
                new = lay(new * flip, g.n)
                w = v.sees(p, n) ** 1.5 * share * np.clip((clear - CLEAR) / 0.4, 0, 1) * np.clip(v.read(v.cover, v.at(p + n * g.coat[:, None])[0]) / 0.3, 0, 1)
                lines, sure = lines + w[:, None, None] * new[:, :, None] * new[:, None], sure + w
        lines += 0.003 * plan[:, :, None] * plan[:, None]                                    # where no photo looks
        _, i = g.tree.query(g.p, 16, workers=-1)
        for _ in range(12):
            lines = 0.5 * lines + 0.5 * lines[i].mean(1)
        flow = lay(np.linalg.eigh(lines)[1][:, :, 2], g.n)
        flow *= self.sides(flow, plan, np.clip(sure, 0.02, 1))[:, None]
        for _ in range(3):                                                                    # what is left of steps, but not over a parting
            beside = (flow[i] * flow[:, None]).sum(-1, keepdims=True) > 0
            flow = lay((flow[i] * beside).mean(1) + 1e-9 * flow, g.n)
        return flow

    def sides(self, flow, plan, sure):
        """1 or -1 for every spot: neighbours whose hairs lie on nearly the same line run the same way. Where lines meet at an angle, as at a parting, each side is asked for itself."""
        g, n = self.ground, len(flow)
        _, i = g.tree.query(g.p, 9, workers=-1)
        a, b = np.repeat(np.arange(n), 8), i[:, 1:].ravel()
        turn = (flow[a] * flow[b]).sum(1)
        good = np.abs(turn) > ONE_LINE
        tree = minimum_spanning_tree(sp.csr_matrix((1.001 - np.abs(turn[good]), (a[good], b[good])), (n, n)))
        tree = tree + tree.T
        many, piece = connected_components(tree, directed=False)
        side, done = np.zeros(n), np.zeros(many, bool)
        first = np.unique(piece, return_index=True)[1]
        side[first] = 1
        now = first
        while len(now):                                                                       # from one spot of each piece outwards
            steps = tree[now].tocoo()
            here, there = now[steps.row], steps.col
            new = side[there] == 0
            here, there = here[new], there[new]
            side[there] = side[here] * np.sign((flow[here] * flow[there]).sum(1) + 1e-12)
            now = np.unique(there)
        k = g.tree.query(g.p, 40, workers=-1)[1]
        away = lay((g.p[k] * g.cover[k][..., None]).sum(1) / np.maximum(g.cover[k].sum(1), 1e-6)[:, None] - g.p[k].mean(1) + 1e-9, g.n)          # towards where more hair is
        rim = np.exp(-g.edge / 0.7) * (g.cover > 0.2)
        votes = np.bincount(piece, side * sure * ((flow * plan).sum(1) + 4 * rim * (flow * away).sum(1)), many)
        return side * np.where(votes >= 0, 1, -1)[piece]

    def roots(self, many):
        """Spots on the skin that hair covers, more of them where it begins."""
        g = self.ground
        share = (g.cover > SOME) * (1 + 3 * np.exp(-g.edge / 1.0))
        return self.chance.choice(len(g.p), many, p=share / share.sum())

    def hairs(self, root, chance):
        """One hair from every root -> (points, lock)"""
        g, kind, n = self.ground, self.kind, len(root)
        self.chance = chance
        if kind == "tied":
            hairs, stop = self.follow(root, np.clip(1 - np.abs(chance.normal(size=n)) * 0.22, 0.2, 1.02), LONG[kind], STEPS[kind], chance.normal(size=n) * (0.03 * self.traits.drift))
        else:
            long = LONG[kind] * np.clip(g.coat[root] / 1.6, 0.25, 1) * chance.uniform(0.7, 1.15, n)
            hairs, stop = self.follow(root, chance.uniform(0.3, 1.1, n), long, STEPS[kind], chance.normal(size=n) * (0.2 * self.traits.drift))
        far, i = g.tree.query(hairs, workers=-1)
        bare = (g.cover[i] < SOME) & (far < 1)
        bare[:, 0] = False
        stop = np.where(bare.any(1), np.minimum(stop, np.argmax(bare, 1)), stop)              # a hair ends where the photos show no more hair
        k = hairs.shape[1]
        bare = self.bares(cut(hairs, np.full(n, k - 1), (k - 1) * FINER + 1), INTO * chance.uniform(0, 1.6, n)[:, None])
        bare[:, :FINER] = False
        stop = np.where(bare.any(1), np.minimum(stop, np.argmax(bare, 1) / FINER), stop)
        return gather(cut(hairs, stop), chance, (0.45 if kind == "tied" else 0.6) * step(g.edge[root], *CLING))

    def lower(self, root, chance):
        """The closed dark layer below."""
        self.chance = chance
        if self.kind == "tied":
            return cut(*self.follow(root, np.full(len(root), 0.45), LONG["tied"], 20))
        return self.follow(root, np.full(len(root), 0.45), 2.0, 6)[0]

    def follow(self, root, high, long, steps, veer=0.0):
        """Hairs from these spots along the flow. high: how high in the coat each lies, 0 to 1. long: cm. -> (n, steps, 3), and at which step each has reached the knot"""
        g, n = self.ground, len(root)
        at = g.p[root] + lay(self.chance.normal(size=(n, 3)), g.n[root]) * np.sqrt(self.chance.random((n, 1))) * SPREAD
        out, gone, stop = np.zeros((n, steps, 3)), np.zeros(n), np.full(n, steps - 1)
        leaving = np.zeros(n, bool)
        share = np.linspace(EARLY, 1, steps - 1)                                              # short steps first: near its root a hair rises and turns most
        share = np.r_[0, share / share.sum()]
        long = np.broadcast_to(long, n)
        rise = 0.25 + 0.7 * self.chance.random(n)                                             # cm from its root to where it lies in its place
        foot, nn, i = g.near(at)
        base = g.p[np.argmin(np.linalg.norm(g.p + g.n * g.coat[:, None] - g.knot.mid, axis=1))] if g.knot else None
        for j in range(steps):
            pace = long * share[min(j + 1, steps - 1)]
            up = g.coat[i] * high * (1 - np.exp(-2.5 * gone / rise))
            out[:, j] = foot + nn * (up if j else -0.05 + 0 * up)[:, None]
            if g.knot:
                if j:
                    leaving |= (np.linalg.norm(foot - base, axis=1) < LEAVE) | (g.knot.deep(out[:, j - 1]) < 1 + LEAVE / g.knot.wide)
                    go = g.knot.mid - out[:, j - 1]
                    far = np.linalg.norm(go, axis=1, keepdims=True)
                    was = out[:, j - 1] - out[:, max(j - 2, 0)]                               # it bends into the knot, it does not turn a corner
                    go = go / np.maximum(far, 1e-6) * 0.45 + was / np.maximum(np.linalg.norm(was, axis=1, keepdims=True), 1e-6)
                    out[leaving, j] = (out[:, j - 1] + go / np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-6) * np.minimum((long * share[j])[:, None], far))[leaving]
                stop[(g.knot.deep(out[:, j]) < 0.7) & (stop == steps - 1)] = j
            way = g_turn(self.flow[i], nn, np.broadcast_to(veer, n))
            half, hn, hi = g.near(foot + way * pace[:, None] / 2)                             # a look half a step ahead keeps the hair on its curve
            way = g_turn(self.flow[hi], hn, np.broadcast_to(veer, n))
            foot, nn, i = g.near(foot + way * pace[:, None])
            gone += pace
        ends = lambda a, b: 2 * a - b[:, ::-1]                                                 # carried on beyond both ends, so that evening it out does not draw a hair away from its root
        longer = np.concatenate([ends(out[:, :1], out[:, 1:5]), out, ends(out[:, -1:], out[:, -5:-1])], 1)
        return gaussian_filter1d(longer, 0.9, axis=1)[:, 4:-4], stop

    def fine(self, root):
        """How thick a hair from this root is, as a share of the usual: they are thinnest where hair begins."""
        return FIRST + (1 - FIRST) * step(self.ground.edge[root], 0, 1.0)

    def bares(self, hairs, into):
        """Which points of these hairs lie so many cm into skin that a photo shows without hair, an ear for one."""
        out, held = np.zeros(hairs.shape[:2], bool), self.in_views(hairs)
        for v in self.views.values():
            for flip in ((1, 1, 1), (-1, 1, 1)) if v.name == "side" else ((1, 1, 1),):
                xy, z = v.at((held[v.name] * flip).reshape(-1, 3))
                out |= ((v.read(v.empty, xy).reshape(out.shape) > into) & (z < v.read(v.far, xy, 1e5) + 0.1).reshape(out.shape))
        return out

    def in_views(self, hairs):
        """The same hairs with the neck as it was held in each photo. The knot goes with the head."""
        g = self.ground
        dots = hairs.reshape(-1, 3)
        much = step(g.knot.deep(dots), 0.9, 1.4) if g.knot else None
        if native.ENABLED:
            self.scalp = self.scalp or native.Scalp(g.p, g.held)
            return self.scalp.carry(hairs, much)
        beside = g.tree.query(dots, 6, workers=-1)[1]
        by = {v: (g.held[v][0] - g.p)[beside].mean(1) * (1 if much is None else much[:, None]) for v in self.views}
        return {v: hairs + by[v].reshape(hairs.shape) for v in by}

    def feather(self, bundle, chance):
        """Thin whole strands where the final, scattered paths would draw across a photographed gap."""
        points, width, colour = bundle
        keep = np.ones(len(points))
        for name, held in self.in_views(points).items():
            v = self.views[name]
            for flip in ((1, 1, 1), (-1, 1, 1)) if name == "side" else ((1, 1, 1),):
                xy, z = v.at((held * flip).reshape(-1, 3))
                far = v.read(v.far, xy, 1e5)
                # Only where the strand would show against the head. Leave the silhouette alone.
                seen = (far < 1e4) & (z < far + 0.1) & (v.read(v.clear, xy) > 0.5)
                share = np.ones(len(xy))
                share[seen] = v.read(self.rest[name], xy[seen]) / MOST
                keep = np.minimum(keep, share.reshape(points.shape[:2]).min(1))
        take = chance.random(len(points)) < keep
        return points[take], np.broadcast_to(width, len(points))[take], colour[take]

    def outside(self, bundles):
        """The same hairs, none of them in anything solid, however the neck is held."""
        out = []
        for points, width, colour in bundles:
            points, kept = solid.outside(points, lambda p: {"": p, **self.in_views(p)}, self.ground.solid)
            out.append((points, np.broadcast_to(width, len(kept) if np.ndim(width) == 0 else len(width))[kept if np.ndim(width) else slice(None)], colour[kept]))
        return out

    def temples(self, chance, steps):
        """Short locks hanging ahead of the ears. The main flow sweeps around each ear to the back.
        Require hair in both photographs all the way down, using the side photo for both sides."""
        g = self.ground
        out = [np.empty((0, steps, 3))]
        if not {"front", "side"} <= self.views.keys():
            return out[0]
        front, side = self.views["front"], self.views["side"]
        for ear in g.ears:
            high = np.ptp(ear[:, 2])
            sign = np.sign(ear[:, 0].mean())
            # Look for dense roots just above and ahead of this ear.
            forward = (g.p[:, 1] - ear[:, 1].max()) / high
            up = (g.p[:, 2] - ear[:, 2].max()) / high
            roots = np.flatnonzero((g.cover > 0.9) & (sign * g.n[:, 0] > 0.7) &
                                   (forward > -0.05) & (forward < 0.23) & (up > -0.1) & (up < 0.18))
            if not len(roots):
                continue
            # A strip of hair roughly a sixth of an ear wide, two layers deep.
            n = round(high / (3 * self.diameter * FIRST))
            root = chance.choice(roots, n)
            t = np.linspace(0, 1, steps)
            height = chance.uniform(0.32, 0.72, (n, 1))
            lift = chance.uniform(0.02, 0.18, (n, 1)) * np.sin(t * chance.uniform(1.8, 3.1, (n, 1)))
            sweep = chance.normal(-0.04, 0.08, (n, 1)) * t + chance.normal(0, 0.04, (n, 1)) * np.sin(t * np.pi)
            drift = np.stack([sign * lift, sweep, -height * t], -1)
            jitter = lay(chance.normal(size=(n, 3)), g.n[root]) * chance.uniform(0, SPREAD, (n, 1))
            hairs = (g.p[root] + jitter)[:, None] + high * drift
            held = self.in_views(hairs)
            flip = [sign * np.sign(side.cam["at"][0]), 1, 1]
            support = np.minimum(front.read(front.cover, front.at(held["front"])[0]),
                                 side.read(side.cover, side.at(held["side"] * flip)[0]))
            end = support < np.sqrt(chance.random((n, 1)))
            stop = np.where(end.any(1), end.argmax(1) - 1, steps - 1)
            keep = stop >= 3
            out.append(cut(hairs[keep], stop[keep]))
        return np.concatenate(out)

    def loose(self, hairs, many):
        """Single fine hairs that have come out of place: they leave the others and bend away, as on every real head."""
        g, c = self.ground, self.chance
        some = hairs[c.choice(len(hairs), many)]
        k = some.shape[1]
        j = c.integers(1, max(2, int(k * 0.6)), many)
        row = np.arange(many)
        root, along = some[row, j], some[row, j + 1] - some[row, j - 1]
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        up = g.n[g.tree.query(root, workers=-1)[1]]
        side = np.cross(up, along)
        go = along + up * c.uniform(0.05, 0.75, (many, 1)) + side * c.normal(size=(many, 1)) * 0.35
        bend = along * c.uniform(0, 0.5, (many, 1)) - up * c.uniform(0.1, 0.7, (many, 1)) + side * c.normal(size=(many, 1)) * 0.45
        long = np.clip(c.gamma(2.0, 0.7, many), 0.3, 4.0)[:, None, None]
        t = np.linspace(0, 1, 12)[None, :, None]
        return root[:, None] + long * (go[:, None] * t + bend[:, None] * t ** 2)


def g_turn(v, n, angle):
    return v * np.cos(angle)[..., None] + np.cross(n, v) * np.sin(angle)[..., None]


def gather(hairs, chance, hold=0.35, size=LOCK):
    """Hairs that lie side by side cling together in locks, more and more towards their tips."""
    mid = hairs[:, hairs.shape[1] // 2]
    lead = chance.choice(len(hairs), max(20, int(len(hairs) / 24)), replace=False)
    _, lock = cKDTree(mid[lead]).query(mid)
    t = np.linspace(0, 1, hairs.shape[1])[None, :, None]
    pull = np.reshape(hold, (-1, 1, 1)) * (0.4 + 1.2 * chance.random(len(lead)))[lock][:, None, None] * np.sin(np.pi * np.clip(t, 0, 0.75) / 1.5)
    return hairs + (hairs[lead][lock] - hairs) * np.clip(pull, 0, 0.9) * (np.linalg.norm(hairs[lead][lock] - hairs, axis=-1, keepdims=True) < 3 * size), lock


def wound(knot, chance, many, deep=0.05, steps=26, lean=0.0):
    """The knot: hairs wound round its axis in coils, each a little to the side of the last. deep: how far under the surface they lie, as a share of its size. lean: radians that the coils are tipped, so that some run over the ends of the axis"""
    a = knot.axis
    e1 = np.cross(a, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2, coils = np.cross(a, e1), 4
    up = np.sin(chance.uniform(-1.45, 1.45, many))                                           # evenly over the ball, along the axis from -1 to 1
    start, arc = chance.uniform(0, 2 * np.pi, many), chance.uniform(1.2, 3.2, many)
    turn = start[:, None] + arc[:, None] * np.linspace(0, 1, steps)[None]
    h = np.clip(up[:, None] * 0.97 + 0.13 * np.sin(turn + 2.2 * up[:, None]) + chance.normal(size=many)[:, None] * 0.05 * np.sin(turn * 1.7), -0.985, 0.985)      # coils do not lie straight
    ridge = 0.99 + 0.015 * np.cos((h + 1) / 2 * coils * 2 * np.pi - np.pi)                     # each bulges a little
    low = 1 - deep * np.abs(chance.normal(size=many))[:, None]
    r = np.sqrt(1 - h ** 2) * ridge * low
    ball = np.stack([h * low, r * np.cos(turn), r * np.sin(turn)], -1)
    c, s = np.cos(lean), np.sin(lean)
    ball = ball @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    r = ball @ np.stack([a * knot.high, e1 * knot.wide, e2 * knot.wide])
    p = knot.mid + r * knot.swollen(r)[..., None]
    return p, ((h[:, steps // 2] + 1) * 12).astype(int)


def escaping(knot, chance, many):
    """Loose ends leave the coiled surface along a tangent, sometimes curling back into the knot."""
    points = wound(knot, chance, many, 0.0, 12)[0]
    root = points[:, :1]
    along = solid.unit(points[:, 1:2] - root)
    outward = solid.unit(root - knot.mid)
    aside = np.cross(along, outward)
    length = np.clip(chance.gamma(2, 0.85, (many, 1, 1)), 0.5, min(4., knot.wide))
    t = np.linspace(0, 1, 12)[None, :, None]
    lift = chance.uniform(0.1, 0.7, (many, 1, 1)) * t - chance.uniform(0, 0.8, (many, 1, 1)) * t ** 2
    drift = chance.normal(0, 0.3, (many, 1, 1)) * t ** 2
    return root - 0.05 * outward + length * (along * t + outward * lift + aside * drift)


def density(comb, points, held, width, name, mirrored=False):
    """Where hairs lie in a photo, held as in_views() gives them: for many small pieces of them, which hair, which cell of a net over the picture, and what share of the cell the piece hides; and how far from the root it lies."""
    v, (n, k, _) = comb.views[name], points.shape
    place = held[name] * ([-1, 1, 1] if mirrored else [1, 1, 1])
    xy, z = v.at(place.reshape(-1, 3))
    seen = (z < v.read(v.far, xy, 1e5) + 0.1).reshape(n, k)
    xy = (xy / (CELL * v.near)).astype(np.float32).reshape(n, k, 2)
    piece = np.diff(xy, axis=1)
    run = np.linalg.norm(np.diff(points, axis=1), axis=-1).cumsum(1)
    parts = max(1, int(np.ceil(np.percentile(np.linalg.norm(piece, axis=-1), 95))))
    size = [int(np.ceil(s / (CELL * v.near))) for s in v.cam["size"]]
    which, cell, hides, far = [], [], [], []
    share = np.linalg.norm(piece, axis=-1) * (np.broadcast_to(width, n)[:, None] / CELL) / parts * (seen[:, 1:] & seen[:, :-1])
    for i in range(parts):
        at = np.floor(xy[:, :-1] + piece * ((i + 0.5) / parts)).astype(np.int32)
        ok = (share > 0) & (at >= 0).all(-1) & (at[..., 0] < size[0]) & (at[..., 1] < size[1])
        which.append(np.nonzero(ok)[0].astype(np.int32))
        cell.append(at[..., 1][ok] * size[0] + at[..., 0][ok])
        hides.append(share[ok].astype(np.float32))
        far.append(run[ok].astype(np.float32))
    return *(np.concatenate(a) for a in (which, cell, hides, far)), size


def layers(cell, hides, size):
    """How many hairs lie over each other in every cell, on average."""
    return gaussian_filter(np.bincount(cell, hides, size[0] * size[1]).reshape(size[1], size[0]), 1.0)


def netted(picture, v, size, back=False):
    """A picture on the net, or back: something on the net as a picture."""
    c = CELL * v.near
    turn = np.float32([[c, 0, c / 2 - 0.5], [0, c, c / 2 - 0.5]]) if not back else np.float32([[1 / c, 0, 0.5 / c - 0.5], [0, 1 / c, 0.5 / c - 0.5]])
    if not back:
        picture = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), c / 2.5)
    return cv2.warpAffine(picture.astype(np.float32), turn, tuple(size) if not back else v.far.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def asked(v, cover, size):
    """Layers of randomly placed hair needed for the strand share of the photo."""
    if not GRAFT:
        cover = cover * step(cover, *FLAT)
    return -np.log1p(-np.clip(gaussian_filter(netted(cover, v, size), 1.0), 0, MOST))


def chosen(comb, root):
    """How often every one of these roots has to bear a hair, so that hair stands as thick in every photo as it does there."""
    kind = comb.kind
    points = comb.hairs(root, np.random.default_rng(5))[0]
    held = comb.in_views(points)
    many, wide = np.full(len(root), MANY[kind] / len(root)), comb.diameter * comb.fine(root)
    beside = cKDTree(comb.ground.p[root]).query(comb.ground.p[root], 12, workers=-1)[1]
    views = []
    for name, v in comb.views.items():
        for mirrored in (False, True) if name == "side" else (False,):
            which, cell, hides, far, size = density(comb, points, held, wide, name, mirrored)
            say = hides * np.exp(-far / ANSWERS)                                              # a hair answers for what its root's surroundings lack: farther along others are asked
            if comb.ground.knot and name == "side":                                           # a knot has its own hairs
                say = say * (netted(comb.ground.knot.shown, v, size).ravel()[cell] < 0.5)
            views.append((which, cell, hides, say, asked(v, comb.rest[name], size), size, 0.5 if mirrored else 1.0))
    for _ in range(ROUNDS):
        total, sure = np.zeros(len(root)), np.full(len(root), 1e-6)
        for which, cell, hides, say, want, size, share in views:
            have = layers(cell, hides * many[which], size)
            lack = np.log((want + 0.02) / (have + 0.02))
            lack[(want > 0.95 * -np.log(1 - MOST)) & (lack < 0)] = 0                          # more than enough does no harm
            total += share * np.bincount(which, say * lack.ravel()[cell], len(root))
            sure += share * np.bincount(which, say, len(root))
        many = np.clip(many * np.exp(0.8 * total / sure), 0, 12)
        many = 0.5 * many + 0.5 * many[beside].mean(1)                                        # neighbours share the work: no tufts beside bare spots
    if many.sum() > LIMIT[kind]:
        print(f"{comb.home.name}: {many.sum():.0f} hairs would be needed, {LIMIT[kind]} grow")
        many *= LIMIT[kind] / many.sum()
    return np.repeat(root, (many + np.random.default_rng(6).random(len(root))).astype(int))


def grown(comb, root):
    """All hairs of this person from these roots: [(points, how thick, colour)]. The same chance every time, so that only the coat makes a difference."""
    g, kind = comb.ground, comb.kind
    chance = np.random.default_rng(11)
    normal = lambda n: chance.normal(size=n)
    # Keep the old random sequence for legacy meshes. Centre measured fibres on the requested diameter.
    spread = (0.75, 1.25) if comb.traits.diameter_um is not None else (0.75, 1.2)
    wide = lambda n: comb.diameter * chance.uniform(*spread, n)
    dark = g.tone
    shade = lambda lock: dark * np.exp(0.25 * normal(lock.max() + 1)[lock] + 0.35 * normal(len(lock)))[:, None]
    hairs, lock = comb.hairs(root, chance)
    thick = np.flatnonzero((g.cover > 0.97) & (g.edge > 0.8))
    under = comb.lower(chance.choice(thick, min(5000, len(thick)), replace=False), chance)
    fly = comb.loose(hairs, round(260 * comb.traits.drift))
    bundles = [(hairs, wide(len(hairs)) * comb.fine(root), shade(lock)), (under, UNDER, np.tile(dark * 0.7, (len(under), 1))), (fly, 0.7 * wide(len(fly)), np.tile(dark, (len(fly), 1)))]
    if GRAFT:
        # Also check the heavy undercoat. One of those strands can close a parting by itself.
        thin = np.random.default_rng(23)
        bundles[:2] = [comb.feather(bundle, thin) for bundle in bundles[:2]]
        fringe = np.random.default_rng(37)
        points, width, colours = bundles[2]
        sides = comb.temples(fringe, points.shape[1])
        tint = dark * np.exp(fringe.normal(0, 0.35, (len(sides), 1)))
        fine = comb.diameter * FIRST * fringe.uniform(*spread, len(sides))
        bundles[2] = np.concatenate([points, sides]), np.r_[width, fine], np.concatenate([colours, tint])
    if g.knot:
        (coils, lock), (over, more) = wound(g.knot, chance, 8500), wound(g.knot, chance, 4500, lean=0.75)
        coils, lock = np.concatenate([over, coils]), np.concatenate([more, lock])
        core = np.concatenate([wound(g.knot, chance, 1500, 0.0, 20, lean)[0] for lean in (0.0, 1.57)])
        away = escaping(g.knot, chance, round(320 * comb.traits.drift))
        bundles += [(coils, wide(len(coils)), shade(lock)), (g.knot.mid + (core - g.knot.mid) * 0.93, 0.22, np.tile(dark * 0.7, (len(core), 1))), (away, 0.85 * wide(len(away)), np.tile(dark, (len(away), 1)))]
    return bundles


def finish(bundles, traits, ears, *, tubes):
    """Colour the chosen groom once. Scalp and knot each have ordinary hair, backing and flyaways."""
    visible = [i for i in range(len(bundles)) if i % 3 != 1]
    fibres = pigment.shade([bundles[i] for i in visible], traits, ears)
    result = list(bundles)
    for i, (points, width, shade) in zip(visible, fibres):
        # Fitting and preview use projected widths. Only the exporter needs circumdiameters.
        if tubes and traits.diameter_um is not None:
            width = width / strands.PROJECTED
        result[i] = points, width, shade
    return result


def drawn(comb, bundles):
    """{photo: the person with this hair as one shape, 0 and 1}: a place belongs to it where hairs hide more than half. A few single ones make no outline."""
    out, lie = {}, [(points, comb.in_views(points), width) for points, width, _ in bundles]
    for name, v in comb.views.items():
        total = 0
        for points, held, width in lie:
            _, cell, hides, _, size = density(comb, points, held, width, name)
            total = total + layers(cell, hides, size)
        hidden = netted(1 - np.exp(-total), v, size, back=True)
        out[name] = cv2.morphologyEx(((hidden > 0.5) | (v.far < 1e4)).astype(np.uint8), cv2.MORPH_OPEN, round_(FINE, v.near))
    return out


def apart(comb, ours):
    """{photo: (cm2 of its hair that ours lacks, cm2 that ours has too much, cm to which 95 of 100 places of the outline agree)}, where the photo's outline is hair"""
    out = {}
    for name, v in comb.views.items():
        want, have = outline(v), ours[name]
        rim = cv2.morphologyEx(want, cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
        rim &= (cv2.dilate((v.hair & (v.cover > 0.5)).astype(np.uint8), np.ones((9, 9))) > 0) & (cv2.erode(np.ones_like(want), np.ones((9, 9)), borderValue=0) > 0)
        near_hair = cv2.dilate(rim.astype(np.uint8), round_(1.5, v.near)) > 0
        out[name] = ((want > have) & near_hair).sum() / v.near ** 2, ((have > want) & near_hair).sum() / v.near ** 2, np.percentile(np.abs(beyond(have, v.near)[rim]), 95) if rim.any() else 0.0
    return out


def missing(view, have):
    """The displacement to the observed edge, only on dense hair clear of the head."""
    want = outline(view)
    rim = cv2.morphologyEx(have, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    distance, nearest = distance_transform_edt(want, return_indices=True)
    rim &= view.hair & (view.cover > 0.95) & (view.far > 1e4)
    rim &= (distance > SOFT * view.near) & (distance < 1.5 * view.near)
    if not rim.any():
        return None
    # Carry the measured offset a short distance into the lock. A single row of
    # displaced samples makes a row of peaks, especially at a curved outline.
    # nearest points at the first background pixel. Stop on the last hair pixel.
    offset = (nearest[::-1] - np.indices(want.shape)[::-1]) * (1 - 1 / np.maximum(distance, 1))
    blur = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 0.5 * view.near)
    seen = blur(rim)
    weight = step(seen, 0.001, 0.02) / np.maximum(seen, 0.02)
    return [blur(d * rim) * weight for d in offset]


def fuller(comb, bundles, ours):
    """Bend the outer loose fibres into dense gaps, keeping roots fixed and checking both views."""
    points, width, colour = bundles[0]
    held = comb.in_views(points)
    change = np.zeros_like(points)
    for name, v in comb.views.items():
        offset = missing(v, ours[name])
        if offset is None:
            continue
        xy, z = v.at(held[name])
        move = np.stack([v.read(channel, xy) for channel in offset], -1)
        active = np.linalg.norm(move, axis=-1).max(1) > 0.01 * v.near
        if not active.any():
            continue
        delta = (move[active] @ clay.axes(v.cam)[:2]) * z[active, ..., None] / v.cam["zoom"]
        delta = gaussian_filter1d(delta, 0.75, axis=1) * step(np.arange(points.shape[1]), 0, 4)[None, :, None]
        share = np.ones(len(delta))
        for key, other in comb.views.items():
            p = held[key][active]
            before, depth = other.at(p)
            after, _ = other.at(p + change[active] + delta)
            outside = lambda q: np.maximum(0, other.read(comb.ground.outside[key], q))
            excess = (outside(after) - outside(before)).max(1)
            share = np.minimum(share, step(excess, 0.2, 0.05) if key == name else step(excess, 0.04, 0))
            visible = (other.read(other.clear, after) > 0.5) & (depth < other.read(other.far, after, 1e5) + 0.1)
            crossed = (other.read(other.cover, before) > 0.8) & (other.read(other.cover, after) < 0.65)
            share[(visible & crossed).any(1)] = 0
        change[active] += delta * share[:, None, None]
    return [(points + change, width, colour), *bundles[1:]]


def main(who):
    home = ROOT / f"characters/{who}"
    comb = Comb(home)
    g, kind = comb.ground, comb.kind
    pool, best = comb.roots(POOL[kind]), None
    for turn in range(MEND + 1):                                                              # as long as the grown hair and the photo's have not the same outline
        if turn in CHOOSE:                                                                    # which hairs are needed depends on how high they lie
            root = chosen(comb, pool)
        bundles = grown(comb, root)
        ours = drawn(comb, bundles)
        gaps = apart(comb, ours)
        worst = max(gap for _, _, gap in gaps.values())
        print(f"{who} hair, turn {turn}: {len(root)} hairs; " + "; ".join(f"{name} lacks {less:.1f} cm2, has {more:.1f} too much, outline within {gap:.2f} cm" for name, (less, more, gap) in gaps.items()), flush=True)
        if best is None or worst < best[0]:
            if best is None or worst < 0.97 * best[0]:
                last = turn
            # Pose transfer uses this turn's knot. Later mends replace its plane
            # and swell arrays, along with the ground's two coat arrays.
            best = worst, bundles, ours, gaps, copy(g.knot), g.high, g.coat
        if worst < ALIKE or turn == MEND or turn > max(last, *CHOOSE) + 1:                    # near enough, or it comes no nearer
            break
        g.mend(ours)
    worst, bundles, ours, gaps, g.knot, g.high, g.coat = best
    if kind == "loose" and worst > ALIKE:
        candidate = fuller(comb, bundles, ours)
        trial = apart(comb, drawn(comb, candidate))
        error = lambda report: sum(missing + extra for missing, extra, _ in report.values())
        # Improve the combined silhouette without losing more than a pixel in either photo.
        if error(trial) < error(gaps) and all(trial[v][2] <= gaps[v][2] + 1 / comb.views[v].near for v in trial):
            worst, bundles = max(gap for _, _, gap in trial.values()), candidate
            print(f"{who} loose hair: total outline error {error(gaps):.1f} to {error(trial):.1f} cm2", flush=True)
    bundles = finish(bundles, comb.traits, g.ears, tubes=True)
    if not GRAFT:
        lines, wide = comb.traced
        bundles.append((lines, wide, np.tile(g.tone, (len(lines), 1))))
        print(f"{who} hair: {len(lines)} single hairs traced from the photos")
    bundles = [(cut(p, np.full(len(p), p.shape[1] - 1), min(p.shape[1], DRAWN[kind])), w, c) for p, w, c in bundles]
    if GRAFT and groups.ENABLED:
        bundles = nape.thin(comb, bundles)
        bundles = groups.separate(comb, bundles)
    bundles, exported, many, mobile = export(comb, bundles)
    print(f"{who}: {kind} hair, {exported} hairs, {many} triangles, {mobile} hairs go with the neck; outline within {worst:.2f} cm of the photos'")
    return comb, bundles


def export(comb, bundles):
    """Repair the selected groom, split out the moving nape and check precisely what gets written."""
    g, home = comb.ground, comb.home
    stand, folder = wear.stand(home / "shape"), home / "hair"
    folder.mkdir(exist_ok=True)
    with repair.Repair(g.solid, stand, comb.in_views, MOVED) if repair.available() else nullcontext() as guard:
        if guard is None:
            print("Reference groom only. Centreline checks are active. Rebuild with native packed clearance for delivery.", flush=True)
            bundles = comb.outside(bundles)
        else:
            counts = [len(p) for p, _, _ in bundles]
            bundles = [guard.repair(bundle) for bundle in bundles]
            kept = [len(p) for p, _, _ in bundles]
            print(f"Clearance by bundle, before {counts}, after {kept}", flush=True)
            if not sum(kept):
                raise SystemExit("no strands passed clearance")

        def write(name, some, views):
            path = folder / f"{name}.glb"
            if guard is not None:
                return guard.write(path, some, views)
            return strands.write(path, some, stand.there)

        still, nape = [], {v: [] for v in g.solid}
        exported = 0
        for points, width, colour in bundles:
            held = comb.in_views(points)
            # Leave out strands which would tear under neck movement.
            limit = TORN * np.linalg.norm(np.diff(points, axis=1), axis=-1) + 0.1
            whole = np.all([(np.linalg.norm(np.diff(h, axis=1), axis=-1) < limit).all(1) for h in held.values()], 0)
            moves = repair.moving(points, held, MOVED)
            fixed, mobile = whole & ~moves, whole & moves
            width = np.broadcast_to(width, len(points))
            still.append((points[fixed], width[fixed], colour[fixed]))
            for v in nape:
                nape[v].append(((held[v] if v else points)[mobile], width[mobile], colour[mobile]))
            exported += int(whole.sum())
        for v, mesh in g.solid.items():
            for points, _, _ in still + nape[v]:
                mesh.clear(points, f"{home.name}'s hair")
        if not GRAFT:
            write("Wisps", still[-1:], tuple(g.solid))
            still = still[:-1]
        many = write("Hair", still, tuple(g.solid)) + write("Nape", nape[""], ("",))
        for v in comb.views:
            write(f"Nape_{v}", nape[v], (v,))
    grain.write(folder, comb.views, stand, {v: still + nape[v] for v in comb.views})
    return bundles, exported, many, sum(len(b[0]) for b in nape[""])


if __name__ == "__main__":
    main(*sys.argv[1:])
