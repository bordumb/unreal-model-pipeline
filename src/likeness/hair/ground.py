"""What the photos say about a person's hair: where on the head it grows, how high it lies above the skin, and whether it is tied into a knot.

Hair combed over the skull is a coat: a thickness for every spot of the scalp, such that the outline of head and coat is the photo's in every view.
What stands out of that outline between two notches is a knot: hair wound round an axis that points away from the head. A photo shows its width and height, its depth is taken to be its width.
All places in cm where the cameras are (shape/worn.npy). In the photos the neck was held in another way than the character holds it, so every spot has a place in each of them as well.
"""
import itertools, json, pathlib

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu
from scipy.spatial import cKDTree

from likeness.hair.solid import Solid
from likeness.light import match, skin
from likeness.photos import areas
from likeness.photos.matte import matte
from likeness.photos.page import photos
from likeness.shape import clay, heads

MANY, COARSE = 60000, 5000                     # spots on the scalp; as many of them carry the coat's thickness
LOWEST = 158.0                                 # cm on the average head: the nape's hair ends above this
FINE, HOLE, SOFT = 0.25, 0.3, 0.15             # cm: a wisp thinner than twice the first is no part of the outline; a hole in the hair is no wider than twice the second; loose hairs fill the last bit of the outline, so the coat ends before it
THIN = 0.12                                    # cm: the coat is no thinner than this where hair is thick, and this far from the hairline it begins
RIM, ROUND = 0.22, 8.0                         # cosine: a spot seen at a lower angle makes the outline; cm: how round a head is there, so that such a spot lies a little inside
LIFT = 1.8                                     # cm that the coat may rise for every cm from the hairline: combed back hair stands up at once
STIFF, TAUT, FIRM = 14.0, 0.02, 12.0           # what it costs to bend and to slope the coat, and to miss the outline
NOTCH, LEG = 32.0, 0.7                         # degrees that the outline turns inwards at a notch, measured over so many cm to either side
SOME, LOW = 0.08, 0.02                         # hair that hides less than this share is none; cm: so high above the skin lies a single hair
ISLE, SHARE = 0.4, 0.1                         # cm between spots that belong to one patch of hair; a patch smaller than this share of all of it is no hair of the head
SKIN = 0.35                                    # what skin gives back, about, whoever's it is: hair is measured against it
EDGE = 0.08                                    # cm
DARK = 0.01                                    # light: a wall darker than this can't be told from dark hair
KNOT, FLAT, BEHIND = (1.0, 7.0), 0.55, 0.45    # cm: how large half a knot may be; how flat; how far it reaches behind the line between its two notches, as a share of that line
WAYS = 72                                      # directions in which a knot's outline is measured
DRAWN = 0.33                                   # tied hair runs towards its knot, all over the head: 1 if all of it does, 0 if it lies anyhow. A tuft of loose hair draws none
FREE = 0.5                                     # the share of a knot that stands clear of the head's own skin at the least


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lay(v, n):
    """The directions v laid flat on surfaces with the normals n."""
    v = v - (v * n).sum(-1, keepdims=True) * n
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def round_(cm, near):
    r = int(cm * near)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def filled(area, near, dark):
    """The areas with the holes in the hair closed. dark: the wall is, so that dark hair before it looks full of holes that are open to the outside too."""
    whole = (area == areas.HAIR).astype(np.uint8)
    if dark:
        whole = cv2.morphologyEx(cv2.copyMakeBorder(whole, *[99] * 4, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, round_(HOLE, near))[99:-99, 99:-99]
    many, names, size, _ = cv2.connectedComponentsWithStats(((area == areas.WALL) & (whole == 0)).astype(np.uint8))
    open_ = names == size[1:, cv2.CC_STAT_AREA].argmax() + 1
    return np.where((area == areas.WALL) & ~open_, areas.HAIR, area).astype(np.uint8)


def outline(v):
    """The person as one shape without loose hairs, 0 and 1."""
    return cv2.morphologyEx((v.area != areas.WALL).astype(np.uint8), cv2.MORPH_OPEN, round_(FINE, v.near))


def beyond(person, near):
    """cm that each pixel lies outside a shape; less than 0 inside."""
    return (distance_transform_edt(person == 0) - distance_transform_edt(person > 0)) / near


class Photo:
    """One photo, asked at places in space: is there hair, which way does it run, what colour is it. points: head and body as the person held them then."""

    def __init__(self, name, im, area, cam, points, faces, places=None):
        self.name, self.cam, self.points, self.colour = name, cam, points, im
        _, _, far = clay.raster(cam, points, faces)
        self.far = np.where(np.isfinite(far), far, 1e5)
        self.near = cam["zoom"] / np.median(self.far[self.far < 1e4])                          # pixels per cm
        self.area = filled(area, self.near, np.median(im[area == areas.WALL]) < DARK)
        self.hair = self.area == areas.HAIR
        self.cover, self.bare = matte(im, self.area, self.near, places)                       # how much hair hides, and the skin without it
        edge = [areas.patch(self.area.shape, places[e]["at"]) for e in ("ear_l", "ear_r") if places and e in places] + [self.area == areas.WALL]
        self.clear = np.prod([distance_transform_edt(~one) > EDGE * self.near for one in edge], 0)          # 0 at the outline of head and ears: the line there is no hair
        some = cv2.GaussianBlur(self.cover, (0, 0), 0.1 * self.near)
        self.empty = distance_transform_edt((self.area == areas.SKIN) & (some < 0.05)) / self.near          # cm into skin without any hair
        ink = np.log(im.mean(-1) + 0.004)
        ink = gaussian_filter(ink, 0.04 * self.near) - gaussian_filter(ink, 0.25 * self.near)
        gy, gx = np.gradient(ink)
        xx, yy, xy = (gaussian_filter(v * np.clip(some / 0.15, 0, 1), 0.13 * self.near) for v in (gx * gx, gy * gy, gx * gy))
        turn = np.exp(1j * (np.arctan2(2 * xy, xx - yy) + np.pi))                             # hair runs across the steepest change
        self.grain = turn * np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-9)            # twice its angle, times how clear it is

    def at(self, p):
        return clay.seen(self.cam, p)

    def read(self, sheet, xy, off=0.0):
        return map_coordinates(np.asarray(sheet, float), [xy[..., 1], xy[..., 0]], order=1, mode="constant", cval=off)

    def front(self, p, n):
        """Cosine between the surface and the way to the camera."""
        way = np.asarray(self.cam["at"]) - p
        return (n * way).sum(-1) / np.linalg.norm(way, axis=-1)

    def sees(self, p, n, room=0.4):
        """How squarely; 0 where something of the head is in front. room: cm that a spot may lie behind the head's skin."""
        xy, z = self.at(p)
        return np.clip((self.front(p, n) - 0.08) / 0.6, 0, 1) * (self.read(self.far, xy, 1e5) > z - room)

    def along(self, p, n, flow):
        """The flow turned to the photo's grain, still flat on the surface; and how clear the grain is."""
        xy, _ = self.at(p)
        base = np.stack([flow, np.cross(n, flow)], 1)                                         # two directions on the surface, and what they do in the picture
        J = np.stack([(self.at(p + 0.05 * base[:, i])[0] - xy) / 0.05 for i in (0, 1)], -1)
        turn = self.read(self.grain.real, xy) + 1j * self.read(self.grain.imag, xy)
        line = np.exp(0.5j * np.angle(turn))
        line = np.stack([line.real, line.imag], -1)
        line *= np.sign((line * J[:, :, 0]).sum(1, keepdims=True) + 1e-12)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        ok = np.abs(det) > 0.25 * self.near ** 2                                              # not where the camera looks along the surface
        det = np.where(ok, det, 1)
        a, b = (line[:, 0] * J[:, 1, 1] - line[:, 1] * J[:, 0, 1]) / det, (line[:, 1] * J[:, 0, 0] - line[:, 0] * J[:, 1, 0]) / det
        new = a[:, None] * base[:, 0] + b[:, None] * base[:, 1]
        return new / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9), np.abs(turn) * ok


def scatter(p, faces, many, chance):
    """Spots strewn evenly over triangles: which triangle, where in it, and the area of it all."""
    a, b, c = (p[faces[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return faces[chance.choice(len(faces), many, p=area / area.sum())], chance.dirichlet([1, 1, 1], many)[..., None], area.sum()


def spots(p, faces, f, w):
    """Places and normals of such spots on a skin with these points."""
    n = (clay.normals(p, faces)[f] * w).sum(1) * clay.facing(p, faces)
    return (p[f] * w).sum(1), n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def laplace(p, k=10):
    """How each spot differs from the mean of its neighbours, evenly in both directions."""
    far, i = cKDTree(p).query(p, k + 1, workers=-1)
    n, w = len(p), 1 / np.maximum(far[:, 1:], 1e-3) ** 2
    m = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), i[:, 1:].ravel())), (n, n))
    m = (m + m.T) / 2
    return (sp.diags(np.asarray(m.sum(1)).ravel()) - m).tocsc()


def extended(matrix, sure, said):
    """Harmonic continuation across the parts no camera sees. Tiny unseen weights
    need diagonal scaling or the visible samples dominate the stopping criterion."""
    field, status = cg(matrix, sure * said, x0=said, rtol=1e-7, maxiter=3000,
                       M=sp.diags(1 / matrix.diagonal()))
    if status or not np.isfinite(field).all():
        raise RuntimeError(f"Scalp coverage solve failed ({status})")
    return np.clip(field, 0, 1)


def solid(points, ear, scalp):
    """Head, both eyes and the available body. Only hair-bearing skin permits an outward root."""
    shape = heads.whole()
    parts = [shape.faces[shape.kinds == kind] for kind in (heads.SKIN, *heads.EYES)]
    body = shape.faces[shape.kinds == heads.BODY]
    if len(body) and body.min() < len(points):
        parts.append(body)
    if any(not len(f) or f.max() >= len(points) for f in parts):
        raise ValueError("incomplete head, eye or body surfaces")
    way = np.concatenate([np.full(len(f), clay.facing(points, f)) for f in parts])
    faces = np.concatenate(parts)
    other = np.zeros(len(faces) - len(parts[0]), bool)
    return Solid(points[faces], way, np.r_[ear, other], np.r_[scalp & ~ear, other])


def root_faces(shape):
    """Ear obstacles and allowable root faces, indexed on the common skin topology."""
    uv, mid = shape.uv.mean(1), heads.basis()[0][shape.faces].mean(1)
    side = np.minimum(uv[:, 0], 1 - uv[:, 0])                                             # places on Epic's picture map, the same for everybody
    ear = ((side - 0.147) / 0.056) ** 2 + ((uv[:, 1] - 0.463) / 0.112) ** 2 < 1
    mouth = (side < 0.12) & (uv[:, 1] < 0.16) & (mid[:, 2] < 182)                          # the inside of it
    scalp = (mid[:, 2] > LOWEST) & ~ear & ~mouth & (mid[:, 1] < 13)
    return ear, scalp


class Ground:
    """The skin that hair grows on, as spots close together."""

    def __init__(self, head, views, body=None, seed=7):
        """head: worn.npy. body: the points of neck, shoulders and the rest, in the same place. views: {name: Photo}, not mirrored; the side photo stands in for the other side as well."""
        self.chance = np.random.default_rng(seed)
        self.views, shape = views, heads.Shape().only(heads.SKIN)
        uv = shape.uv.mean(1)
        ear, scalp = root_faces(shape)
        self.ear_faces = ear
        self.ears = [head[np.unique(shape.faces[ear & half])] for half in (uv[:, 0] < 0.5, uv[:, 0] >= 0.5)]
        f, w, self.area = scatter(head, shape.faces[scalp], MANY, self.chance)
        self.p, self.n = spots(head, shape.faces, f, w)
        self.solid = {"": solid(np.concatenate([head, body]) if body is not None else head, ear, scalp), **{name: solid(v.points, ear, scalp) for name, v in views.items()}}          # what hair must not go through: as the character holds its head, and as the person did in each photo
        self.held = {name: spots(v.points[:len(head)], shape.faces, f, w) for name, v in views.items()}       # the same spots in each photo
        self.tree, self.all = cKDTree(self.p), list(views.values())
        self.cover = self.covered()
        bare = self.cover < 0.5
        self.edge = np.where(bare, 0, cKDTree(self.p[bare]).query(self.p, workers=-1)[0])      # cm from the hairline
        self.knot = knot(views["side"]) if "side" in views else None
        self.coat = self.thick()
        self.tone = self.shade()

    def shade(self):
        """The hair's own colour: what the photos show deep inside it, less the light, which their skin tells."""
        found = []
        for v in self.views.values():
            deep = v.hair & (cv2.distanceTransform(v.hair.astype(np.uint8), cv2.DIST_L2, 5) > 0.5 * v.near)
            light = np.median(v.colour[(v.area == areas.SKIN) & (v.cover < 0.05)].mean(-1)) / SKIN
            tones = v.colour[deep] / light
            found.append(np.median(tones[tones.mean(-1) <= np.median(tones.mean(-1))], 0))     # the brighter half is gloss
        return np.maximum(np.mean(found, 0), 0.003)

    def covered(self):
        """How much hair covers each spot: what the photos show, carried on smoothly where none looks."""
        said, sure = np.zeros(MANY), np.zeros(MANY)
        for v in self.views.values():
            for flip, share in ((1, 1.0),) + (((-1, 0.15),) if v.name == "side" else ()):
                p, n = (self.held[v.name] if flip == 1 else self.twin(v.name))
                xy, _ = v.at(p)
                known = v.sees(p, n) ** 1.5 * share * (v.read(v.area == areas.WALL, xy, 1) < 0.01)
                said, sure = said + known * v.read(gaussian_filter(v.cover, 0.06 * v.near), xy), sure + known
        said /= np.maximum(sure, 1e-6)
        low = self.p[:, 2] < self.p[:, 2].min() + 1.0                                         # nobody's hair grows down there
        sure, said = np.where(low, 1, np.minimum(sure, 1) + 1e-6), np.where(low, 0, said)
        field = extended(sp.diags(sure) + 0.02 * laplace(self.p) / 200, sure, said)
        some = np.flatnonzero(field > SOME)                                                   # an island far from all other hair is a brow's edge or a mole
        pairs = cKDTree(self.p[some]).query_pairs(ISLE, output_type="ndarray")
        _, piece = connected_components(sp.coo_matrix((np.ones(len(pairs)), pairs.T), (len(some),) * 2), directed=False)
        field[some[np.bincount(piece)[piece] < SHARE * len(some)]] = 0
        return field

    def twin(self, name):
        """The spots as if the person's other half stood before that camera."""
        flip, (p, n) = np.array([-1.0, 1, 1]), self.held[name]
        far, i = self.tree.query(self.p * flip, 4, workers=-1)
        w = (1 / np.maximum(far, 1e-3) / (1 / np.maximum(far, 1e-3)).sum(1, keepdims=True))[..., None]
        return self.p * flip + ((p - self.p)[i] * w).sum(1), self.n * flip

    def thick(self):
        """The coat: as smooth as can be, with the photos' outline as far as a coat alone can tell. mend() then goes by the hair that was grown."""
        self.some = some = self.chance.choice(MANY, COARSE, replace=False)
        p, edge = self.p[some], self.edge[some]
        L = laplace(p, 8)
        L = L / L.diagonal().mean()
        self.stiff = STIFF * (L.T @ L) + TAUT * L
        self.free = np.minimum(0.02 + LIFT * np.maximum(edge - 0.1, 0), 1e3)                    # at the hairline it can only be thin
        far, i = cKDTree(p).query(self.p, 8, workers=-1)
        # Keep a single high control point from making a spike in the contour.
        # Taper to zero at the last neighbour so changing neighbours makes no step.
        weights = np.maximum(1 - (far / np.maximum(far[:, -1:], 1e-3)) ** 2, 0) ** 2
        self.fine = i, weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)
        self.outside, self.hairy = {}, {}
        for name, v in self.views.items():
            person = outline(v)
            rim = cv2.morphologyEx(person, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            y, x = distance_transform_edt(~rim, return_distances=False, return_indices=True)
            self.hairy[name] = (cv2.dilate(v.hair.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)[y, x]          # whether the outline nearest to a place is hair: an ear's says nothing about hair
            if self.knot and name == "side":
                person[self.knot.shown] = 0
            self.outside[name] = beyond(person, v.near)
        self.high = np.minimum(THIN * 2, self.free)
        for turn in range(12):
            self.fit(lambda v, xy, cos: v.read(self.outside[v.name], xy, 0) + ROUND * np.minimum(np.abs(cos), RIM) ** 2 / 2 + SOFT)
        return self.whole()

    def fit(self, off):
        """One step of the coat towards the photos' outline. off(photo, places in it, cosine) -> cm that the hair there reaches too far out"""
        some = self.some
        cover, edge, pull, want = self.cover[some], self.edge[some], np.full(COARSE, 1e-3), np.full(COARSE, 0.3) * 1e-3
        for name, v in self.views.items():
            p, n = (a[some] for a in self.held[name])
            now = p + n * self.high[:, None]
            xy, _ = v.at(now)
            cos = v.front(now, n)
            far = off(v, xy, cos)
            rim = (np.abs(cos) < RIM) & (cover > 0.5) & (np.abs(far) < 3) & (v.read(self.hairy[name], xy, 0) > 0.5)
            if self.knot and name == "side":
                rim &= v.read(self.knot.near, xy) < 0.5
            over = (v.read(self.outside[name], xy, 0) > 0) & (cover > 0.5) & ~rim
            w = FIRM * (rim * (1 - np.abs(cos) / RIM) + 0.3 * over)
            pull, want = pull + w, want + w * (self.high - np.where(rim, far, v.read(self.outside[name], xy, 0)))
        lines = edge < 0.35
        pull, want = pull + FIRM * lines, want + FIRM * lines * np.minimum(self.high, self.free)
        h = splu((sp.diags(pull) + self.stiff).tocsc()).solve(want)
        self.high = np.clip(h, np.minimum(THIN * step(edge, 0, 0.6), self.free), self.free)

    def whole(self):
        i, w = self.fine
        return np.maximum((self.high[i] * w).sum(1), LOW) * (self.cover > SOME)

    def mend(self, ours):
        """Thicker where the grown hair ends inside the photo's outline, thinner where it stands over. ours: {photo: the person with the grown hair, 0 and 1}"""
        ours = {name: person.copy() for name, person in ours.items()}
        if self.knot:
            self.knot.mend(self.views["side"], outline(self.views["side"]), ours["side"])
            ours["side"][self.knot.shown] = 0
        out = {name: beyond(person, self.views[name].near) for name, person in ours.items()}
        self.fit(lambda v, xy, cos: np.maximum(v.read(self.outside[v.name], xy, 0) - v.read(out[v.name], xy, 0), v.read(self.outside[v.name], xy, 0)))          # no thicker than the outline allows: what is lacking then are hairs, not height
        self.coat = self.whole()

    def near(self, q):
        """The skin below any place: the spot on it, its normal, and which of ours is closest."""
        _, i = self.tree.query(q, workers=-1)
        n = self.n[i]
        return q - ((q - self.p[i]) * n).sum(-1, keepdims=True) * n, n, i


def around(values, know, wide=2.0):
    """Values round a circle, evened out over so many steps; where nothing is known, from those beside."""
    values = np.where(know, values, 0)
    few, many = (gaussian_filter(values, w, mode="wrap") / np.maximum(gaussian_filter(know.astype(float), w, mode="wrap"), 1e-6) for w in (wide, 4 * wide))
    sure = np.clip(gaussian_filter(know.astype(float), wide, mode="wrap") / 0.3, 0, 1)
    return few * sure + many * (1 - sure)


class Knot:
    """Hair wound round an axis: a flat ball. mid: its middle; axis: away from the head; high: half its width along the axis; wide: half its width across."""

    def __init__(self, mid, axis, high, wide, shown, near):
        self.mid, self.axis, self.high, self.wide, self.shown, self.near = mid, axis, high, wide, shown, near
        self.swell, self.plane = np.ones(WAYS), None                                          # no knot is quite a ball: so many times farther out it reaches in each direction of the side photo

    def swollen(self, r):
        """How many times farther from the middle the knot's surface lies in the direction r than a ball's would."""
        if self.plane is None:
            return np.ones(r.shape[:-1])
        x, y = r @ self.plane[0], r @ self.plane[1]
        flat = np.hypot(x, y) / np.maximum(np.linalg.norm(r, axis=-1), 1e-9)                   # what points at the camera makes no outline
        turn = (np.arctan2(y, x) / (2 * np.pi) % 1) * WAYS
        i = turn.astype(int) % WAYS
        f = turn - np.floor(turn)
        return 1 + (self.swell[i] * (1 - f) + self.swell[(i + 1) % WAYS] * f - 1) * flat

    def mend(self, v, want, have):
        """Lets it grow or shrink in every direction until its outline is the photo's. want, have: the person there and with the grown hair, 0 and 1"""
        self.plane = clay.axes(v.cam)[:2]
        (x, y), _ = v.at(self.mid)
        r = np.arange(0, 1.7 * max(self.high, self.wide) * v.near, 0.5)
        turn = np.arange(WAYS) * 2 * np.pi / WAYS
        at = np.stack([x + np.cos(turn)[:, None] * r, y + np.sin(turn)[:, None] * r], -1)
        ends = []
        for person in (want, have):
            wall = v.read(person, at, 0) < 0.5
            ends.append(np.where(wall.any(1), r[np.argmax(wall, 1)], np.nan))
        if (self.swell == 1).all():                                                           # first what a ball lacks, straight from the photo; then the little that hairs make of it
            a = np.cos(turn) * (self.axis @ self.plane[0]) + np.sin(turn) * (self.axis @ self.plane[1])
            ends[1] = v.near / np.sqrt((a / self.high) ** 2 + (1 - a ** 2) / self.wide ** 2)
        ratio = np.clip(ends[0] / np.maximum(ends[1], 1), 0.6, 1.6)
        know = np.isfinite(ratio)
        if know.sum() < 4:
            return
        self.swell = np.clip(self.swell * np.exp(0.8 * around(np.log(ratio), know)), 0.5, 1.8)

    def deep(self, p):
        """1 on its surface, less inside."""
        r = p - self.mid
        r = r / self.swollen(r)[..., None]
        a = r @ self.axis
        return np.sqrt((a / self.high) ** 2 + (np.maximum((r ** 2).sum(-1) - a ** 2, 0)) / self.wide ** 2)


def drawn(v, x, y, size):
    """How far the hair outside a knot runs towards it, from -1 (across) to 1."""
    down, right = np.mgrid[:v.hair.shape[0], :v.hair.shape[1]]
    m = v.hair & (np.hypot(right - x, down - y) > 1.15 * size)
    to = np.exp(2j * np.arctan2(y - down[m], x - right[m]))
    return (v.grain[m] * np.conj(to)).real.sum() / max(np.abs(v.grain[m]).sum(), 1e-9)


def knot(v):
    """Looks along the outline of the hair for a piece between two notches (or a notch and the bare neck) that is part of an ellipse. -> Knot or None"""
    person = outline(v)
    line = max(cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    inside = person.shape
    whole = (line[:, 0] > 2) & (line[:, 1] > 2) & (line[:, 0] < inside[1] - 3) & (line[:, 1] < inside[0] - 3)
    near_hair = v.read(cv2.dilate(v.hair.astype(np.uint8), np.ones((9, 9))), line) > 0.5
    start = np.flatnonzero(~(near_hair & whole))[0]                                          # begin where there is no hair, so that the hair's outline is in one piece
    line, hairy = np.roll(line, -start, 0), np.roll(near_hair & whole, -start)
    smooth = np.stack([gaussian_filter(line[:, i], 0.12 * v.near, mode="wrap") for i in (0, 1)], 1)
    leg = int(LEG * v.near)
    a, b = smooth - np.roll(smooth, leg, 0), np.roll(smooth, -leg, 0) - smooth
    turn = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    turn *= np.sign(np.median(turn[hairy]))                                                  # outwards is plus
    marks = [i for i in np.flatnonzero((turn < -NOTCH) & hairy) if turn[i] == turn[max(0, i - leg):i + leg].min()]
    ends = np.flatnonzero(np.diff(np.r_[0, hairy.astype(int), 0]))
    cuts = sorted({*marks, *ends.tolist()})
    best = None
    for i, j in itertools.combinations(cuts, 2):                                             # wisps and coils make notches of their own: the longest piece counts that is still an ellipse and stands clear of the head
        if not (i in marks or j in marks) or not hairy[i:j].all() or j - i < 2 * leg:
            continue
        piece, ends = smooth[i:j], smooth[[i, j - 1]]
        t = np.linspace(0, 1, len(piece) // 2)[:, None]                                      # its hidden side
        back = ends[0] - piece.mean(0) + (ends[1] - ends[0]) * (((piece.mean(0) - ends[0]) @ (ends[1] - ends[0])) / ((ends[1] - ends[0]) ** 2).sum())
        back = back / max(np.linalg.norm(back), 1e-6) * BEHIND * np.linalg.norm(ends[1] - ends[0])
        piece = np.concatenate([piece, ends[0] + (ends[1] - ends[0]) * t + back * np.sin(np.pi * t)])
        (x, y), (w, h), deg = cv2.fitEllipse(piece.astype(np.float32).reshape(-1, 1, 2))
        half = np.sort([w, h]) / 2 / v.near
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        q = (piece - [x, y]) @ np.array([[c, -s], [s, c]]) / [w / 2, h / 2]
        off = np.percentile(np.abs(np.linalg.norm(q, axis=1) - 1), 90)
        full = cv2.ellipse(np.zeros(person.shape, np.uint8), ((x, y), (w, h), deg), 1, -1) > 0
        free = (v.far[full] > 1e4).mean()
        if KNOT[0] < half[0] and half[1] < KNOT[1] and half[0] > FLAT * half[1] and off < 0.15 and free > FREE and (best is None or len(piece) * free ** 4 > best[0]) and drawn(v, x, y, max(w, h) / 2) > DRAWN:
            best = len(piece) * free ** 4, (x, y), (w / 2, h / 2), deg
    if best is None:
        return None
    _, (x, y), (w, h), deg = best
    a = clay.axes(v.cam)
    ray = ((np.array([x, y]) - v.cam["mid"]) / v.cam["zoom"]) @ a[:2] + a[2]
    at = np.asarray(v.cam["at"])
    mid = at + ray * (-at[0] / ray[0])                                                       # in the middle of the back of the head
    scale = v.cam["zoom"] / ((mid - at) @ a[2])
    shown = np.zeros(person.shape, np.uint8)
    cv2.ellipse(shown, ((x, y), (2 * w * 1.04, 2 * h * 1.04), deg), 1, -1)
    heart = cv2.ellipse(np.zeros(person.shape, np.uint8), ((x, y), (1.4 * w, 1.4 * h), deg), 1, -1) > 0
    along = np.angle(v.grain[heart].mean()) / 2                                              # which way its hairs run in the picture: the axis lies across
    thin = np.array([-np.sin(along), np.cos(along)])
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    reach = lambda d: np.hypot(w * (d @ [c, s]), h * (d @ [-s, c]))                          # half the ellipse's width in a direction
    high, wide = reach(thin), reach(np.array([thin[1], -thin[0]]))
    axis = thin @ a[:2]
    head = np.array([0, 0, mid[2]])
    axis *= np.sign(axis @ (mid - head) + 1e-9)
    axis /= np.linalg.norm(axis)
    near = cv2.dilate(shown, np.ones((int(0.5 * v.near),) * 2))
    return Knot(mid, axis, high / scale, wide / scale, shown > 0, near)


def look(home):
    """{view: Photo} of a character."""
    home = pathlib.Path(home)
    page, cams = photos(home), json.loads((home / "shape/cameras.json").read_text())
    held, faces = skin.person(home, cams), heads.whole().faces
    return {v: Photo(v, match.linear(cv2.imread(str(home / page[v]["photo"]))), cv2.imread(str(home / page[v]["areas"]), cv2.IMREAD_GRAYSCALE), cam, held[v], faces, page[v]["places"]) for v, cam in cams.items()}
