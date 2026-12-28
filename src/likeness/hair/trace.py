"""Single hairs, traced one by one from the photos: at temple, parting and nape, before the ear, wherever one lies for itself on bare skin.

There every hair can be seen, so none is left to chance. A line is followed along the photo's own hair, laid on the skin as a strand as thick as the photo shows it dark, and taken away from what is left to do.
That goes on until no clear line is left. What is denser is grown as thick as the photo shows it (comb.py), what is fainter is painted on the skin (look/coat.py). Each spot is traced from the photo that sees it best, and the hidden half of the head from the other half's.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from likeness.hair.solid import cut
from likeness.shape import clay

THIN, THICK = 0.35, 0.6                        # share of the skin that is hidden: up to the first every hair is traced, above the second none: there they are grown as thick as the photo shows them (comb.py)
FEW = 0.09                                     # what hides less than this is no hair but the skin's own grain
WIDTH = (0.0035, 0.024)                        # cm: how much skin a traced line may hide. A photo is too coarse to show one hair: what looks like one is a few side by side
ONE, LOOSE = 0.0035, 0.014                     # cm: how thick each of them is, and how far they lie apart
BLUR = 0.75                                    # pixels: so soft a photo shows a hair
STEEP = 1.6                                    # times longer on the skin than in the photo: such a line was seen too much from the side to be trusted
SHORT, FAR = 0.6, 6.0                          # cm: a shorter line is no hair; and a hair is followed no farther to either side
SEEDS, ROUNDS, LEFT = 150, 150, 0.12            # hairs that are begun at once: they do not see each other, so only a few; how often; and the share of the photo's hair that may be left
APART = 0.05                                   # cm between two that are begun at once
LOOK = 0.14                                    # cm: so far ahead a line is looked for
STEP = 1.0                                     # pixels
TIGHT = 0.35                                   # cm: no hair bends round a smaller circle
SEEN = 0.45                                    # how clear a line has to be, 1 being the usual clearness around there
OWNER = 6                                      # the higher, the more the photo that sees a spot better decides alone
HALF = 0.4                                     # how far the side photo counts for the half that it does not show
INTO = 0.8                                     # cm: so far it is followed into thick hair
POINTS = 18
HANGS = 1.0                                    # cm: a hair comes this near to thick hair somewhere. What does not is a wrinkle or a lash
TIRED = 12                                     # so many times in a row without a new hair, and the photo has no more
ALONG = 0.12                                   # cm: what keeps so close to the outline of an ear or the head is its shadow
LIES = 0.02                                    # cm above the skin


def fine(cover, near):
    """The thin dark lines alone, each as clear as the next: 0 between them and in broad shade."""
    line = cv2.GaussianBlur(cover, (0, 0), BLUR) - cv2.GaussianBlur(cover, (0, 0), 0.06 * near)
    return np.clip(line / (np.sqrt(cv2.GaussianBlur(line ** 2, (0, 0), 0.25 * near)) + 0.015), 0, 2.5).astype(np.float32)


def ahead(sheet, at, turns, far):
    """How much of a line lies before these places (n, 2) in each of these directions (n, m), up to so many pixels away. -> (n, m)"""
    t = np.linspace(1, far, max(4, int(far)))
    x = at[:, None, None, 0] + np.cos(turns)[..., None] * t
    y = at[:, None, None, 1] + np.sin(turns)[..., None] * t
    return cv2.remap(sheet, x.reshape(len(at), -1).astype(np.float32), y.reshape(len(at), -1).astype(np.float32), cv2.INTER_LINEAR).reshape(x.shape).mean(-1)


def follow(cover, left, start, near):
    """Lines from these places to both sides -> (points (n, k, 2), which of them belong to the hair). As an eye does it: where hairs cross, it goes on along the curve it is on."""
    sheet, far, n = fine(cover, near) * np.clip(4 * left / np.maximum(cover, 0.05), 0, 1).astype(np.float32), LOOK * near, len(start)
    all_ways = np.tile(np.linspace(0, np.pi, 36, endpoint=False), (n, 1))
    way = all_ways[0, (ahead(sheet, start, all_ways, far) + ahead(sheet, start, all_ways + np.pi, far)).argmax(1)]
    k, fan, halves = int(FAR * near / STEP), np.linspace(-1, 1, 9), []
    bend = STEP / (TIGHT * near)                                                              # so far a hair turns in one step at the most
    for back in (0, np.pi):
        p, d, curve, alive = start.astype(float), way + back, np.zeros(n), np.ones(n, bool)
        out, ok, deep = np.zeros((k, n, 2)), np.zeros((k, n), bool), np.zeros(n)
        for i in range(k):
            turns = d[:, None] + curve[:, None] + fan * bend
            seen = ahead(sheet, p, turns, far)
            best = (seen - 0.15 * np.abs(fan)).argmax(1)
            alive &= seen[np.arange(n), best] > SEEN
            new = np.clip(turns[np.arange(n), best] - d, -bend, bend)
            curve = 0.8 * curve + 0.2 * new
            d = d + 0.6 * new + 0.4 * curve
            p = p + STEP * np.stack([np.cos(d), np.sin(d)], 1)
            deep += STEP * (cv2.remap(cover, p[:, :1].astype(np.float32), p[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0] > 0.95)
            alive &= deep < INTO * near
            out[i], ok[i] = p, alive
            if not alive.any():
                break
        halves.append((out, ok))
    (a, x), (b, y) = halves
    return np.concatenate([b[::-1], start[None], a]).transpose(1, 0, 2), np.concatenate([y[::-1], np.ones((1, n), bool), x]).T


def used(shape, points, ok, much):
    """What these lines hide: much of a pixel for every pixel of their way."""
    p, m = points[ok], np.repeat(much, ok.sum(1))
    x, y = np.floor(p).astype(int).T
    f, g = p[:, 0] - x, p[:, 1] - y
    out = np.zeros(shape, np.float32)
    for i, j, w in ((0, 0, (1 - f) * (1 - g)), (1, 0, f * (1 - g)), (0, 1, (1 - f) * g), (1, 1, f * g)):
        inside = (x + i >= 0) & (y + j >= 0) & (x + i < shape[1]) & (y + j < shape[0])
        np.add.at(out, (y[inside] + j, x[inside] + i), (w * m)[inside])
    return out


def thick(cover, clear, near, low=THIN, high=THICK):
    """How far hair stands in layers there: 0 where every hair can be seen, 1 where none can. low, high: the shares of hidden skin where that begins and ends"""
    soft = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.12 * near)
    return np.clip((soft(cover * clear) / np.maximum(soft(clear), 1e-3) - low) / (high - low), 0, 1)          # thick hair is thick up to an ear or the wall


def traced(cover, clear, near, chance, mine=1.0):
    """cover: how much of each pixel hair hides. clear: 0 where neither hair nor bare skin of the head shows, as on ears and wall. mine: 1 where this photo decides.
    -> [(points in the picture, how thick in cm)], and what these hairs leave of the cover: what stands in layers, and what is too fine to be seen as a hair"""
    deep = thick(cover, clear, near)
    away = distance_transform_edt(deep < 0.5).astype(np.float32) / near
    todo = np.where(cover > FEW, cover, 0) * mine * clear * (1 - deep)
    cover = cover.astype(np.float32)
    left, out, whole, tired = todo.astype(np.float32), [], max(todo.sum(), 1e-6), 0
    rim, fresh = distance_transform_edt(clear).astype(np.float32) / near, np.ones_like(cover)
    for _ in range(ROUNDS):
        share = (cv2.GaussianBlur(np.clip(left, 0, None), (0, 0), 0.6) * fresh).ravel()
        if tired == TIRED or np.clip(left, 0, None).sum() < LEFT * whole or share.sum() < 1e-6:
            break
        seed = chance.choice(share.size, min(SEEDS, int((share > 0).sum())), replace=False, p=share / share.sum())
        at = np.stack([seed % cover.shape[1], seed // cover.shape[1]], 1)
        at = at[np.unique(at // max(1, int(APART * near)), axis=0, return_index=True)[1]]
        fresh[at[:, 1], at[:, 0]] = 0                                                          # where one was begun none is begun again
        points, ok = follow(cover, left, at + chance.uniform(-0.4, 0.4, (len(at), 2)), near)
        read = lambda a: map_coordinates(a, [points[..., 1], points[..., 0]], order=1, mode="nearest")
        mean = lambda a: (read(a) * ok).sum(1) / ok.sum(1)
        much = np.clip(mean(np.clip(left, 0, None)) * BLUR * np.sqrt(2 * np.pi), 0, WIDTH[1] * near)
        good = (ok.sum(1) > SHORT * near) & (much > 0.5 * WIDTH[0] * near) & (mean((rim < ALONG).astype(np.float32)) < 0.4) & (np.where(ok, read(away), 99).min(1) < HANGS)
        tired = 0 if good.any() else tired + 1
        points, ok, much = points[good], ok[good], np.maximum(much[good], WIDTH[0] * near)
        left *= 1 - np.clip(cv2.GaussianBlur(np.clip(used(cover.shape, points, ok, np.ones(len(points))), 0, 1), (0, 0), BLUR) * 2 * BLUR * np.sqrt(np.pi / 2) * 1.2, 0, 1)          # one line, one hair: the next does not follow the same
        out += [(p[o], w / near) for p, o, w in zip(points, ok, much)]
    return out, np.clip(cover - (todo - np.clip(left, 0, todo)), 0, 1) * np.clip(2 - away / HANGS, 0, 1)


def even(line, many):
    """A line as so many points, evenly spaced."""
    far = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    t = np.linspace(0, far[-1], many)
    return np.stack([np.interp(t, far, line[:, i]) for i in range(line.shape[1])], 1)


def loosened(points, wide, normals, chance):
    """Each line as the few thin hairs it is: side by side, farther apart towards their tips, and not equally long. -> (points, how thick each is in cm)"""
    many = np.clip(np.round(wide / ONE), 1, 7).astype(int)
    row, k = np.repeat(np.arange(len(points)), many), points.shape[1]
    p, t = points[row], np.linspace(0, 1, k)[None, :, None]
    along = np.gradient(p, axis=1)
    side = np.cross(along, normals[row])
    side /= np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-9)
    p = p + side * LOOSE * (chance.normal(size=(len(p), 1, 1)) * (0.5 + t) + chance.normal(size=(len(p), 1, 1)) * np.sin(np.pi * t))
    return cut(p, (k - 1) * chance.uniform(0.6, 1, len(p))), ONE * chance.uniform(0.8, 1.2, len(p))


def hairs(ground, views, flow, chance):
    """-> (points (n, k, 3) from root to tip, how thick each is in cm, {photo: how much of each pixel is hidden by other hair than these})"""
    g, sees, rest = ground, {}, {}
    for name, v in views.items():
        sees[name, 1] = v.sees(*g.held[name]) ** OWNER
        if name == "side":
            sees[name, -1] = (HALF * v.sees(*g.twin(name))) ** OWNER
    total = sum(sees.values()) + 1e-9
    points, wide, normals = [], [], []
    for (name, half), see in sees.items():
        v, flip = views[name], np.array([half, 1, 1.0])
        a, at, (h, w) = clay.axes(v.cam), np.asarray(v.cam["at"]), v.cover.shape
        held, home = cKDTree(g.held[name][0]), g.held[name][0]

        def skin(xy):
            """The spot on the skin that shows there."""
            deep = map_coordinates(v.far, [np.clip(xy[:, 1], 0, h - 1), np.clip(xy[:, 0], 0, w - 1)], order=0)
            p = at + (((xy - v.cam["mid"]) / v.cam["zoom"]) @ a[:2] + a[2]) * deep[:, None]
            i = held.query(p, 4, workers=-1)[1]
            return p - (home[i] - g.p[i]).mean(1)                                             # the neck was held in another way
        y, x = np.nonzero((v.cover > FEW) & (v.far < 1e4))
        far, i = g.tree.query(skin(np.stack([x, y], 1).astype(float)) * flip, workers=-1)
        mine = np.zeros((h, w), np.float32)
        mine[y, x] = np.where(far < 0.4, np.clip((see / total)[i] * 3 - 1, 0, 1), 0)
        some, left = traced(v.cover, v.clear, v.near, chance, cv2.GaussianBlur(mine, (0, 0), 1.0))
        rest[name] = np.minimum(rest.get(name, 1), left)
        if not some:
            continue
        flat = np.stack([even(p, POINTS) for p, _ in some])
        p, n, i = g.near(skin(flat.reshape(-1, 2)) * flip)
        p, n, i = (p + LIES * n).reshape(-1, POINTS, 3), n.reshape(-1, POINTS, 3), i.reshape(-1, POINTS)
        back = ((p[:, -1] - p[:, 0]) * flow[i[:, POINTS // 2]]).sum(1) < 0
        p[back], n[back] = p[back, ::-1], n[back, ::-1]
        steps = np.linalg.norm(np.diff(p, axis=1), axis=-1)
        shown = np.linalg.norm(np.diff(flat, axis=1), axis=-1).sum(1) / v.near
        whole = (steps.max(1) < 4 * np.median(steps, 1) + 0.05) & (steps.sum(1) < STEEP * shown)          # none that jumps from one part of the head to another
        points.append(p[whole])
        normals.append(n[whole])
        wide.append(np.array([t for _, t in some])[whole])
    return *loosened(np.concatenate(points), np.concatenate(wide), np.concatenate(normals), chance), rest

