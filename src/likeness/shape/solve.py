"""The shape solver: turns characters/<id>/measured.json into one camera per photo and the shape of the head.

  .venv_mica/bin/python3 src/likeness/shape/solve.py <character id>      about a minute; writes characters/<id>/shape/

Three things are found together: the cameras, the blend of Epic's heads that comes nearest, and how far the skin lies from that blend (bend.py knows how skin gives way).
Together, because a wrong camera would otherwise be hidden by a wrong shape. Places that a photo is unsure of, or that contradict the others, pull less.
"""
import json, pathlib, sys

import cv2
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.photos import marks
from likeness.photos.page import photos
from likeness.shape import bend, clay, heads, jaw
from likeness.shape.rim import Rim, outward
from likeness.shape.rough import FAR, MIDDLE, camera

PLACES = {k: (np.array(i), np.array(w)) for k, (i, w) in json.loads(pathlib.Path(__file__).with_name("places.json").read_text()).items()}
ON = {"line": 0.03, "spot": 0.04, "rim": 0.04, "fold": 0.06}               # cm that each kind of place may be off without contradicting the others
UNIT = 0.03                                                             # cm: a place allowed to be off by this much counts 1 in bend.py's measure
SOFT = 1.5                                                              # with this the skin may lie as far from the blend as real heads lie from the best blend of the others: 0.9 mm
WHOLE = 0.05                                                            # cm that an ear or a nose may have been found off as one piece: its points are wrong together. About what the finder is off by against typed places
PARTS = ("ear_l", "ear_r", "nose")
MANY = {"fold": 40, "rim": 80}                                           # so many places of an ear, a nose or an outline say something new; more of them only repeat it
VIEW = {"front": 1.0}                                                   # how much a photo counts; all others OTHER: people look at the front first
OTHER = 0.5
TOUCH = np.array([0.01, 0.01, 0.01, 0.1, 0.1, 0.001, 0.0001])              # how far a camera is moved to see what that changes
SETTLED = 9                                                             # after so many rounds
ODD = 4.0                                                               # so many times off its allowance, a place counts half


def thin(some, most):
    """At most so many of them, evenly spread."""
    return some if len(some) <= most else some[np.linspace(0, len(some) - 1, most).round().astype(int)]


class View:
    """What one photo asks of the head: spots, lines and an outline."""

    def __init__(self, name, page, areas, image=None):
        self.name, self.size, self.first, self.much = name, page["size"], page["camera"], VIEW.get(name, OTHER)
        got = page["places"]
        self.px = self.first["zoom"] / np.linalg.norm(np.array(self.first["at"]) - MIDDLE)                        # pixels per cm
        ids, share, spread = marks.known(self.first["yaw"])
        self.yaw = self.first["yaw"]
        better = "outline_skin" in got and any(got[f"lip_up_{s}"]["sure"][0] for s in "lr" if f"lip_up_{s}" in got)
        spots = [(ids, share, np.array(got["marks"]["at"]), np.hypot(spread, ON["spot"]) * (5 if better else 1), None)]            # everything is known better from the lines, where there are any
        self.lines, skip = [], []
        for s in "lr":
            for name_, parts in ((f"lid_up_{s}", (f"lid_up_{s}",)), (f"lid_low_{s}", (f"lid_low_{s}",)), (f"lip_up_{s}", (f"lip_dip_{s}", f"lip_up_{s}")), (f"lip_low_{s}", (f"lip_low_{s}",))):
                parts = [got[one] for one in parts if one in got]
                if not parts or min(min(one["sure"]) for one in parts) <= 0:
                    continue
                self.lines.append((*PLACES[name_], [np.array(one["at"]) for one in parts]))
        self.part = []
        for part in PARTS:
            if part in got:
                one = got[part]
                sure, at = np.array(one["sure"]), np.array(one["at"])
                if part != "nose":
                    skip.append(at)
                on = sure > 0.05
                on &= np.isin(np.arange(len(on)), thin(np.flatnonzero(on), 160))
                if on.any():
                    self.part += [PARTS.index(part)] * on.sum()
                    point = np.array(one["points"])[on]
                    spots.append((np.repeat(point[:, None], 3, 1), np.tile([1.0, 0, 0], (on.sum(), 1)), at[on], ON["fold"] / sure[on] * np.sqrt(max(1, on.sum() / MANY["fold"])), np.array(one["across"])[on]))           # along its line a point may slide
        self.part = np.array(self.part, int)                             # which part each sliding place belongs to
        middle = np.array(got["marks"]["at"])[86]
        for upper, lower, outer, inner in (("lip_up", "lip_low", "lip_corner", None), ("lid_up", "lid_low", "lid_end", "eye_in")):
            for s in "lr":
                if not all(f"{e}_{s}" in got and min(got[f"{e}_{s}"]["sure"]) > 0 for e in (upper, lower)):
                    continue
                a, b = (np.array(got[f"{e}_{s}"]["at"])[[0, -1]] for e in (upper, lower))
                meet = [(p + q) / 2 for p in a for q in b if np.linalg.norm(p - q) < 0.15 * self.px]         # the corners are where both lines end
                meet.sort(key=lambda q: np.linalg.norm(q - middle))
                for name_, q in ((outer, meet[-1:]), (inner, meet[:1] if len(meet) > 1 else [])):
                    if name_ and q:
                        spots.append((*PLACES[f"{name_}_{s}"], q[0][None], np.full(1, 0.05), None))
        self.ids, self.share, self.at, self.off = (np.concatenate(x) for x in zip(*(one[:4] for one in spots)))
        self.free = np.concatenate([np.zeros(len(one[0]), bool) if one[4] is None else np.ones(len(one[0]), bool) for one in spots])                         # may slide along its line
        self.over = np.concatenate([np.zeros((len(one[0]), 2)) if one[4] is None else one[4] for one in spots])
        self.line, self.out, self.jaw = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        if "outline_skin" in got and len(got["outline_skin"]["at"]) > 5:
            line = np.array(got["outline_skin"]["at"])
            breaks = np.flatnonzero(np.linalg.norm(np.diff(line, axis=0), axis=1) > 0.4 * self.px) + 1
            out = np.concatenate([outward(part, areas > 0) if len(part) > 4 else np.zeros_like(part) for part in np.split(line, breaks)])
            free = np.linalg.norm(out, axis=1) > 0.5
            if skip:
                free &= cKDTree(np.concatenate(skip)).query(line)[0] > 0.5 * self.px                          # the ear's own edge is not the cheek's
            size = np.array(self.size)
            free &= ((line > 6) & (line < size - 7)).all(1)
            adjusted = line
            if image is not None and "sure" in got["outline_skin"]:
                sure = np.where(free, got["outline_skin"]["sure"], 0)
                adjusted = jaw.recenter(image, line, out, np.array(got["marks"]["at"]), sure, self.px, self.yaw)
            some = thin(np.flatnonzero(free), 260)
            self.line, self.out = line[some], out[some]
            self.jaw = ((adjusted[some] - self.line) * self.out).sum(1)

    def gaps(self, cam, base):
        """For every spot on a lid or lip how far the photo's line is from it, and which way is across the line. Along the line a spot may slide."""
        out = []
        for (ids, share, parts), q in zip(self.lines, base):
            xy, seen, over = clay.seen(cam, q)[0], [], []
            for line in parts:
                seg, rel = line[1:] - line[:-1], xy[:, None] - line[None, :-1]
                t = np.clip((rel * seg).sum(2) / np.maximum((seg ** 2).sum(1), 1e-9), 0, 1)
                gap = t[..., None] * seg - rel
                best = (gap ** 2).sum(2).argmin(1)
                seen.append(gap[np.arange(len(xy)), best])
                wide = line[np.minimum(best + 3, len(line) - 1)] - line[np.maximum(best - 2, 0)]
                over.append(np.stack([wide[:, 1], -wide[:, 0]], 1) / np.maximum(np.linalg.norm(wide, axis=1, keepdims=True), 1e-9))
            seen, over = np.stack(seen), np.stack(over)
            which = (seen ** 2).sum(-1).argmin(0), np.arange(len(xy))
            out.append((seen[which], over[which]))
        return out


def spot(p, ids, share):
    return (p[ids] * share[..., None]).sum(-2)


def outline_part(mean):
    """The part of the head whose edge the skin's outline in a photo is: not the ears, and nothing below the throat."""
    x, y, z = mean.T
    ear = (np.abs(x) > 7.3) & (y > -3) & (y < 2.3) & (z > 172.5) & (z < 181.5)
    return ~ear & (z > 158.5)


def asks(views, cams, p, reach, rim, odd, pairs):
    """What every place asks for: at which spot (points, shares), along which direction, how many cm still, how much that counts; how it changes with its own camera (k, 7); and how it changes when its ear or nose was found off as one piece.
    pairs: which piece of outline belongs to which place, by view; what is missing is matched anew and written there."""
    out, off = [], {}
    for which, (v, c) in enumerate(zip(views, cams)):
        cam = camera(c, v.size)
        if not (native.ENABLED and native.ANALYTIC):
            turned = [camera(c + d, v.size) for d in np.eye(7) * TOUCH]
        gap, k = v.at - clay.seen(cam, spot(p, v.ids, v.share))[0], v.free
        some = [("spot", v.ids[~k], v.share[~k], gap[~k], v.off[~k], None)]
        if k.any():
            some.append(("fold", v.ids[k], v.share[k], gap[k], v.off[k], v.over[k]))
        some += [("line", i, w, gap, np.full(len(i), ON["line"]), over) for (i, w, _), (gap, over) in zip(v.lines, v.gaps(cam, [spot(p, i, w) for i, w, _ in v.lines]))]
        if len(v.line):
            if v.name not in pairs:
                pairs[v.name] = rim.match(cam, p, v.line, v.out, reach * v.px)
            k, e = pairs[v.name]
            if len(k):
                half = np.full((len(e), 2), 0.5)
                some.append(("rim", np.c_[e, e[:, 0]], np.c_[half, 0 * half[:, 0]], v.line[k] - clay.seen(cam, spot(p, e, half))[0], np.full(len(e), ON["rim"] * np.sqrt(max(1, len(e) / MANY["rim"]))), v.out[k]))
        for kind, ids, share, gap, sure, only in some:
            q = spot(p, ids, share)
            j = slope(cam, q)
            if native.ENABLED and native.ANALYTIC:
                moves = native.camera_jacobian(q, MIDDLE, c, cam["mid"])
            else:
                here = clay.seen(cam, q)[0]
                moves = np.stack([(clay.seen(one, q)[0] - here) / d for one, d in zip(turned, TOUCH)], -1)
            px = np.linalg.norm(j[:, 0], axis=1)
            miss = np.abs((gap * only).sum(1)) if only is not None else np.linalg.norm(gap, axis=1)
            piece = np.zeros((len(ids), 2 * len(PARTS) * len(views)))
            for one in np.unique(v.part) if kind == "fold" else ():
                on = v.part == one
                at = 2 * (which * len(PARTS) + one)
                piece[on, at: at + 2] = only[on] * WHOLE / UNIT / v.much
            weight = UNIT / sure * v.much / np.sqrt(1 + (miss / px / sure / odd) ** 2)
            for way in ([only] if only is not None else [np.tile(d, (len(ids), 1)) for d in np.eye(2)]):
                by_camera = np.zeros((len(ids), 7 * len(views)))
                by_camera[:, 7 * which: 7 * which + 7] = (way[..., None] * moves).sum(1) / px[:, None]
                out.append((ids, share, (way[:, :, None] * j).sum(1) / px[:, None], (gap * way).sum(1) / px, weight, by_camera, piece))
            off.setdefault(f"{v.name} {kind}", []).append(miss)
    return [np.concatenate(one) for one in zip(*out)], {k: np.concatenate(one) for k, one in off.items()}


def slope(cam, q):
    """How places in the picture move when the points in space move: (n, 2, 3), pixels per cm."""
    a = clay.axes(cam)
    r = (q - cam["at"]) @ a.T
    z = r[:, 2]
    return cam["zoom"] / z[:, None, None] * (a[None, :2] - (r[:, :2] / z[:, None])[..., None] * a[None, 2:3])


def solve(views, leave_out=(), stiff=1.0, rounds=20, say=lambda words: None):
    """-> head, its cameras, how far each kind of place is off in pixels"""
    mean, ways = heads.basis(tuple(leave_out))
    shape = heads.Shape()
    faces = shape.only(heads.SKIN).faces
    skin = np.unique(faces)
    n = skin.max() + 1
    rim, q = Rim(faces, outline_part(mean)), mean[:n]
    cloth = bend.Skin(q, faces, 30 * np.clip((159 - q[:, 2]) / 3, 0, 1) ** 2, cKDTree(q).query(q * [-1, 1, 1])[1], SOFT)              # the chest and shoulders stay Epic's
    many, moved, cams = len(ways), np.zeros((n, 3)), []
    for v in views:
        c = v.first
        cams.append(np.array([c["yaw"], c["pitch"], c["roll"], *clay.seen(c, MIDDLE)[0], np.log(np.linalg.norm(np.array(c["at"]) - MIDDLE)), np.log(v.px)]))
    x = np.concatenate([np.zeros(many), *cams])
    guess = np.concatenate([np.zeros(many), *[[v.yaw, 0, 0, 0, 0, np.log(FAR), 0] for v in views]])
    trust = UNIT * np.concatenate([np.full(many, stiff), *[[1 / 4, 1 / 6, 1 / 6, 0, 0, 1 / 0.25, 0] for _ in views]])
    whole = lambda x, moved: mean + np.tensordot(x[:many], ways, 1) + np.pad(moved, ((0, len(mean) - n), (0, 0)))
    pairs = {}
    for turn in range(rounds):
        if turn <= SETTLED:                                             # later the same pieces stay together, or the head would tremble for ever
            pairs = {}
        cams, p = x[many:].reshape(-1, 7), whole(x, moved)
        (ids, share, way, gap, weight, by_camera, piece), off = asks(views, cams, p, max(0.4, 1.5 * 0.7 ** turn), rim, max(ODD, 40 * 0.5 ** turn), pairs)
        by_blend = np.einsum("ki,aki->ka", way, (ways[:, ids] * share[None, ..., None]).sum(2))
        pull = bend.Pull(cloth, ids, share, way)
        gap = gap + pull.there(moved)
        both = cho_factor(pull.common() + piece @ piece.T + np.diag(1 / np.maximum(weight, 1e-4) ** 2), lower=True, overwrite_a=True, check_finite=False)
        J = np.c_[by_blend, by_camera]
        firm = cho_solve(both, np.c_[J, gap], check_finite=False)
        known = J.T @ firm[:, :-1] + np.diag(trust ** 2) + 1e-12 * np.eye(len(x))
        step = np.linalg.solve(known, J.T @ firm[:, -1] - trust ** 2 * (x - guess))
        x = x + step
        new = pull.move(firm[:, -1] - firm[:, :-1] @ step)
        change, moved = np.linalg.norm(whole(x, new)[:n] - p[:n], axis=1).max(), new
        say(f"round {turn + 1}: " + ", ".join(f"{k} {np.median(one):.2f}" for k, one in off.items()) + f" px off; changed by up to {10 * change:.2f} mm; "
            + "; ".join(f"{v.name} yaw {c[0]:.2f} pitch {c[1]:.2f} roll {c[2]:.2f} far {np.exp(c[5]):.1f}" for v, c in zip(views, x[many:].reshape(-1, 7))))
        if change < 0.003 and turn > SETTLED:
            break
    doubt = UNIT * np.sqrt(np.diag(np.linalg.inv(known)))[many:].reshape(-1, 7)
    say("; ".join(f"{v.name} sure to {d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f} degrees and {100 * d[5]:.1f} % of the distance" for v, d in zip(views, doubt)))
    cams, p = x[many:].reshape(-1, 7), whole(x, moved)
    fitted = [camera(c, v.size) for v, c in zip(views, cams)]
    p = jaw.adjust(p, skin, views, fitted, pairs)
    off = asks(views, cams, p, 0.4, rim, ODD, {})[1]
    return follow(p, mean + np.tensordot(x[:many], ways, 1), np.pad(moved, ((0, len(mean) - n), (0, 0))), shape, skin), fitted, off


def follow(p, rest, moved, shape, skin):
    """Eyes move as a whole with their lids; lashes, teeth and the rest with the nearest skin."""
    p, near = p.copy(), cKDTree(rest[skin])
    for kind in np.unique(shape.kinds[shape.kinds != heads.SKIN]):
        ids = np.setdiff1d(np.unique(shape.faces[shape.kinds == kind]), skin)
        if not len(ids):
            continue
        if kind in heads.EYES:
            s = "l" if rest[ids, 0].mean() > 0 else "r"
            lid = np.unique(np.concatenate([PLACES[f"lid_{one}_{s}"][0].ravel() for one in ("up", "low")]))
            p[ids] = rest[ids] + moved[lid].mean(0)
        else:
            far, k = near.query(rest[ids], k=6)
            w = 1 / (far + 0.05)
            p[ids] = rest[ids] + (moved[skin[k]] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
    return p


def read(who):
    home = ROOT / f"characters/{who}"
    page = photos(home)
    views = []
    for name, one in page.items():
        areas = cv2.imread(str(home / one["areas"]), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(str(home / one["photo"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if areas is None or image is None or image.shape[:2] != areas.shape:
            raise ValueError(f"{name}: expected the measured photograph and area map on the same grid")
        views.append(View(name, one, areas, image))
    return views


def main(who):
    home = ROOT / f"characters/{who}/shape"
    home.mkdir(exist_ok=True)
    views = read(who)
    p, cams, off = solve(views, say=lambda words: print(who, words, flush=True))
    np.save(home / "head.npy", p)
    (home / "cameras.json").write_text(json.dumps({v.name: c for v, c in zip(views, cams)}, indent=1, default=float) + "\n")
    for k, one in off.items():
        print(f"{who}: {k}: {len(one)} places, half within {np.median(one):.2f} px, 95 of 100 within {np.percentile(one, 95):.1f} px")


if __name__ == "__main__":
    main(*sys.argv[1:])
