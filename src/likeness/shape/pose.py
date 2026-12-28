"""Finds how the person held neck, shoulders and arms in each photo, and turns the MetaHuman's bones the same way.

  .venv_mica/bin/python3 src/likeness/shape/pose.py <character id>      after shape/wear.py; writes shape/pose.json (degrees) and the turned points for Unreal

The head stands still, since the cameras are known from it, and the rest hangs from it. The bones turn until the outline from the jaw down is the photo's.
An outline says little about some turns. Those stay near what is usual: a person at ease, arms hanging down.
What bones cannot do, such as a neck that is thinner than its measurements say, the skin does: it follows the photo's edge in the plane of that picture.
"""
import json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import ue
from likeness import native
from likeness.light.match import shrink
from likeness.photos import areas
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear

FREE = {**{f"torso_{k}": (0, w) for k, w in zip("xyz", (8, 8, 14))}, **{f"neck_{k}": (0, w) for k, w in zip("xyz", (5, 5, 8))},
        **{f"{s}_{k}": (0, 5) for s in ("left", "right") for k in "yz"}, **{f"{s}_arm": (12, 6) for s in ("left", "right")}, **{f"{s}_swing": (0, 8) for s in ("left", "right")}}
"""degrees: (usual, how far a person at ease may be from it) about Unreal's axes: x to the person's left, y forward, z up. arm: how far it hangs from straight down, swing: how far forward"""
USUAL, MAY = (np.array(a, float) for a in zip(*FREE.values()))
TIMES = 4                                      # the outline is compared in a picture so many times smaller
MANY = 160                                     # places along the outline
LOW = 166.0                                    # cm on the average head: the outline counts from the camera's view of this height down
NAPE = 7.0                                     # cm: so much higher than the throat the back of the neck may move
WISP = 0.25                                    # cm: hairs in a wisp thinner than twice this are no part of the outline
REACH, SAME, TURNS = 4.0, 0.5, 8                # cm: an edge farther away is another one; its direction must agree (cosine); how often the skin follows
SEEN = 125.0                                   # cm on the average body: nothing lower is in a portrait
HEM = 4.0                                      # cm beside the hem that follow it
NEAR = 1.0                                     # pixels of the small picture that an outline may be off and still count in full


class Body:
    """One mesh with its bones: moves its points as Unreal does."""

    def __init__(self, part, points, bones):
        self.names, self.parent = [b["name"] for b in bones], [b["parent"] for b in bones]
        self.at, self.p = np.array([b["at"] for b in bones]), points
        a = np.fromfile(heads.HOME / f"weights_{part}.bin", np.float32).reshape(len(points), -1, 2)
        self.which, self.share = a[..., 0].astype(int), a[..., 1].astype(float)
        bare = self.share.sum(1) <= 0                            # points Unreal gives no bone go where their nearest neighbour goes
        if bare.any():
            near = np.flatnonzero(~bare)[cKDTree(points[~bare]).query(points[bare])[1]]
            self.which[bare], self.share[bare] = self.which[near], self.share[near]
        self.share /= self.share.sum(1, keepdims=True)

    def joint(self, name):
        return self.at[self.names.index(name)]

    def posed(self, turns):
        """turns: {bone: (rotation in space, where its joint goes)}. Bones without an entry follow their parent, those above all of them the lowest of the spine"""
        turn, shift = np.zeros((len(self.names), 3, 3)), np.zeros((len(self.names), 3))
        for i, name in enumerate(self.names):
            if name in turns or self.parent[i] < 0:
                bone = name if name in turns else "spine_05"
                turn[i], shift[i] = turns[bone][0], turns[bone][1] - turns[bone][0] @ self.joint(bone)
            else:
                turn[i], shift[i] = turn[self.parent[i]], shift[self.parent[i]]
        # Keep the final transforms in double precision until shared normals are
        # computed. Float skinning separates vertices that should round together.
        out = np.zeros_like(self.p)
        for j in range(self.which.shape[1]):
            out += self.share[:, j:j + 1] * (np.einsum("nij,nj->ni", turn[self.which[:, j]], self.p) + shift[self.which[:, j]])
        return out


class Person:
    """Head and body as one. They are two meshes that follow the bones a little differently, so a turned shoulder would tear them apart: the head's hem goes where the body's goes, and takes the skin beside it along."""

    def __init__(self, home):
        bones = json.loads((home / "shape/bones.json").read_text())
        real = {b["name"]: b["at"] for b in bones["Body"]}                                       # the head's mesh may still have its joints where another body had them
        bones["Head"] = [{**b, "at": real.get(b["name"], b["at"])} for b in bones["Head"]]
        self.head, self.body = Body("head", wear.read(home / "shape/worn.bin"), bones["Head"]), Body("body", wear.read(home / "shape/body.bin"), bones["Body"])
        p, faces = self.head.p, heads.Shape().only(heads.SKIN).faces
        _, same = np.unique(np.round(p, 4), axis=0, return_inverse=True)                       # seams of the picture map are no hems
        lines = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        _, first, many = np.unique(np.sort(same.ravel()[lines], 1), axis=0, return_index=True, return_counts=True)
        hem = np.unique(lines[first[many == 1]])
        far, twin = cKDTree(self.body.p).query(p[hem])
        self.hem, self.twin = hem[far < 0.05], twin[far < 0.05]
        if len(self.hem) < 50:
            raise SystemExit("head and body do not meet: run shape/wear.py again")
        far, self.near = cKDTree(p[self.hem]).query(p, k=8)
        self.much = 1 / (far + 0.05) ** 2
        self.much *= np.exp(-(far[:, :1] / HEM) ** 2) / self.much.sum(1, keepdims=True)

    def posed(self, x):
        turn = turns(x, self.body)
        head, body = self.head.posed(turn), self.body.posed(turn)
        gap = body[self.twin] - head[self.hem]
        return np.concatenate([head + (gap[self.near] * self.much[..., None]).sum(1), body])

    def portrait(self, x, stand, view):
        """Points ready for fitting the visible outline. Only the profile shows the rear neck."""
        p = stand.back(self.posed(x))
        if view != "side":
            return p
        joints = turns(x, self.body)
        return nape(p, stand.back(joints["neck_01"][1]), stand.back(joints["neck_02"][1]))


def nape(p, neck, top):
    """Round the fold between shoulder and neck before the outline fit stretches it into a notch.

    Work across mesh boundaries in space, keeping coincident points together. Distances
    scale with the neck bones. The front, upper neck and rest of the body stay fixed.
    """
    unit = np.linalg.norm(top - neck)
    if unit < 1e-6:
        return p
    x, y, z = ((p - neck) / unit).T
    w = np.clip((1 - abs(z)) / .65, 0, 1) * np.clip(-y / .6, 0, 1) * np.clip(2.5 - abs(x), 0, 1)
    # Only the small ring of points within one neck length can contribute.
    inside = w > 0
    near = (abs(z) < 2) & (y < 1) & (abs(x) < 3.5)
    radius = .375 * unit
    d = cdist(p[inside], p[near], "sqeuclidean") / radius ** 2
    d[d > 2.5 ** 2] = np.inf
    weights = np.exp(-.5 * d)
    shift = weights @ p[near] / weights.sum(1, keepdims=True) - p[inside]
    limit = unit / 8
    share = w[inside] ** 2 * (3 - 2 * w[inside]) * limit / np.maximum(np.linalg.norm(shift, axis=1), limit)
    out = p.copy()
    out[inside] += shift * share[:, None]
    return out


def turns(x, body):
    """The joints from the head downwards."""
    at = {n: body.joint(n) for n in ("head", "neck_02", "neck_01", "spine_05")}
    deg = dict(zip(FREE, x))
    vec = lambda k: np.radians([deg[f"{k}_{a}"] for a in "xyz"])
    torso, neck = Rotation.from_rotvec(vec("torso")), vec("neck")
    low, high = Rotation.from_rotvec(vec("torso") * 0.6 + neck), Rotation.from_rotvec(vec("torso") * 0.25 + neck * 0.5)
    j2 = at["head"] - high.apply(at["head"] - at["neck_02"])
    j1 = j2 - low.apply(at["neck_02"] - at["neck_01"])
    j0 = j1 - torso.apply(at["neck_01"] - at["spine_05"])
    out = {"head": (np.eye(3), at["head"]), "neck_02": (high.as_matrix(), j2), "neck_01": (low.as_matrix(), j1), "spine_05": (torso.as_matrix(), j0)}
    for side, s, sign in (("left", "l", 1), ("right", "r", -1)):
        own = Rotation.from_rotvec(np.radians([0, deg[f"{side}_y"], deg[f"{side}_z"]])) * torso
        joint = j0 + torso.apply(body.joint(f"clavicle_{s}") - at["spine_05"])
        out[f"clavicle_{s}"] = (own.as_matrix(), joint)
        top, elbow = body.joint(f"upperarm_{s}"), body.joint(f"lowerarm_{s}")
        a, b = np.radians([deg[f"{side}_arm"], deg[f"{side}_swing"]])
        hangs = np.array([sign * np.sin(a), np.cos(a) * np.sin(b), -np.cos(a) * np.cos(b)])
        now = (elbow - top) / np.linalg.norm(elbow - top)
        out[f"upperarm_{s}"] = (Rotation.align_vectors([hangs], [now])[0].as_matrix(), joint + own.apply(top - body.joint(f"clavicle_{s}")))
    return out


def outline(area):
    """Places on the edge between bare skin and wall, and how far each pixel lies from that edge."""
    skin, wall_ = (area == areas.SKIN).astype(np.uint8), (area == areas.WALL).astype(np.uint8)
    edge = (cv2.dilate(wall_, np.ones((3, 3))) & skin) > 0
    y, x = np.nonzero(edge)
    return np.stack([x, y], 1)


def fit(cam, area, who, stand):
    """-> the turns of one photo, in degrees, and how far its outline was and is off, in pixels of the photo"""
    small = shrink(cam, TIMES)
    row = clay.seen(small, np.array([[0, 6.0, LOW]]))[0][0, 1]
    at = outline(cv2.resize(area, tuple(small["size"]), interpolation=cv2.INTER_NEAREST))
    at = at[(at[:, 1] > row) & (at[:, 0] > 1) & (at[:, 0] < small["size"][0] - 2) & (at[:, 1] < small["size"][1] - 2)]
    if len(at) < 20:
        return USUAL, (0.0, 0.0)
    at = at[np.linspace(0, len(at) - 1, min(MANY, len(at))).astype(int)]
    faces = heads.whole().faces
    faces = faces[stand.back(who.posed(USUAL))[faces][..., 2].min(1) > SEEN]

    batch = native.PoseBatch(who, faces, small, stand, at, turns(USUAL, who.body)) if native.ENABLED else None

    def residual(xs):
        if batch is not None:
            return batch.evaluate([turns(x, who.body) for x in xs])
        values = []
        for x in xs:
            on = native.silhouette(small, stand.back(who.posed(x)), faces).astype(np.uint8)
            far = cv2.distanceTransform(on, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)
            values.append(far[at[:, 1], at[:, 0]] - 0.5)
        return np.stack(values)

    def bad(x, r):
        return np.log1p((r / NEAR) ** 2).sum() + ((x - USUAL) ** 2 / MAY ** 2).sum()

    x, step = USUAL.copy(), 2.0
    before = r = residual([x])[0]
    best = bad(x, r)
    for _ in range(12):
        delta = step * np.eye(len(x))
        plus, minus = np.split(residual(np.concatenate([x + delta, x - delta])), 2)
        J = ((plus - minus) / (2 * step)).T
        w = 1 / (NEAR ** 2 + r ** 2)
        go = -np.linalg.solve((J * w[:, None]).T @ J + np.diag(1 / MAY ** 2), (J * w[:, None]).T @ r + (x - USUAL) / MAY ** 2)
        candidates = [x + k * go for k in (0.3, 0.6, 1.0)]
        errors = residual(candidates)
        value, index = min((bad(q, errors[i]), i) for i, q in enumerate(candidates))
        if value > best - 0.05:
            step *= 0.5
            if step < 0.5:
                break
            continue
        best, x, r = value, candidates[index], errors[index]
    after = r
    return x, (TIMES * np.abs(before).mean(), TIMES * np.abs(after).mean())


def edge(mask):
    """The outline of a mask: places (x, y), and which way is out."""
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    at = max(lines, key=len)[:, 0].astype(float)
    far = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    out = -np.stack([cv2.Sobel(far, cv2.CV_32F, 1, 0), cv2.Sobel(far, cv2.CV_32F, 0, 1)], -1)[at[:, 1].astype(int), at[:, 0].astype(int)]
    return at, out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def follow(p, faces, cam, area):
    """Moves the skin in the picture's plane until its outline from the jaw down is the photo's. p: points where the cameras are"""
    w, h = cam["size"]
    (x0, y0), (x1, y1) = clay.seen(cam, np.array([[0, 6.0, LOW], [0, -5.0, LOW + NAPE]]))[0]
    seen_beside = abs(x1 - x0) > 4 * cam["zoom"] / np.linalg.norm(np.array(cam["at"]) - [0, 6, 172])
    row = lambda x: y0 + (y1 - y0) * np.clip((x - x0) / (x1 - x0), 0, 1) if seen_beside else np.full(np.shape(x), y0)          # from the side the back of the neck begins higher than the throat
    px = cam["zoom"] / np.linalg.norm(np.array(cam["at"]) - [0, 6, 172])
    person = cv2.morphologyEx((area != areas.WALL).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(WISP * px) + 1,) * 2))
    his, out = edge(person)
    skin = cv2.dilate((area == areas.SKIN).astype(np.uint8), np.ones((5, 5)))[his[:, 1].astype(int), his[:, 0].astype(int)] > 0
    skin &= cv2.erode((area != areas.HAIR).astype(np.uint8), np.ones((15, 15)))[his[:, 1].astype(int), his[:, 0].astype(int)] > 0          # beside hair the edge may be the hair's
    in_ = lambda a: (a[:, 0] > 2) & (a[:, 0] < w - 3) & (a[:, 1] < h - 3)
    skin &= in_(his)
    his, out, skin = (a[in_(his)] for a in (his, out, skin))
    tree, near = cKDTree(his), px
    right, down = clay.axes(cam)[:2]
    rig = p
    for _ in range(TURNS):
        ours, way = edge(native.silhouette(cam, p, faces))
        outline = ours
        ours, way = ours[in_(ours)][::6], way[in_(ours)][::6]
        far, i = tree.query(ours)
        gap = his[i] - ours
        beyond = person[ours[:, 1].astype(int), ours[:, 0].astype(int)] == 0                  # beside hair the edge may be the hair's, and skin may end anywhere behind it. But never outside
        across = (gap * way).sum(1, keepdims=True) * way                                      # only outwards or inwards: along the edge nobody can tell one place from the next
        good = (ours[:, 1] > row(ours[:, 0])) & (far < REACH * near) & ((way * out[i]).sum(1) > SAME) & (skin[i] | beyond) & (np.linalg.norm(gap - across, axis=1) < 0.3 * far + 3)
        fixed = ours[:, 1] <= row(ours[:, 0])
        at = np.concatenate([ours[good], ours[fixed]])
        go = np.concatenate([across[good], np.zeros((fixed.sum(), 2))])
        _, one = np.unique(at, axis=0, return_index=True)
        warp = RBFInterpolator(at[one], go[one], kernel="linear", smoothing=20.0, neighbors=60)
        xy, z = clay.seen(cam, p)
        some = (xy[:, 1] > row(xy[:, 0])) & (xy[:, 0] > -0.3 * w) & (xy[:, 0] < 1.3 * w) & (xy[:, 1] < 1.3 * h)
        step = warp(np.clip(xy[some], [0, 0], [w, h])) * np.clip((xy[some, 1:] - row(xy[some, 0])[:, None]) / (1.0 * near), 0, 1)
        p = p.copy()
        p[some] += (step[:, :1] * right + step[:, 1:] * down) * (z[some] / cam["zoom"])[:, None]
    if seen_beside and native.ENABLED and TURNS > 0:
        return native.profile_neck(rig, p, xy, outline, px)
    return p


def main(who):
    home = ROOT / f"characters/{who}"
    page, cams, stand = photos(home), json.loads((home / "shape/cameras.json").read_text()), wear.stand(home / "shape")
    if not ue.main("bones", who):
        raise SystemExit("the bones could not be read")
    whole = Person(home)
    with ProcessPoolExecutor(len(cams)) as pool:
        jobs = {v: pool.submit(fit, cam, cv2.imread(str(home / page[v]["areas"]), cv2.IMREAD_GRAYSCALE), whole, stand) for v, cam in cams.items()}
        found = {v: job.result() for v, job in jobs.items()}
    for v, (x, (before, after)) in found.items():
        print(f"{who} {v}: outline below the jaw {before:.1f} px off in the usual stance, now {after:.1f}; {', '.join(f'{k} {a:.0f}' for k, a in zip(FREE, x) if abs(a) >= 1)}")
        area = cv2.imread(str(home / page[v]["areas"]), cv2.IMREAD_GRAYSCALE)
        both = stand.there(follow(whole.portrait(x, stand, v), heads.whole().faces, cams[v], area))
        for p, part in zip(np.split(both, [len(whole.head.p)]), ("head", "body")):
            shape = heads.Shape(part)
            p.astype(np.float32).tofile(home / f"shape/posed_{v}_{part}.bin")
            (clay.normals(p, shape.faces) * clay.facing(p, shape.faces)).astype(np.float32).tofile(home / f"shape/posed_{v}_{part}_normals.bin")
    (home / "shape/pose.json").write_text(json.dumps({v: dict(zip(FREE, x.round(2).tolist())) for v, (x, _) in found.items()}, indent=1) + "\n")
    if not ue.main("posed", who, f"VIEWS={','.join(cams)}"):
        raise SystemExit("the posed meshes could not be written")


if __name__ == "__main__":
    main(*sys.argv[1:])
