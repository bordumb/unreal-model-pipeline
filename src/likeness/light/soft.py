"""How soft light from every side falls on a head, folds and shadows included, and which light a photo was taken in.

Light is nine numbers: how bright it is all round, from left, front and above, and four finer patterns. For each pixel `reach` says how much of each arrives there, so a photo's light is one small sum to solve.
"""
import cv2
import numpy as np

from likeness.shape import clay, heads
from likeness import native

FINE = 12.0                                    # shadow map, pixels per cm
EYE, FACE = np.array([3.4, 9.5, 179.3]), 5.0    # on the average head: the middle of an eye; in front of this is the face


def patterns(d):
    x, y, z = d.T
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def crop(cam, box):
    """The same camera for a part of the picture."""
    x0, y0, x1, y1 = box
    return {**cam, "mid": [cam["mid"][0] - x0, cam["mid"][1] - y0], "size": [x1 - x0, y1 - y0]}


def reach(cam, p, shape, many=120):
    """(h, w, 9) light that arrives, the triangle in each pixel, its weights, its distance."""
    face, weight, far = clay.raster(cam, p, shape.faces)
    hit = face >= 0
    f, w = shape.faces[face[hit]], weight[hit][..., None]
    n = clay.normals(p, shape.faces) * clay.facing(p, shape.faces[shape.kinds == heads.SKIN])
    at, n = (p[f] * w).sum(1), (n[f] * w).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    k = np.arange(many) + 0.5
    down, round_ = np.arccos(1 - 2 * k / many), np.pi * (1 + 5 ** 0.5) * k
    if native.ENABLED:
        directions = np.stack([np.cos(round_) * np.sin(down), np.sin(round_) * np.sin(down), np.cos(down)], 1)
        full = np.zeros((*face.shape, 9))
        full[hit] = native.harmonics(p, shape.faces, at, n, directions, FINE)
        return full, face, weight, far
    out = np.zeros((hit.sum(), 9))
    for d in np.stack([np.cos(round_) * np.sin(down), np.sin(round_) * np.sin(down), np.cos(down)], 1):
        a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        flat = np.stack([p @ a, p @ b], 1)
        low = flat.min(0) - 0.2
        flat = (flat - low) * FINE
        size = (flat.max(0) + 4).astype(int)
        depth = clay.fill(flat[shape.faces], (100 - p @ d)[shape.faces], size.tolist())[2]
        off = at + n * 0.06                                                                     # a little above the skin, or it would shade itself
        i = np.clip(np.round((np.stack([off @ a, off @ b], 1) - low) * FINE).astype(int), 0, size - 1)
        out += (np.clip(n @ d, 0, None) * (100 - off @ d < depth[i[:, 1], i[:, 0]] + 0.03))[:, None] * patterns(d[None])
    full = np.zeros((*face.shape, 9))
    full[hit] = out * 4 * np.pi / many
    return full, face, weight, far


def bare(shape, face, weight):
    """Where skin is nearly always bare and of one colour: forehead, nose and upper cheeks, without the eyes."""
    q, kind, hit = np.zeros((*face.shape, 3)), np.full(face.shape, -1), face >= 0
    q[hit] = (heads.basis()[0][shape.faces[face[hit]]] * weight[hit][..., None]).sum(1)
    kind[hit] = shape.kinds[face[hit]]
    x, y, z = np.moveaxis(q, -1, 0)
    eye = (np.abs(np.abs(x) - EYE[0]) < 2.6) & (np.abs(z - EYE[2] - 0.6) < 2.4)
    good = (kind == heads.SKIN) & (y > FACE) & (z > EYE[2] - 4.2) & (z < EYE[2] + 5.5) & ~eye
    return cv2.erode(good.astype(np.uint8), np.ones((5, 5))) > 0


def light(picture, cam, p, shape):
    """The light the photo may have been taken in: [as its bare skin says, the same from all sides]. picture: one channel, linear; it is read at half size.
    From the side there is often too little bare skin to be sure of the first, and the photo rules ask for the second: whoever uses this tries both and keeps what fits."""
    small = cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    half = {**cam, "zoom": cam["zoom"] / 2, "mid": [(m + 0.5) / 2 - 0.5 for m in cam["mid"]], "size": [small.shape[1], small.shape[0]]}
    got, face, weight, _ = reach(half, p, shape, 60)
    good = bare(shape, face, weight)
    y = cv2.GaussianBlur(small, (0, 0), 2)[good]
    a = np.stack([cv2.GaussianBlur(got[..., j], (0, 0), 2)[good] for j in range(9)], 1)
    lamps = []
    for even in (1e-3, 5.0):
        much = np.ones(len(y))
        for _ in range(12):                                                                      # spots, hair and shine count less each time
            lamp = np.linalg.solve((a * much[:, None]).T @ a + np.diag([1e-3] + [even] * 8) * len(y), (a * much[:, None]).T @ y)
            gap = y - a @ lamp
            much = 1 / (1 + (gap / (1.5 * np.median(np.abs(gap)) + 1e-6)) ** 2)
        lamps.append(lamp)
    return lamps
