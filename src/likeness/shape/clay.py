"""Cameras, and a small renderer that says for every pixel which triangle lies there.

This is the one place that says what a pixel is: its number counts from its MIDDLE, so the first pixel's middle is 0. Unreal counts from the corner; whoever hands a camera to Unreal turns it by half a pixel there.
Lengths in cm: +X to the right in a front picture, +Y out of the face, +Z up. A camera is {yaw, pitch, roll, zoom, size, mid, at}; yaw 0 looks into the face, +90 sees his left side (he looks to the left in the picture).
"""
import numpy as np
from likeness import native


def axes(cam):
    """The camera's right, down and forward, as rows."""
    y, p, r = np.radians([cam["yaw"], cam.get("pitch", 0.0), cam.get("roll", 0.0)])
    ahead = np.array([-np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)])          # yaw 0 looks along -Y, into the face
    right = np.array([-np.cos(y), np.sin(y), 0.0]) * -1.0                                    # his left is on the right of the picture
    down = np.cross(ahead, right)
    down = down if down[2] < 0 else -down
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * right + s * down, -s * right + c * down, ahead])


def seen(cam, p):
    """Picture places (x, y) and distance of points."""
    q = (np.asarray(p) - np.asarray(cam["at"])) @ axes(cam).T
    return np.asarray(cam["mid"]) + cam["zoom"] * q[..., :2] / q[..., 2:3], q[..., 2]


def orbit(yaw, about, far, zoom, size, mid=None, pitch=0.0, roll=0.0):
    """A camera that looks at a point from a distance."""
    cam = dict(yaw=yaw, pitch=pitch, roll=roll, zoom=zoom, size=size, mid=mid or [size[0] / 2, size[1] / 2])
    cam["at"] = (np.asarray(about) - axes({**cam})[2] * far).tolist()
    return cam


def raster(cam, p, faces, chunk=4_000_000):
    """For every pixel the nearest triangle (-1: none), its weights and its distance."""
    xy, z = seen(cam, p)
    return fill(xy[faces], z[faces], cam["size"], chunk)


def fill(xy, z, size, chunk=4_000_000):
    """The same for triangles (n, 3, 2) that are flat already, such as the picture map."""
    if native.ENABLED:
        return native.raster(xy, z, size)
    w, h = size
    a, b, c = (xy[:, i] for i in range(3))
    za, zb, zc = (z[:, i] for i in range(3))
    low = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    high = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = (high[:, 0] >= 0) & (low[:, 0] < w) & (high[:, 1] >= 0) & (low[:, 1] < h) & (np.abs(area) > 1e-9) & (np.minimum(np.minimum(za, zb), zc) > 1)
    span = np.maximum(high - low + 1, 1).max(1)
    depth, face, weight = np.full(w * h, np.inf), np.full(w * h, -1), np.zeros((w * h, 3))
    order = np.flatnonzero(good)
    order = order[np.argsort(span[order])]
    start = 0
    while start < len(order):
        s = span[order[start]]
        side = max(int(np.ceil(s * 1.25)), 2)
        end = min(np.searchsorted(span[order], side, "right"), start + max(1, chunk // (side * side)))
        ids = order[start:end]
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        px = low[ids, 0][:, None] + gx.ravel()[None]
        py = low[ids, 1][:, None] + gy.ravel()[None]
        A, C, D = a[ids], b[ids] - a[ids], c[ids] - a[ids]
        dx, dy = px - A[:, 0:1], py - A[:, 1:2]
        wb = (dx * D[:, 1:2] - dy * D[:, 0:1]) / area[ids][:, None]
        wc = (C[:, 0:1] * dy - C[:, 1:2] * dx) / area[ids][:, None]
        wa = 1 - wb - wc
        inside = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        t, k = np.nonzero(inside)
        spot = py[t, k] * w + px[t, k]
        iz = wa[t, k] / za[ids[t]] + wb[t, k] / zb[ids[t]] + wc[t, k] / zc[ids[t]]
        d = 1 / iz
        sort = np.lexsort((d, spot))
        spot, d, t, k = spot[sort], d[sort], t[sort], k[sort]
        first = np.ones(len(spot), bool)
        first[1:] = spot[1:] != spot[:-1]
        spot, d, t, k = spot[first], d[first], t[first], k[first]
        near = d < depth[spot]
        spot, d, t, k = spot[near], d[near], t[near], k[near]
        depth[spot], face[spot] = d, ids[t]
        weight[spot] = np.stack([wa[t, k] / za[ids[t]], wb[t, k] / zb[ids[t]], wc[t, k] / zc[ids[t]]], 1) * d[:, None]
        start = end
    return face.reshape(h, w), weight.reshape(h, w, 3), depth.reshape(h, w)


def normals(p, faces):
    """Smooth, pointing outwards. Points in the same place share theirs, so the seams of the picture map do not show."""
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    _, same = np.unique(np.round(p, 4), axis=0, return_inverse=True)
    same = same.ravel()
    total = np.zeros((same.max() + 1, 3))
    for i in range(3):
        np.add.at(total, same[faces[:, i]], n)
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    return total[same]


def facing(p, faces):
    """+1 if the triangles' own normals point outwards, -1 if inwards."""
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    mid = p[faces].mean(1)
    return 1.0 if ((mid - mid.mean(0)) * n).sum() > 0 else -1.0


def draw(cam, p, shape, light=(-0.35, 0.75, 0.55), tint=None):
    """Grey clay, 8 bit. tint: {kind: shade}."""
    face, weight, _ = raster(cam, p, shape.faces)
    n = normals(p, shape.faces) * facing(p, shape.faces[np.isin(shape.kinds, [0])] if (shape.kinds == 0).any() else shape.faces)
    out = np.full((*face.shape, 3), 40.0)
    hit = face >= 0
    m = (n[shape.faces[face[hit]]] * weight[hit][..., None]).sum(1)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    key = np.asarray(light) / np.linalg.norm(light)
    eye = -axes(cam)[2]
    shade = 0.12 + 0.62 * np.clip(m @ key, 0, None) + 0.26 * np.clip(m @ eye, 0, None)
    base = np.ones(hit.sum())
    for kind, dark in (tint or {}).items():
        base[shape.kinds[face[hit]] == kind] = dark
    out[hit] = np.clip(255 * (shade * base) ** (1 / 1.6), 0, 255)[:, None]
    return out.astype(np.uint8), face, weight


