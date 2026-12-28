"""Measures how far a render is from the photo it copies. Everything is read from the two finished pictures alone.

It never asks the scripts that made the render where something should be: a fault in their counting would then hide here as well.
Pictures are arrays (rows, columns, 3) from 0 to 255 of the same size. Lengths are pixels of the photo.
"""
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label, map_coordinates, median_filter

REACH = 8            # px looked at to both sides of an edge
CONTRAST = 25        # of 255: less than this between him and the wall, and nobody can say where the edge is


def linear(im):
    v = np.asarray(im, float) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def wall_of(photo):
    """The wall as it would be without him, from the two upper corners."""
    h, w = photo.shape[:2]
    k = max(8, w // 25)
    return np.median(np.concatenate([photo[:k, :k].reshape(-1, 3), photo[:k, -k:].reshape(-1, 3)]), 0)


def person(photo, wall):
    """Where he is: everything that the wall does not reach from the upper edge."""
    away = np.abs(gaussian_filter(photo, (0.7, 0.7, 0)) - wall).max(-1)
    parts, _ = label(away < 9)
    outside = np.isin(parts, np.unique(parts[0])[1:] if parts[0].min() == 0 else np.unique(parts[0]))
    parts, n = label(binary_fill_holes(~outside))
    return parts == np.bincount(parts.ravel())[1:].argmax() + 1 if n else np.zeros(photo.shape[:2], bool)


def shift(photo, render, where):
    """How far the render has to move (right, down) to lie on the photo best."""
    a, b = (gaussian_filter(p.mean(-1), 1.0) for p in (photo, render))
    move = np.zeros(2)
    rows, cols = np.nonzero(where)
    for _ in range(6):
        now = map_coordinates(b, [rows - move[1], cols - move[0]], order=3, mode="nearest")
        gx = map_coordinates(np.gradient(b, axis=1), [rows - move[1], cols - move[0]], order=1, mode="nearest")
        gy = map_coordinates(np.gradient(b, axis=0), [rows - move[1], cols - move[0]], order=1, mode="nearest")
        off = a[rows, cols] - now
        keep = np.abs(off) <= np.percentile(np.abs(off), 95)          # what is simply painted differently has no say
        grid = np.stack([gx, gy], 1)[keep]
        move -= np.linalg.lstsq(np.c_[grid, np.ones(len(grid))], off[keep], rcond=None)[0][:2]
    return move


def edge(photo, render, him):
    """Across his edge, every few pixels: (x, y, how far the render lies further out, width of the edge in the photo, in the render). Only where the photo has a clear edge."""
    h, w = him.shape
    depth = distance_transform_edt(him) - distance_transform_edt(~him)
    smooth = gaussian_filter(depth, 2.5)
    rim = him & binary_dilation(~him)
    rim[:REACH + 2] = rim[-REACH - 2:] = False
    rim[:, :REACH + 2] = rim[:, -REACH - 2:] = False
    y, x = np.nonzero(rim)
    y, x = y[::3], x[::3]
    gy, gx = np.gradient(smooth)
    out = -np.stack([gx[y, x], gy[y, x]], 1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    t = np.linspace(-REACH, REACH, 16 * REACH + 1)
    px, py = x[:, None] + out[:, 0:1] * t, y[:, None] + out[:, 1:2] * t
    clear = photo_contrast(photo, px, py, t) >= CONTRAST
    places, widths = [], []
    for im in (photo, render):
        light = linear(im)
        line = np.stack([map_coordinates(light[..., i], [py, px], order=1, mode="nearest") for i in range(3)], -1)
        inner, outer = np.median(line[:, (t > -6) & (t < -3)], 1), np.median(line[:, t > 6], 1)
        way = inner - outer
        share = ((line - outer[:, None]) * way[:, None]).sum(-1) / np.maximum((way ** 2).sum(-1), 1e-12)[:, None]          # 1 is him, 0 is the wall
        places.append(last(share, 0.5, t))
        widths.append((last(share, 0.25, t) - last(share, 0.75, t)))
    good = clear & np.isfinite(places[0]) & np.isfinite(places[1]) & np.isfinite(widths[0]) & np.isfinite(widths[1])
    return np.stack([x, y, places[1] - places[0], widths[0], widths[1]], 1)[good], float(clear.mean()) if len(clear) else 0.0


def photo_contrast(photo, px, py, t):
    line = np.stack([map_coordinates(photo[..., i], [py, px], order=1, mode="nearest") for i in range(3)], -1)
    return np.abs(np.median(line[:, (t > -6) & (t < -3)], 1) - np.median(line[:, t > 6], 1)).max(-1)


def last(share, level, t):
    """From the inside outwards: where the share falls below a level for good."""
    over = share >= level
    i = over.shape[1] - 1 - over[:, ::-1].argmax(1)
    ok = over.any(1) & (i < over.shape[1] - 1)
    i = np.minimum(i, over.shape[1] - 2)
    r = np.arange(len(i))
    a, b = share[r, i], share[r, i + 1]
    return np.where(ok, t[i] + (a - level) / np.maximum(a - b, 1e-9) * (t[1] - t[0]), np.nan)


def holes(photo, render, wall):
    """Pixels inside the render's own outline that have the colour of the wall where the photo has none of it: the wall shines through.
    Second: the share of his edge where this can be told at all. Dark hair before a black wall looks like the wall by itself."""
    depth = distance_transform_edt(person(render, wall))
    near = (depth > 1) & (depth < 14)
    around = np.stack([median_filter(photo[..., i], 7) for i in range(3)], -1)
    can = near & (np.abs(around - wall).max(-1) > 40)
    return can & (np.abs(render - wall).max(-1) < 12) & (np.abs(photo - wall).max(-1) > 25), float(can.sum() / max(near.sum(), 1))


def colour(photo, render, where):
    return float(np.abs(photo - render).mean(-1)[where].mean())


def eyes(photo, render, spots, r):
    """Colour difference in and around the eyes, as a share of their own brightness."""
    h, w = photo.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    out = []
    for x, y in spots:
        in_eye = ((xx - x) / r) ** 2 + ((yy - y) / (0.5 * r)) ** 2 < 1
        a, b = linear(photo)[in_eye], linear(render)[in_eye]
        out.append(float(np.abs(a - b).mean() / max(a.mean(), 1e-6)))
    return max(out) if out else float("nan")
