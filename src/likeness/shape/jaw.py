"""Recenter trustworthy jaw outline samples on a nearby visible photograph edge."""

import numpy as np

# The lower arc of the 106-point detector, from each jaw angle to the chin.
ARC = (14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32, 31, 30)


def crossings(image, points, normal):
    """Bilinear profiles projected onto the local inside-to-outside colour contrast."""
    q = points[:, None] + normal[:, None] * np.arange(-6, 7)[None, :, None]
    x, y = np.floor(q).astype(int).transpose(2, 0, 1)
    a, b = (q - np.floor(q)).transpose(2, 0, 1)[..., None]
    row0 = (1 - a) * image[y, x] + a * image[y, x + 1]
    row1 = (1 - a) * image[y + 1, x] + a * image[y + 1, x + 1]
    rgb = (1 - b) * row0 + b * row1
    bg = rgb[:, -2:].mean(1)
    step = rgb[:, :2].mean(1) - bg
    norm2 = (step**2).sum(1)
    level = ((rgb - bg[:, None]) * step[:, None]).sum(2) / np.maximum(1, norm2[:, None])
    ix = np.arange(len(points))
    # One steep transition, stable endpoints and no competing large gradient.
    diff = np.diff(level)
    j = (level < 0.5).argmax(1)
    drop = -diff[ix, j - 1]
    good = (norm2 >= 32**2) & (drop >= 0.18) & (diff.max(1) < 0.15)
    good &= ((level[:, 1:] < 0.5) != (level[:, :-1] < 0.5)).sum(1) == 1
    good &= np.abs(level[:, :2] - 1).max(1) <= 0.10
    good &= np.abs(level[:, -2:]).max(1) <= 0.10
    offset = j - 6 - (0.5 - level[ix, j]) / np.maximum(drop, 1e-9)
    return np.where(good, offset, np.nan)


def recenter(image, line, normals, marks, sure, px, yaw):
    """Adjust either way only with local consensus. No changes to ears, lips or neck."""
    h, w = image.shape[:2]
    keeps = (line > 6).all(1) & (line < [w - 7, h - 7]).all(1)
    keeps &= np.linalg.norm(normals, axis=1) > 0.5
    keeps &= np.asarray(sure) >= 0.8
    # Use only the visible half on profiles. A sudden turn toward the neck or
    # toward a lip must not pick up the displacement of the jaw.
    path = ARC[10:] if yaw >= 45 else ARC[:11] if yaw <= -45 else ARC
    arc = marks[list(path)]
    tangent = np.gradient(arc, axis=0)
    facing = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    facing /= np.maximum(1e-9, np.linalg.norm(facing, axis=1, keepdims=True))
    dist = np.linalg.norm(line[:, None] - arc, axis=2)
    nearest = dist.argmin(1)
    keeps &= (normals * facing[nearest]).sum(1) >= 0.8
    nearby = dist.min(1)
    ids = np.flatnonzero(keeps & (nearby <= 1.1 * px))
    adjusted = line.astype(float, copy=True)
    if len(ids) < 3:
        return adjusted
    offset = np.full(len(line), np.nan)
    offset[ids] = crossings(image, line[ids], normals[ids])
    cap = min(3.5, 0.14 * px)
    for i in ids:
        if not abs(offset[i]) <= cap:
            continue
        window = slice(max(0, i - 2), i + 3)
        values = offset[window]
        near = np.linalg.norm(line[window] - line[i], axis=1) <= 0.8 * px
        close = values[near & (np.abs(values - offset[i]) <= 0.75) & (np.abs(values) <= cap)]
        if len(close) >= 3:
            adjusted[i] += np.median(close) * normals[i]
    return adjusted


def displace(points, skin, samples):
    """Diffuse bounded local pulls on the fitted surface, leaving cameras and identity fixed."""
    # A unit zero-displacement prior fades sparse, isolated constraints.
    support = points[skin]
    total = np.ones(len(skin))
    delta = np.zeros_like(support)
    for center, shift in samples:
        rel = support - center
        r2 = np.einsum("ij,ij->i", rel, rel) / 1.4**2
        k = np.flatnonzero(r2 < 1)
        weight = (1 - r2[k]) ** 3
        total[k] += weight
        delta[k] += weight[:, None] * shift
    adjusted = points.copy()
    adjusted[skin] += delta / total[:, None]
    return adjusted


def adjust(points, skin, views, cameras, pairs):
    """Reuse visible edge matches from the converged fit. Never push past the photograph."""
    from likeness.shape import clay

    samples = []
    for view, cam in zip(views, cameras):
        if view.name not in pairs or not np.any(view.jaw):
            continue
        ids, edge = pairs[view.name]
        mid = points[edge].mean(axis=1)
        xy, z = clay.seen(cam, mid)
        axes = clay.axes(cam)[:2]
        for k, i in enumerate(ids):
            offset = view.jaw[i]
            if not offset:
                continue
            normal = view.out[i]
            gap = (view.line[i] - xy[k]) @ normal + offset
            if gap * offset <= 0:
                continue
            step = min(abs(gap), abs(offset)) * z[k] / cam["zoom"]
            samples.append((mid[k], (normal @ axes) * (np.sign(offset) * min(0.14, step))))
    return displace(points, skin, samples) if samples else points
