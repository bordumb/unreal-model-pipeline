"""Keep the photographed fringe beneath tied hair open, including the air below a knot."""

import time

import numpy as np

from likeness import native
from likeness.photos import areas
from likeness.hair.ground import step


def exposure(v, knot, *, geometry=False):
    """Estimate exposed skin or wall along the back edge below a dark knot."""
    if knot is None or v.name != "side":
        return None
    y, x = np.where(knot.shown)
    if not len(x):
        return None
    centre = (int(x.min()) + int(x.max())) // 2
    low, high = int(y.min()), int(y.max())
    radius = (high - low) // 2
    h, w = v.far.shape
    first = max(0, high - radius // 2)
    last = min(h, high + 2 * radius)
    if first >= last or radius < 0.75 * v.near:
        return None
    edge = v.far[first:last] < 1e4
    sign = 1 if centre > w // 2 else -1
    rear = w - 1 - edge[:, ::-1].argmax(1) if sign == 1 else edge.argmax(1)
    d = (np.arange(w)[None] - rear[:, None]) * sign / v.near
    delta = (centre - np.arange(w)[None]) * sign
    area = v.area[first:last]
    im = v.colour[first:last]
    wall = im[
        (area == areas.WALL)
        & ~edge
        & (d > 0.5)
        & (delta > -radius)
        & (delta < 2 * radius)
    ]
    if len(wall) < v.near**2:
        return None
    back = np.median(wall, axis=0)
    # Require one stable neutral background, dark hair contrasting with it and
    # measured bare skin next to this neck. Clothing or a bright knot abstains.
    ink = np.median(v.colour[y, x], axis=0)
    if (
        back.mean() < 0.09
        or np.ptp(back) > 0.13 * back.mean()
        or np.median(np.abs(wall - back)) > 0.08 * back.mean()
        or ink.mean() > 0.20 * back.mean()
    ):
        return None
    warm = im[:, :, 0] - im[:, :, 2] > 0.25 * im.mean(2)
    skin = (area == areas.SKIN) & edge & (d > -3.5) & (d < -1.6) & warm
    # Reject ambiguous neck rows (e.g. a garment) and over-bright streaks.
    skin &= im.mean(2) > 0.30 * v.bare[first:last].mean(2)
    rows = (skin.sum(1) > 0.55 * v.near) & ((centre - rear) * sign > 0.75 * v.near)
    reach = rows[:, None] & (d > -2) & (delta > 0)
    neutral = np.ptp(im, axis=2) < 0.24 * im.mean(2)
    valid = reach & ((neutral & (d > -0.55)) | (warm & edge))
    bare = np.where(neutral[:, :, None], back, v.bare[first:last])
    # All three channels must support transmission. A single bright channel
    # cannot cut a hole. A continuous run below rejects isolated glints.
    amount = np.min((im - ink) / np.maximum(0.04, bare - ink), axis=2)
    valid &= im.mean(2) < 1.12 * bare.mean(2)
    through = np.where(valid, np.clip((amount - 0.04) / 0.96, 0, 1), 0)
    run = max(1, round(0.22 * v.near))
    supported = np.zeros_like(through)
    for offset in range(1, run + 1):
        supported[:-offset] += through[offset:] / run
    through *= step(supported, 0.025, 0.16)
    through *= step(d, -2.0, -1.0) * step(delta, 0, 0.35 * radius)
    if not np.any(through):
        return None
    mask = np.zeros_like(v.far, dtype=np.float32)
    # At grazing angles both the projected neck outline and the unseen UV
    # are uncertain. Leave the main veil over skin and taper into free air.
    mask[first:last] = (
        through * (0.16 + 0.84 * step(d, -0.12, 0.38)) if geometry else through
    )
    return mask


def _free(paths, knot, ids, drift):
    """Grow short, unbound fibres in small tufts. Their ends never aim at the tie."""
    root = paths[:, 0]
    # Neighbouring roots share a bend and length, with independent stray tips.
    # Use reproducible 32-bit fractional draws without consuming the groom RNG.
    cell = np.floor(root / 0.34).astype(np.int64)
    key = cell @ np.array([73856093, 19349663, 83492791])

    def draw(x, scale):
        return ((x * scale + 1013904223) % 2**32) / 2**32

    tuft = draw(key, 2654435761)
    length = 0.70 + 1.34 * tuft + 0.60 * draw(ids, 3266489917)
    length = np.minimum(length, 0.60 * np.linalg.norm(knot.mid - root, axis=1))
    side = draw(key, 2246822519) - 0.5
    scatter = draw(ids, 1597334677) - 0.5
    relax = drift * (0.42 + 0.77 * draw(ids, 3144134277))
    t = np.linspace(0, 1, paths.shape[1])[None, :]
    # A follicle can grow several baby hairs. Vary the amount each falls
    # back under gravity, independently from the direction shared by the tuft.
    backward = (
        (0.28 + 0.23 * tuft + 0.35 * scatter)[:, None]
        + 0.50 * t
        - (0.16 + 0.18 * tuft[:, None]) * t * t
    )
    up = 0.91 - (0.10 + relax[:, None]) * t * t
    cross = 0.15 * np.sign(root[:, 0, None]) + drift * (
        0.40 * side[:, None] + 0.56 * scatter[:, None] * t
    )
    delta = np.stack([cross, -backward, up], axis=2) * (t * length[:, None])[..., None]
    # The fitted knot may bulge far past its nominal radius. Check the
    # deformed surface over the whole curl, staggering the near misses.
    room = 1.06 + 0.12 * draw(ids, 668265263)
    for _ in range(7):
        short = knot.deep(root[:, None] + delta).min(1) < room
        if not short.any():
            break
        delta[short] *= 0.79
    return root[:, None] + delta


def thin(comb, bundles):
    """Thin complete strands once, before clearance and pose splitting. Preserve the flyaway layer."""
    if not bundles or not comb.ground.knot or "side" not in comb.views:
        return bundles
    start = time.monotonic_ns()
    view = comb.views["side"]
    mask = exposure(view, comb.ground.knot, geometry=True)
    if mask is None:
        return bundles
    out = list(bundles)
    top = np.where(mask)[0].min()
    # Test a small neighbourhood as well as the centreline. Closely spaced
    # samples can otherwise thread between bright wisps in the photograph.
    import cv2

    size = max(1, round(0.20 * view.near))
    escape = cv2.dilate(
        exposure(view, comb.ground.knot), np.ones((2 * size + 1,) * 2, np.uint8)
    )
    for layer, (p, width, colour) in enumerate(bundles[:2]):
        held = comb.in_views(p)["side"]
        strength = np.zeros(len(p))
        visible = np.zeros(len(p))
        for flip in (1, -1):
            xy, z = view.at(held * [flip, 1, 1])
            present = xy[..., 1].max(1) >= top - 1
            if not present.any():
                continue
            here, depth = xy[present], z[present]
            score = strength[present]
            loose = visible[present]
            for offset in (0, 0.33, 0.66):
                at = here[:, :-1] + np.diff(here, axis=1) * offset
                along = depth[:, :-1] + np.diff(depth, axis=1) * offset
                seen = along < view.read(view.far, at, 1e5) + 0.1
                score = np.maximum(score, (view.read(mask, at) * seen).max(1))
                loose = np.maximum(loose, (view.read(escape, at) * seen).max(1))
            strength[present] = score
            visible[present] = loose
        share = (1 - step(strength, 0.035, 0.50)) ** (5 if layer else 2)
        if not layer:
            share = np.maximum(share, 0.32 + 0.21 * (1 - strength))
        low = visible > 0.08
        share[low] = 0 if layer else 0.94 - 0.26 * strength[low]
        draw = ((np.arange(len(p)) * 2654435761 + 12345) % 2**32) / 2**32
        take = draw < share
        ids = np.flatnonzero(take)
        # Group fine hairs at a shared root without duplicating a hair
        # along its whole length. Keep the ordinary gathered fibres intact.
        copies = 1 + np.where(low[ids], 2 + (draw[ids] < 0.38), 0)
        ids = np.repeat(ids, copies)
        escaped = low[ids]
        strands = p[ids].copy()
        fine = (
            np.ones(len(ids)) if layer else 1 - 0.32 * step(strength[ids], 0.06, 0.55)
        )
        if escaped.any():
            offset = np.arange(len(ids)) - np.repeat(np.cumsum(copies) - copies, copies)
            seeds = ids[escaped] + offset[escaped] * 104729
            strands[escaped] = _free(
                strands[escaped], comb.ground.knot, seeds, comb.traits.drift
            )
            fine[escaped] *= 0.56
        # Subtler changes in opacity keep the original knot anchors.
        sweep = np.flatnonzero((visible[ids] > 0.015) & ~escaped)
        if len(sweep) and not layer:
            paths = strands[sweep]
            arc = np.linalg.norm(np.diff(paths, axis=1), axis=2).cumsum(1)
            height = np.clip(paths[:, -1, 2] - paths[:, 0, 2], 0, None)
            lift = np.minimum(0.68, 0.21 * height) * step(
                visible[ids][sweep], 0.015, 0.08
            )
            bend = step(arc, 0, 1.35) * step(
                arc / np.maximum(arc[:, -1:], 0.01), 1.0, 0.3
            )
            strands[sweep, 1:, 2] += lift[:, None] * bend
        keep = np.ones(len(ids), bool)
        if escaped.any():
            free = strands[escaped]
            keep[escaped] = (comb.ground.knot.deep(free).min(1) > 1.04) & (
                np.linalg.norm(free[:, -1] - free[:, 0], axis=1) > 0.32
            )
        out[layer] = (
            strands[keep],
            np.broadcast_to(width, len(p))[ids[keep]] * fine[keep],
            colour[ids[keep]],
        )
        native.record(
            f"hair.nape.{layer}",
            start,
            kept=int(keep.sum()),
            total=len(p),
            escaped=int(escaped[keep].sum()),
        )
        start = time.monotonic_ns()
    return out
