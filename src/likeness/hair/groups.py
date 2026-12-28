"""Recover glimpses of skin between neighbouring locks without treating highlights as holes."""

import ctypes as C
import os
import time

import cv2
import numpy as np

from likeness import native

ENABLED = os.environ.get("FRINGE") == "groups"


def _exposure(centre, flank, skin):
    """Fraction of exposed skin supported by the colour change from one flanking lock.

    Work in linear light. A neutral reflection adds the same amount to each channel.
    Removing the mean before taking the dot product cancels it. Require the brightness
    to move toward the skin too, and reject a change explained by the lock's own hue.
    """
    toward, change = skin - flank, centre - flank
    value, light = toward.mean(1), change.mean(1)
    chroma, signal = toward - value[:, None], change - light[:, None]
    power = np.sum(chroma * chroma, axis=1)
    share = np.sum(change * chroma, axis=1) / np.maximum(power, 1e-6)
    expected = value * share
    valid = (power > 0.0025) & (share > 0.009) & (light * expected > 0)
    valid &= np.abs(light) > 0.45 * np.abs(expected)
    valid &= share * share * power > 0.8 * np.sum(signal * signal, axis=1)
    pigment = flank - flank.mean(1, keepdims=True)
    valid &= np.abs(np.sum(pigment * chroma, axis=1)) < np.sqrt(power) * (
        0.002 + 0.23 * flank.mean(1)
    )
    return np.where(valid, share, 0.0)


def _reference(view, valid):
    y, x = np.where(valid & (np.abs(view.grain) > 0.18))
    angle = np.angle(view.grain[y, x]) * 0.5
    c, s = np.cos(angle), np.sin(angle)
    h, w = valid.shape

    def sample(across, along):
        i = x + np.rint(view.near * (along * c - across * s)).astype(int)
        j = y + np.rint(view.near * (along * s + across * c)).astype(int)
        inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        i, j = np.where(inside, i, x), np.where(inside, j, y)
        return view.colour[j, i], inside & valid[j, i]

    def strip(offset):
        mid, seen = sample(offset, 0)
        first, a = sample(offset, -0.13)
        last, b = sample(offset, 0.13)
        return 0.25 * (first + last + 2 * mid), seen & a & b

    centre, kept = strip(0)
    skin = view.bare[y, x]

    def side(offset):
        flank, seen = strip(offset)
        return np.where(seen, _exposure(centre, flank, skin), 0)

    # Probe across the local grain in cm. Require a darker (or fairer) lock on
    # both sides at the same spacing, rather than extending the forehead edge.
    gaps = np.maximum.reduce(
        [np.minimum(side(-d), side(d)) for d in (0.24, 0.54, 0.85)]
    )
    result = np.zeros(valid.shape, np.float32)
    weight = np.clip((np.abs(view.grain[y, x]) - 0.18) / 0.22, 0, 1)
    result[y, x] = kept * np.minimum(gaps, 0.14) * weight
    return result


def openings(view):
    """Small, bounded gaps only on visible skin under otherwise opaque hair."""
    start = time.monotonic_ns()
    valid = (view.far < 1e4) & (view.clear > 0) & (view.hair > 0) & (view.cover > 0.88)
    api = native.library() if native.ENABLED else None
    if api is not None and hasattr(api, "ll_partings"):
        h, w = valid.shape
        image = np.ascontiguousarray(view.colour, np.float64)
        skin = np.ascontiguousarray(view.bare, np.float32)
        grain = np.ascontiguousarray(view.grain, np.complex128)
        if (
            image.shape != (h, w, 3)
            or skin.shape != image.shape
            or grain.shape != (h, w)
        ):
            raise ValueError("inconsistent lock measurements")
        result = np.empty((h, w), np.float32)
        api.ll_partings.argtypes = [C.c_int, C.c_int, C.c_double] + [C.c_void_p] * 5
        native.check(
            api.ll_partings(
                w, h, view.near, *map(native.ptr, (image, skin, grain, valid, result))
            )
        )
        path = "cpu"
    else:
        result = _reference(view, valid)
        path = "numpy"
    native.record(
        "hair.partings", start, placement=path, pixels=int(np.count_nonzero(result))
    )
    return result


def separate(comb, bundles):
    """Check long fibre spans that can bridge a part missed by root and knot samples."""
    if not bundles:
        return bundles
    from likeness.hair.ground import step

    masks = {name: openings(view) for name, view in comb.views.items()}
    out = list(bundles)
    for layer, (p, width, colour) in enumerate(bundles[:2]):
        start = time.monotonic_ns()
        strength = np.zeros(len(p))
        for name, held in comb.in_views(p).items():
            view, mask = comb.views[name], masks[name]
            if not np.any(mask > 0.02):
                continue
            # Sunlight also needs a path between locks. Probe beside the
            # camera ray in confident parts only, preserving a soft boundary.
            radius = max(1, round(0.10 * view.near))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = np.maximum(mask, cv2.dilate(mask, kernel) * 0.68)
            xy, z = view.at(held)
            # Sample the exported chord, not the unsimplified curve. Ignore
            # hidden lengths and require a strong two-sided opening.
            delta, dz = np.diff(xy, axis=1), np.diff(z, axis=1)
            for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
                at = xy[:, :-1] + t * delta
                score = view.read(mask, at)
                i, j = np.where(score > 0.02)
                seen = z[i, j] + t * dz[i, j] < view.read(view.far, at[i, j]) + 0.1
                np.maximum.at(strength, i[seen], score[i[seen], j[seen]])
        # A wide backing tube covers several fibres. Retain enough fine
        # crossings that the part stays soft across both views.
        weight = step(strength, 0.02, 0.054)
        draw = ((np.arange(len(p)) * 2246822519 + 374761393) % 2**32) / 2**32
        take = draw >= (0.96 if layer else 0.66) * weight
        out[layer] = p[take], np.broadcast_to(width, len(p))[take], colour[take]
        native.record(
            f"hair.separate.{layer}", start, kept=int(take.sum()), total=len(p)
        )
    return out


def boundary(view, tone, cover, paint, opening):
    """Keep near-opaque shafts from amplifying tiny matte changes into brown bands."""
    if view.name != "front":
        return paint
    from likeness.hair.ground import step

    # The inferred backing has gain 1/(1-.97) at saturation. At the
    # hairline, strand survival alone is a poor estimate of what crosses
    # the pixel. Bring the backing toward the measured linear-light mixture.
    near = cv2.GaussianBlur(view.cover.astype(np.float32), (0, 0), 0.42 * view.near)
    y, x = np.where(
        (near < 0.995) & (cover > 0.78) & (view.clear > 0) & (view.far < 1e4)
    )
    bare, colour = view.bare[y, x], view.colour[y, x]
    delta = bare - tone
    ratio = ((colour - tone) * delta).sum(1) / np.maximum(1e-4, (delta * delta).sum(1))
    skin = np.clip(ratio, 0, 1)
    # Bright neutral sheen inside dark hair cannot count as clear skin.
    skin = np.minimum(skin, 1 - cover[y, x] + 0.012)
    trust = step(cover[y, x], 0.78, 0.966) * step(near[y, x], 0.995, 0.965)
    trust *= step(opening[y, x], 0.02, 0.005) * (np.mean(tone) < 0.16 * bare.mean(1))
    out = paint.copy()
    out[y, x] += 0.92 * trust * (1 - skin - paint[y, x])
    return out
