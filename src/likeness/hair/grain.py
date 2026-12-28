"""Shared gloss for neighbouring hairs. Only dense, directional detail survives, in fixed head coordinates."""
import json

import cv2
import numpy as np

from likeness import native
from likeness.hair import groups
from likeness.hair.ground import step
from likeness.shape import clay


def contrast(view):
    """Log reflectance change on the scale of a lock, excluding skin, wisps and broad lighting."""
    inside = view.hair & (view.cover > 0.97) & (view.clear > 0)
    weight = inside.astype(np.float32)
    energy = np.log(view.colour.mean(-1).astype(np.float32) + 0.002)

    def smooth(cm):
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), cm * view.near)
        return blur(energy * weight) / np.maximum(blur(weight), 1e-6)

    edge = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5) / view.near
    sure = step(edge, 0.04, 0.24) * step(np.abs(view.grain), 0.2, 0.65)
    if not groups.ENABLED:
        return np.clip(smooth(0.025) - smooth(0.16), -0.5, 0.5) * sure
    fine, lock = smooth(0.025), smooth(0.16)
    # The fine band follows fibres. Restore the broader glints shared by a
    # lock only where the full filter fits inside coherent, dense hair.
    ribbon = (lock - smooth(.36)) * step(edge, .55, 1.08) * step(np.abs(view.grain), .4, .8)
    return np.clip(fine - lock + .65 * ribbon, -.5, .5) * sure


def projection(cam, stand):
    """Dot the first two rows with a local position minus eye, divide by its depth and add mid for UV."""
    scaled = np.asarray([cam["zoom"] / x for x in cam["size"]] + [1.0])
    axes = clay.axes(cam) @ stand.turn * scaled[:, None]
    return dict(eye=stand.there(np.asarray(cam["at"])).tolist(), axes=axes.tolist(),
                mid=((np.asarray(cam["mid"]) + 0.5) / cam["size"]).tolist())


def projected(view, bundles):
    """Reference nearest strand depth before expanding between samples."""
    h, w = view.far.shape
    surface = np.full(view.far.shape, 1e5)
    for points, _, _ in bundles:
        xy, z = view.at(points.reshape(-1, 3))
        x, y = np.rint(xy).astype(int).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0)
        np.minimum.at(surface, (y[inside], x[inside]), z[inside])
    return surface


def limits(view, bundles):
    """Outside the head silhouette, stop at the visible layer of the final groom.
    This keeps the near side of a bun detailed without projecting through to the far side."""
    depth = view.far.copy()
    if not bundles:
        return depth
    if native.ENABLED and hasattr(native.library(), "ll_grain_depth"):
        surface = native.grain_depth(view.cam, depth.shape, bundles)
    else:
        surface = projected(view, bundles)
    # Bridge gaps between consecutive samples along the coils. Only extend into photographed hair.
    radius = max(1, round(0.12 * view.near))
    surface = cv2.erode(surface, np.ones((2 * radius + 1,) * 2, np.uint8))
    on_hair = (depth >= 1e4) & view.hair & (surface < 1e4)
    depth[on_hair] = surface[on_hair] + 0.5
    return depth


def write(folder, views, stand, groom=None):
    """Save the contrast and a depth limit so light from one side cannot show through the head."""
    page = {}
    for name, view in views.items():
        camera = projection(view.cam, stand)
        far = limits(view, groom[name] if groom else None)
        known = far < 1e4
        depth = far * stand.scale
        low, high = float(depth[known].min()), float(depth[known].max())
        span = max(high - low, 1.0)
        # BGR on disk via OpenCV. Keep the camera's boundary out of the repeating texture sampler.
        band = contrast(view)
        band[[0, -1], :] = band[:, [0, -1]] = 0
        rgb = np.stack([band + 0.5, (depth - low) / span, known], -1)
        file = folder / f"grain_{name}.png"
        if not cv2.imwrite(str(file), np.rint(255 * np.clip(rgb[..., ::-1], 0, 1)).astype(np.uint8)):
            raise OSError(file)
        page[name] = dict(**camera, low=low, span=span)
    (folder / "grain.json").write_text(json.dumps(page, indent=1) + "\n")
