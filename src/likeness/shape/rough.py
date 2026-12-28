"""The cameras of any number of photos, and the blend of Epic's heads that comes nearest to them, from nothing but the 106 points the face finder reads by itself.

This is where the photo reader starts: with a rough head and a camera it knows where in the photo to look for ears, lids and hairline. The likeness itself comes later.
"""
import numpy as np
from scipy.optimize import least_squares

from likeness.photos import marks
from likeness.shape import clay, heads

MIDDLE = np.array([0.0, 6.0, 175.0])          # what a camera turns round: inside the head, between the eyes and the ears
FAR = 130.0                                   # cm: the usual distance of a portrait. 106 points hardly show it, so it may only drift from here
KEYS = ("yaw", "pitch", "roll", "x", "y", "log far", "log pixels per cm")
STEP = np.array([1, 1, 1, 3, 3, 0.05, 0.02])


def camera(q, size):
    far, px = np.exp(q[5]), np.exp(q[6])
    cam = dict(yaw=q[0], pitch=q[1], roll=q[2], zoom=px * far, size=list(size), mid=[(size[0] - 1) / 2, (size[1] - 1) / 2])
    a = clay.axes(cam)
    off = (np.array(q[3:5]) - cam["mid"]) / px
    cam["at"] = (MIDDLE - a[2] * far - a[0] * off[0] - a[1] * off[1]).tolist()
    return cam


def solve(views, stiff=1.0, leave_out=()):
    """views: [{marks (106, 2), yaw as read by the finder, size (w, h)}]. Gives the head, its cameras, and how far each mark is off, in pixels."""
    mean, ways = heads.basis(tuple(leave_out))
    parts, first = [], []
    for v in views:
        yaw, sure = marks.turn(v["yaw"])
        ids, share, spread = marks.known(yaw)
        base, move = (mean[ids] * share[..., None]).sum(1), (ways[:, ids] * share[None, ..., None]).sum(2)
        flat = (base - MIDDLE) @ clay.axes(dict(yaw=yaw))[:2].T
        got = v["marks"] - v["marks"].mean(0)
        px = np.sqrt((got ** 2).sum() / ((flat - flat.mean(0)) ** 2).sum())
        first.append(np.array([yaw, 0, 0, *(v["marks"].mean(0) - px * flat.mean(0)), np.log(FAR), np.log(px)], float))
        parts.append((base, move, np.maximum(spread, 0.1), px, yaw, sure))

    many = ways.shape[0]

    def left(x):
        out = [x[:many] * stiff]
        for i, (v, (base, move, spread, px, yaw, sure)) in enumerate(zip(views, parts)):
            q = x[many + 7 * i: many + 7 * i + 7]
            off = clay.seen(camera(q, v["size"]), base + np.tensordot(x[:many], move, 1))[0] - v["marks"]
            out += [(off / (spread * px)[:, None]).ravel(), [(q[0] - yaw) / sure, q[1] / 6, q[2] / 6, (q[5] - np.log(FAR)) / 0.25]]
        return np.concatenate([np.ravel(o) for o in out])

    x0 = np.concatenate([np.zeros(many), *first])
    got = least_squares(left, x0, loss="soft_l1", f_scale=2.0, x_scale=np.concatenate([np.ones(many), *[STEP] * len(views)]), max_nfev=40).x
    cams = [camera(got[many + 7 * i: many + 7 * i + 7], v["size"]) for i, v in enumerate(views)]
    off = [clay.seen(c, base + np.tensordot(got[:many], move, 1))[0] - v["marks"] for c, v, (base, move, *_ ) in zip(cams, views, parts)]
    return mean + np.tensordot(got[:many], ways, 1), cams, off
