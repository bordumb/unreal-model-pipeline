"""Finds the plain wall behind a person, also when it is lit unevenly: brighter near the head, darker in the corners."""
import cv2
import numpy as np

NEAR = 0.04                                                             # so far (root of the light, 0 to 1) a place may be from the wall's own shade


def slope(shape):
    """What a wall's shade can be made of: slow changes only."""
    y, x = np.mgrid[-1:1:shape[0] * 1j, -1:1:shape[1] * 1j]
    return np.stack([x ** i * y ** j for i in range(5) for j in range(5 - i)], -1)


def wall(im):
    """im: linear light, 0 to 1. -> how much every pixel looks like the wall, 0 to 1.

    It begins with the upper edge of the photo and grows: what is as grey as the wall is so far expected to be there belongs to it and says more about how the shade goes on.
    """
    small = cv2.resize(im.astype(np.float32), (160, max(1, round(160 * im.shape[0] / im.shape[1]))), interpolation=cv2.INTER_AREA).clip(0, 1)
    root = np.sqrt(small)
    ways = slope(root.shape[:2])
    known = np.zeros(root.shape[:2], bool)
    n = max(3, root.shape[1] // 20)
    known[:n] = True
    known[:root.shape[0] // 3, :n] = known[:root.shape[0] // 3, -n:] = True
    shade = np.median(root[known], 0) * np.ones_like(root)
    for turn in range(40):
        like = (np.abs(root - shade).max(-1) < NEAR * 0.6).astype(np.uint8)
        _, names = cv2.connectedComponents(like, connectivity=4)
        border = np.unique(np.r_[names[0], names[:, 0], names[:, -1]])
        found = np.isin(names, border[border > 0])
        if turn > 3 and (found == known).all():
            break
        known = found
        if known.sum() < 60:
            break
        many = 1 if turn < 2 else len(ways[0, 0])
        a = ways[known] if many > 1 else ways[known][:, :1]
        hold = np.eye(a.shape[1]) * 1e-3 * len(a)                        # keeps the slope calm where nothing of the wall is seen
        hold[0, 0] = 0
        fit = np.linalg.solve(a.T @ a + hold, a.T @ root[known])
        shade = (ways if many > 1 else ways[..., :1]) @ fit
    shade = cv2.resize(shade.astype(np.float32), im.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return np.exp(-(((np.sqrt(im.clip(0, 1)) - shade) / NEAR) ** 2).sum(-1)).astype(np.float32)
