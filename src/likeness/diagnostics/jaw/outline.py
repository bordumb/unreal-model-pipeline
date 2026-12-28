"""Separate visible jaw outlines from the lightness of the front chin shadow."""

import cv2
import numpy as np
from PIL import Image, ImageDraw


def crossing(line):
    """Traverse gray background toward skin. Reject ambiguous or clipped transitions."""
    hits = np.flatnonzero(line >= 20)
    if not hits.size or not 12 <= hits[0] < len(line) - 12:
        raise ValueError("missing skin boundary or insufficient background margin")
    i = hits[0]
    lo, hi = np.median(line[i - 10 : i - 3]), np.median(line[i + 4 : i + 11])
    if hi - lo < 25 or abs(lo) > 12:
        raise ValueError("need neutral gray background and a clear skin boundary")
    positions = []
    for fraction in (0.4, 0.5, 0.6):
        threshold = lo + fraction * (hi - lo)
        above = line[i - 6 : i + 7] >= threshold
        jumps = np.flatnonzero(above[1:] != above[:-1])
        if len(jumps) != 1 or above[0]:
            raise ValueError("ambiguous jaw edge")
        j = i - 6 + jumps[0]
        positions.append(j + (threshold - line[j]) / (line[j + 1] - line[j]))
    return np.array(positions)


def segment(image, box, key):
    l, t, r, b = box
    if not (0 <= l < r <= image.width and 0 <= t < b <= image.height):
        raise ValueError(f"invalid {key} crop")
    rgb = np.asarray(image.crop(box), np.float32)
    if key == "shadow":
        lightness = cv2.cvtColor(rgb / 255, cv2.COLOR_RGB2Lab)[:, :, 0].mean(axis=1)
        if lightness.argmin() in (0, len(lightness) - 1):
            raise ValueError("shadow minimum touches window edge")
        return (t + int(lightness.argmin()), float(lightness.min()), lightness.tolist())
    field = rgb[:, :, 0] - rgb[:, :, 2]
    if key == "profile":
        return b - 1 - np.array([crossing(row[::-1]) for row in field.T])
    if key == "right":
        return r - 1 - np.array([crossing(row[::-1]) for row in field])
    return l + np.array([crossing(row) for row in field])


def measure(front, side, plan):
    if plan["left"][1::2] != plan["right"][1::2]:
        raise ValueError("front edges must use the same rows")
    a = {k: segment(side if k == "profile" else front, plan[k], k) for k in ("left", "right", "profile", "shadow")}
    a["width"] = a["right"] - a["left"]
    return a


def metrics(a, first):
    result = {}
    for k in ("left", "right", "width", "profile"):
        delta = a[k] - first[k]
        result[k] = dict(
            edges=a[k][:, 1].round(3).tolist(),
            median_delta_px=float(np.median(delta[:, 1])),
            median_at_40_50_60=np.median(delta, axis=0).tolist(),
            p10_p90_delta_px=np.percentile(delta[:, 1], [10, 90]).tolist(),
        )
    result["band_y"], result["band_L"], result["band_L_values"] = a["shadow"]
    return result


def marked(image, box, key, first, now, colors, scale):
    """Draw both measured paths on a nearest-neighbour copy of the capture."""
    l, t, r, b = box
    crop = image.crop(box).resize(((r - l) * scale, (b - t) * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(crop)
    for record, color in zip((first, now), colors):
        if key == "profile":
            points = zip(np.arange(r - l), record[key][:, 1] - t)
        else:
            points = zip(record[key][:, 1] - l, np.arange(b - t))
        path = [(round((x + 0.5) * scale), round((y + 0.5) * scale)) for x, y in points]
        draw.line(path, fill="#172021", width=5)
        draw.line(path, fill=color, width=3)
    return crop


def shadow(image, box, record, color, scale):
    l, t, r, b = box
    spare = round(0.8 * (r - l))
    if l < spare or r + spare > image.width:
        raise ValueError("shadow crop needs surrounding skin")
    crop = image.crop((l - spare, t, r + spare, b))
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.NEAREST)
    y = round((record["shadow"][0] - t + 0.5) * scale)
    draw = ImageDraw.Draw(crop)
    for x in (spare * scale - scale * 12, crop.width - spare * scale):
        draw.line((x, y, x + scale * 12, y), fill="#19201E", width=5)
        draw.line((x, y, x + scale * 12, y), fill=color, width=3)
    return crop
