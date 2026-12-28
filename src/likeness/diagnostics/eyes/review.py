"""Compare unwarped eyes and brows on a fixed photo grid, optionally measuring the jaw."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from likeness import label
from likeness.diagnostics.jaw import outline
from likeness.diagnostics.shared import capture
from likeness.diagnostics.shared.compare import at_size
from likeness.photos.page import photos

BACK, TEXT, SOFT, LINE = "#171A1D", "#F1F0EA", "#B0B7C0", "#45494E"
TEAL, GOLD = "#83E7DE", "#FFB879"
NAMES = ("Photo", "Before", "After")


@lru_cache
def font(size, bold):
    try:
        return ImageFont.truetype(label.FONT, size, index=int(bold))
    except OSError:
        return ImageFont.load_default(size=size)


def text(draw, x, y, s, size=20, color=TEXT, bold=False, anchor="lt"):
    draw.text((x, y), s, fill=color, font=font(size, bold), anchor=anchor)


def screen(width, height, title, info):
    page = Image.new("RGB", (width, height), BACK)
    draw = ImageDraw.Draw(page)
    text(draw, 30, 24, title, 28, TEXT, True)
    text(draw, width - 30, 31, info, 19, SOFT, False, "rt")
    draw.line((30, 72, width - 30, 72), fill=LINE, width=1)
    return page, draw


def load(home, before, after, plan):
    views = photos(home)
    size = tuple(plan["size"])
    raw_size = tuple(n * plan["times"] for n in size)
    groups = {}
    files = {}
    for v in ("front", "side"):
        path = home / views[v]["photo"]
        pictures = [Image.open(path).convert("RGB")]
        if pictures[0].size != size:
            raise ValueError(f"wrong source dimensions for {v}")
        paths = [path]
        for folder in (before, after):
            pic = capture(folder, v)
            if pic.size != raw_size:
                raise ValueError(f"expected {raw_size}, got {pic.size} in {folder}")
            pictures.append(at_size(pic, size))
            paths.append(next(p for p in (folder / f"{v}.png", folder / f"render_{v}.png") if p.is_file()))
        groups[v] = pictures
        files[v] = {}
        for name, p in zip(NAMES, paths):
            with p.open("rb") as f:
                files[v][name] = dict(path=str(p.resolve()), sha256=hashlib.file_digest(f, "sha256").hexdigest())
    return groups, files


def cameras(folders):
    pages = []
    for folder in folders:
        path = folder / "studio.json"
        if not path.is_file():
            return "No camera metadata. Confirm framing manually."
        views = json.loads(path.read_text())["views"]
        pages.append(
            {
                v: {k: views[v][k] for k in ("size", "at", "ahead", "up", "zoom", "times")}
                for v in ("front", "side")
            }
        )
    if pages[0] != pages[1]:
        raise ValueError("view or camera changed between captures")
    return pages[0]


def crops(pictures, box):
    l, t, r, b = box
    if not (0 <= l < r <= pictures[0].width and 0 <= t < b <= pictures[0].height):
        raise ValueError(f"invalid photo crop {box}")
    return [im.crop(box) for im in pictures]


def sheets(out, plan, groups):
    result = {}
    for key, (title, scale, rows) in plan["panels"].items():
        if not key.isidentifier() or key in ("outline", "measurements"):
            raise ValueError(f"unexpected panel name {key}")
        l, t, r, b = rows[0][2]
        w, h = round((r - l) * scale), round((b - t) * scale)
        gap = 15
        pair = key in plan.get("pairs", [])
        columns = ("Photo", "Final render") if pair else NAMES
        width, height = 60 + len(columns) * w + (len(columns) - 1) * gap, 124 + (h + 58) * len(rows) + 64
        dims = " × ".join(map(str, plan["size"]))
        page, d = screen(
            width, height, plan["subject"] + "    /    " + title, f"{scale:g}× photo grid    /    {dims}"
        )
        result[key] = []
        for col, name in enumerate(columns):
            text(d, 30 + (w + gap) * col, 94, name, 21, TEAL if col == 0 else TEXT, True)
        for i, (view, desc, box) in enumerate(rows):
            y = 124 + (h + 58) * i
            text(d, 30, y + 8, desc, 19, SOFT)
            parts = crops(groups[view], box)
            values = [float(np.abs(np.array(parts[0], np.int16) - np.asarray(c)).mean()) for c in parts[1:]]
            result[key].append(dict(view=view, panel=desc, bounds=box, rgb_mae=dict(zip(NAMES[1:], values))))
            for col, pic in enumerate(parts[::2] if pair else parts):
                if pic.size != (r - l, b - t):
                    raise ValueError("all rows in one sheet require the same crop dimensions")
                if scale < 1:
                    pic = at_size(pic, (w, h))
                elif scale > 1:
                    pic = pic.resize((w, h), Image.Resampling.NEAREST)
                page.paste(pic, (30 + (w + gap) * col, y + 39))
        text(
            d,
            30,
            height - 44,
            f"{plan['times']}× captures averaged to photo size    /    {plan['exposure']}    /    No warping or tone adjustment",
            17,
            SOFT,
        )
        page.save(out / f"{key}.png", compress_level=3)
    return result


def outlines(out, plan, groups):
    windows = plan["jaw"]
    values = [outline.measure(f, s, windows) for f, s in zip(groups["front"], groups["side"])]
    stats = {name: outline.metrics(record, values[0]) for name, record in zip(NAMES, values)}
    blocks = []
    for i in (1, 2):

        def edge(key, scale):
            im = groups["side" if key == "profile" else "front"][i]
            return outline.marked(im, windows[key], key, values[0], values[i], (TEAL, GOLD), scale)

        shadows = [
            outline.shadow(groups["front"][j], windows["shadow"], values[j], color, 3)
            for j, color in ((0, TEAL), (i, GOLD))
        ]
        blocks.append([[edge("left", 2), edge("right", 2)], [edge("profile", 4)], shadows])
    h = [max(im.height for im in row) for row in blocks[0]]
    w = max([800] + [sum(im.width + 12 for im in row) for row in blocks[0]])
    width, height = w * 2 + 90, 180 + sum(h) + 3 * 85 + 85
    page, d = screen(width, height, plan["subject"] + "    /    Chin and jaw", "Measured on the photo grid")
    text(d, 30, 96, "Photo", 20, TEAL, True)
    text(d, 143, 96, "Render", 20, GOLD, True)
    text(
        d,
        width - 30,
        96,
        f"{plan['times']}× captures averaged to 1×    /    {plan['exposure']}    /    No registration",
        17,
        SOFT,
        False,
        "rt",
    )
    for col, (name, rows) in enumerate(zip(NAMES[1:], blocks)):
        x = 30 + col * (w + 30)
        record = stats[name]
        text(d, x, 142, name, 24, TEXT, True)
        headings = [
            ("Front    /    Jaw at 2×", f"Median width change   {record['width']['median_delta_px']:+.1f} px"),
            (
                "Profile    /    Chin at 4×",
                f"Median downward shift   {record['profile']['median_delta_px']:+.1f} px",
            ),
            ("Front    /    Shadow at 3×", f"Darkest row   {stats['Photo']['band_y']} to {record['band_y']} px"),
        ]
        y = 180
        for j, row in enumerate(rows):
            text(d, x, y + 12, headings[j][0], 19, TEXT, True)
            text(d, x + w, y + 12, headings[j][1], 19, SOFT, False, "rt")
            u = x + (w - sum(im.width for im in row) - 12 * (len(row) - 1)) // 2
            for im in row:
                page.paste(im, (u, y + 48))
                u += im.width + 12
            y += h[j] + 85
    text(
        d,
        30,
        height - 65,
        "Top rows trace skin against gray. Bottom ticks mark the darkest row in the same central chin strip.",
        17,
        SOFT,
    )
    text(
        d,
        30,
        height - 36,
        "The front chin shadow is a lightness measurement. It cannot establish the shape of the mesh.",
        17,
        SOFT,
    )
    page.save(out / "outline.png", compress_level=3)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "before", "render", "plan", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(1)
    plan = json.loads(a.plan.read_text())
    camera = cameras([a.before, a.render])
    groups, files = load(a.home, a.before, a.render, plan)
    a.out.mkdir(parents=True, exist_ok=False)
    result = dict(plan=plan, cameras=camera, inputs=files, crops=sheets(a.out, plan, groups))
    if "jaw" in plan:
        result["contours"] = outlines(a.out, plan, groups)
    (a.out / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
