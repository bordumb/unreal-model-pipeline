"""A labelled comparison at two camera angles, without cropping or registering the images."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from likeness import label


# Logical names map to the ordered directory and filename stems in every delivery.
VIEWS = {"front": "front", "side": "profile"}
MODES = {"studio": "studio", "environment": "unreal"}
_VIEWS = tuple((name, name.title()) for name in VIEWS.values())
_COLUMNS = (("original", "Original"), (MODES["studio"], "Unreal Studio"),
            (MODES["environment"], "Unreal Outdoors"))
_PAPER = "#181b1f"
_TEXT = "#f4f5f6"
_ACCENT = "#91d9cb"


def _font(size, bold=False):
    try:
        return ImageFont.truetype(label.FONT, size, index=int(bold))
    except OSError:
        try:
            return ImageFont.truetype(
                "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
            )
        except OSError:
            return ImageFont.load_default(size=size)


def _inputs(root):
    rows = []
    for view, caption in _VIEWS:
        files = [root / "images" / view / (column + ".png") for column, _ in _COLUMNS]
        sizes = []
        for path in files:
            with Image.open(path) as image:
                if image.format != "PNG" or image.is_animated:
                    raise ValueError(f"expected a still PNG at {path}")
                sizes.append(image.size)
        w, h = sizes[0]
        if any(x * h != y * w for x, y in sizes[1:]):
            raise ValueError(f"inconsistent aspect ratios in {view}: {sizes}")
        rows.append((caption, files, sizes))
    return rows


def _sheet(rows, title, width):
    # Equal widths in both rows. Each row keeps its own aspect ratio.
    heights = [max(1, round(width * sizes[0][1] / sizes[0][0])) for _, _, sizes in rows]
    inset, gap = round(0.057 * width), max(3, round(0.012 * width))
    line = round(0.092 * width)
    across = 2 * inset + 3 * width + 2 * gap
    header = round(0.15 * width)
    heading = _font(round(0.072 * width), True)
    while heading.getlength(title) > across - 2 * inset:
        if heading.size <= 10:
            raise ValueError("title is too long to display")
        heading = _font(heading.size - 1, True)
    body = _font(round(0.044 * width), True)
    label_font = _font(round(0.038 * width))
    height = header + sum(heights) + len(rows) * (line + inset)
    sheet = Image.new("RGB", (across, height), _PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((inset, header // 2), title, font=heading, fill=_TEXT, anchor="lm")
    top = header
    for (caption, files, _), h in zip(rows, heights):
        draw.line(
            (inset, top, across - inset, top),
            fill="#42484d",
            width=max(1, width // 500),
        )
        for i, (path, (_, column)) in enumerate(zip(files, _COLUMNS)):
            x = inset + i * (width + gap)
            suffix = "   /   " + caption
            start = x + round(
                (width - body.getlength(column) - label_font.getlength(suffix)) / 2
            )
            draw.text(
                (start, top + line // 2),
                column,
                font=body,
                fill=_ACCENT if i == 0 else _TEXT,
                anchor="lm",
            )
            draw.text(
                (start + round(body.getlength(column)), top + line // 2),
                suffix,
                font=label_font,
                fill="#bec5cb",
                anchor="lm",
            )
            with Image.open(path) as image:
                panel = image.convert("RGB").resize(
                    (width, h), Image.Resampling.LANCZOS
                )
                sheet.paste(panel, (x, top + line))
        top += line + h + inset
    return sheet


def write(root: Path, title: str):
    """Save overall.png and preview.png in root; never modify the six source PNGs."""
    title = " ".join(title.split())
    if not title:
        raise ValueError("expected a non-empty title")
    root = Path(root)
    rows = _inputs(root)
    largest = max(x for _, _, sizes in rows for x, _ in sizes)
    width = min(1536, max(512, largest))
    for filename, w in (("overall.png", width), ("preview.png", 400)):
        _sheet(rows, title, w).save(root / filename)


def studio_checks(root, validator=None):
    """Use the reference rules on both pairs. Keep measured failures visible for review."""
    if validator is None:
        import os
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        model = Path.home() / ".insightface/models/antelopev2"
        if not model.is_dir() or not any(model.glob("*.onnx")):
            raise FileNotFoundError("Studio checks require the existing local antelopev2 models")
        import check_photos as validator

    app = validator.finder()
    results = {}
    for column in ("original", "studio"):
        report = validator.Report()
        front = None
        for row, kind in (("front", "albedo_prop"), ("profile", "side_profile")):
            name = f"images/{row}/{column}.png"
            front = validator.check(app, report, name, validator.read(root / name), kind, front)
        results[column] = {"checks": report.lines,
                           "ok": not any(line["result"] == "FAIL" for line in report.lines)}
    return results
