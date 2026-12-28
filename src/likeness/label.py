"""Says above a picture what it is, so that nobody has to guess which one is the photo: "Reference Image" or "Unreal 5.8". The strip goes above the picture and never over it."""
import json, pathlib

from PIL import Image, ImageDraw, ImageFont

ENGINE = pathlib.Path("/Users/Shared/Epic Games/UE_5.8/Engine/Build/Build.version")
FONT = "/System/Library/Fonts/Helvetica.ttc"
PHOTO = "Reference Image"


def unreal():
    """Unreal and its version, as the engine itself has it."""
    made = json.loads(ENGINE.read_text())
    return f"Unreal {made['MajorVersion']}.{made['MinorVersion']}"


def labelled(picture, words):
    high = max(28, picture.height // 18)
    sheet = Image.new("RGB", (picture.width, picture.height + high), (20, 20, 20))
    sheet.paste(picture, (0, high))
    pen, size = ImageDraw.Draw(sheet), int(high * 0.62)
    while size > 8 and pen.textlength(words, ImageFont.truetype(FONT, size)) > picture.width - 12:
        size -= 1
    pen.text((picture.width / 2, high / 2), words, fill=(255, 255, 255), font=ImageFont.truetype(FONT, size), anchor="mm")
    return sheet


def row(pictures, gap=6):
    """[(picture, words)] side by side, each with its own words above it."""
    done = [labelled(p, w) for p, w in pictures]
    sheet, x = Image.new("RGB", (sum(p.width + gap for p in done) - gap, max(p.height for p in done)), (20, 20, 20)), 0
    for p in done:
        sheet.paste(p, (x, 0))
        x += p.width + gap
    return sheet
