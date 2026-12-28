"""Checks reference photos against the rules in docs/reference_headshots.md before any 3D work, so that whoever makes the pictures can check their own work.

  .venv_mica/bin/python3 scripts/check_photos.py hana_7ymjw7                   all sheets in characters/hana_7ymjw7/reference; only the front and side photos have to be there
  .venv_mica/bin/python3 scripts/check_photos.py new.jpg --as side_profile     one new picture, before it is saved there
  ... --front characters/hana_7ymjw7/reference/albedo_prop.jpg                 is it the same person as in this photo?
  ... --json report.json                                                       the same as data

--as: albedo_prop, side_profile, three_quarter, matte_clay, full_body.
Ends with code 0 if nothing fails, 1 if something fails, 2 if a picture can't be read. Each FAIL says what to ask the image model for.

How it knows the angle: InsightFace reads it from the face. Tried on pictures with a known angle: four people rendered at 90 degrees read 84 to 87, at 38 they read 41 to 44, at 0 they read 1.
Ten more heads drawn at 60, 70, 75, 80, 85 and 90 degrees read 63, 73, 78, 81, 82 and 83 (each 2 to 3 more or less). So 75 and less is always caught, but 80 can look like 90: then it says "look yourself".
The limits for light, shine and likeness are ours, set on the four people we have; the rules themselves are in docs/reference_headshots.md.
Not checked here, look yourself: distance of the lens, hair and expression the same in all views, stray clothes, body measurements.
"""
import argparse, contextlib, functools, io, json, pathlib, warnings

import cv2
import numpy as np

if __package__:
    from .core import canonical_refs
else:
    from core import canonical_refs

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
WALL = 120                      # 18 % grey, #787878
SIDE, UNSURE, FRONT = 83, 80, 5         # degrees as they are read. A profile passes from SIDE on and fails below UNSURE; a front view may be turned FRONT at most
NEEDED = canonical_refs.REQUIRED_CANONICAL_REFS
KINDS = (*NEEDED, "three_quarter", "matte_clay", "full_body")
ASK = {
    "side": "Strict 90 degree side profile. Only ONE eye, ONE eyebrow and ONE nostril side are visible. The far eye, far lashes and far eyebrow are completely hidden behind the bridge of the nose. "
            "The nose points exactly at the edge of the picture. Shoulders edge-on: only the near shoulder is visible, the chest does not face the camera at all",
    "front": "Exactly from the front, head and shoulders square to the camera, eyes level",
    "neck": "Completely flat, shadowless light from all sides, also from below: the neck under the chin is as bright as the cheeks",
    "shine": "Matte skin without any shine: no bright spots on forehead, nose or cheeks",
    "sides": "Both halves of the face equally bright, no main light from one side",
    "wall": "Plain, even background in neutral mid-grey #787878, no gradient, no vignette, no shadow",
    "person": "The same person as in the attached front photo: same bone structure, same nose, lips, brows and hairline",
    "size": "Larger picture: the head at least 600 pixels high",
}


def finder():
    from insightface.app import FaceAnalysis
    with contextlib.redirect_stdout(io.StringIO()):
        app = FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def face(app, im):
    """The largest face, its places counted in the pixels of the picture."""
    for edge in (0.0, 0.35):    # a head that fills the picture is only found with some room around it
        h, w = im.shape[:2]
        y, x = int(h * edge), int(w * edge)
        found = app.get(cv2.copyMakeBorder(im, y, y, x, x, cv2.BORDER_REPLICATE) if edge else im)
        if found:
            best = max(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return {"yaw": float(best.pose[1]), "roll": float(best.pose[2]), "who": best.normed_embedding, "marks": best.landmark_2d_106 - [x, y], "box": best.bbox - [x, y, x, y]}
    return None


def light(im):
    """How bright each pixel really is (linear)."""
    v = im[..., ::-1] / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]


def spot(lum, at, r):
    x, y = (int(round(v)) for v in at)
    part = lum[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    return float(np.median(part)) if part.size else float("nan")


class Report:
    def __init__(self):
        self.lines = []

    def add(self, sheet, rule, good, said, ask=None, only_warn=False):
        state = "PASS" if good else "WARN" if only_warn else "FAIL"
        self.lines.append({"sheet": sheet, "rule": rule, "result": state, "measured": said, **({"ask_for": ASK[ask]} if ask and not good else {})})


def angle(rep, name, f, want, only_warn=False):
    if f is None:
        return rep.add(name, "face found", False, "no face found", want if want in ASK else None, only_warn)
    yaw = abs(f["yaw"])
    if want == "side":
        look = " Look yourself: far eye, far lashes and far brow must not show at all" if UNSURE <= yaw < SIDE else ""
        rep.add(name, "true 90 degree profile", yaw >= SIDE, f"reads {yaw:.0f} degrees; {SIDE} or more passes, below {UNSURE} fails.{look}", "side", only_warn or yaw >= UNSURE)
    elif want == "front":
        rep.add(name, "straight from the front", yaw <= FRONT and abs(f["roll"]) <= FRONT, f"turned {yaw:.0f}, tilted {abs(f['roll']):.0f} degrees; at most {FRONT}", "front", only_warn)
    else:
        rep.add(name, "three-quarter view", 35 <= yaw <= 55, f"reads {yaw:.0f} degrees; 45 is asked for, 35 to 55 is fine", None, True)


def wall(rep, name, im, only_warn=False):
    h, w = im.shape[:2]
    r = max(6, w // 50)
    spots = [im[y:y + 2 * r, x:x + 2 * r].reshape(-1, 3).mean(0) for y in (r // 2, h // 4) for x in (r // 2, w - 3 * r)]
    grey, tint = [float(s.mean()) for s in spots], max(float(s.max() - s.min()) for s in spots)
    good = all(abs(g - WALL) <= 10 for g in grey) and tint <= 6
    rep.add(name, "grey wall", good, f"{min(grey):.0f} to {max(grey):.0f}, colour cast {tint:.0f}; {WALL} is asked for, 10 more or less is fine", "wall", only_warn)


def lit(rep, name, im, f):
    """Front photo only: from where the light comes, measured on bare skin."""
    lum, m = light(im), f["marks"]
    eyes, chin, nose = (m[38] + m[88]) / 2, m[0], m[86]
    high = np.linalg.norm(chin - eyes)
    r = max(3, int(high * 0.03))
    across = (m[88] - m[38]) / np.linalg.norm(m[88] - m[38])
    left, right = (spot(lum, nose + side * across * high * 0.42, r) for side in (-1, 1))
    cheeks = (left + right) / 2
    neck = min(spot(lum, chin + [0, high * down], r) for down in (0.08, 0.11, 0.14, 0.17))          # the shadow is darkest right under the chin
    rep.add(name, "no shadow under the chin", neck >= 0.5 * cheeks, f"the neck has {neck / cheeks:.0%} of the light on the cheeks; at least 50% is needed", "neck")
    rep.add(name, "both sides equally lit", abs(left - right) <= 0.15 * cheeks, f"the cheeks differ by {abs(left - right) / cheeks:.0%}; at most 15%", "sides")
    top = np.percentile(np.concatenate([lum[int(p[1]) - 2 * r:int(p[1]) + 2 * r, int(p[0]) - 3 * r:int(p[0]) + 3 * r].ravel() for p in (eyes - [0, high * 0.45], (eyes + nose) / 2, nose)]), 95)
    rep.add(name, "no shine", top <= 1.4 * cheeks, f"forehead and nose are up to {top / cheeks:.2f} times as bright as the cheeks; at most 1.40", "shine")


def person(rep, name, f, front, least):
    if f is not None and front is not None:
        same = float(f["who"] @ front["who"])
        rep.add(name, "same person as the front photo", same >= least, f"likeness {same:.2f}; at least {least:.2f}", "person")


def check(app, rep, name, im, kind, front=None):
    if kind in ("matte_clay", "full_body"):
        w = im.shape[1] // 3
        parts = [face(app, im[:, i * w:(i + 1) * w]) for i in range(3)]
        for part, want in zip(parts, ("front", "three-quarter", "side")):
            angle(rep, f"{name}, {want} view", part, want, only_warn=kind == "full_body")          # a face of 60 pixels says little
        if kind == "full_body":
            wall(rep, name, im, only_warn=True)                      # nothing measures this sheet
        person(rep, f"{name}, front view", parts[0], front, 0.35)
        return parts[0]
    f = face(app, im)
    angle(rep, name, f, {"albedo_prop": "front", "side_profile": "side"}.get(kind, "three-quarter"))
    wall(rep, name, im)
    if f is not None:
        high = f["box"][3] - f["box"][1]
        rep.add(name, "large enough", high >= 450, f"the face is {high:.0f} pixels high; 450 or more keeps pores and lashes", "size", True)
        if kind == "albedo_prop":
            lit(rep, name, im, f)
        else:
            person(rep, name, f, front, 0.5)
    return f


def read(path):
    im = cv2.imread(str(path))
    if im is None:
        print(f"can't read {path}")
        raise SystemExit(2)
    return im


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", help="a character's folder name, a folder of sheets, or one picture")
    ask.add_argument("--as", dest="kind", choices=KINDS, help="what the one picture is meant to be")
    ask.add_argument("--front", help="the front photo of the same person")
    ask.add_argument("--json", help="write the report here as well")
    a = ask.parse_args()
    place = next((p for p in (ROOT / "characters" / a.what / "reference", pathlib.Path(a.what)) if p.exists()), None)
    if place is None:
        print(f"can't find {a.what}")
        raise SystemExit(2)
    rep, detector = Report(), functools.cache(finder)
    front = face(detector(), read(a.front)) if a.front else None
    if place.is_dir():
        for kind in KINDS:
            path = canonical_refs.find_canonical_file(place, kind)
            if path:
                f = check(detector(), rep, path.name, read(path), kind, front)
                front = f if kind == "albedo_prop" else front
            elif kind in NEEDED:
                rep.add(kind, "the sheet is there", False, "missing")
    else:
        kind = a.kind or (place.stem if place.stem in KINDS else None)
        if not kind:
            ask.error("say what the picture is meant to be: --as side_profile")
        check(detector(), rep, place.name, read(place), kind, front)
    for x in rep.lines:
        print(f"{x['result']}  {x['sheet']}: {x['rule']}: {x['measured']}" + (f"\n      ask for: {x['ask_for']}" if x.get("ask_for") and x["result"] == "FAIL" else ""))
    bad = sum(x["result"] == "FAIL" for x in rep.lines)
    print(f"\n{'REJECT: ' + str(bad) + ' failed' if bad else 'OK: nothing failed'}, {sum(x['result'] == 'WARN' for x in rep.lines)} to look at yourself, {sum(x['result'] == 'PASS' for x in rep.lines)} passed")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps({"ok": not bad, "checks": rep.lines}, indent=2) + "\n")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
