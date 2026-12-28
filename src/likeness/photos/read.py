"""The photo reader: finds everything in a person's front and side photo and writes it to characters/<id>/measured.json.

  .venv_mica/bin/python3 src/likeness/photos/read.py <character id>      about two minutes; says at the end what a person should look at

For each photo: its camera (rough), and named places, each with x, y (counted from the middle of a pixel), how sure it is (0 to 1), and "by": "program" or "hand".
A place that a person has corrected gets "by": "hand" and is never overwritten, as long as the photo is the same. What is wall, skin, hair and eye is a picture beside it, measured/<view>_areas.png.
"""
import hashlib, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from skimage.measure import find_contours

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.photos import areas, ears, epic, irises, lids, marks
from likeness.photos.wall import wall
from likeness.shape import rough

PHOTOS = {"front": "albedo_prop", "side": "side_profile"}
LIPS = {f"lip_{ours}_{s}": f"crv_lip_{theirs}_{s}" for s in "lr" for ours, theirs in (("up", "upper_outer"), ("low", "lower_outer"), ("up_in", "upper_inner"), ("low_in", "lower_inner"), ("dip", "philtrum"))}
LIPS |= {f"cheek_fold_{s}": f"crv_nasolabial_{s}" for s in "lr"}


def place(at, sure=1.0, **more):
    at = np.atleast_2d(np.asarray(at, float))
    return dict(at=at.round(2).tolist(), sure=np.broadcast_to(np.asarray(sure, float), len(at)).round(2).tolist(), by="program", **more)


def outline(im, every=3.0):
    """The edge of the person against the wall, one place every few pixels."""
    seen = cv2.GaussianBlur(wall(((im / 255.0) ** 2.2).astype(np.float32)), (0, 0), 1.0)
    line = max(find_contours(seen, 0.5), key=len)[:, ::-1]
    return epic.even(line, max(2, int(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / every)))


def beside(at, field):
    """What the areas say right inside the outline: the most frequent area but the wall."""
    x, y = np.asarray(at).round().astype(int).T
    near = np.stack([field[np.clip(y + dy, 0, field.shape[0] - 1), np.clip(x + dx, 0, field.shape[1] - 1)] for dx in (-4, 0, 4) for dy in (-4, 0, 4)])
    return np.array([np.bincount(one[one != areas.WALL], minlength=4).argmax() if (one != areas.WALL).any() else areas.WALL for one in near.T])


def part(job):
    """One ear or the nose, in a process of its own: they take longest."""
    import torch
    torch.set_num_threads(2)
    name, what, im, cam, p, skin = job
    got = ears.find(im, cam, p, left=what != "ear_r", skin=skin, nose=what == "nose")
    return name, what, place(got["places"], got["sure"] * np.clip(2 * got["trust"], 0, 1) * 0.7, points=got["points"].tolist(), across=got["across"].round(3).tolist(), misfit=round(float(got["misfit"]), 2))


def view(name, im, found, lines):
    """-> places, and the areas. The places of an ear or the nose, which part() adds, say which points of the standard head they are ("points"), and which way is across their line: along it a point may slide."""
    size, out = epic.SURE * found["high"] / 500, {}
    out["marks"] = place(found["marks"], 0.6)                           # a pixel or two off, and learned as such by marks.py
    for ours, theirs in LIPS.items():
        if theirs in lines:
            out[ours] = place(lines[theirs]["at"], float(lines[theirs]["off"] <= 2 * size))
    front = name == "front"
    eyes = lids.read(im, lines, found["marks"] if front else None)
    out |= {k: place(v["at"], v["sure"]) for k, v in eyes.items()}
    edge = outline(im)
    if front:
        out |= {k: place(v["at"], v["sure"], r=round(v["r"], 2)) for k, v in irises.read(im, found["marks"], eyes).items()}
        field, line = areas.read(im, found["marks"], eyes)
        if line is not None:
            out["hairline"] = place(line, 0.8)
    else:
        field, _ = areas.read(im, found["marks"], front=False)
    what = beside(edge, field)
    out["outline_skin"], out["outline_hair"] = place(edge[what == areas.SKIN]), place(edge[what == areas.HAIR])
    return out, field


def keep(new, old):
    """Puts places a person has corrected back in. -> names of those that belonged to another photo and are lost to the new one"""
    lost = []
    for name, was in old.items():
        for what, one in was.get("places", {}).items():
            if one.get("by") != "hand":
                continue
            if name in new and new[name]["sha1"] == was["sha1"]:
                new[name]["places"][what] = one
            else:
                lost.append(f"{name}: {what}")
    return lost


def look(out):
    """What a person should look at."""
    say = []
    for name, one in out.items():
        for what, v in one["places"].items():
            if v["by"] == "program" and not max(v["sure"], default=0):
                say.append(f"{name}: {what}")
    return say


def main(who):
    import check_photos
    home, app = ROOT / f"characters/{who}", check_photos.finder()
    from core.canonical_refs import find_canonical_file
    photos = {name: path for name, sheet in PHOTOS.items()
              if (path := find_canonical_file(home / "reference", sheet)) is not None}
    held = {name: path.read_bytes() for name, path in photos.items()}                                     # read once: somebody may exchange them meanwhile
    ims = {name: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for name, b in held.items()}
    found = {name: check_photos.face(app, im) for name, im in ims.items()}
    if None in found.values():
        raise SystemExit("no face found in: " + ", ".join(k for k, v in found.items() if v is None))
    p, cams, _ = rough.solve([dict(marks=found[name]["marks"], yaw=found[name]["yaw"], size=ims[name].shape[1::-1]) for name in ims])
    lines = epic.seen({name: held[name] for name in ims})
    out, jobs = {}, []
    (home / "measured").mkdir(exist_ok=True)
    for (name, im), cam in zip(ims.items(), cams):
        f = found[name]
        places, field = view(name, im, {**f, "high": f["box"][3] - f["box"][1]}, lines[name])
        jobs += [(name, what, im, cam, p, field == areas.SKIN) for what in (("ear_l", "ear_r", "nose") if name == "front" else ("ear_l" if cam["yaw"] > 0 else "ear_r", "nose"))]
        out[name] = dict(photo=f"reference/{photos[name].name}", sha1=hashlib.sha1(held[name]).hexdigest(), size=list(im.shape[1::-1]), camera={k: np.asarray(v, float).round(4).tolist() for k, v in cam.items()}, places=places)
        cv2.imwrite(str(home / f"measured/{name}_areas.png"), field)
        out[name]["areas"] = f"measured/{name}_areas.png"
    with ProcessPoolExecutor(5) as pool:
        for name, what, one in pool.map(part, jobs):
            out[name]["places"][what] = one
    page = home / "measured.json"
    lost = keep(out, json.loads(page.read_text())) if page.exists() else []
    page.write_text(json.dumps(out) + "\n")
    print(f"{who}: {sum(len(v['at']) for one in out.values() for v in one['places'].values())} places in {', '.join(out)}")
    for what in look(out):
        print(f"  UNSURE, look yourself: {what}")
    for what in lost:
        print(f"  corrected by hand on a photo that is gone, please look again: {what}")


if __name__ == "__main__":
    main(*sys.argv[1:])
