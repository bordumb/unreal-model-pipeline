"""Reproject a newly worn head with a saved stance into a new, separate comparison folder."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from likeness.photos.page import photos
from likeness.shape import clay, heads, pose, wear


def angles(data, views):
    if not data or set(data) != set(views):
        raise ValueError("pose and camera views must match")
    result = {}
    for view, joints in data.items():
        if not view.isidentifier() or set(joints) != set(pose.FREE):
            raise ValueError("invalid view or joint list")
        values = np.array([joints[k] for k in pose.FREE], float)
        if values.shape != (len(pose.FREE),) or not np.isfinite(values).all():
            raise ValueError("invalid angles")
        result[view] = values
    return result


def reproject(home, frozen, out):
    page = photos(home)
    shape = home / "shape"
    cams = json.loads((shape / "cameras.json").read_text())
    if cams != json.loads((frozen / "cameras.json").read_text()):
        raise ValueError("camera changed between captures")
    stance = (frozen / "pose.json").read_bytes()
    turns = angles(json.loads(stance), cams)
    whole, stand = pose.Person(home), wear.stand(shape)
    out.mkdir(parents=True, exist_ok=False)
    for view, x in turns.items():
        area = cv2.imread(str(home / page[view]["areas"]), cv2.IMREAD_GRAYSCALE)
        if area is None or area.shape[::-1] != tuple(cams[view]["size"]):
            raise ValueError("measurement mask missing or on a different grid")
        both = stand.there(pose.follow(whole.portrait(x, stand, view), heads.whole().faces, cams[view], area))
        for part, p in zip(("head", "body"), np.split(both, [len(whole.head.p)])):
            faces = heads.Shape(part).faces
            normals = clay.normals(p, faces) * clay.facing(p, faces)
            if not np.isfinite(p).all() or not np.isfinite(normals).all():
                raise ValueError("invalid posed geometry")
            p.astype(np.float32).tofile(out / f"posed_{view}_{part}.bin")
            normals.astype(np.float32).tofile(out / f"posed_{view}_{part}_normals.bin")
    (out / "pose.json").write_bytes(stance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("home", "frozen", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reproject(args.home, args.frozen, args.out)
