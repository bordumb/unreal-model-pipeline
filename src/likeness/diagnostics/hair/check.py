"""Recheck the saved strand meshes against the wearer and optional world-space obstacles."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.hair import clearance, facial, repair


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--pullover", action="store_true", help="Check the existing neutral portrait garment")
    parser.add_argument("--solid", type=Path, action="append", default=[],
                        help="Outward XYZ triangles in world cm, saved as a (count, 3, 3) NPY file")
    parser.add_argument("--pose", default="neutral", help="Which nape mesh to check against --solid")
    args = parser.parse_args(argv)
    home = ROOT / "characters" / args.id
    views = list(json.loads((home / "shape/cameras.json").read_text()))
    if args.pose not in ["neutral", *views] or args.pose != "neutral" and not args.solid:
        parser.error("choose neutral or a measured camera for --solid")
    start = perf_counter()
    repair.verify(home, views)
    print(f"Wearer clear in neutral and {', '.join(views)} ({perf_counter() - start:.2f} s)")

    def check(name, triangles, pose):
        nape = "Nape" if pose == "neutral" else f"Nape_{pose}"
        paths = [home / f"hair/{part}.glb" for part in ("Hair", nape, "Lashes", *facial.parts(home))]
        start = perf_counter()
        clearance.check_scene(paths, {name: triangles})
        print(f"{name} clear in {pose} ({len(triangles)} triangles, {(perf_counter() - start)*1000:.2f} ms)")

    if args.pullover:
        (xyz, faces), = clearance.meshes(home / "look/Pullover.glb")
        check("Pullover", xyz[faces[:, ::-1]], "neutral")
    for path in args.solid:
        check(path.name, np.load(path, allow_pickle=False), args.pose)


if __name__ == "__main__":
    main()
