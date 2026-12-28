"""Capture a matched Studio pair and call the existing likeness and scorecard checks."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from likeness.look import deliver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shoot", action="store_true")
    parser.add_argument("--times", type=int, choices=(2, 6), default=2)
    parser.add_argument("--backend", choices=("metal", "cpu"), default="metal")
    args = parser.parse_args()
    home = (ROOT / "characters" / args.character).resolve()
    run = args.directory.resolve()
    if home.parent != ROOT / "characters" or not run.is_relative_to(ROOT / "out"):
        parser.error("use a character ID and an output directory under out/")
    refs = deliver.references(home)
    if args.shoot:
        run.mkdir(parents=True)
        (run / "studio").mkdir()
        for label in deliver.VIEWS.values():
            (run / "images" / label).mkdir(parents=True)
        plan = deliver.preset(home, deliver.cameras(home, refs), args.times)
        page = deliver.studio_page(home, plan, run / "studio")
        work = deliver.capture(home, run, page, "studio")
        deliver.collect(work, run, page, "studio")

    native = [str(ROOT / "out/cpp/regions"), "--studio"]
    command = [str(ROOT / "out/cpp/likeness"), "stage", "score", home.name,
               "--native-only", "--backend", args.backend, "--out", str(run / "scorecard")]
    for view, label in deliver.VIEWS.items():
        studio = run / "images" / label / "studio.png"
        native.extend([str(refs[view]), str(studio)])
        command.extend(["--view", label, str(refs[view]), str(studio)])
    measured = subprocess.run([*native, str(run)], cwd=ROOT)
    if measured.returncode not in (0, 2):
        raise RuntimeError("Native Studio face check failed")
    for item in json.loads((run / "likeness.json").read_text()):
        print(item, flush=True)
    with (run / "scorecard.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print(f"Scorecard failed. See {run / 'scorecard.log'}", file=sys.stderr)
    return result.returncode or int(measured.returncode != 0)


if __name__ == "__main__":
    raise SystemExit(main())
