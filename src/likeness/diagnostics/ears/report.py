"""Launch the offline native ear comparison on the fitted poses and existing captures."""
import argparse
import sys
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from likeness import label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    for key in ("render", "out", "before", "initial", "flat"):
        parser.add_argument("--" + key, type=Path, required=key in ("render", "out"))
    args = parser.parse_args()
    home = ROOT / "characters" / args.id
    if home.resolve().parent != ROOT / "characters" or home.name != args.id:
        parser.error("expected a character ID")
    executable = Path(os.environ.get("LIKENESS_BUILD", ROOT / "out/cpp")).resolve() / "ear_report"
    if not executable.is_file():
        parser.error("build the ear_report target of portrait-metal first")
    engine = label.unreal() if label.ENGINE.is_file() else "Unreal"
    paths = [p.resolve() if p else "" for p in (args.render, args.out, args.before, args.initial, args.flat)]
    return subprocess.run([executable, home, *paths, engine], cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
