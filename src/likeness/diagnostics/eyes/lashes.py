"""Run the native posed-lid and packed lash diagnostic."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--mesh", nargs=2, metavar=("LABEL", "GLB"), action="append", required=True)
    parser.add_argument("--samples", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(set(label for label, _ in args.mesh)) != len(args.mesh):
        parser.error("each comparison label must be unique")
    binary = Path(os.environ.get("LIKENESS_BUILD", ROOT / "out/cpp")).resolve() / "lash_check"
    if not binary.is_file():
        parser.error(f"missing {binary}, build the lash_check target in the portrait-metal preset")
    cmd = [binary, args.home.resolve(), args.out.resolve(), str(args.samples)]
    for label, path in args.mesh:
        cmd.extend((label, Path(path).resolve()))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode:
        raise SystemExit(result.returncode)
    print(args.out)


if __name__ == "__main__":
    main()
