"""Launch the native matched-region comparison on two existing sets of captures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
BUILD = Path(os.environ.get("LIKENESS_BUILD", ROOT / "out/cpp")).resolve()


def at_size(image, size):
    """Expose the native resampler to the eye, orbit, nape and group reports."""
    from PIL import Image

    if image.mode not in ("L", "RGB", "RGBA"):
        raise ValueError("expected an 8-bit greyscale, RGB or RGBA capture")
    if image.size == tuple(size):
        return image.copy()
    dims = (*image.size, len(image.getbands()), *size)
    proc = subprocess.run([BUILD / "compare_check", "--resize", *map(str, dims)],
                          input=image.tobytes(), capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode().strip())
    return Image.frombytes(image.mode, tuple(size), proc.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    for key in ("render", "before", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    home = (ROOT / "characters" / args.id).resolve()
    if home.parent != ROOT / "characters" or home.name != args.id:
        parser.error("expected a character ID")
    binary = BUILD / "compare_check"
    if not binary.is_file():
        parser.error("build the native compare_check target first")
    sys.path.insert(0, str(ROOT / "src"))
    from likeness import label
    title = label.unreal() if label.ENGINE.is_file() else "Unreal"
    return subprocess.run([binary, home, args.before, args.render, args.out, title]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
