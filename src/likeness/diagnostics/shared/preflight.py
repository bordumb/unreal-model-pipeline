"""Launch the native offline pre-render ('one-shot') readiness audit on a fitted character."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]


def build_dir() -> Path:
    configured = os.environ.get("LIKENESS_BUILD")
    return Path(configured).resolve() if configured else ROOT / "out/cpp"


def run(character: str, out_dir: Path, backend: str = "metal", home: Path | None = None) -> dict:
    binary = build_dir() / "preflight"
    if not binary.is_file():
        raise FileNotFoundError(f"Missing native preflight binary at {binary}; build portrait-metal first")
    char_home = home.resolve() if home is not None else (ROOT / "characters" / character).resolve()
    cmd = [str(binary), str(char_home), str(out_dir), "--backend", backend]
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"preflight exited {proc.returncode}: {msg}")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    return json.loads((out_dir / "preflight.json").read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="Character folder name under characters/")
    parser.add_argument("out", type=Path, help="Fresh output folder under out/")
    parser.add_argument("--backend", choices=("cpu", "metal"), default="metal")
    parser.add_argument("--strict", action="store_true", help="Exit 2 when preflight reports issues")
    args = parser.parse_args(argv)
    report = run(args.id, args.out, backend=args.backend)
    skin = report["skin"]
    print(
        f"skin: shine_ratio={skin['photo_shine_ratio']:.3f} relief={skin['photo_wrinkle_relief']:.2f} "
        f"roughness_ui={skin['effective_roughness_ui']:.3f} shine_risk={skin['shine_risk']} "
        f"uv_hotspots={skin['uv_hotspots_px']} chest_step={skin['chest_crop_step_srgb']:.2f}"
    )
    for view, data in report["views"].items():
        extra = ""
        if "bright_blocker_tubes" in data:
            extra = f" bright_blockers={data['bright_blocker_tubes']}/{data['undercoat_blocker_tubes']}"
        print(
            f"{view}: outline={data['worst_outline_px']:+.2f}px ({data['worst_outline_zone']}) "
            f"holes={data['geometric_holes_px']}px ({data['hole_location']}) "
            f"camo={data['wall_camouflage_px']}px silver_bleed={data['silver_bleed_cm2']:.2f}cm2 "
            f"albedo_corr={data['hair_albedo_correlation']:.3f}{extra}"
        )
    return 2 if (args.strict and report["issues"] > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
