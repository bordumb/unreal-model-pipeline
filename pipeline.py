#!/usr/bin/env python3
"""Headless Unreal Engine 5.8 MetaHuman pipeline CLI (Ports & Adapters).

Profiles (composable stage presets; native Unreal 5.8 GPU studio renderer is default):
  --profile baseline  : Pure Unreal presets + parametric body + landmarks + native Unreal render
  --profile conform   : Baseline + neural tracking + 2D/side 3D conform + native Unreal render
  --profile full      : Conform + skin detail (when --renderer blender) + universal quality audit
  --profile full_r2   : Full + 2nd feedback-weighted iterative conform pass
  --profile neural3d  : True neural 3D face reconstruction (MICA + FLAME 2020) + side/contour refinement + native Unreal render

Examples:
  python3 pipeline.py check
  python3 pipeline.py new "Name" --height 175 --bust 76 --waist 58.5 --hips 87
  python3 pipeline.py run hana_7ymjw7 --profile baseline
  python3 pipeline.py run hana_7ymjw7 --profile conform
  python3 pipeline.py run hana_7ymjw7 --profile full
  python3 pipeline.py run hana_7ymjw7 --profile full_r2 --side-source real --skin-mode detail
"""
import argparse, json, os, pathlib, re, secrets, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
CHARS = ROOT / "characters"
OUT = ROOT / "out"
PROJECT = OUT / "unreal/Pipeline.uproject"
ENGINE = pathlib.Path(os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8")) / "Engine"
DATA = ENGINE / "Plugins/MetaHuman/MetaHumanCharacter/Content/Optional"
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"

sys.path.insert(0, str(ROOT / "scripts"))
from core import adapters as ad
from core import portrait as portraits
from core.capabilities import detect_capabilities
from core.canonical_refs import find_canonical_file
from core.ports import CharacterContext, PROFILES, build_config
from core.runner import run_pipeline


def resolve_char(name: str) -> pathlib.Path:
    direct = CHARS / name
    if (direct / "recipe.json").exists():
        return direct
    if name.startswith("p_"):
        for m in CHARS.glob("*/meta.json"):
            if json.loads(m.read_text()).get("id") == name:
                return m.parent
    matches = sorted(CHARS.glob(f"{name}_*/recipe.json"))
    if len(matches) == 1:
        return matches[0].parent
    if len(matches) > 1:
        raise SystemExit("FAILS  ambiguous name: " + ", ".join(m.parent.name for m in matches))
    raise SystemExit(f"FAILS  character not found: {name}")


def make_ctx(char_arg: str) -> CharacterContext:
    folder = resolve_char(char_arg)
    ref_albedo = find_canonical_file(folder / "reference", "albedo_prop")
    return CharacterContext(
        root=ROOT,
        char_dir=folder,
        name=folder.name,
        out_dir=OUT / folder.name,
        project_path=PROJECT,
        engine_dir=ENGINE,
        recipe_path=folder / "recipe.json",
        ref_albedo=ref_albedo,
    )


def cmd_check(_args) -> int:
    faults = []
    if not (ENGINE / "Binaries/Mac/UnrealEditor-Cmd").exists():
        faults.append(f"Unreal 5.8 not found at {ENGINE.parent}")
    elif not DATA.exists():
        faults.append("MetaHuman Creator Core Data missing in UE 5.8")
    if subprocess.run(["xcrun", "-find", "metal"], capture_output=True).returncode != 0:
        faults.append("Apple Metal Toolchain missing (xcodebuild -downloadComponent MetalToolchain)")
    if not ad.find_blender():
        faults.append("Blender not found")
    for mod in ("PIL", "numpy", "scipy"):
        try:
            __import__(mod)
        except ImportError:
            faults.append(f"Python package missing: {mod}")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < 20:
        faults.append(f"low disk space: {free:.0f} GB free")
    if faults:
        for f in faults:
            print("FAILS ", f)
        return 1
    caps = detect_capabilities(ROOT, ENGINE)
    print(f"holds  Unreal 5.8, MetaHuman Core Data, Metal Toolchain, Blender, and Python deps ready ({free:.0f} GB free)")
    print(
        f"caps   {caps.os_name}/{caps.arch} ({caps.gpu_tier}) | "
        f"reconstructors={list(caps.available_reconstructors)} | "
        f"hair_strands={'SM6' if caps.supports_true_hair_strands else 'cards(SM5)'} | "
        f"cloud_face={caps.cloud_endpoint or 'unconfigured'} | "
        f"cloud_hair={caps.cloud_hair_endpoint or 'unconfigured'}"
    )
    return 0


def create_character(args) -> pathlib.Path:
    CHARS.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", args.name.strip().lower()).strip("_") or "character"
    short = "".join(secrets.choice(ALPHABET) for _ in range(6))
    cid = f"p_{short}"
    folder = CHARS / f"{slug}_{short}"
    (folder / "inputs").mkdir(parents=True)
    (folder / "reference").mkdir(parents=True)
    meta = {
        "id": cid, "folder": folder.name, "name": args.name, "slug": slug,
        "measurements_cm": {"height": args.height, "bust": args.bust, "waist": args.waist, "hips": args.hips},
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent="\t") + "\n")
    recipe = {
        "id": cid, "who": f"{args.name} ({cid})",
        "mix": {"Jelena": 0.4, "Vivian": 0.35, "Celeste": 0.25},
        "body": {
            "masculine/feminine": 1.8, "fat": -1.5, "muscularity": 0.25,
            "height": args.height, "chest": args.bust, "underbust": max(62.0, args.bust - 12.0),
            "waist": args.waist, "hip": args.hips, "neck": 31.0, "neck_base": 33.5, "neck_length": 10.0,
        },
        "skin": {"number": 17, "u": 0.10, "v": 0.18, "fair": 0.3, "translucent": 0.3},
        "eyes": {"threads": [0.38, 0.50, 0.52], "ground": [0.10, 0.20, 0.22], "collar": [0.32, 0.40, 0.30], "white": [0.85, 0.82, 0.79], "veins": 0.22},
        "hair": {"style": "Hair_S_Updo", "colour": [0.12, 0.08, 0.04]},
        "brows": {"style": "Eyebrows_M_SlightArch", "colour": [0.025, 0.017, 0.011]},
        "grooms": {
            "hair": {"style": "Hair_S_Updo", "params": {"Melanin": 0.48, "Redness": 0.24}},
            "eyebrows": {"style": "Eyebrows_M_SlightArch", "params": {"Melanin": 0.65}},
            "eyelashes": {"style": "Eyelashes_S_Thin"},
        },
        "clothing": {"package": "/MetaHumanCharacter/Optional/Clothing/WI_DefaultGarment", "params": {"PrimaryColorShirt": [0.16, 0.17, 0.19, 1.0]}},
    }
    (folder / "recipe.json").write_text(json.dumps(recipe, indent="\t") + "\n")
    print(f"created  {cid}  {folder.relative_to(ROOT)}/")
    return folder


def cmd_new(args):
    create_character(args)
    return 0


def _run_one(fn, ctx, cfg) -> int:
    res = fn(ctx, cfg)
    if not res.ok:
        print(f"FAILS  [{res.stage}] {res.summary}")
        return 1
    print(f"holds  [{res.stage}] {res.summary}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Headless Unreal 5.8 MetaHuman Pipeline (Ports & Adapters)")
    sub = p.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser("check", help="Check this workstation, or run all diagnostics for a fitted character")
    check.add_argument("character", nargs="?")
    check.add_argument("--only", nargs="+", metavar="CHECK", help="Explicit partial run of named diagnostics")
    check.add_argument("--list", action="store_true", help="List character diagnostics")

    apply = sub.add_parser("apply", allow_abbrev=False,
                           help="Refit all or selected features, deliver a new review and run all checks",
                           description="Refit from the photos by default. Fix flags reuse measurements and run together.")
    portraits.apply_options(apply)

    portrait = sub.add_parser("portrait", help="Fit two studio photos, deliver an Unreal project and run all checks")
    portrait.add_argument("--front", type=pathlib.Path)
    portrait.add_argument("--profile", type=pathlib.Path)
    portrait.add_argument("--rebuild", action="store_true", help="Refit an existing character ID from reference photos, keeping previous outputs")
    portrait.add_argument("--review-rejected", action="store_true", help="On rebuild, allow a review render of rejected photos and retain failure status")

    pn = sub.add_parser("new")
    for parser in (pn, portrait):
        parser.add_argument("name")
        parser.add_argument("--height", type=float, default=175.0)
        parser.add_argument("--bust", type=float, default=84.0)
        parser.add_argument("--waist", type=float, default=62.0)
        parser.add_argument("--hips", type=float, default=89.0)

    for c in ("validate", "overlay", "track", "albedo", "hair"):
        pc = sub.add_parser(c)
        pc.add_argument("character")

    pc = sub.add_parser("conform")
    pc.add_argument("character")
    pc.add_argument("--reconstructor", choices=["auto", "tps2d", "mica", "3ddfa3"], default="auto")
    pc.add_argument("--side-source", choices=["auto", "real", "clay", "none"], default="auto")

    pr = sub.add_parser("render")
    pr.add_argument("character")
    pr.add_argument("--renderer", choices=["unreal", "blender"], default="unreal")
    pr.add_argument("--stock-skin", action="store_true")
    pr.add_argument("--hair-mode", choices=["auto", "stock", "custom"], default="auto")

    prev = sub.add_parser("review")
    prev.add_argument("character")
    prev.add_argument("--tag", default="latest")
    prev.add_argument("--retrack", action="store_true")
    prev.add_argument("--side-source", choices=["auto", "real", "clay", "none"], default="auto")

    pb = sub.add_parser("build")
    pb.add_argument("character")
    pb.add_argument("--cloud", action="store_true")

    pav = sub.add_parser("apply-verts", help="Validate & apply custom 24,049-vertex target_head_verts.json directly in Unreal 5.8")
    pav.add_argument("character")
    pav.add_argument("verts_json", help="Path to JSON with {'uv': [[u,v],...], 'target': [[x,y,z],...]} in Unreal cm")
    pav.add_argument("--tag", default="manual_verts", help="Label for the local run record")
    pav.add_argument("--dry-run", action="store_true", help="Validate coordinates & displacement stats without launching Unreal")

    delivery = sub.add_parser("deliver", help="Package a fitted likeness and its front and profile Unreal comparison")
    source = delivery.add_mutually_exclusive_group(required=True)
    source.add_argument("character", nargs="?", help="Character folder, short name or ID")
    source.add_argument("--verify", type=pathlib.Path, metavar="FOLDER", help="Check an existing package offline")
    delivery.add_argument("--draft", action="store_true", help="Quick 1x views instead of final 6x captures")

    prun = sub.add_parser("run")
    prun.add_argument("character")
    prun.add_argument("--profile", choices=list(PROFILES.keys()), default="auto",
                      help="Preset stage composition: auto | baseline | conform | full | full_r2 | neural3d | 3ddfa3")
    prun.add_argument("--compute", choices=["auto", "local", "cloud"], default=None,
                      help="Compute routing policy: auto (best local + cloud burst if configured) | local | cloud")
    prun.add_argument("--renderer", choices=["unreal", "blender"], default=None,
                      help="Preview renderer: unreal (default native UE 5.8 GPU) | blender (EEVEE fallback)")
    prun.add_argument("--reconstructor", choices=["auto", "tps2d", "mica", "3ddfa3"], default=None,
                      help="3D head reconstructor backend: auto | tps2d | mica (FLAME 2020) | 3ddfa3 (open weights, zero sign-up)")
    prun.add_argument("--conform", action="store_true", help="Shorthand for --profile full")
    prun.add_argument("--passes", type=int, default=None, help="Override number of conform passes (0, 1, 2)")
    prun.add_argument("--no-auto-converge", action="store_true", help="Disable automatic Pass 2 on geometric FAILs")
    prun.add_argument("--side-source", choices=["auto", "real", "clay", "none"], default=None)
    prun.add_argument("--skin-mode", choices=["stock", "detail"], default=None)
    prun.add_argument("--hair-mode", choices=["auto", "stock", "custom"], default=None,
                      help="Hair groom source: auto (Runpod SAFE-Hair .abc when configured, else stock) | stock | custom")
    prun.add_argument("--no-nose-anchors", action="store_true")
    prun.add_argument("--no-symmetry", action="store_true")
    prun.add_argument("--cloud", action="store_true")
    prun.add_argument("--no-review", action="store_true")
    prun.add_argument("--tag", default=None)

    args = p.parse_args()
    if args.cmd == "check" and not args.character and not args.list:
        if args.only:
            p.error("--only requires a character")
        return cmd_check(args)
    if args.cmd == "new":
        return cmd_new(args)

    if args.cmd in ("deliver", "check", "portrait", "apply"):
        python = ROOT / ".venv_mica/bin/python3"
        if python.is_file() and pathlib.Path(sys.prefix).resolve() != python.parent.parent.resolve():
            return subprocess.run([str(python), str(ROOT / "pipeline.py"), *sys.argv[1:]]).returncode
        sys.path.insert(0, str(ROOT / "src"))
        if args.cmd in ("portrait", "apply"):
            return portraits.run(ROOT, args, create_character)
        if args.cmd == "check":
            from likeness.diagnostics.shared.audit import run
            return run(None if args.list else resolve_char(args.character), args.only)
        from likeness.look import deliver
        if args.verify:
            if args.draft:
                p.error("--draft cannot be combined with --verify")
            deliver.verify(args.verify.resolve())
            print("Verified", args.verify)
        else:
            home = resolve_char(args.character).resolve()
            if home.parent != CHARS or not re.fullmatch(r"[A-Za-z0-9_-]+", home.name):
                p.error("Expected a character directly under characters/")
            print(deliver.run(home, 1 if args.draft else deliver.QUALITY))
        return 0

    ctx = make_ctx(args.character)
    if args.cmd == "validate":
        return _run_one(ad.validate_adapter, ctx, build_config("baseline"))
    if args.cmd == "build":
        return _run_one(ad.unreal_build_adapter, ctx, build_config("baseline", cloud=args.cloud))
    if args.cmd == "render":
        if args.renderer == "blender":
            return _run_one(ad.blender_render_adapter(use_stock_skin=True if args.stock_skin else None), ctx, build_config("full", renderer="blender"))
        return _run_one(ad.unreal_render_adapter(use_stock_skin=True if args.stock_skin else None), ctx, build_config("full", renderer="unreal", hair_mode=args.hair_mode))
    if args.cmd == "track":
        return _run_one(ad.unreal_track_adapter, ctx, build_config("full"))
    if args.cmd == "conform":
        return _run_one(ad.unreal_conform_adapter, ctx, build_config("conform", reconstructor=args.reconstructor, side_source=args.side_source))
    if args.cmd == "albedo":
        return _run_one(ad.skin_detail_adapter, ctx, build_config("full"))
    if args.cmd == "hair":
        return _run_one(ad.cloud_hair_adapter, ctx, build_config("auto", compute="cloud", hair_mode="custom"))
    if args.cmd == "overlay":
        return _run_one(ad.overlay_adapter, ctx, build_config("full"))
    if args.cmd == "review":
        return _run_one(ad.review_adapter(force_retrack=args.retrack), ctx, build_config("full", side_source=args.side_source, review_tag=args.tag))
    if args.cmd == "apply-verts":
        return _run_one(
            ad.apply_target_verts_adapter(pathlib.Path(args.verts_json), tag=args.tag, dry_run=args.dry_run),
            ctx,
            build_config("full", renderer="unreal", skin_mode="stock", hair_mode="stock"),
        )
    if args.cmd == "run":
        prof = "full" if (args.conform and args.profile == "baseline") else args.profile
        cfg = build_config(
            prof,
            compute=args.compute,
            renderer=args.renderer,
            reconstructor=args.reconstructor,
            cloud=args.cloud,
            conform_passes=args.passes,
            conform=(args.passes > 0) if args.passes is not None else None,
            auto_converge=False if args.no_auto_converge else None,
            side_source=args.side_source,
            skin_mode=args.skin_mode,
            hair_mode=args.hair_mode,
            nose_anchors=False if args.no_nose_anchors else None,
            symmetrize=False if args.no_symmetry else None,
            review=False if args.no_review else None,
            review_tag=args.tag,
        )
        results = run_pipeline(ctx, cfg)
        return 0 if all(r.ok for r in results) else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
