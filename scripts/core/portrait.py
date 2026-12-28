"""Coordinate one local portrait. Existing stages own the fit, package and audit."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


# Order matters. The whole portrait and every partial refit use this sequence.
FIT = ("solve", "match", "wear", "pose", "skin", "hair", "lashes",
       "studio-live", "coat-live", "eyes-live", "strands", "gloss-live")
FULL = ("check", "read", *FIT)
COLOUR = ("strands", "gloss-live")
GROOM = ("hair", "coat-live", *COLOUR)
FIXES = {
    "collar": ((), "Refit the pullover and check clearance in delivery"),
    "scalp": (("skin", *GROOM), "Reproject scalp and skin, regenerate the groom and calibrate its material"),
    "jaw-front": (FIT, "Solve the head with the guarded jaw fit and rebuild everything downstream"),
    "skin": (("skin", "coat-live"), "Reproject skin and run full coat feedback"),
    "chin": (("coat-live",), "Run full coat feedback including guarded chin correction"),
    "shoulder": (("coat-live",), "Run full coat feedback including guarded shoulder correction"),
    "eyes": (("eyes-live",), "Fit iris, sclera and pupil appearance"),
    "lashes": (("lashes",), "Regenerate the fitted lashes"),
    "hair": (GROOM, "Regrow the groom, update scalp backing and fit colour"),
    "hair-color": (COLOUR, "Fit tint, contrast and gloss. Regrow mesh-based silver or beard colours"),
}

# A diagnostic can measure the result of several fitters. Reuse their stage
# definitions so a named check cannot bypass a future dependency.
CHECK_FIXES = {
    "ears": ("skin",),
    "nape": ("hair",),
    "ear-sweep": ("hair",),
    "locks": ("hair",),
    "taper": ("scalp",),
    "backing": ("scalp",),
    "rear": ("scalp",),
    "outdoors": ("jaw-front", "scalp", "collar"),
}


def apply_options(parser):
    parser.set_defaults(rebuild=True, front=None, profile=None)
    parser.add_argument("name", nargs="?", metavar="ID", help="Existing character folder name")
    parser.add_argument("--list", action="store_true", help="List fixes and report-only checks")
    parser.add_argument("--dry-run", action="store_true", help="Print the stage plan without running it")
    parser.add_argument("--review-rejected", action="store_true",
                        help="Render rejected photos for review and retain failure status")
    for name, (_, description) in FIXES.items():
        parser.add_argument("--" + name, dest="fixes", action="append_const", const=name, help=description)
    for name, fixes in CHECK_FIXES.items():
        parser.add_argument("--" + name, dest="fixes", action="append_const", const=name,
                            help="Run " + " + ".join("--" + fix for fix in fixes))


def apply_plan(args, home=None):
    from likeness.diagnostics.shared import audit

    if args.list:
        if args.name or args.fixes or args.dry_run or args.review_rejected:
            raise SystemExit("Use apply --list by itself.")
        print("Without a fix flag, apply refits from the reference photos. Fix flags reuse measurements.")
        print("Every run checks the photos, fits the selected stages, delivers a new review and audits it.")
        for name, (steps, description) in FIXES.items():
            print(f"  --{name}  {description} ({', '.join(steps) or 'deliver'})")
    elif not args.name:
        raise SystemExit("Provide a character ID or use apply --list.")
    if args.list:
        for name, fixes in CHECK_FIXES.items():
            print(f"  --{name}  Run " + " + ".join("--" + fix for fix in fixes))
        checks = [key for key, *_ in audit.jobs(audit.ROOT, audit.ROOT, audit.ROOT, audit.ROOT)]
        print("Report-only checks · " + ", ".join(k for k in checks if k not in FIXES and k not in CHECK_FIXES))
        return
    selected = FULL
    if args.fixes:
        fixes = {fix for name in args.fixes for fix in CHECK_FIXES.get(name, (name,))}
        if "hair-color" in fixes:
            recipe = json.loads((home / "recipe.json").read_text())
            traits = recipe.get("hair_traits") or {}
            if recipe.get("beard_traits") or (traits.get("graying") or {}).get("ratio"):
                fixes.add("hair")
        needed = {stage for fix in fixes for stage in FIXES[fix][0]}
        selected = ("check", *(stage for stage in FIT if stage in needed))
    label = "Dry run" if args.dry_run else "Apply"
    print(f"{label} · Metal · " + " → ".join(("photo check", *selected[1:], "deliver", "full audit")), flush=True)
    return selected


def prerequisites(root):
    build = root / "out/cpp"
    heads = root / "models/heads"
    models = Path.home() / ".insightface/models/antelopev2"
    engine = Path(os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8")) / "Engine"
    for path in (build / "likeness", engine / "Binaries/Mac/UnrealEditor-Cmd",
                 engine / "Plugins/MetaHuman/MetaHumanCharacter/Content/Optional",
                 *(heads / f"{part}_{key}.bin" for part in ("head", "body") for key in ("faces", "kinds", "uv")),
                 heads / "Ada.bin", heads / "marks_106.npz",
                 *(models / f"{name}.onnx" for name in ("scrfd_10g_bnkps", "2d106det", "1k3d68", "glintr100"))):
        if not path.exists():
            yield str(path)
    for module in ("numpy", "scipy", "skimage", "cv2", "PIL", "torch", "insightface", "onnxruntime"):
        if importlib.util.find_spec(module) is None:
            yield module
    if not shutil.which("cmake"):
        yield "cmake"


def commands(root, key, steps=FULL):
    cli = root / "out/cpp/likeness"
    for step in steps:
        if step == "strands":
            yield step, [sys.executable, root / "src/likeness/ue.py", step, key]
            continue
        editor = step in ("read", "wear", "pose") or step.endswith("-live")
        yield step, [cli, "stage", step, key, "--backend", "metal", "--tag", "portrait-" + step,
                     "--allow-editor" if editor else "--native-only"]
    for task in ("deliver", "check"):
        yield "audit" if task == "check" else task, [sys.executable, root / "pipeline.py", task, key]


def run(root, args, create):
    import fcntl

    steps = FULL
    if args.cmd == "apply" and (args.list or not args.name):
        apply_plan(args)
        return 0
    if args.review_rejected and not args.rebuild:
        raise SystemExit("--review-rejected requires --rebuild")
    if args.rebuild:
        if args.front or args.profile:
            raise SystemExit("--rebuild reads existing reference photos. Omit --front and --profile.")
        home = root / "characters" / args.name
        if (not args.name or home.name != args.name or home.resolve().parent != (root / "characters").resolve()
                or home.is_symlink() or not (home / "recipe.json").is_file()):
            raise SystemExit("Expected an existing character ID and recipe.")
        if args.cmd == "apply":
            steps = apply_plan(args, home)
        sources = []
        for stem in ("albedo_prop", "side_profile"):
            files = [p for p in (home / "reference").glob(stem + ".*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if len(files) != 1:
                raise SystemExit(f"Expected one reference photo for {stem}.")
            sources.append((files[0], stem))
    else:
        if not args.front or not args.profile:
            raise SystemExit("Provide --front and --profile or use --rebuild with an existing ID.")
        sources = [(args.front.resolve(), "albedo_prop"), (args.profile.resolve(), "side_profile")]
    for file, _ in sources:
        if not file.is_file() or file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise SystemExit(f"Expected a JPEG or PNG file: {file}")
    if sources[0][0].samefile(sources[1][0]):
        raise SystemExit("Provide separate front and profile photographs.")
    if args.cmd == "apply" and args.dry_run:
        return 0
    missing = list(prerequisites(root))
    if missing:
        raise SystemExit("Portrait setup incomplete. See docs/setup.md. Missing:\n  " + "\n  ".join(missing))
    if not args.rebuild:
        home = create(args)
        for file, stem in sources:
            shutil.copyfile(file, home / "reference" / (stem + file.suffix.lower()))
    work = root / "out" / home.name
    work.mkdir(parents=True, exist_ok=True)
    with (work / "portrait.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if "read" not in steps:
            from likeness.photos.page import photos
            from likeness.hair.facial import preset

            if not (home / "measured.json").is_file() or not {"front", "side"} <= photos(home).keys():
                raise SystemExit("Targeted fixes require both measurements. Use apply without fix flags first.")
            if "gloss-live" in steps and preset(home):
                raise SystemExit("This fix requires a photographic groom. Preset hair is unsupported.")
            if any((home / name).is_symlink() for name in ("look", "light", "shape", "hair", "hair/Lashes.glb")):
                raise SystemExit("Targeted fixes require local fit directories and lashes.")
            if (home / "look/.capture-pending").exists():
                raise SystemExit("Inspect look/.capture-pending before applying fixes.")
        return execute(root, home, work, args, steps)


def execute(root, home, work, args, steps=FULL):
    env = dict(os.environ, LIKENESS_PYTHON=sys.executable, LIKENESS_BUILD=str(root / "out/cpp"),
               LIKENESS_BACKEND="metal", PYTHONPATH=f"{root}/src:{root}/scripts",
               NO_ALBUMENTATIONS_UPDATE="1", LIKENESS_ANTELOPE=str(Path.home() / ".insightface/models/antelopev2"))
    folders = ("shape", "light", "look", "hair")
    # A solver run invalidates every fitted artifact. Smaller repairs resume
    # from existing maps and meshes and need only back up their writable paths.
    fresh = "solve" in steps
    if fresh:
        generated = (*folders, "replay")
        if "read" in steps:
            generated += ("measured", "measured.json")
    else:
        generated = ("look",)  # delivery also publishes the fitted pullovers
        if "coat-live" in steps:
            generated += ("light",)
        if "hair" in steps:
            generated += ("hair",)
        elif "lashes" in steps:
            generated += ("hair/Lashes.glb",)
    archive = None
    saved = []
    ready = delivered = False
    rejected = 0
    try:
        for stage, command in commands(root, home.name, steps):
            if stage == (steps[1] if len(steps) > 1 else "deliver"):  # first mutating stage, after photo acceptance
                if args.rebuild:
                    archive = Path(tempfile.mkdtemp(prefix="before-portrait-", dir=work))
                    print(f"Previous fit saved in {archive}", flush=True)
                    shutil.copy2(home / "recipe.json", archive / "recipe.json")
                    for name in generated:
                        if (home / name).exists() or (home / name).is_symlink():
                            (archive / name).parent.mkdir(exist_ok=True)
                            if fresh:
                                (home / name).rename(archive / name)
                            elif (home / name).is_dir():
                                shutil.copytree(home / name, archive / name, symlinks=True)
                            else:
                                shutil.copy2(home / name, archive / name)
                            saved.append(name)
                    ready = True
                if fresh:
                    for name in folders:
                        (home / name).mkdir(exist_ok=True)
            print(f"Portrait {home.name} · {stage}", flush=True)
            start = time.perf_counter()
            review = stage == "check" and args.review_rejected
            if review:
                result = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True)
                print(result.stdout, end="", flush=True)
            else:
                result = subprocess.run(command, cwd=root, env=env)
            status = result.returncode
            print(f"Portrait time {stage} {time.perf_counter() - start:.3f} {status}", flush=True)
            if review and status == 1 and any(line.startswith("REJECT:") for line in result.stdout.splitlines()):
                print("Rendering for review only. Source rejection remains a failure.", flush=True)
                rejected = status
                continue
            if status:
                print(f"{stage} reported problems. Inspect the output above. Character folder: {home}", file=sys.stderr)
                return status
            if stage == "deliver":
                delivered = True
        return rejected
    finally:
        if archive and not delivered and (fresh or ready):
            if ready:
                failed = archive / "incomplete"
                failed.mkdir()
                for name in generated:
                    if (home / name).exists() or (home / name).is_symlink():
                        (failed / name).parent.mkdir(exist_ok=True)
                        (home / name).rename(failed / name)
                if not (home / "recipe.json").is_file() or (home / "recipe.json").read_bytes() != (archive / "recipe.json").read_bytes():
                    if (home / "recipe.json").exists():
                        (home / "recipe.json").rename(failed / "recipe.json")
                    shutil.copy2(archive / "recipe.json", home / "recipe.json")
            for name in saved:
                (archive / name).rename(home / name)
            print(f"Restored previous fit for {home.name}.", flush=True)
