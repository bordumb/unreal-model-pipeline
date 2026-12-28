"""Orchestrate existing character checks without changing a fit or capturing new frames."""

from html import escape
import json
from urllib.parse import quote
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[4]
DIAG = Path(__file__).resolve().parents[1]
BIN = ROOT / "out/cpp"
PY = sys.executable


# These predate the shared CLI. Their jobs have custom arguments, or they
# are supporting libraries and interactive tools. Never grandfather new checks.
EXISTING = frozenset("""
ears/report.mm ears/report.py
eyes/lashes.mm eyes/lashes.py eyes/orbit.py eyes/review.py
hair/bridges.py hair/check.py hair/fibres.cpp hair/groups.py hair/layers.cpp
hair/lock_check.cpp hair/lower.cpp hair/nape.cpp hair/nape.py hair/scalp.mm
hair/taper_check.cpp hair/wearer.mm
jaw/chin.mm jaw/fit.py jaw/fixed.py jaw/outline.py jaw/refine.cpp jaw/width.cpp
shared/audit.py shared/compare.cpp shared/compare.py shared/opened.py
shared/overall.py shared/package.py shared/preflight.cpp shared/preflight.py
shared/regions.mm shared/relight.py shared/scrim.cpp shared/studio_pair.py
""".split())


def discover(folder):
    found = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix not in {".cpp", ".mm", ".cc", ".cxx", ".py", ".c"} or not path.is_file():
            continue
        if path.name == "__init__.py" or path.relative_to(folder).as_posix() in EXISTING:
            continue
        match = re.fullmatch(r"([a-z][a-z0-9_-]*)\.check\.(cpp|mm)", path.name)
        if not match:
            raise SystemExit(f"Unclassified diagnostic {path}. Use <name>.check.mm or <name>.check.cpp")
        name = match[1]
        if name in found:
            raise SystemExit(f"Duplicate diagnostic {name}: {found[name]} and {path}")
        found[name] = path
    return found


def jobs(home, out, review, previous):
    reserved = {"current", "previous"}
    for job in existing_jobs(home, out, review, previous):
        reserved.add(job[0])
        yield job
    for key in discover(DIAG):
        if key in reserved:
            raise SystemExit(f"Duplicate or reserved diagnostic name: {key}")
        yield key, "native", True, [BIN / (key + "_check"), home, out / key, review, previous]


def existing_jobs(home, out, review, previous):
    """Name, input dependency, whether success requires visual review, command."""
    name = home.name
    hair = home / "hair"
    images = review / "images"
    studio = out / "studio"
    current, old = out / "current", out / "previous"
    yield "preflight", "fit", False, [PY, DIAG / "shared/preflight.py", name, out / "preflight", "--strict"]
    yield (
        "photos",
        "fit",
        False,
        [
            BIN / "likeness",
            "stage",
            "check",
            name,
            "--native-only",
            "--backend",
            "metal",
            "--tag",
            "audit-photos",
        ],
    )
    yield "clearance", "fit", False, [PY, DIAG / "hair/check.py", name, "--pullover"]
    yield "nape", "fit", False, [BIN / "nape_check", hair, home / "look"]
    yield (
        "lashes",
        "fit",
        True,
        [BIN / "lash_check", home, out / "lashes", "6", "Current", hair / "Lashes.glb"],
    )
    for key, mode in (("skin", "--eye-detail"), ("ear-shape", "--ear-shape"), ("helix", "--helix")):
        yield key, "fit", True, [BIN / "refine_face", mode, home, out / key]
    yield (
        "backing",
        "skin",
        True,
        [BIN / "taper_check", home, "--backing", out / "skin/side-unlit.png", out / "backing"],
    )
    yield "chin", "fit", True, [BIN / "chin", home, home / "light/skin.png", out / "chin"]
    yield "package", "package", False, [PY, ROOT / "pipeline.py", "deliver", "--verify", review]
    yield "studio", "capture", False, [PY, DIAG / "shared/studio_pair.py", name, studio]
    yield (
        "ears",
        "capture",
        True,
        [PY, DIAG / "ears/report.py", name, "--render", current, "--out", out / "ears"],
    )
    yield "fibres", "capture", True, [BIN / "fibres", home, review, out / "fibres"]
    for view, other in (("front", "profile"), ("profile", "front")):
        args = [
            BIN / "regions",
            images / view / "original.png",
            images / view / "studio.png",
            images / other / "studio.png",
        ]
        yield view, "capture", True, args
        yield view + "-alignment", "capture", True, [*args, "--alignment"]
    yield (
        "compare",
        "pair",
        True,
        [
            PY,
            DIAG / "shared/compare.py",
            name,
            "--before",
            old,
            "--render",
            current,
            "--out",
            out / "compare",
        ],
    )
    yield "locks", "pair", True, [BIN / "lock_check", home, previous, review, out / "locks", "--reviews"]
    yield "taper", "pair", True, [BIN / "taper_check", home, previous, review, out / "taper"]


def stage_images(review, target, studio=None):
    target.mkdir()
    for view, key in (("front", "front"), ("profile", "side")):
        source = review / "images" / view / "studio.png"
        shutil.copyfile(source, target / (key + ".png"))
        if studio:
            dest = studio / "images" / view
            dest.mkdir(parents=True)
            shutil.copyfile(source, dest / "studio.png")


def validate(home, review, previous=False):
    from likeness.look import deliver

    manifest = deliver.read(review / "manifest.json")
    if manifest["character"] != home.name:
        raise ValueError("Wrong character")
    sources = {deliver.VIEWS[k]: deliver.digest(p) for k, p in deliver.references(home).items()}
    if manifest["sources"] != sources:
        raise ValueError("Reference images changed")
    if not previous:
        current = deliver.fitted_inputs(home)
        # Older deliveries additionally bound a separate head roughness map.
        # Verify it on both sides before comparing the complete input sets.
        roughness = "light/skin_roughness.png"
        if roughness in manifest["inputs"] and roughness not in current:
            texture = "Unreal/Textures/01_skin_roughness.png"
            current[roughness] = deliver.digest(home / roughness)
            if (manifest["files"].get(texture) != current[roughness]
                    or deliver.digest(review / texture) != current[roughness]):
                raise ValueError("Packaged roughness differs from the fitted map")
        if manifest["inputs"] != current:
            raise ValueError("Current fit differs from the packaged fit")
    for view in ("front", "profile"):
        path = f"images/{view}/studio.png"
        if deliver.digest(review / path) != manifest["files"][path]:
            raise ValueError("Studio image differs from manifest")


def gallery(out, report):
    """Link existing audit artifacts without decoding, resizing or duplicating images."""
    title = escape(f"{report['character']} · {report['review']} · {report['scope']}")
    parts = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
body{{background:#181b1e;color:#f1f1eb;font:16px/1.5 system-ui;max-width:1320px;margin:auto;padding:2rem}}
a{{color:#94dfd4;text-decoration:none}}a:hover{{text-decoration:underline}}
nav,section{{display:flex;gap:14px;flex-wrap:wrap}}section a{{flex:1 1 370px;min-width:0}}
img{{display:block;width:100%;max-height:68vh;object-fit:contain;background:#101215}}
h2{{border-top:1px solid #556066;padding-top:1rem;margin-top:2rem}}
small{{color:#b4c0c6;font-weight:400}}.FAIL,.BLOCKED{{color:#ffac8b}}
</style><body><h1>{title}</h1>
<p>Prior review {escape(report["previous"])} · {report["elapsed_seconds"]:.1f} seconds ·
<a href="report.json">Full report</a></p><nav>"""
    ]
    sections = []
    for key, row in report["checks"].items():
        status = row["status"]
        parts.append(f'<a href="#{key}" class="{status}">{key} · {status}</a>')
        sections.append(
            f'<h2 id="{key}">{key} <small class="{status}">{status} · {row["seconds"]:.2f}s · {escape(row["engine"])}</small></h2>'
        )
        if status == "BLOCKED":
            sections.append(f"<p>{escape(row['detail'])}</p>")
        files = [out / (key + ".log"), *sorted((out / key).rglob("*"))]
        if key == "studio":
            for directory in ("current", "previous"):
                files.extend(sorted((out / directory).glob("*.png")))
        links, images = [], []
        for path in files:
            if not path.is_file() or path.is_symlink():
                continue
            name = path.relative_to(out).as_posix()
            href = quote(name)
            if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
                images.append(
                    f'<a href="{href}"><img loading="lazy" alt="{escape(name)}" src="{href}">{escape(name)}</a>'
                )
            else:
                links.append(f'<a href="{href}">{escape(name)}</a>')
        sections.extend(["<p>" + " · ".join(links) + "</p>", "<section>" + "".join(images) + "</section>"])
    parts.append("</nav>")
    if report["omitted"]:
        parts.append("<p>Omitted · " + escape(", ".join(report["omitted"])) + "</p>")
    (out / "index.html").write_text("\n".join(parts + sections + ["</body></html>"]), encoding="utf-8")


def run(home, only):
    if home is None:
        print(" ".join(key for key, *_ in jobs(ROOT, ROOT, ROOT, ROOT)))
        return 0
    home = home.resolve()
    if home.parent != ROOT / "characters" or not re.fullmatch(r"[A-Za-z0-9_-]+", home.name):
        raise SystemExit("Invalid character directory")
    pool = sorted(
        (
            p
            for p in (home / "outputs").glob("review_r*")
            if re.fullmatch(r"review_r\d+", p.name) and p.is_dir() and not p.is_symlink()
        ),
        key=lambda p: int(p.name[8:]),
    )
    review = pool[-1] if pool else home / "outputs" / "missing"
    previous = pool[-2] if len(pool) > 1 else home / "outputs" / "missing"
    start_run = time.monotonic()
    root = ROOT / "out" / home.name / "checks"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
    registry = {key: spec for key, *spec in jobs(home, out, review, previous)}
    unknown = set(only or ()) - registry.keys()
    if unknown:
        out.rmdir()
        raise SystemExit("Unknown check(s): " + ", ".join(sorted(unknown)) + ". Use check --list")
    selected = {k: v for k, v in registry.items() if not only or k in only}
    if "backing" in selected and "skin" not in selected:
        selected = {"skin": registry["skin"], **selected}
    scope = "PARTIAL" if only else "FULL"
    print(scope, home.name, out, flush=True)
    env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts",
        LIKENESS_BUILD=str(BIN),
        LIKENESS_PYTHON=PY,
        NO_ALBUMENTATIONS_UPDATE="1",
    )
    blocked = {}
    needs = {v[0] for v in selected.values()}
    if needs & {"capture", "pair"}:
        try:
            validate(home, review)
            stage_images(review, out / "current", out / "studio")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            blocked["capture"] = blocked["pair"] = str(exc)
    if "pair" in needs and "pair" not in blocked:
        try:
            validate(home, previous, previous=True)
            stage_images(previous, out / "previous")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            blocked["pair"] = str(exc)
    results = {}
    report = dict(
        scope=scope,
        character=home.name,
        review=review.name,
        previous=previous.name,
        omitted=sorted(registry.keys() - selected.keys()),
        checks=results,
    )
    report["manual"] = [
        "Visual sign-off including outdoor views",
        "Controlled relighting or opening the relocated project requires an editor session",
        "Hand-drawn masks, crop plans and alternative fit experiments require separate input",
    ]
    for key, (need, visual, command) in selected.items():
        start = time.monotonic()
        log = out / (key + ".log")
        detail = blocked.get(need, "")
        if need == "skin" and not (out / "skin/side-unlit.png").is_file():
            detail = "No matching unlit profile from skin"
        status = "BLOCKED"
        if not detail:
            try:
                with log.open("w") as stream:
                    commands = [command]
                    if need == "native":
                        commands.insert(0, ["cmake", "--build", BIN, "--target", command[0].name])
                        # Make cannot rebuild a target it has never seen.
                        if not command[0].exists():
                            commands.insert(0, ["cmake", "-S", ROOT / "cpp", "-B", BIN])
                    for args in commands:
                        rc = subprocess.run(
                            args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
                        ).returncode
                        if rc:
                            break
                status = "FAIL" if rc else ("REVIEW" if visual else "PASS")
                detail = log.name
            except OSError as exc:
                detail = str(exc)
        engine = {
            "package": "Python verification",
            "clearance": "C++ packed checks with Python obstacle setup",
            "preflight": "C++/Metal",
            "photos": "C++ ONNX + Metal",
            "studio": "C++ ONNX + Metal",
            "front": "C++ ONNX",
            "profile": "C++ ONNX",
            "front-alignment": "C++ ONNX",
            "profile-alignment": "C++ ONNX",
        }.get(key, "C++")
        results[key] = dict(
            status=status,
            seconds=round(time.monotonic() - start, 3),
            detail=detail,
            engine=engine,
            launcher=Path(command[1] if command[0] == PY else command[0]).name,
        )
        report["elapsed_seconds"] = round(time.monotonic() - start_run, 3)
        report["slowest_first"] = sorted(results, key=lambda k: -results[k]["seconds"])
        print(status, key, detail, flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in report["slowest_first"]:
        item = results[name]
        print(f"{item['seconds']:7.3f}s {name:20} {item['engine']}")
    gallery(out, report)
    print("Gallery", out / "index.html")
    print(scope, "report", out / "report.json")
    return int(any(row["status"] in ("FAIL", "BLOCKED") for row in results.values()))
