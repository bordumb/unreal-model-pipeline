"""Relocate a trusted review into an isolated queue and optionally test its real editor opener."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .opened import assemblies, groups, mesh_names, pilot
else:
    from opened import assemblies, groups, mesh_names, pilot

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ("delivery", "graph", "job", "metahuman", "obstacles", "portrait", "studio")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(project, who):
    page = json.loads((project / "delivery.json").read_text())
    if not re.fullmatch(r"[A-Za-z0-9_-]+", who) or who != page["who"]:
        raise ValueError("Wrong packaged character")
    if page["delivery"] != "environment":
        raise ValueError("Expected the packaged environment")
    jobs = assemblies(project, page)
    for name in SCRIPTS:
        if not (project / f"{name}.py").is_file():
            raise FileNotFoundError(name)
    if not (project / "Likeness.uproject").is_file():
        raise FileNotFoundError("Likeness.uproject")
    assets = project / "Content" / who
    for name in ("Person", "Wool", "Hair/Strand"):
        if not (assets / f"{name}.uasset").is_file():
            raise FileNotFoundError(name)
    for script, config, pose in jobs:
        if not (project / f"{script}.py").is_file():
            raise FileNotFoundError(script)
        studio = script.startswith("studio_")
        check_textures(project, config)
        if studio:
            for material in ("Wall", "Mask"):
                if not (assets / f"{material}.uasset").is_file():
                    raise FileNotFoundError(material)
            view = config["views"][pose]
            check_texture(project, view["wall"]["picture"])
            check_texture(project, view["mask"])
        needed = {"Lashes"} if config.get("preset_hair") else {"Hair", "Nape", "Lashes"}
        if not needed.issubset(config["hair"]):
            raise ValueError("Missing fitted hair")
        if pose:
            for mesh in mesh_names(pose).values():
                if not (assets / "Mesh" / f"{mesh}.uasset").is_file():
                    raise FileNotFoundError(mesh)
        for group in groups(config, pose, studio):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", group) or not any((assets / "Hair" / group).rglob("*.uasset")):
                raise FileNotFoundError(f"Missing static mesh group {group}")


def check_textures(project, page):
    for slot in ("head", "body"):
        textures = page["skin"][slot]
        if not textures:
            raise ValueError(f"Empty {slot} texture list")
        for name in textures.values():
            check_texture(project, name)


def check_texture(project, name):
    if not name or Path(name).is_absolute() or not (project / name).resolve().is_relative_to(project / "Textures"):
        raise ValueError(f"Missing or external texture: {name}")
    if not (project / name).is_file():
        raise FileNotFoundError(name)


def relocate(review, scratch):
    """Copy only files recorded under Unreal/; never inherit caches, source assets or plugins."""
    review = review.resolve()
    record = json.loads((review / "manifest.json").read_text())
    who = record["character"]
    project = scratch / "out/likeness"
    project.mkdir(parents=True)
    for entry, digest in record["files"].items():
        if not entry.startswith("Unreal/"):
            continue
        name = Path(entry).relative_to("Unreal")
        source = review / entry
        if (".." in name.parts or source.resolve() != source or
                name.parts[0] in {"Plugins", "Saved", "Intermediate", "Binaries", "serve", "log"}):
            raise ValueError(f"Unexpected project member: {entry}")
        dest = project / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if sha(dest) != digest:
            raise ValueError(f"Changed project member: {entry}")
    check(project, who)
    # The queue checks only for this sentinel. Do not copy a recipe, measurements or photos.
    marker = scratch / "characters" / who / "recipe.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")
    driver = scratch / "src/likeness/ue.py"
    driver.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/likeness/ue.py", driver)
    queue = scratch / "unreal"
    queue.mkdir()
    shutil.copyfile(ROOT / "unreal/serve.py", queue / "serve.py")
    shutil.copyfile(project / "job.py", queue / "job.py")
    shutil.copyfile(Path(__file__).with_name("opened.py"), queue / "opened.py")
    return who


def run(scratch, who):
    """Use ue.py for the ticket, process identity and deadlines, with private startup and stop."""
    spec = importlib.util.spec_from_file_location("package_ue", scratch / "src/likeness/ue.py")
    ue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ue)
    if ue.ROOT != scratch or ue.PID.exists() or ue.BOX.exists():
        raise RuntimeError("Not a fresh queue")
    child = None

    def launch():
        nonlocal child
        # No project bootstrap, global process cleanup, original UE scripts or external Python path.
        env = {k: v for k, v in os.environ.items() if not k.startswith("LIKENESS_") and k != "PYTHONPATH"}
        env.update(UE_PYTHONPATH=str(scratch / "unreal"), PYTHONDONTWRITEBYTECODE="1")
        command = ["nice", "-n", "5", str(ue.ENGINE / "Binaries/Mac/UnrealEditor-Cmd"), str(ue.PROJECT),
                   f"-ExecutePythonScript={scratch / 'unreal/serve.py'}", "-RenderOffscreen",
                   "-unattended", "-nosplash", "-nosound", f"-abslog={ue.LOG}"]
        with (scratch / "editor.txt").open("xb") as log:
            child = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                     cwd=ue.OUT, start_new_session=True, env=env)
        ue.PID.write_text(str(child.pid))
        (scratch / "probe.pid").write_text(str(child.pid))
        if "FAILS" in ue.wait("READY", 0, ue.START) or ue.alive() != child.pid:
            raise RuntimeError(f"Private editor startup failed: {ue.LOG}")

    ue.begin = launch
    sys.path.insert(0, str(ROOT / "src"))
    try:
        if not ue.main("opened", who):
            raise RuntimeError(f"Packaged opener failed: {ue.LOG}")
    finally:
        if child is not None:
            if child.poll() is None:
                # Only the fresh queue can see this marker. No process is signalled by name.
                (ue.BOX / "stop").touch()
            child.wait(timeout=180)
    if child is None or child.returncode:
        raise RuntimeError(f"Private editor failed to exit cleanly: {ue.LOG}")
    report = json.loads((scratch / "opened.json").read_text())
    page = json.loads((ue.OUT / "delivery.json").read_text())
    for script, config, pose in assemblies(ue.OUT, page):
        studio = script.startswith("studio_")
        entry = report if not pose else report["studio" if studio else "poses"][pose]
        if entry["who"] != who or Path(entry["project"]) != ue.OUT:
            raise ValueError("Wrong editor receipt")
        views = {pose} if studio else set(config["views"])
        if entry.get("pilot") != (pose or pilot(config["views"])) or set(entry.get("cameras", {})) != views:
            raise ValueError("Wrong camera receipt")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="Trusted review folder containing manifest.json and Unreal/")
    parser.add_argument("--editor", action="store_true", help="Run the editor once on the private copy")
    args = parser.parse_args()
    (ROOT / "out").mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=ROOT / "out", prefix="packaged-"))
    print(scratch, flush=True)
    who = relocate(args.review, scratch)
    if args.editor:
        run(scratch, who)
    else:
        print("Relocation verified offline. No editor started.")


if __name__ == "__main__":
    main()
