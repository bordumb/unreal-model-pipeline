"""Make a versioned front and profile comparison and a standalone Unreal editor project."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
# ruff: noqa: E402
from likeness import native, ue
from likeness.diagnostics.shared import overall
from likeness.hair import facial, repair
from likeness.look import pullover
from likeness.look.studio import camera, hair_capture, lighting, SKIN
from likeness.photos.page import photos
from likeness.shape import wear


# These are the canonical filenames. "side" is the solver's internal profile key.
VIEWS = overall.VIEWS
MODES = overall.MODES
POSES = tuple(VIEWS)
QUALITY = 6
DEFAULT_LASH_GLOSS = {"Shine": 0.32, "Rough": 0.42, "Scatter": 0.0}


def groom(bearded, preset_hair=False):
    head = [] if preset_hair else ["Hair", "Nape"]
    return [*head, "Lashes", *(["Beard"] if bearded else [])]


def import_groom(home, poses):
    use_preset = bool(facial.preset(home))
    napes = () if use_preset else tuple(f"Nape_{name}" for name in poses)
    parts = [*groom(facial.enabled(home), use_preset), *napes]
    if not ue.main("strands", home.name, "ONLY=" + ",".join(parts)):
        raise RuntimeError("Groom import failed")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def next_output(home):
    outputs = home / "outputs"
    if outputs.is_symlink():
        raise ValueError("The package directory must stay inside the character folder")
    outputs.mkdir(exist_ok=True)
    previous = [int(m[1]) for path in outputs.iterdir()
                if (m := re.fullmatch(r"review_r(\d+)", path.name))]
    return outputs / f"review_r{max(previous, default=0) + 1:02d}"


def references(home):
    measured = photos(home)
    paths = {name: home / measured[name]["photo"] for name in POSES}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if len({digest(path) for path in paths.values()}) != len(VIEWS):
        raise ValueError("Two distinct original photographs are required")
    return paths


def cameras(home, refs):
    cams = read(home / "shape/cameras.json")
    for name in VIEWS:
        with Image.open(refs[name]) as image:
            if list(image.size) != cams[name]["size"]:
                raise ValueError(f"{name}: photograph and calibrated camera sizes disagree")
    return {v: cams[v] for v in VIEWS}


def hair_gloss(home, preset_hair=False):
    path = home / "look/hair.json"
    if path.is_file():
        return read(path)
    if preset_hair:
        return {"any": dict(DEFAULT_LASH_GLOSS)}
    raise FileNotFoundError(path)


def preset(home, cams, times):
    stand = wear.stand(home / "shape")
    preset_spec = facial.preset(home)
    # Only the existing sun and skylight illuminate the outdoor set.
    gloss = hair_gloss(home, bool(preset_spec))
    if any(isinstance(v, dict) for v in gloss.values()):
        gloss = gloss["any"]
    skin = {part: {key: str(home / f"light/{name}.png") for key, name in slots.items()}
            for part, slots in SKIN.items()}
    for slots in skin.values():
        for path in slots.values():
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    out = dict(daylight=dict(left=28., elevation=30., diameter=.5, sun_kelvin=5500.,
                             white_kelvin=5400., sun=7.5, sky=3.8, vignette=.10, bloom=.08,
                             shadow_lift=.018), exposure_bias=-.6, poses=list(POSES), views={name: dict(camera(cams[name], stand), times=times, pullover=True)
                       for name in VIEWS},
               skin=skin, hair=groom(facial.enabled(home), bool(preset_spec)),
               hairlook={**gloss, "ShadowLift": 0.},
               eyes=read(home / "look/eyes.json"))
    if preset_spec:
        out["preset_hair"] = preset_spec
    return out


def studio_page(home, page, folder):
    """Replay the final fitted lights and poses. Only the wall is a fixed grey swatch."""
    stand = wear.stand(home / "shape")
    found = read(home / "light/lamps.json")
    level, shine, boost = (read(home / "look" / (k + ".json"))
                           for k in ("level", "shine", "mask"))
    gloss = hair_gloss(home, bool(page.get("preset_hair")))
    if not page["eyes"] or not gloss:
        raise ValueError("Missing fitted eyes or hair material")
    wall = folder / "gray.png"
    Image.new("RGB", (32, 32), (120, 120, 120)).save(wall)
    views = {}
    for key, view in page["views"].items():
        mask = home / "look" / f"mask_{key}.png"
        if not mask.is_file():
            raise FileNotFoundError(mask)
        if not found[key]["lamps"] or len(level[key]) != 3 or not all(
                math.isfinite(x) and x > 0 for x in (*level[key], boost[key])):
            raise ValueError(f"Missing calibrated lighting for {key}")
        rig = lighting(found[key], stand, level[key], shine[key], mask, boost[key])
        views[key] = dict(view, **rig, pullover=False,
                          wall=dict(picture=str(wall), times=1., plus=0.))
    looks = hair_capture(gloss, views)
    if not any(isinstance(x, dict) for x in gloss.values()):
        looks = {k: looks.copy() for k in views}
    studio = dict(page, views=views, delivery="studio", hairlook=looks)
    studio.pop("daylight", None)
    studio.pop("exposure_bias", None)
    return studio


def fitted_inputs(home):
    """Bind both captures to the same fitted stage outputs, even across queued jobs."""
    bearded = facial.enabled(home)
    use_preset = bool(facial.preset(home))
    paths = ["measured.json", "shape/cameras.json", "shape/stands.json", "shape/pose.json",
             "shape/head.npy", "shape/worn.npy", "shape/worn.bin", "shape/body.bin",
             "light/lamps.json", "light/skin.png", "light/body.png",
             "look/level.json", "look/shine.json", "look/mask.json", "look/eyes.json",
             *(f"hair/{n}.glb" for n in groom(bearded, use_preset))]
    if not use_preset:
        paths.extend(["look/hair.json", "hair/grain.json"])
        looks = hair_gloss(home)
        paths.extend(f"look/locks_{key}.png" for key in POSES if looks.get(key, {}).get("LockField"))
    elif (home / "look/hair.json").is_file():
        paths.append("look/hair.json")
    if bearded or use_preset:
        paths.append("recipe.json")
    for key in POSES:
        paths.extend([f"shape/posed_{key}_head.bin", f"shape/posed_{key}_body.bin",
                      f"look/mask_{key}.png"])
        if not use_preset:
            paths.extend([f"hair/Nape_{key}.glb", f"hair/grain_{key}.png"])
    for name in paths:
        file = home / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing fitted input {name}. Finish the fit before delivery.")
    checks = ("shape/pose.json",) if use_preset else ("shape/pose.json", "hair/grain.json")
    for name in checks:
        if not set(POSES).issubset(read(home / name)):
            raise ValueError(f"Both fitted views required in {name}")
    return {name: digest(home / name) for name in paths}


def prepare(home):
    repair.verify(home, POSES)
    pullover.checked(home, poses=POSES)
    import_groom(home, POSES)
    if not ue.main("pullover", home.name, "VIEWS=" + ",".join(POSES)):
        raise RuntimeError("Pullover import failed")


def collect(work, target, page, mode):
    for name, label in VIEWS.items():
        view = page["views"][name]
        size = tuple(view["size"])
        expected = tuple(x * view["times"] for x in size)
        path = work / f"render_{name}.png"
        folder = target / "images" / label
        with Image.open(path) as source:
            if source.size != expected:
                raise ValueError(f"{name}: expected {expected}, got {source.size}")
            rgb = source.convert("RGB")
        small = rgb.resize(size, Image.Resampling.LANCZOS)
        lo, hi = small.convert("L").getextrema()
        if hi - lo < 8:
            raise ValueError(f"Empty {name} {mode} frame")
        small.save(folder / f"{MODES[mode]}.png")
        if view["times"] > 1:
            rgb.save(folder / f"{MODES[mode]}_large.png", compress_level=2)


def capture(home, work, page, mode):
    folder = work / mode
    folder.mkdir(exist_ok=True)
    write(folder / "studio.json", page)
    if not ue.main("delivery", home.name, f"CAPTURE_DIR={folder}"):
        raise RuntimeError(f"Unreal {mode} capture failed, see {ue.LOG}")
    return folder


def _package_project(target, who, page, studio):
    """Write the one portable project shared by both pairs of captures."""
    dest = target / "Unreal"
    assets = ue.editor_root(ROOT) / "out/likeness/Content" / who
    own = dest / "Content" / who
    page["who"] = who
    shutil.copytree(ROOT / "unreal/project", dest)
    own.mkdir(parents=True)

    # Keep material and texture references at their saved Unreal paths. Include
    # external bulk data on platforms that store it alongside the main asset.
    def copy_asset(name):
        path = assets / f"{name}.uasset"
        if not path.is_file():
            raise FileNotFoundError(path)
        for part in path.parent.glob(f"{path.stem}.*"):
            if part.suffix in (".uasset", ".ubulk", ".uexp", ".uptnl"):
                to = own / part.relative_to(assets)
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(part, to)

    materials = ("Person", "Wool", "Hair/Strand")
    for name in (*materials, "Wall", "Mask"):
        copy_asset(name)
    use_preset = bool(page.get("preset_hair"))
    extra = () if use_preset else ("Hair/Grain", *(f"Hair/Nape_{v}" for v in POSES))
    if use_preset and (assets / "Hair/PresetBinding").is_dir():
        extra = ("Hair/PresetBinding",)
    for folder in ("Mesh", "Hair/Pullover", *(f"Hair/{name}" for name in page["hair"]),
                   *extra, *(f"Hair/Pullover_{v}" for v in POSES)):
        files = sorted((assets / folder).rglob("*.uasset"))
        if not files:
            raise FileNotFoundError(assets / folder)
        for file in files:
            copy_asset(file.relative_to(assets).with_suffix(""))

    # Dynamic textures are read at runtime. Never flatten matching basenames
    # from different input folders or leave an absolute workstation path.
    textures = {}
    (dest / "Textures").mkdir()
    def texture(value):
        path = Path(value).resolve()
        if path not in textures:
            local = Path("Textures") / f"{len(textures):02d}_{path.name}"
            shutil.copyfile(path, dest / local)
            textures[path] = local.as_posix()
        return textures[path]

    for slots in page["skin"].values():
        for key, value in slots.items():
            slots[key] = texture(value)
    studio.update(who=who, skin=page["skin"])
    for view in studio["views"].values():
        view["wall"]["picture"] = texture(view["wall"]["picture"])
        view["mask"] = texture(view["mask"])
    (dest / "portrait.json").write_text(json.dumps(studio, indent=2))
    for script, module, func, pose in (
        ("delivery_side", "delivery", "open_delivery", "side"),
        ("studio_front", "portrait", "open_portrait", "front"),
        ("studio_side", "portrait", "open_portrait", "side"),
    ):
        (dest / f"{script}.py").write_text(
            "from pathlib import Path\nimport runpy\nimport unreal\n\n"
            "folder = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))\n"
            f'runpy.run_path(str(folder / "{module}.py"))["{func}"](folder, pose="{pose}")\n')
    (dest / "delivery.json").write_text(json.dumps(page, indent=2))
    for name in ("job", "graph", "metahuman", "obstacles", "studio", "portrait"):
        shutil.copyfile(ROOT / f"unreal/{name}.py", dest / f"{name}.py")
    shutil.copyfile(ROOT / "unreal/delivery.py", dest / "delivery.py")
    (dest / "README.txt").write_text(
        "Keep this folder together. Open Likeness.uproject in Unreal Engine 5.8 with "
        "MetaHuman Creator Core Data installed. Wait for asset discovery.\n"
        "Save any open level, then choose Tools > Execute Python Script > delivery.py. "
        "This opens the front pose outdoors. Run delivery_side.py for the profile pose. "
        "Use studio_front.py or studio_side.py for the matching fitted studio. Save or close the transient level between poses. Selecting another camera alone leaves the pose unchanged.\n"
        "Run delivery.py again after reopening. The assembled preview uses transient "
        "materials and static hair and clothing. It is not an animation-ready rig.\n")


def check_fit(target, manifest, page):
    """Prove the photos, lights, posture and wardrobe survive relocation together."""
    files = manifest["files"]
    project = target / "Unreal"
    studio = read(project / "portrait.json")
    root = f"Unreal/Content/{page['who']}"
    required = {"Unreal/" + name for name in (
        "delivery_side.py", "studio_front.py", "studio_side.py", "portrait.py", "portrait.json",
        "studio.py", "job.py", "graph.py", "metahuman.py", "obstacles.py")}
    if manifest["times"] == QUALITY:
        required.add("studio_checks.json")
    required.update(f"{root}/{name}.uasset" for name in ("Wall", "Mask", "Hair/Strand", "Wool"))
    use_preset = bool(page.get("preset_hair"))
    if (page.get("poses") != list(POSES) or studio.get("delivery") != "studio"
            or any(studio.get(k) != page.get(k) for k in ("who", "eyes", "hair", "skin", "poses", "preset_hair"))
            or not page["eyes"] or list(studio["views"]) != list(POSES)):
        raise ValueError("Studio and outdoor assemblies disagree")
    groups = [*page["hair"], "Pullover"]
    for key, label in VIEWS.items():
        required.update(f"{root}/Mesh/Person_{part}_{key}.uasset" for part in ("Head", "Body"))
        groups.append(f"Pullover_{key}")
        if not use_preset:
            groups.append(f"Nape_{key}")
        fit, outside = studio["views"][key], page["views"][key]
        if studio["hairlook"][key].get("LockField"):
            if f"look/locks_{key}.png" not in manifest["inputs"]:
                raise ValueError(f"Missing lock colour input for {key}")
            required.add(f"{root}/Hair/Grain/locks_{key}.uasset")
        if (fit["pullover"] or not fit["lamps"] or not studio["hairlook"][key]
                or any(fit[k] != outside[k] for k in ("at", "ahead", "up", "zoom", "size", "times"))
                or outside["times"] != manifest["times"]):
            raise ValueError(f"Mismatched fitted view: {key}")
        for src in (fit["mask"], fit["wall"]["picture"]):
            if not Path(src).is_relative_to("Textures") or ".." in Path(src).parts:
                raise ValueError(f"External studio texture: {src}")
            required.add("Unreal/" + src)
        if files.get("Unreal/" + fit["mask"]) != manifest["inputs"][f"look/mask_{key}.png"]:
            raise ValueError(f"Wrong studio mask: {key}")
        for col in ("original", *MODES.values()):
            required.add(f"images/{label}/{col}.png")
        if manifest["times"] > 1:
            for col in MODES.values():
                path = f"images/{label}/{col}_large.png"
                required.add(path)
                with Image.open(target / path) as image:
                    if image.size != tuple(x * manifest["times"] for x in fit["size"]):
                        raise ValueError(f"Wrong resolution: {path}")
                    image.verify()
    for slot, name in (("head", "skin"), ("body", "body")):
        if files.get("Unreal/" + page["skin"][slot]["Basecolor"]) != manifest["inputs"][f"light/{name}.png"]:
            raise ValueError(f"Wrong {slot} texture")
    checked_groups = tuple(groups) if use_preset else (*groups, "Grain")
    for group in checked_groups:
        if not any(p.startswith(f"{root}/Hair/{group}/") and p.endswith(".uasset") for p in files):
            raise ValueError(f"Missing fitted mesh or material inputs: {group}")
    if required.difference(files):
        raise ValueError(f"Incomplete fitted review: {sorted(required.difference(files))}")


def verify(target):
    """Check a moved package without launching the editor or using the original character."""
    manifest = read(target / "manifest.json")
    required = {"overall.png", "preview.png", "cameras.json", "Unreal/Likeness.uproject",
                "Unreal/delivery.py", "Unreal/delivery.json",
                f"Unreal/Content/{manifest['character']}/Person.uasset"}
    missing = required.difference(manifest["files"])
    if missing:
        raise ValueError(f"Incomplete delivery manifest: {sorted(missing)}")
    for name, expected in manifest["files"].items():
        path = target / name
        if not path.resolve().is_relative_to(target.resolve()) or digest(path) != expected:
            raise ValueError(f"Missing or changed file: {name}")
    project = target / "Unreal"
    page = read(project / "delivery.json")
    # Original reviews shipped three views and an unlit material pass.
    legacy = "layout" not in manifest
    views = {"front": "front", "three_quarter": "three_quarter", "side": "profile"} if legacy else VIEWS
    columns = ("original", "unlit", "unreal") if legacy else ("original", *MODES.values())
    if not legacy and manifest["layout"] != "studio-outdoors-v2":
        raise ValueError("Unknown comparison layout")
    bearded = not legacy and "hair/Beard.glb" in manifest["inputs"]
    use_preset = not legacy and bool(page.get("preset_hair"))
    if (page["who"] != manifest["character"] or list(page["views"]) != list(views)
            or page["delivery"] != "environment" or page["hair"] != groom(bearded, use_preset)
            or not all(v["pullover"] for v in page["views"].values())):
        raise ValueError("Character or camera set does not match")
    if not legacy:
        check_fit(target, manifest, page)
    for slots in page["skin"].values():
        for value in slots.values():
            if Path(value).is_absolute() or f"Unreal/{value}" not in manifest["files"]:
                raise ValueError(f"Unpackaged texture: {value}")
    for name, label in views.items():
        for column in columns:
            with Image.open(target / "images" / label / f"{column}.png") as image:
                if list(image.size) != page["views"][name]["size"]:
                    raise ValueError(f"Mismatched {label} image dimensions")
                image.verify()


def review_checks(target):
    checks = overall.studio_checks(target)
    write(target / "studio_checks.json", checks)
    for pair in checks.values():
        for line in pair["checks"]:
            if line["result"] != "PASS":
                print(line["result"], line["sheet"], line["rule"], line["measured"], flush=True)


def run(home, times=QUALITY):
    refs = references(home)
    title = read(home / "meta.json")["name"]
    dest = next_output(home)
    timings = {}

    @contextmanager
    def step(label):
        print(f"Starting {label}", flush=True)
        start = time.perf_counter()
        with native.span(f"delivery.{label}", scale=times):
            yield
        timings[label] = round(time.perf_counter() - start, 3)
        print(f"{label} took {timings[label]} s", flush=True)

    with tempfile.TemporaryDirectory(prefix="delivery-", dir=ue.editor_root(ROOT) / "out") as tmp:
        work = Path(tmp)
        target = work / "package"
        with step("inputs"):
            inputs = fitted_inputs(home)
        with step("cameras"):
            cams = cameras(home, refs)
            page = dict(preset(home, cams, times), delivery="environment")
            (work / "studio").mkdir()
            studio = studio_page(home, page, work / "studio")
            for name, label in VIEWS.items():
                folder = target / "images" / label
                folder.mkdir(parents=True)
                with Image.open(refs[name]) as image:
                    image.convert("RGB").save(folder / "original.png")
        with step("wardrobe"):
            prepare(home)
        for mode in MODES:
            with step(mode):
                folder = capture(home, work, studio if mode == "studio" else page, mode)
                collect(folder, target, page, mode)
        with step("package"):
            if fitted_inputs(home) != inputs or references(home) != refs:
                raise RuntimeError("Fit changed during delivery. Repeat after fitting finishes.")
            overall.write(target, title)
            _package_project(target, home.name, deepcopy(page), deepcopy(studio))
            write(target / "cameras.json", {VIEWS[k]: v for k, v in cams.items()})
        if times == QUALITY:
            with step("studio_checks"):
                review_checks(target)
        write(target / "manifest.json", dict(
            layout="studio-outdoors-v2", inputs=inputs, character=home.name, name=title, times=times, seconds=timings,
            sources={VIEWS[k]: digest(p) for k, p in refs.items()},
            files={p.relative_to(target).as_posix(): digest(p)
                   for p in sorted(target.rglob("*")) if p.is_file()}))
        verify(target)
        if dest.exists():
            raise FileExistsError(dest)
        target.rename(dest)
    return dest
