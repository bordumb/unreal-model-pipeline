"""Review fitted front and side poses in the studio and the UE Basic level.

A queued delivery job reads CAPTURE_DIR/studio.json. Execute this file from a packaged
project to open its delivery.json and pilot the front camera. No map is saved.
"""
import importlib.util
import json
import math
import os
from pathlib import Path

import unreal

VIEWS = ("front", "side")
LABELS = ("Review Front", "Review Side")
TEMPLATE = "Maps/Templates/Template_Default.umap"


def validate(page):
    if page.get("delivery") not in ("studio", "environment"):
        raise ValueError("delivery must be studio or environment")
    if set(page["views"]) != set(VIEWS):
        raise ValueError("need exactly front and side")
    if "poses" in page and page["poses"] != list(VIEWS):
        raise ValueError("poses must list front and side in order")
    dressed = page["delivery"] == "environment"
    if any(v.get("pullover") is not dressed for v in page["views"].values()):
        raise ValueError("pullover must be off in the studio and on in the environment")
    use_preset = bool(page.get("preset_hair"))
    needed = {"Lashes"} if use_preset else {"Hair", "Lashes"}
    if not needed.issubset(page["hair"]) or len(set(page["hair"])) != len(page["hair"]):
        raise ValueError("supply the fitted hair and lashes once")
    gloss = page.get("hairlook", {})
    if dressed:
        if any(isinstance(v, dict) for v in gloss.values()):
            raise ValueError("one shared neutral hair material is required")
    elif set(gloss) != set(VIEWS) or not all(isinstance(v, dict) for v in gloss.values()):
        raise ValueError("studio requires per-view hair materials")
    if not use_preset and "Nape" not in page["hair"]:
        raise ValueError("the fitted Nape is required")
    if not math.isfinite(page.get("exposure_bias", 0.0)):
        raise ValueError("invalid manual exposure")
    wait = page.get("wait", 30)
    if not isinstance(wait, int) or wait < 4:
        raise ValueError("allow shader warmup and at least one capture")


def level(studio, mode):
    """Load as a template so closing or saving never updates the engine's map."""
    maps = unreal.EditorLoadingAndSavingUtils
    if mode != "environment":
        raise ValueError("expected the environment page")
    source = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.engine_content_dir())) / TEMPLATE
    if not source.is_file():
        raise FileNotFoundError(source)
    maps.new_map_from_template(str(source), False)
    # UE returns the current world even if loading the template failed.
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    for kind in (unreal.DirectionalLight, unreal.SkyLight, unreal.SkyAtmosphere):
        if not any(isinstance(a, kind) for a in actors):
            raise RuntimeError(f"Missing daylight actor {kind} from {source}")
    if not any(a.get_actor_label() == "Floor" for a in actors):
        raise RuntimeError(f"Missing default floor from {source}")
    for line in studio.LINES:
        unreal.SystemLibrary.execute_console_command(studio.world(), line)


def editor_marker(actor):
    """Daylight helpers and PlayerStart have oversized editor icons, not visible geometry."""
    helpers = (unreal.DirectionalLight, unreal.SkyLight, unreal.SkyAtmosphere,
               unreal.ExponentialHeightFog, unreal.VolumetricCloud, unreal.PlayerStart)
    return isinstance(actor, helpers) and not actor.get_components_by_class(unreal.MeshComponent)


def clear(studio, person, jumper, strands, extra=()):
    """The stock sky dome surrounds the set. All other geometry must miss the fitted hair."""
    boxes = [studio.obstacles.bounds(a) for a, _ in strands]
    known = {person, jumper, *extra, *(a for a, _ in strands)}
    for actor in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
        if actor in known or editor_marker(actor):
            continue
        other = studio.obstacles.bounds(actor)
        if not any(studio.obstacles.overlaps(box, other) for box in boxes):
            continue
        if isinstance(actor, unreal.StaticMeshActor):
            mesh = actor.static_mesh_component.get_editor_property("static_mesh")
            if mesh and mesh.get_path_name() == "/Engine/EngineSky/SM_SkySphere.SM_SkySphere":
                if all((3*a+b)/4 < lo <= hi < (a+3*b)/4 for box in boxes
                       for (lo, hi), (a, b) in zip(box, other)):
                    continue
        raise RuntimeError(f"Unexpected object near the groom: {actor.get_name()}")


def arc_yaw(views, forward):
    """Bring the horizontal bisector of the two outside lenses to the sunward side."""
    x = y = 0.0
    for name in ("front", "side"):
        a, b, _ = views[name]["ahead"]
        length = math.hypot(a, b)
        if length < 1e-6:
            raise ValueError("A vertical lens has no horizontal azimuth")
        x -= a / length
        y -= b / length
    if min(math.hypot(x, y), math.hypot(forward.x, forward.y)) < 1e-6:
        raise ValueError("Undefined camera or sun azimuth")
    return math.atan2(-forward.y, -forward.x) - math.atan2(y, x)


def yaw(point, angle):
    x, y, z = point
    c, s = math.cos(angle), math.sin(angle)
    return [c*x - s*y, s*x + c*y, z]


def arrange(studio, views, actors):
    """Rotate the entire dressed figure and the camera rig, never the sky or the sun."""
    scene = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    sun, = [a for a in scene if isinstance(a, unreal.DirectionalLight)]
    angle = arc_yaw(views, sun.get_actor_forward_vector())
    studio.job.say("delivery rig yaw degrees", math.degrees(angle))
    for actor in actors:
        loc, rot = actor.get_actor_location(), actor.get_actor_rotation()
        point = yaw((loc.x, loc.y, loc.z), angle)
        turn = unreal.Rotator(roll=rot.roll, pitch=rot.pitch, yaw=rot.yaw + math.degrees(angle))
        actor.set_actor_location_and_rotation(unreal.Vector(*point), turn, False, True)
        actual = actor.get_actor_rotation()
        if abs(math.remainder(actual.yaw - turn.yaw, 360)) > 1e-3:
            raise RuntimeError(f"Actor did not rotate with camera rig: {actor.get_name()}")
    return {name: {**view, **{key: yaw(view[key], angle) for key in ("at", "ahead", "up")}}
            for name, view in views.items()}


def daylight(studio, view, settings):
    """Aim the Basic level's single sun relative to the active camera."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    sun, = [a for a in actors if isinstance(a, unreal.DirectionalLight)]
    sky, = [a for a in actors if isinstance(a, unreal.SkyLight)]
    for actor in actors:
        if isinstance(actor, unreal.ExponentialHeightFog):
            # Preserve the template horizon beyond the set, with clear air at the subject.
            fog = actor.get_component_by_class(unreal.ExponentialHeightFogComponent)
            fog.set_start_distance(2000.)
            fog.set_volumetric_fog(False)
        if isinstance(actor, unreal.VolumetricCloud):
            actor.set_actor_hidden_in_game(True)
            actor.set_is_temporarily_hidden_in_editor(True)
    lens = unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*view["ahead"]), unreal.Vector(*view["up"]))
    lamp = sun.get_component_by_class(unreal.DirectionalLightComponent)
    lamp.set_mobility(unreal.ComponentMobility.MOVABLE)
    sun.set_actor_rotation(unreal.Rotator(pitch=-settings["elevation"], yaw=lens.yaw + settings["left"], roll=0.), False)
    lamp.set_editor_property("light_source_angle", settings["diameter"])
    lamp.set_editor_property("use_temperature", True)
    lamp.set_temperature(settings["sun_kelvin"])
    lamp.set_intensity(settings["sun"])
    fill = sky.get_component_by_class(unreal.SkyLightComponent)
    fill.set_mobility(unreal.ComponentMobility.MOVABLE)
    fill.set_intensity(settings["sky"])
    fill.recapture_sky()
    studio.job.say("Outdoor lens yaw", lens.yaw, "sun", sun.get_actor_rotation(),
                   "sun/sky", lamp.get_editor_property("intensity"), fill.get_editor_property("intensity"))


def attach_pose(studio, person, pose):
    """Reject a missing component or a neutral mesh fallback after assembly."""
    studio.posed(person, pose)
    active = {p.get_name(): p.get_skinned_asset()
              for p in person.get_components_by_class(unreal.SkeletalMeshComponent)}
    for slot, part in (("Face", "Head"), ("Body", "Body")):
        path = studio.job.place(f"Mesh/Person_{part}_{pose}")
        if not active.get(slot) or active[slot] != unreal.load_asset(path):
            raise RuntimeError(f"{slot} is not wearing {path}")


def wearer(studio, page, pose=None):
    """Load one complete outdoor pose. A legacy review has one shared neutral outfit."""
    if (pose is None) != ("poses" not in page) or (pose is not None and pose not in VIEWS):
        raise ValueError("Outdoor pose does not match delivery")
    job = studio.job
    preset_spec = page.get("preset_hair")
    level(studio, page["delivery"])
    who = studio.character(preset_spec) if preset_spec else studio.character()
    studio.kept.now = {"stamp": None, "views": {}, "pictures": {}, "who": who}
    person = studio.metahuman.maker().spawn_meta_human_actor(studio.kept.now["who"], True)
    person.set_actor_label("Fitted character")
    if pose:
        attach_pose(studio, person, pose)
    if preset_spec:
        studio.show_preset_hair(person, False)
    studio.dressed(person, page["skin"], page.get("eyes", {}))
    if not unreal.load_asset(job.place("Hair/Strand")):
        raise RuntimeError("Missing fitted strand material")
    garment = f"Hair/Pullover_{pose}" if pose else "Hair/Pullover"
    mesh, = job.meshes(job.place(garment))
    wool = unreal.load_asset(job.place("Wool"))
    if not wool:
        raise RuntimeError("Missing fitted garment material")
    jumper = studio.put(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
    jumper.static_mesh_component.set_static_mesh(mesh)
    jumper.static_mesh_component.set_material(0, wool)
    jumper.set_actor_label("Pullover")
    # Explicit names avoid general studio.hair's neutral fallback on a missing pose.
    groups = [f"Nape_{pose}" if pose and name == "Nape" else name for name in page["hair"]]
    strands = studio.hair(groups, "delivery_neutral")
    if pose:
        expected = sorted(m.get_path_name() for name in groups for m in job.meshes(job.place("Hair/" + name)))
        active = sorted(a.static_mesh_component.get_editor_property("static_mesh").get_path_name() for a, _ in strands)
        if active != expected or jumper.static_mesh_component.get_editor_property("static_mesh") != mesh:
            raise RuntimeError(f"Wrong outdoor groom or pullover for {pose}")
    gloss = page.get("hairlook", {})
    for _, material in strands:
        studio.numbers(material, gloss)
    views = arrange(studio, page["views"], [person, jumper, *(a for a, _ in strands)])
    if page.get("daylight"):
        daylight(studio, views[pose], page["daylight"])
    if preset_spec:
        carrier = studio.groom_carrier(studio.kept.now["who"], preset_spec,
                                       person.get_actor_location(), person.get_actor_rotation())
        extra = [carrier] if carrier else []
        clear(studio, person, jumper, strands, extra)
        studio.kept.now["wearer"] = (person, jumper, strands, *extra)
    else:
        clear(studio, person, jumper, strands)
        studio.kept.now["wearer"] = (person, jumper, strands)
    return views


def require_poses(studio, *, clothed=False, preset_hair=False):
    """The general studio permits a neutral fallback. A fitted comparison must not."""
    for name in VIEWS:
        for part in ("Head", "Body"):
            path = studio.job.place(f"Mesh/Person_{part}_{name}")
            if not unreal.EditorAssetLibrary.does_asset_exist(path) or not isinstance(
                    unreal.load_asset(path), unreal.SkeletalMesh):
                raise RuntimeError(f"Missing posed skeletal mesh: {path}")
        if not preset_hair:
            path = studio.job.place(f"Hair/Nape_{name}")
            if not studio.job.meshes(path):
                raise RuntimeError(f"Missing posed nape mesh: {path}")
        if clothed:
            garment = studio.job.place(f"Hair/Pullover_{name}")
            if len(studio.job.meshes(garment)) != 1:
                raise RuntimeError(f"Expected exactly one posed pullover: {garment}")


def expose(camera, bias, light=None):
    look = camera.get_editor_property("post_process_settings")
    look.set_editor_property("override_auto_exposure_bias", True)
    look.set_editor_property("auto_exposure_bias", float(bias))
    if light:
        grade = dict(white_temp=light["white_kelvin"], vignette_intensity=light["vignette"],
                     bloom_intensity=light["bloom"], tone_curve_amount=.7,
                     color_offset_shadows=unreal.Vector4(0., 0., 0., light["shadow_lift"]))
        for key, value in grade.items():
            look.set_editor_property("override_" + key, True)
            look.set_editor_property(key, value)
    camera.set_editor_property("post_process_settings", look)


def take(studio, page):
    """Match the studio's frame cadence and release each supersampled target in turn."""
    validate(page)
    job, todo, now = studio.job, list(VIEWS), {}
    mode = page["delivery"]
    out = job.home("look")
    if any((out / f"render_{k}.png").exists() for k in todo):
        raise FileExistsError("Use an unused CAPTURE_DIR for delivery")
    posed = "poses" in page
    job.say("delivery", mode, "posed" if mode == "studio" or posed else "neutral",
            "bias", page.get("exposure_bias", 0.0) if mode == "environment" else 0.0)

    views = {}

    def step(tick):
        name = todo[0]
        if tick == 0:
            if mode == "studio":
                if name == VIEWS[0]:
                    if page.get("preset_hair"):
                        require_poses(studio, preset_hair=True)
                    else:
                        require_poses(studio)
                    studio.begun(page)
                studio.scene(page, name)
                view = page["views"][name]
            elif posed:
                if name == VIEWS[0]:
                    if page.get("preset_hair"):
                        require_poses(studio, clothed=True, preset_hair=True)
                    else:
                        require_poses(studio, clothed=True)
                view = wearer(studio, page, name)[name]
            else:
                if name == VIEWS[0]:
                    views.update(wearer(studio, page))
                view = views[name]
            unreal.SystemLibrary.collect_garbage()
            now["part"], now["sheet"] = studio.camera(view)
            if mode == "environment":
                expose(now["part"], page.get("exposure_bias", 0.0), page.get("daylight"))
        if tick == 3:
            unreal.AutomationLibrary.finish_loading_before_screenshot()
        if tick > 3:
            now["part"].capture_scene()
        if tick < page.get("wait", 30):
            return False
        filename = f"render_{name}.png"
        studio.Draw.export_render_target(studio.world(), now["sheet"], str(out), filename)
        if not (out / filename).stat().st_size:
            raise RuntimeError(f"Empty delivery frame: {filename}")
        studio.away([now["part"].get_owner()])
        now.clear()
        job.say("took", name)
        todo.pop(0)
        if todo:
            job.STEPS.append(step)
        else:
            job.done()
        return True

    job.over_time(step)


def open_delivery(folder, pose="front"):
    """Use only files shipped with this project, even if another portrait was opened earlier."""
    folder = Path(folder).resolve()
    page = json.loads((folder / "delivery.json").read_text())
    validate(page)
    if page["delivery"] != "environment":
        raise ValueError("The interactive review requires the environment page")
    if pose not in VIEWS:
        raise ValueError("Expected front or side pose")
    if unreal.EditorLoadingAndSavingUtils.get_dirty_map_packages():
        raise RuntimeError("Save or close the modified level before opening this review")
    for slots in page["skin"].values():
        for key, value in slots.items():
            p = (folder / value).resolve()
            if not p.is_relative_to(folder) or not p.is_file():
                raise FileNotFoundError(value)
            slots[key] = str(p)
    spec = importlib.util.spec_from_file_location("review_portrait", folder / "portrait.py")
    portrait = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portrait)
    with portrait.scripts(folder, page["who"]) as studio:
        if "poses" in page:
            if page.get("preset_hair"):
                require_poses(studio, clothed=True, preset_hair=True)
            else:
                require_poses(studio, clothed=True)
            views = wearer(studio, page, pose)
        else:
            views = wearer(studio, page)
        for name, label in zip(VIEWS, LABELS):
            actor = portrait.camera(studio, views[name], label)
            expose(actor.get_component_by_class(unreal.CameraComponent), page.get("exposure_bias", 0.0), page.get("daylight"))
            if name == pose:
                pilot = actor
        viewport = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        viewport.pilot_level_actor(pilot)
        viewport.set_exact_camera_view(True)
        viewport.editor_set_game_view(True)


if __name__ == "__main__":
    if os.environ.get("LIKENESS_CAPTURE_DIR"):
        import studio

        take(studio, json.loads(studio.job.home("look/studio.json").read_text()))
    else:
        open_delivery(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
