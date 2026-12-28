"""Editor half of the relocated-package test. Loaded by the private serve.py queue."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import runpy
import struct


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


CAMERAS = {"front": "Review Front", "three_quarter": "Review Three-quarter", "side": "Review Side"}


def pilot(views):
    """New reviews open front-on. The original three-lens reviews open on the held-out lens."""
    if not isinstance(views, dict) or set(views) not in ({"front", "side"}, set(CAMERAS)):
        raise ValueError("Expected front and side cameras with an optional three_quarter lens")
    return "three_quarter" if "three_quarter" in views else "front"


def assemblies(project, page):
    """Use the actual entry points delivered with the project, in user-facing order."""
    pilot(page["views"])
    if "poses" not in page:
        return [("delivery", page, None)]
    poses = ["front", "side"]
    if page["poses"] != poses or set(page["views"]) != set(poses):
        raise ValueError("Expected both fitted poses in order: front, side")
    jobs = [("delivery", page, "front"), ("delivery_side", page, "side")]
    portrait = project / "portrait.json"
    if portrait.is_file():
        studio = json.loads(portrait.read_text())
        if (studio.get("delivery") != "studio" or set(studio["views"]) != set(poses)
                or any(studio.get(k) != page.get(k) for k in ("who", "skin", "hair", "poses", "preset_hair"))):
            raise ValueError("Studio wearer or camera set differs from the delivery")
        jobs.extend(("studio_" + pose, studio, pose) for pose in poses)
    return jobs


def groups(page, pose, studio):
    suffix = f"_{pose}" if pose else ""
    groom = [name + suffix if name == "Nape" else name for name in page["hair"]]
    return groom if studio else ["Pullover" + suffix, *groom]


def mesh_names(pose):
    return {"Face": f"Person_Head_{pose}", "Body": f"Person_Body_{pose}"}


def check_camera(ue, actor, view, yaw_degrees=0.0):
    def error(vector, target):
        # Remove the observed garment yaw to recover the character-space lens.
        c, s = math.cos(math.radians(yaw_degrees)), math.sin(math.radians(yaw_degrees))
        return math.dist((c*vector.x + s*vector.y, c*vector.y - s*vector.x, vector.z), target)

    camera = actor.get_component_by_class(ue.CameraComponent)
    w, h = view["size"]
    values = {
        "cm": error(actor.get_actor_location(), view["at"]),
        "axis": error(actor.get_actor_forward_vector(), view["ahead"]),
        "up": error(actor.get_actor_up_vector(), view["up"]),
        "fov_deg": abs(camera.get_editor_property("field_of_view") - math.degrees(2 * math.atan(w / 2 / view["zoom"]))),
        "aspect": abs(camera.get_editor_property("aspect_ratio") - w / h),
    }
    require(camera.get_editor_property("constrain_aspect_ratio") and values["cm"] < 0.01 and
            all(v < 1e-4 for k, v in values.items() if k != "cm"), f"Camera mismatch: {values}")
    return values


def wearer(ue, actor, project, page, pose=None):
    meshes, bindings = {}, {}
    for part in actor.get_components_by_class(ue.SkeletalMeshComponent):
        name = part.get_name()
        if name not in ("Face", "Body"):
            continue
        mesh = part.get_skinned_asset()
        require(mesh and part.get_editor_property("visible"), f"Missing visible mesh: {name}")
        require(name not in meshes, f"Duplicate wearer component: {name}")
        meshes[name] = mesh.get_path_name()
        if pose:
            asset = mesh_names(pose)[name]
            expected = f"/Game/{page['who']}/Mesh/{asset}.{asset}"
            require(meshes[name] == expected, f"Expected {expected}, found {meshes[name]}")
        for slot, material in zip(part.get_material_slot_names(), part.get_materials()):
            key = str(slot)[:4]
            if key not in page["skin"] or not isinstance(material, ue.MaterialInstanceDynamic):
                continue
            for param, path in page["skin"][key].items():
                texture = material.get_texture_parameter_value(param)
                if not texture:
                    continue
                with (project / path).open("rb") as stream:
                    stream.seek(16)
                    size = struct.unpack(">II", stream.read(8))
                if size == (texture.blueprint_get_size_x(), texture.blueprint_get_size_y()):
                    bindings[f"{key}/{param}"] = [path, texture.get_path_name(), *size]
    require(set(meshes) == {"Face", "Body"}, f"Incomplete wearer: {meshes}")
    for slot in ("head", "body"):
        require(f"{slot}/Basecolor" in bindings, f"Missing {slot} base colour: {bindings}")
    return dict(meshes=meshes, textures=bindings)


def inspect_cameras(ue, actors, views, yaw, pose=None):
    expected = pose or pilot(views)
    cameras = [a for a in actors if isinstance(a, ue.CameraActor)]
    by_label = {cam.get_actor_label(): cam for cam in cameras}
    require(len(cameras) == len(views) and set(by_label) == {CAMERAS[name] for name in views},
            f"Unexpected review cameras: {[a.get_actor_label() for a in cameras]}")
    by_name = {name: by_label[CAMERAS[name]] for name in views}
    optics = {name: check_camera(ue, camera, views[name], yaw) for name, camera in by_name.items()}
    viewport = ue.get_editor_subsystem(ue.LevelEditorSubsystem)
    require(viewport.get_pilot_level_actor() == by_name[expected] and viewport.get_exact_camera_view(),
            f"No exact {expected} camera pilot")
    return by_name, optics, expected


def check_daylight(ue, actors, cameras, page, pose):
    key, = [a for a in actors if isinstance(a, ue.DirectionalLight)]
    sky, = [a for a in actors if isinstance(a, ue.SkyLight)]
    require(any(isinstance(a, ue.SkyAtmosphere) for a in actors), "Missing sky atmosphere")
    preset = page.get("daylight")
    if preset:
        rot = key.get_actor_rotation()
        camera = cameras[pose]
        yaw = camera.get_actor_rotation().yaw + preset["left"]
        require(abs(math.remainder(rot.yaw - yaw, 360)) < .001 and
                abs(rot.pitch + preset["elevation"]) < .001, "Sun is misaligned with the active camera")
        lamp = key.get_component_by_class(ue.DirectionalLightComponent)
        fill = sky.get_component_by_class(ue.SkyLightComponent)
        look = camera.get_component_by_class(ue.CameraComponent).get_editor_property("post_process_settings")
        for obj, field, value in ((lamp, "light_source_angle", preset["diameter"]),
                                  (lamp, "temperature", preset["sun_kelvin"]),
                                  (lamp, "intensity", preset["sun"]), (fill, "intensity", preset["sky"]),
                                  (look, "auto_exposure_bias", page["exposure_bias"]),
                                  (look, "white_temp", preset["white_kelvin"])):
            require(abs(obj.get_editor_property(field) - value) < .001, f"Unexpected daylight {field}")
        return
    # Earlier packages keep the original map light aligned to the bisector.
    sun = key.get_actor_forward_vector()
    side = 0j
    for name in ("front", "side"):
        axis = cameras[name].get_actor_forward_vector()
        z = complex(axis.x, axis.y)
        side += z / abs(z)
    daylight = complex(sun.x, sun.y)
    require(abs(side / abs(side) - daylight / abs(daylight)) < 1e-4, "Unbalanced daylight orientation")


def inspect(ue, job, project, page, pose, studio):
    actors = ue.get_editor_subsystem(ue.EditorActorSubsystem).get_all_level_actors()
    jumpers = [a for a in actors if a.get_actor_label() == "Pullover"]
    require(len(jumpers) == (0 if studio else 1), "Unexpected pullover count")
    yaw = 0.0 if studio else jumpers[0].get_actor_rotation().yaw
    views = {pose: page["views"][pose]} if studio else page["views"]
    cameras, optics, piloted = inspect_cameras(ue, actors, views, yaw, pose)
    if not studio:
        check_daylight(ue, actors, cameras, page, piloted)
    # SpawnMetaHumanActor(..., bKeepTransient=True) omits the preview from
    # EditorActorSubsystem's Outliner list. Query the actual loaded level.
    world = ue.get_editor_subsystem(ue.UnrealEditorSubsystem).get_editor_world()
    candidates = ue.GameplayStatics.get_all_actors_of_class(world, ue.Actor)
    people = [a for a in candidates if a.get_actor_label() == "Fitted character"]
    require(len(people) == 1, f"Expected one fitted wearer, found {len(people)}")
    person, = people
    report = wearer(ue, person, project, page, pose)
    static = [a.static_mesh_component for a in actors if isinstance(a, ue.StaticMeshActor)]
    root = job.place("Hair") + "/"
    actual = Counter()
    for part in static:
        mesh = part.get_editor_property("static_mesh")
        if not mesh or not mesh.get_path_name().startswith(root):
            continue
        require(part.get_editor_property("visible") and part.get_material(0), "Invisible or bare static mesh")
        require(abs(math.remainder(part.get_owner().get_actor_rotation().yaw - yaw, 360)) < 1e-3,
                "Static mesh has the wrong rig yaw")
        actual[mesh.get_path_name()] += 1
    expected = Counter()
    for group in groups(page, pose, studio):
        pieces = job.meshes(root + group)
        require(pieces, f"No meshes in {group}")
        expected.update(mesh.get_path_name() for mesh in pieces)
        if group.startswith("Pullover"):
            garment = jumpers[0].static_mesh_component.get_editor_property("static_mesh")
            require(garment in pieces, f"Pullover actor does not wear {group}")
    require(actual == expected, f"Missing or unexpected garment/groom: {expected - actual}, {actual - expected}")
    report.update(who=job.who(), project=str(project), rig_yaw_deg=yaw, cameras=optics,
                  pilot=piloted, visible_static=sorted(actual))
    return report


def main():
    import unreal as ue
    import job

    project = Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_dir())).resolve()
    require(project == job.ROOT / "out/likeness", "Wrong project")
    page = json.loads((project / "delivery.json").read_text())
    require(page["who"] == job.who(), "Wrong character")
    ue.AssetRegistryHelpers.get_asset_registry().wait_for_completion()
    checks = assemblies(project, page)
    reports = {}

    def step(tick):
        index, frame = divmod(tick, 8)
        script, config, pose = checks[index]
        if frame == 0:
            runpy.run_path(str(project / f"{script}.py"), run_name="__main__")
        if frame == 3:
            ue.AutomationLibrary.finish_loading_before_screenshot()
        if frame == 7:
            # Each opener refuses to replace a dirty level. Only discard a transient
            # test level in the private editor that the relocation probe launched.
            marker = job.ROOT / "probe.pid"
            require(marker.read_text() == str(os.getpid()), "Not the private probe editor")
            ue.EditorLoadingAndSavingUtils.new_blank_map(False)
        if frame != 6:
            return False
        reports[script] = inspect(ue, job, project, config, pose, script.startswith("studio_"))
        if index + 1 < len(checks):
            return False
        report = dict(reports["delivery"])
        if pose:
            report["poses"] = {"front": reports["delivery"], "side": reports["delivery_side"]}
            if "studio_front" in reports:
                report["studio"] = {name: reports[f"studio_{name}"] for name in page["poses"]}
        (job.ROOT / "opened.json").write_text(json.dumps(report, indent=2))
        job.done()
        return True

    job.over_time(step)


if __name__ == "__main__":
    main()
