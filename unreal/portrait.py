"""Open the packaged character and fitted materials in a fresh Unreal editor level."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import types

import unreal


@contextmanager
def scripts(folder, who):
    """Load the review's scripts even when another project imported modules of the same names."""
    names = ("job", "graph", "metahuman", "obstacles", "studio", "kept")
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        sys.modules["kept"] = types.ModuleType("kept")
        import studio
        studio.job.who = lambda: who
        yield studio
    finally:
        sys.path.remove(str(folder))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


def camera(studio, view, label):
    """Give the viewport the capture lens and exposure, including the portrait aspect ratio."""
    capture, _ = studio.camera({**view, "times": 1})
    pose = capture.get_owner()
    actor = studio.put(unreal.CameraActor, pose.get_actor_location(), pose.get_actor_rotation())
    actor.set_actor_label(label)
    width, height = view["size"]
    studio.settings(actor.get_component_by_class(unreal.CameraComponent),
                    constrain_aspect_ratio=True, aspect_ratio=width / height,
                    field_of_view=capture.get_editor_property("fov_angle"),
                    post_process_settings=capture.get_editor_property("post_process_settings"),
                    post_process_blend_weight=1.0)
    studio.away([pose])
    return actor


def open_portrait(folder, pose=None):
    page = json.loads((folder / "portrait.json").read_text())
    if unreal.EditorLoadingAndSavingUtils.get_dirty_map_packages():
        raise RuntimeError("Save or close the modified level before opening the portrait")

    def texture(name):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)

    for slots in page["skin"].values():
        for key in slots:
            slots[key] = texture(slots[key])
    for view in page["views"].values():
        view["wall"]["picture"] = texture(view["wall"]["picture"])
        if view["mask"]:
            view["mask"] = texture(view["mask"])

    with scripts(folder, page["who"]) as studio:
        def asset(name):
            path = studio.job.place(name)
            item = unreal.load_asset(path)
            if not item:
                raise RuntimeError(f"Missing packaged asset {path}")
            return item

        # The regular studio rebuilds material graphs. A packaged review uses
        # the saved materials directly and makes only transient instances.
        looks = {name: asset(name) for name in ("Wall", "Mask")}
        asset("Person")
        asset("Hair/Strand")
        wool = asset("Wool")
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        studio.kept.now = {"pictures": {}, "views": {}, "looks": looks, "who": studio.character(page.get("preset_hair"))}
        for line in studio.LINES:
            unreal.SystemLibrary.execute_console_command(studio.world(), line)
        if pose is not None:
            if pose not in ("front", "side") or page.get("delivery") != "studio":
                raise ValueError("Expected a fitted front or side studio")
            for part in ("Head", "Body"):
                asset(f"Mesh/Person_{part}_{pose}")
            if not page.get("preset_hair") and not studio.job.meshes(studio.job.place(f"Hair/Nape_{pose}")):
                raise RuntimeError(f"Missing fitted nape for {pose}")
            studio.scene(page, pose)
            studio.kept.now["views"][pose]["person"].set_actor_label("Fitted character")
            active = camera(studio, page["views"][pose], "Review " + pose.title())
            viewport = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
            viewport.pilot_level_actor(active)
            viewport.set_exact_camera_view(True)
            viewport.editor_set_game_view(True)
            return
        studio.scene(page, "portrait_turn")
        scene = studio.kept.now["views"]["portrait_turn"]
        scene["person"].set_actor_label("Fitted character")
        if scene["stays"]["pullover"]:
            scene["actors"][-1].static_mesh_component.set_material(0, wool)
        camera(studio, page["views"]["portrait_front"], "Portrait Front")
        turn = camera(studio, page["views"]["portrait_turn"], "Portrait Three-quarter")
        viewport = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        viewport.pilot_level_actor(turn)
        viewport.set_exact_camera_view(True)
        viewport.editor_set_game_view(True)


if __name__ == "__main__":
    open_portrait(Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())))
