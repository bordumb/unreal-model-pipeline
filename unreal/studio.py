"""Photographs a character with the cameras and lamps of a job file. Decides nothing; src/likeness/look/studio.py writes the job and starts this.

The scenes stay where they are from one job to the next, one for every view, and only what the page says anew is changed: lamps' strength, skin, mask, eyes, gloss. FRESH=1 builds all of it again: the picture must be the same.

look/studio.json: {views: {name: {at, ahead, up, zoom, size, lamps, sky, wall, mask, times}}, skin: {"head": {parameter: picture}, "body": {...}}, hair: [asset, ...], wait: frames}.
One picture per view goes to look/render_<view>.png. All places in cm on the character's own body, all pictures as full paths.
"""
import hashlib, json, math, os, pathlib

import unreal

import job, kept, metahuman, obstacles
from graph import Graph

Draw, White = unreal.RenderingLibrary, "/Engine/EngineResources/WhiteSquareTexture"
WARDROBE_HAIR = "/MetaHumanCharacter/Optional/Grooms/Bindings/Hair/"
LINES = ("r.SkeletalMeshLODBias -3", "r.ForceLOD 0", "r.SSS.Quality 1", "r.SSS.HalfRes 0", "r.ShadowQuality 5", "r.Shadow.MaxResolution 4096", "r.Shadow.MaxCSMResolution 4096", "r.Shadow.Virtual.Enable 1", "r.AntiAliasingMethod 2", "r.TemporalAASamples 16", "r.TextureStreaming 0")


def world():
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def put(kind, at, turn=unreal.Rotator(0, 0, 0)):
    return unreal.get_editor_subsystem(unreal.EditorActorSubsystem).spawn_actor_from_class(kind, at, turn)


def settings(thing, **values):
    for name, value in values.items():
        thing.set_editor_property(name, value)
    return thing


def picture(path):
    """A file as a texture. The one from last time as long as the file is the same."""
    stamp, had = (os.stat(path).st_mtime_ns, os.stat(path).st_size), kept.now["pictures"].get(path)
    if not had or had[0] != stamp:
        had = kept.now["pictures"][path] = stamp, Draw.import_file_as_texture2d(world(), str(path))
    return had[1]


def ways(view):
    """Where a camera stands and its directions, as numbers for a material: how far to the right and up a spot lies in the picture."""
    ahead, up, (w, h) = unreal.Vector(*view["ahead"]), unreal.Vector(*view["up"]), view["size"]
    right = up.cross(ahead).normal()
    return {"At": (unreal.Vector(*view["at"]), 1.0), "Ahead": (ahead, 1.0), "Right": (right, view["zoom"] / w), "Up": (ahead.cross(right).normal(), view["zoom"] / h)}


def laid(g, name):
    """A picture laid over the world from where the camera stands."""
    at = {one: (g.node("VectorParameter", parameter_name=one, default_value=unreal.LinearColor(0, 0, 0, 0)), "") for one in ("At", "Ahead", "Right", "Up")}
    place = g.custom("float3 r = P - At.xyz; float far = max(dot(r, Ahead.xyz), 1.0); return saturate(float2(0.5 + dot(r, Right.xyz) / far, 0.5 - dot(r, Up.xyz) / far));", "float2", {"P": (g.node("WorldPosition"), ""), **at}, title="where the camera sees this spot")
    page = g.node("TextureSampleParameter2D", parameter_name=name, texture=unreal.load_asset(White))
    g.join(place, "", page, "UVs")
    return page


def shown(material, view):
    made = unreal.MaterialLibrary.create_dynamic_material_instance(world(), material)
    for one, (v, size) in ways(view).items():
        made.set_vector_parameter_value(one, unreal.LinearColor(v.x * size, v.y * size, v.z * size, 0))
    return made


def looks():
    """What the wall and the mask before a lamp are made of. Unreal swallows the darkest tones: a black wall is lifted a little."""
    g = Graph("Wall", shading_model=unreal.MaterialShadingModel.MSM_UNLIT, two_sided=True)
    less, lift = g.node("Multiply"), g.node("Add")
    g.join(laid(g, "Wall"), "RGB", less, "A")
    g.join(g.number("Times", 1.0), "", less, "B")
    g.join(less, "", lift, "A")
    g.join(g.number("Plus", 0.0), "", lift, "B")
    g.ends(lift, "", "MP_EMISSIVE_COLOR")
    m = Graph("Mask", material_domain=unreal.MaterialDomain.MD_LIGHT_FUNCTION)
    m.ends(laid(m, "Mask"), "RGB", "MP_EMISSIVE_COLOR")
    ir = Graph("HiddenCarrier", blend_mode=unreal.BlendMode.BLEND_MASKED, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
    ir.ends(ir.node("Constant", r=0.0), "", "MP_OPACITY_MASK")
    return {"Wall": g.finish(), "Mask": m.finish(), "Hidden": ir.finish()}


def wall(view):
    """A ball round everything that shows the photo's wall."""
    ball = put(unreal.StaticMeshActor, unreal.Vector(0, 0, view["middle"]))
    ball.static_mesh_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Sphere"))
    look = shown(kept.now["looks"]["Wall"], view)
    ball.static_mesh_component.set_material(0, look)
    settings(ball.static_mesh_component, cast_shadow=False)
    ball.set_actor_scale3d(unreal.Vector(14, 14, 14))
    return ball, look


def light(ask, mask):
    at = unreal.Vector(*ask["at"])
    lamp = put(unreal.RectLight, at, unreal.MathLibrary.find_look_at_rotation(at, unreal.Vector(*ask["to"])))
    part = lamp.get_component_by_class(unreal.RectLightComponent)
    if mask:
        part.set_editor_property("light_function_material", mask)
    settings(part, mobility=unreal.ComponentMobility.MOVABLE, intensity_units=unreal.LightUnits.CANDELAS, source_width=float(ask["size"][0]), source_height=float(ask["size"][1]), attenuation_radius=1200.0, barn_door_length=0.0,
             light_color=unreal.Color(*[int(round(255 * c)) for c in reversed(ask.get("colour", [1, 1, 1]))], 255), contact_shadow_length=0.02)
    return lamp, part


def sky(view):
    """A little light from everywhere, as a white studio gives back: six lamps without shadow or shine. Unreal's own sky light does not reach these pictures."""
    some = [put(unreal.PointLight, unreal.Vector(400 * x, 400 * y, view["middle"] + 400 * z)) for x, y, z in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    for one in some:
        settings(one.get_component_by_class(unreal.PointLightComponent), mobility=unreal.ComponentMobility.MOVABLE, intensity_units=unreal.LightUnits.CANDELAS, attenuation_radius=1200.0, specular_scale=0.0, cast_shadows=False)
    return some


def camera(view):
    part = put(unreal.SceneCapture2D, unreal.Vector(*view["at"]), unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*view["ahead"]), unreal.Vector(*view["up"]))).get_component_by_class(unreal.SceneCaptureComponent2D)
    w, h = view["size"]
    sheet = Draw.create_render_target2d(world(), int(w * view["times"]), int(h * view["times"]), unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    settings(part, capture_source=unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR, capture_every_frame=False, capture_on_movement=False, always_persist_rendering_state=True, fov_angle=math.degrees(2 * math.atan(w / 2 / view["zoom"])), texture_target=sheet)
    look = part.get_editor_property("post_process_settings")                                 # the picture as the lamps make it: no contrast, glow or brightness of Unreal's own choosing
    for key, value in dict(auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL, auto_exposure_bias=0.0, auto_exposure_apply_physical_camera_exposure=False, tone_curve_amount=0.0, expand_gamut=0.0, blue_correction=0.0, bloom_intensity=0.0, vignette_intensity=0.0, motion_blur_amount=0.0, ambient_occlusion_intensity=0.35, ambient_occlusion_radius=12.0, lens_flare_intensity=0.0).items():
        look.set_editor_property(f"override_{key}", True)
        look.set_editor_property(key, value)
    part.set_editor_property("post_process_settings", look)
    return part, sheet


def hidden_material():
    looks_map = kept.now.setdefault("looks", {})
    if "Hidden" not in looks_map:
        ir = Graph("HiddenCarrier", blend_mode=unreal.BlendMode.BLEND_MASKED, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
        ir.ends(ir.node("Constant", r=0.0), "", "MP_OPACITY_MASK")
        looks_map["Hidden"] = ir.finish()
    return looks_map["Hidden"]


def groom_carrier(who, spec, at=unreal.Vector(0, 0, 0), turn=unreal.Rotator(0, 0, 0)):
    """Spawn a masked-out preview actor whose live GPU-skinned head drives only the bound Hair groom."""
    if not spec:
        return None
    carrier = metahuman.maker().spawn_meta_human_actor(who, True)
    carrier.set_actor_label("Preset hair")
    for comp in carrier.get_components_by_class(unreal.SceneComponent):
        if comp != carrier.root_component and comp.get_editor_property("absolute_rotation"):
            comp.set_absolute(False, False, False)
    carrier.set_actor_location_and_rotation(at, turn, False, True)
    for fx in carrier.get_components_by_class(unreal.ActorComponent):
        if type(fx).__name__ == "NiagaraComponent":
            fx.deactivate()
            fx.set_component_tick_enabled(False)
    hide = hidden_material()
    grooms = []
    for part in carrier.get_components_by_class(unreal.MeshComponent):
        if isinstance(part, unreal.GroomComponent):
            grooms.append(part)
            continue
        if isinstance(part, unreal.SkeletalMeshComponent):
            part.set_leader_pose_component(None)
            part.set_editor_property("disable_post_process_blueprint", True)
            if hasattr(unreal, "VisibilityBasedAnimTickOption"):
                part.set_editor_property("visibility_based_anim_tick_option",
                                         unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
        for idx in range(part.get_num_materials()):
            part.set_material(idx, hide)
        part.set_editor_property("cast_shadow", False)
        if hasattr(part, "reregister_component"):
            part.reregister_component()
    for part in grooms:
        on = part.get_name() == "Hair" and bool(part.get_editor_property("groom_asset"))
        if on:
            if hasattr(part, "use_cards"):
                part.set_editor_property("use_cards", False)
            if hasattr(part, "set_enable_simulation"):
                part.set_enable_simulation(False)
            if hasattr(part, "simulation_settings"):
                sim = part.get_editor_property("simulation_settings")
                if hasattr(sim, "override_settings"):
                    sim.set_editor_property("override_settings", True)
                if hasattr(sim, "solver_settings"):
                    solver = sim.get_editor_property("solver_settings")
                    if hasattr(solver, "enable_simulation"):
                        solver.set_editor_property("enable_simulation", False)
                        sim.set_editor_property("solver_settings", solver)
                part.set_editor_property("simulation_settings", sim)
            binding = part.get_editor_property("binding_asset")
            part.set_binding_asset(None)
            if hasattr(part, "reregister_component"):
                part.reregister_component()
            part.set_binding_asset(binding)
            if hasattr(part, "reset_simulation"):
                part.reset_simulation()
        part.set_visibility(on, True)
        part.set_hidden_in_game(not on, True)
    return carrier


def show_preset_hair(actor, enabled):
    groom_cls = getattr(unreal, "GroomComponent", None)
    if not isinstance(groom_cls, type):
        return
    on = bool(enabled)
    for part in actor.get_components_by_class(unreal.MeshComponent):
        if isinstance(part, groom_cls):
            active = on and part.get_name() == "Hair" and bool(part.get_editor_property("groom_asset"))
            part.set_visibility(active, True)
            part.set_hidden_in_game(not active, True)
        elif part.get_name() not in ("Face", "Body"):
            part.set_visibility(False, False)
            part.set_hidden_in_game(True, False)


def posed(actor, view, preset_hair=None):
    """Neck, shoulders and arms as they were held in that photo (unreal/posed.py): the same mesh with its joints turned."""
    for part in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        name = {"Face": "Head", "Body": "Body"}.get(part.get_name())
        if name and unreal.EditorAssetLibrary.does_asset_exist(job.place(f"Mesh/Person_{name}_{view}")):
            target = unreal.load_asset(job.place(f"Mesh/Person_{name}_{view}"))
            worn = part.get_materials()
            part.set_leader_pose_component(None)
            part.set_editor_property("disable_post_process_blueprint", True)
            part.set_skinned_asset_and_update(target)
            for i, one in enumerate(worn):
                part.set_material(i, one)


def apply_preset_hair(m, who, spec):
    if not spec:
        return
    preview = m.get_preview_collection(who)
    if preview is None:
        raise RuntimeError("No MetaHuman preview collection available for preset hair")
    inst = preview.default_instance
    stem = str(spec["style"]).strip()
    asset_name = stem if stem.startswith("WI_") else f"WI_{stem}"
    item = unreal.load_asset(WARDROBE_HAIR + asset_name)
    if not item:
        raise RuntimeError(f"Missing MetaHuman hair preset: {WARDROBE_HAIR + asset_name}")
    key = preview.try_add_item_from_wardrobe_item(slot_name="Hair", wardrobe_item=item)
    if key is None:
        raise RuntimeError(f"Failed to add preset hair {asset_name}")
    sel = unreal.MetaHumanPipelineSlotSelection(slot_name="Hair", selected_item=key)
    if hasattr(inst, "set_single_slot_selection"):
        inst.set_single_slot_selection("Hair", key)
    elif not inst.try_add_slot_selection(selection=sel):
        raise RuntimeError(f"Failed to select preset hair {asset_name}")
    m.on_edit_preview_collection(who)
    m.assemble_for_preview(character=who)
    params = spec.get("params", {})
    if params:
        item_path = unreal.MetaHumanPaletteItemPath(item_key=key)
        by_name = {str(p.name): p for p in preview.default_instance.get_instance_parameters(item_path=item_path)}
        for pname, val in params.items():
            p = by_name.get(pname)
            if p is None:
                continue
            if p.type == unreal.MetaHumanCharacterInstanceParameterType.FLOAT:
                p.set_float(value=float(val))
            elif p.type == unreal.MetaHumanCharacterInstanceParameterType.BOOL:
                p.set_bool(value=bool(val))
            elif p.type == unreal.MetaHumanCharacterInstanceParameterType.COLOR and isinstance(val, (list, tuple)) and len(val) >= 3:
                p.set_color(value=unreal.LinearColor(float(val[0]), float(val[1]), float(val[2]), float(val[3]) if len(val) > 3 else 1.0))
        m.on_edit_preview_collection(who)
        m.assemble_for_preview(character=who)
    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)


def character(preset_hair=None):
    """The character as it is now, put together once for all views. What its skin is made of has to be said before it is opened, or it wears the coloured map of the face's regions."""
    m, who = metahuman.maker(), unreal.load_asset(job.place("Person"))
    if m.is_object_added_for_editing(who):
        m.remove_object_to_edit(who)
    who.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
    metahuman.opened(who)
    m.commit_skin_settings(character=who, skin_settings=who.get_editor_property("skin_settings"))
    if preset_hair:
        unreal.SystemLibrary.execute_console_command(world(), "r.HairStrands.UseCardsInsteadOfStrands 0")
        apply_preset_hair(m, who, preset_hair)
    else:
        unreal.SystemLibrary.execute_console_command(world(), "r.HairStrands.UseCardsInsteadOfStrands 1")
        m.assemble_for_preview(character=who)
    return who


def dressed(actor, skin, eyes):
    """Skin and eyes as the page wants them."""
    who = getattr(kept, "now", {}).get("who")
    prop = getattr(getattr(who.get_editor_property("skin_settings"), "skin", None), "roughness", 1.0) if who else 1.0
    scale = metahuman.recipe().get("skin", {}).get("roughness", prop) if job.home("recipe.json").is_file() else prop
    roughness = 0.83 * (float(scale) if isinstance(scale, (int, float)) else 1.0)
    for part in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        for slot, one in zip(part.get_material_slot_names(), part.get_materials()):
            if not isinstance(one, unreal.MaterialInstanceDynamic):
                continue
            if str(slot).startswith(("eyeLeft", "eyeRight")):
                numbers(one, eyes)
            for name, path in skin.get(str(slot)[:4], {}).items():
                one.set_texture_parameter_value(name, picture(path))
            if str(slot)[:4] in ("head", "body"):
                one.set_scalar_parameter_value("Show Top Underwear", 0.0)
                one.set_scalar_parameter_value("Roughness UI Multiply", roughness)
                one.set_scalar_parameter_value("Use Texture Override", float(bool(skin)))


def numbers(material, look):
    for name, value in look.items():
        if isinstance(value, list):
            material.set_vector_parameter_value(name, unreal.LinearColor(*value, 1))
        else:
            material.set_scalar_parameter_value(name, value)


def hair(names, view):
    """A mesh by the name of this view, if there is one, stands in for the plain one: hair on the neck as it was held then. -> [(actor, its material)]"""
    some = []
    for name in names:
        # The beard is fitted once and checked against every pose. Ignore stale view variants.
        candidates = (name,) if name == "Beard" else (f"{name}_{view}", name)
        parts = next((found for n in candidates if (found := job.meshes(job.place(f"Hair/{n}")))), None)
        if not parts:
            raise RuntimeError(f"Missing fitted groom: {name} for {view}")
        for mesh in parts:
            actor = put(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
            one = actor.static_mesh_component
            one.set_static_mesh(mesh)
            one.set_material(0, unreal.load_asset(job.place("Hair/Strand")))
            settings(one, cast_shadow=name != "Wisps")
            material = one.create_dynamic_material_instance(0)
            if name in ("Hair", "Nape", "Wisps"):
                material.set_scalar_parameter_value("Scalp", 1.0)
            if name == "Beard":
                material.set_scalar_parameter_value("FacialHair", 1.0)
            some.append((actor, material))
    return some


def begun(page):
    """The empty level with the character opened, unless it is there from the job before."""
    source = b"".join(pathlib.Path(__file__).with_name(f"{name}.py").read_bytes() for name in ("studio", "graph", "metahuman", "job", "obstacles"))
    stamp = [job.who(), hashlib.md5(source).hexdigest(), sorted(page.get("eyes", {})), {part: sorted(names) for part, names in page["skin"].items()}, page.get("preset_hair")]
    if job.word("FRESH") or not hasattr(kept, "now") or kept.now["stamp"] != stamp:
        vars(kept).pop("now", None)
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        kept.now = {"stamp": stamp, "pictures": {}, "views": {}}
        kept.now.update(looks=looks(), who=character(page.get("preset_hair")))
    unreal.SystemLibrary.collect_garbage()                                                    # the pictures and sheets of the last job
    for line in LINES:
        unreal.SystemLibrary.execute_console_command(world(), line)


def away(actors):
    for one in actors:
        unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(one)


def visible(actors):
    return [c for one in actors for c in one.get_components_by_class(unreal.SceneComponent) if c.get_editor_property("visible")]


def scene(page, name):
    """This view's own person, wall, lamps and hair, as the page has them. Those of the other views are hidden."""
    view, views = page["views"][name], kept.now["views"]
    stays = {k: view[k] for k in ("at", "ahead", "up", "zoom", "size", "middle")} | {"lamps": {k: {n: v for n, v in one.items() if n not in ("strength", "shine")} for k, one in view["lamps"].items()}, "mask": bool(view["mask"])}
    stays["pullover"] = bool(view.get("pullover"))
    stays["preset_hair"] = page.get("preset_hair")
    here = views.get(name)
    if here and here["stays"] != stays:
        away(here["actors"] + [a for a, _ in here["hair"]])
        here = None
    if not here:
        ball, back = wall(view)
        mask = shown(kept.now["looks"]["Mask"], view) if view["mask"] else None
        lamps = {k: light(one, mask) for k, one in view["lamps"].items()}
        around = sky(view)
        actor = metahuman.maker().spawn_meta_human_actor(kept.now["who"], True)
        posed(actor, name, page.get("preset_hair"))
        show_preset_hair(actor, False)
        carrier = groom_carrier(kept.now["who"], page.get("preset_hair"))
        actors = [ball, actor, *([carrier] if carrier else []), *around, *(lamp for lamp, _ in lamps.values())]
        if stays["pullover"]:
            mesh, = job.meshes(job.place("Hair/Pullover"))
            jumper = put(unreal.StaticMeshActor, unreal.Vector(0, 0, 0))
            jumper.static_mesh_component.set_static_mesh(mesh)
            actors.append(jumper)
        here = views[name] = dict(stays=stays, wall=back, mask=mask, lamps={k: part for k, (_, part) in lamps.items()}, sky=[one.get_component_by_class(unreal.PointLightComponent) for one in around], person=actor, actors=actors, shown=visible(actors), hair=[], names=[])
    if here["names"] != page.get("hair", []):
        away([a for a, _ in here["hair"]])
        here["names"] = page.get("hair", [])
        here["hair"] = hair(here["names"], name)
    for other, one in views.items():
        for part in one["shown"] + [a.static_mesh_component for a, _ in one["hair"]]:
            part.set_visibility(other == name)
    if here["hair"]:
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
        obstacles.check(views, name, actors)
    here["wall"].set_texture_parameter_value("Wall", picture(view["wall"]["picture"]))
    numbers(here["wall"], {"Times": view["wall"]["times"], "Plus": view["wall"]["plus"]})
    if view["mask"]:
        here["mask"].set_texture_parameter_value("Mask", picture(view["mask"]))
    for k, part in here["lamps"].items():
        settings(part, intensity=float(view["lamps"][k]["strength"]), specular_scale=float(view["lamps"][k].get("shine", 1.0)))
    for part in here["sky"]:
        settings(part, intensity=float(view["sky"]))
    dressed(here["person"], page["skin"], page.get("eyes", {}))
    gloss = page.get("hairlook", {})
    for _, material in here["hair"]:
        numbers(material, gloss.get(name, gloss))


def main():
    page = json.loads(job.home("look/studio.json").read_text())
    todo, now = list(page["views"]), {}

    def step(tick):
        name = todo[0]
        if tick == 0:
            try:
                if not now:
                    begun(page)
                scene(page, name)
            except Exception:
                vars(kept).pop("now", None)                                                   # half a scene is not used again
                raise
            now["part"], now["sheet"] = camera(page["views"][name])
            return False
        if tick == 3:
            unreal.AutomationLibrary.finish_loading_before_screenshot()                       # shaders and pictures: the first job after a start was photographed without them
        if tick > 3:
            now["part"].capture_scene()
        if tick < page.get("wait", 30):
            return False
        Draw.export_render_target(world(), now["sheet"], str(job.home("look")), f"render_{name}.png")
        away([now["part"].get_owner()])
        job.say("took", name)
        todo.pop(0)
        if todo:
            job.STEPS.append(step)
        else:
            job.done()
        return True

    job.over_time(step)


if __name__ == "__main__":
    main()
