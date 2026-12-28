"""Headless Unreal Engine 5.8 native Metal GPU studio renderer for MetaHuman characters.

Uses UE 5.8's multi-frame `EditorPythonScripting.set_keep_python_script_alive(True)`
+ `register_slate_post_tick_callback()` so Unreal ticks real engine/GPU frames before capture:
  - Streams & binds native Groom Hair, Eyebrows, and Eyelashes cleanly to the character's height
  - Finishes all Skin, Eye, Hair, and ChaosCloth shader & texture compilation
  - Renders 2x supersampled studio headshots (1280x1600 -> 640x800) and full-body turnarounds
    (1440x2560 -> 720x1280) directly on Apple Metal GPU in Epic's official Studio cyclorama.
"""
import json, math, os, sys, time, traceback
import unreal

BEGAN = time.time()
JOB = json.load(open(os.environ["MH_RENDER_JOB"]))
_STATE = {}


def say(*words):
    unreal.log("URENDER %4.1fs %s" % (time.time() - BEGAN, " ".join(str(w) for w in words)))


def look_at_rotator(cam_pos, target_pos):
    return unreal.MathLibrary.find_look_at_rotation(cam_pos, target_pos)


def _export_iris_picker_if_needed(styles_dir):
    out_png = os.path.join(styles_dir, "iris_color_picker.png")
    if os.path.exists(out_png):
        return
    tex = unreal.load_asset("/MetaHumanCharacter/Lookdev_UHM/Eye/Textures/T_iris_color_picker")
    if tex:
        os.makedirs(styles_dir, exist_ok=True)
        task = unreal.AssetExportTask()
        task.object = tex
        task.filename = out_png
        task.automated, task.prompt, task.replace_identical = True, False, True
        task.exporter = unreal.TextureExporterPNG()
        unreal.Exporter.run_asset_export_task(task)
        say("exported iris_color_picker.png")


def _cleanup():
    if _STATE.get("tick_handle") is not None:
        try:
            unreal.unregister_slate_post_tick_callback(_STATE["tick_handle"])
        except Exception:
            pass
        _STATE["tick_handle"] = None
    for a in _STATE.get("spawned", []):
        try:
            unreal.EditorLevelLibrary.destroy_actor(a)
        except Exception:
            pass
    sub = _STATE.get("sub")
    who = _STATE.get("who")
    if sub and who:
        try:
            if sub.is_object_added_for_editing(who):
                sub.remove_object_to_edit(character=who)
        except Exception:
            pass
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def _on_tick(delta_time):
    try:
        _STATE["ticks"] += 1
        t = _STATE["ticks"]
        cap_comp = _STATE["cap_comp"]
        cap_actor = _STATE["cap_actor"]
        world = _STATE["world"]

        # Warm-up ticks: let Groom cards, bindings, and cloth shaders stream & compile
        if t < 24:
            if t in (2, 6, 12, 18):
                cap_comp.capture_scene()
            return

        # Step through capture queue (3 real GPU ticks per shot so TAA/dithered hair edges converge cleanly)
        queue = _STATE["queue"]
        idx = _STATE["q_idx"]
        sub_tick = _STATE["q_sub"]
        if idx >= len(queue):
            say("done")
            _cleanup()
            return

        shot = queue[idx]
        if sub_tick == 0:
            # Toggle clothing visibility per shot (clean bare-shoulder headshots, clothed full-body!)
            want_cloth = bool(shot.get("show_clothing", True))
            if want_cloth != _STATE.get("cloth_vis", True):
                for cc in _STATE.get("cloth_comps", []):
                    cc.set_visibility(want_cloth, True)
                _STATE["cloth_vis"] = want_cloth
            cap_comp.texture_target = shot["rt"]
            cap_comp.fov_angle = float(shot["fov_h"])
            cap_actor.set_actor_location_and_rotation(shot["loc"], shot["rot"], False, True)
            cap_comp.capture_scene()
            _STATE["q_sub"] = 1
        elif sub_tick < 7:
            cap_comp.capture_scene()
            _STATE["q_sub"] = sub_tick + 1
        else:
            cap_comp.capture_scene()
            unreal.RenderingLibrary.export_render_target(world, shot["rt"], JOB["char_out"], shot["out_name"])
            say("captured", shot["out_name"], f"at ({shot['loc'].x:.1f},{shot['loc'].y:.1f},{shot['loc'].z:.1f})")
            _STATE["q_idx"] = idx + 1
            _STATE["q_sub"] = 0
            if _STATE["q_idx"] >= len(queue):
                say("done")
                _cleanup()
    except Exception:
        say("FAILED", traceback.format_exc().replace("\n", " | "))
        _cleanup()


def start():
    name = JOB["name"]
    top_z_cm = float(JOB.get("top_z_cm", 174.0))
    styles_dir = JOB.get("styles_dir")
    ss = int(JOB.get("supersample", 2))
    asset_path = f"/Game/Characters/{name}"

    if styles_dir:
        _export_iris_picker_if_needed(styles_dir)

    unreal.EditorLevelLibrary.load_level("/MetaHumanCharacter/LightingEnvironments/Studio")
    world = unreal.EditorLevelLibrary.get_editor_world()
    try:
        unreal.EditorLevelUtils.add_level_to_world(
            world, "/MetaHumanCharacter/LightingEnvironments/L_BaseEnvironment", unreal.LevelStreamingAlwaysLoaded
        )
    except Exception:
        pass

    for cv in (
        "r.ForceLOD 0",
        "r.SkeletalMeshLODBias -3",
        "r.TextureStreaming 0",
        "r.SSS.Quality 1",
        "r.SSS.HalfRes 0",
        "r.ShadowQuality 5",
        "r.Shadow.MaxResolution 4096",
        "r.Shadow.MaxCSMResolution 4096",
        "r.Shadow.Virtual.Enable 1",
        "r.AntiAliasingMethod 2",
        "r.TemporalAASamples 16",
    ):
        unreal.SystemLibrary.execute_console_command(world, cv)

    who = unreal.load_asset(asset_path)
    if who is None:
        raise RuntimeError(f"Character asset not found: {asset_path}")
    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if not sub.try_add_object_to_edit(character=who):
        raise RuntimeError(f"Cannot edit character {asset_path}")

    spawned = []
    try:
        who.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
        sub.commit_skin_settings(character=who, skin_settings=who.get_editor_property("skin_settings"))
    except Exception as ex:
        say("editable skin preview note:", ex)
    sub.assemble_for_preview(character=who)
    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)

    mh_actor = sub.spawn_meta_human_actor(who, True)
    if mh_actor is None:
        raise RuntimeError("spawn_meta_human_actor returned None")
    mh_actor.set_actor_location_and_rotation(unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0), False, True)
    spawned.append(mh_actor)

    # Always disable Epic's painted modesty straps so bare-shoulder headshots look clean & natural,
    # and properly activate Use Texture Override when injecting calibrated Basecolor!
    skin_detail_path = JOB.get("skin_detail_path")
    skin_normal_path = JOB.get("skin_normal_path")
    body_skin_path = JOB.get("body_skin_path")
    detail_tex = None
    normal_tex = None
    body_tex = None
    if skin_detail_path and os.path.exists(skin_detail_path):
        try:
            detail_tex = unreal.RenderingLibrary.import_file_as_texture2d(world, skin_detail_path)
            if skin_normal_path and os.path.exists(skin_normal_path):
                normal_tex = unreal.RenderingLibrary.import_file_as_texture2d(world, skin_normal_path)
            if body_skin_path and os.path.exists(body_skin_path):
                body_tex = unreal.RenderingLibrary.import_file_as_texture2d(world, body_skin_path)
        except Exception as ex:
            say("skin detail load warning:", ex)

    applied_mid = False
    applied_body = False
    for sk in mh_actor.get_components_by_class(unreal.SkeletalMeshComponent):
        for slot, m0 in zip(sk.get_material_slot_names(), sk.get_materials()):
            if not isinstance(m0, unreal.MaterialInstanceDynamic):
                continue
            slot_l = str(slot).lower()
            if slot_l.startswith(("head", "body")) or "face" in sk.get_name().lower():
                try:
                    m0.set_scalar_parameter_value("Show Top Underwear", 0.0)
                except Exception:
                    pass
                if detail_tex is not None and (slot_l.startswith("head") or "face" in sk.get_name().lower()):
                    try:
                        m0.set_scalar_parameter_value("Use Texture Override", 1.0)
                        m0.set_texture_parameter_value("Basecolor", detail_tex)
                        m0.set_texture_parameter_value("Color_CHEST", detail_tex)
                        if normal_tex is not None:
                            m0.set_texture_parameter_value("Normal", normal_tex)
                        applied_mid = True
                    except Exception as ex:
                        say("skin detail bind warning:", ex)
                elif body_tex is not None and (slot_l.startswith("body") or "body" in sk.get_name().lower()):
                    try:
                        m0.set_scalar_parameter_value("Use Texture Override", 1.0)
                        m0.set_texture_parameter_value("Basecolor", body_tex)
                        applied_body = True
                    except Exception as ex:
                        say("body skin bind warning:", ex)
    if detail_tex is not None:
        say("injected native cinema skin Basecolor:" if applied_mid else "skin detail injection skipped:", os.path.basename(skin_detail_path), f"(body_matched={applied_body})")

    if hasattr(unreal, "GroomComponent"):
        for gc in mh_actor.get_components_by_class(unreal.GroomComponent):
            ga = gc.get_editor_property("groom_asset")
            if ga and hasattr(gc, "set_use_cards"):
                gc.set_use_cards(True)
            if ga:
                say("groom:", gc.get_name(), "asset:", ga.get_name())

    # Optional Lane 2 custom photo-matched Alembic (.abc) Hair Groom import + MetaHuman scalp mount
    custom_hair_abc = JOB.get("custom_hair_abc")
    if custom_hair_abc and os.path.exists(custom_hair_abc):
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            import import_groom

            coord_mode = "unreal_zup"
            color_hint = None
            meta_path = JOB.get("custom_hair_meta")
            if meta_path and os.path.exists(meta_path):
                hmeta = json.load(open(meta_path))
                coord_mode = hmeta.get("metrics", {}).get("coord_mode", coord_mode)
                color_hint = hmeta.get("metrics", {}).get("ue_hair_material_hint")

            unreal.SystemLibrary.execute_console_command(world, "r.HairStrands.UseCardsInsteadOfStrands 0")
            groom_asset, binding_asset = import_groom.import_and_bind_alembic_groom(
                name=name,
                abc_path=custom_hair_abc,
                coord_mode=coord_mode,
                hair_color_hint=color_hint,
            )
            import_groom.attach_custom_groom_to_actor(
                mh_actor=mh_actor,
                groom_asset=groom_asset,
                binding_asset=binding_asset,
                hair_material_params=color_hint,
            )
            say("mounted Lane 2 custom hair groom:", os.path.basename(custom_hair_abc))
        except Exception as ex:
            say("custom hair groom warning (keeping stock hair):", ex)

    # Mute any default lights inside Studio/L_BaseEnvironment so our calibrated cinema portrait
    # softbox rig is the sole, deterministic light source (zero double-lighting or overexposure!)
    for la in unreal.EditorLevelLibrary.get_all_level_actors():
        if isinstance(la, (unreal.Light, unreal.SkyLight)):
            try:
                lc = la.get_component_by_class(unreal.LightComponentBase)
                if lc:
                    lc.set_visibility(False, True)
                    lc.set_intensity(0.0)
            except Exception:
                pass

    # Cinema 3-point photography softbox rig + soft 6-direction ambient bounce
    # Restores crisp pore relief, realistic SSS warmth, sculptural modeling, contact shadows, and eye catchlights!
    head_z = top_z_cm - 12.5
    head_aim = unreal.Vector(0.0, 3.0, head_z)

    def spawn_rect_light(label, pos, target, intensity, w_cm, h_cm, rgb=(255, 252, 248), spec=1.0, shadows=True):
        la = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.RectLight, pos, look_at_rotator(pos, target))
        la.set_actor_label(label)
        lc = la.get_component_by_class(unreal.RectLightComponent)
        lc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        lc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        lc.set_editor_property("intensity", float(intensity))
        lc.set_editor_property("source_width", float(w_cm))
        lc.set_editor_property("source_height", float(h_cm))
        lc.set_editor_property("attenuation_radius", 900.0)
        lc.set_editor_property("barn_door_length", 0.0)
        lc.set_editor_property("light_color", unreal.Color(int(rgb[2]), int(rgb[1]), int(rgb[0]), 255))
        lc.set_editor_property("specular_scale", float(spec))
        lc.set_editor_property("contact_shadow_length", 0.025)
        lc.set_editor_property("cast_shadows", bool(shadows))
        spawned.append(la)
        return la

    # Sculptural 3-point cinema studio lighting (calibrated for clean mid-tone skin, zero blown highlights!):
    # Key softbox (front-left 38°, 25° above eye level -> crisp pore relief, cheekbone modeling, wet eye catchlight)
    spawn_rect_light("Studio_Key", unreal.Vector(-105.0, 135.0, head_z + 55.0), head_aim, 10.5, 85.0, 105.0, rgb=(255, 248, 240), spec=0.95, shadows=True)
    # Soft wraparound fill (front-right 45°, eye height -> luminous shadows without flattening micro-relief)
    spawn_rect_light("Studio_Fill", unreal.Vector(125.0, 125.0, head_z + 4.0), head_aim, 3.2, 135.0, 135.0, rgb=(238, 246, 255), spec=0.35, shadows=False)
    # Subtle rear hair & jawline rim light (separates dark hair cleanly from gray backdrop)
    spawn_rect_light("Studio_Rim", unreal.Vector(95.0, -115.0, head_z + 60.0), head_aim, 8.5, 75.0, 75.0, rgb=(248, 252, 255), spec=0.75, shadows=False)
    # Soft 6-direction ambient studio bounce (keeps underside of chin & neck luminous)
    for bi, (bx, by, bz) in enumerate(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))):
        pl = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.PointLight, unreal.Vector(360.0 * bx, 360.0 * by, head_z + 360.0 * bz), unreal.Rotator(0, 0, 0))
        pl.set_actor_label(f"Studio_Bounce_{bi}")
        pc = pl.get_component_by_class(unreal.PointLightComponent)
        pc.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        pc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
        pc.set_editor_property("intensity", 1.8)
        pc.set_editor_property("attenuation_radius", 1200.0)
        pc.set_editor_property("specular_scale", 0.0)
        pc.set_editor_property("cast_shadows", False)
        spawned.append(pl)

    cap_actor = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 100, top_z_cm - 12), unreal.Rotator(0, 0, 0))
    cap_comp = cap_actor.get_component_by_class(unreal.SceneCaptureComponent2D)
    cap_comp.capture_source = unreal.SceneCaptureSource.SCS_FINAL_TONE_CURVE_HDR
    cap_comp.set_editor_property("capture_every_frame", False)
    cap_comp.set_editor_property("capture_on_movement", False)
    cap_comp.set_editor_property("always_persist_rendering_state", True)
    pps = cap_comp.post_process_settings
    pps.set_editor_property("override_auto_exposure_method", True)
    pps.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
    pps.set_editor_property("override_auto_exposure_apply_physical_camera_exposure", True)
    pps.set_editor_property("auto_exposure_apply_physical_camera_exposure", False)
    pps.set_editor_property("override_auto_exposure_bias", True)
    pps.set_editor_property("auto_exposure_bias", -0.85)
    pps.set_editor_property("override_bloom_intensity", True)
    pps.set_editor_property("bloom_intensity", 0.0)
    pps.set_editor_property("override_vignette_intensity", True)
    pps.set_editor_property("vignette_intensity", 0.0)
    pps.set_editor_property("override_ambient_occlusion_intensity", True)
    pps.set_editor_property("ambient_occlusion_intensity", 0.40)
    pps.set_editor_property("override_ambient_occlusion_radius", True)
    pps.set_editor_property("ambient_occlusion_radius", 10.0)
    cap_comp.post_process_settings = pps
    spawned.append(cap_actor)

    # 2x supersampled render targets (downsampled with clean BOX averaging in adapters.py!)
    rt_hs = unreal.RenderingLibrary.create_render_target2d(world, 640 * ss, 800 * ss, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    rt_fb = unreal.RenderingLibrary.create_render_target2d(world, 720 * ss, 1280 * ss, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)

    # Locate ChaosCloth / garment components so headshots render clean bare shoulders (zero collar clip!)
    cloth_comps = []
    for mc in mh_actor.get_components_by_class(unreal.MeshComponent):
        if mc.get_class().get_name() not in ("SkeletalMeshComponent", "DebugSkelMeshComponent", "GroomComponent"):
            cloth_comps.append(mc)

    # Clean bare-shoulder studio headshots by default now that Show Top Underwear=0.0 works!
    hide_cloth_hs = bool(JOB.get("bare_shoulder_headshots", True))
    queue = []
    body_center = unreal.Vector(0.0, 0.0, top_z_cm * 0.5 + 2.0)
    for deg in (0, 35, 90):
        a = math.radians(deg)
        loc = unreal.Vector(body_center.x + math.sin(a) * 440.0, body_center.y + math.cos(a) * 440.0, body_center.z + 5.0)
        queue.append({"rt": rt_fb, "fov_h": 16.43, "loc": loc, "rot": look_at_rotator(loc, body_center), "out_name": f"ue_fb_{deg}.png", "show_clothing": True})

    head_center = unreal.Vector(0.0, 3.0, top_z_cm - 12.5)
    for deg in (0, 38, 90):
        a = math.radians(deg)
        # Dead-level 0-deg eye-height studio camera (no downward pitch foreshortening!)
        loc = unreal.Vector(head_center.x + math.sin(a) * 100.0, head_center.y + math.cos(a) * 100.0, head_center.z)
        queue.append({"rt": rt_hs, "fov_h": 19.2302, "loc": loc, "rot": look_at_rotator(loc, head_center), "out_name": f"ue_hs_{deg}.png", "show_clothing": not hide_cloth_hs})

    cap_comp.texture_target = rt_hs
    cap_comp.fov_angle = 19.2302
    cap_actor.set_actor_location_and_rotation(queue[-3]["loc"], queue[-3]["rot"], False, True)

    _STATE.update(world=world, who=who, sub=sub, spawned=spawned, cap_actor=cap_actor, cap_comp=cap_comp, cloth_comps=cloth_comps, cloth_vis=True, queue=queue, q_idx=0, q_sub=0, ticks=0)
    unreal.EditorPythonScripting.set_keep_python_script_alive(True)
    _STATE["tick_handle"] = unreal.register_slate_post_tick_callback(_on_tick)
    say(f"armed multi-frame studio capture ({len(queue)} views @ {ss}x SS)")


try:
    start()
except Exception:
    say("FAILED", traceback.format_exc().replace("\n", " | "))
    _cleanup()
