"""Headless Unreal 5.8 MetaHuman builder: face mix, 28-constraint body, landmarks, skin,
native Groom hair/brows/lashes + instance parameters, native Wardrobe clothing, preview assembly,
optional cloud assembly, and Geometry Scripting mesh exports.

Launched by pipeline.py with MH_PIPE_JOB pointing to a JSON job file.
"""
import json, os, sys, time, traceback
import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_out

BEGAN = time.time()
HOME = "/MetaHumanCharacter/Optional/"
GROOMS_ROOT = HOME + "Grooms/GroomAssets/"
JOB = json.load(open(os.environ["MH_PIPE_JOB"]))
OUT = JOB["out"]
STYLES = os.path.join(OUT, "styles")

FEATURES = {
    "slender": [((1, 28), -.50, 0, 0), ((2, 29), -.38, 0, 0), ((55, 21), -.22, 0, 0), ((63, 43), -.42, 0, .03), ((3, 30), -.22, 0, 0), ((8, 62), 0, -.05, -.06)],
    "high_cheekbones": [((66, 23), .16, .26, .36), ((58, 41), .04, .06, .10), ((2, 29), -.24, -.20, .04)],
    "thin_lips": [((5,), 0, -.12, -.20), ((47, 31), 0, -.08, -.17), ((4,), 0, -.12, .22), ((9, 16), 0, -.08, .18)],
    "almond_eyes": [((22, 18), .14, 0, .13), ((44, 20), 0, 0, -.09), ((51, 35), .03, 0, -.05), ((53, 37), 0, 0, .05), ((33, 19), -.03, 0, -.05)],
    "roman_nose": [((6,), 0, .30, 0), ((57, 40), 0, .14, 0), ((59,), 0, .06, 0), ((64,), 0, -.04, -.16), ((65,), 0, 0, -.06), ((67, 45), -.06, 0, 0)],
    "fine_nose": [((67, 45), -.24, 0, 0), ((57, 40), -.08, 0, 0), ((70, 74), -.07, 0, 0), ((64,), 0, .12, -.10), ((6,), 0, -.03, 0)],
    "smile": [((48, 32), .14, -.05, .16), ((49, 34), .04, 0, .02), ((66, 23), .03, .05, .05)],
}


def say(*words):
    unreal.log("PIPE %4.0fs %s" % (time.time() - BEGAN, " ".join(str(w) for w in words)))


def accent(numbers):
    m = unreal.MetaHumanCharacterAccentRegionProperties()
    m.redness, m.saturation, m.lightness = numbers
    return m


def shape_body(subsystem, who, name, wanted):
    key = lambda one: str(one.name).lower().replace(" ", "_")
    every = list(subsystem.get_body_constraints(character=who))
    before = {key(one): one.target_measurement for one in every}
    with open(os.path.join(OUT, "body_limits.json"), "w") as f:
        json.dump({key(o): [round(n, 1) for n in (o.min_measurement, o.target_measurement, o.max_measurement)] for o in every}, f, indent=2)
    unknown = set(wanted) - set(before)
    if unknown:
        raise RuntimeError(f"{name}: unknown body constraints {sorted(unknown)}")
    for one in every:
        if key(one) in wanted:
            one.is_active = True
            one.target_measurement = float(wanted[key(one)])
    subsystem.set_body_constraints(character=who, body_constraints=every)
    subsystem.commit_body_state(character=who)
    for one in every:
        if key(one) in wanted:
            say(name, "body", key(one), f"{before[key(one)]:.1f}->{one.target_measurement:.1f} (limits {one.min_measurement:.1f}..{one.max_measurement:.1f})")


def apply_eyes(subsystem, who, name, recipe):
    """Apply native Unreal eye iris color settings from recipe['eyes'] via commit_eyes_settings."""
    eyes_cfg = recipe.get("eyes", {})
    if not eyes_cfg:
        return
    # Explicit Unreal LUT (u, v) if provided; otherwise infer approximate (u, v) from RGB threads
    if "primary_u" in eyes_cfg:
        pu = float(eyes_cfg["primary_u"])
        pv = float(eyes_cfg.get("primary_v", 0.62))
        su = float(eyes_cfg.get("secondary_u", min(1.0, pu + 0.12)))
        sv = float(eyes_cfg.get("secondary_v", min(1.0, pv + 0.08)))
    else:
        r, g, b = [float(x) for x in eyes_cfg.get("threads", [0.35, 0.25, 0.18])[:3]]
        # T_iris_color_picker LUT: u=0.05..0.26 blue/blue-green, 0.30..0.46 green, 0.50..0.68 hazel, 0.72..0.95 brown
        if b >= g and b > r * 1.15:
            pu = 0.14 if b > g * 1.15 else 0.22
        elif g >= r and g >= b:
            pu = 0.36
        elif r > g * 1.25 and r > b * 1.6:
            pu = 0.78
        else:
            pu = 0.58
        lum = max(0.0, min(1.0, 0.3 * r + 0.6 * g + 0.1 * b))
        pv = max(0.20, min(0.88, 0.25 + lum * 0.85))
        su = min(0.95, pu + 0.12)
        sv = min(0.92, pv + 0.08)

    sat = float(eyes_cfg.get("saturation", 2.2))
    blend = float(eyes_cfg.get("blend", 0.45))

    cur = who.get_editor_property("eyes_settings")
    for side in ("eye_left", "eye_right"):
        eye = cur.get_editor_property(side)
        iris = eye.get_editor_property("iris")
        iris.set_editor_property("primary_color_u", pu)
        iris.set_editor_property("primary_color_v", pv)
        iris.set_editor_property("secondary_color_u", su)
        iris.set_editor_property("secondary_color_v", sv)
        iris.set_editor_property("color_blend", blend)
        iris.set_editor_property("global_saturation", sat)
        eye.set_editor_property("iris", iris)
        cur.set_editor_property(side, eye)
    subsystem.commit_eyes_settings(character=who, eyes_settings=cur)
    say(name, f"eyes committed U/V=({pu:.2f},{pv:.2f}) / ({su:.2f},{sv:.2f}) sat={sat:.1f}")


def attach_wardrobe(subsystem, who, name, recipe):
    """Attach native Unreal Grooms (Hair, Eyebrows, Eyelashes) + Clothing (Outfits) and apply instance parameters."""
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    preview = subsystem.get_preview_collection(who)
    if preview is None:
        say(name, "WARNING: no preview collection available; skipping native wardrobe")
        return

    attached = {}

    def add_item(slot, pkg_path, asset_name_hint=None):
        if asset_name_hint:
            flt = unreal.ARFilter(
                package_paths=[pkg_path],
                class_paths=[unreal.MetaHumanWardrobeItem.static_class().get_class_path_name()],
            )
            items = reg.get_assets(filter=flt)
            chosen = next((a for a in items if str(a.asset_name) == asset_name_hint or str(a.asset_name) == f"WI_{asset_name_hint}"), None)
            if not chosen:
                chosen = next((a for a in items if asset_name_hint in str(a.asset_name)), items[0] if items else None)
        else:
            items = reg.get_assets_by_package_name(package_name=pkg_path)
            chosen = items[0] if items else None
        if not chosen:
            say(name, "wardrobe missing:", slot, pkg_path, asset_name_hint)
            return None
        key = preview.try_add_item_from_wardrobe_item(slot_name=slot, wardrobe_item=chosen.get_asset())
        if key is None:
            say(name, "wardrobe add failed:", slot, chosen.asset_name)
            return None
        sel = unreal.MetaHumanPipelineSlotSelection(slot_name=slot, selected_item=key)
        if not preview.default_instance.try_add_slot_selection(selection=sel):
            say(name, "wardrobe select failed:", slot, chosen.asset_name)
            return None
        say(name, "attached native", slot, chosen.asset_name)
        attached[slot] = key
        return key

    grooms = recipe.get("grooms", {})
    hair_style = grooms.get("hair", {}).get("style") or recipe.get("hair", {}).get("style")
    brow_style = grooms.get("eyebrows", {}).get("style") or recipe.get("brows", {}).get("style")
    lash_style = grooms.get("eyelashes", {}).get("style", "Eyelashes_S_Thin")
    beard_style = grooms.get("beard", {}).get("style") or recipe.get("beard", {}).get("style")
    mustache_style = grooms.get("mustache", {}).get("style") or recipe.get("mustache", {}).get("style")

    if hair_style:
        add_item("Hair", HOME + "Grooms/Bindings/Hair", hair_style)
    if brow_style:
        add_item("Eyebrows", HOME + "Grooms/Bindings/Eyebrows", brow_style)
    if lash_style:
        add_item("Eyelashes", HOME + "Grooms/Bindings/Eyelashes", lash_style)
    if beard_style:
        add_item("Beard", HOME + "Grooms/Bindings/Beards", beard_style)
    if mustache_style:
        add_item("Mustache", HOME + "Grooms/Bindings/Mustaches", mustache_style)

    clothing = recipe.get("clothing", {})
    outfit_pkg = clothing.get("package", HOME + "Clothing/WI_DefaultGarment")
    if outfit_pkg:
        add_item("Outfits", outfit_pkg)

    subsystem.on_edit_preview_collection(who)
    subsystem.assemble_for_preview(character=who)
    say(name, "preview assembled natively with grooms & clothing")

    # Apply instance parameters (Melanin, Redness, Roughness, PrimaryColorShirt, etc.)
    def apply_params(slot, params_dict):
        if slot not in attached or not params_dict:
            return
        path = unreal.MetaHumanPaletteItemPath(item_key=attached[slot])
        inst_params = preview.default_instance.get_instance_parameters(item_path=path)
        by_name = {str(p.name): p for p in inst_params}
        say(name, slot, "available params:", sorted(by_name.keys())[:12])
        for pname, val in params_dict.items():
            p = by_name.get(pname)
            if p is None:
                continue
            if p.type == unreal.MetaHumanCharacterInstanceParameterType.FLOAT:
                p.set_float(value=float(val))
                say(name, slot, f"set {pname}={val}")
            elif p.type == unreal.MetaHumanCharacterInstanceParameterType.BOOL:
                p.set_bool(value=bool(val))
                say(name, slot, f"set {pname}={val}")
            elif p.type == unreal.MetaHumanCharacterInstanceParameterType.COLOR and isinstance(val, (list, tuple)) and len(val) >= 3:
                col = unreal.LinearColor(float(val[0]), float(val[1]), float(val[2]), float(val[3]) if len(val) > 3 else 1.0)
                p.set_color(value=col)
                say(name, slot, f"set {pname}=RGB({val[0]:.2f},{val[1]:.2f},{val[2]:.2f})")

    apply_params("Hair", grooms.get("hair", {}).get("params", {}))
    apply_params("Eyebrows", grooms.get("eyebrows", {}).get("params", {}))
    apply_params("Beard", grooms.get("beard", {}).get("params", {}))
    apply_params("Mustache", grooms.get("mustache", {}).get("params", {}))
    # Auto-mirror primary -> secondary outfit colors (prevents checkerboard fabric!) & auto-select best source size
    outfit_params = dict(clothing.get("params", {}))
    if "PrimaryColorShirt" in outfit_params and "SecondaryColorShirt" not in outfit_params:
        outfit_params["SecondaryColorShirt"] = outfit_params["PrimaryColorShirt"]
    if "PrimaryColorShort" in outfit_params and "SecondaryColorShort" not in outfit_params:
        outfit_params["SecondaryColorShort"] = outfit_params["PrimaryColorShort"]
    outfit_params.setdefault("AutoSelectedSourceSize", True)
    apply_params("Outfits", outfit_params)

    subsystem.on_edit_preview_collection(who)


def export_card_style(style):
    kind = {"Eyebrows": "Eyebrows", "Beard": "Beards", "Goatee": "Beards", "Mustache": "Mustaches"}.get(style.split("_")[0], "Hair")
    folder = os.path.join(STYLES, style)
    if os.path.exists(os.path.join(folder, "standard_head.obj")):
        return
    os.makedirs(folder, exist_ok=True)
    pieces, called = {"0": [], "1": []}, [style]
    for path in unreal.EditorAssetLibrary.list_assets(GROOMS_ROOT + kind + "/" + style, recursive=True):
        asset = unreal.load_asset(path)
        aname = asset.get_name()
        if "_CardsMesh" in aname:
            called.append(aname.split("_CardsMesh")[0])
        if isinstance(asset, unreal.StaticMesh) and "CardsMesh" in aname and aname.endswith(("LOD0", "LOD1")):
            out_p = os.path.join(folder, f"{aname}.obj")
            pieces[aname[-1]].append(out_p)
            mesh_out.write(asset, out_p)
        elif isinstance(asset, unreal.Texture2D) and "CardsAtlas" in aname:
            task = unreal.AssetExportTask()
            task.object = asset
            task.filename = os.path.join(folder, f"{aname.split('_')[-1].lower()}.png")
            task.automated, task.prompt, task.replace_identical = True, False, True
            task.exporter = unreal.TextureExporterPNG()
            unreal.Exporter.run_asset_export_task(task)
    for level, found in pieces.items():
        places, spots, faces = [], [], []
        for piece in found:
            pts, crs = len(places), len(spots)
            for line in open(piece):
                if line.startswith("v "):
                    places.append(line)
                elif line.startswith("vt "):
                    spots.append(line)
                elif line.startswith("f "):
                    faces.append("f " + " ".join("%d/%d" % (int(a) + pts, int(b) + crs) for a, b in (c.split("/") for c in line.split()[1:])) + "\n")
            os.remove(piece)
        open(os.path.join(folder, f"cards_{level}.obj"), "w").write("".join(places + spots) + "usemtl part_0\n" + "".join(faces))
    places = [HOME + f"Grooms/Bindings/{kind}/{n}_Binding" for n in called]
    binding = unreal.load_asset(next(p for p in places if unreal.EditorAssetLibrary.does_asset_exist(p)))
    made_for = binding.get_editor_property("source_skeletal_mesh")
    mesh_out.write(made_for, os.path.join(folder, "standard_head.obj"))
    say("style cached:", style)


def build_one(name, recipe):
    char_out = os.path.join(OUT, name)
    os.makedirs(char_out, exist_ok=True)
    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)

    # 1. Mix presets
    mixed = None
    for preset, weight in recipe["mix"].items():
        src = unreal.load_asset(HOME + "Presets/" + preset)
        if not sub.try_add_object_to_edit(character=src):
            raise RuntimeError(f"cannot open preset {preset}")
        nums = sub.get_face_model_coefficients(character=src)
        mixed = [(mixed[i] if mixed else 0.0) + weight * n for i, n in enumerate(nums)]
        sub.remove_object_to_edit(character=src)

    asset_path = f"/Game/Characters/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        unreal.EditorAssetLibrary.delete_asset(asset_path)
    who = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, "/Game/Characters", unreal.MetaHumanCharacter, unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew)
    )
    sub.try_add_object_to_edit(character=who)
    sub.set_face_model_coefficients(character=who, coefficients=mixed)

    # 2. Parametric body
    if recipe.get("body"):
        shape_body(sub, who, name, recipe["body"])

    # 3. Face features + points
    points = sub.get_face_landmarks(character=who)
    moves = {}
    pushes = [(1.0, recipe.get("points", []))] + [(s, FEATURES[f]) for f, s in recipe.get("features", {}).items()]
    for strength, group in pushes:
        for pair, out_cm, fwd_cm, up_cm in group:
            for i in pair:
                b = moves.get(i, (0.0, 0.0, 0.0))
                side = 0 if len(pair) == 1 or abs(points[i].x) < 0.3 else (1 if points[i].x > 0 else -1)
                moves[i] = (b[0] + side * out_cm * strength, b[1] + fwd_cm * strength, b[2] + up_cm * strength)
    goal = {i: unreal.Vector(points[i].x + m[0], points[i].y + m[1], points[i].z + m[2]) for i, m in moves.items()}
    for _ in range(15 if moves else 0):
        now = sub.get_face_landmarks(character=who)
        sub.translate_face_landmarks(character=who, landmark_indices=list(goal), deltas=[g - now[i] for i, g in goal.items()])
    sub.commit_face_state(character=who)
    after = sub.get_face_landmarks(character=who)
    json.dump([[p.x, p.y, p.z] for p in after], open(os.path.join(char_out, "points.json"), "w"))
    say(name, "face shaped")

    # 4. Skin
    skin, given = unreal.MetaHumanCharacterSkinProperties(), recipe["skin"]
    num = given["number"]
    if isinstance(num, str):
        num = unreal.load_asset(HOME + "Presets/" + num).get_editor_property("skin_settings").get_editor_property("skin").face_texture_index
        say(name, "borrowed skin from", given["number"], "index", num)
    skin.u, skin.v, skin.face_texture_index, skin.roughness = given["u"], given["v"], int(num), 1.0
    settings = unreal.MetaHumanCharacterSkinSettings()
    settings.skin = skin
    if given.get("freckles"):
        spots = unreal.MetaHumanCharacterFrecklesProperties()
        spots.density, spots.strength = given["freckles"][:2]
        spots.mask = unreal.MetaHumanCharacterFrecklesMask.TYPE2
        settings.freckles = spots
    places = unreal.MetaHumanCharacterAccentRegions()
    for place, nums in given.get("places", {}).items():
        setattr(places, place, accent(nums))
    settings.accents = places
    who.preview_material_type = unreal.MetaHumanCharacterSkinPreviewMaterial.EDITABLE
    sub.commit_skin_settings(character=who, skin_settings=settings)

    # 4b. Native Unreal Eyes
    apply_eyes(sub, who, name, recipe)

    # 5. Native Grooms + Clothing + Preview Assembly
    attach_wardrobe(sub, who, name, recipe)

    # 6. Save character before cloud/assembly so face, body, grooms, and clothing are never lost
    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)

    # 7. Optional Cloud Assembly (4K textures + rig + build_meta_human) — requires user Epic sign-in
    if JOB.get("cloud"):
        say(name, "requesting Epic cloud auto-rigging & 4K texture synthesis...")
        rig_p = unreal.MetaHumanCharacterAutoRiggingRequestParams()
        rig_p.blocking, rig_p.report_progress = True, False
        rig_p.rig_type = unreal.MetaHumanRigType.JOINTS_ONLY
        sub.request_auto_rigging(character=who, params=rig_p)

        tex_p = unreal.MetaHumanCharacterTextureRequestParams()
        tex_p.blocking, tex_p.report_progress = True, False
        sub.request_texture_sources(character=who, params=tex_p)
        unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)
        say(name, "saved 4K cloud textures & auto-rig onto /Game/Characters/" + name)

        if sub.can_build_meta_human(character=who):
            bp = unreal.MetaHumanCharacterEditorBuildParameters()
            bp.pipeline_type = unreal.MetaHumanDefaultPipelineType.OPTIMIZED
            bp.pipeline_quality = unreal.MetaHumanQualityLevel.HIGH
            bp.absolute_build_path = f"/Game/Assembled/{name}"
            bp.common_folder_path = "/Game/Assembled/Common"
            bp.enable_wardrobe_item_validation = True
            try:
                sub.build_meta_human(character=who, params=bp)
            except Exception as err:
                # UE 5.8 ControlRig reroute warnings can surface as RuntimeError even when assembly finishes
                say(name, "build_meta_human logged non-fatal error:", str(err)[:240])
            unreal.EditorAssetLibrary.save_directory("/Game/Assembled", only_if_is_dirty=False, recursive=True)
            assembled = unreal.EditorAssetLibrary.list_assets(f"/Game/Assembled/{name}", recursive=True)
            say(name, f"cloud MetaHuman assembled ({len(assembled)} assets in /Game/Assembled/{name})")
        else:
            say(name, "cloud assembly skipped (sign in to Epic Games in Unreal first)")

    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)
    say(name, "saved /Game/Characters/" + name)

    # 7. Export Head + Body geometry
    wanted = unreal.MetaHumanGeometryExportParams()
    wanted.project_path = "/Game/Characters/Mesh"
    wanted.head_skeletal_mesh = True
    wanted.body_skeletal_mesh = True
    wanted.full_body_skeletal_mesh = False
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(who, wanted)
    for part, suffix in (("head", "Head"), ("body", "Body")):
        mesh = unreal.load_asset(f"/Game/Characters/Mesh/{name}_{suffix}")
        if mesh:
            res = mesh_out.write(mesh, os.path.join(char_out, f"{part}_0.obj"), 0)
            say(name, part, "LOD0:", res)

    sub.remove_object_to_edit(character=who)


try:
    for cname, crecipe in JOB["characters"].items():
        build_one(cname, crecipe)
    for st in JOB.get("styles", []):
        try:
            export_card_style(st)
        except Exception as _ce:
            say("card export skipped (optional for native Unreal render):", st, str(_ce))
    say("done")
except Exception:
    say("FAILED", traceback.format_exc().replace("\n", " | "))
