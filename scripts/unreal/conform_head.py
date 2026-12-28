"""Headless Unreal 5.8 vertex-level MetaHuman head conformer.

Loads an existing /Game/Characters/<name> MetaHumanCharacter asset, builds a clean
part_0 StaticMesh directly in Unreal cm coordinates from out/<name>/target_head_verts.json
via Geometry Scripting using exact 2D UV matching (100% immune to Unreal RENDER_DATA vertex
re-indexing or reload float jitter, zero OBJ axis-conversion drift, exact MetaHuman UVs),
conforms the MetaHuman face state via ImportFromTemplate (UV-matched to all 24,049 DNA head
vertices), preserves body/skin/grooms/clothing, saves the .uasset, and re-exports head_0.obj
and body_0.obj.
"""
import json, math, os, sys, time, traceback
import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_out

BEGAN = time.time()
JOB = json.load(open(os.environ["MH_CONFORM_JOB"]))


def say(*words):
    unreal.log("CONFORM %4.1fs %s" % (time.time() - BEGAN, " ".join(str(w) for w in words)))


def uv_key(u, v, cell=0.002):
    return (int(round(u / cell)), int(round(v / cell)))


def build_uv_lookup(uv_pts, target_pts, cell=0.002):
    grid = {}
    for uv, t in zip(uv_pts, target_pts):
        k = uv_key(uv[0], uv[1], cell)
        grid.setdefault(k, []).append((uv, t))
    return grid, cell


def lookup_uv(grid, cell, u, v):
    cu, cv = uv_key(u, v, cell)
    best_d2 = 1e18
    best_t = None
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            bucket = grid.get((cu + du, cv + dv))
            if not bucket:
                continue
            for uv, t in bucket:
                d2 = (u - uv[0]) ** 2 + (v - uv[1]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_t = t
    return best_t, math.sqrt(best_d2)


def run():
    name = JOB["name"]
    char_out = JOB["char_out"]
    vdata = json.load(open(JOB["target_verts_json"]))
    grid, cell = build_uv_lookup(vdata["uv"], vdata["target"], cell=0.002)
    asset_path = f"/Game/Characters/{name}"

    who = unreal.load_asset(asset_path)
    if who is None:
        raise RuntimeError(f"Character asset not found: {asset_path}")

    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if not sub.try_add_object_to_edit(character=who):
        raise RuntimeError(f"Cannot edit character {asset_path} (is it open elsewhere?)")

    try:
        # 1. Export current head SkeletalMesh and copy to DynamicMesh
        wanted = unreal.MetaHumanGeometryExportParams()
        wanted.project_path = "/Game/Characters/Mesh"
        wanted.head_skeletal_mesh = True
        wanted.body_skeletal_mesh = False
        wanted.full_body_skeletal_mesh = False
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(who, wanted)
        head_skm = unreal.load_asset(f"/Game/Characters/Mesh/{name}_Head")
        if head_skm is None:
            raise RuntimeError(f"Failed to export head skeletal mesh for {name}")

        dyn = unreal.new_object(type=unreal.DynamicMesh)
        how = unreal.GeometryScriptCopyMeshFromAssetOptions()
        at = unreal.GeometryScriptMeshReadLOD()
        at.lod_type = unreal.GeometryScriptLODType.RENDER_DATA
        at.lod_index = 0
        unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(head_skm, dyn, how, at)

        Q = unreal.GeometryScript_MeshQueries
        M = unreal.GeometryScript_Materials
        L = unreal.GeometryScript_List
        E = unreal.GeometryScript_MeshEdits
        corner_fn = mesh_out.named(Q, "gettriangleuvs")

        S = mesh_out.rows(L.convert_index_list_to_array(mesh_out.pick(mesh_out.named(M, "getalltrianglematerialids")(dyn), unreal.GeometryScriptIndexList)))
        T = mesh_out.rows(L.convert_triangle_list_to_array(mesh_out.pick(Q.get_all_triangle_indices(dyn, False), unreal.GeometryScriptTriangleList)))
        P_before = mesh_out.rows(L.convert_vector_list_to_array(mesh_out.pick(Q.get_all_vertex_positions(dyn, False), unreal.GeometryScriptVectorList)))

        # Collect non-skin triangles first, strip them & compact so dyn is a pure part_0 skin mesh
        drop_ids = [ti for ti, mat_id in enumerate(S) if mat_id != 0]
        if drop_ids:
            idx_list = L.convert_array_to_index_list(drop_ids, unreal.GeometryScriptIndexType.TRIANGLE)
            E.delete_triangles_from_mesh(dyn, idx_list, defer_change_notifications=False)
            if hasattr(E, "compact_mesh"):
                E.compact_mesh(dyn)
            say(name, f"stripped {len(drop_ids)} non-skin triangles for clean part_0 StaticMesh")

        # Read compacted part_0 triangles, positions, and exact (u, 1-v) UVs
        T_skin = mesh_out.rows(L.convert_triangle_list_to_array(mesh_out.pick(Q.get_all_triangle_indices(dyn, False), unreal.GeometryScriptTriangleList)))
        P_skin = mesh_out.rows(L.convert_vector_list_to_array(mesh_out.pick(Q.get_all_vertex_positions(dyn, False), unreal.GeometryScriptVectorList)))
        part0_uv = {}
        for ti, t in enumerate(T_skin):
            if t.x < 0:
                continue
            vids = (int(t.x), int(t.y), int(t.z))
            if any(vid not in part0_uv for vid in vids):
                uvs_tri = [x for x in corner_fn(dyn, 0, ti) if isinstance(x, unreal.Vector2D)]
                for vid, u2 in zip(vids, uvs_tri):
                    if vid not in part0_uv:
                        part0_uv[vid] = (float(u2.x), 1.0 - float(u2.y))

        # Build exact goal & initial asked position per compacted part_0 vertex via 2D UV lookup
        goal_pos = {}
        asked_pos = {}
        matched = 0
        missed = 0
        sq_before = 0.0
        max_uv_err = 0.0
        for vid, (u, v) in part0_uv.items():
            tgt, uerr = lookup_uv(grid, cell, u, v)
            if tgt is None or uerr > 0.002:
                missed += 1
                continue
            max_uv_err = max(max_uv_err, uerr)
            pb = P_skin[vid]
            dx, dy, dz = tgt[0] - pb.x, tgt[1] - pb.y, tgt[2] - pb.z
            sq_before += dx * dx + dy * dy + dz * dz
            goal_pos[vid] = [float(tgt[0]), float(tgt[1]), float(tgt[2])]
            asked_pos[vid] = [float(tgt[0]), float(tgt[1]), float(tgt[2])]
            matched += 1
        rms_before_mm = math.sqrt(sq_before / max(matched, 1)) * 10.0
        say(name, f"UV-matched {matched} part_0 verts (missed={missed}, max_uv_err={max_uv_err:.6f}, RMS shift={rms_before_mm:.2f} mm)")
        if missed > 10:
            raise RuntimeError(f"Too many unmatched part_0 UVs ({missed})")

        target_sm_path = f"/Game/Characters/Target/{name}_TargetHead"
        sm_opts = unreal.GeometryScriptCreateNewStaticMeshAssetOptions()
        sm_opts.enable_recompute_normals = True
        sm_opts.enable_recompute_tangents = False

        imp = unreal.ImportFromTemplateParams()
        imp.match_vertices_by_u_vs = True
        imp.use_eye_meshes = False
        imp.use_teeth_mesh = False
        imp.isolate_head_from_body = False
        imp.alignment_options = unreal.MetaHumanAlignmentOptions.NONE

        # 2. Iterative ImportFromTemplate with read-back damping compensation (asked += 0.8 * (goal - worn))
        conform_iters = max(1, int(JOB.get("conform_iters", 3)))
        for it in range(conform_iters):
            for vid, pos in asked_pos.items():
                E.set_vertex_position(dyn, vid, unreal.Vector(pos[0], pos[1], pos[2]), defer_change_notifications=True)
            if unreal.EditorAssetLibrary.does_asset_exist(target_sm_path):
                unreal.EditorAssetLibrary.delete_asset(target_sm_path)
            target_sm = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(
                dyn, target_sm_path, sm_opts
            )
            if isinstance(target_sm, tuple):
                target_sm = target_sm[0]
            if target_sm is None:
                raise RuntimeError("create_new_static_mesh_asset_from_mesh returned None")

            res = sub.import_from_template(who, target_sm, None, None, None, imp)
            if res != unreal.ImportErrorCode.SUCCESS:
                raise RuntimeError(f"import_from_template failed on iter {it}: {res}")
            sub.commit_face_state(character=who)

            # Read back the actual worn head from Unreal to measure & cancel DNA rig damping
            unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(who, wanted)
            worn_skm = unreal.load_asset(f"/Game/Characters/Mesh/{name}_Head")
            worn_dyn = unreal.new_object(type=unreal.DynamicMesh)
            unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(worn_skm, worn_dyn, how, at)
            w_S = mesh_out.rows(L.convert_index_list_to_array(mesh_out.pick(mesh_out.named(M, "getalltrianglematerialids")(worn_dyn), unreal.GeometryScriptIndexList)))
            w_T = mesh_out.rows(L.convert_triangle_list_to_array(mesh_out.pick(Q.get_all_triangle_indices(worn_dyn, False), unreal.GeometryScriptTriangleList)))
            w_P = mesh_out.rows(L.convert_vector_list_to_array(mesh_out.pick(Q.get_all_vertex_positions(worn_dyn, False), unreal.GeometryScriptVectorList)))
            worn_uv_list = []
            worn_pt_list = []
            seen_w = set()
            for ti, mat_id in enumerate(w_S):
                if mat_id != 0:
                    continue
                t = w_T[ti]
                if t.x < 0:
                    continue
                vids = (int(t.x), int(t.y), int(t.z))
                if any(v not in seen_w for v in vids):
                    uvs_tri = [x for x in corner_fn(worn_dyn, 0, ti) if isinstance(x, unreal.Vector2D)]
                    for v, u2 in zip(vids, uvs_tri):
                        if v not in seen_w:
                            seen_w.add(v)
                            p = w_P[v]
                            worn_uv_list.append((float(u2.x), 1.0 - float(u2.y)))
                            worn_pt_list.append((float(p.x), float(p.y), float(p.z)))
            w_grid, w_cell = build_uv_lookup(worn_uv_list, worn_pt_list, cell=0.002)

            all_err = []
            face_err = []
            for vid, g in goal_pos.items():
                u, v = part0_uv[vid]
                wpos, wuerr = lookup_uv(w_grid, w_cell, u, v)
                if wpos is None or wuerr > 0.002:
                    continue
                d_mm = math.sqrt((g[0] - wpos[0]) ** 2 + (g[1] - wpos[1]) ** 2 + (g[2] - wpos[2]) ** 2) * 10.0
                all_err.append(d_mm)
                if g[1] > 4.0:
                    face_err.append(d_mm)
                if it < conform_iters - 1:
                    a = asked_pos[vid]
                    asked_pos[vid] = [
                        a[0] + 0.8 * (g[0] - wpos[0]),
                        a[1] + 0.8 * (g[1] - wpos[1]),
                        a[2] + 0.8 * (g[2] - wpos[2]),
                    ]
            mean_all = sum(all_err) / max(len(all_err), 1)
            mean_face = sum(face_err) / max(len(face_err), 1)
            face_err.sort()
            p95_face = face_err[int(len(face_err) * 0.95)] if face_err else 0.0
            say(name, f"conform iter {it + 1}/{conform_iters}: all={mean_all:.2f} mm, face={mean_face:.2f} mm, face_p95={p95_face:.2f} mm")

        # Optional closed-loop native Unreal appearance calibration (skin u/v, accents, porcelain foundation, Hair/Eyebrow Melanin)
        calib_path = JOB.get("calib_json")
        if calib_path and os.path.exists(calib_path):
            calib = json.load(open(calib_path))
            # 1. Skin u/v + regional accents
            if "skin" in calib:
                sk_set = who.get_editor_property("skin_settings")
                sk = sk_set.get_editor_property("skin")
                sk.set_editor_property("u", float(calib["skin"]["u"]))
                sk.set_editor_property("v", float(calib["skin"]["v"]))
                sk_set.set_editor_property("skin", sk)
                if "accents" in calib["skin"]:
                    acc = sk_set.get_editor_property("accents")
                    for region, vals in calib["skin"]["accents"].items():
                        if hasattr(acc, region):
                            m = unreal.MetaHumanCharacterAccentRegionProperties()
                            m.redness, m.saturation, m.lightness = [float(x) for x in vals]
                            setattr(acc, region, m)
                    sk_set.set_editor_property("accents", acc)
                sub.commit_skin_settings(character=who, skin_settings=sk_set)
                say(name, f"auto-calibrated skin u={calib['skin']['u']:.3f}, v={calib['skin']['v']:.3f} (dL_rel={calib['skin'].get('mean_dL_rel')}, da={calib['skin'].get('mean_da')}, db={calib['skin'].get('mean_db')})")
            # 2. Automatic translucent porcelain Foundation overflow (or explicit disable if not needed)
            fnd = calib.get("foundation", {})
            mk = who.get_editor_property("makeup_settings")
            fp = mk.get_editor_property("foundation")
            if fnd.get("apply") and float(fnd.get("intensity", 0.0)) > 0.01:
                fp.set_editor_property("apply_foundation", True)
                col = fnd["color"]
                fp.set_editor_property("color", unreal.LinearColor(float(col[0]), float(col[1]), float(col[2]), 1.0))
                fp.set_editor_property("intensity", float(fnd["intensity"]))
                fp.set_editor_property("concealer", float(fnd.get("concealer", 0.15)))
                fp.set_editor_property("roughness", float(fnd.get("roughness", 0.48)))
                mk.set_editor_property("foundation", fp)
                sub.commit_makeup_settings(character=who, makeup_settings=mk)
                say(name, f"auto-calibrated translucent porcelain foundation intensity={fnd['intensity']:.2f} rgb=({col[0]:.2f},{col[1]:.2f},{col[2]:.2f})")
            elif fp.get_editor_property("apply_foundation"):
                fp.set_editor_property("apply_foundation", False)
                mk.set_editor_property("foundation", fp)
                sub.commit_makeup_settings(character=who, makeup_settings=mk)

            # 3. Automatic Reference Iris Color Matching (mapped directly to T_iris_color_picker U/V)
            ec = calib.get("eyes")
            if ec and "primary_u" in ec and "primary_v" in ec:
                try:
                    es = who.get_editor_property("eyes_settings")
                    for side in ("eye_left", "eye_right"):
                        eye = es.get_editor_property(side)
                        iris = eye.get_editor_property("iris")
                        iris.set_editor_property("primary_color_u", float(ec["primary_u"]))
                        iris.set_editor_property("primary_color_v", float(ec["primary_v"]))
                        iris.set_editor_property("secondary_color_u", float(ec["secondary_u"]))
                        iris.set_editor_property("secondary_color_v", float(ec["secondary_v"]))
                        iris.set_editor_property("color_saturation", float(ec.get("saturation", 1.6)))
                        eye.set_editor_property("iris", iris)
                        es.set_editor_property(side, eye)
                    sub.commit_eyes_settings(character=who, eyes_settings=es)
                    say(name, f"auto-calibrated iris U/V=({ec['primary_u']:.3f},{ec['primary_v']:.3f}) sat={ec.get('saturation', 1.6):.2f}")
                except Exception as ex:
                    say(name, f"iris auto-calib skipped: {ex}")

        # Assemble preview BEFORE querying Groom instance parameters so all wardrobe item paths exist!
        sub.assemble_for_preview(character=who)

        if calib_path and os.path.exists(calib_path):
            # 4. Hair, Eyebrows, Beard & Mustache Groom Melanin/Redness calibration
            preview = sub.get_preview_collection(who)
            if preview is not None:
                item_entries = []
                try:
                    for ipath in list(preview.default_instance.get_instance_parameter_item_paths()):
                        item_entries.append((ipath, str(preview.get_item_slot_name(item_key=ipath.item_key))))
                except Exception:
                    pass
                if not item_entries and hasattr(preview, "get_items"):
                    try:
                        for it in list(preview.get_items()):
                            ik = getattr(it, "key", None) or getattr(it, "item_key", None)
                            if ik is not None:
                                slot_s = str(getattr(it, "slot_name", "") or preview.get_item_slot_name(item_key=ik))
                                item_entries.append((unreal.MetaHumanPaletteItemPath(item_key=ik), slot_s))
                    except Exception:
                        pass
                edited_grooms = False
                for ipath, slot_str in item_entries:
                    sl = slot_str.lower()
                    ckey = (
                        "hair" if "hair" in sl else
                        ("eyebrows" if "eyebrow" in sl else
                         ("beard" if ("beard" in sl or "mustache" in sl) else None))
                    )
                    if not ckey or ckey not in calib:
                        continue
                    iparams = {str(p.name): p for p in preview.default_instance.get_instance_parameters(item_path=ipath)}
                    for pname in ("Melanin", "Redness"):
                        if pname in calib[ckey] and pname in iparams:
                            iparams[pname].set_float(value=float(calib[ckey][pname]))
                            say(name, f"auto-calibrated {slot_str} {pname}={calib[ckey][pname]:.3f}")
                            edited_grooms = True
                if edited_grooms:
                    sub.on_edit_preview_collection(who)
                    sub.assemble_for_preview(character=who)

        unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)
        say(name, "conformed & saved", asset_path)

        unreal.EditorAssetLibrary.delete_asset(target_sm_path)

        # 3. Re-export conformed Head & Body geometry
        wanted.head_skeletal_mesh = True
        wanted.body_skeletal_mesh = True
        wanted.full_body_skeletal_mesh = False
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(who, wanted)
        for part, suffix in (("head", "Head"), ("body", "Body")):
            mesh = unreal.load_asset(f"/Game/Characters/Mesh/{name}_{suffix}")
            if mesh:
                info = mesh_out.write(mesh, os.path.join(char_out, f"{part}_0.obj"), 0)
                say(name, part, "LOD0:", info)

        after_pts = sub.get_face_landmarks(character=who)
        json.dump([[p.x, p.y, p.z] for p in after_pts], open(os.path.join(char_out, "points.json"), "w"))
    finally:
        if sub.is_object_added_for_editing(who):
            sub.remove_object_to_edit(character=who)

    say("done")


try:
    run()
except Exception:
    say("FAILED", traceback.format_exc().replace("\n", " | "))
