"""One MetaHuman character asset: opened for editing, and its head and body read out as plain points."""
import array, json

import unreal

import job

PRESETS = "/MetaHumanCharacter/Optional/Presets/"
Ask, Lists = unreal.GeometryScript_MeshQueries, unreal.GeometryScript_List


def maker():
    return unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)


def opened(who):
    if not maker().is_object_added_for_editing(who):
        maker().try_add_object_to_edit(character=who)
    return who


def character(new=False):
    """The one this run works on. new: a plain one in its place, for an old one keeps what its face was given before."""
    path = job.place("Person")
    if new:
        unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
        unreal.SystemLibrary.collect_garbage()
        disk = job.ROOT / "out/likeness/Content" / job.who() / "Person.uasset"
        if disk.is_file():
            unreal.AssetRegistryHelpers.get_asset_registry().scan_files_synchronous([str(disk)], True)
        if unreal.EditorAssetLibrary.does_asset_exist(path):
            old = unreal.load_asset(path)
            if old and maker().is_object_added_for_editing(old):
                maker().remove_object_to_edit(old)
            del old
            unreal.SystemLibrary.collect_garbage()
            if not unreal.EditorAssetLibrary.delete_asset(path):
                raise RuntimeError(f"{path} is held by something and can't be made anew")
    return opened(job.asset("Person", unreal.MetaHumanCharacter, unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew)))


def exported(who, part="Head"):
    how = unreal.MetaHumanGeometryExportParams()
    for key, value in dict(project_path=job.place("Mesh"), head_skeletal_mesh=part == "Head", body_skeletal_mesh=part == "Body", full_body_skeletal_mesh=False, overwrite_existing_assets=True).items():
        how.set_editor_property(key, value)
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(who, how)
    mesh, which = unreal.new_object(type=unreal.DynamicMesh), unreal.GeometryScriptMeshReadLOD()
    which.lod_type, which.lod_index = unreal.GeometryScriptLODType.SOURCE_MODEL, 0
    unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(unreal.load_asset(job.place(f"Mesh/Person_{part}")), mesh, unreal.GeometryScriptCopyMeshFromAssetOptions(), which)
    return mesh


def points(mesh):
    """x, y, z of every point, one after another."""
    out = array.array("f")
    for p in Lists.convert_vector_list_to_array(next(x for x in Ask.get_all_vertex_positions(mesh, False) if isinstance(x, unreal.GeometryScriptVectorList))):
        out.extend((p.x, p.y, p.z))
    return out


def read(path):
    out = array.array("f")
    out.frombytes(path.read_bytes())
    return out


def recipe():
    return json.loads(job.home("recipe.json").read_text())
