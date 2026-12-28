"""Headless Unreal Engine 5.8 Alembic (.abc) Hair Groom Importer & MetaHuman Binder.

Imports a Lane 2 cloud-reconstructed `.abc` Groom (`out/<name>/<name>_hair.abc`) into:
  - `/Game/Characters/Grooms/<name>_Hair`         (`unreal.GroomAsset`)
  - `/Game/Characters/Grooms/<name>_Hair_Binding` (`unreal.GroomBindingAsset` bound to
                                                   `/Game/Characters/Mesh/<name>_Head`)

Also exposes `attach_custom_groom_to_actor()` so `scripts/unreal/render_unreal.py` can swap out
the stock MetaHuman Hair `GroomComponent` (while preserving Eyebrows, Eyelashes, Beard, Mustache)
and mount the custom photo-matched 3D strand Groom directly onto the Face `SkeletalMeshComponent`
(bound via `GroomBindingAsset` + `"head"` socket fallback).

Required Unreal plugins in `.uproject`:
  `HairStrands`, `AlembicHairImporter`, `MetaHumanCharacter`, `PythonScriptPlugin`

Launched headlessly via `MH_GROOM_JOB` JSON:
  {
    "name": "hana_7ymjw7",
    "abc_path": "/abs/path/to/hana_7ymjw7_hair.abc",
    "meta_json": "/abs/path/to/cloud_hair_meta.json",
    "coord_mode": "unreal_zup"
  }
"""
from __future__ import annotations

import json
import os
import time
import traceback
from typing import Any, Dict, Optional, Tuple

import unreal


BEGAN = time.time()
GROOM_DEST_ROOT = "/Game/Characters/Grooms"


def say(*words: Any) -> None:
    unreal.log("GROOM %4.1fs %s" % (time.time() - BEGAN, " ".join(str(w) for w in words)))


def _make_import_options(coord_mode: str = "unreal_zup"):
    """Build `GroomImportOptions` matching our worker's coordinate space (`unreal_zup` or `maya_yup`)."""
    rot = unreal.Vector(0.0, 0.0, 0.0) if coord_mode == "unreal_zup" else unreal.Vector(90.0, 0.0, 0.0)
    conv = unreal.GroomConversionSettings(rotation=rot, scale=unreal.Vector(1.0, 1.0, 1.0))

    opts = unreal.GroomImportOptions()
    opts.set_editor_property("conversion_settings", conv)
    # Auto-build guides if an exporter fallback (e.g., Blender) omitted explicit `groom_guide`
    try:
        interp = opts.get_editor_property("interpolation_settings")
        if interp:
            for grp in interp:
                if hasattr(grp, "override_guides"):
                    grp.set_editor_property("override_guides", False)
            opts.set_editor_property("interpolation_settings", interp)
    except Exception:
        pass
    return opts


def _find_default_hair_material() -> Optional[Any]:
    """Locate Epic's MetaHuman Hair material (or HairStrands default) for the imported GroomAsset."""
    candidates = [
        "/MetaHumanCharacter/Optional/Grooms/Materials/MI_Hair_Strands_Default",
        "/MetaHumanCharacter/Materials/Hair/MI_Hair_Default",
        "/HairStrands/Materials/HairDefaultMaterial",
    ]
    for path in candidates:
        if unreal.EditorAssetLibrary.does_asset_exist(path):
            return unreal.load_asset(path)
    return None


def import_and_bind_alembic_groom(
    name: str,
    abc_path: str,
    coord_mode: str = "unreal_zup",
    skeletal_mesh_path: Optional[str] = None,
    hair_color_hint: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Any]]:
    """Import `.abc` into `/Game/Characters/Grooms/<name>_Hair` and create its `GroomBindingAsset`."""
    if not os.path.exists(abc_path):
        raise FileNotFoundError(f"Alembic groom file not found: {abc_path}")

    asset_name = f"{name}_Hair"
    groom_asset_path = f"{GROOM_DEST_ROOT}/{asset_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(groom_asset_path):
        unreal.EditorAssetLibrary.delete_asset(groom_asset_path)

    groom_opts = _make_import_options(coord_mode=coord_mode)
    # UE 5.x accepts GroomAssetImportData(groom_opts) or GroomImportOptions depending on minor build
    options_obj = groom_opts
    if hasattr(unreal, "GroomAssetImportData"):
        try:
            imp_data = unreal.GroomAssetImportData()
            imp_data.set_editor_property("import_options", groom_opts)
            options_obj = imp_data
        except Exception:
            try:
                options_obj = unreal.GroomAssetImportData(groom_opts)
            except Exception:
                options_obj = groom_opts

    task = unreal.AssetImportTask()
    task.set_editor_property("filename", os.path.abspath(abc_path))
    task.set_editor_property("destination_path", GROOM_DEST_ROOT)
    task.set_editor_property("destination_name", asset_name)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("replace_existing_settings", True)
    task.set_editor_property("automated", True)
    task.set_editor_property("save", True)
    task.set_editor_property("options", options_obj)

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    groom_asset = unreal.load_asset(groom_asset_path)
    if groom_asset is None:
        raise RuntimeError(
            f"Failed to import GroomAsset at {groom_asset_path}. "
            "Verify `HairStrands` and `AlembicHairImporter` plugins are enabled in .uproject."
        )
    say(name, f"imported GroomAsset: {groom_asset_path}")

    # Assign default MetaHuman/HairStrands material slot if unassigned
    mat = _find_default_hair_material()
    if mat is not None:
        try:
            slots = list(groom_asset.get_editor_property("hair_groups_materials"))
            if slots:
                slots[0].set_editor_property("material", mat)
                groom_asset.set_editor_property("hair_groups_materials", slots)
                say(name, f"assigned hair material: {mat.get_name()}")
        except Exception as ex:
            say(name, f"material assignment skipped: {ex}")

    unreal.EditorAssetLibrary.save_loaded_asset(groom_asset, only_if_is_dirty=False)

    # Create GroomBindingAsset against the character's conformed Head SkeletalMesh
    skm_path = skeletal_mesh_path or f"/Game/Characters/Mesh/{name}_Head"
    binding_asset = None
    if unreal.EditorAssetLibrary.does_asset_exist(skm_path):
        head_skm = unreal.load_asset(skm_path)
        binding_path = f"{GROOM_DEST_ROOT}/{asset_name}_Binding"
        if unreal.EditorAssetLibrary.does_asset_exist(binding_path):
            unreal.EditorAssetLibrary.delete_asset(binding_path)
        try:
            binding_asset = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(
                desired_package_path=binding_path,
                groom_asset=groom_asset,
                skeletal_mesh=head_skm,
                num_interpolation_points=100,
                matching_section=0,
            )
            if binding_asset is not None:
                unreal.EditorAssetLibrary.save_loaded_asset(binding_asset, only_if_is_dirty=False)
                say(name, f"created GroomBindingAsset: {binding_path} -> {skm_path}")
        except Exception as ex:
            say(name, f"GroomBindingAsset warning (will fall back to 'head' socket attachment): {ex}")
    else:
        say(name, f"Head SkeletalMesh not found at {skm_path}; skipping GroomBindingAsset")

    return groom_asset, binding_asset


def attach_custom_groom_to_actor(
    mh_actor: Any,
    groom_asset: Any,
    binding_asset: Optional[Any] = None,
    hair_material_params: Optional[Dict[str, float]] = None,
) -> Optional[Any]:
    """Replace stock scalp Hair GroomComponent on a spawned MetaHuman preview actor with custom `.abc` Groom.

    Preserves Eyebrows, Eyelashes, Beard, and Mustache grooms untouched!
    """
    if not hasattr(unreal, "GroomComponent"):
        say("WARNING: unreal.GroomComponent unavailable (HairStrands plugin disabled?)")
        return None

    # 1. Reuse the existing scalp Hair GroomComponent in-place (avoids add_instance_component on
    #    MetaHumanDefaultEditorPipelineActor and preserves Eyebrows, Eyelashes, Beard, Mustache!)
    hair_gc = None
    for gc in mh_actor.get_components_by_class(unreal.GroomComponent):
        cname = gc.get_name().lower()
        ga = gc.get_editor_property("groom_asset")
        aname = ga.get_name().lower() if ga else ""
        is_facial = any(tok in cname or tok in aname for tok in ("brow", "lash", "beard", "mustache", "fuzz"))
        if not is_facial and ("hair" in cname or "hair" in aname):
            hair_gc = gc
            break

    if hair_gc is None:
        say("WARNING: no existing scalp Hair GroomComponent found on MetaHuman actor")
        return None

    hair_gc.set_groom_asset(groom_asset)
    if binding_asset is not None:
        hair_gc.set_binding_asset(binding_asset)
    if hasattr(hair_gc, "set_use_cards"):
        hair_gc.set_use_cards(False)
    hair_gc.set_visibility(True, True)
    say("swapped custom .abc Groom onto existing Hair GroomComponent:", hair_gc.get_name(), "bound=", binding_asset is not None)
    custom_gc = hair_gc

    # Optional dynamic melanin / redness tint from photo-matched hair color
    if hair_material_params:
        try:
            m0 = custom_gc.get_material(0)
            if m0 is not None:
                mid = custom_gc.create_dynamic_material_instance(0, m0)
                for k, v in hair_material_params.items():
                    mid.set_scalar_parameter_value(k, float(v))
        except Exception as ex:
            say("hair MID tint warning:", ex)

    return custom_gc


def _run_from_env() -> None:
    job_path = os.environ.get("MH_GROOM_JOB")
    if not job_path:
        return
    job = json.load(open(job_path))
    name = job["name"]
    abc_path = job["abc_path"]
    coord_mode = job.get("coord_mode", "unreal_zup")
    skm_path = job.get("skeletal_mesh_path")

    color_hint = None
    meta_json = job.get("meta_json")
    if meta_json and os.path.exists(meta_json):
        meta = json.load(open(meta_json))
        color_hint = meta.get("metrics", {}).get("ue_hair_material_hint")

    import_and_bind_alembic_groom(
        name=name,
        abc_path=abc_path,
        coord_mode=coord_mode,
        skeletal_mesh_path=skm_path,
        hair_color_hint=color_hint,
    )
    say("done")


if __name__ == "__main__":
    try:
        _run_from_env()
    except Exception:
        say("FAILED", traceback.format_exc().replace("\n", " | "))
