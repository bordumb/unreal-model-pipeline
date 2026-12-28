"""Brings the hair that src/likeness/hair/ grew into Unreal: characters/<id>/hair/*.glb -> Hair/<name>/, one mesh or more each. ONLY=Hair,Lashes for some of them"""
import hashlib, json, time

import unreal

import job
from graph import Graph


def grain_texture(file):
    """Import the linear contrast and depth channels without colour compression."""
    folder = job.place("Hair/Grain")
    path = f"{folder}/{file.stem}"
    stamp = hashlib.sha256(file.read_bytes()).hexdigest()
    library = unreal.EditorAssetLibrary
    if library.does_asset_exist(path):
        old = unreal.load_asset(path)
        if library.get_metadata_tag(old, "File") == stamp:
            return old
    task = unreal.AssetImportTask()
    for key, value in dict(filename=str(file), destination_path=folder, automated=True, replace_existing=True, save=False).items():
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    texture = unreal.load_asset(path)
    texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP)
    texture.set_editor_property("srgb", False)
    library.set_metadata_tag(texture, "File", stamp)
    library.save_loaded_asset(texture, only_if_is_dirty=False)
    return texture


def grain(g):
    """Fixed on the groom in object space, independent of the current camera or lamps."""
    file = job.home("hair/grain.json")
    if not file.exists():
        return g.node("Constant", r=0.0), g.node("Constant", r=0.0)
    settings = job.home("look/hair.json")
    looks = json.loads(settings.read_text()) if settings.exists() else {}
    fields = {}
    position = g.node("LocalPosition")
    signals = {}
    for i, (name, view) in enumerate(json.loads(file.read_text()).items()):
        def vec(values):
            return "float%d(%s)" % (len(values), ", ".join(str(float(v)) for v in values))

        right, down, ahead = map(vec, view["axes"])
        uvz = g.custom(f"""
            float3 q = P - {vec(view["eye"])};
            float z = dot(q, {ahead});
            float2 uv = {vec(view["mid"])} + float2(dot(q, {right}), dot(q, {down})) / max(z, 1.0);
            return float3(clamp(uv, 0.001, 0.999), z);
        """, "float3", {"P": (position, "")}, title=name + " projection")
        texture = grain_texture(file.parent / f"grain_{name}.png")
        sample = g.node("TextureSample", texture=texture, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        uv = g.custom("return XYZ.xy;", "float2", {"XYZ": (uvz, "")}, title=name + " coordinates")
        g.join(uv, "", sample, "UVs")
        signal = g.custom(f"""
            float dz = {view["low"]} + Map.g * {view["span"]} - XYZ.z;
            float seen = smoothstep(-0.15, 0.25, dz) * Map.b;
            return float2((Map.r - 0.5) * seen, seen);
        """, "float2", {"Map": (sample, "RGB"), "XYZ": (uvz, "")}, title=name + " visible grain")
        signals[f"View{i}"] = signal, ""
        if looks.get(name, {}).get("LockField"):
            correction = grain_texture(job.home(f"look/locks_{name}.png"))
            local = g.node("TextureSample", texture=correction, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
            g.join(uv, "", local, "UVs")
            visible = g.custom("""
                float weight = Visible.y * Map.g;
                return float2((Map.r * 255.0 - 128.0) / 170.0 * weight, weight);
            """, "float2", {"Map": (local, "RGB"), "Visible": (signal, "")}, title=name + " lock field")
            fields[f"View{i}"] = visible, ""
    code = "float2 total = " + " + ".join(signals) + "; return total.x / max(1.0, total.y);"
    local = g.node("Constant", r=0.0) if not fields else g.custom(
        "float2 total = " + " + ".join(fields) + "; return total.x / max(1.0, total.y);",
        "float", fields, title="local lock response")
    return g.custom(code, "float", signals, title="lock contrast"), local


def look():
    """Hair as Unreal shades it: light runs along it and through it. Colour is in the hairs themselves, as its square root. A lock shares fine contrast, while each fibre has its own glint."""
    g = Graph("Hair/Strand", shading_model=unreal.MaterialShadingModel.MSM_HAIR, two_sided=True)
    vertex = g.node("VertexColor")
    detail, local = grain(g)
    # The fitter supplies linear RGB per material. Keep the original Tint for older packages.
    scalp = g.number("Scalp", 0.0)
    facial = g.number("FacialHair", 0.0)
    # LockField stays off while the native fit measures its uncorrected captures.
    field = g.custom("return Scalp * Enabled * LocalValue;", "float", {
        "Scalp": (scalp, ""), "Enabled": (g.number("LockField", 0.0), ""),
        "LocalValue": (local, "")}, title="measured streaks")
    pigment = {
        "Correction": (field, ""),
        "Band": (detail, ""), "C": (vertex, ""), "Scalp": (scalp, ""),
        "T": (g.node("VectorParameter", parameter_name="Tint", default_value=unreal.LinearColor(1, 1, 1, 1)), ""),
        "Base": (g.node("VectorParameter", parameter_name="LockTint", default_value=unreal.LinearColor(1, 1, 1, 1)), ""),
        "Gain": (g.node("VectorParameter", parameter_name="LockContrast", default_value=unreal.LinearColor(0, 0, 0, 1)), ""),
    }
    g.ends(g.custom("""
        float3 tint = lerp(float3(1,1,1), Base.rgb, Scalp);
        float3 locks = exp(Band * (1.0 + Scalp * Gain.rgb));
        return C * C * T * tint * locks * exp(Correction);
    """, "float3", pigment, title="lock pigment"), "", "MP_BASE_COLOR")
    # Shadows already reduce indirect light. Preserve the underlying diffuse
    # response there, and let exposed lighter locks scatter more light.
    g.ends(g.custom("""
        float strand = smoothstep(0.45, 0.62, min(C.r, min(C.g, C.b)));
        float local = Extra * (1.0 + max(-0.20, 1.6 * Correction));
        float beard = 0.10 + 0.24 * smoothstep(0.24, 0.50, min(C.r, min(C.g, C.b)));
        return saturate(lerp(S + Scalp * (local + Silver * strand), beard, Facial));
    """, "float", {
        "Facial": (facial, ""), "C": (vertex, ""), "Silver": (g.number("SilverScatter", 0.0), ""),
        "Correction": (field, ""),
        "Scalp": (scalp, ""), "S": (g.number("Scatter", 0.0), ""),
        "Extra": (g.number("LockScatter", 0.0), "")}, title="lock scatter"), "", "MP_METALLIC")
    # UV.y is constant along a strand. The glints follow the hair when the head moves and the lamps change.
    # Centre this variation on the gloss fitted for the whole head, even for nearly black hair.
    glint = g.custom("return 4.0 * pow(saturate(UV.y), 3.0) - 1.0;", "float", {"UV": (g.node("TextureCoordinate"), "")}, title="strand gloss")
    # The studio capture clips its darkest tones. Only that camera enables this small
    # correction, which follows the fibres even where the hair receives very little light.
    response = g.custom("return saturate(Amount) * Correction;", "float", {
        "Amount": (g.number("LockSheen", 0.0), ""), "Correction": (field, "")}, title="dark lock reflectance")
    shadow = {"Facial": (facial, ""), "Response": (response, ""), "C": (vertex, ""), "Band": (detail, ""), "G": (glint, ""), "Lift": (g.number("ShadowLift", 0.0), "")}
    g.ends(g.custom("""
        float3 pigment = C * C;
        float dark = 1.0 - smoothstep(0.01, 0.05, max(pigment.x, max(pigment.y, pigment.z)));
        float3 tone = sqrt(0.5 + 0.5 * min(pigment / 0.003, 2.0));
        return (1.0 - Facial) * Lift * dark * tone * exp(Band + 1.7 * Response) * (1.0 + 0.14 * G);
    """, "float3", shadow, title="dark capture correction"), "", "MP_EMISSIVE_COLOR")
    shine = {"Facial": (facial, ""), "Response": (response, ""), "Band": (detail, ""), "Level": (g.number("Shine", 0.5), ""), "G": (glint, "")}
    rough = {"Facial": (facial, ""), "Band": (detail, ""), "Level": (g.number("Rough", 0.35), ""), "G": (glint, ""), "Alpha": (vertex, "A")}
    g.ends(g.custom("return saturate(lerp(Level, 0.5, Facial) * exp(1.8 * Band + 1.7 * Response) * (1.0 + 0.45 * G));", "float", shine, title="Shine"), "", "MP_SPECULAR")
    # Ordinary meshes have alpha 1. Silver fibres can never become smoother than their recipe allows.
    g.ends(g.custom("return max(1.0 - Alpha, saturate(lerp(Level, 0.4, Facial) * exp(-0.35 * Band) * (1.0 - 0.095 * G)));", "float", rough, title="Rough"), "", "MP_ROUGHNESS")
    return g.finish()


def bring(file, material):
    began, stamp = time.time(), hashlib.md5(file.read_bytes()).hexdigest()
    folder = job.place(f"Hair/{file.stem}")
    old = job.meshes(folder)
    if old and all(unreal.EditorAssetLibrary.get_metadata_tag(one, "File") == stamp for one in old):
        job.say(file.stem, "is the same as last time")
        return
    del old
    unreal.EditorAssetLibrary.delete_directory(folder)                                        # it may have come in more parts
    plain = unreal.InterchangeGenericAssetsPipeline()                                          # only the mesh as it is
    for name, value in dict(build_nanite=False, generate_lightmap_u_vs=False).items():
        plain.mesh_pipeline.set_editor_property(name, value)
    for name, value in dict(recompute_normals=False, recompute_tangents=False, remove_degenerates=False, use_high_precision_tangent_basis=True).items():
        plain.common_meshes_properties.set_editor_property(name, value)
    plain.material_pipeline.set_editor_property("import_materials", False)
    ways = unreal.InterchangePipelineStackOverride()
    ways.add_pipeline(plain)
    task = unreal.AssetImportTask()
    for key, value in dict(options=ways, filename=str(file), destination_path=folder, automated=True, replace_existing=True, save=False).items():
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    job.say("TIME import", round(time.time() - began, 1))
    many = 0
    for mesh in job.meshes(folder):
        fine = mesh.get_editor_property("nanite_settings")                                   # Nanite is not drawn on a Mac: it would leave a few hundred triangles
        if fine.enabled:
            fine.enabled = False
            unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem).set_nanite_settings(mesh, fine, apply_changes=True)
        if mesh.get_material(0) != material:                                                  # every change of a mesh lets Unreal build all of it again
            mesh.set_material(0, material)
        unreal.EditorAssetLibrary.set_metadata_tag(mesh, "File", stamp)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False)
        many += mesh.get_num_triangles(0)
    job.say("TIME saved", round(time.time() - began, 1))
    job.say(file.stem, folder, "triangles", many)


def main():
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)                                   # nobody wears the old hair any more
    material, only = look(), job.word("ONLY")
    for file in sorted(job.home("hair").glob("*.glb")):
        if not only or file.stem in only.split(","):
            bring(file, material)
    job.done()


if __name__ == "__main__":
    main()
