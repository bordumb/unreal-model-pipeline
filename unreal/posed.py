"""Writes the points that src/likeness/shape/pose.py turned on the bones into copies of the character's meshes: Mesh/Person_<Head|Body>_<view>. VIEWS=front,side

The copies are for the pictures beside the photos only. The character itself keeps its own stance and can be moved.
"""
import unreal

import job, metahuman

Assets, Lists = unreal.EditorAssetLibrary, unreal.GeometryScript_List


def read(name):
    a = metahuman.read(job.home(f"shape/{name}.bin"))
    return Lists.convert_array_to_vector_list([unreal.Vector(*a[i:i + 3]) for i in range(0, len(a), 3)])


def main():
    who = metahuman.character()
    for part in ("Head", "Body"):
        mesh = metahuman.exported(who, part)
        for view in job.word("VIEWS").split(","):
            path = job.place(f"Mesh/Person_{part}_{view}")
            if Assets.does_asset_exist(path):
                Assets.delete_asset(path)
            copy = Assets.duplicate_asset(job.place(f"Mesh/Person_{part}"), path)
            turned = unreal.new_object(type=unreal.DynamicMesh)
            unreal.GeometryScript_MeshDecomposition.copy_mesh_to_mesh(mesh, turned)
            unreal.GeometryScript_MeshEdits.set_all_mesh_vertex_positions(turned, read(f"posed_{view}_{part.lower()}"))
            unreal.GeometryScript_Normals.set_mesh_per_vertex_normals(turned, read(f"posed_{view}_{part.lower()}_normals"))
            unreal.GeometryScript_Normals.compute_tangents(turned, unreal.GeometryScriptTangentsOptions())
            if part == "Body":                                    # a shoulder makes the outline of a side photo: with Epic's few triangles it would have corners
                unreal.GeometryScript_MeshSubdivide.apply_pn_tessellation(turned, unreal.GeometryScriptPNTessellateOptions(), 1)
            how, where = unreal.GeometryScriptCopyMeshToAssetOptions(), unreal.GeometryScriptMeshWriteLOD()
            how.enable_recompute_normals = how.enable_recompute_tangents = how.replace_materials = False
            got = unreal.GeometryScript_AssetUtils.copy_mesh_to_skeletal_mesh(turned, copy, how, where)
            job.say(part, view, got[-1] if isinstance(got, tuple) else got)
            Assets.save_loaded_asset(copy)
    job.done()


if __name__ == "__main__":
    main()
