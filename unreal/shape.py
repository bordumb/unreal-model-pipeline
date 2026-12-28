"""Gives the MetaHuman the solved head, and measures what it then really has. Should Epic's rig give way, TIMES=3 asks for the rest again. Started by src/likeness/shape/wear.py.

Reads shape/wanted.bin; writes shape/worn.bin, the head the character then really has.
"""
import array, math

import unreal

import job, metahuman
from job import say

E, L = unreal.GeometryScript_MeshEdits, unreal.GeometryScript_List
SKIN = 24049                                   # so many points of the head are skin; they come first


def wanted(who, points):
    """The head as a plain mesh: only the skin, its points where they are asked for."""
    mesh = metahuman.exported(who)
    kinds = [unreal.GeometryScript_Materials.get_triangle_material_id(mesh, i)[0] for i in range(mesh.get_triangle_count())]
    for i in range(SKIN):
        E.set_vertex_position(mesh, i, unreal.Vector(*points[3 * i:3 * i + 3]), defer_change_notifications=True)
    E.delete_triangles_from_mesh(mesh, L.convert_array_to_index_list([i for i, k in enumerate(kinds) if k], unreal.GeometryScriptIndexType.TRIANGLE), defer_change_notifications=False)
    unreal.GeometryScript_MeshRepair.compact_mesh(mesh)
    path = job.place("Wanted")
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.EditorAssetLibrary.delete_asset(path)
    how = unreal.GeometryScriptCreateNewStaticMeshAssetOptions()
    how.enable_recompute_normals, how.enable_recompute_tangents = True, False
    made = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh(mesh, path, how)
    return made[0] if isinstance(made, tuple) else made


def take(who, points):
    ask, m = unreal.ImportFromTemplateParams(), metahuman.maker()
    ask.match_vertices_by_u_vs, ask.use_eye_meshes, ask.use_teeth_mesh, ask.isolate_head_from_body = True, False, False, True
    ask.alignment_options = unreal.MetaHumanAlignmentOptions.NONE
    got = m.import_from_template(who, wanted(who, points), None, None, None, ask)
    if got != unreal.ImportErrorCode.SUCCESS:
        raise RuntimeError(f"the MetaHuman does not take the head: {got}")
    m.commit_face_state(character=who)


def main():
    goal, who = metahuman.read(job.home("shape/wanted.bin")), metahuman.character()
    face = [i for i, inside in enumerate(job.home("shape/face.bin").read_bytes()) if inside]
    asked = goal[:3 * SKIN]
    for turn in range(int(job.word("TIMES", "1"))):
        take(who, asked)
        now = metahuman.points(metahuman.exported(who))
        off = [math.dist(goal[3 * i:3 * i + 3], now[3 * i:3 * i + 3]) * 10 for i in range(SKIN)]
        front = sorted(off[i] for i in face)
        say(f"turn {turn + 1}: whole head {sum(off) / len(off):.2f} mm off, the face {sum(front) / len(front):.2f}, 95 of 100 places within {front[len(front) * 19 // 20]:.2f}, worst {front[-1]:.2f}")
        asked = array.array("f", (a + 0.8 * (g - n) for a, g, n in zip(asked, goal, now)))
    job.home("shape/worn.bin").write_bytes(now.tobytes())
    unreal.EditorAssetLibrary.save_loaded_asset(who, only_if_is_dirty=False)
    job.done()


if __name__ == "__main__":
    main()
