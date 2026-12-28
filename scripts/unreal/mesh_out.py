"""Export an Unreal SkeletalMesh or StaticMesh to .obj via Geometry Scripting."""
import unreal

Q = unreal.GeometryScript_MeshQueries
A = unreal.GeometryScript_AssetUtils
M = unreal.GeometryScript_Materials
L = unreal.GeometryScript_List


def named(lib, name):
    return getattr(lib, next(n for n in dir(lib) if n.replace("_", "") == name))


def pick(got, kind):
    for x in (got if isinstance(got, tuple) else (got,)):
        if isinstance(x, kind):
            return x


def rows(got):
    return got if not isinstance(got, tuple) else next(x for x in got if hasattr(x, "__len__"))


def write(asset, path, lod=0, kind=None):
    mesh = unreal.new_object(type=unreal.DynamicMesh)
    how = unreal.GeometryScriptCopyMeshFromAssetOptions()
    at = unreal.GeometryScriptMeshReadLOD()
    at.lod_type = kind or unreal.GeometryScriptLODType.RENDER_DATA
    at.lod_index = lod
    if isinstance(asset, unreal.SkeletalMesh):
        got = A.copy_mesh_from_skeletal_mesh(asset, mesh, how, at)
    else:
        got = named(A, "copymeshfromstaticmeshv2")(asset, mesh, how, at, True)
    P = rows(L.convert_vector_list_to_array(pick(Q.get_all_vertex_positions(mesh, False), unreal.GeometryScriptVectorList)))
    T = rows(L.convert_triangle_list_to_array(pick(Q.get_all_triangle_indices(mesh, False), unreal.GeometryScriptTriangleList)))
    S = rows(L.convert_index_list_to_array(pick(named(M, "getalltrianglematerialids")(mesh), unreal.GeometryScriptIndexList)))
    if not len(P):
        return f"empty {got}"
    corner = named(Q, "gettriangleuvs")
    with open(path, "w") as f:
        f.write("".join(f"v {p.x:.5f} {p.y:.5f} {p.z:.5f}\n" for p in P))
        last = None
        n = 0
        body = []
        for i, t in enumerate(T):
            if t.x < 0:
                continue
            uv = [x for x in corner(mesh, 0, i) if isinstance(x, unreal.Vector2D)]
            f.write("".join(f"vt {u.x:.6f} {1 - u.y:.6f}\n" for u in uv))
            s = S[i] if i < len(S) else 0
            if s != last:
                body.append(f"usemtl part_{s}\n")
                last = s
            body.append(f"f {t.x+1}/{n+1} {t.y+1}/{n+2} {t.z+1}/{n+3}\n")
            n += 3
        f.write("".join(body))
    return f"{len(P)} points {len(T)} triangles {len(set(S))} parts"
