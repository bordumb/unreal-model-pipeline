"""Check the triangular surfaces of packed strands against solid objects in the same centimetre frame."""
import ctypes as C

import numpy as np
from scipy.spatial import cKDTree

from likeness import native


def overlaps(a, b):
    """Paired triangles intersect unless an axis separates their projections."""
    def separated(axis):
        lo = np.einsum("ijk,ik->ij", a, axis)
        hi = np.einsum("ijk,ik->ij", b, axis)
        return (lo.max(1) < hi.min(1)) | (hi.max(1) < lo.min(1))

    e, f = (np.roll(x, -1, axis=1) - x for x in (a, b))
    n, m = (np.cross(x[:, 0], x[:, 1]) for x in (e, f))
    apart = separated(n) | separated(m)
    for i in range(3):
        # The in-plane axes also cover triangles lying in one plane.
        apart |= separated(np.cross(n, e[:, i])) | separated(np.cross(m, f[:, i]))
        for j in range(3):
            apart |= separated(np.cross(e[:, i], f[:, j]))
    return ~apart


def touches(vertices, faces, obstacles):
    """Offline reference. Reject distant triangles by sphere and box before testing edges."""
    low, high = obstacles.min(1), obstacles.max(1)
    near = ((low <= vertices.max(0)) & (high >= vertices.min(0))).all(1)
    if not near.any():
        return False
    obstacles, low, high = obstacles[near], low[near], high[near]
    middle = obstacles.mean(1)
    tree = cKDTree(middle)
    size = np.linalg.norm(obstacles - middle[:, None], axis=-1).max()
    centres = vertices.reshape(-1, 3, 3).mean(1)
    batch = 6 * 512
    for start in range(0, len(faces), batch):
        sides = faces[start:start + batch]
        # Six faces connect each pair of rings. Also test their centreline as a
        # zero-width triangle, since a small obstacle may fit between the sides.
        rings = sides[::6, 2] // 3
        segments = centres[rings[:, None] + [0, 1, 0]]
        tri = np.concatenate((vertices[sides], segments))
        mid = tri.mean(1)
        radius = np.linalg.norm(tri - mid[:, None], axis=-1).max(1)
        found = tree.query_ball_point(mid, size + radius + 1e-9)
        counts = np.fromiter(map(len, found), int, len(tri))
        if counts.sum():
            i, j = np.repeat(np.arange(len(tri)), counts), np.concatenate([a for a in found if a])
            take = ((tri.min(1)[i] <= high[j]) & (tri.max(1)[i] >= low[j])).all(1)
            if take.any() and overlaps(tri[i[take]], obstacles[j[take]]).any():
                return True
    return False


class StrandContact(SystemExit):
    """Actual packed contact, distinct from unreadable or invalid geometry."""


def check(vertices, faces, obstacles, what):
    """Stop before writing if even one side of a tube meets a triangle. All units are cm."""
    v, f, t = np.asarray(vertices), np.asarray(faces), np.asarray(obstacles)
    if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or t.shape[1:] != (3, 3)
            or not len(v) or not len(f) or len(v) % 3 or len(f) % 6 or not np.issubdtype(f.dtype, np.integer)
            or f.min() < 0 or f.max() >= len(v) or f[::6, 2].max() >= len(v) - 3
            or max(len(v), len(f), len(t)) >= 2**31):
        raise ValueError("invalid strand mesh or obstacle triangles")
    v, f, t = np.ascontiguousarray(v, float), np.ascontiguousarray(f, np.uint32), np.ascontiguousarray(t, float)
    if not np.isfinite(v).all() or not np.isfinite(t).all():
        raise ValueError("non-finite strand mesh or obstacle triangles")
    if not len(t):
        return
    if native.ENABLED and hasattr(native.library(), "ll_packed_clearance"):
        test = native.library().ll_packed_clearance
        test.argtypes = [C.c_int, C.c_void_p] * 3 + [C.POINTER(C.c_int)]
        hit = C.c_int()
        xyz = np.ascontiguousarray(v[:, (0, 2, 1)] * .01, np.float32)
        native.check(test(len(xyz), native.ptr(xyz), len(f), native.ptr(f), len(t), native.ptr(t), C.byref(hit)))
        bad = hit.value
    else:
        bad = touches(v, f, t)
    if bad:
        raise StrandContact(f"{what}: a packed strand intersects a solid triangle")


def meshes(path, near=None, *, extras=None):
    """Read the exact packed triangle positions from the pipeline's own GLBs, in Unreal cm."""
    import json
    import struct
    with open(path, "rb") as f:
        magic, version, size, length, kind = struct.unpack("<5I", f.read(20))
        if (magic, version, size, kind) != (0x46546C67, 2, path.stat().st_size, 0x4E4F534A):
            raise ValueError(f"Invalid GLB {path}")
        page = json.loads(f.read(length))
        if extras is not None:
            extras.update(page.get("extras", {}))
        start = f.tell() + 8

        def read(index, dtype, width):
            a = page["accessors"][index]
            view = page["bufferViews"][a["bufferView"]]
            f.seek(start + view["byteOffset"])
            return np.fromfile(f, dtype, a["count"] * width).reshape(a["count"], width)

        if not page["meshes"]:
            raise ValueError(f"missing packed meshes in {path}")
        for mesh in page["meshes"]:
            primitive, = mesh["primitives"]
            if near is not None:
                pos = page["accessors"][primitive["attributes"]["POSITION"]]
                # The writer computes bounds from the final float32 vertices. Use
                # float64 for this change of axes so touching faces survive.
                box = np.array([pos["min"], pos["max"]], float)[:, [0, 2, 1]] * 100
                if not np.isfinite(box).all() or (box[0] > box[1]).any():
                    raise ValueError(f"invalid packed bounds in {path}")
                if not near(*box):
                    continue
            points = read(primitive["attributes"]["POSITION"], "<f4", 3)
            faces = read(primitive["indices"], "<u4", 1).reshape(-1, 3)
            yield np.ascontiguousarray(points[:, [0, 2, 1]].astype(float) * 100), faces


def check_scene(paths, objects):
    """Packed pipeline strands vs arbitrary named, outward world-space triangles in cm.

    Skip entire glTF primitives by their writer-computed bounds. Near objects
    get an independent BVH test, without any root or material exemptions.
    """
    bounds = {}
    for name, triangles in objects.items():
        t = np.asarray(triangles)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(t).all():
            raise ValueError(f"invalid obstacle {name}")
        bounds[name] = t.min((0, 1)), t.max((0, 1))

    matches = []
    def near(low, high):
        matches[:] = [key for key, (a, b) in bounds.items() if (a <= high).all() and (b >= low).all()]
        return bool(matches)

    for path in paths:
        for vertices, indices in meshes(path, near):
            for name in matches:
                check(vertices, indices, objects[name], f"{path.stem} against {name}")
