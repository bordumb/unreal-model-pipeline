"""Repair circumdiameters in fitted cm. Verify the exact glTF tube walls against every pose in body cm."""
import ctypes as C
from contextlib import ExitStack

import numpy as np

from likeness import native
from likeness.hair import solid, strands


def available():
    if not native.ENABLED:
        return False
    api = native.library()
    found = [hasattr(api, name) for name in ("pc_build", "pc_free", "pc_repair", "pc_inspect", "pc_error")]
    if any(found) and not all(found):
        raise RuntimeError("incomplete packed clearance library")
    return all(found)


def interface():
    api = native.library()
    integer, ptr = C.c_int32, C.c_void_p
    api.pc_build.argtypes = [integer, ptr, ptr, ptr]
    api.pc_build.restype = ptr
    api.pc_free.argtypes = [ptr]
    api.pc_free.restype = None
    api.pc_error.argtypes = []
    api.pc_error.restype = C.c_char_p
    api.pc_repair.argtypes = [ptr, integer, integer, ptr, ptr, ptr, integer]
    api.pc_repair.restype = integer
    api.pc_inspect.argtypes = [ptr, integer, ptr, integer, ptr, integer, ptr, ptr]
    api.pc_inspect.restype = integer
    return api


def moving(points, held, limit):
    """A strand moving less than the limit in every view is drawn at its rest position everywhere."""
    moves = np.zeros(len(points), bool)
    for pose in held.values():
        moves |= np.linalg.norm(pose - points, axis=-1).max(1) > limit
    return moves


class Repair:
    """One fitted and one body-space obstacle index per pose, shared by all the bundles of this head."""

    def __init__(self, solids, stand, in_views, moved):
        if "" not in solids:
            raise ValueError("missing neutral hair obstacles")
        self.solids, self.stand, self.in_views, self.moved = solids, stand, in_views, moved
        self.api = interface()
        self.indices, self.world = {}, {}
        self.stack = ExitStack()

    def __enter__(self):
        try:
            for name, mesh in self.solids.items():
                t = np.ascontiguousarray(mesh.t, float)
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                outward = np.sign((n * mesh.out).sum(1)).astype(np.int32)
                scalp = np.ascontiguousarray(mesh.scalp, np.uint8)
                if t.shape != (len(t), 3, 3) or scalp.shape != (len(t),) or not len(t) or len(t) >= 2**31:
                    raise ValueError("invalid hair obstacle arrays")
                for indices, triangles in ((self.indices, t), (self.world, self.stand.there(t))):
                    triangles = np.ascontiguousarray(triangles, float)
                    handle = self.api.pc_build(len(t), native.ptr(triangles), native.ptr(outward), native.ptr(scalp))
                    if not handle:
                        raise RuntimeError(self.api.pc_error().decode())
                    self.stack.callback(self.api.pc_free, handle)
                    indices[name] = handle
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.indices.clear()
        self.world.clear()
        self.stack.close()

    def positions(self, points):
        held = self.in_views(points)
        if set(held) != self.solids.keys() - {""} or any(p.shape != points.shape for p in held.values()):
            raise ValueError("missing or mismatched hair poses")
        moves = moving(points, held, self.moved)
        return {"": points, **{v: np.where(moves[:, None, None], p, points) for v, p in held.items()}}

    def inspect(self, packed, group, views):
        """Indexed triangle strips may span bundles with different numbers of rings per strand."""
        xyz, indices = packed[0], packed[-1]
        lengths = np.concatenate([np.full(len(p), p.shape[1], np.uint32) for p, *_ in group])
        starts = np.empty(len(lengths) + 1, np.uint32)
        starts[0] = 0
        np.cumsum(lengths, out=starts[1:])
        return self.audit(xyz, indices, starts, views)

    def audit(self, xyz, indices, starts, views):
        if (not views or starts.ndim != 1 or len(starts) < 2 or starts.dtype != np.uint32
                or not starts.flags.c_contiguous or xyz.shape != (3 * int(starts[-1]), 3) or xyz.dtype != np.float32
                or indices.ndim != 1 or indices.size % 3 or indices.dtype != np.uint32
                or not xyz.flags.c_contiguous or not indices.flags.c_contiguous):
            raise ValueError("invalid packed hair buffers")
        failed = np.zeros(len(starts) - 1, bool)
        for name in views:
            flags = np.full(len(starts) - 1, 255, np.uint8)
            if self.api.pc_inspect(self.world[name], len(xyz), native.ptr(xyz), len(indices) // 3, native.ptr(indices),
                                   len(flags), native.ptr(starts), native.ptr(flags)):
                raise RuntimeError(self.api.pc_error().decode())
            if (flags > 15).any():
                raise RuntimeError("missing packed clearance result")
            failed |= (flags & 7) != 0                  # only an explicitly allowed outward scalp root may touch
        return failed

    def repair(self, bundle):
        """Keep roots fixed. Re-evaluate all poses after each displacement of a neutral strand."""
        points, width, colour = bundle
        points = np.array(points, dtype=float, order="C", copy=True)
        width = np.broadcast_to(width, len(points))
        if points.ndim != 3 or points.shape[2] != 3 or points.shape[1] < 2 or len(colour) != len(points):
            raise ValueError("invalid hair bundle")
        keep = np.ones(len(points), bool)
        active = np.arange(len(points))
        for turn in range(3):
            changed = np.zeros(len(points), bool)
            for name in self.indices:
                rows = active[keep[active]]
                if not len(rows):
                    break
                before = self.positions(points[rows])[name] if name else points[rows]
                after, diameters = before.copy(order="C"), np.ascontiguousarray(width[rows], float)
                flags = np.full(len(rows), 255, np.uint8)
                if self.api.pc_repair(self.indices[name], len(rows), points.shape[1], native.ptr(after),
                                      native.ptr(diameters), native.ptr(flags), 8):
                    raise RuntimeError(self.api.pc_error().decode())
                if (flags > 4).any() or not np.array_equal(after[:, 0], before[:, 0]):
                    raise RuntimeError("invalid repair status or moved hair root")
                moved = flags == 1
                points[rows[moved]] += after[moved] - before[moved]
                changed[rows[moved]] = True
                keep[rows[flags > 1]] = False
                # A long strand can turn into the head well beyond a valid root.
                # Preserve the safe length, then run the full repair on the shortened strand.
                unresolved = flags == 4
                if turn == 0 and unresolved.any():
                    first = self.solids[name].meets(before[unresolved])
                    shorten = (first >= 2) & (first < points.shape[1])
                    trim = rows[unresolved][shorten]
                    points[trim] = solid.cut(points[trim], first[shorten] - solid.SHY)
                    keep[trim] = changed[trim] = True
            active = np.flatnonzero(changed & keep)
            if not len(active):
                break
        # The last pose may have moved a strand against another pose. Drop only those
        # which fail on the final geometry. Recheck the exact split buffers before writing.
        rows = np.flatnonzero(keep)
        if len(rows):
            for name, pose in self.positions(points[rows]).items():
                group = [(pose, width[rows], colour[rows])]
                keep[rows[self.inspect(strands.buffers(group, self.stand.there), group, (name,))]] = False
        return points[keep], width[keep], colour[keep]

    def write(self, path, bundles, views):
        """Verify each exported primitive in memory before any bytes are written."""
        def groups():
            for group in strands.pieces(bundles):
                packed = strands.buffers(group, self.stand.there)
                bad = self.inspect(packed, group, views)
                if bad.any():
                    raise SystemExit(f"{path.name}: {bad.sum()} packed strands failed clearance")
                yield packed

        return strands.write_meshes(path, groups())


def verify(home, views):
    """Recheck saved meshes for delivery, even if produced by an earlier or reference exporter."""
    import subprocess
    from likeness.hair import facial

    binary = native.BUILD / "wearer_check"
    if not available() or not binary.is_file():
        raise RuntimeError("Rebuild the native width check (wearer_check) before delivering the groom")
    subprocess.run([binary.resolve(), home.resolve(), "preset" if facial.preset(home) else "groom",
                    "beard" if facial.enabled(home) else "bare", *views], cwd=native.ROOT, check=True)
