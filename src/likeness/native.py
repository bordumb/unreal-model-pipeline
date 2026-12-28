"""Select one local C++ build, or set LIKENESS_BACKEND=python for the reference path."""

import ctypes as C
from contextlib import contextmanager
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import weakref
import threading
import itertools

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = {"darwin": "liblikeness.dylib", "win32": "likeness.dll"}.get(
    sys.platform, "liblikeness.so"
)


def _has_metal(folder):
    return (
        sys.platform == "darwin"
        and (folder / LIBRARY).is_file()
        and (folder / "kernels.metallib").is_file()
    )


def _build(requested):
    if "LIKENESS_BUILD" in os.environ:
        return Path(os.environ["LIKENESS_BUILD"])
    current = ROOT / "out/cpp"
    # Never take kernels from a different build. CPU and CUDA do not use Metal.
    if _has_metal(current) or (
        requested in ("cpu", "cuda") and (current / LIBRARY).is_file()
    ):
        return current
    return ROOT / "out/native"


BUILD = _build(os.environ.get("LIKENESS_BACKEND"))
BACKEND = os.environ.get("LIKENESS_BACKEND") or ("metal" if _has_metal(BUILD) else "")
BACKEND = "" if BACKEND == "python" else BACKEND
ENABLED = BACKEND in ("cpu", "metal", "cuda")
ANALYTIC = os.environ.get("LIKENESS_ANALYTIC") == "1"
if BACKEND and not ENABLED:
    raise ValueError("LIKENESS_BACKEND must be python, cpu, metal or cuda")
DEVICE = {"cpu": 0, "metal": 1, "cuda": 2}.get(BACKEND, 0)
METALLIB = os.fsencode(BUILD / "kernels.metallib")
P, Int = C.c_void_p, C.c_int


class Timing(C.Structure):
    _fields_ = [
        (key, C.c_int64)
        for key in ("elapsed_ns", "gpu_ns", "upload_bytes", "download_bytes")
    ]


class Job(C.Structure):
    _fields_ = [(key, Int) for key in ("op", "n", "w", "h", "channels", "radius")] + [
        ("path", C.c_char_p),
        ("src", P * 4),
        ("bytes", C.c_size_t * 4),
        ("result", P),
        ("output", C.c_size_t),
    ]


@functools.lru_cache(1)
def library():
    api = C.CDLL(str(BUILD / LIBRARY))
    api.ll_scalp.argtypes = [Int, P, P]
    api.ll_drop_scalp.argtypes = [P]
    api.ll_drop_scalp.restype = None
    api.ll_carry.argtypes = [P, Int, Int, Int, P, P, P, P]
    api.ll_pose.argtypes = [Int] * 7 + [P] * 4 + [C.c_double] * 3 + [P]
    api.ll_strands.argtypes = [Int] * 4 + [P] * 9
    if hasattr(api, "ll_grain_depth"):
        api.ll_grain_depth.argtypes = [Int] * 3 + [P] * 3
    api.ll_circles.argtypes = [
        Int,
        C.c_char_p,
        Int,
        Int,
        P,
        P,
        P,
        C.c_double,
        C.c_double,
        C.c_double,
        C.c_double,
        P,
        P,
    ]
    api.ll_fold.argtypes = [Int, Int, P, P]
    api.ll_lamps.argtypes = [Int, Int, P, P, P, Int, Int, C.c_double, P, P, P]
    api.ll_srgb.argtypes = [Int, Int, P, P]
    api.ll_clear.argtypes = [Int, Int, Int, P, P, P, P, C.c_double, P]
    api.ll_visibility.argtypes = [Int, Int, Int, Int, Int, Int, P, P, P, P, P]
    api.ll_atlas.argtypes = [
        Int,
        C.c_char_p,
        Int,
        Int,
        Int,
        P,
        C.c_double,
        P,
        P,
        Int,
        P,
        Int,
        C.c_double,
        C.c_float,
        P,
        P,
        P,
    ]
    api.ll_surface.argtypes = [Int, Int, Int, Int, P, P, P, P, P, P, P]
    api.ll_soft.argtypes = [
        Int,
        C.c_char_p,
        Int,
        Int,
        Int,
        Int,
        Int,
        P,
        P,
        Int,
        P,
        P,
        P,
    ]
    api.ll_fit.argtypes = [Int, Int, P, P, P, P, Int, Int, Int, C.c_double, P, P, P]
    api.ll_camera.argtypes = [Int, P, P, P, C.c_double, C.c_double, P]
    api.ll_error.restype = C.c_char_p
    api.ll_raster.argtypes = [Int, C.c_char_p, Int, Int, Int, Int, P, P, P, P, P, P, P]
    api.ll_dispatch.argtypes = [Int, P, P]
    if sys.platform == "darwin":
        api.ll_cached.argtypes = [P, C.c_char_p, Int, Int, P, P, P]
        api.ll_factor.argtypes = [Int, P, P, P, P]
        api.ll_release.argtypes = [P]
        api.ll_release.restype = None
        api.ll_solve.argtypes = [P, Int, P, P]
    return api


_order = itertools.count(1)
_trace_lock = threading.Lock()


def trace_clock_ns():
    """Match libc++ steady_clock on Darwin, including time spent asleep."""
    if sys.platform == "darwin":
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return time.monotonic_ns()


def record(operation, start, timing=None, **extra):
    folder = os.environ.get("LIKENESS_TRACE")
    if folder:
        row = dict(
            version=1,
            run_id=os.environ.get("LIKENESS_RUN_ID"),
            parent_id=os.environ.get("LIKENESS_STEP"),
            thread=threading.get_native_id(),
            attempt=1,
            operation=operation,
            stage=os.environ.get("LIKENESS_STEP", "standalone"),
            backend=BACKEND or "reference",
            pid=os.getpid(),
            start_ns=start,
            end_ns=trace_clock_ns(),
            **extra,
        )
        if timing is not None:
            row.update({k: getattr(timing, k) for k, _ in Timing._fields_})
        row.setdefault("status", "ok")
        with _trace_lock:
            row["seq"] = next(_order)
            row["span_id"] = f"{os.getpid()}-{row['seq']}"
            with (Path(folder) / f"ops-{os.getpid()}.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")


@contextmanager
def span(operation, **fields):
    start = trace_clock_ns()
    try:
        yield
    except BaseException as exc:
        record(operation, start, status="failed", error=type(exc).__name__, **fields)
        raise
    else:
        record(operation, start, status="ok", **fields)


def check(status):
    if status:
        raise RuntimeError(library().ll_error().decode())


def ptr(a):
    return a.ctypes.data if a is not None else None


def dispatch(op, n, w, h, channels, radius, arrays, shape):
    start = trace_clock_ns()
    args = [np.ascontiguousarray(a, np.float32) for a in arrays]
    out, timing = np.empty(shape, np.float32), Timing()
    job = Job(
        op,
        n,
        w,
        h,
        channels,
        radius,
        METALLIB,
        (P * 4)(*map(ptr, args)),
        (C.c_size_t * 4)(*[a.nbytes for a in args]),
        ptr(out),
        out.nbytes,
    )
    check(library().ll_dispatch(DEVICE, C.byref(job), C.byref(timing)))
    record(
        (
            "raster",
            "skinning",
            "shade",
            "blur_x",
            "blur_y",
            "ratio",
            "apply",
            "move",
            "sample",
            "lighting",
            "search",
            "gaussian",
            "iris",
            "hair.flow",
        )[op],
        start,
        timing,
    )
    return out


def raster(xy, z, size, mode="full"):
    start = trace_clock_ns()
    w, h = map(int, size)
    if (
        xy.shape != (len(xy), 3, 2)
        or z.shape != xy.shape[:2]
        or mode not in ("full", "mask", "depth")
    ):
        raise ValueError("invalid raster inputs")
    xy32 = xy.dtype == np.float32
    z = np.ascontiguousarray(z, np.float64)
    # Reproduce the original span ordering for ties, including overlapping UVs.
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    lo, hi = (
        np.floor(np.minimum(np.minimum(a, b), c)),
        np.ceil(np.maximum(np.maximum(a, b), c)),
    )
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    ok = (
        (hi[:, 0] >= 0)
        & (lo[:, 0] < w)
        & (hi[:, 1] >= 0)
        & (lo[:, 1] < h)
        & (np.abs(area) > 1e-9)
        & (z.min(1) > 1)
    )
    span = np.max(hi - lo + 1, 1).astype(np.int64)
    good = np.flatnonzero(ok)
    order = np.concatenate((good[np.argsort(span[good])], np.flatnonzero(~ok))).astype(
        np.int32
    )
    face = None if mode == "depth" else np.empty((h, w), np.int64)
    weights = np.empty((h, w, 3), np.float64) if mode == "full" else None
    depth = None if mode == "mask" else np.empty((h, w), np.float64)
    timing = Timing()
    xy = np.ascontiguousarray(xy, np.float64)
    check(
        library().ll_raster(
            DEVICE,
            METALLIB,
            len(xy),
            w,
            h,
            xy32,
            ptr(xy),
            ptr(z),
            ptr(order),
            ptr(face),
            ptr(weights),
            ptr(depth),
            C.byref(timing),
        )
    )
    record("raster." + mode, start, timing, triangles=len(xy), pixels=w * h)
    return face, weights, depth


class Factor:
    """Cholesky response columns for the two anchored elastic systems on macOS."""

    def __init__(self, matrix):
        import scipy.sparse as sp

        start = trace_clock_ns()
        m = sp.tril(matrix, format="csc")
        m.sum_duplicates()
        m.sort_indices()
        self.n = m.shape[0]
        self.arrays = (
            m.indptr.astype(np.int64),
            m.indices.astype(np.int32),
            m.data.astype(np.float64),
        )
        self.cache = None
        if os.environ.get("LIKENESS_CACHE"):
            folder = Path(os.environ["LIKENESS_CACHE"])
            folder.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(b"accelerate-cholesky-f32-v1")
            for array in self.arrays:
                digest.update(array)
            self.cache = os.fsencode(folder / (digest.hexdigest() + ".sqlite"))
        self.handle = P()
        check(library().ll_factor(self.n, *map(ptr, self.arrays), C.byref(self.handle)))
        weakref.finalize(self, library().ll_release, self.handle)
        record("cholesky.factor", start, placement="accelerate")

    def responses(self, ids):
        start = trace_clock_ns()
        ids = np.ascontiguousarray(ids, np.int32)
        out = np.empty((len(ids), self.n), np.float32)
        hits = Int()
        if self.cache:
            check(
                library().ll_cached(
                    self.handle,
                    self.cache,
                    self.n,
                    len(ids),
                    ptr(ids),
                    ptr(out),
                    C.byref(hits),
                )
            )
        else:
            check(library().ll_solve(self.handle, len(ids), ptr(ids), ptr(out)))
        if not np.isfinite(out).all():
            raise ArithmeticError("non-finite deformation response")
        record(
            "cholesky.solve",
            start,
            placement="accelerate",
            columns=len(ids),
            hits=hits.value,
            misses=len(ids) - hits.value,
        )
        return out.T


def gaussian(a, sigma):
    import cv2

    height, width = a.shape[:2]
    channels = a.shape[2] if a.ndim > 2 else 1
    length = round(sigma * 8 + 1) | 1
    kernel = cv2.getGaussianKernel(length, sigma, cv2.CV_32F)
    return dispatch(
        11, height * width, width, height, channels, length // 2, (a, kernel), a.shape
    )


def camera_jacobian(xyz, pivot, params, mid):
    columns = np.ascontiguousarray(params, np.float64)
    xyz = np.ascontiguousarray(xyz, np.float64)
    pivot = np.ascontiguousarray(pivot, np.float64)
    if columns.shape != (7,) or xyz.shape != (len(xyz), 3) or pivot.shape != (3,):
        raise ValueError("incorrect camera parameter layout")
    out = np.empty((len(xyz), 2, 7), np.float64)
    check(
        library().ll_camera(
            len(xyz), ptr(xyz), ptr(pivot), ptr(columns), *mid, ptr(out)
        )
    )
    return out


def profile_neck(rig, posed, xy, edge, px):
    """Run the native interior displacement guard before publishing posed vertices."""
    with span("pose.profile_neck"):
        rig, posed, xy, edge = (np.ascontiguousarray(a, dtype=np.float64) for a in (rig, posed, xy, edge))
        if (rig.shape != (len(rig), 3) or posed.shape != rig.shape or
                xy.shape != (len(rig), 2) or edge.shape != (len(edge), 2)):
            raise ValueError("invalid neck displacement buffers")
        smooth = library().ll_pose_neck
        smooth.argtypes = [Int, P, P, P, Int, P, C.c_double]
        check(smooth(len(rig), ptr(rig), ptr(posed), ptr(xy), len(edge), ptr(edge), px))
        return posed


def silhouette(cam, p, faces):
    from likeness.shape import clay

    if not ENABLED:
        return clay.raster(cam, p, faces)[0] >= 0
    xy, z = clay.seen(cam, p)
    return raster(xy[faces], z[faces], cam["size"], "mask")[0] >= 0


def depth(cam, p, faces):
    from likeness.shape import clay

    if not ENABLED:
        return clay.raster(cam, p, faces)[2]
    xy, z = clay.seen(cam, p)
    return raster(xy[faces], z[faces], cam["size"], "depth")[2]


@functools.lru_cache(4)
def _uv(size, shape, dtype, data):
    xy = np.frombuffer(data, dtype).reshape(shape)
    face, weights, _ = raster(xy, np.full(xy.shape[:2], 100.0), [size, size])
    face.flags.writeable = weights.flags.writeable = False
    return face, weights


def uv(xy, size):
    from likeness.shape import clay

    if not ENABLED:
        return clay.fill(xy, np.full(xy.shape[:2], 100.0), [size, size])[:2]
    start = trace_clock_ns()
    before = _uv.cache_info()
    result = _uv(size, xy.shape, xy.dtype, xy.tobytes())
    record("uv", start, cache="hit" if _uv.cache_info().hits > before.hits else "miss")
    return result


def skinned(points, indices, shares, rotations, shifts):
    if indices.shape != shares.shape or len(points) != len(indices):
        raise ValueError("mismatched skinning weights")
    if np.any((shares != 0) & ((indices < 0) | (indices >= len(rotations)))):
        raise ValueError("invalid bone index")
    matrix = np.concatenate((rotations, shifts[..., None]), axis=2)
    return dispatch(
        1,
        len(points),
        shares.shape[1],
        len(rotations),
        1,
        0,
        (points, indices, shares, matrix),
        points.shape,
    ).astype(points.dtype)


def correction(values, step, factor, limit, most):
    bounds = np.broadcast_to(limit, (len(values), 1))
    return dispatch(
        6,
        values.size,
        1,
        1,
        values.shape[1],
        0,
        (values, step, (factor, np.log(most)), bounds),
        values.shape,
    )


def ratio(photo, picture, least):
    return dispatch(
        5, photo.size, 1, 1, 1, 0, (photo, picture, (least, 0.2, 5)), photo.shape
    )


def sample(image, xy):
    h, w = image.shape[:2]
    dims = image.shape[2:] or (1,)
    if xy.shape != (len(xy), 2) or not np.isfinite(xy).all():
        raise ValueError("invalid sample coordinates")
    return dispatch(
        8, len(xy), w, h, dims[0], 0, (image, xy), (len(xy), *image.shape[2:])
    )


def light_groups(scenes, lamps):
    # All UV sheets of one pose have identical blockers. Build one shadow
    # map per direction regardless of how many surfaces sample it.
    groups = {}
    for i, scene in enumerate(scenes):
        groups.setdefault(id(scene.solid), []).append(i)
    out = [None] * len(scenes)
    lamps = tuple(lamps)
    for ids in groups.values():
        group = [scenes[i] for i in ids]
        exact = (
            hasattr(group[0], "near")
            and not hasattr(group[0], "far")
            and os.environ.get("LIKENESS_PRECISE_SHADOWS") == "1"
        )
        lit = lighting(group[0], lamps, group, exact)
        start = 0
        for i in ids:
            end = start + len(scenes[i].at)
            out[i] = lit[start:end]
            start = end
    return out


def lighting(scene, lamps, group=None, exact=False):
    """Panel samples and sky quadrature share GPU shadow maps within each batch."""
    from likeness.light.lamps import FINE, WIDE, STEP, MIDDLE, OFF
    from likeness.shape import clay

    width = 2 * int(FINE * WIDE)
    dtype = np.float64 if exact else np.float32
    points = np.ascontiguousarray(scene.p, dtype)
    faces = np.ascontiguousarray(scene.faces, dtype)
    spots = np.ascontiguousarray(
        np.concatenate([np.column_stack((s.at, s.n)) for s in group or [scene]]), dtype
    )
    if (
        points.shape != (len(points), 3)
        or faces.shape != (len(faces), 3)
        or spots.shape != (len(spots), 6)
    ):
        raise ValueError("malformed shadow batch")
    lamps = list(lamps)
    result = np.zeros((len(spots), len(lamps) + 1))

    def sample_row(eye, vector, panel, power, col):
        x, y, z = eye - MIDDLE
        far = np.linalg.norm(eye - MIDDLE)
        cam = clay.orbit(
            np.degrees(np.arctan2(x, y)),
            MIDDLE,
            far,
            FINE * far,
            [width, width],
            pitch=-np.degrees(np.arcsin(np.clip(z / far, -0.999, 0.999))),
        )
        return [
            *cam["at"],
            *clay.axes(cam).ravel(),
            cam["zoom"],
            width / 2 - 0.5,
            OFF,
            0.04,
            *vector,
            float(panel),
            power,
            col,
        ]

    def batch(rows, base, cols):
        if exact:
            start = trace_clock_ns()
            table = np.ascontiguousarray(rows, np.float64).reshape(len(rows), 22)
            chunk = np.empty((len(spots), cols), np.float64)
            check(
                library().ll_visibility(
                    len(points),
                    len(faces),
                    len(spots),
                    width,
                    len(rows),
                    cols,
                    ptr(points),
                    ptr(faces),
                    ptr(spots),
                    ptr(table),
                    ptr(chunk),
                )
            )
            record(
                "visibility",
                start,
                placement="cpu",
                precision="fp64",
                rays=len(rows) * len(spots),
            )
            result[:, base : base + cols] += chunk
            return
        result[:, base : base + cols] += dispatch(
            9,
            len(spots),
            len(faces),
            width,
            cols,
            len(rows),
            (points, faces, spots, rows),
            (len(spots), cols),
        )

    for base in range(0, len(lamps), 8):
        group = lamps[base : base + 8]
        rows = []
        for col, lamp in enumerate(group):
            at = np.array(lamp["at"], float)
            ahead = np.array(lamp["to"], float) - at
            ahead /= np.linalg.norm(ahead)
            side = (
                np.cross(ahead, [0, 0, 1])
                if abs(ahead[2]) < 0.99
                else np.array([1.0, 0, 0])
            )
            side /= np.linalg.norm(side)
            up = np.cross(side, ahead)
            nx, ny = [max(1, int(np.ceil(v / STEP))) for v in lamp["size"]]
            for i in range(nx):
                for j in range(ny):
                    eye = (
                        at
                        + side * lamp["size"][0] * ((i + 0.5) / nx - 0.5)
                        + up * lamp["size"][1] * ((j + 0.5) / ny - 0.5)
                    )
                    rows.append(
                        sample_row(eye, ahead, True, 1 / (nx * ny * np.pi), col)
                    )
                    if len(rows) == 32:
                        batch(rows, base, len(group))
                        rows = []
        if rows:
            batch(rows, base, len(group))
    k = np.arange(160) + 0.5
    down, turn = np.arccos(1 - 2 * k / 160), np.pi * (1 + 5**0.5) * k
    dirs = np.stack(
        [np.cos(turn) * np.sin(down), np.sin(turn) * np.sin(down), np.cos(down)], 1
    )
    for group in np.split(dirs, 5):
        batch(
            [sample_row(MIDDLE + v * 2000, v, False, 4 / 160, 0) for v in group],
            len(lamps),
            1,
        )
    return result


def surface(face, weights, faces, p, normals):
    start = trace_clock_ns()
    a, w, ids, xyz, norms = [
        np.ascontiguousarray(x, dtype)
        for x, dtype in (
            (face, np.int64),
            (weights, float),
            (faces, np.int32),
            (p, float),
            (normals, float),
        )
    ]
    if (
        xyz.shape != (len(p), 3)
        or norms.shape != xyz.shape
        or w.shape != (*a.shape, 3)
        or ids.shape != (len(faces), 3)
    ):
        raise ValueError("inconsistent surface arrays")
    at = np.empty((np.count_nonzero(a >= 0), 3))
    out = np.empty_like(at)
    check(
        library().ll_surface(
            a.size,
            len(at),
            len(p),
            len(ids),
            ptr(a),
            ptr(w),
            ptr(ids),
            ptr(xyz),
            ptr(norms),
            ptr(at),
            ptr(out),
        )
    )
    record("surface", start, placement="cpu", samples=len(at))
    return at, out


def soft(sheet, values, sigma, scale):
    import cv2

    start, timing = trace_clock_ns(), Timing()
    if not hasattr(sheet, "_native_indices"):
        sheet._native_indices = np.flatnonzero(sheet.hit).astype(np.int32)
    indices = sheet._native_indices
    if len(indices) != len(values) or values.ndim not in (1, 2):
        raise ValueError("mismatched sheet coverage")
    h, w = sheet.hit.shape
    source = np.ascontiguousarray(values, np.float32)
    out = np.empty_like(source)
    length = round(sigma * 8 + 1) | 1
    kernel = cv2.getGaussianKernel(length, sigma, cv2.CV_32F)
    check(
        library().ll_soft(
            DEVICE,
            METALLIB,
            w,
            h,
            1 if source.ndim == 1 else source.shape[1],
            scale,
            len(indices),
            ptr(indices),
            ptr(source),
            length // 2,
            ptr(kernel),
            ptr(out),
            C.byref(timing),
        )
    )
    record("soft", start, timing, scale=scale)
    return out


def harmonics(p, faces, at, normals, directions, fine):
    """Nine lighting coefficients for each visible point, batched by sky direction."""
    spots = np.column_stack((at, normals)).astype(np.float32)
    output = np.zeros((len(spots), 9), float)
    if not len(spots):
        return output
    for start in range(0, len(directions), 24):
        chunk = directions[start : start + 24]
        up = np.tile([0.0, 0.0, 1.0], (len(chunk), 1))
        up[np.abs(chunk[:, 2]) >= 0.9] = [1.0, 0.0, 0.0]
        a = np.cross(chunk, up)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(chunk, a)
        axes = np.stack((a, b, -chunk), 1)
        projection = p @ axes[:, :2].reshape(-1, 3).T
        low = projection.min(0) - 0.2
        width = int(((projection.max(0) - low) * fine + 4).max())
        rows = np.column_stack(
            (
                low.reshape(-1, 2),
                np.full(len(chunk), -100.0),
                axes.reshape(-1, 9),
                np.tile([fine, 0, 0.06, 0.03], (len(chunk), 1)),
                chunk,
                np.tile([-1, 4 * np.pi / len(directions), 0], (len(chunk), 1)),
            )
        )
        output += dispatch(
            9,
            len(spots),
            len(faces),
            width,
            9,
            len(chunk),
            (p, faces, spots, rows),
            output.shape,
        )
    return output


def fit_region(
    here, mid, inner, close, behind, rim, near, tries, limits, fields, faint, edge, wall
):
    """Register a projected ear or nose, then refine a regularised 8 by 8 warp."""
    start = trace_clock_ns()
    h, w = here.shape[:2]
    counts = (int(inner.sum()), len(rim), int(close.sum()))
    if not min(counts):
        raise ValueError("region has no visible points")
    points = np.zeros((sum(counts), 5), np.float32)
    a, b = counts[:2]
    points[:a, :2] = here[inner] - mid
    points[a : a + b, :2] = rim + here[0, 0] - mid
    points[a : a + b, 3:] = near
    points[a + b :, :2] = here[close] - mid
    points[a + b :, 2] = behind[close]
    info = np.array(
        [
            *counts,
            faint,
            edge,
            wall,
            *mid,
            *(mid - here[0, 0]),
            7 / (w - 1),
            7 / (h - 1),
        ],
        np.float32,
    )
    limits = np.ascontiguousarray(limits, np.float64)
    if limits.shape != (6,):
        raise ValueError("expected six transform limits")

    def prepare(s):
        image, target = fields(s)
        if image.ndim != 3 or image.shape[2] != 6:
            raise ValueError("expected six sample channels")
        y = target[inner].astype(np.float64)
        points[:a, 2] = y - y.mean()
        return np.ascontiguousarray(image, np.float32)

    image = prepare(6.0)
    tx, ty, angle, sx, sy, shear = (tries * limits).T
    c, s = np.cos(angle), np.sin(angle)
    transforms = np.stack(
        (
            c * np.exp(sx),
            c * shear - s * np.exp(sy),
            tx + mid[0],
            s * np.exp(sx),
            s * shear + c * np.exp(sy),
            ty + mid[1],
        ),
        1,
    )
    blocks = (len(points) + 63) // 64
    costs = []
    for start_at in range(0, len(tries), 512):
        matrices = transforms[start_at : start_at + 512]
        sums = dispatch(
            10,
            len(matrices) * blocks,
            image.shape[1],
            image.shape[0],
            1,
            0,
            (image, points, matrices, info[:4]),
            (len(matrices), blocks, 5),
        ).sum(1, dtype=float)
        total, sq, dot, edges, walls = sums.T
        shade = 1 - dot / np.sqrt(
            np.maximum(0, sq - total**2 / a) * np.sum(points[:a, 2] ** 2) + 1e-12
        )
        costs.append(shade + edge * (1 - edges / b) + wall * walls / counts[2])
    ranking = np.concatenate(costs) + 0.03 * (tries**2).mean(1)
    params = np.zeros((12, 134), float)
    params[:, :6] = tries[np.argsort(ranking)[:12]]

    def optimise(params, scales, rounds):
        nonlocal image
        states = np.zeros((len(params), 2, 134), float)
        result = np.empty((len(params), 2), float)
        for i, (sigma, stiff) in enumerate(scales):
            if sigma != 6:
                image = prepare(sigma)
            check(
                library().ll_fit(
                    image.shape[1],
                    image.shape[0],
                    ptr(image),
                    ptr(points),
                    ptr(info),
                    ptr(limits),
                    len(params),
                    rounds,
                    i * rounds,
                    stiff,
                    ptr(params),
                    ptr(states),
                    ptr(result),
                )
            )
        if not np.isfinite(params).all() or not np.isfinite(result).all():
            raise ArithmeticError("invalid local fit")
        return result

    best = optimise(params, [(6, 0.0), (3, 0.0)], 80)[:, 0].argmin()
    refined = params[[best]]
    cost, shade = optimise(refined, [(3, 0.004), (2, 0.003), (1.2, 0.002)], 150)[0]
    record("feature_fit", start, points=len(points), hypotheses=len(tries))
    return (
        cost,
        1 - shade,
        refined[0, :6].astype(np.float32),
        refined[0, 6:].reshape(1, 2, 8, 8).astype(np.float32),
    )


def atlas(sheet, parts, bands=(), neat=0.0, least=0.0, usual=None):
    """Multiscale seam blending or extrapolation over the compact UV surface."""
    start, timing = trace_clock_ns(), Timing()
    if not hasattr(sheet, "_native_indices"):
        sheet._native_indices = np.flatnonzero(sheet.hit).astype(np.int32)
    indices = sheet._native_indices
    n = len(indices)
    h, w = sheet.hit.shape
    colour = np.ascontiguousarray([a for a, _ in parts], np.float32)
    trust = np.ascontiguousarray([t for _, t in parts], np.float32)
    widths = np.ascontiguousarray(bands, np.float64)
    if (
        colour.shape != (len(parts), n, 3)
        or trust.shape != (len(parts), n)
        or widths.ndim != 1
    ):
        raise ValueError("invalid texture views")
    background = (
        None if usual is None else np.ascontiguousarray(usual, np.float32).reshape(3)
    )
    out = np.empty((n, 3), np.float32)
    check(
        library().ll_atlas(
            DEVICE,
            METALLIB,
            w,
            h,
            n,
            ptr(indices),
            sheet.near,
            ptr(colour),
            ptr(trust),
            len(parts),
            ptr(widths),
            len(widths),
            neat,
            least,
            ptr(background),
            ptr(out),
            C.byref(timing),
        )
    )
    record(
        "blend" if len(widths) else "spread", start, timing, samples=n, views=len(parts)
    )
    return out


def visible(xy, far, depth, samples, bias):
    start = trace_clock_ns()
    xy = np.ascontiguousarray(xy, float)
    far = np.ascontiguousarray(far, float)
    depth = np.ascontiguousarray(depth, np.float32)
    samples = np.ascontiguousarray(samples, np.float32)
    if xy.shape != (len(far), 2) or far.ndim != 1 or samples.shape != far.shape:
        raise ValueError("bad depth samples")
    h, w = depth.shape
    clear = np.empty(len(far), bool)
    check(
        library().ll_clear(
            len(far),
            w,
            h,
            ptr(xy),
            ptr(far),
            ptr(depth),
            ptr(samples),
            bias,
            ptr(clear),
        )
    )
    record("visibility.refine", start, placement="cpu", samples=len(far))
    return clear


def lamps(light, seen, trust, keep, rounds, hold):
    start = trace_clock_ns()
    light, seen, trust = [
        np.ascontiguousarray(v, np.float64) for v in (light, seen, trust)
    ]
    n, m = light.shape
    if seen.shape != (n,) or trust.shape != (n,):
        raise ValueError("inconsistent lamp observations")
    keep = min(keep, m)
    indices = np.empty(keep, np.int32)
    strength = np.empty(keep, np.float64)
    off = np.empty(n, np.float64)
    check(
        library().ll_lamps(
            n,
            m,
            ptr(light),
            ptr(seen),
            ptr(trust),
            keep,
            rounds,
            hold,
            ptr(indices),
            ptr(strength),
            ptr(off),
        )
    )
    record(
        "lamps.fit",
        start,
        placement="cpu",
        samples=n,
        lamps=m,
        retained=keep,
        rounds=rounds,
    )
    return indices, strength, off


def srgb(image, decode):
    start = trace_clock_ns()
    if image.shape[-1] != 3 or not image.size:
        raise ValueError("expected RGB triples")
    source = np.ascontiguousarray(image, np.uint8 if decode else np.float64)
    if not decode and not np.isfinite(source).all():
        raise ValueError("non-finite linear colour")
    out = np.empty(source.shape, np.float64 if decode else np.uint8)
    check(library().ll_srgb(source.size // 3, int(decode), ptr(source), ptr(out)))
    record(
        "colour.decode" if decode else "colour.encode",
        start,
        placement="cpu",
        pixels=source.size // 3,
    )
    return out


def circles(grey, at, radii, reach, masks, wide):
    start, timing = trace_clock_ns(), Timing()
    image = np.ascontiguousarray(grey, np.float32)
    h, w = image.shape
    masks = np.ascontiguousarray(masks, np.float32)
    at = np.ascontiguousarray(at, np.float64)
    if masks.shape != (2, h, w) or at.shape != (2, 2) or len(radii) != 2:
        raise ValueError("circle search requires two eyes")
    out = np.empty((2, 4), np.float64)
    check(
        library().ll_circles(
            DEVICE,
            METALLIB,
            w,
            h,
            ptr(image),
            ptr(masks),
            ptr(at),
            *radii,
            reach,
            wide,
            ptr(out),
            C.byref(timing),
        )
    )
    record("eyes.circles", start, timing, trials=2662)
    return [tuple(v) for v in out]


def fold(cost):
    start = trace_clock_ns()
    cost = np.ascontiguousarray(cost, np.float64)
    n, m = cost.shape
    out = np.empty(m, np.int32)
    check(library().ll_fold(n, m, ptr(cost), ptr(out)))
    record("eyes.fold", start, placement="cpu", samples=n * m)
    return out


def grain_depth(cam, shape, bundles):
    """Nearest visible fibre sample for the off-scalp grain map."""
    from likeness.shape import clay

    start = trace_clock_ns()
    h, w = shape
    camera = np.array([*cam["at"], *clay.axes(cam).ravel(), *cam["mid"], cam["zoom"]], float)
    if camera.shape != (15,) or min(h, w) < 1 or h * w > 2**31 - 1:
        raise ValueError("invalid grain camera")
    surface = np.full(shape, 1e5)
    count = 0
    for points, _, _ in bundles:
        samples = np.ascontiguousarray(points, float)
        if samples.ndim != 3 or samples.shape[2] != 3 or samples.size // 3 >= 2**31:
            raise ValueError("invalid grain samples")
        n = samples.size // 3
        if n:
            check(library().ll_grain_depth(n, w, h, ptr(samples), ptr(camera), ptr(surface)))
            count += n
    record("hair.grain", start, placement="cpu", samples=count)
    return surface


def strand_buffers(bundles, place):
    start = trace_clock_ns()
    bundles = list(bundles)
    count = sum(len(p) * p.shape[1] * 3 for p, _, _, _ in bundles)
    triangles = sum(len(p) * (p.shape[1] - 1) * 6 for p, _, _, _ in bundles)
    if not count or triangles <= 0:
        raise ValueError("empty hair mesh")
    arrays = [np.empty((count, c), "<f4") for c in (3, 3, 2, 4)]
    faces = np.empty(triangles * 3, "<u4")
    vertex = offset = 0
    scale = np.linalg.norm(place(np.array([[1.0, 0, 0]])) - place(np.zeros((1, 3))))
    for points, width, shade, glint in bundles:
        n, k, channels = points.shape
        if not n:
            continue
        if channels != 3 or k < 2:
            raise ValueError("invalid hair samples")
        positions = np.ascontiguousarray(place(points.reshape(-1, 3)), float)
        widths = np.ascontiguousarray(np.broadcast_to(width, n) * scale, float)
        colours = np.ascontiguousarray(shade, float)
        if positions.shape != (n * k, 3) or colours.shape not in ((n, 3), (n, k, 3)):
            raise ValueError("invalid strand coordinates or tint")
        seeds = np.ascontiguousarray(glint, float)
        if seeds.shape != (n,):
            raise ValueError("invalid strand glints")
        check(
            library().ll_strands(
                n,
                k,
                int(colours.ndim == 3),
                vertex,
                ptr(positions),
                ptr(widths),
                ptr(colours),
                ptr(seeds),
                *(ptr(x[vertex:]) for x in arrays),
                ptr(faces[offset:]),
            )
        )
        vertex += 3 * n * k
        offset += 18 * n * (k - 1)
    record("hair.pack", start, placement="cpu", vertices=count, triangles=triangles)
    return [*arrays, faces]


class PoseBatch:
    """Project all finite-difference trials through a fixed linear skin basis."""

    def __init__(self, person, faces, cam, stand, queries, names):
        from likeness.shape import clay

        start = trace_clock_ns()
        self.names = tuple(names)
        self.joints = np.array([person.body.joint(b) for b in names])
        self.cam = cam
        self.queries = np.ascontiguousarray(queries, np.int32)
        if self.queries.shape != (len(self.queries), 2):
            raise ValueError("invalid pose target")
        axes = clay.axes(cam)
        self.projection = stand.turn.T @ axes.T / stand.scale
        self.offset = (stand.start - cam["at"]) @ axes.T - stand.end @ self.projection

        def build(part):
            # Replace inherited transforms by the actual moving ancestor.
            ancestor = []
            for bone, parent in zip(part.names, part.parent):
                ancestor.append(
                    self.names.index(bone)
                    if bone in self.names
                    else self.names.index("spine_05")
                    if parent < 0
                    else ancestor[parent]
                )
            indices = np.asarray(ancestor)[part.which]
            weights = np.zeros((len(part.p), len(names)))
            np.add.at(weights, (np.arange(len(part.p))[:, None], indices), part.share)
            return (
                weights[:, :, None]
                * np.column_stack((part.p, np.ones(len(part.p))))[:, None, :]
            ).reshape(len(part.p), -1)

        head, body = build(person.head), build(person.body)
        gap = body[person.twin] - head[person.hem]
        for j in range(person.near.shape[1]):
            head += gap[person.near[:, j]] * person.much[:, j, None]
        used, remapped = np.unique(faces, return_inverse=True)
        self.tri = np.ascontiguousarray(remapped.reshape(-1, 3), np.int32)
        self.basis = np.ascontiguousarray(np.concatenate((head, body))[used])
        if not np.isfinite(self.basis).all():
            raise ValueError("invalid bind mesh")
        record("pose.bind", start, vertices=len(used), placement="cpu")

    def evaluate(self, poses):
        start = trace_clock_ns()
        mats = np.empty((len(poses), len(self.names), 4, 3))
        for i, turn in enumerate(poses):
            for j, bone in enumerate(self.names):
                rotation, target = turn[bone]
                mats[i, j, :3] = rotation.T
                mats[i, j, 3] = target - rotation @ self.joints[j]
        mats = mats @ self.projection
        mats[:, :, 3] += self.offset
        result = np.empty((len(poses), len(self.queries)))
        check(
            library().ll_pose(
                len(self.basis),
                len(self.tri),
                len(poses),
                len(self.queries),
                self.basis.shape[1],
                *self.cam["size"],
                ptr(self.basis),
                ptr(mats),
                ptr(self.tri),
                ptr(self.queries),
                self.cam["zoom"],
                *self.cam["mid"],
                ptr(result),
            )
        )
        record(
            "pose.project",
            start,
            placement="cpu",
            poses=len(poses),
            triangles=len(self.tri),
        )
        return result.astype(np.float32)


class Scalp:
    def __init__(self, points, held):
        start = trace_clock_ns()
        self.names = tuple(held)
        points = np.ascontiguousarray(points, float)
        self.n = len(points)
        if points.shape != (self.n, 3):
            raise ValueError("invalid scalp shape")
        self.delta = np.ascontiguousarray(
            [held[name][0] - points for name in self.names], float
        )
        if self.delta.shape != (len(held), self.n, 3):
            raise ValueError("mismatched poses")
        self.handle = P()
        check(library().ll_scalp(self.n, ptr(points), C.byref(self.handle)))
        self.release = weakref.finalize(self, library().ll_drop_scalp, self.handle)
        record("hair.index", start, placement="cpu", samples=self.n)

    def carry(self, points, weight):
        start = trace_clock_ns()
        points = np.ascontiguousarray(points, float)
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError("expected strand points")
        n = points.size // 3
        weights = (
            None if weight is None else np.ascontiguousarray(weight, float).reshape(n)
        )
        out = np.empty((len(self.names), *points.shape), float)
        if n:
            check(
                library().ll_carry(
                    self.handle,
                    self.n,
                    len(self.names),
                    n,
                    ptr(self.delta),
                    ptr(points),
                    ptr(weights),
                    ptr(out),
                )
            )
        record("hair.carry", start, placement="cpu", samples=n, views=len(out))
        return dict(zip(self.names, out))
