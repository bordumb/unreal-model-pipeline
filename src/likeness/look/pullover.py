"""Fit a plain crew neck to the upper torso for the default studio portraits."""
import ctypes as C
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from likeness import native
from likeness.hair import facial, strands
from likeness.hair.clearance import StrandContact, check_scene, meshes
from likeness.shape import clay, heads, wear


def shell(points, faces, shoulder, split=0):
    xyz = np.ascontiguousarray(points, np.float64)
    tri = np.ascontiguousarray(faces, np.int32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError("expected points and triangle indices")
    out = np.empty((len(tri) * 6, 7), np.float64)
    count = C.c_int()
    fit = native.library().ll_sewn_pullover
    fit.argtypes = [C.c_int, C.c_int, native.P, C.c_int, native.P, C.c_double, C.c_int, native.P, C.POINTER(C.c_int)]
    native.check(fit(split, len(xyz), native.ptr(xyz), len(tri), native.ptr(tri), shoulder,
                     len(out), native.ptr(out), C.byref(count)))
    return out[:count.value]


def _suffix(view):
    if view not in ("", "front", "side"):
        raise ValueError(f"unknown pullover pose: {view}")
    return f"_{view}" if view else ""


def fitted(home, view="", drop=0.):
    """Fit the actual head and shoulder pose in the canonical body frame."""
    folder = home / "shape"
    stand = wear.stand(folder)
    prefix = f"posed{_suffix(view)}_" if view else ""
    head = stand.back(wear.read(folder / f"{prefix}head.bin")) if view else np.load(folder / "worn.npy")
    body = stand.back(wear.read(folder / f"{prefix}body.bin"))
    if not np.isfinite(head).all() or not np.isfinite(body).all():
        raise ValueError("non-finite pullover pose")
    shoulder = body[:, 2].max()
    parts = []
    for xyz, shape in ((head, heads.Shape().only(heads.SKIN)), (body, heads.Shape("body"))):
        faces = shape.faces
        if clay.facing(xyz, faces) < 0:
            faces = faces[:, ::-1]
        parts.append(faces[xyz[faces, 2].max(1) > shoulder - 36] + (0 if xyz is head else len(head)))
    points = np.vstack((head, body))
    faces = np.vstack(parts)
    data = shell(points, faces, shoulder - drop, len(head))
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("empty or invalid garment")
    xyz = stand.there(data[:, :3])
    normal = data[:, 3:6] @ stand.turn
    uv = np.column_stack((data[:, 0], data[:, 6]))
    return xyz, normal, uv


def write(home, xyz, normal, uv, view=""):
    points = np.ascontiguousarray(xyz[:, [0, 2, 1]] / 100, "<f4")
    normals = np.ascontiguousarray(normal[:, [0, 2, 1]], "<f4")
    faces = np.arange(len(points), dtype="<u4").reshape(-1, 3)[:, ::-1].ravel()
    packed = points, normals, uv.astype("<f4"), np.ones((len(points), 4), "<f4"), faces
    path = home / f"look/Pullover{_suffix(view)}.glb"
    strands.write_meshes(path, [packed], material="wool")
    return path


def checked(home, poses=()):
    """Stage neutral and requested posed tops, publishing only after all pass clearance."""
    poses = tuple(poses)
    if "" in poses or len(set(poses)) != len(poses):
        raise ValueError("expected distinct named pullover poses")
    look = home / "look"
    look.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=look) as folder:
        # Lower the cut, never the torso. Use the same crew neck in every
        # pose and only retry a measured nape contact. Never skip a solid.
        for drop in (0., .5, 1., 1.5, 2.):
            paths = []
            for view in ("", *poses):
                suffix = _suffix(view)
                with native.span("pullover.fit", view=view or "neutral", drop_cm=drop):
                    path = write(Path(folder), *fitted(home, view, drop), view=view)
                with native.span("pullover.clearance", view=view or "neutral", drop_cm=drop):
                    (xyz, faces), = meshes(path)
                    # Undo the glTF reflection to recover outward world-space triangles.
                    garment = {path.stem: xyz[faces[:, ::-1]]}
                    use_preset = bool(facial.preset(home))
                    head = () if use_preset else ("Hair",)
                    check_scene([home / f"hair/{part}.glb" for part in (*head, "Lashes", *facial.parts(home))], garment)
                    if not use_preset:
                        try:
                            check_scene([home / f"hair/Nape{suffix}.glb"], garment)
                        except StrandContact:
                            if drop >= 2.:
                                raise
                            break
                paths.append(path)
            else:
                print(f"Pullover neckline lowered {drop:g} cm across all poses")
                for path in paths:
                    path.replace(look / path.name)
                return
