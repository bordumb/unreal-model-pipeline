"""Hair as thousands of thin three-sided tubes. comb.py grows them; this file gives them their sides and writes them for Unreal.

A bundle is (points (n, k, 3) from root to tip, width (n,) at the root, shade (n, 3) linear colour, or (n, k, 3) one for every point).
Every corner's normal points along the hair towards its root: that is how Unreal's hair shading wants to know which way a hair runs.
An optional fourth component of per-strand shade holds minimum roughness. It travels as 1 minus vertex alpha, so ordinary opaque assets leave the fitted gloss alone.
Colours are written as their square roots, for Unreal keeps only 256 steps of each: unreal/strands.py squares them again.
"""
import json, struct

import numpy as np
from likeness import native

SIDES = 3
# Mean projected width of a regular polygon is perimeter / pi. Tubes take circumdiameter.
PROJECTED = SIDES * np.sin(np.pi / SIDES) / np.pi
MOST = 1_500_000                               # triangles in one mesh


def tubes(points, width, shade, tip=0.25, glint=None):
    """(corners, normals, uv, colours, triangles) of a bundle. uv: along the hair, chance."""
    n, k, _ = points.shape
    along = np.gradient(points, axis=1)
    along /= np.maximum(np.linalg.norm(along, axis=-1, keepdims=True), 1e-9)
    ref = np.where(np.abs(along[:, :1, 2:3]) < 0.9, [[[0, 0, 1.0]]], [[[1.0, 0, 0]]])
    a = np.cross(along, ref)
    a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
    b = np.cross(along, a)
    t = np.linspace(0, 1, k)
    thick = width[:, None] * 0.5 * (1 - (1 - tip) * np.clip((t - 0.5) / 0.5, 0, 1) ** 1.5)[None]
    corners = np.stack([points + (np.cos(x) * a + np.sin(x) * b) * thick[..., None] for x in 2 * np.pi * np.arange(SIDES) / SIDES], 2)
    normals = np.repeat(-along[:, :, None], SIDES, 2)
    glint = seeded(points, width, shade, glint)[3]
    uv = np.stack([np.broadcast_to(t[None, :, None], (n, k, SIDES)), np.broadcast_to(glint[:, None, None], (n, k, SIDES))], -1)
    colour = np.broadcast_to(shade[:, None, None] if shade.ndim == 2 else shade[:, :, None], (n, k, SIDES, 3))
    one = np.array([t for i in range(k - 1) for j in range(SIDES) for q in [(j + 1) % SIDES] for t in ((SIDES * i + j, SIDES * (i + 1) + j, SIDES * i + q), (SIDES * i + q, SIDES * (i + 1) + j, SIDES * (i + 1) + q))])
    faces = (one[None] + (np.arange(n) * SIDES * k)[:, None, None]).reshape(-1, 3)
    return corners.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2), colour.reshape(-1, 3), faces


def seeded(points, width, shade, glint=None):
    """Each logical bundle gets its original random sequence, even across multiple meshes."""
    if glint is None:
        glint = np.random.default_rng(1).random(len(points))
    return points, width, shade, glint


def pieces(bundles):
    """Groups of at most MOST triangles. Each bundle carries its pre-assigned glints."""
    out, room = [[]], MOST
    for bundle in bundles:
        points, width, shade, glint = seeded(*bundle)
        width, shade, each = np.broadcast_to(width, len(points)), np.asarray(shade, float), 2 * SIDES * (points.shape[1] - 1)
        if each <= 0 or each > MOST:
            raise ValueError("strand cannot fit in one mesh")
        at = 0
        while at < len(points):
            many = min(len(points) - at, room // each)
            if many == 0:
                out.append([])
                room = MOST
                continue
            out[-1].append((points[at:at + many], width[at:at + many], shade[at:at + many], glint[at:at + many]))
            at, room = at + many, room - many * each
    return [group for group in out if group]


def buffers(bundles, place):
    """What a .glb holds of these: corners, normals, uv, colours, triangles."""
    bundles = [seeded(*bundle) for bundle in bundles]
    rgb = [(p, w, s[..., :3], seed) for p, w, s, seed in bundles]
    packed = native.strand_buffers(rgb, place) if native.ENABLED else _buffers(rgb, place)
    start = 0
    for points, _, shade, _ in bundles:
        n, k, _ = points.shape
        end = start + SIDES * n * k
        if shade.shape[-1] == 4:
            packed[3][start:end, 3] = np.repeat(1 - shade[:, 3], k * SIDES)
        start = end
    return packed


def _buffers(bundles, place):
    parts, start = [], 0
    for points, width, shade, glint in bundles:
        scale = np.linalg.norm(place(np.array([[1.0, 0, 0]])) - place(np.zeros((1, 3))))
        c, n, u, s, f = tubes(place(points.reshape(-1, 3)).reshape(points.shape), np.broadcast_to(width, len(points)) * scale, np.asarray(shade, float), glint=glint)
        parts.append((c, n, u, s, f + start))
        start += len(c)
    c, n, u, s, f = (np.concatenate([p[i] for p in parts]) for i in range(5))
    turn = lambda v: np.stack([v[:, 0], v[:, 2], v[:, 1]], 1)                                  # Unreal (x, y, z) = glTF (x, z, y): a mirror, so the triangles turn round
    s = np.concatenate([np.sqrt(np.clip(s, 0, 1)), np.ones((len(s), 1))], 1)
    return [(turn(c) / 100).astype("<f4"), turn(n).astype("<f4"), u.astype("<f4"), s.astype("<f4"), f[:, ::-1].astype("<u4").ravel()]


def write(path, bundles, place=lambda p: p):
    """One .glb of several bundles, as one mesh or more. place: moves points from where the cameras are to the person's own body. glTF is in metres with +Y up; Unreal turns it back into its own axes. -> how many triangles"""
    return write_meshes(path, (buffers(group, place) for group in pieces(bundles)))


def write_meshes(path, groups, material="hair"):
    """Write packed glTF buffer groups. Each holds positions, normals, UV, RGBA and flat triangle indices."""
    views, access, meshes, at, data, many = [], [], [], 0, [], 0
    for group in groups:
        first = len(access)
        for blob, kind, name in zip(group, ("VEC3", "VEC3", "VEC2", "VEC4", "SCALAR"), ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0", ""), strict=True):
            blob = np.ascontiguousarray(blob, dtype="<f4" if name else "<u4")
            raw = memoryview(blob).cast("B")
            views.append(dict(buffer=0, byteOffset=at, byteLength=len(raw), target=34962 if name else 34963))
            one = dict(bufferView=len(views) - 1, componentType=5126 if name else 5125, count=len(blob), type=kind)
            if name == "POSITION":
                one |= dict(min=blob.min(0).tolist(), max=blob.max(0).tolist())
            access.append(one)
            data.append(raw)
            at += len(raw)
        many += len(blob) // 3
        meshes.append(dict(name=f"{path.stem}_{len(meshes)}", primitives=[dict(attributes=dict(POSITION=first, NORMAL=first + 1, TEXCOORD_0=first + 2, COLOR_0=first + 3), indices=first + 4, material=0)]))
    page = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(meshes))))], nodes=[dict(mesh=i, name=m["name"]) for i, m in enumerate(meshes)], materials=[dict(name=material)],
                buffers=[dict(byteLength=at)], bufferViews=views, accessors=access, meshes=meshes)
    text = json.dumps(page).encode()
    text += b" " * (-len(text) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as out:
        out.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + at) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", at, 0x004E4942))
        for raw in data:
            out.write(raw)
    return many
