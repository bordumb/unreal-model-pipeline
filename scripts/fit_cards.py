"""Fit hair or eyebrow cards from Epic's standard head onto a custom MetaHuman head via UV correspondence."""
import pathlib
import numpy as np
from scipy.spatial import cKDTree


def load_head_uv(path):
    verts, uvs = [], []
    per_v = {}
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                for tok in line.split()[1:]:
                    vi, ti = (int(x) - 1 for x in tok.split("/")[:2])
                    if vi not in per_v:
                        per_v[vi] = uvs[ti]
    v_arr = np.array(verts, dtype=float)
    uv_arr = np.array([per_v.get(i, [0.0, 0.0]) for i in range(len(verts))], dtype=float)
    return v_arr, uv_arr


def fit(standard_head, cards_in, target_head, cards_out):
    std_v, std_uv = load_head_uv(standard_head)
    tgt_v, tgt_uv = load_head_uv(target_head)
    _, match = cKDTree(tgt_uv).query(std_uv)
    delta = tgt_v[match] - std_v
    tree = cKDTree(std_v)

    lines_out = []
    moved = []
    with open(cards_in) as f:
        for line in f:
            if line.startswith("v "):
                p = np.array([float(x) for x in line.split()[1:4]], dtype=float)
                dists, idxs = tree.query(p, k=4)
                w = 1.0 / np.maximum(dists, 1e-4)
                w /= w.sum()
                shift = (delta[idxs] * w[:, None]).sum(axis=0)
                np_p = p + shift
                moved.append(np.linalg.norm(shift))
                lines_out.append(f"v {np_p[0]:.5f} {np_p[1]:.5f} {np_p[2]:.5f}\n")
            else:
                lines_out.append(line)
    pathlib.Path(cards_out).write_text("".join(lines_out))
    if not moved:
        return "0 card verts (native Unreal Groom-only style)"
    return f"fitted {len(moved)} verts, median shift {np.median(moved):.2f} cm"
