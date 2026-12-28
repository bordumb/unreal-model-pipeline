"""Standalone Apple-Silicon / CPU MICA (Metrical Reconstruction of Human Faces) inference.

Zero CUDA, zero pytorch3d, zero chumpy required!
Takes one or more portrait images of a subject (e.g., reference/albedo_prop.jpg and reference/three_quarter.jpg),
runs InsightFace RetinaFace alignment + MICA ArcFace encoder + MICA FLAME shape regressor,
averages normalized multi-view identity embeddings when multiple front/3/4 photos are provided,
evaluates FLAME 2020 (generic_model.pkl) to exact metric 3D millimeters (5,023 vertices), and
saves:
  - mica_flame.obj (metric 3D FLAME head in Unreal cm orientation: +X viewer-right, +Y forward, +Z up)
  - mica_result.npz (verts_cm, faces, face_mask_idx, mediapipe_lmk_cm, shape_code, used_images)

Run via .venv_mica/bin/python3 scripts/mica_infer.py <out_dir> <img1> [img2 ...]
"""
import os, pathlib, pickle, sys, types
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
MICA_DIR = ROOT / "models/MICA"
sys.path.insert(0, str(MICA_DIR))
from models.arcface import Arcface
from insightface.app import FaceAnalysis
from insightface.utils import face_align


class MappingNetwork(nn.Module):
    def __init__(self, z_dim=512, map_hidden_dim=300, map_output_dim=300, hidden=3):
        super().__init__()
        self.network = nn.ModuleList(
            [nn.Linear(z_dim, map_hidden_dim)] +
            [nn.Linear(map_hidden_dim, map_hidden_dim) for _ in range(hidden)]
        )
        self.output = nn.Linear(map_hidden_dim, map_output_dim)

    def forward(self, z):
        h = z
        for layer in self.network:
            h = F.leaky_relu(layer(h), negative_slope=0.2)
        return self.output(h)


def load_flame_2020():
    """Load FLAME 2020 generic_model.pkl + FLAME_masks.pkl + MediaPipe embedding without chumpy."""
    ch = types.ModuleType("chumpy")
    class _Ch:
        def __setstate__(self, d):
            self.__dict__.update(d)
    ch.Ch = _Ch
    for mod in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.utils"):
        sys.modules[mod] = ch

    with open(ROOT / "models/FLAME2020/FLAME2020/generic_model.pkl", "rb") as f:
        fl = pickle.load(f, encoding="latin1")
    vt = np.asarray(fl["v_template"].x if hasattr(fl["v_template"], "x") else fl["v_template"], dtype=np.float64)
    sd = np.asarray(fl["shapedirs"].x if hasattr(fl["shapedirs"], "x") else fl["shapedirs"], dtype=np.float64)
    faces = np.asarray(fl["f"], dtype=np.int32)

    with open(ROOT / "models/FLAME_masks/FLAME_masks.pkl", "rb") as f:
        masks = pickle.load(f, encoding="latin1")
    mp = np.load(ROOT / "models/mediapipe/mediapipe_landmark_embedding.npz", allow_pickle=True)
    return vt, sd, faces, masks, mp


def flame_to_unreal_cm(verts_m):
    """Convert FLAME metric meters (+X subject-left, +Y up, +Z forward)
    to Unreal MetaHuman cm (-X subject-left, +Y forward, +Z up).
    Verified directly against MetaHuman points.json:
      MH[22] (subject's Left eye outer) has X < 0; MH[18] (subject's Right eye outer) has X > 0.
    So FLAME (x, y, z) -> Unreal cm (-x * 100, z * 100, y * 100) preserves exact chirality!
    """
    return np.column_stack([-verts_m[:, 0] * 100.0, verts_m[:, 2] * 100.0, verts_m[:, 1] * 100.0])


def compute_mediapipe_landmarks(verts, faces, mp):
    face_idx = mp["lmk_face_idx"].astype(np.int32)
    b_coords = mp["lmk_b_coords"].astype(np.float64)
    tris = verts[faces[face_idx]]  # (N_lmk, 3, 3)
    return np.einsum("nij,ni->nj", tris, b_coords)


def run_mica(image_paths, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load MICA checkpoint (ArcFace + 4-layer FLAME shape regressor)
    ckpt = torch.load(MICA_DIR / "data/pretrained/mica.tar", map_location="cpu", weights_only=False)
    arcface = Arcface().to(device)
    arcface.load_state_dict(ckpt["arcface"])
    arcface.eval()

    regressor = MappingNetwork(512, 300, 300, hidden=3).to(device)
    reg_sd = {k.replace("regressor.", ""): v for k, v in ckpt["flameModel"].items() if k.startswith("regressor.")}
    regressor.load_state_dict(reg_sd)
    regressor.eval()

    # Load InsightFace detector (antelopev2)
    app = FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    embeds = []
    used = []
    for p in image_paths:
        p_str = str(p)
        if "side_profile" in pathlib.Path(p_str).name.lower():
            continue  # ArcFace is trained on front/3/4 faces; side profile handled separately
        img = cv2.imread(p_str)
        if img is None:
            continue
        faces_det = app.get(img)
        if not faces_det:
            continue
        # Pick largest/most centered face
        best = max(faces_det, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        aimg = face_align.norm_crop(img, landmark=best.kps, image_size=112)
        blob = cv2.dnn.blobFromImages([aimg], 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)[0]
        inp = torch.from_numpy(blob[None]).float().to(device)
        with torch.no_grad():
            emb = F.normalize(arcface(inp), dim=-1)
        embeds.append(emb)
        used.append(p_str)

    if not embeds:
        raise RuntimeError(f"MICA could not detect a front/3/4 face in any of: {image_paths}")

    # Average multi-view normalized ArcFace embeddings (proven MICA multi-view identity boost!)
    avg_emb = F.normalize(torch.cat(embeds, dim=0).mean(dim=0, keepdim=True), dim=-1)
    with torch.no_grad():
        shape_code = regressor(avg_emb)[0].cpu().numpy().astype(np.float64)  # (300,)

    vt, sd, faces, masks, mp = load_flame_2020()
    verts_m = vt + np.einsum("ijk,k->ij", sd[:, :, :len(shape_code)], shape_code)
    verts_cm = flame_to_unreal_cm(verts_m)
    lmk_cm = compute_mediapipe_landmarks(verts_cm, faces, mp)

    # Combine face + forehead mask indices for clean face-only registration (excludes FLAME's generic neck/ears/scalp)
    face_idx = np.unique(np.concatenate([
        np.asarray(masks["face"], dtype=np.int32),
        np.asarray(masks["forehead"], dtype=np.int32),
    ]))
    # Flip face winding when negating X so outward normals remain consistent
    faces_out = faces[:, [0, 2, 1]]
    obj_path = out_dir / "mica_flame.obj"
    with open(obj_path, "w") as f:
        for v in verts_cm:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for tri in faces_out:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

    npz_path = out_dir / "mica_result.npz"
    np.savez(
        npz_path,
        verts_cm=verts_cm,
        faces=faces_out,
        face_mask_idx=face_idx,
        mediapipe_lmk_cm=lmk_cm,
        landmark_indices=mp["landmark_indices"].astype(np.int32),
        shape_code=shape_code,
        used_images=np.array(used),
    )
    print(f"MICA_DONE device={device} images={len(used)} verts={verts_cm.shape[0]} face_verts={len(face_idx)} out={npz_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: mica_infer.py <out_dir> <img1> [img2 ...]")
    run_mica(sys.argv[2:], sys.argv[1])
