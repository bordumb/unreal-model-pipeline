"""Standalone Apple-Silicon / CPU 3DDFA-V3 (Open Weights, Zero Sign-Up) inference adapter.

Zero CUDA, zero nvdiffrast, zero FLAME sign-up required!
Implements the unified Neural 3D Face Port (`neural3d_result.npz`):
  - Uses InsightFace RetinaFace 5-point landmarks + 3DDFA-V3's `align_img()` (224x224)
  - Runs 3DDFA-V3 ResNet-50 (`assets/net_recon.pth`) on Apple Silicon MPS / CPU
  - Averages predicted identity coefficients `alpha_id` across all front/3/4 photos
    with `alpha_exp = 0` (pure neutral sculpt!)
  - Evaluates the 35,709-vertex BFM face model (`assets/face_model.npy`) and maps it into
    Unreal MetaHuman cm coordinates (`-X` subject-left, `+Y` forward, `+Z` up)
  - Saves standardized `ddfa3_result.npz` & `ddfa3_face.obj` matching our Neural 3D Port.

Run via .venv_mica/bin/python3 scripts/ddfa3_infer.py <out_dir> <img1> [img2 ...]
"""
import os, pathlib, sys
import cv2
import numpy as np
if not hasattr(np, "VisibleDeprecationWarning"):
    np.VisibleDeprecationWarning = DeprecationWarning
import torch
from PIL import Image
from scipy.io import loadmat

ROOT = pathlib.Path(__file__).resolve().parent.parent
DDFA_DIR = ROOT / "models/3DDFA-V3"
sys.path.insert(0, str(DDFA_DIR))
from model import networks
from util.preprocess import align_img
from insightface.app import FaceAnalysis


# iBUG 68-landmark indices (0-based) corresponding 1-to-1 with MetaHuman points.json:
#   [22=L_eye_out, 18=R_eye_out, 33=L_eye_in, 19=R_eye_in, 59=nasion, 64=nose_tip, 48=L_mouth, 32=R_mouth]
# Standard 68-pt convention (facing viewer):
#   subject's Right eye (viewer-left):  outer=36, inner=39
#   subject's Left eye  (viewer-right): inner=42, outer=45
#   nasion=27, nose_tip=30, subject's Right mouth=48, subject's Left mouth=54
IBUG68_CANON_IDX = [45, 36, 42, 39, 27, 30, 54, 48]


def load_lm3d_abs():
    lm3d = loadmat(str(DDFA_DIR / "assets/similarity_Lm3D_all.mat"))["lm"]
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55]) - 1
    lm5p = np.stack([
        lm3d[lm_idx[0], :],
        np.mean(lm3d[lm_idx[[1, 2]], :], 0),
        np.mean(lm3d[lm_idx[[3, 4]], :], 0),
        lm3d[lm_idx[5], :],
        lm3d[lm_idx[6], :],
    ], axis=0)
    return lm5p[[1, 2, 0, 3, 4], :]


def bfm_to_unreal_cm(verts_bfm):
    """Convert 3DDFA-V3 BFM vertices (+X subject-left/viewer-right, +Y up, +Z forward, ~decimeters)
    into Unreal MetaHuman cm (-X subject-left, +Y forward, +Z up).
    Scale dynamically normalized by canonical inter-ocular distance (~6.3 cm) before Procrustes.
    """
    # BFM units are ~10 cm per unit (eye outer-to-outer ~ 0.90 -> 9.0 cm -> * 10.0)
    return np.column_stack([-verts_bfm[:, 0] * 10.0, verts_bfm[:, 2] * 10.0, verts_bfm[:, 1] * 10.0])


def run_ddfa3(image_paths, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    assets_dir = DDFA_DIR / "assets"
    model_data = np.load(str(assets_dir / "face_model.npy"), allow_pickle=True).item()
    u_shape = np.asarray(model_data["u"], dtype=np.float64).reshape(-1)       # (107127,)
    id_base = np.asarray(model_data["id"], dtype=np.float64)                  # (107127, 80)
    faces = np.asarray(model_data["tri"], dtype=np.int32)                     # (70789, 3)
    ldm68_idx = np.asarray(model_data["ldm68"], dtype=np.int32).reshape(-1)   # (68,)

    # Load 3DDFA-V3 ResNet-50 backbone (open weights, zero CUDA)
    net = networks.define_net_recon(net_recon="resnet50", use_last_fc=False, init_path=None)
    ckpt = torch.load(str(assets_dir / "net_recon.pth"), map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["net_recon"])
    net = net.to(device).eval()

    lm3d_std = load_lm3d_abs()
    app = FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    id_preds = []
    used = []
    for p in image_paths:
        p_str = str(p)
        if "side_profile" in pathlib.Path(p_str).name.lower():
            continue
        bgr = cv2.imread(p_str)
        if bgr is None:
            continue
        dets = app.get(bgr)
        if not dets:
            continue
        best = max(dets, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        # InsightFace kps: [R_eye(viewer-left), L_eye(viewer-right), nose, R_mouth, L_mouth] in image (x, y)
        # align_img expects y inverted (H - 1 - y) matching 3DDFA-V3's retinaface wrapper!
        H = bgr.shape[0]
        kps = best.kps.astype(np.float32).copy()
        kps[:, 1] = H - 1.0 - kps[:, 1]
        pil_im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        _, crop_im, _, _ = align_img(pil_im, kps, lm3d_std)
        inp = torch.from_numpy(np.asarray(crop_im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            alpha = net(inp)[0].cpu().numpy().astype(np.float64)
        id_preds.append(alpha[:80])
        used.append(p_str)

    if not id_preds:
        raise RuntimeError(f"3DDFA-V3 could not detect a front/3/4 face in any of: {image_paths}")

    # Average identity codes across all views (neutral expression alpha_exp = 0!)
    mean_id = np.mean(np.stack(id_preds, axis=0), axis=0)
    verts_bfm = (u_shape + id_base @ mean_id).reshape(-1, 3)

    # Check chirality dynamically using ldm68 outer eye corners (45=subject-Left, 36=subject-Right)
    verts_cm = bfm_to_unreal_cm(verts_bfm)
    # In Unreal MetaHuman: subject-Left eye (MH[22]) has X < 0, subject-Right (MH[18]) has X > 0
    if verts_cm[ldm68_idx[45], 0] > verts_cm[ldm68_idx[36], 0]:
        verts_cm[:, 0] *= -1.0
        faces_out = faces.copy()
    else:
        faces_out = faces[:, [0, 2, 1]]

    # Normalize overall scale so outer eye-to-eye width sits near ~9.0 cm before Procrustes
    eye_span = float(np.linalg.norm(verts_cm[ldm68_idx[45]] - verts_cm[ldm68_idx[36]]))
    if eye_span > 1e-3:
        verts_cm *= (9.0 / eye_span)

    # 3DDFA-V3 BFM (35,709 verts) is already a cropped facial surface mask; trim extreme outer rim (~3%)
    y_cut = float(np.percentile(verts_cm[:, 1], 4))
    face_mask_idx = np.where(verts_cm[:, 1] > y_cut)[0].astype(np.int32)

    canon_lmk_cm = verts_cm[ldm68_idx[IBUG68_CANON_IDX]]

    obj_path = out_dir / "ddfa3_face.obj"
    with open(obj_path, "w") as f:
        for v in verts_cm:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for tri in faces_out:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

    npz_path = out_dir / "ddfa3_result.npz"
    np.savez(
        npz_path,
        backend=np.array("3ddfa3"),
        verts_cm=verts_cm,
        faces=faces_out,
        face_mask_idx=face_mask_idx,
        canon_lmk_cm=canon_lmk_cm,
        shape_code=mean_id,
        used_images=np.array(used),
    )
    print(f"DDFA3_DONE device={device} images={len(used)} verts={verts_cm.shape[0]} face_verts={len(face_mask_idx)} out={npz_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: ddfa3_infer.py <out_dir> <img1> [img2 ...]")
    run_ddfa3(sys.argv[2:], sys.argv[1])
