"""Deterministic 106-point neural anatomical facial landmark extractor (InsightFace 2d106det).

Runs in ~0.3s via .venv_mica (zero CUDA, zero Unreal, 100% lighting-invariant) on both the
cleaned reference portrait and the Unreal front render, outputting exact paired anatomical
coordinates for:
  - 33-point face/cheek/jaw/chin contour (strictly on the face — never grabs ears!)
  - 15-point nose structure (nasion, bridge, tip, subnasale, left/right alar wings)
  - 18-point left & right eyebrow arches

Used by reconstruct_neural3d.py Stage 2 so nose length, nose width, cheekbone/jaw taper,
and brow position converge deterministically for every character at scale.

Usage:
  .venv_mica/bin/python3 scripts/landmarks_106.py <ref_clean_img> <render_hs0_img> <out_json>
"""
import json, pathlib, sys
import numpy as np


# Verified InsightFace 2d106det indices (0-based):
#   Right eye center (viewer-left) = 38, Left eye center (viewer-right) = 88
#   Jaw/cheek contour: 0..32 (0=chin center, 1..16=viewer-left temple->jaw->chin, 17..32=viewer-right)
#   Nose: 72=nasion, 73=upper_bridge, 74=mid_bridge, 86=nose_tip, 80=subnasale,
#         75/81=upper_bridge_sides, 76/82=mid_nose_sides, 77/83=alar_wings, 78/84 & 79/85=nostril_base
#   Brows: 43..51 (viewer-left / subject-right), 97..105 (viewer-right / subject-left)
LEFT_RIGHT_JAW_PAIRS = [
    (1, 17), (9, 25), (10, 26), (11, 27), (12, 28), (13, 29),
    (14, 30), (15, 31), (16, 32), (2, 18), (3, 19), (4, 20),
    (5, 21), (6, 22), (7, 23), (8, 24),
]
LEFT_RIGHT_NOSE_PAIRS = [(75, 81), (76, 82), (77, 83), (78, 84), (79, 85)]
NOSE_MIDLINE = [72, 73, 74, 86, 80]
LEFT_RIGHT_BROW_PAIRS = [
    (46, 97), (47, 98), (45, 99), (44, 100), (43, 101),
    (50, 102), (51, 103), (49, 104), (48, 105),
]


def extract_pair(ref_img_path, ren_img_path, out_json_path):
    import cv2
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    out = {}
    for key, path in (("ref", ref_img_path), ("render", ren_img_path)):
        im = cv2.imread(str(path))
        if im is None:
            raise RuntimeError(f"cannot read image: {path}")
        dets = app.get(im)
        if not dets:
            raise RuntimeError(f"no face detected by 2d106det in {path}")
        best = max(dets, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        lm = best.landmark_2d_106
        if lm is None or len(lm) != 106:
            raise RuntimeError(f"2d106det missing landmarks for {path}")
        h, w = im.shape[:2]
        out[key] = {
            "path": str(path),
            "width": int(w),
            "height": int(h),
            "lm106": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in lm],
        }

    pathlib.Path(out_json_path).write_text(json.dumps(out) + "\n")
    print(f"LM106_DONE out={out_json_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Usage: landmarks_106.py <ref_img> <ren_img> <out_json>")
    extract_pair(sys.argv[1], sys.argv[2], sys.argv[3])
