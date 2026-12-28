"""Headless Unreal 5.8 neural 2D facial contour tracker.

Launched by pipeline.py with MH_TRACK_JOB pointing to a JSON file:
  {"images": {"ref": "/abs/path/albedo_prop.jpg", "render": "/abs/path/hs_0.png"},
   "out": "/abs/path/tracked_curves.json"}

Uses UE 5.8's built-in NNE MetaHumanFaceContourTrackerAsset via
MetaHumanCharacterEditorSubsystem.track_face_landmarks_from_image().
"""
import json, os, time, traceback
import unreal

BEGAN = time.time()
JOB = json.load(open(os.environ["MH_TRACK_JOB"]))


def say(*words):
    unreal.log("TRACK %4.1fs %s" % (time.time() - BEGAN, " ".join(str(w) for w in words)))


def run():
    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    results = {}
    for label, img_path in JOB["images"].items():
        if not os.path.exists(img_path):
            say(label, "missing:", img_path)
            continue
        size, pixels = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(img_path)
        if size.x <= 0 or size.y <= 0:
            raise RuntimeError(f"failed to load image {img_path}")
        raw = sub.track_face_landmarks_from_image(pixels, size.x, size.y)
        if isinstance(raw, tuple) and len(raw) == 1:
            raw = raw[0]
        if not raw or not hasattr(raw, "items"):
            raise RuntimeError(f"no face detected in {img_path}")
        curves = {}
        for k, tp in raw.items():
            pts = [[round(float(p.x), 3), round(float(p.y), 3)] for p in tp.tracking_points]
            curves[str(k)] = pts
        results[label] = {
            "path": img_path,
            "width": int(size.x),
            "height": int(size.y),
            "curves": curves,
        }
        say(label, f"{size.x}x{size.y}", f"{len(curves)} curves")

    os.makedirs(os.path.dirname(JOB["out"]), exist_ok=True)
    with open(JOB["out"], "w") as f:
        json.dump(results, f, indent=2)
    say("done")


try:
    run()
except Exception:
    say("FAILED", traceback.format_exc().replace("\n", " | "))
