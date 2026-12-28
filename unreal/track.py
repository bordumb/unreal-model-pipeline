"""Runs inside Unreal: Epic's own face tracker on photos. Decides nothing. Started by src/likeness/photos/epic.py.

LIKENESS_ASK is a json file: {"out": "lines.json", "photos": ["/full/path/photo.jpg", ...]}. Out comes photo -> line -> [[x, y], ...], counted from the middle of a pixel.
"""
import json, os, pathlib

import unreal


def track(path):
    size, pixels = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(path)
    got = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem).track_face_landmarks_from_image(pixels, size.x, size.y)
    got = got[0] if isinstance(got, tuple) else got
    return {str(name): [[p.x, p.y] for p in line.tracking_points] for name, line in got.items()} if got else {}


ask = json.loads(pathlib.Path(os.environ["LIKENESS_ASK"]).read_text())
pathlib.Path(ask["out"]).write_text(json.dumps({path: track(path) for path in ask["photos"]}))
unreal.SystemLibrary.quit_editor()
