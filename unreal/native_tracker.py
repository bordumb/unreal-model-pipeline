"""Editor bridge for the native tracker in the resident Likeness project."""
import json
from pathlib import Path

import unreal
import job


def main():
    request = json.loads(Path(job.word("ASK")).read_text())
    curves = {}
    for path in request["photos"]:
        result = unreal.LikenessNativeLibrary.track_image(path)
        if not result:
            raise RuntimeError("native tracker could not decode the image")
        curves[path] = json.loads(result)
    out = Path(request["out"])
    temp = out.with_suffix(".part")
    temp.write_text(json.dumps(curves))
    temp.replace(out)
    job.done()


if __name__ == "__main__":
    main()
