"""Load the fitted portrait jumper into the same blank project as the character."""
import unreal

import job
from graph import Graph
from strands import bring


def main():
    # No VIEWS selects just the neutral review garment.
    request = job.word("VIEWS")
    views = request.split(",") if request else []
    if len(set(views)) != len(views) or any(v not in ("front", "side") for v in views):
        raise ValueError("expected distinct pullover views front or side")
    files = [job.home("look/Pullover.glb"), *(job.home(f"look/Pullover_{v}.glb") for v in views)]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    g = Graph("Wool", two_sided=True)
    colour = g.custom("""
        float seam = smoothstep(1.35, 1.45, UV.y);
        float knit = cos(UV.x * 32.0 + abs(frac(UV.y * 4.0) - .5) * 4.0);
        float rib = cos(UV.x * 18.0);
        float value = lerp(.81 + .085 * rib, 1.0 + .045 * knit, seam);
        return float3(.028, .119, .064) * value;
    """, "float3", {"UV": (g.node("TextureCoordinate"), "")}, title="Crew neck and stockinette")
    g.ends(colour, "", "MP_BASE_COLOR")
    g.ends(g.node("Constant", r=.86), "", "MP_ROUGHNESS")
    material = g.finish()
    for file in files:
        bring(file, material)
    job.done()


if __name__ == "__main__":
    main()
