# Separate the geometry of a lock from its backing

Work on a fixed crop of the original photograph. The source and the render must use the same camera grid. Use [the nape measurement](nape.md) for dark and faint edges in the final frame. Use this projection for the fraction the packed geometry hides before lighting.

With the character directory in `$home`, the view name in `$view` and an unused output directory in `$run`, generate camera depth from the matching pose. Keep each test's measured files beside its own exported groom.

```sh
mkdir -p "$run"
PYTHONPATH=src:scripts .venv_mica/bin/python3 - "$home" "$view" "$run/depth.npz" <<'PY'
from likeness.hair.ground import look
from pathlib import Path
import numpy as np
import sys
with Path(sys.argv[3]).open("xb") as out:
    np.savez(out, far=look(Path(sys.argv[1]))[sys.argv[2]].far)
PY
PYTHONPATH=src:scripts .venv_mica/bin/python3 -m likeness.diagnostics.hair.groups \
    "$home" "$view" "$run/depth.npz" "$run/coverage.npz" --crop "$x" "$y" "$width" "$height"
```

The output contains floating fractions sampled six times per pixel per axis at the original coordinates. `all` combines the fixed hair with the moving nape for this view. `root` covers the first three tube segments and `length` the remainder. `backing` denotes tubes with a root circumdiameter of at least 0.025 cm and `fibres` the finer tubes. Overlapping layers can hide the same pixels, so their means cannot be added. The occlusion test uses the enclosing photo pixel's wearer depth. Check edge pixels against the full renderer.

Compare the same crops from both exports. Save the gap over the neck and the gap over open air separately. If the geometry opens but the neck remains solid, check the painted skin from the matching coat pass. If the background is still blocked, inspect the widths and the long sections bridging to the knot. Check [packed clearance](check.md) for every pose before rendering.

## Does skin show between the locks?

Trace the strip once on the original photo. Use a JSON array of at least three integer pixel pairs in full-photo coordinates, in order around the strip. Keep at least nine pixels of crop on every side. Use this **same polygon and crop** on every arm. Pass the corresponding camera-grid photo, raw render and polygon after the ordinary projection options. Use a new output file each time.

```sh
PYTHONPATH=src:scripts .venv_mica/bin/python3 -m likeness.diagnostics.hair.groups \
    "$home" "$view" "$run/depth.npz" "$run/lock.npz" --crop "$x" "$y" "$width" "$height" \
    --part "$photo" "$render" "$polygon" > "$run/lock.json"
```

The render is area-averaged onto the original photo grid without warping. The JSON `part` entry reports the strip's packed area fraction by layer, RGB mean absolute error in 8-bit codes, mean ΔE76, and source and render CIELAB averages. `contrast_lab` subtracts the surrounding ring's average from the strip's. The ring extends four to nine pixels from the polygon, measured along the larger pixel-axis separation. The first coordinate measures lightness, while the other two help distinguish warm skin from colourless glare. Use a nearby patch of unaffected hair as a control.

Treat geometric coverage as an opaque tube projection. It excludes the painted backing texture, lighting and shadows. If the new groom opens a strip without restoring the photo's contrast, check the corresponding hairless skin capture. For tied hair also check [free ends and connections](bridges.md).

## Native grouping is the default

The photographic groom and coat share the same grouping calculation for all hair types. The native stages ignore the historical Python `FRINGE` variable. The recipe determines curl shape. Grouping uses photographic evidence and can leave a dense area closed when there is no evidence for exposed skin.

Use the `portrait-metal` preset in [the setup guide](../../setup.md) and run the geometry check offline.

```sh
out/cpp/likeness stage hair "$id" --native-only --backend metal
```

For a comparison keep the previous export and a matching skin capture. Use the same pose and lighting. A previous tied groom exposed too much neck and some temple gaps rendered too dark. Inspect the actual studio crops before accepting the result. The Python examples below refer to historical diagnostics only.

## Check a hard hairline transition

Use three crops fixed on the source before looking at the renders. Include each temple and the central part. Repeat the same crops on the control, the updated groom and the fitted skin with strands hidden. Append `--edge "$photo" "$render" "$edge_mask"` to the projection command. The mask is a full-resolution image with nonzero pixels in the source hairline to measure. For example, freeze the source matte where `0.28 < cover < 0.998`, projected wearer depth is below `1e4`, and the source's clear flag is set. Keep that mask unchanged. The hairless comparison uses the geometry of the corresponding groom for the coverage fields only.

The `edge` result reports rendered minus source L* bias, L* mean absolute error, and counts of residuals below −8 or above 8. The `jumps` field measures absolute errors in one-pixel horizontal and vertical differences. The `oscillation` field uses the second difference across three neighbouring pixels instead. Both report mean and 95th percentile over valid pairs or triples within the mask. The `texture` result measures the residual after subtracting a Gaussian blur of 2.2 photo pixels from the RGB channel mean. It reports the standard deviation in each image and their pointwise mean absolute difference in 8-bit codes. Equal variance alone can hide misplaced detail. Inspect the crops alongside these numbers. Isolated flyaways can also have large second differences. A broad flat band present on the hairless skin needs attention even when the mean of the whole crop improves.

## Save the selected knot once and check the packed paths

At export time use the selected turn returned by the groom. The last fitting attempt can differ from the selected one. In a disposable trial tree, **instead of a second invocation of the groom**, run the following command. Keep the saved fit, camera depth, and exported meshes under the same arm and keep their hashes.

```sh
FRINGE=groups PYTHONPATH=src:scripts .venv_mica/bin/python3 -B - "$id" "$run/fit.json" <<'PY'
import sys
from likeness.diagnostics.hair.groups import save_fit
from likeness.hair import comb

chosen, bundles = comb.main(sys.argv[1])
save_fit(sys.argv[2], chosen.ground.knot)
PY
```

The file stores the centre, axis, axial and transverse radii, directional swell and orientation plane in the fitted head frame. A loose hairstyle has no fitted knot. Use [the bridge tool](bridges.md) with `--paths` on the corresponding packed files. The following independent check can be repeated without growing the hair or taking any further pictures.

```sh
LIKENESS_BACKEND=python PYTHONPATH=src:scripts .venv_mica/bin/python3 -B - \
    "$run/fit.json" "$run/bridges/bridges.json" <<'PY'
import json
import sys
from pathlib import Path
from likeness.diagnostics.hair.groups import envelope

state, paths = [json.loads(Path(name).read_text()) for name in sys.argv[1:]]
print(json.dumps(envelope(state, paths), indent=2))
PY
```

For each region, `enters` counts paths with at least one sample on or inside the fitted envelope, `tips_inside` counts terminating points there, and `minimum` is the smallest sampled normalized radius. One is the surface. The test subdivides each segment into 64 intervals to catch curved edges crossed between packed rings. `air` includes only paths seen over open background in the window. This tests the envelope of the selected fit. It cannot prove welded strand connections or replace collision checks against the wearer.

## Check the painted temples with the groom hidden

A patch that survives hiding the strands belongs to the head map, lighting, or both. Inspect the hairless and full captures on the same grid. A dark-looking brown patch can still be too bright relative to the photograph. Check the sign of the residual and the local texture. On the UV map the front photograph and the direct and mirrored profile can disagree about where the locks begin.

The optional `look.hairline` command tests that explanation. It requires the paired `FRINGE=groups` arm and an existing matched studio capture with the groom hidden. Keep the original head map, `studio.json`, `render_front.png` and `render_side.png` together in `$bare`. Keep the original photographs, measurement data, fitted cameras and poses in `$home`. Use the same build and backend used to fit the groom. Choose an unused destination.

```sh
FRINGE=groups PYTHONPATH=src:scripts .venv_mica/bin/python3 -B -m likeness.look.hairline \
    "$home" "$bare" "$run/temple.png"
```

The command checks the fitted cameras and image sizes and writes only a new PNG. It recomputes the source matte and estimates the backing opacity contributed by each view at the front samples. Only a deficit relative to the front can enable the correction. It separates fine marks from broad tones at a physical scale, limits isolated outliers and follows the sign of the measured light difference. The profile can suppress a conflicting change on shared texels. The central part, brows, eyes, ear margins, faint wisps and light locks have separate exclusions. It does not grow hair, submit editor work, edit body colour or replace the original texture.

For an isolated review change only the head texture in a copy of the full arm. Keep the same camera, pose, lights, exposure, materials, grain, groom, lashes and render scale. Compare each temple and the central part with the same source mask and edge metrics above. Inspect the profile and the margins around the ears and brows. A lower average error alone does not establish that the lock texture or gaps are correct.
