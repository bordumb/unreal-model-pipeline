# Front jaw and chin

`python3 pipeline.py check "$id"` includes `jaw-front`. To isolate the check, use `python3 pipeline.py check "$id" --only jaw-front`. It is an offline [native diagnostic](../../../src/likeness/diagnostics/jaw/jaw-front.check.mm).

The [width report](width.md) fits the outer edge against the wall. Below the jaw the neck often hides that edge. This check also follows the depth break where the visible chin ends in front of the neck.

## Automatic first pass

Run `python3 pipeline.py portrait "$id" --rebuild` to start from the existing originals. The native solve measures this boundary **before wear**, after the exterior jaw fit. It uses the [same arc and trial](../../../cpp/shape/front_jaw.hpp) as the final report. It takes one step when all three bands show a consistent outward gap, at least 60 matched samples improve by 0.5 px **on average**, the profile silhouette has zero changed pixels, and no skin triangle changes orientation by more than five degrees. The smooth displacement has a 3 mm upper bound and fades towards the head midline in 3D. A beard switches the fit to a separate outer contour measurement. It needs a near-frontal camera and a near-profile camera.

Look for `Front jaw adjusted` or `Front jaw retained` in the solve log and `solve.front_jaw` in the native trace. The later audit checks the actual posed mesh and Studio image independently. A remaining gap still fails. Rebuilding starts from the photos, so changes cannot accumulate by running the command again. The photographed edge is evidence for a local adjustment, not ground truth for bone structure.

## Read the result

Open `jaw-front/jaw.png`. The green dots mark a local darkening in the original front photo and orange marks the same measurement in Studio. Cyan is the front posed mesh depth boundary on Studio. The orange edge can agree with green even when the mesh extends well beyond both. A shadow in the source may have been painted onto the mesh.

`jaw.json` reports medians in original photo pixels by image-left and image-right jaw corner, taper and centre chin. Positive means farther out along the local normal than the source transition. The centre normal points down. Compare `solved` before the body fit, `worn` after fitting, `posed` in the matched camera and `studio` for the rendered brightness edge. See `samples.csv` for individual measurements. Counts matter. Missing estimates are unknown.

The tool takes 161 perpendicular samples along the measured lower face. It looks for local darkening near the landmark arc and a depth jump over 0.6 cm or an exit to the background. It flags an outward gap over 4% of the spacing between eye landmarks 33 and 87 on **both** tapers and the centre, requiring 15 depth samples per band and at least 60 supported anchors. This is a review threshold. Skin tone, shadows, stubble, occlusion and soft focus can displace the apparent edge. An exported beard blocks this internal edge trial.

## Jaw width with a beard

Use `python3 pipeline.py apply "$id" --jaw-front` to refit the head from the current measurements and regenerate all dependent assets. The full `apply` command includes this step. Both use the same [native fitter](../../../cpp/shape/front_jaw.hpp).

1. Measure both outer edges against the plain background between the ear lobes and the start of the chin. Ignore rows with an unclear background, a distant landmark or missing skin. The head fit needs the skin to protrude past the independent facial landmarks. Allow 1–2.5 mm for short cheek hairs. The beard outline alone cannot determine the bone position.
2. Require bilateral support and at least 60 anchors. Move the lateral jaw along profile camera rays. Retain the same bounds on tilt, outline changes and paired improvement. The central chin stays fixed. This trial runs once before body fitting.
3. At groom time shorten only strands whose outward reach exceeds the observed space. Scale each curve around its root and rerun packed clearance in all poses. The [beard colour check](../hair/color.md#beard-colour) measures both views separately.

In `jaw-front/beard.png`, green is the photo edge, cyan is the posed skin and orange is Studio with hair. `beard.csv` gives the matched rows. In `jaw.json`, compare `studio_outward_px` with `posed_skin_outward_px` under `beard_left` and `beard_right`. A positive difference shows how much width the rendered fringe adds. The check flags both sides at or above 1.5% of eye spacing with at least 12 rows and 12% of eye spacing in rows on each side. `beard_occlusion` means there is too little evidence. The internal arc measurements remain descriptive.

## Read the geometry trial

`trial.png` compares the actual posed mesh on Studio with an in-memory candidate on the original. The green reference is the same in both panels. A local inward displacement is limited to 3 mm and fades near the 3D midline. Compare the mean absolute distances on matched samples and the changed pixel count in the projected profile silhouette. Check `peak_surface_tilt_deg` for a potential crease under direct light. A zero changed-pixel count preserves that binary outline only. It does not verify the neck, lighting, animation or likeness. The diagnostic never writes to character files.

Check the [chin shadow report](chin.md) for a baked second line before changing geometry. Never use the beard boundary as the skin target.
