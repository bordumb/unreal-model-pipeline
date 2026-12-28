# Check a brow against the orbit

Use this offline check when a brow appears too short or low in profile. It requires front and side photographs, matching captures, fitted cameras, stand transforms and both posed head binaries. Use a profile with the visible eye's outer corner toward increasing image x. Keep the fit and exposure fixed. This command never opens Unreal.

In `$run/plan.json`, supply `front` and `side` rectangles around the same brow, plus a `lid` rectangle on the side view. Use integer photo pixels as `[left, top, right, bottom]`, excluding the right and bottom edges. Leave nine clear rows above and below the brow and at least 22 upper-lid columns before the outer corner. Include `times` for the capture scale. Optionally set `wrap_band` to an interval `[left, right]` in side-view x for local reporting. Keep the same windows across trials.

```sh
PYTHONPATH=src:scripts LIKENESS_BACKEND=python .venv_mica/bin/python3 -B \
  -m likeness.diagnostics.eyes.orbit "characters/$id" "$render" "$run/plan.json" "$run/orbit"
```

In `orbit.png`, teal traces the local brow, cream traces the upper lid and orange dots project the front brow through fitted skin triangles into the profile. The crops use 6× nearest enlargement after area averaging to the photo grid. No image registration is applied.

`measurements.json` compares visible endpoints, arch and tail offsets, and brow-to-lid separation. Positive image y runs downward. The lid endpoint uses the last three adjacent high-contrast columns and may include lashes. Compare sensitivity at 20 and 30 grayscale levels with the default 25. The reported lid fall measures vertical displacement from 20 to 4 pixels inward of this endpoint. Bow measures the midpoint above the chord, using three-column medians. One pixel of difference can arise from rounding.

A positive wrap residual means the front trace projects below the side trace. Only samples within 0.12 cm of the visible skin contribute. Check the overlap count. Pose mismatch, shadows, makeup and mismatched photographs can each disrupt correspondence. This measures a visible dark band and fitted projection, without establishing the true anatomical corner or the cause of a discrepancy.

## Could a small depth change align both brows?

For a region with a strong side trace, add a positive `depth_mm` value alongside `wrap_band`. The diagnostic tries 201 displacements within this limit in each direction along the front camera ray through each brow sample. This keeps its front image position fixed. It applies the same displacement to the matched profile surface point. Violet rings show where the vertical error against the profile trace is smallest, evaluated at the new x. The report lists the observed and best sampled residuals, the maximum movement on each image axis, and how often a sample ran up against the limit.

This is a generous feasibility test. Each sample moves independently, even when a smooth mesh would need to move neighbouring points together. It does not model new occlusion or reflections. A large remaining error suggests looking at camera fit and correspondence first. The diagnostic writes no geometry and cannot promise an unchanged lid crease after conforming a new mesh.

## Separate shared eye movement from the local tail

For a plan containing `wrap_band`, read `relative_level` over the columns common to all four side traces. `brow_px` and `lid_px` give median rendered height minus photographed height along the image y axis. `relative_px` is the median of their per-column differences. A positive value means reduced vertical separation. Keep the count of valid columns with this result.

When the solved `head.npy` is present, `pose_checks` compares the projected upper lids of the initial fit and the final posed head, including conform effects. The minimum detector confidence flags unreliable photographed lids. The projected nose and ear anchors with confidence at least 0.5 provide separate checks on a possible whole-profile offset. Their coordinates can slide along a contour. They cannot distinguish a wrong camera from a shape mismatch by themselves.
