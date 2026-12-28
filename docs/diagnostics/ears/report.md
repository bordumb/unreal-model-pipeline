# Inspect an ear without starting Unreal

Use this check for hair inside a fold, a gap at the temple, an unexpected rim or a shadow under the lobe.

Run `python3 pipeline.py check "$id"` for a complete offline review, or add `--only ears` for just these sheets. The audit uses the current matched Studio captures. For archived controls, use the launcher below. It only passes input paths and the engine label. The `ear_report` C++ target computes the crops, visibility, UV projection, normals, surface distance and six heatmaps on the CPU.

Build and check the target from the repository root with the portrait-metal preset configured.

```sh
cmake --build out/cpp --target ear_report -j4
ctest --test-dir out/cpp -R ear_surface --output-on-failure
```

The native test uses synthetic poses, scaled captures, a mismatched aspect ratio, a shared edge inside a mesh, occluded texture samples and a tilted normal. Native crops use OpenCV Lanczos interpolation at the matched pixel centres. Small pixel differences from archived Pillow crops are expected.

1. Use the fitted character that produced the render. Its posed meshes, fitted cameras, reference photos and current head texture must correspond to that run.
2. To inspect the skin fit later, preserve the initial albedo immediately after the skin stage and before running the coat loop.

```sh
mkdir -p "$run"
cp "characters/$id/light/skin.png" "$run/initial.png"
```

3. After the fit, project the current map. The basic command needs only the matched captures.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/ears/report.py "$id" \
  --render "$render" --out "$run/ears"
```

For a controlled comparison add any of `--initial "$run/initial.png"`, `--before "$previous"` and `--flat "$run/lights/relief"`. Each capture directory accepts `front.png` and `side.png` or their `render_` equivalents. The dimensions can differ by a uniform scale. Supply raw captures without captions. Generate the flat control with the [lighting guide](../shared/relight.md).

## A second lobe or a dark stripe

Run `python3 pipeline.py check "$id" --only ears` on the fitted profile. Compare the depth map with the current unlit texture. A second rim in the unlit texture over a smooth depth map suggests a photographed shadow or a displaced image of the lobe. The separate `ear-shape` and `helix` checks measure geometry.

The native photographic coat runs this repair after skin feedback. Run `python3 pipeline.py apply "$id" --ears` to rebuild skin and coat without a new head fit. The final audit still runs. The profile mask comes from the fitted ear triangles. A ring of exposed skin 0.78 to 2.2 cm outside the ear supplies the local colour. The repair fades over the lower ear margin, excludes ear triangles and labelled hair, checks visibility and requires matching colour evidence before changing the other side. No profile or insufficient skin support means no edit.

The offline check leaves the atlas untouched. Read `ear-shadow.json` alongside the profile sheet. The score is the 90th percentile of the largest absolute channel difference from nearby skin, in 8-bit RGB codes. The fitter considers a correction at 8 codes and the check flags an actionable residual at 14. The fourth panel and predicted score, when present, show the effect on an in-memory atlas. They cannot verify shading in Unreal. Inspect skin detail and the hair boundary again in the new capture.

## Reading the sheets

The front left and right names follow the viewer's left and right. The side crop follows the nearer ear. The head mesh supplies the crop in each view. Unlit albedo is a projection of the colour texture with no light or strand shading. A mark already visible there comes from the texture. Compare the initial and current maps to identify whether it appeared during feedback. If it occurs only in the lit view, compare the [constant material](../shared/relight.md) and [packed geometry](../hair/check.md) before changing the fit.

Each `*_maps.png` contains six measurements. Read the scale below each pane. The low end is dark purple, the high end dark red. Black outside the mesh means there is no sample.

| Pane | Interpretation |
|---|---|
| Root exclusion | Signed distance in cm to the nearest boundary of the conservative ear region. Negative is inside. This region extends onto nearby skin. It does not identify a strand intersection. |
| Camera depth | Distance along the fitted camera axis in cm. Abrupt jumps can expose a projection across foreground and background. |
| Surface normal | Degrees between the surface normal and the viewing ray. Values approaching 90° indicate a grazing view where small registration errors matter. |
| Posed X, Y, Z | World coordinates in cm. Inspect whether neighbouring pixels on the photograph belong to the same surface. |

Depth and coordinate scales use the central 98% of visible values in that crop. Colours at either end include values beyond the printed range. Compare numbers when the range differs across views.

For an extra ear rim beside a shaved scalp, use the [cropped scalp atlas workflow](../hair/scalp.md).

## Measure the profile ear fit

```sh
out/cpp/refine_face --ear-shape "characters/$id" "$run/ear-shape"
```

The offline native command compares the visible posed ear vertices with the trusted points the reader found in the profile photo. In `outline.png`, the measured points are cyan, the current geometry is orange, and the proposed geometry is green. The points sample visible folds as well as parts of the rim. Use the original photo and relief capture to review the complete helix and lobe. `outline.tsv` gives weighted mean point-to-edge error in photo pixels and the proposed translation and axis scales.

When the bounded fit predicts at least a 10% reduction in contour error, the command also writes a candidate `head.npy`. Apply through the [wear and pose workflow](../jaw/refine.md), regenerate and check the groom, then rerun the outline report on the realized pose. The reported prediction does not replace this final measurement. The far ear keeps its existing shape if the profile supplies no evidence for it.

## Separate the outer rim from the tracked folds

A good landmark fit can miss the free edge of the helix. Before painting over a second ear outline, compare the unlit map to the mesh depth edge. This is an offline diagnostic for a clear, unobstructed lateral photo and a corresponding posed mesh. The current implementation looks for a lit rim followed by darker skin or hair. Check visually for stray locks, glasses, jewellery or other edges that could defeat that assumption.

```sh
cmake --build out/cpp --target refine_face
out/cpp/refine_face --ear-shape "characters/$id" "$run/folds"
out/cpp/refine_face --helix "characters/$id" "$run/rim"
```

The second command uses the measured fold positions to bound a search along each image row. It marks a jump in the projected surface depth in orange and the corresponding outer edge in the photograph in cyan. Inspect `helix.png` and the per-row depth, colour transition and signed horizontal shift in `helix.tsv`. Positive shift means right in the image. Verify the coloured lines follow the same free rim, particularly near the top of the ear.

Only a consistent outward shortfall above 1.2 mm can generate a candidate `head.npy`. The fit moves the visible ear in depth, fading toward the attachment, ear canal and lobe. Only the near ear has direct evidence. The file is a candidate, never an automatic replacement. Do not stack the two shape suggestions.

Follow the [wear and pose steps](../jaw/refine.md) before testing. Rerun both reports on the realized pose, inspect the frontal projection and recheck the unlit map. Even a correct outer contour can stretch the inner folds or expose stale skin colour. Regenerate the groom and verify clearance. For a repeat from the old checkpoint, supply the exact previous shape directory alongside the matching measured.json and measured profile photo at its relative path.

If the outer edge matches but the exposed fold is too bright, a separate ear-only material trial is available. Run it on the newly fitted and captured geometry. Keep the previous skin file for rollback.

```sh
out/cpp/refine_face --ear-tone "characters/$id" "$review" "$run" "$run/ear-tone" 1
```

Here `$review` supplies the original photos and `$run` supplies the matching Studio images. The command checks the near-ear landmarks and projected depth and applies a feathered, low-frequency colour adjustment to the visible ear UV patch only. Inspect `side-residual.png` and the new `skin.png`. Check the unlit projection and an alternate light before accepting any change. This step cannot move the helix or correct an occluded patch behind the ear.

### Validate the attachment after moving the rim

Measure the inner folds and the outer rim separately on the realized pose. In one cropped-scalp example the initial fold discrepancy was only 2.9 pixels while the posterior rim was short by 27 pixels. Moving the whole rim reduced that shortfall to 3 pixels but pushed the fold discrepancy above 7 pixels. A shorter transition toward the canal brought the fold error back to 5.9 pixels. Inspect the junction above the lobe and the canal in addition to the outer outline.

For a close shave, review the [scalp](../hair/scalp.md) at the same time. If both regions have a colour error, first test the ear adjustment. Then use the corrected atlas as input to the separate `--crop` pass with the same matched captures. In the example a gain of 0.82 on each reduced profile colour error to 5.21 of 255 but left sparse dots on the scalp and a sharp lower ear seam. Do not treat a lower mean colour error as a geometry pass. Recheck the complete pair and hole counts. Moving the ear can change the sampled roots elsewhere when the groom is regenerated.
