# Check the first fit at the ears, cheeks and jaw

Every native `solve` writes [the front width report](../../../src/likeness/diagnostics/jaw/width.cpp) to `out/<id>/runs/<run_id>/diagnostics/jaw/`. Open the latest run's `width.png` and `width.json` together. The report uses the **in-memory fitted skin and front camera** from that solve, before the head is fitted onto a body or posed. It needs no Unreal session. Running the solver again updates the fit as usual.

## Read the overlay

Each panel shows the same crop of the measured front photograph.

- **Left** traces the foreground mask in yellow. Teal marks a single clear RGB transition near the mask edge.
- **Middle** traces the projected fitted skin in orange with the same teal photo edges.
- **Right** traces the skin in blue after excluding ear triangles using the fitter's profile rule. Green diamonds mark the detector's face outline.

Check where the ear gives way to the cheek. Hair, beard and neck can all change the visible outline. On a turned head, compare the two sides separately.

## Read the numbers

`samples` lists image-left and image-right x coordinates for each row. The mesh spans use the outermost occupied pixel centres. Width is right minus left, in original photo pixels. `bands` summarises four approximate heights down from the midpoint of the eyes to the chin.

| Band | Height |
| --- | --- |
| `ear` | 0–35% |
| `cheek` | 35–55% |
| `jaw` | 55–75% |
| `lower` | 75–96% |

Start with `fit_vs_photo`. It requires a clear colour transition on both sides and excludes rows with predominantly hair-labelled pixels just inside an edge or a likely neck contour. `bare_vs_photo` also skips rows where removing the ears changes either edge. **Zero rows means there was no usable pair.** A beard or blurred boundary can cause this.

- `fit_vs_mask` uses every foreground row, including hair and neck. `bare_vs_mask` skips ear and neck rows but retains hair.
- `ear_extension` measures how much width the model's ears add on rows where they change the outline.
- `bare_vs_landmarks` compares the model without ears to the interpolated detector contour away from the neck. This contour can sit inside the visible face.

`actual_px` and `reference_px` are mean widths on the same rows. `signed_px` subtracts reference from actual. Positive means wider. `absolute_px` averages absolute differences before opposing errors cancel. `outward_px` and `absolute_edge_px` give the corresponding left and right edge errors. A sideways shift can produce zero width error with both edges misplaced.

Use the [jaw fit comparison](fit.md) for subpixel intersections in chosen unobstructed windows or to check changes after posing.

To verify the diagnostic without a character, build `width_test` in a native build with `solve` enabled. Run `ctest --test-dir "$build" -R '^front_width$' --output-on-failure`. The test projects a synthetic head at two scales, checks the sign and magnitude of the width errors, and verifies that hair, ear and neck rows are excluded where appropriate. Its examples remain in `$build/Testing/width/`.
