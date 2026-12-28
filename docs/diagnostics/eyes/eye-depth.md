# Check visible eye depth in profile

Run `python3 pipeline.py check "$id"` after a standard delivery. The automatic `eye-depth` check reads the latest verified profile and runs offline. For a focused repeat use `python3 pipeline.py check "$id" --only eye-depth`.

Open `eye-depth/depth.png`. The two ticks should touch the front of the visible eye opening and the bridge contour. The yellow line is the apparent separation in reference pixels. Inspect both the original and Studio. The solver measures the visible edge of the iris or sclera through the near eyelids. It excludes the far eye. A dark lash can still bias that edge.

Read `depth.json` alongside the [paired Studio landmarks](../shared/studio-pair.md).

- `forward_px` is the original gap minus the Studio gap. A positive value means the rendered eye sits too far forward relative to the nasal bridge. A negative value means it sits too far back.
- `brow_forward_px` repeats the calculation against the forehead outline at brow height. Compare the signs and magnitudes before changing geometry.
- `threshold_range_px` measures sensitivity across three colour thresholds relative to local skin. `rows` counts supported scan lines at the central threshold. The calculation takes the median across rows and uses the same grid in both images.
- `stable` requires the threshold range to be below 0.14 cm in projection and the two anchors to agree within 0.22 cm. This tests measurement stability. It does not certify likeness.

The check uses the fitted lateral camera and supports either profile direction. It requires a warm skin signal against a neutral backdrop, a visible eye opening and an intact brow and bridge contour. It stops if those features cannot be measured reliably. Inspect cosmetics, hair over the eye, tinted light, reflections and glasses manually. A projected distance does not establish absolute anatomical depth.

For a confirmed discrepancy, use the [bounded socket fit](../jaw/refine.md#isolate-socket-depth). Keep the front camera fixed and compare both views after conforming, posing and rebuilding the groom and lashes. Check the packed clearances and inspect the unlit eyelids. Repeat the measurement on the new Studio frame, since the eye position requested from the editor can differ from the delivered result.
