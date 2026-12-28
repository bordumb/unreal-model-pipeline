# Separate jaw geometry from shading

Run this offline on a matched saved fit, requested conform, worn head and both posed heads. It does not open Unreal. Choose the four `jaw` windows in the [eye and jaw grid](../eyes/review.md) from the photographs before inspecting the candidate. Each outline window needs a visible skin edge against a neutral background, with no competing shoulder, hair or clothing edge.

```sh
PYTHONPATH=src:scripts LIKENESS_BACKEND=python .venv_mica/bin/python3 -B \
  -m likeness.diagnostics.jaw.fit "characters/$id" "$run/grid.json" "$run/jaw.json" \
  --candidate "$run/candidate/shape" --plot "$run/jaw.png"
```

The command verifies the source photos against `measured.json`. It reads `shape/cameras.json`, `head.npy`, `stands.json`, `wanted.bin`, `worn.npy`, `posed_front_head.bin` and `posed_side_head.bin`. Keep these from the same run. The optional candidate folder supplies only its own `head.npy` and `cameras.json`. The optional plot compares the fit with the candidate, or with the original posed head when no candidate is supplied. Teal traces the photograph. Orange traces mesh projections.

For each front row and profile column the diagnostic intersects projected skin triangles with the scanline at the exact pixel centre. The report gives the outermost intersection within each window, signed median, RMS and 10th–90th percentile residuals against the independent photographic edge. Positive width means wider. Positive profile means lower. A clipped or obstructed edge invalidates the comparison. A projection alone cannot establish what a new conform, pose or render will look like. Use the central shadow measurement in the eye and jaw comparison separately.

The fitter never reads these windows. It checks trustworthy jaw samples along outward normals for a single nearby colour transition with stable endpoints and agreement among at least three samples. A later local pass applies the signed evidence to visible skin only, with a 1.4 cm support radius and at most 1.4 mm displacement. It preserves the fitted cameras and the identity blend. Native timing records extraction under `solve.load` and displacement under `solve.jaw`. Final solver residuals still refer to the original measured outline. Check the photo independently, especially where the mask expanded around a blurred edge.

When the silhouette fits but a second chin line remains, [check the projected skin atlas](chin.md).
