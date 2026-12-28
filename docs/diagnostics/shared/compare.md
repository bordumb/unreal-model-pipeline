# Compare two renders at photo size

Build the comparison once with `cmake --build out/cpp --target compare_check -j 4` in a configured portrait-metal build. The standard character audit runs the comparison automatically when two matching reviews are available. The command below runs it independently on existing captures.

Use raw front and side PNGs from two runs using the same source photos and framing. Set `previous` to the earlier capture directory. Cropping is independent of the lighting and the character's name.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/shared/compare.py "$id" \
  --before "$previous" --render "$render" --out "$run/regions"
```

The Python entry point launches the native CPU comparison. The `compare.cpu` timing includes source verification, loading, region measurement and writing the sheets. The older eye and hair tools call the same area resampler through a private binary stream, keeping Unreal OpenCV isolated from the Python process. Run `ctest --test-dir out/cpp -R compare_regions` to check mirrored crops, clipping, unsigned colour differences and framing rejection.

The output directory must be new. The command accepts `front.png` and `side.png` or matching `render_` files. It reduces the two captures to the original resolution by averaging the pixels in each area. Each panel keeps the same coordinates across the reference, previous and current render.

Start with `front_full.png` and `side_full.png`. The remaining sheets follow the labels available in the measured photos. The `chin` panel includes both jaw arcs and the tip. Compare the profile and front with the [chin diagnostic](../jaw/chin.md) to distinguish a baked stripe from the actual jaw outline. `eye_brow_0` is the leftmost eye in the image. Ear suffixes follow the source landmark names. The direction from the ear towards the nose selects the temple and the opposite direction selects the nape. Profile crops work best for the nape. A crop may include the background or an occluded feature.

`rgb_mae.json` gives the pixel bounds and mean absolute RGB difference per channel from the reference, on a scale of 0–255. Lower is closer in colour and alignment. A darker shadow can lower the error even when it is painted into the skin. Check [the unlit colour and geometry](../ears/report.md) before drawing conclusions. Use the whole-image scorecard to check other changes.

```sh
.venv_mica/bin/python3 src/likeness/score/card.py \
  --view front "$front_photo" "$render/front.png" \
  --view side "$side_photo" "$render/side.png" --out "$run/score"
```

Set `front_photo` and `side_photo` to the original images. A nonzero exit can mean the visual thresholds failed. Inspect the score JSON and the labelled overlays.
