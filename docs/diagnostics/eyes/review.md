# Compare eyes, brows and jaw on the photo grid

Choose fixed crop boxes from the original photographs before comparing the two renders. Save the plan in your ignored run folder. Use two capture folders with matching cameras, image dimensions, exposure and scale. The offline command checks the measured photos and the available studio camera records. Supply the actual exposure in the plan because the images alone cannot verify it.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/eyes/review.py \
  --home "characters/$id" --before "$previous" --render "$render" \
  --plan "$run/grid.json" --out "$run/sheets"
```

The plan is JSON. Set `subject` to the sheet heading, `size` to the shared photo width and height, `times` to the integer capture multiplier, and `exposure` to the capture description. Each entry in `panels` has a file stem and a value of `[title, display_scale, rows]`. A row is `[view, label, [left, top, right, bottom]]`. Use `front` or `side`. Coordinates exclude the right and bottom edges. Keep every row on one sheet the same size. Include a stem in the optional `pairs` array for a two-column photo and final render sheet.

```json
{
  "subject": "Eye review",
  "size": [1000, 1200],
  "times": 6,
  "exposure": "Manual, 0 EV bias",
  "panels": {
    "eyes": ["Eye detail", 4, [
      ["front", "Image left", [300, 430, 460, 520]],
      ["side", "Profile", [190, 410, 350, 500]]
    ]]
  }
}
```

Use a new output folder. The report averages capture pixels to photo size using the [shared comparison](../shared/compare.md). Magnification repeats source pixels. The command writes one PNG per sheet and records source hashes, camera metadata, crop bounds and mean absolute RGB differences on the 0–255 scale in `measurements.json`. A lower error can reflect colour or shading alone.

## Optional jaw outline

Add a `jaw` object containing four rectangles in photo coordinates. Set `left` and `right` around opposite front jaw edges with identical top and bottom rows. Set `profile` across the visible underside of the chin. Set `shadow` inside the central front chin and upper neck, with room for adjacent skin.

`outline.png` traces the photo in teal and each render in orange. The first two rows measure a neutral gray background to warm skin transition. Leave at least 12 pixels of clear margin on both sides of the edge. The tool rejects missing or ambiguous transitions. Median width and downward displacement use half of the local red-minus-blue contrast. The report also records the result at 40% and 60% to check sensitivity. The last row marks the lowest mean CIELAB lightness inside the shadow window. A shift there can come from lighting or skin texture. It does not measure mesh depth.

If the central shadow splits into two lines, use the [unlit chin diagnostic](../jaw/chin.md) to check whether the atlas contains the extra line.

## Check a dark under-eye band or a bright inner corner

Compare the eye crops on the original photo grid, then check the unlit projection from the [chin diagnostic](../jaw/chin.md) for the same mark. If the projection contains the mark, test a skin correction first. Use the [lighting control](../shared/relight.md) and [lash check](lashes.md) when the mark appears only in the lit render.

Before the first render, use the [native skin-tone scan](../shared/skin-tone.md) to find baked highlights or dark flecks and to generate a candidate atlas directly from the calibrated photos.

```sh
out/cpp/refine_face --lids "$character" "$review" "$capture" "$run/lid-candidate" 1
```

The command reads the front and profile photos from the review, the matching Studio frames from the capture directory and the current shared head atlas. It limits the correction to feathered zones based on the measured lids. The eye mask and the hull of the measured lid points protect the opening, lash roots and lid edges. A low-pass correction avoids painting an extra crease. Inspect the original, before and after at the same crop and exposure before keeping the candidate. The command writes the candidate atlas and per-view residual images offline. Keep shadows present in the reference and check both views for spillover.
