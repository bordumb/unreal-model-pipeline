# Check for spokes and loose tips in a tied hairstyle

The native tied groom checks the sweep, undercoat, loose tips and bun wisps against the measured profile before clearance. It stops a strand at the last supported sample if it extends over labelled background more than 3.5 mm from the hair silhouette with no wearer behind it. The fit samples between control points and applies the cut once before pose export. Look for `tips clipped to photographed silhouette` in the hair log. Enabling the [lock colour fit](color.md) can make previously hidden tips easy to see.

Use a profile in which the tied mass and nape appear separately. Generate wearer depth for the same character and pose using [the packed coverage guide](groups.md). Keep the pose, camera and crop plan fixed when comparing versions. This reads the original photo, `shape/stands.json`, `shape/cameras.json`, `hair/Hair.glb`, `hair/Nape_<view>.glb` and the `far` depth array. It never opens Unreal.

Save a plan in `$run/plan.json`. This example uses an invented grid. Choose your rectangles from the original photo before comparing any output.

```json
{
  "view": "side",
  "crop": [0, 0, 320, 240],
  "regions": {"neck": [80, 115, 138, 206], "gap": [138, 115, 181, 206]},
  "bun": [184, 20, 284, 110],
  "straight": 0.9
}
```

Use integer original photo pixels in the order left, top, right, bottom, excluding the latter two. Enclose the attachment area in `bun`, away from loose strands. Include the expected free tips and all measurement regions in `crop`. Keep the test regions clear of the bun. Choose a straightness threshold between zero and one. A threshold of 0.9 means the projected chord must exceed 90% of the projected strand length.

```sh
PYTHONPATH=src:scripts LIKENESS_BACKEND=python .venv_mica/bin/python3 -B \
  -m likeness.diagnostics.hair.bridges "characters/$id" "$run/plan.json" "$run/depth.npz" "$run/bridges"
```

`bridges.png` shows a 3× nearest enlargement of the original photo beside a projection over the same image. Each path is the centerline of the packed three-sided tube. The tool samples within segments at most half a pixel apart and interpolates inverse depth. Only samples in front of the wearer count. Hair can still hide other hair.

- Red and orange paths start outside the bun and have a visible tip projecting inside it. Red marks straight paths and orange marks curved paths.
- Green paths stay out of the bun and its one-pixel margin. Circles mark visible tips inside the crop.
- Purple includes tips beyond the crop, tips behind the wearer, and ambiguous paths that cross the bun and leave it.

`bridges.json` lists each path once per intersected region. The same path can appear over skin and air or in multiple regions. The wearer depth sentinel of 100000 cm marks open air. The skin category includes any wearer surface. Inspect `graze` for paths with under one sampled pixel of visible length in the region. Review tips within one pixel of the bun boundary separately. Length is the full packed 3D path in millimeters. Width is the tube circumdiameter in millimeters and taper is tip width divided by root width. Each summary includes the 10th percentile, median and 90th percentile.

A projected connection cannot establish a physical joint. Check the [matched nape capture](nape.md) for visible wisps and [packed clearance](check.md) for collisions.

Add `--paths` to export every sampled strand's root-to-tip ring centers in `canonical_cm`. These XYZ coordinates use the fitted head's canonical frame after the inverse stand transform. Use this optional data for a separate 3D knot test. The width and length summaries always use physical packed dimensions before the inverse transform.
