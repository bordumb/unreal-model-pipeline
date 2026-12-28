# Check and repair local skin colour before rendering

Run this after the wearer, both calibrated poses and the head albedo are available. It uses the measured front and profile photographs and opens no Unreal session. Reserve a new folder under the ignored run directory.

```sh
out/cpp/refine_face --eye-detail "characters/$id" "$run/skin-tone"
```

- Open `front-unlit.png` and `side-unlit.png` alongside the measured photos. The tool projects the albedo with the posed skin mesh and UVs. Only skin labels participate in the comparison.
- The two `*-skin-flags.png` maps mark regions that differ from their surroundings more in the atlas than in the photo. Amber flags a lighter atlas patch, blue flags a darker one, and green flags a local colour mismatch without a large lightness difference. The comparison removes the broad residual over a roughly 1.25 cm scale. Tabs in `*-skin-flags.tsv` separate photo-grid bounds, area in pixels and mean local CIELAB differences in encoded 8-bit units. Larger regions appear first.
- The candidate in `skin.png` repairs local eyelid detail and pale skin behind the visible ear. A compact bright spot and its darker rim share a feathered mask. The measured photo guides colour inside the mask and the surrounding atlas supplies a small amount of its own tone. The eye opening keeps its exclusion margin.
- In profile, the measured ear outline and fitted camera identify the skin behind the ear. Only local lightness excess in the unlit atlas activates the repair. The ear hull and mask boundaries have a guard band. Filtering the correction suppresses individual hairs and pores in the photo while retaining detail already in the atlas. A missing or unsuitable profile ear outline leaves the patch untouched.
- Inspect `front-residual.png` and `side-residual.png`, then compare the candidate against the original projection before using it as the first Studio atlas. Generate from the uncorrected atlas once.

Flags can come from pose or silhouette differences and from light baked into either source. An ear flag over an occluded fold should be checked with the [ear report](../ears/report.md). The command writes a separate candidate atlas. Inspect the same region in Studio to decide whether it still needs a material correction or a geometry change.
