# Audit one-shot readiness before rendering in Unreal

Run the offline native preflight audit after `solve`, `skin` and `hair` to forecast silhouette accuracy, temple or hairline holes, unmatted silver hair, UV texture anomalies and outdoor specular shine risk before launching an Unreal capture.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/shared/preflight.py "$id" "$run" --backend metal
```

The command opens **no Unreal session**. All geometry rasterization, glTF tube decoding, matting checks and UV measurements execute in the native `out/cpp/preflight` binary (`cpu` or `metal` backend, defaulting to `metal` on macOS). The output path must be a fresh directory under `out/`.

## Inputs and units

`preflight` reads `measured.json`, `shape/cameras.json`, `shape/stands.json`, posed meshes (`shape/posed_*`), optional `light/skin.png` and `light/body.png`, optional `hair/*.glb` and `hair/grain_*.png`, and `recipe.json`.

- `silver_bleed_cm2` (`cm²`): connected neutral/achromatic fibrous hair (`silver_support`) outside the facial feature guard that remains unmatted (`cover < 0.35`). Positive bleed bakes 2D grey hair onto `skin.png` and trims 3D temple fibres.
- `geometric_holes_px` (`px`, original photo grid): foreground pixels with clear wall contrast where neither the posed 3D mesh nor packed 3D hair tubes cover the background (such as an air gap between outer crown strands and the temple).
- `wall_camouflage_px` (`px`): outer 1–14 px rim pixels where high-contrast photo hair renders within 12 sRGB levels of the grey backdrop (`#787878`), triggering hole flags in `stage score`.
- `worst_outline_px` and `outline_zones_px` (`px`): median signed boundary offset per region (`top of the head`, `face`, `jaw and neck`, `shoulder`, left and right). Positive means the 3D composite extends outside the photo silhouette.
- `bright_blocker_tubes` (count): wide undercoat core tubes (`> 0.28 mm` diameter) whose vertex albedo exceeds `0.22` linear luminance. Undercoat blockers must stay dark so they do not show through fine surface fibres.
- `hair_albedo_correlation` (`-1` to `1`): Pearson correlation between reference hair luminance and projected strand pigment across dense hair pixels.
- `skin` metrics: `uv_hotspots_px` (bare-face UV texels with anomalous positive log-ratio spikes), `chest_crop_step_srgb` (99.5th-percentile local sRGB gradient across the lower neck/chest in profile), `photo_shine_ratio` (95th-percentile forehead/nose over median cheek linear luminance), `photo_wrinkle_relief` (75th-percentile forehead band-pass relief in 8-bit luma steps), `effective_roughness_ui` (`0.83 × skin.roughness`), and `shine_risk`.

## Outputs and limitations

Writes `preflight.json`, `preflight_front.png` and (when a profile view exists) `preflight_side.png` into `$run`. Each PNG shows three panels on the original photo grid:

1. **Reference + Unmatted Silver** — original photo with unmatted silver hair highlighted in cyan.
2. **Offline 3D Wearer + Groom Preview** — posed 3D skin and body textures composited with 4× supersampled vertex-coloured hair tubes and grain contrast.
3. **Pre-Render Faults** — geometric holes in red, silhouette overshoots/undershoots in orange/cyan, wall-camouflage rim pixels in magenta, and unmatted silver in yellow.

## Short coils

The main check also writes `coils_front.png` and `coils_side.png` for untied coily grooms. Each sheet shows the reference, projected hair coverage and marked regions. White in the middle panel means a strand covers the head. This uses the actual geometry in front of the posed skin, independent of how dark the texture is.

- Red marks a dense region with under 65% local coverage, measured at a 2 mm smoothing scale at least 4.5 mm inside the hair mask. A connected patch over 0.5 cm² adds a preflight issue. The front hair mask includes possible silver hairs, so check the actual boundary in the reference.
- Gold marks a weak fringe where the photo shows fine curl texture. Blue marks projected hair extending into likely bare skin. Both are review cues. Compare the two cameras before moving roots. If there is too little contrast, the report sets `contrast_available` to false and skips both cues.
- Compare `views.front.coils` and `views.side.coils` in `preflight.json` on the same fitted cameras. Areas are image-plane estimates in cm². They do not measure physical scalp surface area.

Run `python3 pipeline.py apply "$id" --scalp` to rebuild with the [photo-supported coil fit](../hair/scalp.md). Inspect the real Studio and Outdoors views after fitting. The offline preview estimates diffuse colour and cannot predict specular reflections or sun shadows.

For a visible double line under the chin, [check the projected atlas](../jaw/chin.md) before changing geometry or lighting.
