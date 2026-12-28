# Compare dark hair and loose texture below a bun

## Automatic groom correction

For tied hair the native groom stage samples the knot, exposed neck and neutral background in the fitted profile. Look for `nape: wall` and the two `nape layer` counts. The older transmission calculation required the bun to be at most one fifth as bright as the background. For lighter hair the solver projects the colour onto the measured hair-to-background or hair-to-skin line in linear RGB. It rejects noisy or ambiguous separation and uses the same depth checks, short tapered tips and undercoat removal as for dark hair. Keep both wearer and garment checks on. A passing collision check says nothing about a straight lock across visible background.

Compare the `*_bun_gap.png` crop in the standard paired audit. Look for the gap above the neck, a falloff into fine strands and no tight diagonal connecting the lowest roots to the bun. Confirm that the bun itself keeps its outline. An unavailable side view, occluded neck or similar hair and wall colours can leave the fit inconclusive.

## Optional dark hair measurement

Choose rectangles from the original profile before inspecting a candidate. Keep the same camera, pose, exposure and plan for every capture. This runs offline. It needs a dark groom on a distinctly brighter background.

```sh
PYTHONPATH=src:scripts .venv_mica/bin/python3 -B -m likeness.diagnostics.hair.nape \
  "characters/$id" "$render" "$run/nape-plan.json" "$run/nape"
```

The JSON plan contains a view name (`view`), integer capture multiplier (`times`), a display rectangle (`crop`) and three control rectangles. Place `dark` inside solid hair, `wall` in nearby open background and `bare` on clean neck skin. Set `regions` to a dictionary of named scan rectangles. Include skin, the neck edge, the open approach to the bun and the bun itself. Use rectangles of the form `[left, top, right, bottom]` in original photo pixels, excluding right and bottom. Leave clear background or skin below each transition.

The tool reads the verified photograph and the capture in the [shared layout](../shared/compare.md). It area-averages the capture to photo size. No registration or colour correction is applied. A new output folder receives `nape.png`, `metrics.json`, and full-grid binary PNGs named `photo_dense`, `render_dense`, `photo_ridge` and `render_ridge`.

Cyan marks pixels below the midpoint of the photograph's median dark and wall CIELAB lightness. For every column the report finds the lowest run of at least four such pixels. Larger y values mean lower coverage. Compare the median end at 40%, 50% and 60% of the same contrast. Inspect missing and clipped column counts before comparing runs. If the skin or wall controls drift, check exposure and shadows first.

Gold marks faint dark ridges at least five pixels from dense coverage. Pixel counts are texture evidence only. The unsigned gradient-derived axis runs clockwise from image right, modulo 180 degrees. It is omitted below 30 samples or with coherence at most 0.4. Skin edges can dominate it. Shadows and paint can also look dark, so verify suspected overdraw using the [projected groom](check.md).
