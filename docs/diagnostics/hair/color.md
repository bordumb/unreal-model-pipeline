# Colour variation between locks

Run the [full audit](../shared/audit.md) after delivery. The first numbered review is enough. To investigate colour alone, run the following from the repository root.

```sh
python3 pipeline.py check "$id" --only hair-color
```

Open `hair-color/hair-color.png` in the run gallery. The first two columns show the original and Studio. Gold on the maps means lighter than neighbouring locks, blue means darker. Grey means little difference. Both maps use the same scale, saturating at ±10 L*. Black gaps have no measurement. Check the photo mask before treating a gap as missing hair. Use the [Outdoors surface review](../shared/outdoors.md) for an isolated light strip inside a lock.

## Automatic fitting

The portrait command imports the groom before running `gloss-live`. During its existing Studio captures, the [C++ fitter](../../../cpp/look/lock_colour.hpp) compares linearised RGB on the measured hair interior. It uses the average log error for tint and the component of local error aligned with signed strand grain for lock contrast. The fit also adjusts light scattering. A smooth exposure change alone should leave the local correction neutral.

The fitter needs a visible hair interior, valid projected depth and measurable grain. At or below 0.15 reference brightness, allow the correction when at least half the supported samples and at least 1 cm² have peak channel values from 16 through 244, the mean source channels span at least four code values and the mean log errors differ by at least 0.20 across channels. This recovers a consistent tint in dark hair without amplifying near-black noise. At low exposure the fit removes the common log error before adjusting channel ratios, leaving overall brightness to gloss. In the gloss log, check for `active 1` on each supported view. Low-signal or featureless views retain the earlier gloss path. Explicit grey ratios keep the silver solver. The native CPU fit records `gloss.lock_colour.cpu` within `gloss.adjust`. Unreal evaluates the material on the GPU.

With two or more fitting rounds, active views also produce `look/locks_<view>.png`. Red stores the signed change in local brightness and green stores confidence. The map removes broad illumination, excludes the silhouette and fades along the sampling boundary. It contains no source RGB. The material samples the map using the groom's existing object-space coordinates and depth checks. The fitted field stays off during estimation. For resolved dark hair, the C++ fitter also sends the remaining mean signed contrast slope to `LockSheen`. The response ramps from zero at 0.25 to full at 0.75. The Unreal shader uses the signed field to modulate specular highlights and the Studio shadow correction. Outdoor shadow lift stays at zero. No extra light or capture is required. Delivery reimports the material, includes the active maps in the manifest and requires the corresponding Unreal textures. The outdoor view uses shared settings. Lashes and beards receive none of the scalp colour adjustments.

To revisit an existing fit with unchanged geometry, first import the current strand material, then run the native fit, standard delivery and audit from the repository root with the local environment configured.

```sh
.venv_mica/bin/python3 src/likeness/ue.py strands "$id"
out/cpp/likeness stage gloss-live "$id" --backend metal --allow-editor
python3 pipeline.py deliver "$id"
python3 pipeline.py check "$id"
```

## What to change

- **Overall colour** — Compare median L* (lightness) and b* (positive toward yellow). When both dark and light swatches shift by similar amounts, check the overall hair material and Studio exposure.
- **Streak strength** — Compare the spread of local differences. A narrower Studio spread with a similar median means that light and dark groups have blended together. Inspect variation between locks before changing the entire base colour. The JSON also reports a* and b* variation for streaks of similar lightness.
- **Placement** — Look at the maps and paired swatches. If Studio has comparable contrast but the wrong locks are bright, check [lock direction and coverage](groups.md) and camera alignment. The reference selects the locations for both sets of swatches. A shifted highlight can reduce their separation.

The maps measure visible colour under the photographed and rendered lighting. Shadows, exposed scalp, missing strands and gloss can all change it. Use [lighting controls](../shared/relight.md) to investigate the cause. The native fitter applies the correction before packaging. The audit never modifies a saved package. It reports `FAIL` if either supported view loses a substantial tint or lock contrast, and still writes the metrics and maps. Other results require visual review.

- `lost_tint` compares median a* and b* projected onto the original hue. At reference chroma of at least 3, flag a loss of at least 2 units when less than half the reference chroma remains along that hue.
- `lost_contrast` requires directional support and a reference L* span of at least 5. Flag a drop of at least 2 units when less than 70% of the reference span remains.

These are regression thresholds for rendered appearance. They do not identify pigment independently of lighting or prove the correct locks are in the right places.

## Silver curls

Both `python3 pipeline.py apply "$id"` and the narrower `apply "$id" --hair-color` regenerate strand colours when `hair_traits.graying.ratio` is positive. Zero keeps the fitted pigment. The fraction comes from the recipe. A bright reflection alone cannot establish how many grey hairs a person has.

For coily hair with `temples` or `salt_and_pepper` distribution, [the groom](../../../cpp/hair/comb.cpp) scores narrow, neutral highlights above the surrounding hair in both photos. It uses visible points on the retained curves after clearance, with lower weight for mirrored observations. A seeded ranking mixes this evidence with nearby roots and an optional temple preference. Whole curls keep the same pigment in every pose. The backing stays dark. `uniform` retains even placement. For coily hair with a positive grey fraction, Studio uses five feedback captures by default. The first three fit scatter to the median brightness. The final two hold the base fixed and refine the silver response against the bright end of the same photo histogram. The shader applies this extra scattering only to light scalp strands. The beard has its own response. Check the `Photo silver` count in the hair log and inspect the two Studio views.

## Beard colour

When the package includes a 3D beard, the same check measures the lateral beard in both Studio views. It samples from the outer jaw towards the mouth corners, selecting the visible side in profile, and uses the upper cheek as a lighting control. The masks use the original landmarks in both images. `beard.original` and `beard.studio` contain median L*, upper-cheek L*, the fraction at least 14 L* below the cheek and the fraction of fine neutral highlights. These are appearance measurements. A shadow can also make skin look dark.

The check flags a loss of over 3 L* that also darkens relative to the cheek by over 3 L* or adds more than 12 percentage points of dark area. It also flags that much new dark area with fewer than half the neutral highlights when the photo contains at least 2%. Insufficient samples remain unscored.

Use `apply "$id" --hair-color` to regrow a configured beard. The [native grower](../../../cpp/hair/beard.cpp) reduces the length of isolated cheek fibres and favours silver where narrow neutral highlights support it. The shader keeps facial hair independent of scalp gloss and scatter. For width issues, start with the [jaw fit](../jaw/front.md#jaw-width-with-a-beard).

## How to read hair-color.json

The [native check](../../../src/likeness/diagnostics/hair/hair-color.check.mm) validates the review, both photo grids and the source images with the same reader as the fibre diagnostic. It samples the measured hair interior, using the fitted camera distance and zoom for approximate centimetres. It smooths CIELAB colour at 0.05 cm, finds local direction from the colour gradients in each image and averages five samples along a 0.36 cm segment. Each segment is compared with the mean of the two parallel segments 0.28 cm to either side.

- `original_lab` and `studio_lab` are median L*, a*, b* in the interior. `delta_lab` is Studio minus original.
- `*_streak_span_lab` gives the 90th minus 10th percentile of those signed local differences. Both images use the original's directional support (coherence above 0.40). Flat Studio regions remain in the measurement.
- `light_groups` and `dark_groups` give median colours at the top and bottom tenths of the original local L* differences. Swatches require both lighter and darker groups. `placement_r` is the pixelwise correlation of the signed L* differences when both have measurable variation.
- Below 10 pixels per cm or 1 cm² of usable interior, the view reports `insufficient_hair_or_resolution`. With less than 1 cm² of directional support, `insufficient_flow` retains the overall colour only. Pixel counts describe image coverage.

- On dark hair (original median L* up to 35), `silver_detail` compares neutral highlights in the same mask. A sample must be at least 12 L* above the original median, 6 L* above its local mean and at most 8 units of chroma. `local_density_mae` compares highlight fractions smoothed at 0.30 cm. The fractions measure visible pixels, not the number of silver strands.
- With at least 2% reference support, the check flags a median rise of 3 L* or more, or a loss of more than half the flecks by at least two percentage points. Inspect the maps and lighting as well. Reflections can resemble pigment.

- `original_highlight_l` and `studio_highlight_l` combine the 98th, 99.5th and 99.9th percentiles of unsmoothed L* with weights 30%, 50% and 20%. This lets the audit catch washed-out bright curls even when the median is correct. `overbright` flags an increase over 6 L* in the combination or over 9 L* at the 99.5th percentile. The fitter uses the same quantiles on square-root linear luminance. The audit measures the final Studio image independently. Bright reflections also count.
