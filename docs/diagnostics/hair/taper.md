# Check a short taper from temple to nape

Use a calibrated front and true profile. Keep the head, pose, exposure and measured photos fixed. Compare the original to the Studio render at photo resolution. A near-black temple with bright streaks may mean excessive overlap, a dark underlying skin map, or a highlight. Look for skin between neighbouring groups and check the upper hair separately.

## First fit

The portrait build runs the taper automatically in the photographic hair and coat stages. No character names, hand-drawn zones or shell flags select it. Use the normal native fit through skin and studio first. Preserve the pre-coat skin, body, look and hair directories under a new run in out before any feedback. For a rerun use the same pre-coat inputs, avoiding repeated corrections to already painted skin.

```sh
py=.venv_mica/bin/python3
export LIKENESS_PYTHON="$PWD/$py" LIKENESS_BUILD="$PWD/out/cpp"
cmake --build out/cpp --target likeness_cli taper_check optical_check -j4
out/cpp/optical_check 0
out/cpp/optical_check 1
out/cpp/taper_check --self-test
out/cpp/likeness stage hair "$id" --native-only --backend metal
"$py" src/likeness/diagnostics/hair/check.py "$id"
out/cpp/likeness stage coat-live "$id" --allow-editor --backend metal ROUNDS=4 TIMES=1
```

Finish eye and lash fitting, verify [packed clearance](check.md) again, import the groom with the queued helper, and calibrate gloss. Use [standard delivery](../shared/overall.md) for the final 6× review. Refit both hair and coat when changing the taper. Preserve the hair, nape for each pose, grain, atlas and lights of each checkpoint together.

## How it works

1. Project the fitted near ear and use its height and the photo's pixels per centimetre to bound the lower region. Measure distance from skin across the sideburn, above and behind the ear and down the neck. The grey backdrop is excluded.
2. In linear RGB, project each hair pixel onto the line between estimated hair and bare skin. Compare the red–blue component to reduce false positives from neutral glints. The output is a scalp **signal**, not an absolute transparency measurement. Metal and CPU evaluate the same integer neighbourhood filter. Unsupported observations use a sentinel. The filter requires coherent support within about 2 mm and retains local detail.
3. The native fitter projects the groom after the crown, fringe and temple fills. Root evidence contributes 45% of the taper strength and mean evidence along the curve contributes 55%. In regions with a clear grain direction, retain more length, reduce fibre width and steer the curve in the local scalp plane. Neighbouring fibres follow nearby dark ridges measured across the photographed grain within 1 mm. This lets them converge while preserving their own roots and depth. Weak grain receives more shortening and less steering. Protect long overhangs, open silhouettes and occluded roots. The opposite side uses mirrored profile evidence.
4. After steering, measure how much photographed hair is still uncovered near the ear and down toward the nape. The native `hair.taper.rim` step samples a fixed fan of curves about the observed flow at each eligible scalp site. Each accepted segment spends part of the local deficit according to its projected length and tapered width. Near the ear, tips may reach up to 2.3 mm beyond the hard hair label where the soft matte still supports hair. The front view vetoes visible spill onto bare skin. The two sides keep separate budgets. The normal packed checks still reject collisions in all poses.
5. The coat stage projects the accepted Hair.glb and Nape_side.glb at 4× per axis against the posed head. Smooth the measured obstruction over 1.15 mm. The solver estimates the minimum share of skin to retain beneath the groom. It caps the existing paint once so a parting that already shows enough skin stays open. The colour comes from the character’s corrected bare skin. No colour from the rendered hair is painted into gaps.
6. The feedback shots omit the groom. Where the packed strands explain darkness in the photo, reserve those UV samples against further darkening. The guard follows the same camera visibility and mirroring as the backing. Existing ear and brow guards still apply.

For a full fit, finish hair and verify clearance before running coat. Missing packed meshes leave the backing unchanged. Never reuse a groom with a different pose. Refit the coat from the pre-coat atlas when evaluating a different groom.

Geometry fitting excludes tied, cropped and coiled grooms. The backing solver is independent of this geometry choice. It needs a matching packed groom, a true side view, visible skin mixed with darker hair and sufficient reliable observations. A cropped style keeps its dedicated final skin protection. The solver leaves unsupported regions alone. Silver hair, similar skin and hair colours, and unseen or asymmetric hairlines need review.

### How the backing estimate works

The C++ and Metal paths use the same fixed-point functions in `cpp/photos/lower.inc`. The filtered signal estimates the square root of the visible skin fraction in linear light. For local strand coverage `c`, approximate transmission as `max(1/8, (1-c) × (1-c/2))`. The second factor approximates shadowing under roots. Divide the squared signal by transmission and cap the result at `(460 + 500c)/1024`. This empirical limit preserves extra backing under sparse fibres. A weak signal gives no correction. The feedback guard increases with both the skin share and measured coverage. A flat brightness threshold does not enter this calculation.

The GPU operation is `hair.taper.backing`. The optical test compares all 66,049 combinations of a 257 × 257 evidence and coverage grid, checks monotonicity and tests missing support and the sparse limit. Device parity for this calculation does not guarantee an identical renderer or a good fit for every hairstyle.

## Check the paint between strands

Run `python3 pipeline.py check "$id" --only backing` for the targeted check. This also runs the unlit skin projection. In `backing/backing.png` the three panels show the original profile, unlit paint and the same paint with dark gaps in orange. The native tool reprojects the current packed hair and moving nape against the posed head at 4× per axis. It counts pixels within the measured lower band where at least half the samples see through the groom. Zero values in the unlit projection are excluded as possible missing data.

In `coverage.png`, read the four panes from left to right. The original is followed by visible scalp sample sites in green, projected strand coverage in greyscale and deficient areas in orange. Green dots indicate possible sites, not exported roots. `missing_fibre_pixels` in `backing.json` counts orange pixels in this crop where smoothed reference hair exceeds 60%, smoothed packed coverage is under 12% and the unlit projection is valid. Compare at the same resolution.

Check `ear_rim` in `taper/profile.json` against actual Studio frames. It includes dense photographed hair within the projected ear hull expanded by 7 mm. After smoothing with a 0.65 mm sigma, count pixels over 24 grey levels brighter or darker than the original, and compare mean absolute error. A fall in missing pixels with a rise in dark pixels can mean too much fill. Check pose alignment, lighting and the full crop before accepting. Ignore the measurements if the region has zero pixels.

`backing.json` records observed pixels, gaps, mean gap colour and the count below 64/255 in unlit greyscale. This is a descriptive cut for inspection. Never use it as a universal skin-tone threshold or automatically lighten a dark scalp. Inspect adjacent bare skin, hair pigment, the matched reference and the lit result. If gaps in the geometry expose hair-coloured paint, changing strand spacing alone cannot reproduce the photographed taper.

## Read the reports

In the hair run's printed trace path, open `diagnostics/hair/lower.png` and `lower.json`. Left is scalp evidence. Middle and right show estimated projected strand coverage before and after fitting. The report counts all adjusted fibres under `affected` and those with steering strength above 0.2 under `guided`. Yellow is high and purple low. Values precede collision repair and exclude painted coverage. See `hair.taper.filter` for kernel timing and `hair.taper` for the geometry step. In the coat trace, `hair.projection.side` confirms the packed meshes were measured. A skipped fit produces no taper panel.

Compare any two matched Studio reviews with the same source images and calibrated geometry. The output directory must be new.

```sh
out/cpp/taper_check "characters/$id" "$previous" "$current" "out/$id/taper-review"
```

Both input directories must contain `images/profile/studio.png`. The tool reads the original through the current measured photo path. In `bands.png` the darkest grey is the temple, middle grey covers the upper and rear ear region, and light grey the nape. Black is unmeasured. `profile.json` reports the support count and mean absolute RGB error in 8-bit steps per region. It also reports the following measures for `original`, `before` and `after`. Use the same pixels in all three frames, weighted by reference direction strength of at least 0.35.

- `direction_deg` measures the acute angle between strand axes. Lower is closer. Weak or absent rendered flow blends toward the chance value of 45°.
- `coherence` measures local directional agreement. A perfect comb can score too high. Compare with the original.
- `fine_contrast` and `group_contrast` measure mean absolute greyscale differences between successive Gaussian scales of 0.2, 0.65 and 1.8 mm. The finest blur has a 0.45 px minimum. The broader band estimates contrast between locks, without counting physical hairs.
- `continuity` measures the fraction of dark fine ridges that stay dark 1.05 mm in both directions along the reference axis. A ridge starts at three grey levels of contrast and must exceed one level at both ends. Check `ridge_weight` too. A few isolated lines can score highly. Missing continuity means there were no eligible ridges.

The synthetic self-test compares stripes, dots, a perpendicular pattern and flat colour. Review `profile.png` for clumping, hard edges, bald holes and ear occlusion. Differences in lighting, registration and pigment can affect the error. Check the [whole Studio pair](../shared/studio-pair.md) and [outdoor view](../shared/overall.md) before accepting a fit.

To check determinism, repeat the same native hair command from identical inputs. Compare SHA-256 of every hair file, including the posed meshes and grain maps, and compare the two lower reports. The filter probe also tests CPU versus Metal across multiple neighbourhood sizes, masked pixels and a single bright fleck. Cross-device equality of the entire pipeline is a separate question.

## Regression to watch for

Over-removing paint can leave a bare strip despite plausible projected coverage. Shortening every fibre aggressively can leave grey stippling above the ear. In one matched comparison, temple RGB error fell from 42.86 to 36.04 while continuity dropped from 45% to 37% against 56% in the photo. Inspect the transition and the whole head at the same scale before accepting a lower colour error. Check both the ear edge and nape for gaps, and the front for changes in coverage.
