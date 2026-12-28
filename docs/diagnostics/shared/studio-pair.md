# Match a fitted character to both photographs

Start at the pipeline repository root. Set `id` to the character directory name. See [setup](../../setup.md) for the portrait-metal build. Use the shared editor queue. The character needs a current measured front and side, fitted head and body, two posed meshes, calibrated skin and lamps, eyes, groom and matching imported assets. Keep all trial files under ignored `out/`.

Use `python3 pipeline.py check "$id"` for the complete offline review. A targeted `--only studio` reuses the latest matched package. The C++ regions executable computes four similarities and the 106-point landmarks using the local ONNX models. The Python launcher schedules the native scorecard and collects the report. The separate front and profile sensitivity probes evaluate independent image regions concurrently and write them in fixed grid order. Inference spans overlap, so use the wall times in the audit report to compare runs.

## Establish the baseline

Save the current recipe, shape, look, light and hair directories together under a new run folder. Keep the initial atlas from before any feedback. Run [preflight](preflight.md), [skin tone](skin-tone.md) and [packed clearance](../hair/check.md). Inspect the projected atlas, the measured photographs and the preflight overlays. For a cropped scalp, review the ear, stubble and nape together. A bright patch can come from missing fibres, the diffuse colour or lighting.

To score a capture that already has `images/front/studio.png` and `images/profile/studio.png`, omit `--shoot`. The command writes `likeness.json`, `scorecard.log` and the native scorecard under the run folder. It reads both originals from the character's measured photo paths. Use a fresh directory for each new capture.

```sh
run="out/$id/studio_check_01"
.venv_mica/bin/python3 src/likeness/diagnostics/shared/studio_pair.py "$id" "$run" --shoot --times 2
```

A failed native scorecard returns a nonzero status. Inspect its logged reasons and the two captured images. The independent likeness report uses the existing photo checker on each view against its matching original, then on the two Studio renders against each other. The fourth row measures the originals against each other. A 90-degree change can lower this last value substantially. It is a control, and none of the four values should be averaged together. Use the same cameras, resolution, detector and exposure for each trial. Confirm shortlisted results at 6×.

## Diagnose and rerender

After any change to the projected ear colour, compare the [ear report](../ears/report.md) to the same fitted head with its earlier atlas. If the reference helix left a red band on a close crop, try `out/cpp/refine_face --crop-rim "$home" "$review" "$run" "$run/rim" 1`. This compares the affected band to nearby scalp behind the ear. Review the residual before applying it. A large skin tone gradient or a misregistered ear can leave a pale strip here. A missing contour needs a geometry check.

The capture check also saves the four landmark arrays in `pair.marks` in the order expected by `refine_face`. When comparing a capture to an existing review, confirm the source photos, pose and camera calibration match. Keep the crop and exposure fixed.

For a close buzz cut with measured `hair_traits.crop_mm` between 0.4 and 3, try each of the following independently. Both require a new candidate folder. Use the outline fit only with a full profile on a uniform background. Check that no hat, stray hair or foreground object crosses the silhouette.

```sh
home="characters/$id"
out/cpp/refine_face --crop "$home" "$review" "$run" "$run/crop-tone" 1
out/cpp/refine_face --crop-outline "$home" "$run/pair.marks" "$review" "$run" "$run/crop-shape" .85
```

The first estimates broad scalp colour through short fibres and uses the measured ear boundary to restrict posterior corrections. Check for a remaining bright rim and lost skin detail. The second extends the [profile shape workflow](../jaw/refine.md) with bounded crown and face adjustments from the matched side silhouettes. It also fits the jaw, sockets and ear registration. Inspect both views for changes to the forehead, nose and lid clearance. Rebuild the dependent meshes and check them before judging the result. Neither candidate changes the character until applied.

- Inspect the [ear folds](../ears/report.md) and [jaw fit](../jaw/refine.md) first. After a mesh change, reapply the head, regenerate bones and posed meshes, regenerate lashes and hair, and rerun clearance before importing the groom. Verify the realized contour on the newly posed head.
- Check [eye windows](../eyes/review.md), [lash projection](../eyes/lashes.md) and [constant-colour controls](relight.md). A mark that persists on a uniform head needs a lighting or geometry investigation. A mark visible in the unlit texture needs an atlas check.
- When profile facial hair lies flat, compare the front mask to the profile silhouette. The native adaptive beard stage measures consecutive dark pixels immediately beyond visible skin. Use the packed profile depth convention, where the background is stored as a large finite value. Verify a changed GLB and rerun wearer clearance. Do not relax the lip or collision guards.
- Fit a single shared material with `out/cpp/refine_face "characters/$id" "$review" "$run" "$candidate" 1`. Use a review containing the matching original images and a new candidate directory. Save the input atlas, inspect both residuals, then try the candidate as `light/skin.png`. Compare against the previous pair and check the unlit atlas for newly baked creases. Keep the entire matching set of inputs for each candidate.
- Show the original beside each Studio view. Record the three scores, visible regressions, native failures and changed inputs. If the same change stalls, move to the next measured issue. Revert rejected inputs together and reimport any changed meshes. End the session with `.venv_mica/bin/python3 src/likeness/ue.py stop` from the project that launched it.

## Identify which region deserves a new render

If the paired scores stall, use the CPU probe in a portrait build with the native photo check enabled. It uses the installed models and takes the matched original, its Studio view, and the opposite Studio view. Give it the measured photos at camera resolution. Use the small Studio files, without captions. Do this after checking camera registration.

```sh
cmake --build out/cpp --target regions -j 4
front="$run/images/front/studio.png"
profile="$run/images/profile/studio.png"
out/cpp/regions "$review/images/profile/original.png" "$profile" "$front" > "$run/profile-regions.txt"
out/cpp/regions "$review/images/front/original.png" "$front" "$profile" > "$run/front-regions.txt"
tail -n +4 "$run/profile-regions.txt" | sort -k6,6nr | head
```

The native control line gives the two baseline cosines. Compare them against the corresponding entries from the official checker before interpreting the scan. Slight JPEG decoder differences are possible. Columns 1–3 are a centre and radius in source pixels. Column 4 measures average absolute channel error. Columns 5 and 6 estimate sensitivity to improving this area for the matching photo and the other rendered angle respectively. Higher positive values in both suggest a useful place to inspect.

The probe blends a feathered portion of the original into a temporary buffer in memory, then reruns detection and recognition. It writes numbers only. This is a sensitivity experiment. Only complete unmodified Unreal captures qualify for acceptance. Overlapping windows, landmark movement and changes in detector alignment mean the differences cannot be added or interpreted as predicted gains. Check the [ear maps](../ears/report.md) or [lid and brow crops](../eyes/review.md) before altering geometry or colour.

A profile lid can be much shorter than its brow. If a lid-only mask misses the brow, use the corresponding 106-point arch and visible lid together. Try `out/cpp/refine_face --orbit "$home" "$review" "$run" "$run/orbit" 1` and inspect both residual maps. This generates a candidate shared texture with the eye opening excluded. Recheck front and profile after fitting. Never use a projected skin treatment to correct iris geometry.

## Reproduce the close-crop and moustache fit

For a short scalp with a dark moustache, start with the measured crop length and adaptive beard length enabled. Regenerate native hair before importing the packed geometry. Stock recipe settings remain appropriate for a different hairstyle. Preserve a complete working checkpoint before applying feedback.

The successful sequence for matching the two individual pictures was as follows. It still missed the cross-view threshold. Gains are recorded to make the trial reproducible, not as defaults for other faces.

1. Apply the shared skin correction with gain 1, capture again, then try 1.25 on the new residual. Stop when the matched image errors plateau. Use the exact head and cameras corresponding to each capture.
2. Fit the short crop with `--crop` at gain 1.35 on that subject. Check behind the ear. A broad residual corrected the pale region. A separate rim correction left a narrow pale strip, so it was excluded.
3. On a fresh Studio pair try `--orbit` once at gain 1. Project the brow and lid together. Inspect both views before repeating. Repeating the correction on this subject raised local eye error without improving the pair.
4. Check the lateral moustache silhouette against the skin depth. The native adaptive beard samples pigment from the visible tuft outside the skin boundary, with an interior margin to avoid the backdrop. Verify the imported beard triangle count and check the actual hair from both angles.
5. With the current shared atlas and the latest matched capture, run the following once. The landmark hull restricts the update to the nose. Check the nostril for an artificial shadow and the beard boundary for a dark imprint. Use the same measured originals throughout.

```sh
out/cpp/refine_face --nose "$home" "$review" "$run" "$run/nose" 1.1
```

Save the previous texture before copying a candidate to `light/skin.png`. The next Studio job reads that texture. Rebuild and reimport geometry only if it changed. Compare the actual PASS fields because a value just below the threshold may round up in the display. Preserve the complete matching shape, hair, light, look and recipe together with both Studio files and all reports. A separate unlit, alternate-light and garment review remains necessary before delivery.

## Cross-view controls

Test the matching photo and the opposite Studio view separately. Use an unused three-quarter reference as an additional check on both Studio images when available. Compare the same pair of cameras in any existing approved lighting controls before editing the rig. Never substitute another angle for the profile or relax the identity rule.

A diagnostic trial using the union of the front and side lamp positions with averaged strengths and sky reduced all three similarities on the close-crop subject. The calibrated per-view levels and masks had remained in place. Restore the matched lamps as a set with the fitted levels and masks when rejecting a lighting experiment. A shared lamp arrangement alone does not guarantee equivalent illumination.

For a repeatability test, regenerate the native groom, verify the saved packed meshes against the reference checkpoint and import the matching assets. Capture again at the same supersampling. Use `cmp` on both final Studio files and inspect the fresh score report. Equal input files alone do not establish repeatability of the editor capture.

### Separate detector drift from a poor fit

Build the native regions target and check both directions. Use a verified review with the same originals as the current capture.

```sh
cmake --build out/cpp --target regions
for a in front profile; do
  b=front
  if [ "$a" = front ]; then b=profile; fi
  out/cpp/regions "$review/images/$a/original.png" "$run/images/$a/studio.png" \
    "$run/images/$b/studio.png" --alignment | tee "$run/$a-alignment.txt"
done
```

The control uses independent detector crops. The last line holds the current view's transform at the one from its measured photo and leaves the opposite view alone. This is a sensitivity test only. Keep the real capture and its normal detector results for all acceptance decisions. On the close-crop subject a six-pixel mouth anchor difference and 1.76° profile rotation difference explained only 0.016 of the cross-view gap. The forced crop also reduced same-view similarity. In that case inspect the actual features and silhouette before adjusting the camera.

### Isolate groom and material changes

After a native hair build, run the packed wearer check. A changed root distribution can move fibres between the static mesh and the neck meshes, even with the same total count. Import all poses with one queued job before comparing.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/hair/check.py "$id" &&
.venv_mica/bin/python3 src/likeness/ue.py strands "$id"
```

On a close crop with a thick moustache, adding a second layer of 350 upper lip fibres to the measured overhang filled a visible gap but darkened the moustache and produced a wedge. Restore the original geometry when this happens. Repeating an already fitted nose update reduced profile similarity from 0.803 to 0.78 despite a small gain across views. Apply that adjustment once, then inspect the nasal wing and nostril under the same light. Retain a complete passing checkpoint before trying a second iteration.

### Interpret conflicting results

When only the profile uses zero ambient fill, compare a trial with the front fill coefficient and hold the direct lamps and pose fixed. Check local eye error, skin colour and cross-view identity before keeping it. In one close-crop comparison the profile match rose from 0.806 to 0.815 but eye error rose from 0.393 to 0.435, colour error rose from 5.485 to 6.614 and pair similarity fell from 0.516 to 0.508. Restore the saved lamps when the local checks regress. A photo pair below the requested threshold is evidence of a difficult baseline, not a mathematical limit on the renders. Keep the failed comparison visible.

### Diagnose a stubborn cross-view gap

Use the real captured files and the two measured photographs together. This command requires the native regions target.

```sh
out/cpp/regions "$review/images/front/original.png" "$run/images/front/studio.png" \
    "$run/images/profile/studio.png" --pair "$review/images/profile/original.png"
```

The first line of scores contains the front match and the Studio pair. The next line includes the profile match and both opposite-angle comparisons. If the front render scores about as well against the original profile as the original front does, while the profile render scores poorly against the original front, inspect the profile first. Use [matched patch measurements](../jaw/refine.md) to find local errors. A profile detector can shift a visible feature even when the photo and render line up.

The final line reports Euclidean distance between normalized face descriptors. A cosine of 0.80 corresponds to distance 0.6325. The parallel component measures the part along the difference between the two original descriptors. The perpendicular component measures everything else. Their squared lengths add to the squared distance. The source direction mixes lighting, pose, expression and fit. It cannot identify the cause by itself. To check the implementation, substitute each original as its own Studio image. Both matching scores should be 1, the pair should equal the original pair and the perpendicular component should be near zero. Reversing both view orders should preserve all three distances. This analysis never replaces the acceptance scores.

### Separate the light mask from skin colour

For a pale rim, dark socket or hot cheek, test the light mask before baking a correction into the shared atlas. The native scrim tool changes the strength of the current lamp masks. It never changes the photographs, atlas, camera, exposure multiplier, mesh or completed captures. Use a complete fitted checkpoint and a 6× baseline in `$run`. Verify its input files match the live character. Keep the editor on the normal queue. The control here is a neutral lamp mask, different from the unlit albedo and constant skin material checks.

```sh
home="characters/$id"
trial="out/$id/lamp_check_01"
mkdir "$trial"
cp -R "$home/look" "$trial/prior"
cmake --build out/cpp --target scrim
out/cpp/scrim "$trial/prior" "$trial/flat" 0 0
cp "$trial/flat"/mask_*.png "$home/look/"
.venv_mica/bin/python3 src/likeness/diagnostics/shared/studio_pair.py "$id" "$trial/control" --shoot --times 6
```

Inspect both views and the scorecard even if the photo gates fail. Stop if the capture job itself failed. Restore both original masks from `$trial/prior` on interruption. The two fractions in the control command apply to front and side. A value of 1 leaves the mask pixels unchanged. A value of 0 gives uniform unit gain to within 8-bit quantization. The stored peak multiplier must cover unit gain.

```sh
out/cpp/scrim "$trial/prior" "$trial/candidate" "$home" "$review" "$run" "$trial/control"
cp "$trial/candidate"/mask_*.png "$home/look/"
.venv_mica/bin/python3 src/likeness/diagnostics/shared/studio_pair.py "$id" "$trial/adjusted" --shoot --times 6
```

The fit uses the two real captures to estimate which broad areas improve with less correction. It measures the existing mask response over eroded skin and averages the response over 0.7 cm. It can only attenuate the existing mask toward flat light. No observed response should leave the calibrated mask unchanged. Always compare the new captures against the baseline. To roll back, copy both `mask_*.png` files from the saved prior back into the character's look directory.
