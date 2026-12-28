# Check a matched face in both views

Use the portrait-metal build and a review with both fitted Studio views. Work from the head, posed meshes, skin and cameras that produced that review. Keep originals in a separate run folder. Each command requires a new destination.

The delivery likeness check compares **Studio front to Studio profile**. Also compare each rendered view to its own reference. A high score for the pair alone can hide a poor match to the source.

## Check shape first

Use the same local detector as the delivery checks. Save its 106 landmarks as four JSON arrays, one per line in front original, front Studio, profile original, profile Studio order.

```sh
home="characters/$id"
PYTHONPATH=scripts NO_ALBUMENTATIONS_UPDATE=1 .venv_mica/bin/python3 -c '
import json, sys, check_photos as checks
app = checks.finder()
for path in sys.argv[1:]:
    print(json.dumps(checks.face(app, checks.read(path))["marks"].tolist()))
' "$review"/images/{front,profile}/{original,studio}.png > "$run/pair.marks"
out/cpp/refine_face "$home" "$run/pair.marks" "$run/form" 1
```

The candidate head.npy changes socket depth using the visible eye relative to the nose and lips, with a smooth falloff around both orbits. Front jaw anchors constrain chin height and width. Treat these as detector estimates. Check the lid, nose, chin and ear visually. The two views may disagree and the detector can confuse a dark lash with an eye. Use zero gain to test byte identity. A changed head requires wear, pose, lashes, groom, packed clearance and garment checks before a new matched capture.

## Check the shared skin

```sh
out/cpp/refine_face "$home" "$review" "$review" "$run/material" 1
```

The third argument may be a more recent capture with images/{front,profile}/studio.png when the fitted geometry and current skin correspond to it. Inspect both residual maps. Grey means zero, brighter means a positive correction. The tool projects bounded colour differences onto a single skin.png through both posed heads, weighting by facing and rejecting depth mismatches. It reduces low-frequency updates and excludes the labelled eye and hair regions. Test for residual shadows on the ears and under the chin under outdoor lighting. This is a diagnostic candidate, never automatic publication.

The material report also estimates the contrast of bright eye reflections inside an eroded eye mask. Use the suggested multiplier on the fitted cornea roughness only when a highlight is visible in the original. Leave fake reflections off. Check both eyes after a change. The report does not change eye settings.

For a localized doubled chin line, use the [chin-shadow workflow](chin.md).

## Refine the profile without recalibrating the body

Pass the matched original review and the matching Studio render directory with the same four landmark arrays. The profile mode compares the chin and mouth to the nose and applies bounded offsets to the shared head. It uses the geometry-preserving ear interior as a registration check and skips an ambiguous match.

```sh
out/cpp/refine_face --profile-shape "$character" "$run/pair.marks" "$review" "$capture" "$run/form" 1
out/cpp/refine_face --wear-delta "$run/previous-shape" "$run/form/head.npy" "$run/form/wanted.bin"
```

The previous shape directory must contain the matching head, stand and calibrated template. After applying the new wanted file through the editor, use `refine_face --worn PREVIOUS_SHAPE WORN_BIN WORN_NPY` to transform its measured result back into canonical coordinates. Refit head poses, lashes and groom and run clearance again.

## Isolate socket depth

Check [visible profile eye depth](../eyes/eye-depth.md) before and after the fit. Use this when the front eyelid anchors are close but the near lid in profile is consistently displaced horizontally relative to the nose and lips. Look at the actual crops first. The [paired Studio check](../shared/studio-pair.md) saves the landmarks in the required order. Measure the visible lid only. A collapsed far lid in profile is expected.

```sh
out/cpp/refine_face --sockets "$home" "$run/pair.marks" "$run/sockets" 1
```

The fit estimates one depth shift for both eyes. It uses a central region around each eye with a smooth transition toward the bone, limits the shift near the nose and leaves jaw and ear adjustments off. It skips an unreliable lateral fit by returning an error. The printed shift is in centimetres. Treat this as a candidate until the *realized* posed meshes and the new render have been checked.

1. Preserve the matching shape, look, hair and light folders before the edit. Check that the old wanted and worn files are the ones that produced the previous capture.
2. Follow the wear-delta and worn conversions above. Apply the new head and wanted arrays together, then queue shape and bones. Run native pose-replay before the editor's posed job with `VIEWS=front,side`. Omitting the view list requests a nonexistent unnamed pose.
3. Regenerate the native lashes and hair with the current poses. Check the packed fibres against the wearer in neutral and both camera poses, then check the pullover. Import the resulting strands. Recheck the unlit eye region because moving geometry can change the fit of the stored texture.
4. Capture at the baseline supersampling and compare the measured near lid, brow, nose and eye opening. Restore the complete earlier state and its editor imports if the fit regresses.

## Check the detector against the image before moving the eye

Run these from the root after the [Studio pair check](../shared/studio-pair.md). Use the same original photos and camera grids as the run. No editor is needed for these reports.

```sh
cmake --build out/cpp --target refine_face
out/cpp/refine_face --offsets "$run/pair.marks" > "$run/offsets.txt"
out/cpp/refine_face --patches "$review" "$run" > "$run/patches.txt"
```

The first table lists the Studio detector position and the correction to the photograph in pixels. The second fixes boxes around the **original** landmarks, compares luminance at the same coordinates and searches for the corresponding detail independently using normalized correlation. Positive dx means move the rendered feature right, positive dy means down. The search scales with frontal eye separation. The boxes around a nose wing can also include the nostril and moustache. Ignore the hidden side. Discard an uncertain result, a boundary maximum or a shift that barely improves correlation.

On a full profile the detector suggested moving the eye four pixels horizontally. The measured image maximum was at zero horizontal shift, with a correlation improvement of just 0.005 from moving up one pixel. Use the visible detail to challenge the detector before changing anatomy. If both reports agree on a spacing error, an experimental candidate is available.

```sh
out/cpp/refine_face --orbital "$home" "$run/pair.marks" "$run/orbital" 0.8
```

This estimates separate vertical corrections for the orbit and brow and bounds the shared eye depth adjustment to 1 mm before gain. It does not update the fitted character. Follow the wear, replay, clearance and capture instructions above. Keep the former head and albedo until both eyes and the global scores are checked. The diagnostic only uses the posed photo pair. Reject inconsistent expressions, occluded brows or spectacles.

The end of the patch report samples the profile silhouette between nose and chin. The first column is the photo row. Edge distances increase inward from the border on the nose side. A positive correction means the current contour is too far inward. Use colour distance from the local wall because lips and grey backgrounds can have the same luminance. Review the image when the background is uneven, stray fibres obscure the edge, or the head is cropped. This check measures a silhouette, so inspect the corresponding unlit or fibre view to tell skin and hair apart.

In the close-crop trial, the landmark-only eye adjustment reduced profile likeness from 0.8062 to 0.7942. Front eye error rose from 0.233 to 0.279. A reliable reversal of the original shift in the patch report indicates an overshoot. Restore the matched head, pose and groom instead of reapplying the same correction.
