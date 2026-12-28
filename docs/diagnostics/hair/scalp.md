# Inspect scalp colour under a close crop

A short groom leaves skin visible. A long-hair matte can classify the entire side and back of a close-cropped head as hair and leave the skin atlas with a dark, poorly sampled patch.

With `hair_traits.crop_mm` set, the native skin stage estimates the colour between short fibres using the local upper intensity envelope. It projects exposed scalp samples through the existing posed geometry. It feathers the source around the rear of the ear and guards the measured ear itself. Native coat feedback retains the first-pass colour where the measured crop and rear-ear regions support it.

For an untied photographic `coily` groom, the [native sampler](../../../cpp/hair/coils.cpp) restores density inside the hair mask over a 0.02–0.22 cm band. The fit compares fine texture and red–blue contrast with the hair and skin measured in the same photo. This protects a textured curl from being mistaken for a part while retaining a smooth skin opening. With a nonzero grey fraction it also looks for neutral, textured curls connected to the temple in the profile. A soft transition limits how far those curls can extend onto the forehead. The fallback retains the existing evidence if the colour samples are too similar or sparse. Use the [coil coverage panels](../shared/preflight.md#short-coils) to check both cameras. It samples roots only near dense support and uses rougher backing fibres to limit isolated glints. Check the unlit texture and the [Outdoors profile](../shared/outdoors.md) separately. A highlight can persist even where the scalp is covered.

The [coat stage](../../../cpp/look/coat_mask.cpp) projects the finished head and nape strands in each fitted camera. Above the eyes, exposed skin receives less hair pigment as local strand coverage falls. The fade keeps genuine partings open and leaves beard paint alone. If a dark streak appears beyond the projected strands, compare the unlit atlas before and after coat feedback. Run `python3 pipeline.py apply "$id" --skin` to repeat this part without changing the geometry.

To rebuild the scalp, groom and material on an existing fit, run `python3 pipeline.py apply "$id" --scalp`. This includes both views and the full audit.

Compare the original, Studio and projected albedo with the [ear report](../ears/report.md). A second helix visible in the unlit atlas is painted into the texture. If the posed ear boundary differs from the original, check registration as well. The crop pass can leave residual colour if the measured ear is incomplete.

To compare an initial crop-aware atlas with a calibrated face atlas from the **same UV layout and fit**, use the portrait-metal build.

```sh
out/cpp/scalp "characters/$id" "$run/initial.png" "$run/calibrated.png" "$run/scalp"
```

Outputs are `skin.png` and `scalp-mask.png`. The mask gives the initial scalp atlas weight per texel, from zero to 255. The command uses CPU projection and no Unreal calls. The skin and coat traces record `skin.crop.exposed_skin` and `skin.crop.retain` respectively.

## Separate long facial fibres from stubble

For mixed lengths, set `beard_traits.adaptive_length` to `true`. The fit uses both measured views to distinguish isolated high-frequency dots from darker, continuous hair. Sparse texture keeps the measured roots and shortens the strands. Longer lengths require sustained local contrast. Occluded roots inherit a decaying estimate from nearby observed roots. Compare the cheek, chin and lower jaw in profile, then confirm that the mustache and soul patch retain their shape from the front. Recheck the [packed groom](check.md) in all poses.

## Check a bald crown against buzzed sides

A segmentation label can include both nearly smooth scalp and dense stubble. For a short crop the native groom now measures the local variation of square-root green intensity in the original views. It ignores the outer 1.2 mm at the silhouette, averages the detail over a 2.4 mm radius and projects it with the posed normals and visibility. The mirrored profile contributes less than direct observations. This changes the probability of choosing each root and the length within the fitted ceiling. It does not add a painted hairline.

1. Record a baseline [Studio pair](../shared/studio-pair.md) at 6×. Keep the fitted atlas, camera, material and light fixed.
2. Run the native hair stage. Save the resulting GLBs and grain maps, repeat it and compare the files. Check the wearer in all poses and reimport all hair including the posed nape meshes.
3. Inspect the crown, upper temple and rear above the ear at photo resolution. Check for a second dark stripe along the silhouette. A transition that follows the point where the surface turns away from the camera often indicates missing observations. Verify both sides of the head before delivery.
4. Compare the original and Studio at the same image scale. On a crop with a bald crown the first texture-weighted pass reduced a crown detail measurement from 7.90 to 5.43 against 6.43 in the original. The upper side rose from 5.57 to 6.75 against 9.29. These are mean absolute differences from a Gaussian blur of 1.6 pixels in 8-bit grayscale on matched interior patches. They are examples, not target constants. Dark dots, isolated highlights and JPEG noise can inflate the measurement. Inspect the actual crops as well.

Use the measured fibre diameter when available. Otherwise compare medium and fine on the same crop before accepting a density change. In this fixture the fine preset removed the last front hole and reduced profile colour error from 5.60 to 5.49 of 255. It also reduced fine detail on the sides. A smoother crown inferred from upward-facing normals missed the profile likeness threshold at 0.7973. Inspect the actual pass flag. Check the rear of the ear separately as thinner fibres can expose a previously hidden atlas mismatch.

### A projecting moustache in profile

Use the [matched patch report](../jaw/refine.md) on a true profile with a plain wall. Look for a dark extension beyond the projected bare skin. A triangular tip followed immediately by a gap can indicate the right length at the wrong depth. Check the side and front together before adding hairs or dropping their tips.

For an adaptive beard the C++ fit now measures the depth of the silhouette at the final height of each supported upper lip strand. It uses the median contour over five rows. The correction fades near the outer corners and for weak evidence, holds the root in place and bends the tip in the forward direction. The frontal feature guard and neutral and posed clearance checks still run afterwards. A bright gap between skin and dark fibres should stop the adjustment.

Regenerate the beard with the native hair stage. Compare all mesh hashes with the saved state. When only Beard.glb changed, import with `ONLY=Beard` on the queued strands job. Compare the silhouette columns, lip opening, total count, clearance, front match, profile match and pair similarity. In a controlled trial, lowering strands sacrificed 27 protected fibres and left a spike. Adjusting depth at fixed height instead preserved all 2,182 previously accepted fibres and rounded the point. The underside still had a visible gap. Extending the fit farther out to the corners filled two more rows but reduced cross-view similarity. Avoid a blanket extension.

For supported tips, the fit also compares the upper decile and median green intensity in the measured tuft across neighbouring rows. This gently brightens the lighter fibres in proportion to observed contrast and keeps the colour constant from root to tip. Check that a bright wall or skin has not entered the sample. The pigment change alone had a small effect in the controlled trial. It did not fill the remaining gap.

To verify a change offline, build the native CLI and beard test, keep a copy of the resulting hair files and run the same native stage again.

```sh
cmake --build out/cpp --target likeness_cli beard_test -j4
ctest --test-dir out/cpp --output-on-failure
out/cpp/likeness stage hair "$id" --native-only --backend metal
mkdir "$run/groom_repeat"
cp -R "characters/$id/hair" "$run/groom_repeat/"
out/cpp/likeness stage hair "$id" --native-only --backend metal
diff -qr "$run/groom_repeat/hair" "characters/$id/hair"
.venv_mica/bin/python3 src/likeness/diagnostics/hair/check.py "$id"
```

The synthetic beard checks cover both view directions and reject support at a bright gap or outside the measured rows. A clean repeat only proves deterministic generation on those inputs. Reimport changed assets, check the matched pair and run the normal package gates before approval.
