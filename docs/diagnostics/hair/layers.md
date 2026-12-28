# Separate broad locks from exposed scalp

A dark groove may have several layers of hair beneath it. Check the surface shape and skin visibility independently. The native groom uses a measured colour shift toward bare skin for partings. It looks for persistent valleys across the local hair direction inside dense patches to group the top fibres. A valley never authorizes removing a root.

## Read the first pass

Use the [native build](../../setup.md). Run `out/cpp/likeness stage hair "$id" --native-only --backend metal` when fitting a new groom. This replaces that fit's working meshes. Use the reported trace path. The stage records `hair.layers.guide` and writes `diagnostics/hair/{front,side}-layers.png` and matching JSON for loose, non-coiled hair. It does not require a shell setting. The tied and short-coil generators retain their own paths.

- Thick blue curves follow long grooves with two brighter flanks. Thin cyan curves show smaller divisions. Both are estimates from the reference.
- Coloured regions group pixels between paired broad boundaries. Colours identify a pair within one camera and carry no depth meaning. Orange marks possible skin exposure using the existing parting estimate. Leave ambiguous regions alone.
- A fibre must agree with the same pair at three or more samples along its path. The fit favours the best-supported camera and discounts the mirrored side. It keeps the root in place, eases into the section and rejects a length change above 4% before clearance. Short tips can end within a section. The geometry uses the broad curves. Small groups come from the original local guides.
- JSON includes coordinates on the original pixel grid, the estimated scale in pixels per centimetre and the projected path lengths. Foreshortening makes projected lengths unreliable as physical fibre lengths.

## Follow the sweep and the temple separately

The native fit records `hair.layers.plan` before it grows fibres. Pairs of boundaries that persist across a region allow longer, more aligned strands in the thick interior. The effect falls away at the edge and in short hair. The angle and length vary within each lock.

After choosing the best fit, `hair.layers.temples` compares projected fibre coverage alone with the profile matte near the ear. Only missing coverage can request additional short fibres. A likely part, ear mask or visible bare face limits the correction. The opposite side uses mirrored profile evidence and a front-view check, so a genuinely asymmetric cut needs separate review. New strands pass through the same posed clearance checks as the main groom.

The `temple` region in both reports is a fixed sample of photographed hair beside the visible ear. Check the photo and the coverage map together. A dark patch of skin paint can look like a sideburn even when the exported mesh has very few fibres there.

The profile `temple.png` panels show the reference, supported coverage, available scalp samples and projected mesh. Cyan identifies continuous matte beyond the segmentation boundary, red shows excluded ear or background and orange shows possible partings. Green dots show available roots, red dots mark candidates that project onto visible bare skin in front. Strand acceptance also checks the entire path. The exported coverage panel excludes skin paint.

A soft edge contains both short roots and overhanging tips. The fit measures signed distance from the segmented hair boundary in projected centimetres. It reduces root density, width and length towards the outer edge. Local scalp sample spacing sets the scatter radius and sampling weight, so a dense patch of mesh samples cannot concentrate all the short hairs at the same point. The underlying scalp and the longer swept locks keep their own guides.

Read `temple_edge` alongside `temple`. It samples pixels with more than 60% estimated hair cover just outside the semantic hair label, within 1.85 cm in projection of the measured temple. A blunt sideburn can have a good score inside the label while missing the entire taper. If the reference has no such pixels, the diagnostic reports a zero count.

## Check silver sideburns

For graying loose hair the second temple pass samples the brightness and red-to-blue colour difference of smooth, clear skin near each candidate. It looks for relatively bright peaks or a local loss of skin colour in fine texture connected to the main hair. Where nearby skin is unavailable the fallback uses neutral texture. Smooth highlights, isolated bright patches, ears and measured openings should remain empty. Use the head's own reference lighting when interpreting this check.

The packed diagnostic writes `silver.png` beside `temple.png`. Read left to right for the photo, local log brightness relative to skin (pink is lighter, cyan darker), candidate evidence in turquoise and actual fibre coverage. A silver lock can be darker on average than adjacent skin. Check individual bright strands and the taper. The candidate mask is measured before smoothing and the final collision checks.

The native gloss fit for graying, non-coiled hair uses the existing capture budget to measure scatter at fixed shine. Run at least three rounds for a second sample and a check of the interpolated setting. The fit uses hair interiors, so inspect the transition at the ear separately.

## Check a fluffy crown

The native `hair.layers.crown` pass runs once on the selected loose groom, after the temple pass and before collision checks. Paired grooves in the upper hair supply the evidence. With no pairs there is no correction. The pass leaves the lower backing, temple bundle, tied hair and coiled hair alone.

- For the outline, the fit measures each point's signed distance from the head silhouette in each camera. It brings the outer strands into a narrower range of depths and keeps some variation. The two views limit outward motion together. This gives the crown a denser edge without having to add more fibres.
- For the interior, the fit aligns the crosswise motion of upper strands to the local sweep. It measures log brightness across a lock and its neighbours, recesses darker grooves and adjusts the existing grain map on the groom. This is an approximation of local shading. Reflections or strong directional lighting in a source can still affect the estimate.
- The `hair.layers.backing` pass projects the compacted groom once per fitted camera. Where dense hair in a photo still projects as sparse fibres against the background, the missing optical depth sets a bounded number of extra fibres along existing guides. Their offsets use a fixed seed. Both cameras veto visible spill onto bare skin, likely scalp openings or beyond the silhouette. The final groom still goes through the usual collision checks.
- The fit uses the reference photos and their fitted cameras. It needs no prior Unreal render, manual landmark or character-specific mask.

Use `front-crown.png` and `profile-crown.png` in the rendered comparison. In both reports, `rim` samples 1.3 to 7.8 mm inside the silhouette and `halo` samples the same distances outside, in projection. The mesh report measures coverage. Look for more coverage just inside a dense reference, without extra strands outside. The studio report measures mean absolute RGB error against the source. Check the `locks.crown` contrast measurements separately. Improving the silhouette alone does not show that the broad grooves line up.

If the fitted front outline still sits below the reference, `hair.crown.roof` tests a lift against both cameras. It can run even without paired grooves. When a lift is accepted, the backing pass uses the upper front outline too. Then `hair.layers.volume` samples the residual deficit in both cameras, favouring missing coverage against the background. Nearby guides supply rooted curves that bend towards those samples. Both views reject visible overshoot and intrusion into bare skin or openings before wearer clearance.

## Check the exported geometry

Keep the same fitted head, camera, poses and source images. Use separate working hair directories from the two runs with their own `Hair.glb`, `Nape_front.glb` and `Nape_side.glb`. This check expects the pipeline's tightly packed export layout. Use a fresh destination under `out/`.

```sh
out/cpp/lock_check "$home" "$old_hair" "$new_hair" "$run/geometry"
```

The native CPU diagnostic projects the exported triangles at four samples per axis, tests against wearer depth and writes labelled coverage and recess maps. White means full coverage. In `packed.json`, inspect the grooves separately from the section interiors and possible scalp gaps. `before` and `after` are mean covered fractions. `lost_fraction` averages only decreases over all pixels in the region. `lost_all` counts pixels that went from over half covered to fully uncovered. Positive depth changes mean the nearest visible hair moved farther from the camera, measured over pixels with hits in both meshes. A different fibre may become visible. This cannot measure true groove depth or prove realistic lighting.

## Check the rendered result

Use `sideburn.png` for a matched close-up. It crops the large studio frames when available and labels both revisions. Compare the skin showing through the tips and the slope toward the ear. In `reviews.json`, `profile.core` and `profile.edge` give mean greyscale intensity on the same two masks as `temple` and `temple_edge`, on a 0–255 scale. A lower value means a darker patch. Compare this with the projected mesh before changing the material.

Use complete packages from the [shared delivery workflow](../shared/overall.md). Verify both packages first. Keep the working fit used by both reviews in `$home`.

```sh
out/cpp/lock_check "$home" "$old_review" "$new_review" "$run/appearance" --reviews
```

Read `front.png`, `profile.png` and `reviews.json`. The images share the original camera grid. The report compares two bands of lightness contrast, one at the scale of locks and one at the scale of finer detail. It uses the same reference regions for both reviews. Higher correlation means stronger agreement in placement. Lower mean absolute error means closer contrast. RMS alone measures strength, so an increase can also be noise. If grooves are dark but the packed projection still shows coverage, inspect lighting and fibre highlights before increasing density. If coverage itself was lost, check the guide offsets and backing first.

## Compare a raw Studio capture before delivery

Use two raw Studio capture directories that contain `render_front.png` and `render_side.png`. Either argument may also be a standard delivery directory with matching Studio shots. Use the same character, reference grid and fitted cameras. The raw comparison checks the dimensions only. Use `--reviews` for strict package and camera identity checks.

```sh
out/cpp/lock_check "$home" "$old_studio" "$new_studio" "$run/captures" --captures
```

Read `front-rim.png`, `side-rim.png` and `side-temple.png` along with `capture.json`. Gray is average brightness on the selected pixels. MAE is mean absolute RGB error against the reference in 8-bit steps. Capture resolution affects fine hair and glints, so match the sampling rate when comparing two methods.

After an accepted crown lift, `hair.layers.fringe` checks for missing short locks over the visible forehead. It uses nearby hair direction and local coverage, then cuts unsupported tips in both cameras. A cluster visible only from the side can still come from the forehead. Inspect the last panel of `silver.png` for isolated patches before judging just the density score.

### Dense crown and silver tips

After a successful loose-hair roof fit, `hair.layers.dome` compares the smoothed 64% coverage edge to the photographed front outline. The roots stay fixed. The side silhouette shares the remaining height discrepancy and can gain up to 8.4 mm beyond its measured edge. This tradeoff can overshoot in profile. Check **both** rim and halo in the packed report before accepting a taller crown.

For graying loose hair the extra temple pass tests local desaturation, fine texture and brighter strands relative to the surrounding skin. It follows connected support from the measured hair into mixed pixels. The visible side supplies strand direction and width variation. Tips taper across the support boundary. Treat specular skin, a coloured light or a cropped ear as uncertain evidence. Compare the exported coverage panel with the actual Studio sideburn and inspect the front for gaps. Coverage alone does not measure how silver a strand appears.

## Close-cropped scalp stubble

For a shaved or very close-cropped scalp, set `hair_traits.crop_mm` to the measured maximum strand length in millimetres (0.4–3.0). The scalp generator uses the fitted photo coverage to place individual short fibres on the surface. Root placement uses a fixed random seed. The normal hairstyle guide, bulk and crown passes are bypassed. Check that the shaved area still reveals skin and compare the temples and nape in both views. Packed wearer and garment checks still run before delivery.

If skin shows through the crop unevenly, check the [scalp albedo and stubble](scalp.md).
