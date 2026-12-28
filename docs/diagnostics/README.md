# Diagnosing a likeness

Run `python3 pipeline.py check "$id"` for the [full offline audit](shared/audit.md). Inspect its failures, blocked checks and visual reports before narrowing the investigation. Use `--only` for a partial run. The guide below also covers controlled experiments that need additional inputs or Unreal.

Use [apply](shared/apply.md) for an automatic refit or a targeted correction. Preview the affected stages with `--dry-run`.

Start with the same pose, camera and exposure. Compare at photo size first. Keep the full render for inspecting individual pixels. Save the inputs and all derived images under an ignored run folder. A texture from a later fit can make the wrong step look responsible.

| Symptom | First check | When to use Unreal |
|---|---|---|
| Light strip in hair or a notch under the jaw | [Check the actual Outdoors capture](shared/outdoors.md) | Compare the next matched Studio and Outdoors pair |
| Complete character review | [Package the front and profile comparisons](shared/overall.md) | Capture studio and outdoor views together |
| Eye protrusion in profile | [Compare the near eye to the bridge and brow](eyes/eye-depth.md) | Automatic offline check of the latest Studio profile |
| Studio likeness and cross-view consistency | [Run the paired Studio checks](shared/studio-pair.md) | Reuse existing Studio captures or request a new pair |
| Pre-render ("one-shot") readiness | [Audit silhouette, holes, silver matting and skin maps offline](shared/preflight.md) | Offline C++ check before opening Unreal |
| Missing assets after moving a project | [Open a relocated Unreal review](shared/package.md) | Run the editor check on a private copy |
| Lashes, brows or a fuller jaw | [Compare the same eye crops and trace the jaw](eyes/review.md) | Use two existing matched captures |
| Short profile lashes or an indistinct brow | [Evaluate lash reach and brow detail](eyes/profile.md) | Use matched captures before adopting either experimental change |
| Short lash reach, hidden tips or lost lid curvature | [Compare the rim and packed lashes](eyes/lashes.md) | Use the matched capture to check lighting and opacity |
| Brow height or curl changes in profile | [Trace the brow and upper lid against the orbit](eyes/orbit.md) | Use existing matched captures with posed heads |
| Blurred curls or facial hair | Run `out/cpp/fibres characters/<id> characters/<id>/outputs/review_rNN out/<id>/fibres_rNN` after delivery | Compare the packaged studio and original crops. The native tool writes front and profile PNGs and a JSON report into a fresh folder. Detail at 1 and 4 pixels measures local contrast, which also responds to skin, light and noise. |
| Wide cheeks or flared earlobes | [Inspect the automatic native width report](jaw/width.md) | Use the solve trace before fitting skin or hair |
| Different face in profile | [Measure socket depth and jaw shape](jaw/refine.md) | Compare both references and the matching Studio pair |
| Doubled line under the chin | [Inspect the unlit atlas and repair baked shadow](jaw/chin.md) | Compare matched Studio and Outdoors only if needed |
| Jaw width or chin projection | [Compare the fitted and posed outlines](jaw/fit.md) | Check the new conform and chin shadow after the offline measurement |
| Compare two jaw fits at a fixed stance | [Apply the same saved angles to both heads](jaw/fixed.md) | Render separate private copies with matched lighting |
| Bald patch behind a tied groom | [Check rear coverage](hair/rear.md) | Compare working and packaged scalp colours with packed hair and nape. |
| Solid hair at the temple, ear or nape | [Measure a lower hairline taper](hair/taper.md) | Compare scalp visibility, strand direction, continuity and group contrast in matched Studio crops |
| Soft or wide chin and jaw in the front view | [Front jaw and chin](jaw/front.md) | Compare the internal face-to-neck edge with the solved, worn and posed meshes |
| Beard too wide or too dark | [Jaw taper](jaw/front.md#jaw-width-with-a-beard) and [beard colour](hair/color.md#beard-colour) | Compare posed skin and Studio width, then cheek shadows and silver detail in both views |
| Hair too dark, washed out or missing coloured streaks | [Compare colour between locks](hair/color.md) | Check the paired swatches, local contrast and placement in the original and Studio |
| Narrow bundles or gaps between broad locks | [Compare sections, depth and coverage](hair/layers.md) | Read the first-pass maps before comparing the exported meshes and matched studio reviews |
| Dark clumps or missing partings | [Trace the packed strands and backing](hair/groups.md) | Re-render after isolating foreground and backing coverage |
| A solid nape or low bun | [Measure dark coverage and loose texture](hair/nape.md) | Supply an existing matched side capture |
| Straight spokes or missing loose tips | [Count connections and free ends in the packed groom](hair/bridges.md) | Check the matching capture for visible tips and occlusion |
| Uneven scalp colour or a beard patch in light stubble | [Inspect short hair and exposed scalp](hair/scalp.md) | Check the short fibres and skin in both views |
| A clipped hairline around a tied style | [Check the sweep over the upper ear](hair/ear-sweep.md) | Inspect both sides of the helix after regenerating the groom |
| A stripe or weak curve on the shoulder | [Compare the chest texture and contour](skin/shoulder.md) | Check the uniform material control and both lights |
| A pale or discoloured skin patch | [Scan both skin projections for local colour mismatches](shared/skin-tone.md) | Verify flagged patches in the matched Studio views |
| Lines inside an ear, a pale strip or a second shadow | [Project the skin and inspect ear geometry](ears/report.md) | [Replace the albedo and change the lamps](shared/relight.md) to separate paint from shading |
| Wisps missing, a sharp part or hairs through a surface | [Preview and verify the groom](hair/check.md) | Check the material and the result at 6× after clearance |
| Unexpected colour, holes or silhouette changes | [Compare the same regions in two runs](shared/compare.md) and check the scorecard | Reuse an existing capture when available |

All commands in these guides run from the repository root. Set `id` to the local character folder name. Set `run` to a fresh path such as `out/inspection_01` and `render` to a directory containing the matching front and profile captures. Use the selected native build for repeated checks. The diagnostic tools read the same geometry and cameras as the fit. They do not feed the comparisons, evaluation crops or false colours into generation.

Keep private references, maps, reports and editor job files local. A job file can include absolute paths. Preserve the original report when comparing two runs. For a suspected regression, save the revision, backend, command, camera and capture multiplier with the comparison.

## Adding a diagnostic

Group commands by the anatomy being investigated under `src/likeness/diagnostics/`. Use `ears/` for the ear and nearby skin, `eyes/` for eyelids, eyelashes and brows, `jaw/` for the lower-face outline, and `hair/` for the groom. Add a region when its first tool lands. Use `shared/` for comparisons and controls that apply across regions. A region may import shared utilities. Keep shared code independent of individual regions.

Give each command a matching guide at `docs/diagnostics/<region>/<command>.md`. Add a row to the table above. Identify inputs, units, output names, limitations and whether it opens Unreal. Keep the default offline and put editor work behind an explicit flag. Include a test that can detect a wrong result. Keep person-specific measurements in ignored output. Prefer existing projection, material and clearance code over a second implementation.
