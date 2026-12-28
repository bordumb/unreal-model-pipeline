# Upper lash curvature

Use this offline check to separate changes in the fitted eyelid, the exported fibres and the fraction of the tips actually visible in profile. Use the same wearer, geometry and fitted cameras for every mesh. The paths may point at archived results.

From the repository root, build the native diagnostic with the portrait-metal preset configured. The direct command accepts a fresh output directory, a sampling factor from 1 to 12, then one or more label and GLB pairs.

```sh
cmake --build out/cpp --target lash_check -j4
ctest --test-dir out/cpp -R lash_diagnostic --output-on-failure
out/cpp/lash_check "characters/$id" "$run/lash-curvature" 6 \
  Original "$before/Lashes.glb" Curled "$after/Lashes.glb"
```

The existing command below runs the same binary. Use one invocation per output directory. The launcher only resolves paths and arguments. It requires the native binary and honours `LIKENESS_BUILD`.

```sh
PYTHONPATH=src .venv_mica/bin/python3 -m likeness.diagnostics.eyes.lashes \
  --home "characters/$id" \
  --mesh Original "$before/Lashes.glb" \
  --mesh Curled "$after/Lashes.glb" \
  --samples 6 --out "$run/lash-curvature"
```

Pass one or more labelled meshes. Use a new destination each time. The diagnostic reads the pipeline’s packed nine-ring triangular lash tubes, the fitted front and side cameras, the stand transform and the side pose. It makes no editor requests.

The native first pass uses the fitted rim length to space roots. Longer upper fibres alternate with shorter, finer backing fibres. Each export records its four row counts in GLB metadata. The diagnostic also reads older meshes with the original fixed row counts.

## Reading the output

Open `lashes.png` for a shared profile crop with occluded triangles removed. The bright terminal sections are grouped by where the hairs start. The pale grey sections connect the highlighted regions. Compare the profile with the [matched photographs and renders](review.md) at the same exposure. Geometry alone cannot predict material response, temporal smoothing or shadows.

`measurements.json` records the mesh hashes, original photo coordinates, geometry and sample counts. For each eye the tool locates the visible skin just above the eyeball in a fourfold frontal projection of the **posed** head. The inner quarter runs from the nose along the lateral width of this rim. The middle quarter spans 37.5–62.5% and the outer quarter ends at the temple. The same roots determine corresponding points on the rim, root, midpoint and tip.

* Positive rise means the middle is above the inside. Vertical distances are in millimetres in the head frame and pixels on the profile photo grid. These are differences between section medians over all hairs, including hidden ones.
* Each supersampled pixel belongs to the first visible triangle after testing the head, eyeballs and both upper and lower tubes. The last two segments of each upper hair define its tip region. The leading subset projects ahead of the rim by at least 8% of the physical lid width converted to profile pixels. The cutoff is fixed by the wearer, independent of the mesh under test.
* Spread measures the 95th minus 5th percentile of visible vertical sample positions in original photo pixels. This weights visible area. `visible_tips` counts distinct visible fibres. A hidden tip group has zero samples and null spread. A missing pose or unsuitable camera produces an unavailable report and nonzero exit.

The continuity check counts the visible leading tip area, in original photo pixels squared, that connects to a visible upper shaft by an eight-neighbour path. A disconnected tip fragment does not count. Interlocking tips can connect to neighbouring shafts, so this describes the combined silhouette. It cannot prove individual fibres are continuous in the final shaded image. Compare the raw frame as well.

The diagnostic does not load the rest of the groom or include any glass or translucent shader. Run separate clearance and front-view checks before accepting a new mesh. See [profile fit](profile.md) for the opt-in generator.
