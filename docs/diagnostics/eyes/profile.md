# Upper lash reach and brow detail

Both adjustments are experimental and off by default. Use a disposable character with its own project under an ignored output folder. Keep the original mesh, maps, photos, fitted poses, lighting and complete studio settings for a matched comparison. [Eye review](review.md) explains the fixed crops.

## Lash geometry

Add `"lashes": {"profile": true}` at the top level of the disposable recipe. Generate the mesh offline with either command from that project's root.

```sh
.venv_mica/bin/python3 src/likeness/hair/lashes.py "$id"
out/cpp/likeness stage lashes "$id" --native-only --backend metal
```

This replaces the disposable character's `hair/Lashes.glb`. A measured, nearly lateral profile and corresponding posed head are required to estimate extra reach. The algorithm samples a narrow band just outside the projected bridge, where the far eye's lashes can extend into a plain background. It rejects detached, broad, low-contrast and noisy evidence. Weak or absent evidence keeps the existing geometry. Both upper lids share a forward reach limit of 5 mm, with a shorter adjustment toward the corners. The upper rim sets the 3D arc. Sparse leading hairs fan out according to their insertion heights. Those in the higher row turn upward and shorten their forward travel. A smaller group of long guards receives more width so the taper still projects a visible curve. The shorter backing row thins near the centre. The generator leaves the lower row unchanged. Packed tubes must clear the neutral and all supplied posed head meshes before publication.

Run the [packed lash check](lashes.md) on the exact exported meshes. Use the same skin and strand material for both captures. Inspect the far silhouette and the near lash line separately. Longer strands can recover the far silhouette while making the near tips appear joined. This happened in the first paired trial, despite exact CPU and Metal agreement on the generated mesh.

## Optional brow map

Use an archived capture folder containing `studio.json`, both `render_*.png` files and their exact `skin.png`. Use views from fitting only. A separate held-out view must never be passed to this command.

```sh
.venv_mica/bin/python3 src/likeness/look/brows.py "$id" "$capture" "$run/brow.png"
```

The output path must be new. This command runs offline. It projects a bounded luminance correction onto visible skin texels. A front darkening requires pigment in both the front photo and the matching render. Profile evidence can only reinforce lightening supported in front. A separate lid exclusion preserves the crease. The method cannot repair missing geometry or move a compressed arch. In the first paired trial the front tail errors fell slightly and the profile tail error rose slightly. Compare again on an isolated project before adopting any map. Never apply this correction repeatedly to the same capture.
