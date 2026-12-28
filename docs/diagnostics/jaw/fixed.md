# Compare two conforms at the same stance

Use this offline check to separate the effect of a jaw change from fitting a new stance. Save the original `shape/cameras.json` and `shape/pose.json` together in `$frozen`. Work on a disposable copy of each fit with the same measured photos and original cameras. Both copies need matching, freshly generated `shape/worn.bin`, `body.bin`, `bones.json` and `stands.json`. They also require the usual head models and skinning weights. Record how many conform iterations were used and keep that count fixed.

```sh
PYTHONPATH=src:scripts LIKENESS_BACKEND=python .venv_mica/bin/python3 -B \
  -m likeness.diagnostics.jaw.fixed "$copy" "$frozen" "$run/posed"
```

Use a separate unused output folder for each arm. The command checks that the camera parameters and view and joint names agree. It applies the saved angles in degrees, then uses the normal seam, neck, outline and normal calculations on the new mesh. The outputs are `pose.json` and the four `posed_<view>_*` position and normal binaries per view. Positions use the packed body's centimeter frame. The command never opens Unreal, changes a character or imports an asset.

Use [the jaw comparison](fit.md) on each copy after its private pose import. Compare captures with exactly the same lamps, material maps, mask, exposure and camera. Omit hair, lashes and clothing that have not been fitted and clearance-checked on both shapes. A frozen stance isolates shape. A complete character still requires downstream stages to be regenerated. Saved angles have limited precision and the current outline code may differ from that used by an old capture. Regenerate both arms with this tool.
