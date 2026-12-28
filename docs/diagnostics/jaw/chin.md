# Diagnose and repair a doubled chin line

A second line can come from a shadow already in the skin atlas, a cast shadow in the scene, or a mismatch in the fitted jaw and neck. Compare the original with the unlit atlas projected onto the saved posed head. If the same line appears in the unlit projection, the atlas contributes to it. Use a constant-colour [lighting control](../shared/relight.md) for the cast component. Use the [jaw outline check](fit.md) if the silhouette differs.

## First pass

The native `skin` stage checks the initial head atlas. Native coat feedback repeats the check on its finished head map before the final Studio capture. The check requires a coherent narrow trough across the measured lower jaw, sufficiently visible skin, and stronger local contrast than the original shows at the same location. The front pass uses the fitted frontal pose and camera. It applies a bounded smooth luminance lift to depth-tested texels only, retaining the original fine texture. Timing appears as `skin.chin.shadow`.

A second pass uses the fitted profile if available. A bright stripe below a dark edge can make a smooth chin look doubled in profile. This can survive the front trough check. The profile pass fits a sloping line behind the chin tip. It requires a coherent rise in unlit luminance where the source goes darker, covering at least 1.5 cm and 52% of the visible test columns. It samples the skin above that line, attenuates excess brightness and lifts the adjacent trough. The far side only receives a correction where its own tone has the same error. This changes the head atlas only. The timings separate `chin.shadow` and `chin.profile`.

Run the same code offline with the portrait-metal build. Use `LIKENESS_BACKEND=metal` for Metal projection and atlas filtering. Detection runs on the CPU.

```sh
character="characters/$id"
out/cpp/chin "$character" "$character/light/skin.png" "$run/chin"
```

Use a new output directory under `out/`. The tool writes `unlit.png`, `repaired-unlit.png`, `lift.png`, `chin.json` and a candidate `skin.png`. The report gives distance below the jaw in centimetres, supported column fraction, mean detection strength in 8-bit luminance codes and the number of affected atlas samples. Zero texels means the tool abstained. A real fold, strong shadows in the original, an occluded chin or weak landmarks can make the evidence ambiguous.

When a side camera is present, `profile/` holds a second report and unlit comparison. Its `rise_codes` measures the upward brightness step, its offset is signed relative to the chin landmark, and `lower.png` shows darkening. The top-level front comparison is the first pass. Run the diagnostic again on the final candidate to inspect both views after all changes. Compare the matched `front_chin` and `side_chin` Studio sheets. A zero count on a recheck alone cannot prove the shape is right.

## Reviewed repair

When the first pass abstains, compare the unlit projection with a matched Studio capture. If you confirm an extra baked line, trace it in front-photo coordinates and save the following fields in a local JSON file. The sample coordinates only illustrate the format. Use the character's own photo grid.

```json
{"stroke": 24, "points": [[300, 720], [340, 754], [390, 768]], "studio": "out/matched/images/front/studio.png"}
```

```sh
out/cpp/chin "$character" "$character/light/skin.png" "$run/reviewed" "$run/stroke.json"
```

The optional stroke replaces the automatic passes and applies to the front view only. The stroke width is in photo pixels. Use the optional `studio` path only if the capture used the same atlas, geometry and camera. The tool inpaints smooth luminance along the stroke and blends it with a bounded positive photo-minus-Studio residual when one is supplied. It preserves stubble by leaving high-frequency texture in the original atlas. The UV projection rejects texels hidden by the jaw. Inspect both unlit outputs for spill or lost detail before adopting the candidate. Keep the previous atlas and validate with matching Studio and Outdoors views if editor work is authorized. Direct sun can still cast a genuine shadow.

Lucas r06 to r07 used a hand-traced repair with inpainting and brightness correction. The reported Studio line contrast fell from 20.31 to 16.02. Those measurements describe that earlier rendered repair. The reusable command uses the same principles with a smooth luminance correction. Recompute it for each fitted character.
