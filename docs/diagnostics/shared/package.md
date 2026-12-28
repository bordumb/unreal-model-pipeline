# Open a relocated Unreal review

Use this check on a trusted review directory containing `manifest.json` and `Unreal/`. The first command creates a fresh folder under `out/packaged-*`. It checks every project member against its recorded digest and checks that both texture groups, scripts, static mesh groups and character assets are present. It does not launch Unreal. The original review remains untouched.

```sh
.venv_mica/bin/python3 -B src/likeness/diagnostics/shared/package.py "$review"
```

For a live test, first wait for exclusive use of the editor and for the current shared session to stop. This command creates another fresh copy and executes the packaged Python scripts inside its own offscreen editor. Only run a package you trust. A manifest checks consistency. It cannot establish authorship.

```sh
.venv_mica/bin/python3 -B src/likeness/diagnostics/shared/package.py "$review" --editor
```

The command prints the scratch path first. The isolated project at `out/likeness/` inside that folder contains only the relocated delivery and editor-generated files. There is no original recipe, photograph, fitted input directory or shared content mount. A queue sentinel contains only an empty JSON object. The queue uses the packaged job helper, the repository's serve script and an editor-only inspector. A private stop marker addresses that queue alone. If the editor cannot exit before the timeout, inspect its private `out/likeness/serve/pid` and `out/likeness/log/unreal.txt` before doing any further work.

## What the live check opens

A successful run writes `opened.json` to the scratch folder. It executes the actual entry scripts in one queued job. For a fitted review with `"poses": ["front", "side"]` in `delivery.json`, it checks the following assemblies in sequence.

| Entry script | Wearer | Visible cameras | Exact pilot | Clothing |
| --- | --- | --- | --- | --- |
| `delivery.py` | Front | Front, side | Front | Front pullover |
| `delivery_side.py` | Side | Front, side | Side | Side pullover |
| `studio_front.py` | Front | Front | Front | None |
| `studio_side.py` | Side | Side | Side | None |

The studio checks run when the package contains `portrait.json`. Outdoor results are under `poses.front` and `poses.side`. Studio results are under `studio.front` and `studio.side`. The top level repeats the first outdoor inspection for compatibility. Between openings the probe checks the private editor PID and discards its own transient test level. In an interactive editor, save or close a modified level before running a different entry script. Changing the piloted camera alone leaves the wearer in the same pose.

Reviews without a `poses` field open once with the legacy neutral wearer. Two-camera reviews must pilot front. An older three-camera review must pilot three-quarter.

## Reading the receipt

Check the camera position errors in centimetres, forward and up vector errors, horizontal field of view errors in degrees and aspect ratio errors. Outdoors the probe removes the pullover’s observed yaw before checking the cameras and checks the sun against the active lens, including elevation, source angle, light intensities, colour temperature, white balance and exposure. Older packages keep the lens bisector check. Studio cameras use the fitted orientation directly.

For each opening the probe checks the live face and body mesh assignments, bound base colour texture dimensions in pixels and exact static mesh membership. Fitted reviews must use the corresponding posed head, body, nape and, outdoors, pullover. A neutral substitute, extra cameras, duplicate camera labels or an incorrect pilot fails the check. Missing receipts and incomplete openings also fail. The probe does not compare rendered pixels, establish animation readiness or save an editor level.
