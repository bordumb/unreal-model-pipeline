# Package a fitted character

Use only `python3 pipeline.py deliver` to package a character. Run this after fitting the character and its groom. The default makes four renders of the fitted wearer in Unreal 5.8. Delivery reuses the finished fit. It never reruns the solver or replaces the working character. It writes the next unused `characters/<id>/outputs/review_rNN/` folder and prints its path. Existing versions are left alone.

```sh
python3 pipeline.py deliver "$id"
```

Use `--draft` for a 1× inspection. Final images use 6× supersampling to resolve fine strands. The importer compares the mesh hashes and skips unchanged pieces. The script queues jobs through the existing editor helper. When all jobs for the day have finished, the owner of that editor can close it with `.venv_mica/bin/python3 src/likeness/ue.py stop`.

For a fit already running in an isolated queued project under `out/`, set `LIKENESS_EDITOR_ROOT` to its absolute workspace directory before running the same command. That workspace must have the matching `unreal/serve.py` and point to the very same character directory. The editor queue, scratch captures and packaged meshes then come from that project. Delivery still allocates the next revision in the original character folder. Leave the variable unset for the main editor.

## What has to be ready

- Use the same working directory and Unreal project that produced the fitted head, front and side pose meshes, eyes, skin, hair and lashes. Keep the measured front and profile photos with it. No other photograph is needed.
- Use the [current native build](../../setup.md) with packed clearance and the fitted garment enabled. Set `LIKENESS_BUILD` to the absolute build folder if it is outside the default `out/cpp`.
- A nonempty `beard_traits` block requires the native stage to export `hair/Beard.glb`. The same checked mesh is used in all poses. Delivery includes its digest and the recipe in the fitted input record. An old beard file on its own never enables facial hair.
- The neutral wearer and both poses must pass packed groom checks. Each run fits separate crew necks to the neutral, front and profile torsos. It checks each garment against its own nape, the full hair, lashes and any enabled beard. If a nape strand intersects the crew neck, delivery lowers the neckline in 0.5 cm steps up to 2 cm. The same drop must pass all poses before any fitted top is published. A continuing collision stops delivery. Check the wardrobe log for the accepted drop and the `pullover.clearance` spans for each attempted fit. No manual camera placement or dressing is needed.

The native pullover cut rises towards each shoulder by up to 4 cm. This keeps the neckline from crossing the same clavicle twice. The [Outdoors check](outdoors.md) also looks for exposed skin below the rim in both finished views. Use `python3 pipeline.py apply "$id" --collar` to refit the pullover on an existing wearer and repeat delivery and the audit.

## Camera and naming conventions

`src/likeness/look/deliver.py` defines the view order, filename mapping, scale and shared appearance in one preset. The front and profile lenses come from the measured cameras. Camera angles follow the original photos, including the direction of the profile. Both renders use the same calibrated camera and the fitted head, body and nape for that row. The studio uses the per-view gloss and the outdoor view uses the general gloss. The Basic level keeps the same group rotation, camera transforms, sky and tiled floor as the earlier reviews. After positioning the rig the environment preset aims its single directional sun 28° to the active camera's left, 30° above horizontal, at 5500 K with a 0.5° source. The skylight captures the open sky. Clouds and volumetric fog are disabled. The template horizon starts beyond the portrait set. Exposure is −0.6 EV with 5400 K white balance, a small shadow lift, light vignette and slight bloom.

Each outdoor pose loads its own sun direction. Open the matching front or side entry point when changing angles. Merely switching the pilot in an already loaded level keeps the previous sun. The same settings in `Unreal/delivery.json` control captures and packaged review cameras. Studio uses the fitted lamps and its own camera response. Earlier packages retain their original lighting.

| Row in overall.png | Directory under images/ | Lens |
|---|---|---|
| Front | front | Fitted front |
| Profile | profile | Fitted side |

Each row has the same three files. Both renders also have a 6× `_large.png` version in final reviews.

| File | What it shows |
|---|---|
| `original.png` | Decoded pixels from the measured photograph |
| `studio.png` | A shaded Unreal render with a neutral backdrop and diffuse lighting, shoulders visible |
| `unreal.png` | Unreal's outdoor Basic level and the fitted green crew neck |

### Match the studio to the reference brief

The [reference headshot rules](../../reference_headshots.md#3-studio-capture-rules-what-every-sheet-must-satisfy) set the target for the middle column. The wall is a uniform RGB 120 swatch. The camera uses the photographed angle, including any small roll. The studio replays the calibrated soft boxes, fill, per-view grayscale light masks, specular response and eye settings used to fit the photos. This approximates diffuse cross-polarized lighting. The masks modulate the lamps. The reference images never cover the 3D render.

The command requires measured photos, fitted shape and pose files, the skin and body maps, lamp and coat calibration, eyes, full groom with grain, and the imported character and pose assets. It checks input hashes before and after the renders and stores them in the manifest. Missing components, a failed clearance test or changing fit files stop publication. Keep the inputs and Unreal content from the same build together. Hashes detect changes during delivery and do not establish how an existing fit was made.

Final deliveries run the reference validator on both original and studio pairs using the local antelopev2 models. Read `studio_checks.json` for measured results. A failed likeness check stays visible in the report and console. The folder is for review and does not imply visual approval. Drafts skip these checks. To repeat just the studio checks, use the commands below. Check the side of the neck and the ear by eye since the lighting thresholds apply to the front view.

```sh
studio="$review/images"
.venv_mica/bin/python3 scripts/check_photos.py "$studio/front/studio.png" --as albedo_prop
.venv_mica/bin/python3 scripts/check_photos.py "$studio/profile/studio.png" --as side_profile --front "$studio/front/studio.png"
```

## Use or move the result

Start with `preview.png` or `overall.png`. The exact camera parameters are in `cameras.json`. The manifest records input hashes, stage timings, scale and checksums. To check a moved folder without opening Unreal, run

```sh
python3 pipeline.py deliver --verify "$review"
```

Keep the entire `Unreal/` directory together. Open `Likeness.uproject` with Unreal 5.8 and MetaHuman Creator Core Data. Wait for asset discovery, save or close any modified level and use **Tools → Execute Python Script**. The [relocation check](package.md) exercises all four scripts.

| View | Studio | Outdoors |
|---|---|---|
| Front | `studio_front.py` | `delivery.py` |
| Profile | `studio_side.py` | `delivery_side.py` |

Run the matching script for each pose. Changing the camera alone leaves the body and nape in the last pose. The scripts rebuild transient preview materials on each open. Hair and the pullover are static fitted meshes. Animation requires additional rigging.

Git ignores every character’s entire `outputs/` folder. Keep the original inputs in their source locations. Build steps, timing records and diagnostic captures stay under `out/`. The editor project can be moved separately without the comparison images.
