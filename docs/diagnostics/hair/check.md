# Check hair placement and clearance

Run the offline comparison on the fitted character before editing the material.

```sh
mkdir -p "$run"
.venv_mica/bin/python3 src/likeness/hair/preview.py "$id" "$run/preview.png"
.venv_mica/bin/python3 tests/test_hair.py
```

The preview draws over the source photo's cover. Use it for root density, transitions and direction. It cannot diagnose painted texture blur or shader highlights. For a dark mark near the ear, check [the unlit texture](../ears/report.md) and [lighting controls](../shared/relight.md) before blaming the strands.

## Recheck the actual export

The default character audit runs `clearance` and `nape`. The native `wearer_check` reads the exact exported tube buffers and wearer meshes for neutral and every measured pose. It uses the same scalp eligibility as root generation. The eye and facial hair checks allow no scalp exits. The Python command launches the native check and coordinates any additional scene obstacles. Build the full portrait-metal preset before delivery.

With the native library built and the front, profile and neutral meshes in place, run the same wearer check used before delivery.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/hair/check.py "$id"
```

The command reads the measured camera names from the fitted character. Add `--pullover` to check the saved neutral portrait garment. It must already exist. Add `--solid "$run/wall.npy" --pose side` to check a world-space obstacle against that pose. Repeat `--solid` for additional objects. Arrays must have shape `(count, 3, 3)` and outward winding, with XYZ coordinates in centimetres. The default obstacle pose is neutral.

A failure stops release. The check includes the packed tube walls. The conservative ear region is used to exclude roots. A strand can pass in front of an ear in a photo without intersecting it in 3D.

The portrait also checks the fitted pullover. For another object use `likeness.hair.clearance.check_scene(paths, objects)` with the matching pose's strand GLBs and a mapping from name to outward-facing world triangles in centimetres, shaped `(count, 3, 3)`. The bounding boxes skip distant meshes. Unexpected overlapping actors in the stock studio stop the capture. Bounding boxes alone cannot establish penetration. These checks apply to static poses, so recheck after moving an object or changing the pose.

## Isolate a collar contact

Use the same fit and the same neckline drop for all three diagnostic pullovers. The input folders must contain the original Nape and Pullover GLBs with neutral, `_front` and `_side` suffixes. Run the native check with the directories that contain those files.

```sh
out/cpp/nape_check "$home/hair" "$run/wardrobe/look"
```

Exit 2 lists contacts by zero-based strand index. Flag 1 indicates centreline contact, 2 a tube wall and 4 an inside sample. Flags can combine. Exit 1 means invalid data or a failed repair. For a small number of confirmed contacts, write a candidate into a fresh diagnostic folder.

```sh
out/cpp/nape_check "$home/hair" "$run/wardrobe/look" "$run/trimmed"
out/cpp/nape_check "$run/trimmed" "$run/wardrobe/look"
```

The tool requires matching ring counts, indices, UVs and colours across poses. It removes the union of contacting strands from every pose, retains the original attributes of surviving vertices, reindexes the triangles and rechecks against each garment. Clean inputs produce no replacement files. Keep the originals until the three replacements pass the wearer check and standard delivery. The next groom solve regenerates the nape, so rerun the check after a refit. Never skip the delivery clearance check.
