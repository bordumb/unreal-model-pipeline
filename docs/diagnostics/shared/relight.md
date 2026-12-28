# Isolate the effect of light

Use a constant head colour when a dark mark could be in the texture or cast by the geometry. The control keeps the fitted body, head, cameras and eyes. It omits the 3D groom. To isolate just the albedo change, compare with a bare-head capture under the same lamps.

Prepare a plan offline with a fitted character. The output folder must be new and under `out/`.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/shared/relight.py "$id" \
  --out "$run/plan" --times 2 --diffuse --reverse
```

The plan writes local job files and a constant colour texture. To capture images, first coordinate exclusive access to the shared Unreal editor. Check machine load and current editor ownership as described in [the setup guide](../../setup.md). Use a fresh output directory for the live run.

```sh
.venv_mica/bin/python3 src/likeness/diagnostics/shared/relight.py "$id" \
  --out "$run/lights" --times 2 --diffuse --reverse --shoot
```

| Folder | What it shows |
|---|---|
| `relief/` | Fitted lighting with a uniform head colour. Pass this directory to the [ear report](../ears/report.md) as `--flat`. |
| `diffuse/` | Broad fill with the fitted lamps and mask removed. |
| `rake/`, `reverse/` | One oblique light from each side in turn. Compare which edges change direction or intensity. |

The default captures only `relief`. Each live case has front and side PNGs. Captures and control inputs stay under the chosen folder. After the last editor task stop the helper with `.venv_mica/bin/python3 src/likeness/ue.py stop` and release the slot. Verify the final fitted material at 6× separately.

For a doubled chin line that persists in the projected atlas, use the [native chin diagnostic](../jaw/chin.md).
