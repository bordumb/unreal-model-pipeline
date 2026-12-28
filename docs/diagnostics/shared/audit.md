# Check a fitted character

Build the portrait-metal preset described in [the setup guide](../../setup.md). Use the repository root and a fitted character ID.

```sh
python3 pipeline.py check "$id"
python3 pipeline.py check --list
python3 pipeline.py check "$id" --only skin backing ears
```

The first command runs every registered offline character check. The last command deliberately requests a subset. It includes the skin projection required by the backing check. Partial results list omitted checks. An unknown check name stops before dispatch. The older command without an ID checks the workstation.

## What runs

| Check names | What to inspect |
|---|---|
| photos, preflight | Source photo rules, silhouette, projected gaps, highlights and skin readiness |
| clearance, nape | Packed wearer and neutral pullover clearance plus nape against all three pullovers |
| outdoors | [Local hair contrast and profile surface shadows](outdoors.md) in the actual outdoor capture |
| jaw-front | [Front jaw and chin](../jaw/front.md) across solve, body fit, pose and Studio, including the jaw over the neck |
| lashes, skin, ear-shape, helix, chin | Eyelid reach, skin colour, ear placement and baked shadow evidence |
| rear | [Rear coverage](../hair/rear.md) with both packed hair meshes and the latest packaged skin when available |
| backing | [Dark material under open hair](../hair/taper.md) in the unlit profile |
| package | File hashes and completeness through the standard delivery verifier |
| studio | Both originals, both Studio views, cross-view likeness and the native scorecard |
| hair-color | [Colour between locks](../hair/color.md) in the original and Studio pair. Flags major losses of tint or streak contrast even on the first review. |
| ears, fibres | Ear projections, geometry and fibre detail |
| front, profile, front-alignment, profile-alignment | Regional sensitivity and camera alignment controls |
| compare, locks, taper | Matched crops, locks and strand continuity against the preceding review |

Runs go to a fresh directory under `out/<id>/checks/`. Open `index.html` to browse images grouped by check, including links to full-size originals of each output, logs and measurement files. The gallery links local files without making additional copies. The report records scope, selected reviews, runtimes in seconds, implementation, launcher and slowest checks first. See the individual logs and generated images. For Studio read `studio/likeness.json` and `studio/scorecard.log`. The reference-to-reference measurement is a control.

- **FAIL** means a tool returned a nonzero status. Read the log to distinguish a failed quality rule from a tool error.
- **BLOCKED** means a prerequisite could not be verified or launched. The other independent checks continue.
- **REVIEW** means a diagnostic produced evidence for visual assessment. Inspect it before sign-off.
- **PASS** applies only to the specific automatic gate.

The process exits nonzero on failures and blockers. The newest numbered review must match the current fitted inputs and photo hashes for capture checks. The prior review needs matching sources and intact Studio images for before/after checks. A first review has no prior comparison. No capture is fabricated or silently substituted.

## Scope and follow-up

The audit reads existing fits and captures. Candidate textures and geometry stay in the diagnostic directory. It does not apply candidates, rerender, open the editor, or create another delivery. Review outdoor images separately. Relighting, editor relocation tests, manually specified eye or nape crops and controlled variants need additional inputs or sessions. See the [diagnostic index](../README.md). User approval remains separate.

Use the automatic discovery contract below for each new tool. Retain native stage telemetry, add a failure case and test both the default and partial paths. Compare timings on the same fixtures under similar machine load.

## Add a diagnostic once

Create `src/likeness/diagnostics/<region>/<name>.check.mm` or `.check.cpp`. Use a unique lowercase name starting with a letter. Digits, underscores and hyphens are allowed after the first letter. The filename registers the tool for CMake, `--list`, the full run, `--only <name>`, timing and gallery output. See [rear.check.mm](../../../src/likeness/diagnostics/hair/rear.check.mm).

The executable gets four arguments after its name, in order.

1. Fitted character directory.
2. Fresh output directory for this check. Create it before writing artifacts.
3. Latest review directory.
4. Previous review directory.

Absent reviews have a nonexistent path. Verify required inputs, fail on invalid data and keep every diagnostic read-only outside its output. Return zero for a completed visual report (REVIEW) and nonzero on failure. The launcher checks the build before execution and includes that time in the report. The default audit remains offline. Do not start an editor from a diagnostic.

The existing custom command lines and manual tools are grandfathered in `shared/audit.py`. New unclassified implementation files stop discovery, including `--list`. Put shared helper logic in headers. Never add a new check to the exemption list. Test both the full run and a deliberately broken input.
