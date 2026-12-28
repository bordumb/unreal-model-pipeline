# Apply portrait fixes

Use the [Mac setup](../../setup.md) and run from the repository root. Set `id` to the existing character folder name. Start with a read-only [audit](audit.md) to see what needs attention.

```sh
python3 pipeline.py check "$id"
python3 pipeline.py apply --list
python3 pipeline.py apply "$id" --hair-color --dry-run
python3 pipeline.py apply "$id" --hair-color
```

To run **all supported corrections**, use `python3 pipeline.py apply "$id"`. It runs the same stages as `python3 pipeline.py portrait "$id" --rebuild`. It reads the two reference photos again, replaces existing measurements and recomputes the fit. Use this when either photo has changed.

Every run checks the source photos before fitting. The selected fitters evaluate their own evidence and may leave a feature unchanged. They run even if there is no previous audit. A check can identify an issue without providing an automatic repair. `apply --list` shows these report-only checks alongside the available fixes. Unknown flags and abbreviations stop the command.

## Choose a smaller refit

A flag reuses existing measurements for the same photos. Use it on a completed fit. Combine flags to run the union of the stages once in portrait order, for example `python3 pipeline.py apply "$id" --eyes --lashes`. Add `--dry-run` to print that order without starting a job, changing the fit or creating a review. This preview checks the character ID and reference paths. A colour refit also reads beard settings and the grey fraction from the recipe.

| Flag | Scope |
|---|---|
| `--collar` | Refit and verify the pullover during delivery. Preserve the existing head, skin, hair and poses. |
| `--scalp` | Reproject the skin and scalp, regrow the hair and run coat and gloss feedback. Use this for [missing hair inside a lock](outdoors.md). |
| `--jaw-front` | Rerun the head solver with the [guarded jaw and beard adjustment](../jaw/front.md), then every stage that depends on the shape, including cameras, poses, textures and hair. |
| `--eyes` | Fit iris colour, sclera and pupil dilation with `eyes-live`. [Eye depth](../eyes/eye-depth.md) requires separate assessment. |
| `--lashes` | Regenerate the lash mesh and check its clearance. Delivery imports it. |
| `--skin`, `--ears` | Reproject the skin atlas and run full coat feedback, including [lower ear colour](../ears/report.md#a-second-lobe-or-a-dark-stripe). Ear geometry stays fixed. |
| `--chin`, `--shoulder` | Both run the same `coat-live` pass on current textures. It can change the whole coat, including [chin shadows](../jaw/chin.md), [shoulder shading](../skin/shoulder.md), masks and shine. |
| `--hair` | Regrow the photographic groom and any configured beard. Refresh scalp backing through coat feedback, import strands and refit hair colour. |
| `--hair-color` | Import strands and run [gloss-live](../hair/color.md) for tint, lock contrast and gloss. With a beard or positive `hair_traits.graying.ratio`, first regrow the groom and refresh coat feedback because individual strand colours live in the mesh. |

## Run a correction by diagnostic name

These flags use the same fitters as a full run. The flags select stages. A full run already includes them, so repeating the command on unchanged inputs will produce the same fit.

| Diagnostic flag | Stages selected |
|---|---|
| `--nape`, `--ear-sweep`, `--locks` | Same as `--hair`. Regrow supported strands and recalibrate the material. |
| `--taper`, `--backing`, `--rear` | Same as `--scalp`. Recompute the underlying skin before regrowing strands. |
| `--outdoors` | Combine `--jaw-front --scalp --collar` to address surface creases, exposed scalp and garment cutouts. This rebuilds the whole fit after measurement. For a collar issue alone, use `--collar`. |

For example, `python3 pipeline.py apply "$id" --ear-sweep --rear` runs each shared stage once and creates one review. A diagnostic may still fail when the photo provides no usable evidence or the correction reaches its geometric limit. Source checks, collision tests and likeness scores remain independent.

## Review and recovery

The workflow uses the portrait lock, Metal backend and per-stage timings. It saves previous affected files in the printed `out/<id>/before-portrait-*/` folder. A failed fitting stage or delivery restores those files. A source rejection normally stops before fitting. Only use `--review-rejected` for an explicit review of rejected photos. The command still exits unsuccessfully.

Once fitting succeeds, the standard `deliver` command creates the next numbered review. The full audit runs even after a targeted fix. An audit failure keeps the delivered fit and returns a nonzero status. Previous reviews remain available. Inspect `preview.png` and the audit gallery before visual approval.
