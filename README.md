# Unreal Model Pipeline

Turn two studio photos into a fitted MetaHuman, an Unreal Engine 5.8 project and a side-by-side comparison.

## Examples

For each person, the top row shows the front view and the bottom row shows the profile. From left to right, the columns show the reference photo, Unreal Studio and Unreal Outdoors.

![Front and profile comparisons of Lucas, Lauren, Samuel and Hana](docs/examples/four-characters.jpg)

## Setup

**[Set up your Mac](docs/setup.md)** before the first run. The pipeline requires local model data. A fresh clone alone cannot build a character yet.

## From photos to Unreal

1. Follow the [reference headshot guide](docs/reference_headshots.md) in Gemini Nano Banana to create a front photo and a profile.
2. From the repository root, run the portrait command with both files.

```sh
python3 pipeline.py portrait Alex --front albedo_prop.jpg --profile side_profile.jpg
```

The command checks the photos, fits the head and hair, applies automatic corrections, renders both views and runs the full diagnostic suite. A rejected photo stops the build before Unreal opens.

Open **`preview.png`** in the printed `characters/<id>/outputs/review_rNN/` folder. The project is in `Unreal/`. If the final audit flags an issue, the package is still available. [Review the audit](docs/diagnostics/shared/audit.md) before using it.

For an existing character, `python3 pipeline.py check <id>` reports issues and `python3 pipeline.py apply <id>` reruns all supported fixes from the photos. See [targeted fixes](docs/diagnostics/shared/apply.md) or run `python3 pipeline.py apply --list`.
