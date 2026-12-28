# Local setup

The portrait workflow targets Apple silicon with Unreal Engine 5.8, MetaHuman Creator Core Data, Xcode with Metal tools, CMake, JPEG and PNG libraries. The build looks for Unreal under `/Users/Shared/Epic Games/UE_5.8`. The code uses the engine’s OpenCV and ONNX Runtime headers.

## Required local data

This is a source preview for an already provisioned workstation. The following data stays outside Git.

- The project’s `models/heads/` cache contains MetaHuman preset positions, head and body topology and UVs, and the learned `marks_106.npz` mapping. The repository lacks a complete exporter for a new machine. Existing users should use their own compatible local cache. Do not substitute unrelated meshes.
- Supply the InsightFace antelopev2 models in `~/.insightface/models/antelopev2/` under terms appropriate to your use. The tools use SCRFD, 106-point landmarks, 68-point pose and recognition weights.
- Use Python 3.12 in a virtual environment named `.venv_mica`. The portrait path uses NumPy, SciPy, Pillow, scikit-image, OpenCV, PyTorch, InsightFace with its 68-point mean shape and ONNX Runtime. The development machine uses ONNX Runtime 1.23.2. If InsightFace is installed outside `.venv_mica`, append `-DLIKENESS_MEANSHAPE=/absolute/path/to/insightface/data/objects/meanshape_68.pkl` to the CMake configure command below. There is no verified clean-machine dependency lock yet.

## Build

With the dependencies above available, run these commands from the root.

```sh
(cd cpp && cmake --preset portrait-metal && cmake --build --preset portrait-metal -j 4 && ctest --preset portrait-metal)
python3 pipeline.py check --list
```

[Create a portrait](../README.md) once the build succeeds. Each run creates a new character. The optional `--height`, `--bust`, `--waist` and `--hips` arguments set body measurements in centimetres. Defaults are 175, 84, 62 and 89. Two face photos cannot establish body measurements.

## Results

The fixed cameras are front and profile. Compare both views by eye. The software cannot guarantee a likeness or automatically resolve every failed check. A complete audit includes comparisons with the previous review, so those checks are blocked on a first delivery. A failed or blocked audit returns a nonzero status even if the project was written. Inspect the report before repeating a build.

```sh
python3 pipeline.py check CHARACTER_ID
```

Replace `CHARACTER_ID` with the character folder name. This reruns diagnostics without modifying the fit. [Diagnostic guide](diagnostics/README.md)
