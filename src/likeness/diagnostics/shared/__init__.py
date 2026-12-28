"""Camera-aligned comparisons and lighting controls for all regions."""


def capture(folder, view):
    from PIL import Image
    for name in (f"{view}.png", f"render_{view}.png"):
        path = folder / name
        if path.is_file():
            return Image.open(path).convert("RGB")
    raise FileNotFoundError(f"{folder} needs {view}.png or render_{view}.png")
