"""What every script that runs inside Unreal shares: the words it was given, whom it works on, how it speaks, and how it waits for frames."""
import contextlib, os, pathlib, traceback

import unreal

ROOT = pathlib.Path(__file__).resolve().parents[1]
STEPS = []


def word(name, usual=""):
    """TIMES=4 on the command line is word("TIMES")."""
    return os.environ.get(f"LIKENESS_{name}", usual)


def who():
    return word("WHO")


def home(*parts):
    """A folder or file of this character, on disk."""
    # Diagnostic studio jobs keep both their input and their captures off the character.
    capture = word("CAPTURE_DIR")
    if capture and parts in (("look",), ("look/studio.json",)):
        folder = pathlib.Path(capture).resolve()
        if ROOT / "out" not in folder.parents:
            raise ValueError("CAPTURE_DIR must be a subfolder of out/")
        return folder if parts == ("look",) else folder / "studio.json"
    return ROOT.joinpath("characters", who(), *parts)


def place(name=""):
    """The same inside Unreal."""
    return f"/Game/{who()}/{name}".rstrip("/")


def meshes(folder):
    """Every static mesh in a folder inside Unreal."""
    found = [unreal.load_asset(p) for p in unreal.EditorAssetLibrary.list_assets(folder, True)]
    return [one for one in found if isinstance(one, unreal.StaticMesh)]


def say(*words):
    unreal.log(" ".join(str(w) for w in words))


def done():
    say("DONE")


def fails(why):
    """Ends the run as a failure: src/likeness/ue.py answers with a code other than 0 when DONE was not the last word."""
    unreal.log_error(f"FAILS {why}")


def asset(name, kind, factory):
    """An asset by that name, ready to be filled. One that is there is emptied and kept: whatever is deleted here falls off everything that wears it."""
    path = place(name)
    there = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if isinstance(there, kind):
        if isinstance(there, unreal.Material):
            unreal.MaterialEditingLibrary.delete_all_material_expressions(there)
        return there
    if there:
        unreal.EditorAssetLibrary.delete_asset(path)
    folder, _, last = path.rpartition("/")
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(last, folder, kind, factory)


def over_time(step):
    """Runs step(tick) once for every frame Unreal draws, until it returns True. For whatever needs real frames: light, hair, a picture."""
    STEPS.append(step)


@contextlib.contextmanager
def told():
    """Whatever goes wrong inside is said in the log and ends the run as a failure."""
    try:
        yield
    except Exception:
        STEPS.clear()
        lines = traceback.format_exc().strip().split("\n")
        fails(f"{lines[-1]} | {' | '.join(line.strip() for line in lines[-7:-1])}")        # what went wrong first, then where
