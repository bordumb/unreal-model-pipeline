"""Select the optional native beard asset for import and delivery."""
from pathlib import Path
import json


def enabled(home):
    """An old output file alone must never switch facial hair on."""
    recipe = Path(home) / "recipe.json"
    if not recipe.is_file():
        return False
    block = json.loads(recipe.read_text()).get("beard_traits", {})
    if not isinstance(block, dict):
        raise ValueError("beard_traits must be an object")
    return bool(block)


def parts(home):
    return ("Beard",) if enabled(home) else ()


def preset(home):
    """Return the Unreal preset hair spec from recipe.json when hair.preset is enabled."""
    recipe = Path(home) / "recipe.json"
    if not recipe.is_file():
        return None
    block = json.loads(recipe.read_text()).get("hair", {})
    if not isinstance(block, dict) or not block.get("preset"):
        return None
    style = block.get("style")
    if not isinstance(style, str) or not style.strip():
        raise ValueError("hair.preset requires a non-empty hair.style")
    params = block.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("hair.params must be an object")
    return {"style": style.strip(), "params": params}
