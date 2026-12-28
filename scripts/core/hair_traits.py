"""Optional physical hair and beard traits shared by recipe validation and the offline groom (spec 0003)."""
from dataclasses import dataclass, fields
import json
import math
from typing import Optional


@dataclass(frozen=True)
class Graying:
    ratio: float = 0.0
    distribution: str = "none"
    white_roughness: float = 0.58


@dataclass(frozen=True)
class Traits:
    representation: str = "strands"
    pattern: str = "wavy"
    thickness: str = "medium"
    diameter_um: Optional[float] = None
    curl_class: Optional[int] = None
    ellipticity: float = 1.0
    graying: Graying = Graying()

    @property
    def width(self):
        """Nominal diameter in cm. Keep the established mesh width for recipes without measurements."""
        um = self.diameter_um or {"fine": 65, "medium": 90, "coarse": 100}[self.thickness]
        return um / 10000

    def on_head(self, scale):
        """Density is fitted in reference cm. Only measured widths are absolute on the final character."""
        return self.width / scale if self.diameter_um is not None else self.width

    @property
    def drift(self):
        """Relative angular scatter around the comb guides, also used for flyaways."""
        thickness = {"fine": 1.2, "medium": 1.0, "coarse": 0.8}[self.thickness]
        return thickness * {"straight": 0.65, "wavy": 1.0, "curly": 1.15, "coily": 1.25}[self.pattern]


def _block(data, kind, path):
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be an object")
    unknown = data.keys() - {f.name for f in fields(kind)}
    if unknown:
        raise ValueError(f"{path}: unknown fields {sorted(unknown)}")


def _choice(value, allowed, path):
    if value not in allowed:
        raise ValueError(f"{path} must be one of {', '.join(allowed)}")


def _number(value, low, high, path):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{path} must be a number between {low} and {high}")


def parse(recipe, key="hair_traits"):
    """Read one optional block. Reject typos instead of silently rendering the default groom."""
    data = recipe.get(key, {})
    _block(data, Traits, key)
    gray = data.get("graying", {})
    _block(gray, Graying, key + ".graying")
    traits = Traits(**{**data, "graying": Graying(**gray)})
    _choice(traits.pattern, ("straight", "wavy", "curly", "coily"), key + ".pattern")
    _choice(traits.representation, ("strands", "helical_strands", "volume_plus_coils"), key + ".representation")
    _choice(traits.thickness, ("fine", "medium", "coarse"), key + ".thickness")
    if "curl_class" in data and (type(traits.curl_class) is not int or not 1 <= traits.curl_class <= 8):
        raise ValueError(f"{key}.curl_class must be an integer from 1 to 8")
    if "diameter_um" in data:
        _number(traits.diameter_um, 0, math.inf, key + ".diameter_um")
        if traits.diameter_um <= 0:
            raise ValueError(f"{key}.diameter_um must be positive")
    _number(traits.ellipticity, 1, 2.2, key + ".ellipticity")
    g = traits.graying
    _choice(g.distribution, ("none", "temples", "salt_and_pepper", "uniform"), key + ".graying.distribution")
    _number(g.ratio, 0, 1, key + ".graying.ratio")
    _number(g.white_roughness, 0, 1, key + ".graying.white_roughness")
    if g.ratio and g.distribution == "none":
        raise ValueError(f"{key}.graying requires a distribution when ratio is positive")
    return traits


def load(home):
    recipe = json.loads((home / "recipe.json").read_text())
    parse(recipe, "beard_traits")
    return parse(recipe)
