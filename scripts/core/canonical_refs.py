"""Choose the studio sheets for the profile pipeline and the photo checker.

The front and profile are required. Optional sheets support individual stages.
Resolve exact stems in reference/ in the order given by ALLOWED_EXTS. Files
under inputs/ can trigger a migration hint but never supply a reference.
See docs/reference_headshots.md for the photographic requirements.
"""
from __future__ import annotations

import pathlib
from typing import Dict, Iterable, List, Optional, Tuple


ALLOWED_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg")

REQUIRED_CANONICAL_REFS: Tuple[str, ...] = (
    "albedo_prop",
    "side_profile",
)

OPTIONAL_CANONICAL_REFS: Tuple[str, ...] = (
    "matte_clay",
    "full_body",
    "three_quarter",
    "hair_front",
)

ALL_CANONICAL_REFS: Tuple[str, ...] = REQUIRED_CANONICAL_REFS + OPTIONAL_CANONICAL_REFS


class CanonicalReferenceError(RuntimeError):
    """Raised when required canonical reference files are missing or non-compliant."""


def find_canonical_file(ref_dir: pathlib.Path, stem: str) -> Optional[pathlib.Path]:
    """Return exact canonical `reference/<stem>.{png,jpg,jpeg}` if present, else None."""
    if not ref_dir.exists():
        return None
    for ext in ALLOWED_EXTS:
        cand = ref_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def resolve_canonical_refs(char_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    """Resolve ONLY exact canonical filenames inside `<char_dir>/reference/`. Never reads `inputs/`."""
    ref_dir = pathlib.Path(char_dir) / "reference"
    found: Dict[str, pathlib.Path] = {}
    for stem in ALL_CANONICAL_REFS:
        p = find_canonical_file(ref_dir, stem)
        if p is not None:
            found[stem] = p
    return found


def validate_canonical_refs(
    char_dir: pathlib.Path,
    required: Iterable[str] = REQUIRED_CANONICAL_REFS,
) -> Tuple[Dict[str, pathlib.Path], List[str], List[str]]:
    """Validate strict canonical studio references.

    Returns `(found_map, hard_faults, warnings)`.
    """
    char_dir = pathlib.Path(char_dir)
    ref_dir = char_dir / "reference"
    found = resolve_canonical_refs(char_dir)
    faults: List[str] = []
    warnings: List[str] = []

    for stem in required:
        if stem not in found:
            legacy_in = next((char_dir / "inputs" / f"{stem}{ext}" for ext in ALLOWED_EXTS if (char_dir / "inputs" / f"{stem}{ext}").is_file()), None)
            if legacy_in is not None:
                faults.append(
                    f"missing canonical reference/{stem}.{{png,jpg,jpeg}} "
                    f"(found legacy inputs/{legacy_in.name} — move/copy clean studio sheet into reference/)"
                )
            else:
                faults.append(f"missing required canonical studio reference: reference/{stem}.{{png,jpg,jpeg}}")

    # Flag any unexpected non-canonical image files sitting inside reference/
    if ref_dir.exists():
        for p in sorted(ref_dir.iterdir()):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.suffix.lower() in ALLOWED_EXTS and p.stem not in ALL_CANONICAL_REFS:
                warnings.append(
                    f"non-canonical file reference/{p.name} will be IGNORED "
                    f"(only exact canonical names {list(ALL_CANONICAL_REFS)} are ever used)"
                )

    return found, faults, warnings


def require_canonical_refs(
    char_dir: pathlib.Path,
    required: Iterable[str] = REQUIRED_CANONICAL_REFS,
) -> Dict[str, pathlib.Path]:
    """Return resolved canonical refs or raise `CanonicalReferenceError` to hard-block execution."""
    found, faults, _ = validate_canonical_refs(char_dir, required=required)
    if faults:
        raise CanonicalReferenceError(
            "Blocked run — canonical studio reference check failed:\n  - " + "\n  - ".join(faults)
        )
    return found
