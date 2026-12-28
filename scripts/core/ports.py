"""Ports, immutable value objects, and composable profile configs for the MetaHuman pipeline.

Every pipeline stage depends only on these pure data structures and callable stage contracts,
so individual stages (conforming, side-profile depth, detail skin transfer, cloud rigging,
deterministic review) can be freely enabled, disabled, or swapped via profiles or flags.
"""
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class CharacterContext:
    """Immutable paths and metadata for a single character run."""
    root: Path
    char_dir: Path
    name: str
    out_dir: Path
    project_path: Path
    engine_dir: Path
    recipe_path: Path
    ref_albedo: Optional[Path] = None

    def record(self, data: dict) -> Path:
        """Keep run provenance in scratch storage. Tags are data, never output paths."""
        folder = self.out_dir / "records"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{time.time_ns()}.json"
        with path.open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        return path


@dataclass(frozen=True)
class PipelineConfig:
    """Declarative feature flags controlling which adapters run and how they behave."""
    profile: str = "full"
    compute: str = "auto"             # "auto" (best available local + cloud burst), "local", or "cloud"
    renderer: str = "unreal"          # "unreal" (default native UE 5.8 GPU studio) or "blender" (EEVEE fallback)
    reconstructor: str = "auto"       # "auto" (best installed neural 3D), "tps2d", "mica", or "3ddfa3"
    cloud: bool = False
    conform: bool = True
    conform_passes: int = 1
    side_source: str = "auto"         # "auto" (real side photo > clay), "real", "clay", "none"
    skin_mode: str = "detail"         # "stock" (pure Unreal skin), "detail" (delit freckles/lip-border/stubble map)
    hair_mode: str = "auto"           # "auto" (cloud SAFE-Hair .abc when configured & cloud enabled, else stock), "stock", "custom"
    nose_anchors: bool = True         # pin front nostrils/subnasale during 3D reconstruction
    symmetrize: bool = True           # 85% bilateral symmetry on mid-face controls
    auto_converge: bool = True        # auto-run feedback-weighted Pass 2 only if Pass 1 audit has geometric FAILs
    auto_calibrate_unreal: bool = True  # closed-loop Unreal skin/lip/iris/porcelain + Hair/Eyebrow/Beard Melanin
    render: bool = True
    overlay: bool = True
    review: bool = True
    review_tag: str = "latest"


@dataclass(frozen=True)
class StageResult:
    """Pure outcome returned by every pipeline adapter."""
    stage: str
    ok: bool
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


StageFn = Callable[[CharacterContext, PipelineConfig], StageResult]


class PipelinePort(Protocol):
    """Minimal protocol implemented by every swappable stage adapter."""
    name: str
    def __call__(self, ctx: CharacterContext, cfg: PipelineConfig) -> StageResult: ...


PROFILES: Dict[str, PipelineConfig] = {
    "baseline": PipelineConfig(
        profile="baseline",
        renderer="unreal",
        reconstructor="tps2d",
        conform=False,
        conform_passes=0,
        side_source="auto",
        skin_mode="stock",
        review=True,
        review_tag="baseline",
    ),
    "conform": PipelineConfig(
        profile="conform",
        renderer="unreal",
        reconstructor="tps2d",
        conform=True,
        conform_passes=1,
        side_source="auto",
        skin_mode="stock",
        review=True,
        review_tag="conform",
    ),
    "full": PipelineConfig(
        profile="full",
        renderer="unreal",
        reconstructor="tps2d",
        conform=True,
        conform_passes=1,
        side_source="auto",
        skin_mode="detail",
        review=True,
        review_tag="full",
    ),
    "full_r2": PipelineConfig(
        profile="full_r2",
        renderer="unreal",
        reconstructor="tps2d",
        conform=True,
        conform_passes=2,
        side_source="auto",
        skin_mode="detail",
        review=True,
        review_tag="full_r2",
    ),
    "auto": PipelineConfig(
        profile="auto",
        compute="auto",
        renderer="unreal",
        reconstructor="auto",
        conform=True,
        conform_passes=1,
        side_source="auto",
        skin_mode="detail",
        review=True,
        review_tag="auto",
    ),
    "neural3d": PipelineConfig(
        profile="neural3d",
        compute="auto",
        renderer="unreal",
        reconstructor="mica",
        conform=True,
        conform_passes=1,
        side_source="auto",
        skin_mode="detail",
        review=True,
        review_tag="neural3d",
    ),
    "3ddfa3": PipelineConfig(
        profile="3ddfa3",
        compute="auto",
        renderer="unreal",
        reconstructor="3ddfa3",
        conform=True,
        conform_passes=1,
        side_source="auto",
        skin_mode="detail",
        review=True,
        review_tag="3ddfa3",
    ),
}


def build_config(profile: str = "full", **overrides: Any) -> PipelineConfig:
    """Create an immutable PipelineConfig from a named profile plus explicit overrides."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Choose from: {', '.join(PROFILES)}")
    base = PROFILES[profile]
    clean = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **clean)
