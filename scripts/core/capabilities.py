"""Hardware-aware capability probe and local/cloud compute router (Ports & Adapters).

Detects what hardware, neural weights, and cloud GPU transports are available at runtime,
then deterministically selects the highest-fidelity adapter for each pipeline stage without
requiring the user to memorize hardware-specific flags.

Supports:
  --compute auto  : Pick the best adapter available (local Mac MPS/Metal + automatic cloud GPU
                    burst for CUDA/SM6-only stages whenever a cloud worker is configured).
  --compute local : Force 100% local execution on this machine (zero cloud spend).
  --compute cloud : Route eligible heavy GPU stages (and optional SM6 beauty render) to the
                    configured cloud GPU worker (falls back cleanly with a warning if unconfigured).
"""
from dataclasses import dataclass, field, replace
import os, pathlib, platform, shutil, subprocess
from typing import Any, Dict, List, Optional, Protocol, Tuple

from core.ports import PipelineConfig


@dataclass(frozen=True)
class HardwareCapabilities:
    """Immutable snapshot of local hardware, installed model weights, and cloud GPU reachability."""
    os_name: str
    arch: str
    gpu_tier: str                          # "apple_mps_sm5" | "cuda_sm6" | "cpu"
    has_mps: bool
    has_cuda: bool
    has_unreal: bool
    has_blender: bool
    supports_true_hair_strands: bool       # True on DX12/Vulkan SM6; False on macOS Metal SM5
    available_reconstructors: Tuple[str, ...]
    cloud_provider: Optional[str] = None   # "modal" | "runpod" | "ssh" | "http" | None
    cloud_endpoint: Optional[str] = None
    cloud_hair_endpoint: Optional[str] = None
    cloud_unreal_sm6: bool = False


class CloudComputePort(Protocol):
    """Port implemented by any Phase 2 cloud GPU transport (Modal, RunPod, SSH/HTTP worker)."""
    provider: str

    def is_configured(self) -> bool: ...
    def describe(self) -> str: ...
    def dispatch(self, stage: str, bundle_dir: pathlib.Path, out_dir: pathlib.Path, params: Dict[str, Any]) -> Dict[str, Any]: ...


@dataclass(frozen=True)
class ExecutionRoute:
    """Resolved per-stage compute placement and selected concrete adapters."""
    compute_mode: str
    reconstructor: str
    renderer: str
    stage_placement: Dict[str, str] = field(default_factory=dict)
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def summary_line(self) -> str:
        places = ", ".join(f"{k}={v}" for k, v in self.stage_placement.items())
        return f"compute[{self.compute_mode}] reconstructor={self.reconstructor} renderer={self.renderer} ({places})"


def _check_venv_device(venv_py: pathlib.Path) -> Tuple[bool, bool]:
    """Quickly detect whether MPS or CUDA is available inside the neural Python environment."""
    if not venv_py.exists():
        return (platform.system() == "Darwin" and platform.machine() == "arm64", False)
    try:
        res = subprocess.run(
            [str(venv_py), "-c",
             "import torch; print(int(torch.backends.mps.is_available()), int(torch.cuda.is_available()))"],
            capture_output=True, text=True, timeout=6,
        )
        toks = res.stdout.strip().split()
        if len(toks) == 2:
            return (toks[0] == "1", toks[1] == "1")
    except Exception:
        pass
    return (platform.system() == "Darwin" and platform.machine() == "arm64", False)


def find_blender() -> Optional[str]:
    """Use the same executable for capability checks and rendering."""
    return shutil.which("blender") or next(
        (str(p) for p in sorted(pathlib.Path("/Applications").glob("Blender*.app/Contents/MacOS/Blender"))), None
    )


def detect_capabilities(root: pathlib.Path, engine_dir: Optional[pathlib.Path] = None) -> HardwareCapabilities:
    """Inspect local machine hardware, installed model weights, and cloud GPU environment."""
    os_name = platform.system()
    arch = platform.machine()
    venv_py = root / ".venv_mica/bin/python3"
    has_mps, has_cuda = _check_venv_device(venv_py)

    if has_cuda:
        gpu_tier = "cuda_sm6"
        supports_strands = True
    elif os_name == "Darwin" and (has_mps or arch == "arm64"):
        gpu_tier = "apple_mps_sm5"
        supports_strands = False
    else:
        gpu_tier = "cpu"
        supports_strands = False

    if engine_dir is None:
        engine_dir = pathlib.Path(os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8")) / "Engine"
    ue_bin = (
        engine_dir / "Binaries/Mac/UnrealEditor-Cmd"
        if os_name == "Darwin"
        else engine_dir / "Binaries/Linux/UnrealEditor-Cmd"
    )
    has_unreal = ue_bin.exists()
    has_blender = bool(find_blender())

    recons: List[str] = []
    has_flame = (root / "models/FLAME2020").exists() and any((root / "models/FLAME2020").rglob("generic_model.pkl"))
    if (root / "models/MICA/data/pretrained/mica.tar").exists() and has_flame:
        recons.append("mica")
    if (root / "models/3DDFA-V3/assets/net_recon.pth").exists() and (root / "models/3DDFA-V3/assets/face_model.npy").exists():
        recons.append("3ddfa3")
    recons.append("tps2d")

    cloud_provider = os.environ.get("MH_CLOUD_GPU_PROVIDER") or None
    cloud_endpoint = os.environ.get("MH_CLOUD_GPU_URL") or os.environ.get("MH_CLOUD_GPU_SSH") or None
    # Auto-detect Runpod credentials & endpoint IDs from environment or local .env (never prints or leaks secrets!)
    has_runpod_key = bool(os.environ.get("RUNPOD_API_KEY"))
    runpod_endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID") or None
    runpod_hair_endpoint_id = os.environ.get("RUNPOD_HAIR_ENDPOINT_ID") or None
    if (not has_runpod_key or not runpod_endpoint_id or not runpod_hair_endpoint_id) and (root / ".env").exists():
        try:
            for line in (root / ".env").read_text(errors="replace").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip("\"'")
                if k == "RUNPOD_API_KEY" and len(v) > 5:
                    has_runpod_key = True
                elif k == "RUNPOD_ENDPOINT_ID" and v and not v.startswith("runpod://"):
                    runpod_endpoint_id = runpod_endpoint_id or v
                elif k == "RUNPOD_HAIR_ENDPOINT_ID" and v and not v.startswith("runpod://"):
                    runpod_hair_endpoint_id = runpod_hair_endpoint_id or v
        except Exception:
            pass
    if not cloud_provider and has_runpod_key:
        cloud_provider = "runpod"
        cloud_endpoint = runpod_endpoint_id
    if cloud_endpoint and not cloud_provider:
        cloud_provider = "ssh" if "@" in cloud_endpoint and "://" not in cloud_endpoint else "http"
    cloud_unreal_sm6 = os.environ.get("MH_CLOUD_UNREAL_SM6", "0").lower() in ("1", "true", "yes")

    return HardwareCapabilities(
        os_name=os_name,
        arch=arch,
        gpu_tier=gpu_tier,
        has_mps=has_mps,
        has_cuda=has_cuda,
        has_unreal=has_unreal,
        has_blender=has_blender,
        supports_true_hair_strands=supports_strands or cloud_unreal_sm6,
        available_reconstructors=tuple(recons),
        cloud_provider=cloud_provider,
        cloud_endpoint=cloud_endpoint,
        cloud_hair_endpoint=runpod_hair_endpoint_id if has_runpod_key else None,
        cloud_unreal_sm6=cloud_unreal_sm6,
    )


def resolve_execution(cfg: PipelineConfig, caps: HardwareCapabilities) -> Tuple[PipelineConfig, ExecutionRoute]:
    """Resolve `auto` reconstructor and `auto|local|cloud` compute placement cleanly.

    Returns an updated immutable PipelineConfig plus an ExecutionRoute explaining
    which concrete backend runs each stage and where.
    """
    notes: List[str] = []

    # 1. Resolve reconstructor ("auto" picks highest-fidelity locally installed neural backend)
    recon = cfg.reconstructor
    if recon == "auto":
        for pref in ("mica", "3ddfa3", "tps2d"):
            if pref in caps.available_reconstructors:
                recon = pref
                break
        notes.append(f"auto-selected reconstructor '{recon}' from available {list(caps.available_reconstructors)}")
    elif recon not in caps.available_reconstructors and recon in ("mica", "3ddfa3"):
        fallback = next((r for r in ("3ddfa3", "mica", "tps2d") if r in caps.available_reconstructors), "tps2d")
        notes.append(f"reconstructor '{recon}' weights not found locally; falling back to '{fallback}'")
        recon = fallback

    # 2. Resolve compute placement
    mode = cfg.compute
    cloud_ready = bool(caps.cloud_provider and caps.cloud_endpoint)
    local_neural_tag = "local_cuda" if caps.has_cuda else ("local_mps" if caps.has_mps else "local_cpu")
    local_ue_tag = "local_sm6" if caps.has_cuda else "local_metal_sm5"

    if mode == "cloud" and not cloud_ready:
        hint = (
            "RUNPOD_API_KEY found, but RUNPOD_ENDPOINT_ID is not set (deploy cloud/runpod_worker first)"
            if caps.cloud_provider == "runpod"
            else "MH_CLOUD_GPU_URL / RUNPOD_ENDPOINT_ID not configured"
        )
        notes.append(f"cloud GPU requested, but {hint}; falling back to best local stack")
        effective_mode = "local_fallback"
    elif mode == "auto" and cloud_ready:
        effective_mode = "hybrid_cloud"
    elif mode == "cloud" and cloud_ready:
        effective_mode = "cloud"
    else:
        effective_mode = "local"

    use_cloud_face = effective_mode in ("cloud", "hybrid_cloud") and (mode == "cloud" or not caps.has_cuda)
    use_cloud_hair = (
        cfg.hair_mode != "stock"
        and bool(caps.cloud_hair_endpoint)
        and (mode in ("cloud", "auto") or cfg.hair_mode == "custom")
    )
    placement = {
        "build": local_ue_tag,
        "reconstruct": f"cloud_{caps.cloud_provider}" if use_cloud_face else local_neural_tag,
        "skin_detail": f"cloud_{caps.cloud_provider}" if (use_cloud_face and caps.cloud_provider == "runpod") else local_neural_tag,
        "hair": "cloud_runpod_hair" if use_cloud_hair else "stock_groom",
        "render": (
            f"cloud_unreal_sm6"
            if (effective_mode in ("cloud", "hybrid_cloud") and caps.cloud_unreal_sm6 and cfg.renderer == "unreal")
            else (local_ue_tag if cfg.renderer == "unreal" else "local_blender")
        ),
    }

    resolved_cfg = replace(cfg, reconstructor=recon)
    route = ExecutionRoute(
        compute_mode=effective_mode,
        reconstructor=recon,
        renderer=cfg.renderer,
        stage_placement=placement,
        notes=tuple(notes),
    )
    return resolved_cfg, route
