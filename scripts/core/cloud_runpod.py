"""Runpod Serverless Phase 2 Cloud Compute Transport (`CloudComputePort`).

Implements `CloudComputePort` from `scripts/core/capabilities.py` so `pipeline.py run <char>
--compute cloud` (and `--compute auto` whenever `RUNPOD_ENDPOINT_ID` is configured) dispatches
multi-view 3D head conformation + 4K delit albedo + 4K Unreal normal baking to the deployed
Runpod RTX 4090 Flash worker and falls back cleanly if unconfigured or unreachable.

Security:
  - Reads `RUNPOD_API_KEY` and `RUNPOD_ENDPOINT_ID` from environment or repo `.env`
    without ever printing, logging, or returning secret values.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


RUNPOD_INVOKE_BASE = os.environ.get("RUNPOD_INVOKE_URL", "https://api.runpod.ai/v2").rstrip("/")


class CloudTransportError(RuntimeError):
    """Raised when a cloud GPU dispatch fails and the caller may fall back locally."""


def _read_dotenv_values(root: pathlib.Path) -> Dict[str, str]:
    """Read key=value pairs from `<root>/.env` silently (never prints or exports secrets)."""
    vals: Dict[str, str] = {}
    env_path = root / ".env"
    if not env_path.exists():
        return vals
    try:
        for raw in env_path.read_text(errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k and v:
                vals[k] = v
    except Exception:
        pass
    return vals


def _resolve_runpod_config(root: pathlib.Path) -> Tuple[Optional[str], Optional[str]]:
    """Return `(api_key, endpoint_id)` from process env first, then repo `.env`."""
    dotenv = _read_dotenv_values(root)
    api_key = os.environ.get("RUNPOD_API_KEY") or dotenv.get("RUNPOD_API_KEY")
    endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID") or dotenv.get("RUNPOD_ENDPOINT_ID")
    if endpoint_id and endpoint_id.startswith("runpod://"):
        endpoint_id = None
    return (api_key or None), (endpoint_id or None)


def _import_codec(root: pathlib.Path):
    import importlib.util

    mod_name = "_runpod_face_io_codec"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    codec_path = root / "cloud/runpod_worker/io_codec.py"
    spec = importlib.util.spec_from_file_location(mod_name, codec_path)
    if spec is None or spec.loader is None:
        raise CloudTransportError(f"Could not load face io_codec from {codec_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _collect_character_photos(char_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    """Strictly collect ONLY canonical studio reference photos from `reference/` (NEVER reads `inputs/`!).

    Deterministically raises `CloudTransportError` if required canonical studio files are missing.
    """
    from core.canonical_refs import CanonicalReferenceError, require_canonical_refs

    try:
        canon = require_canonical_refs(char_dir, required=("albedo_prop", "side_profile"))
    except CanonicalReferenceError as ex:
        raise CloudTransportError(str(ex)) from ex

    photos: Dict[str, pathlib.Path] = {}
    clean_ref = out_dir / "albedo_clean.png"
    photos["front_ref"] = clean_ref if clean_ref.exists() else canon["albedo_prop"]
    photos["side_profile"] = canon["side_profile"]
    if "three_quarter" in canon:
        photos["three_quarter"] = canon["three_quarter"]
    return photos


def _http_json(url: str, api_key: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "unreal-model-pipeline/phase2",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise CloudTransportError(f"Runpod HTTP {e.code} on {url.split('/v2/')[-1]}: {body}") from e
    except Exception as e:
        raise CloudTransportError(f"Runpod request error: {type(e).__name__}: {e}") from e


def _reconstruct_target_obj(head_obj_path: pathlib.Path, verts_json_path: pathlib.Path, out_obj_path: pathlib.Path, codec) -> None:
    """Write `target_head.obj` locally from `head_0.obj` + cloud `target_head_verts.json`."""
    vdata = json.loads(verts_json_path.read_text())
    target_pts = vdata.get("target", [])
    verts, uvs, tris_v, tris_vt = codec.parse_part0_obj(head_obj_path.read_text(errors="replace"))
    if len(target_pts) != len(verts):
        return
    with open(out_obj_path, "w") as f:
        for pt in target_pts:
            f.write(f"v {pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}\n")
        for vt in uvs:
            f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
        f.write("usemtl part_0\n")
        for tv, tvt in zip(tris_v, tris_vt):
            f.write(
                f"f {int(tv[0])+1}/{int(tvt[0])+1} "
                f"{int(tv[1])+1}/{int(tvt[1])+1} "
                f"{int(tv[2])+1}/{int(tvt[2])+1}\n"
            )


class RunpodCloudTransport:
    """Concrete `CloudComputePort` adapter talking to Runpod Serverless `/run` + `/status`."""

    provider: str = "runpod"

    def __init__(
        self,
        root: pathlib.Path,
        endpoint_id: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: int = 480,
        poll_interval_s: float = 2.5,
    ) -> None:
        self.root = pathlib.Path(root)
        env_key, env_ep = _resolve_runpod_config(self.root)
        self._api_key = api_key or env_key
        self._endpoint_id = endpoint_id or env_ep
        self.timeout_s = int(timeout_s)
        self.poll_interval_s = float(poll_interval_s)

    def is_configured(self) -> bool:
        """True only when BOTH a Runpod API key and a deployed endpoint ID are present."""
        return bool(self._api_key and self._endpoint_id)

    def describe(self) -> str:
        if not self._api_key:
            return "runpod (missing RUNPOD_API_KEY)"
        if not self._endpoint_id:
            return "runpod (RUNPOD_API_KEY found; set RUNPOD_ENDPOINT_ID after `rp flash deploy`)"
        return f"runpod serverless endpoint={self._endpoint_id}"

    def _invoke_async_and_poll(self, input_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit via `/run` (cold-start safe, 90s upload timeout) and poll `/status/<job_id>` cleanly."""
        assert self._api_key and self._endpoint_id

        run_url = f"{RUNPOD_INVOKE_BASE}/{self._endpoint_id}/run"
        submitted = _http_json(run_url, self._api_key, {"input": input_payload}, timeout=90)
        job_id = submitted.get("id")
        if not job_id:
            raise CloudTransportError(f"Runpod /run did not return a job id: {submitted}")

        status_url = f"{RUNPOD_INVOKE_BASE}/{self._endpoint_id}/status/{job_id}"
        deadline = time.monotonic() + self.timeout_s
        last_status = None
        while time.monotonic() < deadline:
            res = _http_json(status_url, self._api_key, None, timeout=30)
            st = res.get("status")
            if st != last_status:
                print(f"  [runpod] job {job_id} status={st}")
                last_status = st
            if st == "COMPLETED":
                out = res.get("output")
                if not isinstance(out, dict):
                    raise CloudTransportError(f"Runpod job {job_id} returned non-dict output")
                return out
            if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise CloudTransportError(f"Runpod job {job_id} {st}: {res.get('error', 'unknown error')}")
            time.sleep(self.poll_interval_s)

        raise CloudTransportError(
            f"Runpod job {job_id} timed out after {self.timeout_s}s "
            f"(check with `runpodctl serverless status {self._endpoint_id} {job_id}`)"
        )

    def dispatch(
        self,
        stage: str,
        bundle_dir: pathlib.Path,
        out_dir: pathlib.Path,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Dispatch a character stage (`reconstruct` / `reconstruct_face4k`) to Runpod Serverless."""
        if not self.is_configured():
            raise CloudTransportError(f"Runpod transport not configured: {self.describe()}")
        if stage not in ("reconstruct", "reconstruct_face4k", "skin_detail"):
            raise CloudTransportError(f"Unsupported cloud stage '{stage}' for Runpod face worker")

        char_dir = pathlib.Path(bundle_dir)
        out_dir = pathlib.Path(out_dir)
        head_obj = out_dir / "head_0.obj"
        if not head_obj.exists():
            raise CloudTransportError(f"Missing base MetaHuman head mesh: {head_obj}")

        codec = _import_codec(self.root)
        photos = _collect_character_photos(char_dir, out_dir)
        if not photos:
            raise CloudTransportError(f"No input/reference face photos found under {char_dir}")

        base_skin = out_dir / "skin.png"
        tracked = out_dir / "tracked_curves.json"
        points = out_dir / "points.json"

        payload_b64, req_info = codec.pack_request_bundle(
            head_obj_path=head_obj,
            photos=photos,
            base_skin_path=base_skin if base_skin.exists() else None,
            tracked_curves_path=tracked if tracked.exists() else None,
            points_json_path=points if points.exists() else None,
            max_photo_side=int(params.get("max_photo_side", 1536)),
        )
        print(
            f"  [runpod] dispatching {stage} to {self._endpoint_id} "
            f"(photos={req_info['photos']}, payload={req_info['b64_bytes'] / 1e6:.2f} MB)"
        )

        # Deployed `@app.queue` functions receive job `input` keys as keyword arguments
        worker_input = {
            "payload_tar_b64": payload_b64,
            "options": {
                "tex_size": int(params.get("tex_size", 4096)),
                "denoising_steps": int(params.get("denoising_steps", 4)),
                "processing_resolution": int(params.get("processing_resolution", 768)),
                "opt_steps": int(params.get("opt_steps", 120)),
                "opt_lr": float(params.get("opt_lr", 0.015)),
            },
        }
        resp = self._invoke_async_and_poll(worker_input)
        if not resp.get("ok") or "bundle_tar_b64" not in resp:
            raise CloudTransportError(f"Worker returned error/incomplete response: {resp.get('error', resp)}")

        meta = codec.unpack_response_bundle(resp, out_dir)
        verts_json = out_dir / "target_head_verts.json"
        if verts_json.exists():
            _reconstruct_target_obj(head_obj, verts_json, out_dir / "target_head.obj", codec)

        return meta
