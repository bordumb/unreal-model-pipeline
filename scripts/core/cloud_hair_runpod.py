"""Runpod Serverless Lane 2 Hair Groom Transport (`CloudHairPort`).

Dispatches a character's front / 3/4 / side reference photos + conformed MetaHuman
`head_0.obj` to the deployed `metahuman-hair3d` Runpod RTX 4090 Flash worker and unpacks
the resulting Unreal Engine 5.8 Alembic `.abc` Groom (`out/<name>/<name>_hair.abc`) +
optional `.obj` strand curves + `cloud_hair_meta.json`.

Security:
  - Reads `RUNPOD_API_KEY` and `RUNPOD_HAIR_ENDPOINT_ID` from process env or repo `.env`
    silently without ever printing, logging, or returning secret values.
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


class CloudHairTransportError(RuntimeError):
    """Raised when Lane 2 cloud hair groom dispatch fails cleanly."""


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


def _resolve_hair_runpod_config(root: pathlib.Path) -> Tuple[Optional[str], Optional[str]]:
    """Return `(api_key, hair_endpoint_id)` from process env first, then repo `.env`."""
    dotenv = _read_dotenv_values(root)
    api_key = os.environ.get("RUNPOD_API_KEY") or dotenv.get("RUNPOD_API_KEY")
    endpoint_id = os.environ.get("RUNPOD_HAIR_ENDPOINT_ID") or dotenv.get("RUNPOD_HAIR_ENDPOINT_ID")
    if endpoint_id and endpoint_id.startswith("runpod://"):
        endpoint_id = None
    return (api_key or None), (endpoint_id or None)


def _import_hair_codec(root: pathlib.Path):
    import importlib.util

    mod_name = "_runpod_hair_io_codec"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    codec_path = root / "cloud/runpod_hair_worker/io_codec.py"
    spec = importlib.util.spec_from_file_location(mod_name, codec_path)
    if spec is None or spec.loader is None:
        raise CloudHairTransportError(f"Could not load hair io_codec from {codec_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _collect_hair_photos(char_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    """Strictly collect ONLY canonical studio reference photos from `reference/` (NEVER reads `inputs/`!)."""
    from core.canonical_refs import CanonicalReferenceError, require_canonical_refs

    try:
        canon = require_canonical_refs(char_dir, required=("albedo_prop", "side_profile"))
    except CanonicalReferenceError as ex:
        raise CloudHairTransportError(str(ex)) from ex

    photos: Dict[str, pathlib.Path] = {}
    if "hair_front" in canon:
        photos["front_neutral"] = canon["hair_front"]
    else:
        clean_ref = out_dir / "albedo_clean.png"
        photos["front_ref"] = clean_ref if clean_ref.exists() else canon["albedo_prop"]
    photos["side_profile"] = canon["side_profile"]
    if "three_quarter" in canon:
        photos["three_quarter"] = canon["three_quarter"]
    return photos


def _http_json(url: str, api_key: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 45) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "unreal-model-pipeline/lane2-hair",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise CloudHairTransportError(f"Runpod HTTP {e.code} on {url.split('/v2/')[-1]}: {body}") from e
    except Exception as e:
        raise CloudHairTransportError(f"Runpod hair request error: {type(e).__name__}: {e}") from e


class RunpodHairTransport:
    """Concrete Lane 2 `CloudComputePort`-compatible adapter for Runpod Hair Groom generation."""

    provider: str = "runpod_hair"

    def __init__(
        self,
        root: pathlib.Path,
        endpoint_id: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: int = 540,
        poll_interval_s: float = 2.5,
    ) -> None:
        self.root = pathlib.Path(root)
        env_key, env_ep = _resolve_hair_runpod_config(self.root)
        self._api_key = api_key or env_key
        self._endpoint_id = endpoint_id or env_ep
        self.timeout_s = int(timeout_s)
        self.poll_interval_s = float(poll_interval_s)

    def is_configured(self) -> bool:
        """True only when BOTH `RUNPOD_API_KEY` and `RUNPOD_HAIR_ENDPOINT_ID` are set."""
        return bool(self._api_key and self._endpoint_id)

    def describe(self) -> str:
        if not self._api_key:
            return "runpod_hair (missing RUNPOD_API_KEY)"
        if not self._endpoint_id:
            return (
                "runpod_hair (RUNPOD_API_KEY found; set RUNPOD_HAIR_ENDPOINT_ID "
                "after `cd cloud/runpod_hair_worker && rp flash deploy`)"
            )
        return f"runpod_hair serverless endpoint={self._endpoint_id}"

    def _invoke_async_and_poll(self, input_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit via `/run` (cold-start safe, 90s upload timeout) and poll `/status/<job_id>` cleanly."""
        assert self._api_key and self._endpoint_id

        run_url = f"{RUNPOD_INVOKE_BASE}/{self._endpoint_id}/run"
        submitted = _http_json(run_url, self._api_key, {"input": input_payload}, timeout=90)
        job_id = submitted.get("id")
        if not job_id:
            raise CloudHairTransportError(f"Runpod hair /run did not return a job id: {submitted}")

        status_url = f"{RUNPOD_INVOKE_BASE}/{self._endpoint_id}/status/{job_id}"
        deadline = time.monotonic() + self.timeout_s
        last_status = None
        while time.monotonic() < deadline:
            res = _http_json(status_url, self._api_key, None, timeout=30)
            st = res.get("status")
            if st != last_status:
                print(f"  [runpod-hair] job {job_id} status={st}")
                last_status = st
            if st == "COMPLETED":
                out = res.get("output")
                if not isinstance(out, dict):
                    raise CloudHairTransportError(f"Runpod hair job {job_id} returned non-dict output")
                return out
            if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise CloudHairTransportError(f"Runpod hair job {job_id} {st}: {res.get('error', 'unknown error')}")
            time.sleep(self.poll_interval_s)

        raise CloudHairTransportError(f"Runpod hair job {job_id} timed out after {self.timeout_s}s")

    def dispatch(
        self,
        stage: str,
        bundle_dir: pathlib.Path,
        out_dir: pathlib.Path,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Dispatch `hair_groom` generation to Runpod Serverless and unpack `<name>_hair.abc`."""
        if not self.is_configured():
            raise CloudHairTransportError(f"Runpod hair transport not configured: {self.describe()}")
        if stage not in ("hair_groom", "reconstruct_hair_groom"):
            raise CloudHairTransportError(f"Unsupported stage '{stage}' for Lane 2 hair worker")

        opts = params or {}
        char_dir = pathlib.Path(bundle_dir)
        out_dir = pathlib.Path(out_dir)
        char_name = str(opts.get("character_name") or char_dir.name)
        head_obj = out_dir / "head_0.obj"
        if not head_obj.exists():
            raise CloudHairTransportError(f"Missing conformed MetaHuman head mesh: {head_obj}")

        photos = _collect_hair_photos(char_dir, out_dir)
        if not photos:
            raise CloudHairTransportError(f"No reference photos found under {char_dir}")

        codec = _import_hair_codec(self.root)
        points = out_dir / "points.json"
        payload_b64, req_info = codec.pack_hair_request_bundle(
            character_name=char_name,
            head_obj_path=head_obj,
            photos=photos,
            points_json_path=points if points.exists() else None,
            max_photo_side=int(opts.get("max_photo_side", 1280)),
        )
        print(
            f"  [runpod-hair] dispatching {stage} to {self._endpoint_id} "
            f"(photos={req_info['photos']}, payload={req_info['b64_bytes'] / 1e6:.2f} MB)"
        )

        worker_input = {
            "payload_tar_b64": payload_b64,
            "options": {
                "curl_gain": float(opts.get("curl_gain", 1.3)),
                "refine": bool(opts.get("refine", False)),
                "refine_iters": int(opts.get("refine_iters", 0)),
                "max_strands": int(opts.get("max_strands", 10_000)),
                "points_per_strand": int(opts.get("points_per_strand", 16)),
                "n_guides": int(opts.get("n_guides", 512)),
                "root_width_cm": float(opts.get("root_width_cm", 0.0085)),
                "tip_width_cm": float(opts.get("tip_width_cm", 0.0032)),
                "coord_mode": str(opts.get("coord_mode", "unreal_zup")),
                "include_obj_fallback": bool(opts.get("include_obj_fallback", True)),
                "seed": int(opts.get("seed", 0)),
            },
        }
        resp = self._invoke_async_and_poll(worker_input)
        if not resp.get("ok") or "bundle_tar_b64" not in resp:
            raise CloudHairTransportError(f"Hair worker returned error/incomplete response: {resp.get('error', resp)}")

        return codec.unpack_hair_response_bundle(resp, out_dir, char_name)
