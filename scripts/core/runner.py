"""Pure functional pipeline composition engine.

Builds an ordered sequence of swappable StageFn callables from a declarative PipelineConfig
and executes them cleanly, short-circuiting on the first failure.
"""
import json, pathlib, time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from core import adapters as ad
from core.capabilities import ExecutionRoute, detect_capabilities, resolve_execution
from core.ports import CharacterContext, PipelineConfig, StageFn, StageResult


def _pick_renderer(cfg: PipelineConfig, use_stock_skin: bool = False) -> StageFn:
    if cfg.renderer == "blender":
        return ad.blender_render_adapter(use_stock_skin=use_stock_skin)
    return ad.unreal_render_adapter(use_stock_skin=use_stock_skin)


def compose_stages(cfg: PipelineConfig) -> List[Tuple[str, StageFn]]:
    """Pure function mapping a PipelineConfig to the exact ordered stage list to run."""
    stages: List[Tuple[str, StageFn]] = [
        ("validate", ad.validate_adapter),
        ("build", ad.unreal_build_adapter),
    ]

    if cfg.conform and cfg.conform_passes > 0:
        for p in range(1, cfg.conform_passes + 1):
            # Render stock skin + track before each conform pass so tracking locks to pure geometry
            stages.append((f"render_pre_conform_p{p}", _pick_renderer(cfg, use_stock_skin=True)))
            stages.append((f"track_p{p}", ad.unreal_track_adapter))
            # If this is pass > 1, run deterministic feedback review first so pass 2 auto-boosts failing zones!
            if p > 1:
                stages.append((f"feedback_review_p{p - 1}", ad.review_adapter(force_retrack=False, tag_override="p1_feedback")))
            stages.append((f"conform_p{p}", ad.unreal_conform_adapter))

        # Clean delit facial detail (freckles, lip border, beard stubble) works in BOTH native Unreal 5.8 and Blender!
        if cfg.skin_mode != "stock":
            if cfg.renderer == "blender":
                stages.append(("render_post_conform_stock", ad.blender_render_adapter(use_stock_skin=True)))
                stages.append(("track_post_conform", ad.unreal_track_adapter))
                stages.append(("albedo", ad.skin_detail_adapter))
                stages.append(("render_pre_color_calib", ad.blender_render_adapter(use_stock_skin=False)))
                stages.append(("calibrate_color", ad.render_color_calibrate_adapter))
            else:
                stages.append(("albedo", ad.skin_detail_adapter))

    # Optional Lane 2 Runpod custom 3D hair groom (runs after head conformation so strands snap to final scalp)
    if cfg.hair_mode != "stock" and (cfg.compute in ("cloud", "auto") or cfg.hair_mode == "custom"):
        stages.append(("hair", ad.cloud_hair_adapter))

    if cfg.render:
        stages.append(("render_final", _pick_renderer(cfg, use_stock_skin=(cfg.skin_mode == "stock"))))
    if cfg.overlay:
        stages.append(("overlay", ad.overlay_adapter))
    if cfg.review:
        stages.append(("review", ad.review_adapter(force_retrack=True)))

    return stages


def _has_geometric_fail(rep: dict) -> List[str]:
    """Return list of failing geometric audit reasons that justify an automatic closed-loop Pass 2."""
    if not isinstance(rep, dict):
        return []
    reasons: List[str] = []
    sil = rep.get("silhouette", {})
    if sil.get("chin_grade") == "FAIL":
        reasons.append(f"chin_vertical={sil.get('chin_y_err_mm'):+.1f}mm")
    for sname, sdata in sil.get("slices", {}).items():
        if sdata.get("grade") == "FAIL":
            reasons.append(f"width_{sname}={sdata.get('width_err_mm'):+.1f}mm")
    for gname, gdata in rep.get("front_curve_groups", {}).items():
        if gdata.get("grade") == "FAIL":
            reasons.append(f"front_{gname}={gdata.get('rms_mm')}mm")
    sp = rep.get("side_profile") or {}
    if sp.get("grade") == "FAIL":
        reasons.append(f"side_profile={sp.get('overall_rms_mm')}mm")
    for zname, zdata in sp.get("zones", {}).items():
        if zdata.get("grade") == "FAIL":
            reasons.append(f"side_{zname}={zdata.get('rms_mm')}mm")
    return reasons


def _fmt_dur(sec: float) -> str:
    if sec < 60.0:
        return f"{sec:.1f}s"
    m = int(sec // 60)
    s = sec - m * 60.0
    return f"{m}m {s:04.1f}s"


def _reproduce_command(ctx: CharacterContext, cfg: PipelineConfig) -> str:
    """Build the exact canonical CLI command that reproduces this pipeline run."""
    parts = [
        "python3 pipeline.py run",
        ctx.name,
        f"--profile {cfg.profile}",
        f"--compute {cfg.compute}",
        f"--renderer {cfg.renderer}",
        f"--reconstructor {cfg.reconstructor}",
        f"--side-source {cfg.side_source}",
        f"--skin-mode {cfg.skin_mode}",
        f"--hair-mode {cfg.hair_mode}",
    ]
    if not cfg.auto_converge:
        parts.append("--no-auto-converge")
    if not cfg.nose_anchors:
        parts.append("--no-nose-anchors")
    if not cfg.symmetrize:
        parts.append("--no-symmetry")
    if not cfg.review:
        parts.append("--no-review")
    if cfg.cloud:
        parts.append("--cloud")
    if cfg.review_tag:
        parts.append(f"--tag {cfg.review_tag}")
    return " ".join(parts)


def _record_run(
    ctx: CharacterContext,
    cfg: PipelineConfig,
    caps,
    route: ExecutionRoute,
    stage_times: List[Tuple[str, float, bool]],
    total_s: float,
    results: List[StageResult],
) -> pathlib.Path:
    """Retain workflow settings, timings and metrics without copying generated assets."""
    tag = cfg.review_tag or f"{route.compute_mode}_{cfg.profile}"
    last_rev = next((r for r in reversed(results) if r.stage == "review" and isinstance(r.metrics, dict)), None)
    rep = last_rev.metrics if last_rev else {}
    calib_path = ctx.out_dir / "auto_unreal_calib.json"
    calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}

    cfg_doc = {
        "schema_version": 1,
        "character": ctx.name,
        "output_label": tag,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ok": all(r.ok for r in results),
        "reproduce_command": _reproduce_command(ctx, cfg),
        "workflow": asdict(cfg),
        "stage_placement": route.stage_placement,
        "hardware": {
            "os": caps.os_name,
            "arch": caps.arch,
            "gpu_tier": caps.gpu_tier,
            "cloud_provider": caps.cloud_provider,
            "cloud_endpoint": caps.cloud_endpoint,
            "cloud_hair_endpoint": caps.cloud_hair_endpoint,
        },
        "stages_executed": [
            {"stage": s, "elapsed_s": round(dt, 2), "ok": ok}
            for s, dt, ok in stage_times
        ],
        "timing": {"total_s": round(total_s, 2), "total_human": _fmt_dur(total_s)},
        "quality_summary": {
            "composite_geometric_rms_mm": rep.get("composite_geometric_rms_mm"),
            "eyelids_rms_mm": rep.get("front_curve_groups", {}).get("eyelids", {}).get("rms_mm"),
            "lips_outer_rms_mm": rep.get("front_curve_groups", {}).get("lips_outer", {}).get("rms_mm"),
            "chin_y_err_mm": rep.get("silhouette", {}).get("chin_y_err_mm"),
            "eyebrows_grade": rep.get("eyebrows", {}).get("grade"),
            "mean_skin_chroma_de": rep.get("mean_skin_chroma_de"),
        } if rep else {},
        "unreal_calibration": calib,
    }
    record = ctx.record(cfg_doc)
    print(f"  run record -> {record}")
    return record


def _write_and_print_timings(
    ctx: CharacterContext,
    cfg: PipelineConfig,
    stage_times: List[Tuple[str, float, bool]],
    total_s: float,
    route: ExecutionRoute = None,
):
    print("== pipeline timing telemetry ==")
    rows = []
    for sname, dt, ok in stage_times:
        pct = (100.0 * dt / total_s) if total_s > 0 else 0.0
        status = "OK" if ok else "FAIL"
        print(f"  {sname:<24s} {_fmt_dur(dt):>9s}  ({pct:4.1f}%)  [{status}]")
        rows.append({"stage": sname, "elapsed_s": round(dt, 2), "pct": round(pct, 1), "ok": ok})
    print(f"  {'TOTAL':<24s} {_fmt_dur(total_s):>9s}  (100.0%)")
    tag = cfg.review_tag or cfg.profile
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    tpath = ctx.out_dir / f"timings_{tag}.json"
    tpath.write_text(json.dumps({
        "character": ctx.name,
        "profile": cfg.profile,
        "compute": route.compute_mode if route else cfg.compute,
        "renderer": cfg.renderer,
        "reconstructor": cfg.reconstructor,
        "skin_mode": cfg.skin_mode,
        "stage_placement": route.stage_placement if route else {},
        "total_s": round(total_s, 2),
        "total_human": _fmt_dur(total_s),
        "stages": rows,
    }, indent=2) + "\n")
    print(f"  saved {tpath}")


def run_pipeline(ctx: CharacterContext, cfg: PipelineConfig) -> List[StageResult]:
    """Execute the composed stage plan with hardware-aware routing & full wall-clock telemetry."""
    t_total0 = time.perf_counter()
    caps = detect_capabilities(ctx.root, ctx.engine_dir)
    cfg, route = resolve_execution(cfg, caps)
    print(f"hardware [{caps.os_name}/{caps.arch} {caps.gpu_tier}]: {route.summary_line()}")
    for note in route.notes:
        print(f"  routing note: {note}")

    # Clear stale Pass 1 feedback/calibration/projected state on a fresh pipeline run
    stale_files = ["review_report_p1_feedback.json", "auto_unreal_calib.json", "skin_projected.png", "cloud_reconstruct_meta.json"]
    if cfg.hair_mode != "stock" and (cfg.compute in ("cloud", "auto") or cfg.hair_mode == "custom"):
        stale_files.append("cloud_hair_meta.json")
    for stale in stale_files:
        p = ctx.out_dir / stale
        if p.exists():
            p.unlink()

    plan = compose_stages(cfg)
    print(f"plan [{cfg.profile}]: " + " -> ".join(name for name, _ in plan))
    results: List[StageResult] = []
    stage_times: List[Tuple[str, float, bool]] = []

    def _exec(stage_name: str, fn: StageFn) -> StageResult:
        print(f"== stage: {stage_name} ==")
        t0 = time.perf_counter()
        res = fn(ctx, cfg)
        dt = time.perf_counter() - t0
        res = replace(res, elapsed_s=round(dt, 2))
        results.append(res)
        stage_times.append((stage_name, dt, res.ok))
        print(f"  [{stage_name}] finished in {_fmt_dur(dt)} ({'OK' if res.ok else 'FAIL'})")
        return res

    for name, fn in plan:
        res = _exec(name, fn)
        if not res.ok:
            print(f"FAILS  [{name}] {res.summary}")
            _write_and_print_timings(ctx, cfg, stage_times, time.perf_counter() - t_total0, route)
            return results

    # Automatic closed-loop Pass 2 convergence (runs ONLY if Pass 1 audit still has geometric FAILs!)
    if cfg.auto_converge and cfg.conform and cfg.conform_passes == 1 and cfg.review and results:
        last_rev = next((r for r in reversed(results) if r.stage == "review"), None)
        fail_reasons = _has_geometric_fail(last_rev.metrics) if last_rev else []
        if fail_reasons:
            print(f"== auto-converge Pass 2 triggered by geometric FAILs: {', '.join(fail_reasons)} ==")
            (ctx.out_dir / "review_report_p1_feedback.json").write_text(json.dumps(last_rev.metrics, indent=2) + "\n")
            p2_stages: List[Tuple[str, StageFn]] = [
                ("conform_auto_p2", ad.unreal_conform_adapter),
            ]
            if cfg.skin_mode != "stock":
                p2_stages.append(("albedo_auto_p2", ad.skin_detail_adapter))
            p2_stages.append(("render_auto_p2", _pick_renderer(cfg, use_stock_skin=(cfg.skin_mode == "stock"))))
            if cfg.overlay:
                p2_stages.append(("overlay_auto_p2", ad.overlay_adapter))
            p2_stages.append(("review_auto_p2", ad.review_adapter(force_retrack=True)))
            for name, fn in p2_stages:
                res = _exec(name, fn)
                if not res.ok:
                    print(f"FAILS  [{name}] {res.summary}")
                    _write_and_print_timings(ctx, cfg, stage_times, time.perf_counter() - t_total0, route)
                    return results
        else:
            print("== auto-converge: Pass 1 passed all geometric thresholds (no Pass 2 needed) ==")

    total_s = time.perf_counter() - t_total0
    _write_and_print_timings(ctx, cfg, stage_times, total_s, route)
    _record_run(ctx, cfg, caps, route, stage_times, total_s, results)
    return results
