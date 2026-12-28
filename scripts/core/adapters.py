"""Concrete swappable adapters implementing the pipeline stage ports.

Each adapter is a thin, stateless callable `(ctx, cfg) -> StageResult` wrapping Unreal 5.8,
Blender EEVEE, 3D Thin-Plate Spline reconstruction, frequency-separated skin detail baking,
or deterministic facial metrology.
"""
import io, json, os, pathlib, re, shutil, subprocess, time
from typing import Optional, Tuple

from core import hair_traits
from core.canonical_refs import find_canonical_file, require_canonical_refs, validate_canonical_refs
from core.capabilities import find_blender
from core.ports import CharacterContext, PipelineConfig, StageResult

PLUGINS = ["MetaHumanCharacter", "PythonScriptPlugin", "EditorScriptingUtilities", "GeometryScripting", "HairStrands", "AlembicHairImporter"]
PORCELAIN = (0.80, 0.59, 0.52)


def _ensure_project(ctx: CharacterContext):
    ctx.project_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.project_path.write_text(json.dumps(
        {"FileVersion": 3, "EngineAssociation": "5.8", "Plugins": [{"Name": p, "Enabled": True} for p in PLUGINS]},
        indent="\t",
    ))
    cfg_dir = ctx.project_path.parent / "Config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ini_path = cfg_dir / "DefaultEngine.ini"
    if not ini_path.exists() or "r.HairStrands.Streaming=False" not in ini_path.read_text(errors="replace"):
        ini_path.write_text(
            "[DevOptions.Shaders]\n"
            "bAllowCompilingThroughWorkers=True\n\n"
            "[/Script/Engine.RendererSettings]\n"
            "r.HairStrands.Strands=True\n"
            "r.HairStrands.Cards=True\n"
            "r.HairStrands.Binding=True\n"
            "r.HairStrands.Streaming=False\n"
            "r.HairStrands.UseCardsInsteadOfStrands=True\n"
            "r.HairStrands.Visibility.MSAA.SamplePerPixel=1\n"
            "r.DefaultFeature.AntiAliasing=2\n"
            "r.SupportSkyAtmosphere=True\n"
        )


def _guard_unreal(ctx: CharacterContext):
    if subprocess.run(["pgrep", "-f", f"UnrealEditor.*{ctx.project_path.name}"], capture_output=True).returncode == 0:
        raise RuntimeError(f"another UnrealEditor run is active on {ctx.project_path.name}; wait for it to finish")


def _run_unreal(ctx: CharacterContext, script_rel: str, env_var: str, job_dict: dict, tag: str, offscreen: bool):
    _guard_unreal(ctx)
    _ensure_project(ctx)
    job_file = ctx.project_path.parent / f"{tag.lower()}_job_{os.getpid()}.json"
    log_file = ctx.project_path.parent / f"{tag.lower()}_log_{os.getpid()}.txt"
    job_file.write_text(json.dumps(job_dict))
    cmd = [
        "nice", "-n", "10",
        str(ctx.engine_dir / "Binaries/Mac/UnrealEditor-Cmd"),
        str(ctx.project_path),
        f"-ExecutePythonScript={ctx.root / script_rel}",
        "-RenderOffscreen" if offscreen else "-nullrhi",
        "-unattended", "-nosplash", "-nosound",
        f"-abslog={log_file}",
    ]
    began = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, env_var: str(job_file)})
    # Watchdog for macOS UE 5.8 post-"Log file closed" atexit spin: once UE cleanly closes its log
    # after saving assets, give it 12s to exit normally before cleanly ending the wedged child.
    closed_at = None
    while proc.poll() is None:
        time.sleep(2.0)
        if log_file.exists():
            try:
                tail = log_file.read_text(errors="replace")[-1200:]
                if "Log file closed," in tail:
                    if closed_at is None:
                        closed_at = time.time()
                    elif time.time() - closed_at > 12.0:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        break
            except OSError:
                pass
    for left in subprocess.run(["pgrep", "-f", f"CrashReportClient.*pid-{proc.pid}-"], capture_output=True, text=True).stdout.split():
        try:
            os.kill(int(left), 15)
        except OSError:
            pass
    spoken = re.findall(rf"LogPython: {tag} (.*)", log_file.read_text(errors="replace")) if log_file.exists() else []
    for line in spoken:
        print(" ", line[:300])
    mode = "Metal offscreen" if offscreen else "nullrhi"
    elapsed = time.time() - began
    print(f"  Unreal ({mode}) took {elapsed:.0f}s")
    job_file.unlink(missing_ok=True)
    if not spoken or not spoken[-1].endswith("done"):
        raise RuntimeError(f"Unreal {tag.lower()} did not finish cleanly. See {log_file}")
    return spoken, elapsed


def _extract_uasset_images(uasset_path: pathlib.Path, char_out: pathlib.Path) -> Tuple[int, int]:
    from PIL import Image
    data = uasset_path.read_bytes()
    jpegs, pngs = [], []
    for start in sorted(m.start() for m in re.finditer(rb"\x89PNG\r\n\x1a\n|\xff\xd8\xff", data)):
        try:
            im = Image.open(io.BytesIO(data[start:]))
            im.load()
            if im.format == "JPEG":
                jpegs.append(Image.merge("RGB", im.convert("RGB").split()[::-1]))
            elif im.format == "PNG":
                pngs.append(im.convert("RGB"))
        except Exception:
            pass
    for im, kind in zip(pngs, ("skin", "bumps", "creases")):
        im.save(char_out / f"{kind}.png")
    if jpegs:
        sheet = Image.new("RGB", (sum(j.width for j in jpegs), jpegs[0].height))
        x = 0
        for j in jpegs:
            sheet.paste(j, (x, 0))
            x += j.width
        sheet.save(char_out / "unreal_thumbs.png")
    return len(jpegs), len(pngs)


def _paler(colour, fair):
    import numpy as np
    light = np.clip(colour, 0.004, 1.0) ** 2.2
    usual = np.median(light[light.sum(2) > 0.1], axis=0)
    red = light[..., 0] / light[..., 1] / (usual[0] / usual[1])
    much = (fair * (1.0 - 0.6 * np.clip((red - 1.12) / 0.5, 0.0, 1.0)))[..., None]
    return (light ** (1.0 + much * (np.log(PORCELAIN) / np.log(usual) - 1.0))) ** (1.0 / 2.2)


def _fit_cards_for_character(ctx: CharacterContext, rec: dict):
    import fit_cards
    styles_root = ctx.root / "out/styles"
    for kind in ("hair", "brows"):
        if kind not in rec:
            continue
        st = rec[kind]["style"]
        st_dir = styles_root / st
        if (st_dir / "standard_head.obj").exists() and (st_dir / "cards_0.obj").exists():
            msg = fit_cards.fit(st_dir / "standard_head.obj", st_dir / "cards_0.obj", ctx.out_dir / "head_0.obj", ctx.out_dir / f"{kind}_0.obj")
            print(f"  {kind} ({st}): {msg}")


def _resolve_side_spec(ctx: CharacterContext, cfg: PipelineConfig):
    if cfg.side_source == "none":
        return None
    import camera_math
    if cfg.side_source == "clay":
        clay = find_canonical_file(ctx.char_dir / "reference", "matte_clay")
        return (clay, (0.64, 1.0), "right") if clay else None
    if cfg.side_source == "real":
        spec = camera_math.resolve_side_profile_source(ctx.char_dir)
        return spec if (spec[0] and spec[0].stem == "side_profile") else None
    return camera_math.resolve_side_profile_source(ctx.char_dir)


# ---------------------------------------------------------------------------
# Concrete Stage Adapters
# ---------------------------------------------------------------------------

def validate_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    rec = json.loads(ctx.recipe_path.read_text())
    faults = []
    warnings = []
    for key in ("hair_traits", "beard_traits"):
        try:
            hair_traits.parse(rec, key)
        except ValueError as error:
            faults.append(str(error))
    if abs(sum(rec.get("mix", {}).values()) - 1.0) > 0.03:
        faults.append("mix weights must sum to 1.0")
    for k in ("mix", "skin", "eyes", "hair", "brows"):
        if k not in rec:
            faults.append(f"missing {k}")
    # Check tagged hair & brow style catalog so structural asset mismatches are flagged BEFORE Unreal launches!
    cat_path = ctx.root / "scripts/style_catalog.json"
    if cat_path.exists():
        cat = json.loads(cat_path.read_text())
        h_style = rec.get("hair", {}).get("style")
        b_style = rec.get("brows", {}).get("style")
        h_info = cat.get("hair", {}).get(h_style)
        b_info = cat.get("brows", {}).get(b_style)
        if h_info:
            if h_info.get("has_bangs"):
                warnings.append(f"hair '{h_style}' has bangs (will obscure forehead/brows)")
            if h_info.get("hairline") == "high":
                warnings.append(f"hair '{h_style}' has a high hairline (may make forehead appear taller)")
            if not h_info.get("nape_clean", True):
                warnings.append(f"hair '{h_style}' has loose/flared ends behind the neck")
        if b_info and not b_info.get("has_cards", True):
            warnings.append(f"brows '{b_style}' has 0 preview card verts (native Unreal Groom-only)")
    for w in warnings:
        print(f"  catalog warning: {w}")

    # Strict Canonical Studio Reference Gate: deterministically BLOCKS any run missing the exact
    # expected studio reference filenames under `reference/` (raw `inputs/` photos are NEVER used!).
    _, ref_faults, ref_warnings = validate_canonical_refs(ctx.char_dir)
    faults.extend(ref_faults)
    for w in ref_warnings:
        warnings.append(w)
        print(f"  canonical ref warning: {w}")

    # Deterministic Reference Photo Quality Gate (catches bad side-profile backdrops & uneven albedo lighting
    # BEFORE Unreal ever launches!)
    import camera_math as cm
    side_spec = _resolve_side_spec(ctx, cfg)
    if side_spec and side_spec[0] and pathlib.Path(side_spec[0]).exists():
        try:
            import numpy as np
            sp = cm.extract_side_profile_from_image(side_spec[0], crop_x_frac=side_spec[1], facing=side_spec[2])
            xs = sp["xs_front_px"]
            med_d2 = float(np.median(np.abs(np.diff(xs, n=2))))
            nose_proj = float(xs[sp["nose_tip_i"]] - xs[sp["nasion_i"]])
            if med_d2 > 1.5 or nose_proj < 10.0:
                warnings.append(f"side profile '{pathlib.Path(side_spec[0]).name}' looks noisy/flat (jitter={med_d2:.2f}px, nose_proj={nose_proj:.1f}px) — check backdrop contrast!")
                print(f"  photo quality warning: {warnings[-1]}")
        except Exception as ex:
            warnings.append(f"side profile extraction failed on {pathlib.Path(side_spec[0]).name}: {ex}")
            print(f"  photo quality warning: {warnings[-1]}")

    if faults:
        return StageResult("validate", False, "; ".join(faults))
    return StageResult("validate", True, f"{ctx.name}: recipe valid ({len(warnings)} warnings)", {"warnings": warnings})


def unreal_build_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    rec = json.loads(ctx.recipe_path.read_text())
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    styles = [rec[k]["style"] for k in ("hair", "brows") if k in rec]
    _, elapsed = _run_unreal(
        ctx,
        "scripts/unreal/build_character.py",
        "MH_PIPE_JOB",
        {"characters": {ctx.name: rec}, "styles": styles, "out": str(ctx.root / "out"), "cloud": bool(cfg.cloud)},
        tag="PIPE",
        offscreen=True,
    )
    uasset = ctx.project_path.parent / f"Content/Characters/{ctx.name}.uasset"
    nj, npg = _extract_uasset_images(uasset, ctx.out_dir)
    print(f"  extracted {nj} native Unreal thumbnails and {npg} skin maps from {uasset.name}")
    _fit_cards_for_character(ctx, rec)
    return StageResult("build", True, f"built {uasset.name} in {elapsed:.0f}s", {"elapsed_s": round(elapsed, 1)})


def unreal_render_adapter(use_stock_skin: Optional[bool] = None):
    """Factory returning a native Unreal Engine 5.8 headless Metal GPU studio preview renderer.

    Spawns the real MetaHuman preview actor in Epic's Studio lighting environment, optionally injects
    our clean delit facial detail map (freckles, lip border, beard stubble) directly into Unreal's
    live Face MaterialInstanceDynamic while keeping 100% of native SSS/Normals/Grooms, ticks real
    GPU frames, captures 2x supersampled views, and stitches headshots.png + full_body.png.
    """
    def _render_ue(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
        from PIL import Image
        import camera_math as cm

        head_obj = ctx.out_dir / "head_0.obj"
        if head_obj.exists():
            _, _, _, _, top_z_cm = cm.load_head_part0(head_obj)
        else:
            rec = json.loads(ctx.recipe_path.read_text())
            top_z_cm = float(rec.get("body", {}).get("height", 174.0))

        force_stock = use_stock_skin if use_stock_skin is not None else (cfg.skin_mode == "stock")
        proj_skin = ctx.out_dir / "skin_projected.png"
        cloud_normal = ctx.out_dir / "skin_normal.png"
        custom_hair_abc = ctx.out_dir / f"{ctx.name}_hair.abc"
        custom_hair_meta = ctx.out_dir / "cloud_hair_meta.json"
        job = {
            "name": ctx.name,
            "char_out": str(ctx.out_dir),
            "top_z_cm": round(float(top_z_cm), 2),
            "styles_dir": str(ctx.root / "out/styles"),
            "supersample": 2,
        }
        if proj_skin.exists() and not force_stock:
            job["skin_detail_path"] = str(proj_skin)
            body_proj = ctx.out_dir / "body_projected.png"
            if body_proj.exists():
                job["body_skin_path"] = str(body_proj)
        if cloud_normal.exists() and not force_stock:
            job["skin_normal_path"] = str(cloud_normal)
        if (cfg.hair_mode == "custom" or (cfg.hair_mode != "stock" and not force_stock)) and custom_hair_abc.exists():
            job["custom_hair_abc"] = str(custom_hair_abc)
            if custom_hair_meta.exists():
                job["custom_hair_meta"] = str(custom_hair_meta)

        _, elapsed = _run_unreal(
            ctx,
            "scripts/unreal/render_unreal.py",
            "MH_RENDER_JOB",
            job,
            tag="URENDER",
            offscreen=True,
        )

        # Lanczos downsample 2x supersampled Unreal PNGs to canonical hs_*/fb_* and stitch contact sheets
        for prefix, degs, target_sz, sheet_name in [
            ("hs", (0, 38, 90), (640, 800), "headshots.png"),
            ("fb", (0, 35, 90), (720, 1280), "full_body.png"),
        ]:
            shots = []
            for d in degs:
                src = ctx.out_dir / f"ue_{prefix}_{d}.png"
                dst = ctx.out_dir / f"{prefix}_{d}.png"
                if not src.exists():
                    return StageResult("render", False, f"Unreal render missing {src}")
                im = Image.open(src).convert("RGB")
                if im.size != target_sz:
                    im = im.resize(target_sz, Image.BOX)
                im.save(dst)
                shots.append(im)
            sheet = Image.new("RGB", (sum(s.width for s in shots), shots[0].height))
            x = 0
            for s in shots:
                sheet.paste(s, (x, 0))
                x += s.width
            sheet.save(ctx.out_dir / sheet_name)
            skin_lbl = "delit-detail" if "skin_detail_path" in job else "stock"
            print(f"  rendered {ctx.out_dir / sheet_name} ({sheet.size[0]}x{sheet.size[1]}) [Unreal 5.8 GPU, {skin_lbl}]")

        return StageResult("render", True, f"rendered native Unreal 5.8 studio views in {elapsed:.0f}s", {"renderer": "unreal", "elapsed_s": round(elapsed, 1)})
    return _render_ue


def blender_render_adapter(use_stock_skin: Optional[bool] = None):
    """Factory returning a pure render adapter (forces stock skin or obeys cfg.skin_mode)."""
    def _render(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
        import numpy as np
        from PIL import Image
        from scipy.spatial import cKDTree

        rec = json.loads(ctx.recipe_path.read_text())
        skin_arr = np.asarray(Image.open(ctx.out_dir / "skin.png").convert("RGB"), dtype=float) / 255.0
        skin_fair = _paler(skin_arr, rec["skin"].get("fair", 0.0))
        Image.fromarray((np.clip(skin_fair, 0, 1) * 255 + 0.5).astype(np.uint8)).save(ctx.out_dir / "skin_look.png")

        force_stock = use_stock_skin if use_stock_skin is not None else (cfg.skin_mode == "stock")
        active_skin_path = (
            (ctx.out_dir / "skin_projected.png")
            if ((ctx.out_dir / "skin_projected.png").exists() and not force_stock)
            else (ctx.out_dir / "skin_look.png")
        )
        active_skin = np.asarray(Image.open(active_skin_path).convert("RGB"), dtype=float) / 255.0
        h, w, _ = active_skin.shape
        neck_patch = active_skin[int(h * 0.80):int(h * 0.92), int(w * 0.35):int(w * 0.65)]
        med_lin = np.median(neck_patch.reshape(-1, 3), axis=0) ** 2.2
        body_rgb = f"{med_lin[0]:.4f},{med_lin[1]:.4f},{med_lin[2]:.4f}"

        # Clean head-to-body collarbone seam trim
        if (ctx.out_dir / "body_0.obj").exists():
            head_v = np.array([[float(x) for x in l.split()[1:]] for l in open(ctx.out_dir / "head_0.obj") if l.startswith("v ")])
            tree = cKDTree(head_v)
            verts, vts, faces = [], [], []
            with open(ctx.out_dir / "body_0.obj") as f:
                for line in f:
                    if line.startswith("v "):
                        verts.append([float(x) for x in line.split()[1:]])
                    elif line.startswith("vt "):
                        vts.append(line)
                    elif line.startswith("f "):
                        faces.append(line)
            v_arr = np.array(verts)
            kept = []
            for line in faces:
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                c = v_arr[idx].mean(axis=0)
                dist, _ = tree.query(c)
                if dist < 0.25 and c[2] > 140.0:
                    continue
                kept.append(line)
            with open(ctx.out_dir / "body_trimmed.obj", "w") as out:
                for v in verts:
                    out.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
                out.writelines(vts)
                out.write("usemtl part_0\n")
                out.writelines(kept)

        blender = find_blender()
        cmd = [
            "nice", "-n", "10", blender, "-b", "--factory-startup",
            "-P", str(ctx.root / "scripts/render_blender.py"), "--",
            str(ctx.out_dir), str(ctx.recipe_path), str(ctx.root / "out/styles"),
        ]
        ren_env = {**os.environ, "BODY_SKIN_RGB": body_rgb, "USE_STOCK_SKIN": "1" if force_stock else "0"}
        res = subprocess.run(cmd, capture_output=True, text=True, env=ren_env)
        if "RENDER_DONE" not in res.stdout:
            return StageResult("render", False, "Blender render failed:\n" + res.stdout[-600:] + res.stderr[-600:])

        for prefix, degs, out_name in [("hs", (0, 38, 90), "headshots.png"), ("fb", (0, 35, 90), "full_body.png")]:
            paths = [ctx.out_dir / f"{prefix}_{d}.png" for d in degs]
            if all(p.exists() for p in paths):
                shots = [Image.open(p).convert("RGB") for p in paths]
                sheet = Image.new("RGB", (sum(s.width for s in shots), shots[0].height))
                x = 0
                for s in shots:
                    sheet.paste(s, (x, 0))
                    x += s.width
                sheet.save(ctx.out_dir / out_name)
                print(f"  rendered {ctx.out_dir / out_name} ({sheet.size[0]}x{sheet.size[1]})")
        skin_label = "stock" if force_stock else active_skin_path.stem
        return StageResult("render", True, f"rendered headshots & full_body ({skin_label})")
    return _render


def unreal_track_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    if not ctx.ref_albedo:
        return StageResult("track", False, f"no reference/albedo_prop.* in {ctx.char_dir}")
    hs0 = ctx.out_dir / "hs_0.png"
    if not hs0.exists():
        return StageResult("track", False, f"no {hs0} (run render first)")
    # Clean cyan proportion grid lines from reference BEFORE tracking so Unreal's face detector never fails on gridded sheets!
    import camera_math as cm
    clean_ref = ctx.out_dir / "albedo_clean.png"
    cm.clean_albedo_reference(ctx.ref_albedo, out_path=clean_ref)
    out_json = ctx.out_dir / "tracked_curves.json"
    _, elapsed = _run_unreal(
        ctx,
        "scripts/unreal/track_images.py",
        "MH_TRACK_JOB",
        {"images": {"ref": str(clean_ref), "render": str(hs0)}, "out": str(out_json)},
        tag="TRACK",
        offscreen=False,
    )
    print(f"  tracked curves saved: {out_json}")
    return StageResult("track", True, f"tracked 16 curves in {elapsed:.0f}s")


def unreal_conform_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    if not ctx.ref_albedo:
        return StageResult("conform", False, f"no reference/albedo_prop.* in {ctx.char_dir}")
    tracked_json = ctx.out_dir / "tracked_curves.json"
    hs0 = ctx.out_dir / "hs_0.png"
    if not tracked_json.exists() or (hs0.exists() and hs0.stat().st_mtime > tracked_json.stat().st_mtime):
        tr = unreal_track_adapter(ctx, cfg)
        if not tr.ok:
            return tr

    side_spec = _resolve_side_spec(ctx, cfg)
    fb_path = ctx.out_dir / "review_report_p1_feedback.json"

    # Geometry is reconstructed locally. Optional cloud skin detail runs separately.
    if cfg.reconstructor in ("mica", "3ddfa3"):
        backend_spec = {
            "mica": ("scripts/mica_infer.py", "mica_result.npz", "MICA_DONE", "MICA"),
            "3ddfa3": ("scripts/ddfa3_infer.py", "ddfa3_result.npz", "DDFA3_DONE", "3DDFA-V3"),
        }[cfg.reconstructor]
        infer_script, npz_name, done_tok, label = backend_spec
        neural_npz = ctx.out_dir / npz_name
        neural_py = ctx.root / ".venv_mica/bin/python3"
        clean_ref = ctx.out_dir / "albedo_clean.png"
        # On Pass 2 (feedback-weighted residual refinement), reuse Pass 1's cached neural 3D mesh!
        if not (fb_path.exists() and neural_npz.exists()):
            if not neural_py.exists():
                return StageResult("conform", False, f"Neural 3D Python environment missing at {neural_py}")
            canon_refs = require_canonical_refs(ctx.char_dir)
            imgs = [str(clean_ref if clean_ref.exists() else canon_refs["albedo_prop"])]
            if "three_quarter" in canon_refs:
                imgs.append(str(canon_refs["three_quarter"]))
            res_n = subprocess.run(
                [str(neural_py), str(ctx.root / infer_script), str(ctx.out_dir)] + imgs,
                capture_output=True, text=True,
            )
            if done_tok not in res_n.stdout:
                return StageResult("conform", False, f"{label} inference failed:\n" + res_n.stdout[-500:] + res_n.stderr[-500:])
            print(" ", [l for l in res_n.stdout.splitlines() if done_tok in l][-1])

        # Extract deterministic 106-point neural anatomical landmarks (~0.3s) for nose, jaw, and brow precision
        lm106_json = ctx.out_dir / "landmarks_106.json"
        if neural_py.exists() and hs0.exists() and (clean_ref.exists() or ctx.ref_albedo):
            res_lm = subprocess.run(
                [str(neural_py), str(ctx.root / "scripts/landmarks_106.py"),
                 str(clean_ref if clean_ref.exists() else ctx.ref_albedo), str(hs0), str(lm106_json)],
                capture_output=True, text=True,
            )
            if "LM106_DONE" not in res_lm.stdout:
                lm106_json = None

        import reconstruct_neural3d
        stats = reconstruct_neural3d.reconstruct_from_mica(
            neural_npz,
            ctx.out_dir / "head_0.obj",
            ctx.out_dir / "points.json",
            ctx.out_dir / "target_head.obj",
            ctx.out_dir / "reconstruct_debug.json",
            ref_albedo_path=ctx.ref_albedo,
            side_spec=side_spec,
            tracked_json_path=tracked_json,
            ren_front_path=hs0,
            nose_anchors=cfg.nose_anchors,
            symmetrize=cfg.symmetrize,
            feedback_report_path=fb_path if fb_path.exists() else None,
            lm106_json_path=lm106_json if (lm106_json and lm106_json.exists()) else None,
        )
        src_note = stats.get("side_profile_source", "none")
        print(f"  {label} 3D head target reconstructed (side={src_note}, scale={stats['procrustes_scale']}, neural_pts={stats['mica_surface_controls']}): {stats['num_unique_verts']} verts, {stats['num_control_points']} controls, mean shift {stats['mean_face_disp_mm']} mm (max {stats['max_face_disp_mm']} mm)")
    else:
        import reconstruct_head
        stats = reconstruct_head.reconstruct(
            ctx.out_dir / "head_0.obj",
            ctx.ref_albedo,
            side_spec,
            tracked_json,
            ctx.out_dir / "target_head.obj",
            ctx.out_dir / "reconstruct_debug.json",
            ren_front_path=hs0,
            nose_anchors=cfg.nose_anchors,
            symmetrize=cfg.symmetrize,
            feedback_report_path=fb_path if fb_path.exists() else None,
        )
        src_note = stats.get("side_profile_source", "none")
        print(f"  3D head target reconstructed (side={src_note}): {stats['num_unique_verts']} unique verts, {stats['num_control_points']} controls, mean face shift {stats['mean_face_disp_mm']} mm (max {stats['max_face_disp_mm']} mm)")

    # Closed-loop native Unreal appearance calibration (skin u/v, accents, porcelain foundation, Hair/Eyebrow Melanin)
    calib_json_path = None
    if cfg.renderer == "unreal" and cfg.auto_calibrate_unreal and ctx.ref_albedo and hs0.exists():
        import calibrate_unreal
        calib_path = ctx.out_dir / "auto_unreal_calib.json"
        calib = calibrate_unreal.compute_unreal_calibration(
            ctx.recipe_path, ctx.ref_albedo, hs0, tracked_json, calib_path,
            prev_calib_path=calib_path if fb_path.exists() else None,
            picker_path=ctx.root / "out/styles/iris_color_picker.png",
        )
        calib_json_path = str(calib_path)
        lip_acc = calib["skin"]["accents"].get("lips", [])
        print(
            f"  auto-calib Unreal: skin u={calib['skin']['u']:.3f}, v={calib['skin']['v']:.3f} "
            f"(dL_rel={calib['skin']['mean_dL_rel']:+.1f}, da={calib['skin']['mean_da']:+.1f}, db={calib['skin']['mean_db']:+.1f}), "
            f"lips={lip_acc} (da={calib['skin'].get('lip_da', 0):+.1f}), "
            f"foundation={calib['foundation'].get('intensity', 0.0):.2f}, "
            f"brows Mel={calib['eyebrows']['Melanin']:.3f} (refC={calib['eyebrows']['ref_contrast_L']}/renC={calib['eyebrows']['ren_contrast_L']}), "
            f"hair Mel={calib['hair']['Melanin']:.3f}"
        )

    conform_job = {
        "name": ctx.name,
        "char_out": str(ctx.out_dir),
        "target_verts_json": str(ctx.out_dir / "target_head_verts.json"),
    }
    if calib_json_path:
        conform_job["calib_json"] = calib_json_path
    _, elapsed = _run_unreal(
        ctx,
        "scripts/unreal/conform_head.py",
        "MH_CONFORM_JOB",
        conform_job,
        tag="CONFORM",
        offscreen=True,
    )
    uasset = ctx.project_path.parent / f"Content/Characters/{ctx.name}.uasset"
    if uasset.exists():
        nj, npg = _extract_uasset_images(uasset, ctx.out_dir)
        print(f"  extracted {nj} updated native Unreal thumbnails and {npg} skin maps")
    rec = json.loads(ctx.recipe_path.read_text())
    _fit_cards_for_character(ctx, rec)
    return StageResult("conform", True, f"conformed in {elapsed:.0f}s (mean shift {stats['mean_face_disp_mm']} mm)", stats)


def skin_detail_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    if cfg.skin_mode == "stock":
        return StageResult("albedo", True, "skipped (skin_mode=stock)")
    # When `--compute cloud` (or `auto` with Runpod face endpoint configured), run 4K Marigold IID
    # delit albedo + 4K high-pass micro-normal baking on the ALREADY-CONFORMED clean head mesh!
    if cfg.compute in ("cloud", "auto"):
        from core.cloud_runpod import CloudTransportError, RunpodCloudTransport
        transport = RunpodCloudTransport(ctx.root)
        if transport.is_configured():
            try:
                cloud_meta = transport.dispatch(
                    stage="skin_detail",
                    bundle_dir=ctx.char_dir,
                    out_dir=ctx.out_dir,
                    params={"tex_size": 4096, "opt_steps": 0},
                )
                cloud_albedo = ctx.out_dir / "skin_albedo.png"
                cloud_normal = ctx.out_dir / "skin_normal.png"
                if cloud_albedo.exists():
                    shutil.copy2(cloud_albedo, ctx.out_dir / "skin_projected.png")
                    info = {
                        "mode": "runpod_4k_marigold_iid",
                        "albedo": str(cloud_albedo),
                        "normal": str(cloud_normal) if cloud_normal.exists() else None,
                        "metrics": cloud_meta.get("metrics", {}),
                    }
                    print(f"  baked Runpod RTX 4090 4K delit albedo + high-pass micro-normal: {cloud_albedo.name} / {cloud_normal.name}")
                    return StageResult("albedo", True, "baked Runpod 4K delit albedo + micro-normal", info)
            except CloudTransportError as ex:
                print(f"  cloud 4K skin warning ({ex}); falling back to local skin detail baker")
    if not ctx.ref_albedo:
        return StageResult("albedo", False, f"no reference/albedo_prop.* in {ctx.char_dir}")
    tracked_json = ctx.out_dir / "tracked_curves.json"
    hs0 = ctx.out_dir / "hs_0.png"
    if not tracked_json.exists() or (hs0.exists() and hs0.stat().st_mtime > tracked_json.stat().st_mtime):
        tr = unreal_track_adapter(ctx, cfg)
        if not tr.ok:
            return tr
    import project_albedo
    # In native Unreal mode, use freshly extracted Unreal skin.png as the exact UV-matched base!
    base_skin = (
        ctx.out_dir / "skin.png"
        if (cfg.renderer == "unreal" and (ctx.out_dir / "skin.png").exists())
        else (ctx.out_dir / "skin_look.png" if (ctx.out_dir / "skin_look.png").exists() else ctx.out_dir / "skin.png")
    )
    rec = json.loads(ctx.recipe_path.read_text())
    has_facial_hair = bool(rec.get("grooms", {}).get("beard") or rec.get("grooms", {}).get("mustache"))
    info = project_albedo.bake_projected_albedo(
        ctx.out_dir / "head_0.obj",
        ctx.ref_albedo,
        base_skin,
        tracked_json,
        ctx.out_dir / "skin_projected.png",
        clean_ref_path=ctx.out_dir / "albedo_clean.png",
        render_front_path=hs0 if hs0.exists() else None,
        allow_stubble=has_facial_hair,
    )
    print(f"  detail-only UV skin saved: {ctx.out_dir / 'skin_projected.png'} ({info})")
    return StageResult("albedo", True, f"baked clean skin detail ({info['mode']})", info)


def cloud_hair_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    """Lane 2 Runpod RTX 4090 SAFE-Hair 3D strand groom reconstruction -> UE 5.8 `.abc` Groom."""
    if cfg.hair_mode == "stock":
        return StageResult("hair", True, "skipped (hair_mode=stock)")
    if cfg.compute == "local" and cfg.hair_mode != "custom":
        return StageResult("hair", True, "skipped (compute=local; using stock MetaHuman hair)")

    from core.cloud_hair_runpod import CloudHairTransportError, RunpodHairTransport

    transport = RunpodHairTransport(ctx.root)
    if not transport.is_configured():
        msg = f"skipped ({transport.describe()}; keeping stock MetaHuman hair)"
        print(f"  {msg}")
        return StageResult("hair", True, msg)

    try:
        meta = transport.dispatch(
            stage="hair_groom",
            bundle_dir=ctx.char_dir,
            out_dir=ctx.out_dir,
            params={"character_name": ctx.name},
        )
        m = meta.get("metrics", {})
        abc_path = ctx.out_dir / f"{ctx.name}_hair.abc"
        print(
            f"  Runpod RTX 4090 hair groom saved: {abc_path.name} "
            f"(strands={m.get('n_strands', '?')}, guides={m.get('n_guides', '?')}, "
            f"runtime={m.get('runtime_s', '?')}s)"
        )
        return StageResult("hair", True, f"generated {abc_path.name} ({m.get('n_strands', '?')} strands)", m)
    except CloudHairTransportError as ex:
        print(f"  cloud hair warning ({ex}); falling back gracefully to stock MetaHuman hair")
        return StageResult("hair", True, f"cloud hair fallback ({ex})")


def render_color_calibrate_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    """Closed-loop 1-step render-feedback color calibration on skin_projected.png."""
    if cfg.skin_mode == "stock":
        return StageResult("calibrate_color", True, "skipped (skin_mode=stock)")
    skin_path = ctx.out_dir / "skin_projected.png"
    hs0 = ctx.out_dir / "hs_0.png"
    tracked_json = ctx.out_dir / "tracked_curves.json"
    if not (skin_path.exists() and hs0.exists() and tracked_json.exists() and ctx.ref_albedo):
        return StageResult("calibrate_color", False, "missing skin_projected.png, hs_0.png, or tracked_curves.json")
    import project_albedo
    info = project_albedo.calibrate_albedo_from_render(skin_path, ctx.ref_albedo, hs0, tracked_json)
    print(f"  closed-loop render color calibrated: {info}")
    return StageResult("calibrate_color", True, f"calibrated skin gain {info['render_calib_gain_rgb']}", info)


def overlay_adapter(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
    if not ctx.ref_albedo:
        return StageResult("overlay", False, f"no reference/albedo_prop.* in {ctx.char_dir}")
    import overlay_check
    info = overlay_check.face_overlay(ctx.out_dir / "hs_0.png", ctx.ref_albedo, ctx.out_dir / "overlay_face.png")
    print(f"  overlay saved: {ctx.out_dir / 'overlay_face.png'} ({info})")
    return StageResult("overlay", True, f"overlay saved (scale={info['scale']})", info)


def review_adapter(force_retrack: bool = False, tag_override: Optional[str] = None):
    def _review(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
        if not ctx.ref_albedo:
            return StageResult("review", False, f"no reference/albedo_prop.* in {ctx.char_dir}")
        tracked_json = ctx.out_dir / "tracked_curves.json"
        hs0 = ctx.out_dir / "hs_0.png"
        if force_retrack or not tracked_json.exists() or (hs0.exists() and hs0.stat().st_mtime > tracked_json.stat().st_mtime):
            tr = unreal_track_adapter(ctx, cfg)
            if not tr.ok:
                return tr
        import review_metrics
        side_spec = _resolve_side_spec(ctx, cfg)
        tag = tag_override or cfg.review_tag or cfg.profile
        rep_path = ctx.out_dir / f"review_report_{tag}.json"
        vis_path = ctx.out_dir / f"review_visual_{tag}.png"
        rep = review_metrics.run_review(
            ctx.ref_albedo,
            side_spec,
            ctx.out_dir / "hs_0.png",
            ctx.out_dir / "hs_90.png",
            tracked_json,
            rep_path,
            vis_path,
            head_obj_path=ctx.out_dir / "head_0.obj",
        )
        print(f"  review [{tag}]: composite geom RMS = {rep['composite_geometric_rms_mm']} mm | skin chroma dE = {rep['mean_skin_chroma_de']}")
        for g, d in rep["front_curve_groups"].items():
            print(f"    front {g:<12}: {d['rms_mm']} mm [{d['grade']}]")
        print(f"    chin vertical   : {rep['silhouette']['chin_y_err_mm']:+.2f} mm [{rep['silhouette']['chin_grade']}]")
        print(f"    forehead height : {rep['forehead']['height_err_mm']:+.2f} mm [{rep['forehead']['grade']}]")
        eb = rep["eyebrows"]
        print(f"    eyebrows color  : contrast {eb['ren_contrast_L']}/{eb['ref_contrast_L']} (err {eb.get('contrast_err_L', 0):+.1f} L*, chroma dE {eb['delta_e_chroma']}) [{eb['grade']}]")
        print(f"    hair nape flare : {rep['hair_nape']['flare_err_mm']:+.2f} mm [{rep['hair_nape']['grade']}]")
        if rep.get("side_profile"):
            sp = rep["side_profile"]
            print(f"    side profile RMS: {sp['overall_rms_mm']} mm [{sp['grade']}] | brow slope err: {sp['forehead_slope_err_deg']:+.1f} deg [{sp['forehead_slope_grade']}]")
        print(f"  saved {rep_path} and {vis_path}")
        return StageResult("review", True, f"composite RMS={rep['composite_geometric_rms_mm']} mm", rep)
    return _review


def apply_target_verts_adapter(
    verts_json_path: pathlib.Path,
    tag: str = "manual_verts",
    dry_run: bool = False,
):
    """Validate and apply a custom `target_head_verts.json` directly into Unreal 5.8,
    render native headshots and overlay, and keep a local provenance record."""
    def _apply(ctx: CharacterContext, cfg: PipelineConfig) -> StageResult:
        import numpy as np
        vpath = pathlib.Path(verts_json_path).expanduser().resolve()
        if not vpath.exists():
            return StageResult("apply_verts", False, f"file not found: {vpath}")
        try:
            data = json.loads(vpath.read_text())
        except Exception as e:
            return StageResult("apply_verts", False, f"invalid JSON: {e}")

        uv = data.get("uv")
        target = data.get("target")
        if not isinstance(uv, list) or not isinstance(target, list):
            return StageResult("apply_verts", False, "JSON must contain 'uv' and 'target' lists")
        if len(uv) != len(target) or len(target) < 20000:
            return StageResult("apply_verts", False, f"expected >=20000 matched uv/target entries, got uv={len(uv)} target={len(target)}")

        uv_arr = np.asarray(uv, dtype=np.float64)
        tgt_arr = np.asarray(target, dtype=np.float64)
        if uv_arr.ndim != 2 or uv_arr.shape[1] != 2 or tgt_arr.ndim != 2 or tgt_arr.shape[1] != 3:
            return StageResult("apply_verts", False, f"bad shapes: uv={uv_arr.shape}, target={tgt_arr.shape}")
        if not (np.isfinite(uv_arr).all() and np.isfinite(tgt_arr).all()):
            return StageResult("apply_verts", False, "non-finite (NaN/Inf) coordinates found")

        stats = {
            "verts_json": str(vpath),
            "num_verts": int(len(tgt_arr)),
            "x_range_cm": [round(float(tgt_arr[:, 0].min()), 2), round(float(tgt_arr[:, 0].max()), 2)],
            "y_range_cm": [round(float(tgt_arr[:, 1].min()), 2), round(float(tgt_arr[:, 1].max()), 2)],
            "z_range_cm": [round(float(tgt_arr[:, 2].min()), 2), round(float(tgt_arr[:, 2].max()), 2)],
        }
        base_json = ctx.out_dir / "base_head_verts.json"
        if base_json.exists():
            bdata = json.loads(base_json.read_text())
            b_arr = np.asarray(bdata.get("target", []), dtype=np.float64)
            if b_arr.shape == tgt_arr.shape:
                disp_mm = np.linalg.norm(tgt_arr - b_arr, axis=1) * 10.0
                moved = disp_mm > 0.05
                stats["moved_verts"] = int(moved.sum())
                stats["mean_disp_mm"] = round(float(disp_mm.mean()), 2)
                stats["mean_moved_disp_mm"] = round(float(disp_mm[moved].mean()), 2) if moved.any() else 0.0
                stats["p95_disp_mm"] = round(float(np.percentile(disp_mm, 95)), 2)
                stats["max_disp_mm"] = round(float(disp_mm.max()), 2)
                if stats["max_disp_mm"] > 60.0:
                    return StageResult("apply_verts", False, f"max displacement {stats['max_disp_mm']} mm (>60 mm safety limit — check units are Unreal cm!)", stats)

        print(f"  validated {vpath.name}: {stats}")
        if dry_run:
            return StageResult("apply_verts", True, f"dry-run OK ({stats['num_verts']} verts)", stats)

        # Ensure no other UnrealEditor-Cmd is holding Pipeline.uproject
        chk = subprocess.run(["pgrep", "-fl", "UnrealEditor.*Pipeline.uproject"], capture_output=True, text=True)
        if chk.returncode == 0 and chk.stdout.strip():
            return StageResult("apply_verts", False, "UnrealEditor is currently busy on Pipeline.uproject — wait for it to finish and retry", stats)

        dst_json = ctx.out_dir / "target_head_verts.json"
        if vpath != dst_json.resolve():
            shutil.copy2(vpath, dst_json)

        conform_job = {
            "name": ctx.name,
            "char_out": str(ctx.out_dir),
            "target_verts_json": str(dst_json),
        }
        _, elapsed = _run_unreal(
            ctx,
            "scripts/unreal/conform_head.py",
            "MH_CONFORM_JOB",
            conform_job,
            tag="CONFORM",
            offscreen=True,
        )
        uasset = ctx.project_path.parent / f"Content/Characters/{ctx.name}.uasset"
        if uasset.exists():
            _extract_uasset_images(uasset, ctx.out_dir)
        rec = json.loads(ctx.recipe_path.read_text())
        _fit_cards_for_character(ctx, rec)

        # Render native Unreal headshots + full body (stock native skin) and alignment overlay
        r_res = unreal_render_adapter(use_stock_skin=True)(ctx, cfg)
        if not r_res.ok:
            return r_res
        o_res = overlay_adapter(ctx, cfg)
        if not o_res.ok:
            return o_res

        record = ctx.record({
            "character": ctx.name,
            "tag": tag,
            "mode": "manual_target_verts",
            "source_verts_json": str(vpath),
            "stats": stats,
            "reproduce_command": f"python3 pipeline.py apply-verts {ctx.name} {vpath} --tag {tag}",
        })
        stats["record"] = str(record)
        return StageResult("apply_verts", True, f"applied & rendered in {elapsed:.0f}s -> {ctx.out_dir}", stats)
    return _apply
