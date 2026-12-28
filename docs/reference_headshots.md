# Creating High-Quality Reference Headshots

> Practical guide for generating, validating, and troubleshooting the canonical studio reference sheets under `characters/<folder>/reference/` before any 3D sculpting or Unreal Engine work begins.
>
> **This page is the only place with picture rules.** `skills/SKILLS.md` and `docs/workflow.md` link here and repeat nothing.
>
> Start with the [two-photo workflow](../README.md).

---

## 1. Why Reference Quality Gates Everything Downstream

3D face sculpting and skin calibration only work as well as the 2D reference sheets they read. Contradictions hidden in reference photos—such as a 70° "side profile" labeled as 90°, mixed focal lengths between front and side views, directional cheek shadows, or specular forehead glare—bake directly into the 3D mesh and skin tone.

**Core rule:** Never start Unreal or 3D sculpting until every required sheet in `characters/<folder>/reference/` passes both the automated validator (`scripts/check_photos.py`) and the manual visual gate below.

Raw user uploads or editorial inspiration photos belong strictly in `characters/<folder>/inputs/`. They are inspiration for generating clean studio sheets and are never fed directly into modeling stages.

---

## 2. Which Pictures a Person Needs

**Two final pictures, plus one helper.** Do not make any other picture unless someone asks for it.

They go in `characters/<folder>/reference/` with these exact base filenames (`.jpg`, `.jpeg`, or `.png`):

| File | When | Framing & Angle | Purpose |
| :--- | :--- | :--- | :--- |
| `albedo_prop.jpg` | **Always** | **3:4 vertical**, strict **0° frontal**, head & bare shoulders | Primary identity anchor, front 106-point landmarks, and flat diffuse skin albedo reference |
| `side_profile.jpg` | **Always** | **3:4 vertical**, strict **90° true side profile**, bare shoulder edge-on | Nose projection, brow/forehead slope, lip/chin projection, jaw angle, and ear placement |
| `matte_clay.jpg` | **Helper** | **16:9 3-view turnaround** (0° front, 45° 3/4, strict 90° side) | Pose guide that gets `side_profile.jpg` to a true 90° (Step 3 below). Skip it if the side photo already passes |
| `full_body.jpg` | Only when the body has to match | **16:9 3-view turnaround** (0° front A-pose, 45° 3/4, 90° side) | To look at for build and posture. No script measures it; the body is made from the cm measurements in `recipe.json` |
| `three_quarter.jpg` | Only when asked for | **3:4 vertical**, true **45°** (35–55° passes) | An extra view for the optional cloud scripts |
| `hair_front.jpg` | Only when asked for | Frontal, the hairstyle | Hair only |

`planar.jpg` and `topology.jpg` are no longer made: no script ever read them.

**Where this comes from:** the first finished person used the front photo, the side photo and a little of the clay (its side view had a small say in the shape, its front view none). That side photo was really taken at about 59°, so the clay helped to fill the gap. That two photos are enough when the side view is a true 90° is not proven yet; Hana is the first test.

---

## 3. Studio Capture Rules (What Every Sheet Must Satisfy)

### Background
- **Uniform 18% neutral mid-gray (`#787878`, RGB `120, 120, 120`)** across all four corners on all photographic sheets (`albedo_prop`, `side_profile`, `full_body`, `three_quarter`).
- No vignette, no studio gradient, no cast shadow on the backdrop.
- **Avoid pure black (`#000000`) backgrounds:** Dark hair merges into pure black and edge anti-aliasing creates a false bright halo along skin contours. Mid-gray gives clean contrast for both dark hair and fair or deep skin.

### Camera & Lens Consistency
- **Telephoto orthographic-like framing (`100–135 mm` equivalent from ~3–4 m)** at dead-level eye height (0° pitch, 0° roll, Frankfurt horizontal).
- **Same focal distance across all views:** Never pair a close-up wide-angle front portrait with a distant telephoto profile or clay turnaround; perspective foreshortening makes the nose, ears, and jaw irreconcilable in 3D.
- **Resolution:** High enough that the face itself is **≥ 450 px tall** (aim for **550–650 px** head height) so pores, eyelids, and hairline remain crisp.

### Pose, Expression & Grooming Lock
- Neutral relaxed brow, closed relaxed mouth, level gaze straight ahead.
- Bare neck and clavicles (no shirts, collars, jewelry, earrings, glasses, or headbands).
- Hair pulled cleanly off the forehead and ears (or identical short hair/fade silhouette across every view).
- **Both ears fully visible from the front, the near ear fully visible from the side:** the whole outer rim, the folds inside and the lobe, with the hair behind the ear and no strands across it. The ears are measured in both photos.
- Full crown and neck in the picture, no headbands.
- Identical hairline, brow shape, and facial hair/stubble length across front, side, clay, and full-body sheets.

### Lighting on `albedo_prop.jpg` and `side_profile.jpg` (Cross-Polarized Diffuse Standard)
Both photos must behave like **cross-polarized Light Stage diffuse albedo scans**, not dramatic beauty portraits:
- **Zero directional key light:** Left and right cheeks must be equally bright.
- **Zero shadow under the chin:** Strong upward bounce light (as if a bright white reflector sits directly below the chin) so the upper neck directly under the jawline stays bright.
- **Zero specular shine:** Completely matte, dry skin with no bright glossy hotspots on the center of the forehead, nose bridge, or nose tip.
- **The side photo needs the same flat light:** no lamp from the front or from behind, no dark side of the neck, no dark hollow behind the ear. The program finds the folds of the ear by their soft shading, and a lamp from one side hides or moves them. `check_photos.py` measures the light only on the front photo, so look at the side photo yourself.

---

## 4. Recommended Generation Order & Workflow

Do **not** generate each view independently from scratch—independent generations drift in identity, focal length, and proportions. Use this order instead. (A single synchronized photographic turnaround, front and strict 90° side in one picture, cropped cleanly, is fine too.)

### Step 1 — Establish Identity & Lock `albedo_prop.jpg` First
- If starting from multiple raw inspiration photos in `inputs/` (e.g., a front photo + a 3/4 photo), pass **multiple angles** to synthesize a fresh 0° cross-polarized frontal portrait.
- **Important lesson (fresh synthesis vs. editing a lit 0° photo):** Editing a single already-lit 0° portrait to "remove shine and chin shadow" frequently fails because image-to-image editing preserves the underlying lighting map of the input photo. Synthesizing fresh from varied-angle inputs (or from multi-view references) gives the image model freedom to generate genuinely flat, shadowless cross-polarized lighting.
- Run `check_photos.py` immediately on the candidate. Do not move on to other sheets until `albedo_prop.jpg` passes all 6 checks.

### Step 2 — Generate the Helper `matte_clay.jpg` Anchored to the Locked Front Portrait
- Pass the locked front portrait as the identity anchor and request a horizontally aligned 16:9 3-view matte ZBrush gray clay sculpt turnaround (Left = 0° front, Center = 45° 3/4, Right = strict 90° left profile).
- Validate with `check_photos.py --as matte_clay --front <albedo_prop.jpg>`.
- Confirm the side panel reads **≥ 83°** (or visually verify zero far eye/brow/lashes if borderline 80–82°).

### Step 3 — Generate `side_profile.jpg` Using the Clay Profile as a Pose Guide
- **Important lesson (why plain text prompts miss 90°):** Asking an image model for a "90-degree side profile" from a front photo alone often produces a **70–78° three-quarter-profile** where the far eye, far eyelashes, or turned chest remain visible.
- **The reliable fix (clay-guided profile):** Crop the passing 90° side panel from `matte_clay.jpg` (or another verified ≥ 84° orthographic profile guide) and pass **both** the cropped 90° pose guide AND the locked front portrait as inputs—explicitly instructing the generator to match the exact 90° head/shoulder silhouette of the pose guide while rendering the photographic identity and skin of the front portrait.
- Validate with `check_photos.py --as side_profile --front <albedo_prop.jpg>`.

### Step 4 — Only If the Body Has to Match: Generate `full_body.jpg`
- Pass the locked front portrait (and side profile if helpful) and request a 16:9 3-view full-body turnaround (0° front A-pose, 45° 3/4, 90° side) on uniform `#787878` mid-gray, matching the character's target height and build, wearing fitted minimalist clothing so proportions read cleanly.
- Validate with `check_photos.py --as full_body --front <albedo_prop.jpg>`.

### Step 5 — Run One Generation at a Time When Server Capacity Is Tight
- Firing 3–4 image generations in parallel frequently triggers server `503` capacity errors. Generating **one sheet at a time** and validating each immediately avoids wasted calls and lets each passing sheet anchor the next.

---

## 5. Automated Validation Gate (`scripts/check_photos.py`)

Run the validator on each candidate before installing it, and run it on the full character folder when done:

```bash
# Check one candidate before saving into reference/
.venv_mica/bin/python3 scripts/check_photos.py candidate.jpg \
  --as side_profile \
  --front characters/<folder>/reference/albedo_prop.jpg

# Check every sheet that is in a character's reference/ folder (only the front and side photos have to be there)
.venv_mica/bin/python3 scripts/check_photos.py <folder>
```

Exit code `0` means `OK` (zero `FAIL`s). Exit code `1` means `REJECT`.

### Exact Thresholds Checked Automatically

| Check | Applies To | Pass Criterion | Notes |
| :--- | :--- | :--- | :--- |
| **Straight from front** | `albedo_prop`, `matte_clay` (front), `full_body` (front) | `yaw ≤ 5°` and `roll ≤ 5°` | Ensures dead-level square frontal alignment |
| **True 90° profile** | `side_profile`, `matte_clay` (side), `full_body` (side) | `yaw ≥ 83°` passes; `80–82°` warns ("look yourself"); `< 80°` fails | InsightFace reads true 90° renders as ~83–87°; anything < 80° is visibly turned toward camera |
| **Three-quarter angle** | `three_quarter`, 3-view center panels | `35° ≤ yaw ≤ 55°` (WARN only) | Target 45° |
| **Neutral gray wall** | `albedo_prop`, `side_profile`, `three_quarter`, `full_body` (WARN only) | Mean RGB `120 ± 10` (`110–130`) in all 4 sample corners; color cast `≤ 6` | Catches gradients, vignettes, tinted walls, and overly bright/dark backdrops |
| **Face resolution** | Single-view portraits | Face box height `≥ 450 px` (WARN if smaller) | Aim for `550–650 px` |
| **No chin shadow** | `albedo_prop` | Upper-neck linear luminance `≥ 50%` of cheek linear luminance | Samples directly below the chin where cast shadow is darkest |
| **Symmetric cheek light** | `albedo_prop` | Left vs. right cheek linear luminance difference `≤ 15%` | Catches directional key lights |
| **No specular shine** | `albedo_prop` | 95th-percentile linear luminance on forehead/nose `≤ 1.40×` cheeks | Catches glossy oil sheen / softbox hotspots |
| **Same-person likeness** | `side_profile` (`≥ 0.50`), `three_quarter` (`≥ 0.50`), `matte_clay` (`≥ 0.35`), `full_body` (`≥ 0.35`) | InsightFace cosine similarity vs. `albedo_prop` | Prevents identity drift across sheets |

---

## 6. Special Considerations for Dark Skin Tones

Testing on deep dark-brown / ebony skin (e.g., Jonathan) revealed an important physical effect in linear-luminance lighting checks:

- **Why shine ratios spike on dark skin:** Deeply melanated skin absorbs ~3–4× more diffuse light than fair skin, so its baseline diffuse linear luminance on the cheeks is very low. Even a subtle white specular oil reflection on the forehead or nose bridge adds a fixed white reflection on top of a dark diffuse base—making the forehead/nose read **4× to 5× brighter** than the cheeks (far above the `1.40×` limit).
- **Why under-chin shadows drop harder on dark skin:** With low diffuse bounce, an unlit shadow under the jaw can easily drop to **9–16%** of cheek luminance (far below the `50%` minimum).
- **How to prompt dark-skin `albedo_prop.jpg` cleanly:**
  - Explicitly ask for **cross-polarized photogrammetry diffuse capture** with **completely dry, powdered-matte, zero-reflection skin** (no oily sheen, no specular forehead or nose-bridge catchlights).
  - Explicitly describe a **bright white upward reflector / clamshell light directly beneath the chin** so the upper throat under the jaw has the same brightness as the cheeks.
  - Explicitly forbid any directional side key light so both cheeks stay within `≤ 15%` linear brightness.
  - Keep the background strictly at `#787878` mid-gray so camera auto-exposure does not push the skin into crushed shadows or over-boosted highlights.

---

## 7. Manual Visual Checks (What the Script Does Not Catch)

Always open the passing sheets side-by-side and inspect by eye before signing off:

1. **Zero far eye/brow in `side_profile.jpg`:** Even if InsightFace reads 80–83°, zoom in on the nasal bridge. If any part of the far eye, far eyelashes, or far eyebrow peeks past the bridge, or if the chest turns toward the camera, reject and regenerate.
2. **Horizontal landmark alignment:** Place `albedo_prop.jpg`, `side_profile.jpg`, and `matte_clay.jpg` side-by-side at matched head height. Skull crown, brows, pupils, nose tip, mouth line, and chin bottom must sit on the same horizontal lines.
3. **Matched lens distance:** Check ear size, nose projection, and jaw width across front and side views to ensure neither image has close-up wide-angle distortion.
4. **Ears and side light:** Both ears are free of hair in the front photo and the near one in the side photo, and the side photo is lit as flat as the front.
5. **Hair, expression, and clothing cleanliness:** Confirm neutral closed mouth, relaxed brows, bare neck/clavicles (no stray straps/collars/jewelry), and consistent hair/stubble across all sheets.
6. **Body proportions (`full_body.jpg`, if there is one):** Verify the silhouette visually matches the character's target height and build.
7. **The clay agrees with the photos:** If its hairline, brow height, nose, or chin differ from the photos, trust the photos. Regenerate the clay if you still need it as a pose guide.
8. **Never trust a filename:** With older characters, run the check first. If a photo that is off-angle has to be used anyway, solve its real camera instead of bending the face to fit it.

---

## 8. Troubleshooting Quick Reference

| Failure Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `side_profile` reads `70–79°` and shows far lashes | Text-only "90°" prompt from a front photo | Crop the 90° panel from a passing `matte_clay.jpg` and pass it as an explicit pose guide alongside `albedo_prop.jpg` |
| `albedo_prop` stays shiny (`1.6–4.8×`) after editing | Editing a single lit 0° photo preserves its original lighting map | Synthesize fresh from multi-angle inputs (e.g., 3/4 + side + clay) with explicit cross-polarized, chalk-matte, upward-clamshell lighting |
| Under-chin neck reads `< 50%` of cheeks | Overhead studio lighting casts jaw shadow | Prompt for a bright white upward reflector / clamshell softbox directly below the chin inside a 360° light tent |
| `grey wall` fails (`> 130` or `< 110` or cast `> 6`) | Vignetting, studio spotlight falloff, or tinted backdrop | Ask for a flat, uniform `#787878` (RGB `120, 120, 120`) neutral mid-gray wall across all four corners with zero vignette or gradient |
| Lines of the ear come out wrong or `UNSURE` | Hair across the ear, or a lamp from one side | Ask for the hair tucked behind both ears, the whole ear visible, and flat light from all sides in that view too |
| Likeness drops below `0.50` on `side_profile` | Too many competing style/pose anchors or over-edited face | Keep `albedo_prop.jpg` as the sole photographic identity anchor and use clay only for 90° silhouette geometry |
| Intermittent `503 No capacity available` | Concurrent image-generation calls or transient server load | Generate strictly one sheet at a time and pause before retrying |
