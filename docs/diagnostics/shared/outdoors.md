# Outdoors surface review

The full `python3 pipeline.py check "$id"` includes `outdoors`. To inspect just this check on a delivered review, run `python3 pipeline.py check "$id" --only outdoors`. Read `outdoors/front.png`, `profile.png` and `metrics.json`. All three views in each strip share the reference pixel grid. The check verifies the hashes for the original, Studio and Outdoors before comparing them.

## A bright strip in dense hair

The photo reader can mark a light lock as skin. The ordinary hair-colour statistic excludes skin, and an exterior silhouette test cannot see this kind of hole. The [native check](../../../src/likeness/diagnostics/shared/outdoors.check.mm) retains the original segmentation as independent evidence. It finds skin enclosed by hair, including any connection through a diagonal, and only evaluates islands of approximately 0.08 to 16 cm². An open part does not qualify.

For each candidate the check compares mean brightness inside the island with the surrounding hair over a 4.5 mm margin. Amber rectangles show candidates. Red indicates that Outdoors exceeds both the original and Studio by more than 20 levels out of 255 and exceeds 1.65 times the larger positive contrast. This fails the check. A specular reflection can also cause a spike. Look at the matched lock before deciding whether skin or the material is responsible.

The [shared photo repair](../../../cpp/photos/hair_islands.hpp) restores a thin enclosed lock when its internal texture follows surrounding hair. It requires an unbroken hair margin and rejects flat skin, conflicting strand directions and pink partings. Skin projection, grooming and Studio feedback consume the corrected labels. The original labels remain intact for this check. Run `python3 pipeline.py apply "$id" --skin --hair` to refresh both on an existing fit. A colour-only fit cannot recreate missing geometry.

## Chin and neck relief

The profile row marks two search regions using the original chin and ear-side landmarks. Circles indicate the strongest local dark troughs under the jaw and in the neck, relative to Studio. The check looks for brighter skin on **both** sides of a trough at three scales, so an ordinary light-to-shade transition alone does not score. `dip` is the excess depth in grayscale levels, `peak` is the pixel location. These are review measurements. A natural hollow, a beard or a cast shadow can also score.

The native jaw fit checks the largest triangle tilt before accepting the displacement. The [neck filter](../../../cpp/shape/pose_neck.hpp) smooths the interior displacement from outline fitting, leaving the underlying posed rig and a centimetre of silhouette support intact. Both operate before Unreal captures the views. To recompute both with existing measurements, run `python3 pipeline.py apply "$id" --jaw-front`.

Compare the [front jaw report](../jaw/front.md), [chin albedo](../jaw/chin.md) and posed surface before changing any lighting. An unchanged profile silhouette does not guarantee that the skin between its edges has smooth normals.

## Collar cutouts

The standard green pullover provides a contrast cue in the lower half of the frame. The check looks down each image column for at least three cloth pixels, then warm skin, then more cloth within 2.5 cm. This excludes the open neckline above the first rim. Red outlines on the Outdoors frame mark possible cutouts. A connected patch wider than it is tall, covering at least 12 pixels and 0.03 cm² at the estimated camera scale, fails the check. Upright slivers beside the neck can be part of the projecting back rim. Check `collar_largest_px` in both views. This cue assumes the standard material and can miss a cutout in deep shadow.

Use `python3 pipeline.py apply "$id" --collar` to refit the garment and run the standard delivery and audit. The 3D wearer, hair and garment clearance tests still apply independently.
