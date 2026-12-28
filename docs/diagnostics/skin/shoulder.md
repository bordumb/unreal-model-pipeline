# Check the upper shoulder in profile

Run `python3 pipeline.py check "$id"`. To repeat just this inspection use `python3 pipeline.py check "$id" --only shoulder`.

Open `shoulder.png`. Read left to right from the original to Studio, the unlit projection and a signed preview of the possible correction. Grey means no correction. The dark margin lies outside the visible, skin-labelled upper torso. If the camera does not see the shoulder, check the pixel count in `metrics.json` before drawing any conclusions.

A diagonal stripe that remains on the unlit projection belongs to the material. The upper chest shares `light/skin.png` with the head. The shoulder continues onto `light/body.png`. The native pass checks the visible upper chest plus a 4 cm strip on the body side of that seam. `visible_body_pixels` shows how much of the second material was inspected. Use the [relighting control](../shared/relight.md) with both skin materials set to a constant for ambiguous cases.

The native live coat pass compares the matched profile on the posed mesh after the existing feedback rounds. It subtracts the broad illumination field, pools RGB error that is also visible in unlit skin, and measures the 98th percentile in 8-bit colour steps. A value of at least four activates a bounded correction. The visible texels must pass the depth test. The pass reshoots both views if it changes the map. Zero rounds and historical replay retain their existing capture sequences.

Open `curve.png` for the shoulder's forward contour. Red marks a fall in brightness below 65% of the original at that location. Green means the fall is at least that strong. The measurement looks across 0.44 cm at the strongest darkening on the forward half of each supported row. `curve.json` reports median drops when at least a centimetre of rows is visible. This checks a light boundary. A displaced edge, a surface change and a new lamp direction can all change it.

The crease values in `metrics.json` are mean local contrast at darker locations in the reference. A weaker Studio value can come from shape or lighting. Only a small amount of that contrast is eligible for recovery during colour correction. Check the curve under Outdoors as well. Do not trace a permanent dark line into the material.

The offline report checks the review hashes and writes `candidate-skin.png`, `candidate-body.png` and the combined `candidate-unlit.png` under the report folder. `candidate_head_texels` and `candidate_body_texels` count changes on each map. To run the correction with a new capture, use `python3 pipeline.py apply "$id" --shoulder`. The offline check alone never updates the character. Inspect both views before accepting a change.
