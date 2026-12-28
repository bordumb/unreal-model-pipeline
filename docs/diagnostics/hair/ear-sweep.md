# Hair beside the upper ear

Run `python3 pipeline.py check "$id"`. To isolate the region use `python3 pipeline.py check "$id" --only ear-sweep`.

In `ear-sweep.png`, compare Original and Studio. Red marks missing coverage and blue marks excess above 0.23 of the local hair-to-cheek colour range. The two regions in `metrics.json` report mean positive and negative coverage differences separately, so extra hair behind the ear cannot cancel missing hair in front. A score is an image-space estimate, not a count of strands.

The tool uses measured profile ear points and the direction of the camera. It excludes the ear hull and estimates hair and bare skin colours separately in each frame. It reports insufficient evidence on low contrast, cropped or unmeasured ears. Check the [ear outline](../ears/report.md) as well. Misregistration can mimic a thin gap.

The original temple path hangs short hairs down from dense roots. The short-cut taper skips a tied groom. For tied hair the native generator now measures coverage beside the helix after fitting the bun. It uses the profile's soft colour transition next to segmented hair, subtracts projected strand coverage and traces supported arcs back along local fibre direction. The frontal view can veto visible gaps. The real parting, ear paint guard and packed wearer tests stay active. This path does not run the short-cut thinning pass on a bun.

Some short strands are traced from the dense side towards the edge. This lets the tips reach a transition where there are no eligible roots. With a supported tied sweep, the native hair trace includes `diagnostics/hair/ear-budget.png`. It shows target coverage, the initial deficit and the remaining budget on the photographed side. It is a prediction before final collision repair. Use the paired Studio check to judge the result.

After regenerating hair check the [groom](check.md), inspect both sides of the upper ear in a fresh Studio review and compare the nape and bun. A clean clearance result alone cannot confirm a natural hairline.
