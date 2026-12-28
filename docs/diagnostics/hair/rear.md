# Rear scalp coverage

For a fitted photographic groom, compare the neutral working mesh with a review texture using the same UV layout.

```sh
python3 pipeline.py check "$id" --only rear
```

The full `python3 pipeline.py check "$id"` command includes this check. Open `rear/rear.png` in the gallery. If the latest review has no packaged skin, the centre panel is omitted. The panels show the working unlit texture, the packaged texture mapped to the same head, and visible surfaces in the neutral GLBs. Orange is exposed head, navy is hair, cyan is nape. The third panel does not inspect Unreal assets. Compare against a matching Unreal rear view to isolate import or material defects.

The readout samples the central rear crown in canonical centimetres. Direct observations count view contributions above 0.05. The 0.97 threshold is one condition for dense underlayer sampling. The field is recomputed with the built solver and does not describe historical fit settings. Sparse support on an unseen crown can leave both a light backing and a thin underlayer. Check the solver version before editing the texture.

## Correct the working fit

Regrow the hair against the current fitted poses before refitting the coat. Check the packed wearer in all three poses. Rebuild the initial skin before coat feedback so the previous hair colour is not baked into the new fit.

For tied grooms with neutral Hair.glb and Nape.glb, the native coat stage records `coat.rear_support`. It projects both meshes from behind, smooths coverage over 1.4 mm and limits the inferred colour on rear-facing scalp where the strands run out. Within dense hair, wider sample support prevents isolated light specks. The photographed hairline retains its own camera evidence. Loose grooms and fits without both meshes skip this step.

Inspect the crown, the join above the bun and the exposed neck below it in a fresh rear Studio capture. Check for a flat dark patch below wisps as well as a light patch under dense hair. A standard front and profile sheet can hide both defects. Verify the next package and rerun the full audit.
