"""Cheap scene check for static studio captures. All boxes are in world centimetres."""
import math


def bounds(actor):
    centre, extent = actor.get_actor_bounds(False, True)
    box = tuple((x - r, x + r) for x, r in zip((centre.x, centre.y, centre.z),
                                              (extent.x, extent.y, extent.z)))
    if not all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in box):
        raise RuntimeError(f"Invalid bounds for {actor.get_name()}")
    return box


def overlaps(a, b):
    # Inclusive so a flat wall and even a single point of contact survive this pass.
    return all(lo <= end and start <= hi for (lo, hi), (start, end) in zip(a, b))


def check(views, name, actors):
    """Reject unverified extras only where they could touch a packed mesh.

    The studio starts empty. Its person and garment were checked against actual
    tube walls before import. Other cached views are hidden alternate exposures
    of this same person. Do not exempt a second actor based on its type or name.
    """
    here = views[name]
    if not here["hair"]:
        return
    boxes = [bounds(actor) for actor, _ in here["hair"]]
    # The enclosing background is a hollow, 14x engine sphere. Stay within
    # half its smallest radius to allow for the facets of the sphere mesh.
    background = bounds(here["actors"][0])
    for box in boxes:
        if any(lo <= (3*a+b)/4 or hi >= (a+3*b)/4 for (lo, hi), (a, b) in zip(box, background)):
            raise RuntimeError("Hair too close to the studio backdrop")
    known = {actor for view in views.values() for actor in view["actors"]}
    known.update(actor for view in views.values() for actor, _ in view["hair"])
    for actor in actors:
        if actor in known:
            continue
        other = bounds(actor)
        if any(overlaps(box, other) for box in boxes):
            raise RuntimeError(f"Unverified object near hair: {actor.get_name()}. Check its world triangles before capture.")
