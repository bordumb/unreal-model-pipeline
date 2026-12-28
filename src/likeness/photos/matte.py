"""Says for every pixel of a photo how much of what lies below is hidden by hair, from 0 (bare skin) to 1.

Between thick hair and bare skin lie places where single hairs cross the skin: temples, partings, the nape. A line between hair and skin says nothing about them; how thickly the hair stands does.
A pixel there is a mixture of the skin's colour and the hair's, both taken from this photo close by. So the colour says how much of each it holds, whatever colours they are.
"""
import cv2
import numpy as np

from likeness.photos import areas

SKIN_WIDE, HAIR_WIDE = 0.5, 0.6                # cm: so far round a pixel the colour of skin and hair is taken from
CLEAR = 0.15                                   # cm from the line between them: colours are learned no nearer to it at first
DEEP = (0.5, 0.9)                              # cm inside the hair: there it hides everything, and light places are its gloss
REACH, LONG = (2.0, 3.0), (4.5, 6.0)           # cm from the hair: farther out than the first dark places are no hair of the head, but thin lines may be, as far as the second
LIDS = (1.0, 1.3)                              # cm from the lids: creases and lashes belong to the face, taper off towards the temple
LINE = 0.12                                    # cm: a line is darker than what lies so far beside it
LEAST = 1.0                                    # cm2: a smaller dark place is a lash or a mole
SOFT = 0.6                                    # pixels of smoothing before learning the colours, undone for the fringe
ROUNDS = 5                                     # times that the skin's colour is learned anew without the hairs found so far


def nearby(im, know, wide):
    """The colours of the pixels that count, evened out over so many pixels; where there are none so near, from farther and farther away."""
    out, left = np.zeros_like(im), np.ones(im.shape[:2], np.float32)
    for w in (wide, 2.5 * wide, 6 * wide, 16 * wide):
        less = max(1, int(w / 6))
        small = lambda a: cv2.resize(a, None, fx=1 / less, fy=1 / less, interpolation=cv2.INTER_AREA) if less > 1 else a
        share, sums = (cv2.GaussianBlur(small(a), (0, 0), w / less) for a in (know, im * know[..., None]))
        share, sums = (cv2.resize(a, im.shape[1::-1], interpolation=cv2.INTER_LINEAR) for a in (share, sums))
        take = left * np.clip(share / 0.1, 0, 1)
        out += sums * (take / np.maximum(share, 1e-6))[..., None]
        left = left - take
    return out + left[..., None] * np.average(im.reshape(-1, 3), axis=0, weights=know.ravel() + 1e-9).astype(np.float32)


def ramp(a, ends):
    return np.clip((a - ends[0]) / (ends[1] - ends[0]), 0, 1)


def matte(im, area, near, places=None):
    """im: the photo, linear. near: pixels per cm. places: what the photo reader found; brows, eyes, lips and ears are no hair of the head. -> (how much hair hides, 0 to 1; the skin's colour everywhere, as if no hair stood before it)"""
    im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), SOFT)
    away = lambda what: cv2.distanceTransform(1 - what.astype(np.uint8), cv2.DIST_L2, 5) / near
    hair, skin = area == areas.HAIR, area == areas.SKIN
    none = ~(hair | skin) | (skin & (away(area == areas.WALL) < 0.06))                       # at its edge skin mixes with the wall
    eyes = area == areas.EYE
    if places:
        marks = np.asarray(places["marks"]["at"], float)
        for s in (*areas.BROWS, *areas.LIDS, areas.LIPS, areas.NOSE):
            one = areas.patch(area.shape, marks[s])
            none |= away(one) < 0.2
            if s in areas.LIDS:                                                               # profiles have landmarks but no eye labels
                eyes |= one
        for ear in ("ear_l", "ear_r"):                                                        # hair begins right beside it
            if ear in places:
                none |= areas.patch(area.shape, places[ear]["at"]) > 0
    _, names, size, _ = cv2.connectedComponentsWithStats(hair.astype(np.uint8))
    hair = hair & (size[names, cv2.CC_STAT_AREA] > LEAST * near ** 2)
    from_hair, from_skin = away(hair), away(skin)
    know = (skin & ~none & (from_hair > CLEAR)).astype(np.float32)
    dark = nearby(im, (hair & (from_skin > 2 * CLEAR)).astype(np.float32), HAIR_WIDE * near)
    cover = np.zeros(area.shape, np.float32)
    for _ in range(ROUNDS):
        bare = nearby(im, know * (1 - cover) ** 4, SKIN_WIDE * near)
        way = dark - bare
        cover = np.clip(((im - bare) * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1e-5), 0, 1)
    line = np.clip(1.5 * (cover - cv2.GaussianBlur(cover, (0, 0), LINE * near)), 0, cover) * (1 - ramp(from_hair, LONG))
    cover = np.maximum(np.maximum(cover * (1 - ramp(from_hair, REACH)), line), np.where(hair, ramp(from_skin, DEEP), 0))
    if eyes.any():
        cover *= np.where(hair, 1, ramp(away(eyes), LIDS))                                      # keep a fringe that really falls across the face
    return np.where(none & ~hair, 0, cover).astype(np.float32), bare


def fringe(im, bare, cover, tone):
    """Restore the photo's fine contrast for the hairline. The smoother matte still decides where hair can be."""
    # Project only the detail removed before estimating cover, along the local skin-to-hair colour.
    # The sign reverses for fair hair on darker skin. With no contrast there is no detail we can recover.
    photo = im.astype(np.float32)
    way = np.asarray(tone, np.float32) - bare
    detail = photo - cv2.GaussianBlur(photo, (0, 0), SOFT)
    change = (detail * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1e-4)
    # A little extra compensates for filtering the texture back onto the head. Leave exclusions and opaque hair alone.
    strength = ramp(cover, (0, 0.06)) * ramp(1 - cover, (0, 0.04))
    return np.clip(cover + np.clip(1.5 * change, -0.18, 0.18) * strength, 0, 1)


def clean(area, cover, near):
    """The areas with every place that hair partly hides counted as hair: what is left as skin shows nothing but skin."""
    return np.where((area == areas.SKIN) & (cv2.GaussianBlur(cover, (0, 0), 0.03 * near) > 0.1), areas.HAIR, area).astype(np.uint8)
