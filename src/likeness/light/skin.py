"""Lays the photos on the skin's picture map with their light taken out: one skin for all views.

The front photo leads. The side photo fills what it sees better, on its own half of the face and mirrored on the other, brought to the front photo's exposure where both see the same skin.
How well the two then agree says how well the light was found, without anybody knowing the true colour.

  .venv_mica/bin/python3 src/likeness/light/skin.py <character id>      after light/match.py and shape/pose.py; writes characters/<id>/light/: skin.png for the head, body.png for the body
"""
import json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.light import match
from likeness.light.lamps import MIDDLE, Scene, Solid
from likeness.photos import areas
from likeness.photos.matte import clean, matte
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear

SIZE = 2048
COARSE = 512                                   # light changes slowly along the skin: it is worked out on a smaller map
SOAK = 0.25                                    # cm: light wanders so far inside skin, so no shadow on it is sharper
LOW = (0.25, 0.7)                              # skin seen at a lower angle than the first (cosine) is not taken from a photo, above the second in full
HAIRY = 0.1                                    # cm from the hair: nothing nearer than this is skin
LEAD = (0.15, 0.5)                             # where the front photo is trusted more than the second, it decides alone; below the first the side photo does. Folds that a turned face throws elsewhere would be painted as spots
OWN = 0.35                                     # cm round an eye, nose, mouth or ear that still belong to it
BROW = 0.7                                     # cm around brow landmarks for hairs that extend past their ends
BANDS = (0.06, 0.15, 0.4, 1.0, 2.5)            # cm: marks of these sizes pass from one photo to the other over their own width, so neither a seam nor a double shows
LEAST, NEAT = 0.03, 0.15                       # a photo trusted less than this shows nothing; cm: which photo paints a spot does not change from one dot to the next
TAME = 0.04                                    # so much farther than any well seen skin of this person may the broad colour of a badly seen place lie (logarithm)
GLOSS = (0.06, 0.25)                           # so much of a spot's red may be shine; above the second the photo says nothing about the skin there
SHINE, DULL, WET = 30, 0.7, 0.2                # so many of 100 spots shine less than skin of the usual colour; the share of the shine that goes; cm: it is looked for no finer
DIM = (0.35, 0.65)                               # the same for the light that arrives, as a share of the usual
ENOUGH = 1000                                  # spots of a body seen well: fewer say nothing about its colour
GREY = 0.18                                    # the wall is asked for in middle grey, and says how bright the photo is


class Sheet(Scene):
    """The spots on the skin as they lie on its picture map. part: heads.SKIN or heads.BODY. twins (other): each spot's place on the other half of the person."""

    def __init__(self, p, shape, size, part=heads.SKIN, twins=None, solid=None):
        ours = np.flatnonzero(shape.kinds == part)
        flat = shape.uv[ours] * size - 0.5
        face, weight = native.uv(flat, size)
        self.stand(np.where(face >= 0, ours[face], -1), weight, p, shape, slice(None) if twins is None else twins, solid)
        cross, f = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], shape.faces[ours]
        real = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum()
        self.near = np.sqrt(np.abs(cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])).sum() / real)          # pixels per cm


def other(p):
    """For each point its twin on the other half: of the head as Epic built it, of the body by its place."""
    mean = heads.basis()[0]
    twins = cKDTree(mean).query(mean * [-1, 1, 1])[1]
    body = p[len(mean):]
    return np.concatenate([twins, len(mean) + cKDTree(body).query(body * [-1, 1, 1])[1]]) if len(body) else twins


def ramp(a, ends):
    return np.clip((a - ends[0]) / (ends[1] - ends[0]), 0, 1)


def smooth(sheet, picture, wide):
    """A map blurred by so many cm, never with what lies beside the skin."""
    wide *= sheet.near
    less = 2 ** max(0, int(np.log2(wide / 4)))                                                # a wide blur is as good on a smaller map, and a hundred times faster
    full = sheet.hit.shape[::-1]

    def blur(a):
        a = cv2.resize(a, (full[0] // less, full[1] // less), interpolation=cv2.INTER_AREA) if less > 1 else a
        a = native.gaussian(a, wide / less) if native.ENABLED else cv2.GaussianBlur(a, (0, 0), wide / less)
        return cv2.resize(a, full, interpolation=cv2.INTER_LINEAR) if less > 1 else a

    if not hasattr(sheet, "share"):
        sheet.share = {}
    if wide not in sheet.share:
        sheet.share[wide] = 1 / np.maximum(blur(sheet.hit.astype(np.float32)), 1e-3)
    # Subsequent pyramid bands include extrapolated values. They must not
    # be divided by the valid coverage a second time outside the UV islands.
    source = picture.astype(np.float32)
    source[~sheet.hit] = 0
    got, share = blur(source), sheet.share[wide]
    return got * (share if got.ndim == 2 else share[..., None])


def soft(sheet, values, wide):
    """The same for values (spots, ...)."""
    if native.ENABLED:
        width = wide * sheet.near
        scale = 2 ** max(0, int(np.log2(width / 4)))
        if all(n % scale == 0 for n in sheet.hit.shape) and (values.ndim == 1 or values.shape[1] <= 4):
            return native.soft(sheet, values, width / scale, scale)
    got = smooth(sheet, sheet.picture(values), wide)
    return got[sheet.hit].reshape(values.shape)


def daylight(sheets, shape, found):
    """For each sheet the light on every spot of it, (spots, 3), as strong as the lamps are. sheets: [(sheet, part, twins)] of one solid"""
    small = [Sheet(sheet.p, shape, COARSE, part, twins, sheet.solid) for sheet, part, twins in sheets]
    full = [beyond(s, soft(s, one, SOAK)) for s, one in zip(small, match.light(found, *small))]
    return [cv2.resize(a.astype(np.float32), sheet.hit.shape[::-1], interpolation=cv2.INTER_LINEAR)[sheet.hit] for a, (sheet, _, _) in zip(full, sheets)]


def beyond(sheet, values):
    """The map with the skin's rim carried on outside, so that nothing black bleeds in at its seams."""
    out = sheet.picture(values)
    near = cv2.distanceTransformWithLabels((~sheet.hit).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    first = np.zeros((near.max() + 1, out.shape[-1]))
    first[near[sheet.hit]] = values
    return np.where(sheet.hit[..., None], out, first[near])


class Look:
    """How one camera sees the spots of a map: where in its photo they lie, and how far that photo can be trusted there."""

    def __init__(self, sheet, cam, area):
        self.sheet = sheet
        way = np.asarray(cam["at"]) - sheet.at
        front = (way * sheet.n).sum(1) / np.linalg.norm(way, axis=1)
        depth = native.depth(cam, sheet.p, sheet.faces)
        near = cam["zoom"] / np.median(depth[np.isfinite(depth)])                            # pixels of the photo per cm
        depth = cv2.erode(depth.astype(np.float32), np.ones((5, 5)))                         # beside an edge a pixel's error would paint one thing on what lies behind it
        self.xy, far = clay.seen(cam, sheet.at)
        depth = np.where(np.isfinite(depth), depth, 0)
        sampled = self.read(depth)
        if native.ENABLED:
            self.clear = native.visible(self.xy, far, depth, sampled, 0.25)
        else:
            inside = ((self.xy >= 1) & (self.xy <= np.array(cam["size"]) - 2)).all(1)
            self.clear = inside * (far < sampled + 0.25)
        self.trust, self.open = ramp(front, LOW) * self.clear, self.clear                         # open: clear, and skin in the photo
        self.sees = self.trust                                                                # the same whatever the photo shows there
        self.hair = np.full(len(far), 99.0)                                                   # cm to the nearest hair
        if area is not None:
            bare = self.read(cv2.erode((area == areas.SKIN).astype(np.uint8), np.ones((7, 7)))) > 0.99
            self.trust, self.open = self.trust * bare, self.open * bare
            self.hair = self.read(cv2.distanceTransform((area != areas.HAIR).astype(np.uint8), cv2.DIST_L2, 5)) / near

    def read(self, im):
        """What a picture shows at each spot."""
        if native.ENABLED:
            xy = self.xy.astype(np.float32)
            padded = cv2.copyMakeBorder(im, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            return native.sample(padded, xy + 1)
        return cv2.remap(im.astype(np.float32), *(self.sheet.picture(self.xy[:, i]).astype(np.float32) for i in (0, 1)), cv2.INTER_LINEAR)[self.sheet.hit]


def view(p, shape, size, photo, cam, found, area, twins=None):
    """One photo on the maps: {part: (colour of each spot without light, how far to trust it, its Look)}. twins: also as it would look on the other half, in a second one"""
    solid, parts = Solid(p, shape.faces), [one for one in (heads.SKIN, heads.BODY) if (shape.kinds == one).any()]        # the face comes first and says what is usual
    sheets = [(Sheet(p, shape, size, part, t, solid), part, t) for t in ([None] if twins is None else [None, twins]) for part in parts]
    out = []
    for (sheet, part, t), arrives in zip(sheets, daylight(sheets, shape, found)):
        look = Look(sheet, cam, area)
        if part == heads.SKIN:
            out.append({})
            usual = np.median(arrives[match.bare(sheet, shape)], 0)
        arrives = arrives / usual
        trust = look.trust * ramp(arrives[:, 0], DIM)
        colour = look.read(photo) / np.maximum(arrives, DIM[0])
        if part == heads.SKIN:
            good = match.bare(sheet, shape) & (trust > 0.5)
            own = np.percentile(colour[good, 2] / colour[good, 0], SHINE)
        trust = trust * (look.hair > HAIRY)
        out[-1][part] = dull(sheet, colour, own), trust, look
    return out


def dull(sheet, colour, own):
    """Takes shine away. It is white, so it adds the same to red, green and blue, and skin has little blue of its own: own is how much, beside its red."""
    red, _, blue = soft(sheet, colour, WET).T
    return colour - DULL * np.clip((blue - own * red) / (1 - own), 0, blue / 2)[:, None]


def matt(im, own, near):
    """A picture with shine taken away as far as dull() can, how far each pixel then speaks of the skin (0 to 1), and the shine. own: blue beside red in this skin; near: pixels per cm."""
    red, _, blue = cv2.split(cv2.GaussianBlur(im.astype(np.float32), (0, 0), WET * near))
    shine = np.clip((blue - own * red) / (1 - own), 0, blue / 2)
    return im - DULL * shine[..., None], 1 - ramp(shine / np.maximum(red, 1e-4), GLOSS), shine


def carried(sheet, colour, trust, usual):
    """Fills what no photo shows from the skin round it, wider and wider, and what lies far from any with the usual colour. Maps, not spots."""
    known = colour * trust[..., None]
    out, sure = known.copy(), trust.copy()
    for wide in (0.2, 0.6, 2, 6, 20):
        have = smooth(sheet, trust, wide)
        new = np.clip(have / 0.05, 0, 1) * (1 - sure)
        out += smooth(sheet, known, wide) * (new / np.maximum(have, 1e-6))[..., None]
        sure += new
    return out + np.asarray(usual, np.float32) * (1 - sure)[..., None]


def spread(sheet, colour, trust, usual):
    """The same for spots. Fade into the fill at a visibility edge before the next correction sees it as a scratch."""
    support = soft(sheet, (trust > LEAST).astype(np.float32), NEAT)
    trust = trust * ramp(support, (0.45, 0.95))
    if native.ENABLED:
        return native.atlas(sheet, [(colour, trust)], usual=usual)
    return carried(sheet, sheet.picture(colour).astype(np.float32), sheet.picture(trust).astype(np.float32).reshape(sheet.hit.shape), usual)[sheet.hit]


def near(cam):
    """Pixels per cm at the head."""
    return cam["zoom"] / np.linalg.norm(np.array(cam["at"]) - MIDDLE)


class Features:
    """Brows, eyes, nose, mouth and ears, as shapes drawn round them in every photo. Each belongs to one photo, the front one or for the ears the side one, which paints it whole.
    Out of every other photo it is cut: two photos never agree to the millimetre, and a brow made of both has two ends."""

    def __init__(self, page, cams):
        self.mine, self.theirs = {}, {}
        for v, cam in cams.items():
            places, size, px = page[v]["places"], cam["size"][::-1], near(cam)
            marks = np.asarray(places["marks"]["at"], float)
            face = self.drawn([marks[one] for one in (*areas.LIDS, areas.LIPS, areas.NOSE)], size, px)
            brow = self.drawn([marks[one] for one in areas.BROWS], size, px, BROW)
            face = np.maximum(face, brow)
            ears = self.drawn([places[one]["at"] for one in ("ear_l", "ear_r") if one in places], size, px)
            if len(cams) == 1:
                face, ears = np.maximum(face, ears), 0 * ears
            self.mine[v], self.theirs[v] = (face, ears) if v == "front" else (ears, face)

    @staticmethod
    def drawn(shapes, size, px, margin=OWN):
        whole = np.zeros(size, np.uint8)
        for one in shapes:
            whole |= areas.patch(size, one).astype(np.uint8)
        return 1 - ramp(cv2.distanceTransform(1 - whole, cv2.DIST_L2, 5) / px, (margin, margin + 0.1)) if whole.any() else np.zeros(size)

    def shared(self, looks):
        """[(view, Look, trust)] of the same spots, the front photo's first -> how far each photo counts at each spot"""
        # A camera can own an ear without seeing the inside of every fold.
        # The front view also owns features labelled as eyes rather than skin.
        own = [look.read(self.mine[v]) * (look.sees if v == "front" else look.trust) for v, look, _ in looks]
        out = []
        for i, (v, look, trust) in enumerate(looks):
            t = np.maximum(trust, own[i]) * (1 - look.read(self.theirs[v]))
            for j, (other_, _, _) in enumerate(looks):
                if other_ != v:
                    t = t * (1 - own[j])
            out.append(t)
        sure = ramp(out[0], LEAD)
        return [out[0]] + [t * (1 - sure) for t in out[1:]]


def blend(sheet, parts):
    """[(colour, trust)] of the same spots -> the photos as one, and the best trust. Every spot is given to one photo; marks of each size then pass over the border within their own width."""
    if native.ENABLED:
        return native.atlas(sheet, parts, BANDS, NEAT, LEAST), np.max([t for _, t in parts], 0)
    flat = lambda a: sheet.picture(a).astype(np.float32).reshape(sheet.hit.shape + a.shape[1:])
    trust = [flat(t) for _, t in parts]
    best = np.argmax([smooth(sheet, t, NEAT) * (t > LEAST) for t in trust], 0)

    def split(i):
        """One photo's colours, carried on beyond what it shows, as marks of each size, each only as far as this photo paints; and that share."""
        colour, know = np.cbrt(np.maximum(parts[i][0], 0)), ramp(parts[i][1], (LEAST, 2 * LEAST))
        now, mine = carried(sheet, flat(colour), flat(know), np.average(colour, axis=0, weights=know + 1e-9)), (best == i).astype(np.float32)
        for wide in (*BANDS, None):
            less = smooth(sheet, now, wide) if wide else 0
            share = smooth(sheet, mine, wide or BANDS[-1])
            yield (now - less) * share[..., None], share
            now = less

    with ThreadPoolExecutor() as pool:
        every = list(pool.map(lambda i: list(split(i)), range(len(parts))))
    out = sum(sum(a for a, _ in size) / np.maximum(sum(s for _, s in size), 1e-6)[..., None] for size in zip(*every))
    return np.maximum(out[sheet.hit], 0) ** 3, np.max([t for _, t in parts], 0)


def tame(sheet, colour, known, free):
    """Keeps the broad colour of badly seen skin, such as that in the shade below the jaw, within what the well seen skin of this person has. known: well seen spots; free: how far a spot is held to it, 0 to 1"""
    broad = np.log(np.maximum(soft(sheet, colour * free[:, None], 0.6) / np.maximum(soft(sheet, free, 0.6), 1e-3)[:, None], 1e-3))          # hair beside it does not make skin darker
    grey = broad.mean(1, keepdims=True)
    parts = np.concatenate([grey, broad - grey], 1)
    if known.sum() > ENOUGH:
        tame.range = np.percentile(parts[known], (1, 99), axis=0) + np.array([[-1], [1]]) * TAME * np.array([4, 1, 1, 1])
    held = np.clip(parts, *tame.range) - parts
    return colour * np.exp((held[:, :1] + held[:, 1:]) * free[:, None])


def lay(pictures, cams, found, p, shape, fields, size=SIZE, page=None):
    """pictures: {view: linear photo}. p: the points, or {view: points} when the person stood differently in each. fields: {view: areas, or None}. page: what the photo reader found. -> {part: map (size, size, 3) in the front photo's exposure}, how far the side photo is from the front where both see well: (half, 9 of 10) for red, green, blue"""
    p = p if isinstance(p, dict) else {name: p for name in cams}
    seen = {name: view(p[name], shape, size, pictures[name], cams[name], found[name], fields[name], other(p["front"]) if name == "side" else None) for name in cams}
    front, p = seen["front"][0], p["front"]
    parts, off = {part: [("front", *one)] for part, one in front.items()}, None
    if "side" in seen:
        side, half = seen["side"]
        (colour, trust, _), (beside, sure, _) = front[heads.SKIN], side[heads.SKIN]
        both = (trust > 0.5) & (sure > 0.5) & match.bare(Sheet(p, shape, size), shape)
        if both.sum() < 100:
            raise SystemExit("front and side photo show too little of the same skin to be matched")
        ratio = colour[both] / np.maximum(beside[both], 1e-4)
        same = np.median(ratio, 0)
        off = np.percentile(np.abs(ratio / same - 1), (50, 90), axis=0)
        for part in parts:
            parts[part] += [("side", c * same, t, look) for c, t, look in (side[part], half[part])]
    features = Features(page, cams) if page else None
    out = {}
    for part, some in parts.items():
        sheet = Sheet(p, shape, size, part)
        trusts = features.shared([(v, look, t) for v, _, t, look in some]) if features else [t for _, _, t, _ in some]
        colour, trust = blend(sheet, [(c, t) for (_, c, _, _), t in zip(some, trusts)])
        if part == heads.SKIN or (trust > 0.5).sum() > ENOUGH:                                # a body that no photo shows takes the face's colour
            usual = np.average(colour, axis=0, weights=trust)
        out[part] = beyond(sheet, spread(sheet, colour, trust, usual))
    return out, off


def person(home, views):
    """{view: points} of head and body as the person held them in each photo, where the cameras are."""
    stand = wear.stand(home / "shape")
    return {v: stand.back(np.concatenate([wear.read(home / f"shape/posed_{v}_{part}.bin") for part in ("head", "body")])) for v in views}


def main(who):
    home = ROOT / f"characters/{who}"
    page, cams, found = photos(home), json.loads((home / "shape/cameras.json").read_text()), json.loads((home / "light/lamps.json").read_text())
    pictures = {name: match.linear(cv2.imread(str(home / page[name]["photo"]))) for name in cams}
    held, shape = person(home, cams), heads.whole()
    fields = {name: cv2.imread(str(home / page[name]["areas"]), cv2.IMREAD_GRAYSCALE) for name in cams}
    fields = {name: clean(area, matte(pictures[name], area, near(cams[name]), page[name]["places"])[0], near(cams[name])) for name, area in fields.items()}
    maps, off = lay(pictures, cams, found, held, shape, fields, page=page)
    level = GREY / np.median(pictures["front"][fields["front"] == areas.WALL])
    for part, name in ((heads.SKIN, "skin"), (heads.BODY, "body")):
        cv2.imwrite(str(home / f"light/{name}.png"), match.picture(maps[part] * level))
    if off is not None:
        print(f"{who}: front and side give the same skin to within {' '.join(f'{100 * a:.1f}' for a in off[0])} % (red green blue), 9 of 10 places {' '.join(f'{100 * a:.1f}' for a in off[1])} %")


if __name__ == "__main__":
    main(*sys.argv[1:])
