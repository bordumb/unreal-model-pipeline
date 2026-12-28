"""The skin loop: takes pictures in Unreal, compares them with the photos, and mends the skin until they agree.

  .venv_mica/bin/python3 src/likeness/look/coat.py <character id> [ROUNDS=4]      after light/skin.py; about 20 seconds a round; mends light/skin.png and light/body.png, writes look/mask_<view>.png

Two things can be wrong in a picture. The light is broad and grey, and belongs to one photo alone: a soft mask before the lamps takes that, as a studio does with flags and scrims.
Everything finer or coloured is the skin's, and there is one skin for all views.
"""
import json, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.hair import trace
from likeness.hair.comb import FLAT, GRAFT, split
from likeness.hair.ground import Ground, look as hairs, step
from likeness.light import match, skin
from likeness.light.lamps import Solid
from likeness.look.studio import Studio
from likeness.photos import areas
from likeness.photos.matte import clean
from likeness.shape import heads

BROAD = 0.7                                    # cm: finer than this is skin and no light
MASK = (0.5, 2.2)                              # a mask may dim and strengthen a lamp so far
STEP = 0.85                                    # the share of an error that is mended at once: more would swing
SHINES = (0.05, 1.0)                           # what a lamp may shine on the skin, as a share of its own strength
MOST = 1.8                                     # times: a spot's colour changes no more in one round
UNDER = (0.7, 0.97)                            # how much hair hides there: above the first the skin takes on the shade of the hair over it, so that nothing pale shines through
FAINT = 0.08                                   # where traced strands leave only faint cover
OWNER = 6                                      # a hair lies in one place, but two photos show it in two: the higher, the more the one that sees a spot better decides alone
HALF = 0.4                                     # how far the side photo is trusted for the half of the face it does not show
LEAST = 0.004                                  # light: below this a photo says nothing about colour
NAMES = {heads.SKIN: "skin", heads.BODY: "body"}


def blur(a, know, wide):
    """a, blurred by so many pixels, only from where know is."""
    w = cv2.GaussianBlur(know.astype(np.float32), (0, 0), wide)
    top = cv2.GaussianBlur((a * (know if a.ndim == 2 else know[..., None])).astype(np.float32), (0, 0), wide)
    return top / np.maximum(w if a.ndim == 2 else w[..., None], 1e-6), w


def brows(shape, places, near):
    """Reserve a margin for the brow hairs beyond the landmark contour and for differences between views."""
    marks = np.asarray(places["marks"]["at"], float)
    mask = np.maximum.reduce([areas.patch(shape, marks[one]) for one in areas.BROWS])
    distance = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return step(distance / near, 1.0, 0.6)


def wisps(cover, near):
    """Spread only isolated, translucent bundles over a source-pixel footprint.
    A hard contrast boost on these tiny strokes exaggerates the red channel of skin.
    Preserve the gaps between locks where density changes into the part."""
    smooth = native.gaussian if native.ENABLED else lambda a, sigma: cv2.GaussianBlur(a, (0, 0), sigma)
    density = smooth(cover, max(.6, .12 * near))
    mix = step(density, .45, .12) * step(cover, .8, .4)
    return np.where(cover > 0, cover + mix * (smooth(cover, .7) - cover), 0).astype(np.float32)


def ear_margin(sheet, ear):
    """A root cannot grow inside an ear, even if another view sees hair behind it."""
    inside = sheet.picture(ear[sheet.face[sheet.hit]]).astype(np.uint8)
    # Selecting triangles by their centres leaves notches between adjacent
    # triangles. Close them in each ear island, then feather in skin units.
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for loop in contours:
        cv2.fillConvexPoly(inside, cv2.convexHull(loop), 1)
    distance = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)[sheet.hit]
    return step(distance / sheet.near, 0, .24)


def temple(area, places, near):
    """Where the side photo resolves hair between the ear and the face.

    The ear obstacle includes a generous margin of flat skin. Recover the
    photo's own wisps there only on the temple side of a measured ear.
    """
    ears = [np.asarray(places[k]["at"], float) for k in ("ear_l", "ear_r") if k in places]
    if not ears or "nose" not in places:
        return None
    nose = np.mean(places["nose"]["at"], axis=0)[0]
    across = np.arange(area.shape[1])
    toward = np.ones_like(across, float)
    inside = np.zeros(area.shape, bool)
    for ear in ears:
        width = np.ptp(ear[:, 0])
        if width <= 0:
            continue
        middle = (ear[:, 0].max() + ear[:, 0].min()) * .5
        forward = (across - middle) * np.sign(nose - middle) / width
        toward = np.minimum(toward, step(forward, 0, .3))
        inside |= areas.patch(area.shape, ear)
    if not inside.any():
        return None
    outside = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5) / near
    hair = cv2.distanceTransform((area != areas.HAIR).astype(np.uint8), cv2.DIST_L2, 5) / near
    return (toward * step(outside, .025, .25) * step(hair, .75, .15)).astype(np.float32)


def below_ear(size, places, near):
    """Feather the region just outside the lower ear where it can cast a shadow."""
    shade = np.zeros(size, np.float32)
    rows = np.arange(size[0])[:, None]
    for key in ("ear_l", "ear_r"):
        if key not in places:
            continue
        points = np.asarray(places[key]["at"])
        low, high = points[:, 1].min(), points[:, 1].max()
        if high <= low:
            continue
        lower = step((rows - low) / (high - low), .55, .85)
        inside = areas.patch(size, points).astype(np.uint8)
        distance = (cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
                    - cv2.distanceTransform(inside, cv2.DIST_L2, 5)) / near
        np.maximum(shade, lower * step(distance, -.12, .02) * step(distance, .9, .35), out=shade)
    return shade


def unshade(sheet, paint, hides, ear_free, shadow):
    """Remove a second ear shadow from the finished albedo before Unreal lights it.

    A camera cannot see all the way into the crease. Carry the support across
    that gap on the surface. Borrow colour only from nearby exposed skin.
    """
    shade = step(skin.soft(sheet, shadow, skin.WET), .05, .45)
    known = ear_free * (1 - shade) * step(hides, .2, .02)
    samples = skin.soft(sheet, np.column_stack((paint * known[:, None], known)), .6)
    target = samples[:, :3] / np.maximum(samples[:, 3:], 1e-3)
    local = skin.soft(sheet, paint, skin.BANDS[0])
    loss = np.clip(target / np.maximum(.002, local), 1, 1.6).mean(1) - 1
    trust = step(samples[:, 3], .015, .1) * shade * step(hides, .3, .1)
    return paint + (target - paint) * (trust * step(loss, .01, .12))[:, None]


def supported(sheet, cover):
    """Only infer an undercoat inside a broad patch of dense roots.

    A nearby root can project onto bare, unseen neck. Require its neighbours
    to agree over the same half-centimetre used for estimating bare skin.
    """
    from likeness.photos.matte import SKIN_WIDE
    return cover * step(skin.soft(sheet, cover, SKIN_WIDE), .65, .95)


def confidence(sheet, hides):
    """At isolated tips a small registration error dominates colour feedback."""
    return .25 + .75 * step(skin.soft(sheet, hides, skin.NEAT), .12, .45)


def adjust(paint, hides, error, weight):
    """Correct light lost to skin filtering, only where the photo supplies a translucent wisp."""
    share = step(hides, 0.02, 0.16) * step(hides, 0.94, 0.75) * skin.ramp(weight, (1e-6, 1e-4))
    delta = error / np.maximum(weight, 1e-6)[:, None]
    return np.clip(paint * np.exp(share[:, None] * np.clip(delta, -np.log(MOST), np.log(MOST))), 0.002, 1)


class Coat:
    def __init__(self, who):
        self.studio = s = Studio(who)
        self.maps = {part: match.linear(cv2.imread(str(s.home / f"light/{name}.png"))) for part, name in NAMES.items()}
        shape, p = heads.whole(), skin.person(s.home, s.cams)
        twins, size = skin.other(p["front"]), skin.SIZE
        self.sheet = {part: skin.Sheet(p["front"], shape, size, part) for part in NAMES}
        ground = Ground(np.load(s.home / "shape/worn.npy"), hairs(s.home))
        self.zone, self.tone = self.scalp(ground), ground.tone
        self.usual = np.median(self.maps[heads.SKIN][self.sheet[heads.SKIN].hit][self.zone == 0], 0)
        fringe = None
        if GRAFT and "side" in ground.views:
            fringe = temple(s.area["side"], s.page["side"]["places"], ground.views["side"].near)
        s.area = {v: clean(s.area[v], one.cover, one.near) for v, one in ground.views.items()}
        self.bald = {}
        self.looks = []                                                                       # (view, part, how it sees the spots, trust, whether it is the half that photo does not show)
        for v, cam in s.cams.items():
            solid, area = Solid(p[v], shape.faces), s.area[v]
            for half in (None, twins) if v == "side" else (None,):
                for part in NAMES:
                    look = skin.Look(skin.Sheet(p[v], shape, size, part, half, solid), cam, area)
                    trust = look.trust * (look.hair > skin.HAIRY)
                    self.looks.append((v, part, look, trust * (1.0 if half is None else HALF), half is not None))
        if GRAFT:
            self.faint = {v: wisps(split(one, self.tone)[1], one.near) for v, one in ground.views.items()}
        else:
            rest = {v: trace.traced(one.cover, one.clear, one.near, np.random.default_rng(17))[1] for v, one in ground.views.items()}
            self.faint = {v: one * (1 - step(one, *FLAT)) for v, one in rest.items()}          # too thin for a strand
        self.hides = {part: self.flat(part, ground) for part in NAMES}
        # Cross-view projection can put hair from behind an ear inside its folds.
        # Start with the conservative region used by the root sampler.
        if GRAFT:
            sheet = self.sheet[heads.SKIN]
            ear = np.zeros(len(shape.faces), bool)
            ear[shape.kinds == heads.SKIN] = ground.ear_faces
            self.ear_free = ear_margin(sheet, ear)
            # The profile and its reflection can vouch for the visible temple.
            # Keep the larger exclusion for feedback, which could amplify a shadow.
            allowed = self.ear_free
            if fringe is not None:
                for v, part, look, _, _ in self.looks:
                    if v == "side" and part == heads.SKIN:
                        allowed = np.maximum(allowed, look.read(fringe) * step(look.sees, .15, .8))
            self.hides[heads.SKIN] *= allowed
            self.confidence = {part: confidence(self.sheet[part], cover) for part, cover in self.hides.items()}
        self.brows = {v: brows(s.area[v].shape, s.page[v]["places"], one.near) for v, one in ground.views.items()} if GRAFT else {}
        self.features = skin.Features(s.page, s.cams)
        self.known = match.bare(self.sheet[heads.SKIN], shape) & (self.looks[0][3] > 0.6) & (self.zone == 0)
        face = self.looks[0][2]
        self.held = (1 - face.read(self.features.mine["front"]) * face.clear) * (1 - self.zone)          # skin that has to keep to the usual colours: not lips, brows and hair
        self.near = {v: scene.near for v, scene in s.scene.items()}
        self.own = {v: np.percentile(s.photo[v][bare][:, 2] / s.photo[v][bare][:, 0], skin.SHINE) for v, bare in s.bare.items()}
        self.skin = {v: cv2.erode((a == areas.SKIN).astype(np.uint8), np.ones((5, 5))) > 0 for v, a in s.area.items()}

    def scalp(self, ground):
        """For each spot of the head's map: 1 below thick hair, 0 where skin shows."""
        from scipy.spatial import cKDTree
        at, held = self.sheet[heads.SKIN].at, ground.held["front"][0]
        near, i = cKDTree(held).query(at, 4, workers=-1)
        # The nearest scalp sample may be almost half a centimetre above the
        # nape. A binary distance cut leaves a scalloped edge on the hidden side.
        falloff = step(near[:, 0], .45, .12)
        fill = skin.ramp(ground.cover[i].mean(1), UNDER) * falloff
        return supported(self.sheet[heads.SKIN], fill) if GRAFT else fill

    def flat(self, part, ground):
        """Project the painted share onto the skin, favouring the photo that sees each spot best."""
        total, sure = 0, 1e-9
        for v, one, look, _, mirrored in self.looks:
            if one == part:
                view = ground.views[v]
                w = (look.sees * look.read((view.area != areas.WALL).astype(float)) * (HALF if mirrored else 1)) ** OWNER
                if GRAFT:
                    # A wisp can be a single photo pixel wide. Linear sampling would spread it over several texels.
                    xy = np.zeros((*look.sheet.hit.shape, 2), np.float32)
                    xy[look.sheet.hit] = look.xy
                    cover = cv2.remap(self.faint[v], xy, None, cv2.INTER_CUBIC)[look.sheet.hit]
                else:
                    cover = look.read(self.faint[v])
                total, sure = total + w * cover, sure + w
        hides = total / sure
        if not GRAFT:
            hides = (hides - FAINT) / (1 - FAINT)
        seen = skin.ramp(sure, (1e-6, 1e-4))
        hides = np.clip(hides, 0, 1) * seen
        if part == heads.SKIN:
            # The broad scalp estimate fills unseen skin. It must not close the gaps along a visible part.
            hides = hides + self.zone * (1 - seen) if GRAFT else np.maximum(hides, self.zone)
        return hides

    def balance(self, previous):
        """The ordinary skin fit excludes hair. Refine the wisps only while their error falls."""
        s = self.studio
        errors = {v: np.log((s.photo[v] + LEAST) / (s.render(v) + LEAST)) for v in s.cams}
        # Judge translucent pixels before projection. Repeated edits when no detail is recovered amplify noise.
        scores = []
        for v, error in errors.items():
            wisp = (self.faint[v] > 0.16) & (self.faint[v] < 0.75)
            if wisp.any():
                scores.append(np.abs(error[wisp]).mean())
        if not scores or np.mean(scores) >= 0.9 * previous:
            return None
        for part, sheet in self.sheet.items():
            total, weight, protected = 0, 0, 0
            for v, one, look, _, mirrored in self.looks:
                if one == part:
                    w = (look.sees * (HALF if mirrored else 1)) ** OWNER
                    # A shadow beneath an ear can look like fine hair. Never turn
                    # that broad shadow into ink on the skin during feedback.
                    ears = self.features.mine[v] if v == "side" else self.features.theirs[v]
                    guard = np.maximum(self.brows[v], ears)
                    protected = np.maximum(protected, look.read(guard) * step(look.sees, 0.0, 0.2))
                    total = total + look.read(errors[v]) * w[:, None]
                    weight = weight + w
            if part == heads.SKIN:
                protected = np.maximum(protected, 1 - self.ear_free)
            paint = adjust(self.maps[part][sheet.hit], self.hides[part], total * ((1 - protected) * self.confidence[part])[:, None], weight)
            self.maps[part] = skin.beyond(sheet, paint)
            cv2.imwrite(str(s.home / f"light/{NAMES[part]}.png"), match.picture(self.maps[part]))
        return float(np.mean(scores))

    def finish(self):
        """Use the last skin fit so the next feedback pass cannot paint the shadow back."""
        s, part = self.studio, heads.SKIN
        if "side" not in s.cams:
            return
        sheet = self.sheet[part]
        shadow = np.zeros(len(self.ear_free), np.float32)
        mask = below_ear(s.area["side"].shape, s.page["side"]["places"], self.near["side"])
        if not mask.any():
            return
        for view, one, look, _, _ in self.looks:
            if view == "side" and one == part:
                np.maximum(shadow, look.read(mask) * step(look.sees, .05, .5), out=shadow)
        paint = self.maps[part][sheet.hit]
        clean = unshade(sheet, paint, self.hides[part], self.ear_free, shadow)
        self.maps[part] = skin.beyond(sheet, clean)
        if not cv2.imwrite(str(s.home / "light/skin.png"), match.picture(self.maps[part])):
            raise OSError("could not write final head albedo")

    def lamps(self, v, off):
        """Gives the broad, grey part of what is off to the mask of this photo. -> how much brighter every pixel will be with it"""
        look, page = self.studio.look, self.studio.look / "mask.json"
        most = json.loads(page.read_text()) if page.exists() else {}
        file, wide = look / f"mask_{v}.png", BROAD * self.near[v]
        was = match.linear(cv2.imread(str(file)))[..., 0] * most[v] if file.exists() else np.ones(off.shape[:2])
        step, sure = blur(np.log(off).mean(-1), self.skin[v], wide)
        wider, _ = blur(np.log(off).mean(-1), self.skin[v], 4 * wide)
        sure = np.clip(sure / 0.2, 0, 1)
        new = np.clip(was * np.exp(STEP * (step * sure + wider * (1 - sure))), *MASK)
        most[v] = float(new.max())
        cv2.imwrite(str(file), match.picture(np.repeat((new / most[v])[..., None], 3, -1)))
        page.write_text(json.dumps(most) + "\n")
        return new / was

    def round(self, times=1):
        """One picture of every view, then mask and skin are mended. -> {view: how far bare skin was off, (half, 9 of 10)}"""
        s, asks, said = self.studio, {part: [] for part in NAMES}, {}
        skins = {part: self.sheet[part].picture(self.bald[part]) if part in self.bald else self.maps[part] for part in NAMES}          # without the hairs on it
        s.shoot(times)
        for v in s.cams:
            (photo, speaks, wet), (picture, _, ours) = (skin.matt(a, self.own[v], self.near[v]) for a in (s.photo[v], s.render(v)))
            s.shine[v] = float(np.clip(s.shine[v] * np.clip(wet[s.bare[v]].mean() / max(ours[s.bare[v]].mean(), 1e-5), 0.5, 2) ** 0.8, *SHINES))
            speaks = np.where(self.skin[v], speaks, 1.0)                                      # hair and lips are judged as they are
            photo, picture = (cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.6) for a in (photo, picture))
            off = native.ratio(photo, picture, LEAST) if native.ENABLED else np.clip((photo + LEAST) / (picture + LEAST), 0.2, 5)
            said[v] = np.percentile(np.abs(off / np.median(off[s.bare[v]], 0) - 1).mean(-1)[s.bare[v]], (50, 90))
            off = off / self.lamps(v, off)[..., None]
            for one, part, look, trust, mirrored in self.looks:
                if one == v:
                    was = skins[part][:, ::-1][self.sheet[part].hit] if mirrored else skins[part][self.sheet[part].hit]          # the maps are mirror images left and right. The hidden half takes the colour of the one that is seen: its own error would never end
                    delta = look.read(np.log(off))
                    colour = native.correction(was, delta, STEP, np.log(MOST), MOST) if native.ENABLED else was * np.exp(np.clip(STEP * delta, -np.log(MOST), np.log(MOST)))
                    asks[part].append((v, look, colour, trust if v == "front" else trust * look.read(speaks)))
        (s.look / "shine.json").write_text(json.dumps(s.shine) + "\n")
        for part, some in asks.items():
            sheet = self.sheet[part]
            trusts = self.features.shared([(v, look, t) for v, look, _, t in some])
            colour, trust = skin.blend(sheet, [(c, t) for (_, _, c, _), t in zip(some, trusts)])
            colour = np.clip(colour, 0.002, 1)
            face = part == heads.SKIN
            mended = skin.tame(sheet, skin.spread(sheet, np.clip(colour, 0.002, 1), trust, self.usual), self.known if face else np.zeros(len(colour), bool), self.held if face else np.ones(len(colour)))
            self.bald[part], hides = mended, self.hides[part][:, None]
            mended = mended * (1 - hides) + self.tone * hides
            self.maps[part] = skin.beyond(sheet, np.clip(mended, 0.002, 1))
            cv2.imwrite(str(s.home / f"light/{NAMES[part]}.png"), match.picture(self.maps[part]))
        return said


def main(who, *words):
    ask = dict(w.split("=", 1) for w in words)
    coat = Coat(who)
    for turn in range(int(ask.get("ROUNDS", 4))):
        print(f"{who} round {turn + 1}: bare skin off by " + ", ".join(f"{v} {100 * half:.1f} % (half), {100 * most:.1f} % (9 of 10)" for v, (half, most) in coat.round().items()), flush=True)
    if GRAFT and coat.bald:
        previous = np.inf
        for _ in range(2):  # Limit compounding corrections on partly visible skin.
            coat.studio.shoot()
            previous = coat.balance(previous)
            if previous is None:
                break
        coat.finish()
    coat.studio.shoot(int(ask.get("TIMES", 1)))


if __name__ == "__main__":
    main(*sys.argv[1:])
