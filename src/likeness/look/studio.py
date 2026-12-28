"""Photographs the character in Unreal as its photos were taken: the same cameras, the lamps the light matcher found, the photo's own wall.

  .venv_mica/bin/python3 src/likeness/look/studio.py <character id> [TIMES=1]      after shape/wear.py, light/match.py and light/skin.py; writes characters/<id>/look/

The light matcher knows how the lamps stand to each other, not how bright Unreal's picture gets. So the first pictures are small, and the lamps burn stronger or weaker until bare skin is as bright as in the photo.
Writes render_<view>.png and level.json, how strong and of what colour the lamps then are. TIMES: so many times larger than the photo; hairs are thinner than a dot and need 4.
"""
import json, pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import ue, native
from likeness.light import match
from likeness.light.lamps import MIDDLE, Scene
from likeness.photos import areas
from likeness.photos.page import photos
from likeness.shape import clay, heads, wear

SKY = 34.0                                     # candela of each of the six lamps that make even light, for even light of 1
DARK_WALL, LIFT = 0.01, (0.33, 0.0024)         # Unreal swallows the darkest tones: a wall darker than the first is raised (times, plus)
SHINE = 0.4                                    # of a lamp's own strength: seen in the wet of the eyes and on the skin. In full they are harder than a studio's soft boxes
CLOSE, TURNS = 0.02, 6                         # bare skin this near to the photo's brightness is near enough; pictures it may take
SKIN = {"head": {"Basecolor": "skin", "Color_CHEST": "skin"}, "body": {"Basecolor": "body"}}


def camera(cam, stand):
    """Our camera as Unreal wants it, before the person's own body. We count a pixel from its middle, Unreal from its corner: turned by half a pixel."""
    a, half = clay.axes(cam), 0.5 / cam["zoom"]
    a = np.stack([a[0], a[1] + half * a[2], a[2] - half * a[0] - half * a[1]])
    a = a / np.linalg.norm(a, axis=1, keepdims=True) @ stand.turn
    return {"at": stand.there(np.array(cam["at"])).tolist(), "ahead": a[2].tolist(), "up": (-a[1]).tolist(), "zoom": cam["zoom"], "size": cam["size"]}


def lamps(found, stand, level, shine=SHINE):
    """The found lamps before the person's own body. A smaller head stands nearer to its lamps, so they burn less. level: light for red, green and blue."""
    top = max(level)
    colour = (match.picture(np.array(level)[None, None] / top)[0, 0, ::-1] / 255).tolist()
    return {name: {"at": stand.there(np.array(one["at"])).tolist(), "to": stand.there(np.array(one["to"], float)).tolist(), "size": [s * stand.scale for s in one["size"]], "strength": one["strength"] * stand.scale ** 2 * top, "colour": colour, "shine": shine}
            for name, one in found["lamps"].items()}


def lighting(found, stand, level, shine, mask, most):
    """Use the same calibrated soft boxes, fill and scrim for fitting and delivery."""
    return dict(lamps=lamps(found, stand, [most * x for x in level], shine),
                sky=SKY * found["sky"] * float(np.mean(level)),
                middle=float(stand.there(MIDDLE)[2]), mask=str(mask) if mask else None)


def wall(photo, area):
    """The wall alone, 8 bit: what stands before it is filled in from around, soft as walls are."""
    know = cv2.erode((area == areas.WALL).astype(np.uint8), np.ones((15, 15))).astype(np.float32)
    whole, left = np.zeros(photo.shape, np.float32), np.ones(know.shape, np.float32)
    for wide in (5, 12, 30, 80, 200):                                                         # as near as there is wall to see
        share = cv2.GaussianBlur(know, (0, 0), wide)
        take = left * np.clip(share / 0.3, 0, 1)
        whole += take[..., None] * cv2.GaussianBlur(photo.astype(np.float32) * know[..., None], (0, 0), wide) / np.maximum(share, 1e-6)[..., None]
        left -= take
    return np.clip(whole + left[..., None] * photo[know > 0].mean(0) + np.random.default_rng(5).random(photo.shape) - 0.5, 0, 255).round().astype(np.uint8)          # the noise hides the steps of 8 bits


def hair_capture(looks, views):
    """Keep the dark correction in the studio. Unfitted views share the general gloss."""
    if any(isinstance(v, dict) for v in looks.values()):
        return {v: {"ShadowLift": LIFT[1], **looks.get(v, looks.get("any", {}))} for v in views}
    return {"ShadowLift": LIFT[1], **looks}


class Studio:
    """Everything the pictures need, and what they are compared with."""

    def __init__(self, who):
        self.jobs = 0
        self.who, self.home = who, ROOT / f"characters/{who}"
        self.look = self.home / "look"
        self.look.mkdir(exist_ok=True)
        page = self.page = photos(self.home)
        self.cams, self.found = (json.loads((self.home / f).read_text()) for f in ("shape/cameras.json", "light/lamps.json"))
        self.stand = wear.stand(self.home / "shape")
        self.plain = {v: cv2.imread(str(self.home / page[v]["photo"])) for v in self.cams}
        self.photo = {v: match.linear(im) for v, im in self.plain.items()}
        self.area = {v: cv2.imread(str(self.home / page[v]["areas"]), cv2.IMREAD_GRAYSCALE) for v in self.cams}
        head, self.shape = np.load(self.home / "shape/worn.npy"), heads.Shape().only(heads.SKIN, *heads.EYES)
        self.scene = {v: Scene(cam, head, self.shape) for v, cam in self.cams.items()}
        self.bare = {v: s.picture((match.bare(s, self.shape) & (s.front > match.RIM[1])).astype(float)) * (cv2.erode((self.area[v] == areas.SKIN).astype(np.uint8), np.ones((9, 9))) > 0) > 0 for v, s in self.scene.items()}
        file = self.look / "level.json"
        file_ = self.look / "shine.json"
        self.shine = json.loads(file_.read_text()) if file_.exists() else {v: SHINE for v in self.cams}
        self.level = json.loads(file.read_text()) if file.exists() else {v: [1.0, 1.0, 1.0] for v in self.cams}
        for v in self.cams:
            cv2.imwrite(str(self.look / f"wall_{v}.png"), wall(self.plain[v], self.area[v]))

    def view(self, v, times):
        mask, most = self.look / f"mask_{v}.png", 1.0
        if mask.exists():
            most = json.loads((self.look / "mask.json").read_text())[v]
        dark = np.median(self.photo[v][self.area[v] == areas.WALL]) < DARK_WALL
        return {**camera(self.cams[v], self.stand),
                **lighting(self.found[v], self.stand, self.level[v], self.shine[v], mask if mask.exists() else None, most),
                "wall": {"picture": str(self.look / f"wall_{v}.png"), "times": LIFT[0] if dark else 1.0, "plus": LIFT[1] if dark else 0.0},
                "times": times}

    def shoot(self, times=1, only=None, **more):
        """Takes the pictures. more: what else the page may say, such as hair or eyes."""
        skin = {part: {name: str(self.home / f"light/{file}.png") for name, file in names.items()} for part, names in SKIN.items()}
        eyes = self.look / "eyes.json"
        if eyes.exists():
            more = {"eyes": json.loads(eyes.read_text()), **more}
        gloss = self.look / "hair.json"
        if more.get("hair") and gloss.exists():
            more = {"hairlook": json.loads(gloss.read_text()), **more}
        if more.get("hair"):
            more["hairlook"] = hair_capture(more.get("hairlook", {}), only or self.cams)
        (self.look / "studio.json").write_text(json.dumps({"views": {v: self.view(v, times) for v in only or self.cams}, "skin": skin, **more}, indent=1))
        self.jobs += 1
        with native.span("capture", job=self.jobs, views=list(only or self.cams), scale=times):
            captured = ue.main("studio", self.who)
        if not captured:
            raise SystemExit("Unreal took no picture")

    def render(self, v):
        """The last picture, linear, as large as the photo."""
        return match.linear(cv2.resize(cv2.imread(str(self.look / f"render_{v}.png")), tuple(self.cams[v]["size"]), interpolation=cv2.INTER_AREA))

    def off(self, v):
        """How the photo's bare skin stands to the picture's: (the usual share for red, green and blue; how far half and 9 of 10 places are from that)."""
        a, b = (cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2)[self.bare[v]] for im in (self.photo[v], self.render(v)))
        ratio = a / np.maximum(b, 1e-3)
        usual = np.median(ratio, 0)
        return usual, np.percentile(np.abs(ratio / usual - 1).mean(1), (50, 90))

    def expose(self, **more):
        """Small pictures until bare skin is as bright as in the photo."""
        todo = list(self.cams)
        for _ in range(TURNS):
            self.shoot(1, todo, **more)
            for v in list(todo):
                usual, spread = self.off(v)
                print(f"{self.who} {v}: the photo's skin is {' '.join(f'{x:.3f}' for x in usual)} times the picture's (red green blue); apart from that half the places are within {100 * spread[0]:.1f} %, 9 of 10 within {100 * spread[1]:.1f} %")
                if np.abs(usual - 1).max() < CLOSE:
                    todo.remove(v)
                else:
                    self.level[v] = (np.array(self.level[v]) * usual).tolist()
            (self.look / "level.json").write_text(json.dumps(self.level) + "\n")
            if not todo:
                return
        raise SystemExit(f"{self.who}: the light of {' and '.join(todo)} could not be matched in {TURNS} pictures")


def main(who, *words):
    ask = dict(w.split("=", 1) for w in words)
    studio = Studio(who)
    studio.expose()
    if int(ask.get("TIMES", 1)) > 1:
        studio.shoot(int(ask["TIMES"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
