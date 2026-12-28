"""How the light of studio lamps falls on a head: panels with a place, a size and a strength, shadows included.

A lamp is {at, to, size, strength}: where it stands (cm), what it looks at, width and height of the panel (cm), candela, as Unreal's RectLight takes them. The numbers here are what Unreal's camera with a fixed exposure sees on white skin.
"""
import numpy as np

from likeness import native
from likeness.shape import clay, heads

FINE = 9.0                                     # shadow map, pixels per cm
MIDDLE = np.array([0, 6, 172.0])                # of the head and throat, on Epic's heads
WIDE = 36.0                                    # cm from there to the edge of a shadow map
STEP = 40.0                                    # cm: a panel is cut into pieces no larger than this
KEPT = 16                                      # shadow maps: as many as one lamp or one part of the even light needs
OFF = 0.08                                     # cm above the skin, or it would shade itself


class Solid:
    """What stands in the light. Remembers the last shadow maps: several maps of one person ask for the same ones."""

    def __init__(self, p, faces):
        self.p, self.faces, self.maps = p, faces, {}

    def map(self, eye, cam):
        key = tuple(np.round(eye, 6))
        if key not in self.maps:
            if len(self.maps) >= KEPT:
                self.maps.pop(next(iter(self.maps)))
            self.maps[key] = native.depth(cam, self.p, self.faces)
        return self.maps[key]


class Scene:
    """What one camera sees of a head: the spot on the skin in every pixel, and which way it faces."""

    def __init__(self, cam, p, shape):
        face, weight, self.far = clay.raster(cam, p, shape.faces)
        self.stand(face, weight, p, shape)
        way = np.asarray(cam["at"]) - self.at
        self.front = (way * self.n).sum(1) / np.linalg.norm(way, axis=1)                      # cosine: 1 looks straight into the camera
        self.near = np.median(cam["zoom"] / self.far[self.hit])                                # pixels per cm

    def stand(self, face, weight, p, shape, other=slice(None), solid=None):
        """solid: shared with other scenes of the same points. other: for each point the one that stands in for it, such as its twin on the other half of the face."""
        self.solid = solid or Solid(p, shape.faces)
        self.p, self.faces, self.face, self.weight, self.hit = p, shape.faces, face, weight, face >= 0
        n = clay.normals(p, shape.faces) * clay.facing(p, shape.faces[shape.kinds == heads.SKIN])
        if native.ENABLED:
            self.at, self.n = native.surface(face, weight, shape.faces, p[other], n[other])
            return
        f, w = shape.faces[face[self.hit]], weight[self.hit][..., None]
        self.at, n = (p[other][f] * w).sum(1), (n[other][f] * w).sum(1)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def picture(self, values):
        out = np.zeros((*self.hit.shape, *values.shape[1:]))
        out[self.hit] = values
        return out

    def lit(self, eye):
        """Which spots a small light at `eye` reaches."""
        far = np.linalg.norm(eye - MIDDLE)
        x, y, z = eye - MIDDLE
        half = int(WIDE * FINE)
        cam = clay.orbit(np.degrees(np.arctan2(x, y)), MIDDLE, far, FINE * far, [2 * half, 2 * half], [half - 0.5, half - 0.5], pitch=-np.degrees(np.arcsin(np.clip(z / far, -0.999, 0.999))))
        depth = self.solid.map(eye, cam)
        xy, d = clay.seen(cam, self.at + self.n * OFF)
        i = np.clip(xy.round().astype(int), 0, 2 * half - 1)
        return d < depth[i[:, 1], i[:, 0]] + 0.04

    def falls(self, lamp):
        """The light one lamp of 1 candela brings to every spot that the camera sees."""
        at, to = np.asarray(lamp["at"], float), np.asarray(lamp["to"], float)
        ahead = (to - at) / np.linalg.norm(to - at)
        side = np.cross(ahead, [0, 0, 1.0]) if abs(ahead[2]) < 0.99 else np.array([1.0, 0, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, ahead)
        many = [max(1, int(np.ceil(s / STEP))) for s in lamp["size"]]
        out = np.zeros(len(self.at))
        for i in range(many[0]):
            for j in range(many[1]):
                eye = at + side * lamp["size"][0] * ((i + 0.5) / many[0] - 0.5) + up * lamp["size"][1] * ((j + 0.5) / many[1] - 0.5)
                if native.ENABLED and len(self.at):
                    out += native.dispatch(2, len(out), 1, 1, 1, 0,
                                           (self.at, self.n, self.lit(eye), np.r_[eye, ahead]), out.shape)
                    continue
                way = eye - self.at
                far = np.linalg.norm(way, axis=1)
                way /= far[:, None]
                out += np.clip((way * self.n).sum(1), 0, None) * np.clip(-way @ ahead, 0, None) / (far / 100) ** 2 * self.lit(eye)
        return out / many[0] / many[1] / np.pi

    def around(self, part=0, parts=1, many=160):
        """The light that an even glow from every side brings: 1 where nothing stands in its way. It can be worked out in parts that add up."""
        k = np.arange(many) + 0.5
        down, turn = np.arccos(1 - 2 * k / many), np.pi * (1 + 5 ** 0.5) * k
        out = np.zeros(len(self.at))
        for way in np.stack([np.cos(turn) * np.sin(down), np.sin(turn) * np.sin(down), np.cos(down)], 1)[part::parts]:
            front = self.n @ way
            if (front > 0).any():
                out += np.clip(front, 0, None) * self.lit(MIDDLE + way * 2000)
        return out * 4 / many
