"""Says for every pixel of a photo whether it is wall, skin, hair or eye, and where the hairline runs.

  .venv_mica/bin/python3 src/likeness/photos/areas.py <character id> [out folder]      the front photo, with the areas tinted and the hairline drawn on

The wall is plain, so its colour is enough (wall.py). The eyes are what lies between the lids. Skin and hair are learned from the photo itself: skin from the middle of the face, hair from just inside the upper edge of the head.
Everything between is settled by colour and by what lies next to it (GrabCut).
"""
import pathlib, sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness.photos.irises import between
from likeness.photos.wall import wall

WALL, SKIN, HAIR, EYE = 0, 1, 2, 3
OUTLINE, BROWS, LIDS, LIPS, NOSE = slice(0, 33), (slice(43, 52), slice(97, 106)), (slice(33, 43), slice(87, 97)), slice(52, 72), slice(72, 87)          # among the 106 marks


def patch(shape, points):
    room = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(room, cv2.convexHull(np.asarray(points, np.float32)).round().astype(np.int32), 1)
    return room > 0


def read(im, marks, lids=None, front=True):
    """lids: what lids.read gave; from the side leave them out: there is no hairline to follow then. -> areas (h, w): WALL, SKIN, HAIR or EYE; hairline (n, 2) from the person's right to their left, or None if no hair meets the forehead"""
    shape = im.shape[:2]
    eyes = (marks[38] + marks[88]) / 2
    high = np.linalg.norm(marks[0] - eyes)                              # from the eyes to the chin
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    plain = (wall(((im / 255.0) ** 2.2).astype(np.float32)) > 0.5).astype(np.uint8)
    many, names = cv2.connectedComponents(plain)
    edge = np.unique(np.r_[names[0], names[:, 0], names[:, -1]])
    person = ~np.isin(names, edge[edge > 0])
    inside = cv2.distanceTransform(person.astype(np.uint8), cv2.DIST_L2, 5)
    face = patch(shape, np.r_[marks[OUTLINE], marks[BROWS[0]], marks[BROWS[1]]])
    not_skin = np.any([patch(shape, marks[one]) for one in BROWS] + [patch(shape, marks[s]) for s in (*LIDS, LIPS)], 0)
    not_skin = cv2.dilate(not_skin.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    skin = cv2.erode(face.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    skin &= ~not_skin & (rows > eyes[1]) & (rows < marks[86][1] + 0.1 * high)                             # cheeks and nose: no beard, no fringe
    hair = person & (inside > 0.02 * high) & (inside < 0.10 * high) & (rows < eyes[1] - 0.55 * high)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 0.01 * high), cv2.COLOR_BGR2LAB).astype(np.float32)
    like = [np.linalg.norm((lab - np.median(lab[some], 0)) * [0.5, 1, 1], axis=-1) for some in (hair, skin)]            # shade says less than colour: skin has shadows
    asked = np.where(person, np.where((like[0] < like[1]) & (rows < marks[0][1]), cv2.GC_PR_BGD, cv2.GC_PR_FGD), cv2.GC_BGD).astype(np.uint8)
    hair &= like[0] < like[1]                                           # from the side a bare forehead lies at the upper edge as well
    asked[hair], asked[skin] = cv2.GC_BGD, cv2.GC_FGD
    painted = im.copy()
    painted[~person] = np.median(im[hair], 0)                           # the wall must not be learned as hair
    cv2.grabCut(cv2.cvtColor(painted, cv2.COLOR_BGR2LAB), asked, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    areas = np.where(person, np.where(np.isin(asked, (cv2.GC_FGD, cv2.GC_PR_FGD)), SKIN, HAIR), WALL).astype(np.uint8)
    many, names = cv2.connectedComponents((areas == HAIR).astype(np.uint8))
    on_head = np.unique(names[hair & (areas == HAIR)])
    areas[(areas == HAIR) & ~np.isin(names, on_head) & face] = SKIN                                     # lashes, pupils, moles: not hair of the head
    many, names, size, _ = cv2.connectedComponentsWithStats((areas == SKIN).astype(np.uint8))
    areas[(areas == SKIN) & (size[names, cv2.CC_STAT_AREA] < 0.002 * high * high) & (rows < eyes[1])] = HAIR       # single hairs against the wall: not skin
    line = hairline(areas, marks, eyes, high) if front else None
    for s in "lr" if lids else ():
        areas[between(shape, lids[f"lid_up_{s}"]["at"], lids[f"lid_low_{s}"]["at"], 0) > 0.5] = EYE
    return areas, line


def hairline(areas, marks, eyes, high):
    """Where going up from between the brows, in every direction, skin ends and hair begins."""
    start = eyes - [0, 0.18 * high]
    out = []
    for turn in np.radians(np.arange(-88, 89, 2)):
        ray = start + np.arange(0, 1.6 * high, 0.5)[:, None] * [np.sin(turn), -np.cos(turn)]
        x, y = ray.round().astype(int).T
        good = (x >= 0) & (y >= 0) & (x < areas.shape[1])
        seen = areas[y[good], x[good]]
        far = 0.10 * high / 0.5                                         # brows and lashes near the start are not the hairline
        k = np.flatnonzero((seen != SKIN) & (np.arange(len(seen)) > far))
        k = [i for i in k if (seen[i:i + int(0.03 * high / 0.5) + 1] != SKIN).all()]
        if k and seen[k[0]] == HAIR:
            out.append(ray[k[0]])
    return np.array(out) if len(out) > 10 else None


def main(who, out=None):
    import check_photos
    from likeness.photos import epic, lids
    photo = (ROOT / f"characters/{who}/reference/albedo_prop.jpg").resolve()
    im = cv2.imread(str(photo))
    marks = check_photos.face(check_photos.finder(), im)["marks"]
    areas, line = read(im, marks, lids.read(im, epic.lines([photo])[photo]))
    folder = pathlib.Path(out or ROOT / f"out/{who}/areas")
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "areas.png"), areas * 80)
    tint = np.array([(90, 90, 90), (110, 160, 255), (200, 60, 60), (90, 230, 90)], float)[areas]
    seen = (0.45 * im + 0.55 * tint).astype(np.uint8)
    for x, y in line if line is not None else []:
        cv2.circle(seen, (int(round(x)), int(round(y))), 4, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(folder / "seen.png"), np.hstack([im, seen]))
    print(who, *(f"{name} {(areas == k).mean():.0%}" for name, k in (("wall", WALL), ("skin", SKIN), ("hair", HAIR), ("eyes", EYE))), f"hairline {0 if line is None else len(line)} places", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
