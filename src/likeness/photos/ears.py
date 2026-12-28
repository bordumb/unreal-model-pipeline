"""Finds an ear or the nose in a photo: lays the drawn one over it and lets the picture pull it into place.

  .venv_mica/bin/python3 src/likeness/photos/ears.py <character id> [out folder]      both ears from the front and the one from the side, with the lines it found drawn on

What it follows: the shade in the ear's folds, drawn in the photo's own light, and the lines where the ear hides something behind it. There the ear must be brighter than what lies behind, or of another colour.
No place is typed in. The limits say how far real ears lie from where the rough head has them.
"""
import pathlib, sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from likeness import native
from likeness.light import soft
from likeness.photos.wall import wall
from likeness.shape import clay, heads

SIZE = 27.0                                                         # pixels per cm that the limits and blurs below were set for
LIMIT = torch.tensor([10, 18, 0.08, 0.12, 0.08, 0.06])                # usual difference between a real ear and the rough head's, measured on 14 heads and a fifth added: shift x, y in px, turn, width, height (logs), slant
EDGE, WALL, FOLD = 0.6, 3.0, 0.12                                   # how much lines, and wall where the ear should be, count against shade; cm that something must lie behind to be a line
UNSURE = 1.0                                                        # a worse fit than this is not to be believed
FAINT = 0.05                                                        # a step in brightness (log, per pixel) that counts half


def region(left=True, nose=False):
    """Points of an ear, or of the nose from the tip down, on the standard head."""
    m = heads.basis()[0]
    skin = np.unique(heads.Shape().only(heads.SKIN).faces)
    q = m[skin] * [1 if left else -1, 1, 1]
    if nose:
        return skin[(np.abs(q[:, 0]) < 2.4) & (q[:, 1] > 10.9) & (q[:, 2] > 173.6) & (q[:, 2] < 177.5)]
    return skin[(q[:, 0] > 7.5) & (q[:, 2] > 173.3) & (q[:, 2] < 180.5) & (q[:, 1] > -2.6) & (q[:, 1] < 1.5)]


def linear(im):
    im = im.astype(np.float32) / 255
    return np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4).astype(np.float32)


def blur(t, s):
    r = int(3 * s) + 1
    k = torch.exp(-torch.arange(-r, r + 1.0) ** 2 / 2 / s / s)
    k /= k.sum()
    return F.conv2d(F.pad(F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1)), (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def slopes(t):
    g = torch.zeros(1, 2, *t.shape[2:])
    g[:, 0, :, 1:-1] = (t[0, 0, :, 2:] - t[0, 0, :, :-2]) / 2
    g[:, 1, 1:-1] = (t[0, 0, 2:] - t[0, 0, :-2]) / 2
    return g


def at(field, xy):
    """A picture (h, w) or a field (h, w, n) read between its pixels."""
    many = field[..., None] if field.ndim == 2 else field
    x, y = np.float32(xy[..., 0]), np.float32(xy[..., 1])
    flat = x.reshape(len(x), -1), y.reshape(len(y), -1)
    got = np.stack([cv2.remap(np.float32(many[..., j]), *flat, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for j in range(many.shape[-1])], -1)
    return got.reshape(*x.shape, -1) if field.ndim == 3 else got.reshape(x.shape)


def lines(far, ear):
    """Where the drawn ear hides something: places (n, 2), and for each the direction towards the ear's own side."""
    far = np.where(np.isinf(far), far[~np.isinf(far)].max() + 5, far)
    spots, behind = [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = np.nonzero((np.roll(far, (-dy, -dx), (0, 1)) - far > FOLD) & ear)
        spots.append(np.stack([x + dx / 2, y + dy / 2], 1))
        behind.append(np.tile([float(dx), float(dy)], (len(x), 1)))
    spots, behind = np.concatenate(spots), np.concatenate(behind)
    tree, out = cKDTree(spots), np.zeros_like(spots)
    for i, q in enumerate(spots):
        near = spots[tree.query_ball_point(q, 5)]
        if len(near) > 2:
            n = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][1]
            out[i] = -n * np.sign(n @ behind[tree.query_ball_point(q, 4)].mean(0) + 1e-9)
    return spots, out


def mirrored(picture, cam, p):
    """The same photo as a mirror shows it."""
    x, y, z = cam["at"]
    return picture[:, ::-1].copy(), {**cam, "yaw": -cam["yaw"], "roll": -cam.get("roll", 0.0), "at": [-x, y, z], "mid": [cam["size"][0] - 1 - cam["mid"][0], cam["mid"][1]]}, p * [-1, 1, 1]


def find(picture, cam, p, say=lambda *_: None, left=True, skin=None, nose=False):
    """picture: the photo (h, w, 3), 8 bit, blue first. left: the person's own left ear; the right one is looked at in a mirror. skin: (h, w) true where areas.py sees skin.
    Gives {box, move: (h, w, 2) where each pixel of the drawn box lies in the photo, lines: (n, 2) the ear's lines in the photo, fit: 0 (nothing alike) to 1, sure: whether to believe it,
    points, places, across, trust: points of the head's ear, where they are in the photo, which way is across their line, and how much of an edge the photo shows there}."""
    if not left:
        picture, cam, p = mirrored(picture, cam, p)
    shape, ear = heads.Shape(), region(left, nose)
    px = cam["zoom"] / np.median(clay.seen(cam, p[ear])[1])
    scale = SIZE / px                                                                             # everything happens at one size
    im = linear(picture)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC).clip(0, 1)
    high, wide = im.shape[:2]
    cam = {**cam, "zoom": cam["zoom"] * scale, "mid": [(m + 0.5) * scale - 0.5 for m in cam["mid"]], "size": [wide, high]}
    spots = clay.seen(cam, p[ear])[0]
    box = [*(spots.min(0) - 50).astype(int), *(spots.max(0) + 50).astype(int)]
    lamps = soft.light(im[..., 1], cam, p, shape)
    got, face, _, far = soft.reach(soft.crop(cam, box), p, shape)
    is_ear, on = np.zeros(len(p), bool), np.zeros(face.shape, bool)
    is_ear[ear] = True
    on[face >= 0] = is_ear[shape.faces[face[face >= 0]]].all(1)
    rim, near = lines(far, on)
    h, w = on.shape
    bare_wall, behind = torch.tensor(wall(im))[None, None], torch.tensor((face < 0).astype(np.float32))
    close = torch.tensor(cv2.dilate(on.astype(np.uint8), np.ones((31, 31))) > 0)                     # the ear and a centimetre round it
    inner = torch.tensor(cv2.erode(on.astype(np.uint8), np.ones((3, 3))) > 0)
    corner = torch.tensor(box[:2], dtype=torch.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    here = torch.tensor(np.stack([xs, ys], -1), dtype=torch.float32) + corner
    mid = here[inner].mean(0)
    bright = torch.tensor(im[..., 1])[None, None]
    red = torch.tensor(np.log((im[..., 2] + 0.01) / (im[..., 1] + 0.01)))[None, None]
    line, toward = torch.tensor(rim / [w - 1, h - 1] * 2 - 1, dtype=torch.float32)[None, None], torch.tensor(near, dtype=torch.float32)
    unit = lambda q: torch.stack([2 * q[..., 0] / (wide - 1) - 1, 2 * q[..., 1] / (high - 1) - 1], -1)

    def placed(a):
        a = a * LIMIT
        c, s = torch.cos(a[:, 2])[:, None, None], torch.sin(a[:, 2])[:, None, None]
        d = here - mid
        u, v = d[None, ..., 0] * torch.exp(a[:, 3])[:, None, None] + a[:, 5, None, None] * d[None, ..., 1], d[None, ..., 1] * torch.exp(a[:, 4])[:, None, None]
        return torch.stack([c * u - s * v, s * u + c * v], -1) + mid + a[:, None, None, :2]

    def unlike(q, blurred, wanted, steps, tint, plain):
        """Shade that does not fit, lines where the photo shows no edge, and wall where the ear should be or the other way round."""
        y = F.grid_sample(blurred.expand(len(q), -1, -1, -1), unit(q), align_corners=True)[:, 0][:, inner]
        y, b = y - y.mean(1, keepdim=True), wanted[0, 0][inner]
        b = b - b.mean()
        shade = 1 - (y @ b) / torch.sqrt((y ** 2).sum(1) * (b ** 2).sum() + 1e-12)
        places = F.grid_sample(q.permute(0, 3, 1, 2), line.expand(len(q), -1, -1, -1), align_corners=True)[:, :, 0].permute(0, 2, 1)
        across = lambda g: (F.grid_sample(g.expand(len(q), -1, -1, -1), unit(places)[:, None], align_corners=True)[:, :, 0].permute(0, 2, 1) * toward).sum(-1)
        a = across(steps) + 2 * across(tint).abs()
        there = F.grid_sample(plain.expand(len(q), -1, -1, -1), unit(q), align_corners=True)[:, 0][:, close]
        return shade + EDGE * (1 - (a / (a.abs() + FAINT)).mean(1)) + WALL * (there - behind[close]).abs().mean(1), shade

    tint = slopes(blur(red, 3.0))
    edges = lambda s: slopes(torch.log(blur(bright, s) + 0.01))
    steps = [torch.tensor(v, dtype=torch.float32) for v in (range(-40, 41, 8), range(-40, 41, 8), (-0.14, -0.07, 0, 0.07, 0.14), (-0.15, 0, 0.15), (-0.1, 0, 0.1), (0,))]
    tries = torch.cartesian_prod(*steps) / LIMIT
    def pull(drawn):
        """The drawn ear in one light, pulled over the photo: how badly it fits, how alike the shade is, how far it had to go, and where every pixel lies."""
        if native.ENABLED:
            def fields(sigma):
                width = max(1.0, sigma / 2)
                source = torch.cat([blur(bright, sigma), edges(width), tint, blur(bare_wall, width)], 1)
                return source[0].permute(1, 2, 0).numpy(), blur(drawn, sigma)[0, 0].numpy()
            cost, fit, a, grid = native.fit_region(
                here.numpy(), mid.numpy(), inner.numpy(), close.numpy(), behind.numpy(), rim, near,
                tries.numpy(), LIMIT.numpy(), fields, FAINT, EDGE, WALL)
            warp = F.interpolate(torch.from_numpy(grid), (h, w), mode="bicubic", align_corners=True)
            return cost, fit, a, (placed(torch.from_numpy(a[None])) + warp.permute(0, 2, 3, 1))[0].numpy()
        with torch.no_grad():
            there = (blur(bright, 6.0), blur(drawn, 6.0), edges(3.0), tint, blur(bare_wall, 3.0))
            cost = torch.cat([unlike(placed(a), *there)[0] for a in tries.split(64)]) + 0.03 * (tries ** 2).mean(1)
        a = tries[cost.argsort()[:12]].clone().requires_grad_(True)
        walk = torch.optim.Adam([a], 0.05)
        for s in (6.0, 3.0):
            there = (blur(bright, s), blur(drawn, s), edges(s / 2), tint, blur(bare_wall, s / 2))
            for _ in range(80):
                cost = unlike(placed(a), *there)[0] + 0.03 * (a ** 2).mean(1)
                walk.zero_grad(), cost.sum().backward(), walk.step()
        a = a[cost.argmin()][None].detach().requires_grad_(True)
        grid = torch.zeros(1, 2, 8, 8, requires_grad=True)
        walk = torch.optim.Adam([dict(params=[grid], lr=0.15), dict(params=[a], lr=0.01)])
        bent = lambda: placed(a) + F.interpolate(grid, (h, w), mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        for s, stiff in ((3.0, 0.004), (2.0, 0.003), (1.2, 0.002)):
            there = (blur(bright, s), blur(drawn, s), edges(max(1.0, s / 2)), tint, blur(bare_wall, max(1.0, s / 2)))
            for _ in range(150):
                cost, shade = unlike(bent(), *there)
                bend = sum(((g[..., 2:] - 2 * g[..., 1:-1] + g[..., :-2]) ** 2).mean() for g in (grid, grid.transpose(2, 3)))
                total = cost[0] + stiff * bend + 0.0003 * (grid ** 2).mean() + 0.03 * (a ** 2).mean()
                walk.zero_grad(), total.backward(), walk.step()
        return float(cost.detach()[0]), 1 - float(shade.detach()[0]), a.detach()[0].numpy(), bent().detach()[0].numpy()

    ends = [pull(torch.tensor(got @ lamp, dtype=torch.float32)[None, None]) for lamp in lamps]
    which = int(np.argmax([e[1] for e in ends]))                                                 # by the shade alone: a wrong light can still find edges to hold on to
    misfit, fit, limits, move = ends[which]
    for far_, s in ((9, 2.0), (5, 1.2)):
        move = slide(move, rim, near, edges(s)[0].numpy(), slopes(blur(red, s))[0].numpy(), far_)
    say(f"lit {('as the skin says', 'from all sides')[which]}; shade alike {' or '.join(f'{e[1]:.2f}' for e in ends)}, misfit {' or '.join(f'{e[0]:.2f}' for e in ends)}; moved by {np.abs(limits).max():.1f} usual differences at most{'' if misfit < UNSURE else '  UNSURE, look yourself'}")

    def back(q):
        """In the photo's own pixels."""
        q = (q + 0.5) / scale - 0.5
        return q if left else np.stack([picture.shape[1] - 1 - q[..., 0], q[..., 1]], -1)

    spots, z = clay.seen(cam, p[ear])
    spots = spots - box[:2]
    x, y = spots.round().astype(int).T
    ok = (np.abs(far[y, x] - z) < 0.1) & (cKDTree(rim).query(spots)[0] < 3)                           # points of the ear that the camera sees, on a line
    held = support(move, rim, near, edges(1.2)[0].numpy(), slopes(blur(red, 1.2))[0].numpy())
    if skin is not None and not nose:                                                                          # right outside the ear there may be wall or hair, but no more skin
        there = (rim - near * 3).round().astype(int).clip(0, [w - 1, h - 1])
        open_, here = np.isinf(far[there[:, 1], there[:, 0]]), at(move, rim)
        across = at(move, rim + near * 2) - here
        across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-9
        more = np.mean([at(skin.astype(np.float32), back(here - k * across)) for k in (4, 6, 8, 10)], 0) > 0.6
        wrong = open_ & more
        if wrong.any():
            held = np.where(cKDTree(rim[wrong]).query(rim)[0] < 0.6 * SIZE, 0, held)                 # and what hangs on that piece of the edge is wrong with it
    beside, which_ = cKDTree(rim).query(spots[ok], k=12)
    trust = (held[which_] * (beside < 8)).sum(1) / np.maximum((beside < 8).sum(1), 1)
    line = at(move, rim[which_[:, 0]] + near[which_[:, 0]] * 2) - at(move, rim[which_[:, 0]])
    line = line / (np.linalg.norm(line, axis=1, keepdims=True) + 1e-9) * [1 if left else -1, 1]
    return dict(box=box, scale=scale, move=back(move), lines=back(at(move, rim)), held=held, points=ear[ok], places=back(at(move, spots[ok])), across=line, trust=trust, sure=misfit < UNSURE, misfit=misfit, fit=fit, odd=float(np.abs(limits).max()), cam=cam)


def support(move, rim, near, steps, tint):
    """For every place on a line how much of an edge the photo shows there, 0 to 1, together with its neighbours. A line that runs through hair or plain skin has none."""
    here = at(move, rim)
    across = at(move, rim + near * 2) - here
    across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-9
    q = here[:, None] + np.arange(-1.5, 1.6, 0.5)[None, :, None] * across[:, None]
    a = ((at(np.moveaxis(steps, 0, -1), q) * across[:, None]).sum(-1) + 2 * np.abs((at(np.moveaxis(tint, 0, -1), q) * across[:, None]).sum(-1))).max(1)
    a = np.clip(a, 0, None) / (np.abs(a) + FAINT)
    return np.array([np.median(a[n]) for n in cKDTree(rim).query_ball_point(rim, 6)])


def slide(move, rim, near, steps, tint, reach):
    """Every place on a line looks across it for the nearest true edge, together with its neighbours, and the skin between follows smoothly."""
    here = at(move, rim)
    across = at(move, rim + near * 2) - here
    across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-9
    way = np.arange(-reach, reach + 0.01, 0.5)
    q = here[:, None] + way[None, :, None] * across[:, None]
    a = (at(np.moveaxis(steps, 0, -1), q) * across[:, None]).sum(-1) + 2 * np.abs((at(np.moveaxis(tint, 0, -1), q) * across[:, None]).sum(-1))
    cost = 0.25 * (way / reach) ** 2 - a / (np.abs(a) + FAINT)
    tree = cKDTree(rim)
    beside, shared = [tree.query_ball_point(z, 6) for z in rim], cost.copy()
    for _ in range(6):
        shared = cost + 0.8 * np.stack([shared[n].mean(0) for n in beside])
    best = shared.argmin(1)
    found = (best > 0) & (best < len(way) - 1) & (a[np.arange(len(a)), best] > 0.01)
    go = np.array([np.median(way[best][n]) for n in beside])
    h, w = move.shape[:2]
    still = np.stack(np.meshgrid(np.linspace(0, w - 1, 6), np.linspace(0, h - 1, 6)), -1).reshape(-1, 2)
    still = still[tree.query(still)[0] > 25]
    some = np.random.default_rng(0).permutation(np.flatnonzero(found))[:400]
    if len(some) < 20:
        return move
    field = RBFInterpolator(np.concatenate([rim[some], still]), np.concatenate([go[some, None] * across[some], np.zeros((len(still), 2))]), smoothing=20.0, neighbors=80)
    y, x = np.mgrid[0:h:6, 0:w:6]
    coarse = field(np.stack([x, y], -1).reshape(-1, 2).astype(float)).reshape(*y.shape, 2)
    ys, xs = np.mgrid[0:h, 0:w]
    return move + at(coarse, np.stack([xs, ys], -1) / 6)


def main(who, out=None):
    import check_photos
    from likeness.photos import areas
    from likeness.shape import rough
    app, home = check_photos.finder(), ROOT / f"characters/{who}/reference"
    ims = [cv2.imread(str(home / f"{name}.jpg")) for name in ("albedo_prop", "side_profile")]
    views = [dict(marks=f["marks"], yaw=f["yaw"], size=im.shape[1::-1]) for f, im in ((check_photos.face(app, im), im) for im in ims)]
    skins = [areas.read(im, v["marks"], front=not i)[0] == areas.SKIN for i, (im, v) in enumerate(zip(ims, views))]
    p, cams, _ = rough.solve(views)
    folder = pathlib.Path(out or ROOT / f"out/{who}/ears")
    folder.mkdir(parents=True, exist_ok=True)
    side = cams[1]["yaw"] > 0
    for name, im, cam, left, skin in (("front_left", ims[0], cams[0], True, skins[0]), ("front_right", ims[0], cams[0], False, skins[0]), ("side", ims[1], cams[1], side, skins[1])):
        got = find(im, cam, p, lambda words: print(who, name, words, flush=True), left, skin)
        np.save(folder / f"{name}.npy", got["lines"])
        k, b = 4, np.array([*got["lines"].min(0) - 30, *got["lines"].max(0) + 30]).astype(int)
        b[:2] = b[:2].clip(0)
        big = cv2.resize(im[b[1]:b[3], b[0]:b[2]], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        drawn = big.copy()
        for q, sure in zip(got["lines"], got["held"]):
            cv2.circle(drawn, tuple(int(round(v)) for v in (q - b[:2] + 0.5) * k), 1, (0, int(255 * min(1, 2 * sure)), int(255 * min(1, 2 - 2 * sure))), -1)              # green: an edge is there; red: none
        cv2.imwrite(str(folder / f"{name}.png"), np.hstack([big, drawn]))


if __name__ == "__main__":
    main(*sys.argv[1:])
