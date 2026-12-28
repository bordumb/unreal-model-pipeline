"""Per-fibre pigment and roughness. Select whole hairs before splitting the groom into meshes and poses."""
import numpy as np


def silver(roots, graying, ears, chance):
    """Choose the requested fraction without replacement. For temples, favour roots above and ahead of the ears."""
    n = len(roots)
    count = round(n * graying.ratio)
    if not count:
        return np.empty(0, int)
    if graying.distribution == "uniform":
        # Spread the white fibres through each side instead of letting them bunch up by chance.
        order = np.lexsort(roots.T)
        return order[((np.arange(count) + 0.5) * n / count).astype(int)]
    rank = chance.gumbel(size=n)
    if graying.distribution == "temples":
        distance = np.full(n, np.inf)
        for ear in ears:
            # In head space +Y is forward and +Z is up. Use ear height as a local scale.
            height = np.ptp(ear[:, 2])
            centre = ear.mean(0) + height * np.array([0., 0.45, 0.65])
            distance = np.minimum(distance, np.linalg.norm(roots - centre, axis=1) / height)
        rank -= 2 * distance ** 2
    return np.argpartition(rank, -count)[-count:]


def shade(bundles, traits, ears):
    """Add a roughness floor to individual fibres. The thick backing layers stay in shadow."""
    gray = traits.graying
    if not gray.ratio and traits.ellipticity <= 1.5:
        return bundles
    chance = np.random.default_rng(29)
    # Select across the groom at once. A knot behind the head must not get a quota of temple whites.
    roots = np.concatenate([points[:, 0] for points, _, _ in bundles])
    white = np.zeros(len(roots), bool)
    white[silver(roots, gray, ears, chance)] = True
    floor = 0.32 + 0.08 * (traits.ellipticity - 1.5) if traits.ellipticity > 1.5 else 0.0
    out, start = [], 0
    for points, width, colour in bundles:
        selected = white[start:start + len(points)]
        start += len(points)
        surface = np.column_stack((colour, np.full(len(points), floor)))
        surface[selected, :3] = chance.uniform(0.55, 0.8, (selected.sum(), 1))
        surface[selected, 3] = max(floor, gray.white_roughness)
        out.append((points, width, surface))
    return out
