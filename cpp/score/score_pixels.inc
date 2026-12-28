// Measure the same pixel errors on CPU and Metal.
// Branches and sums match on CPU and Metal. The median of 49 samples
// exceeds a bound iff at least 25 samples exceed it in the same direction.
inline int score_reflect(int i, int length) {
    if (i < 0)
        return -i - 1;
    return i < length ? i : 2 * length - 1 - i;
}
inline unsigned score_pixel(SCORE_READ unsigned char *photo, SCORE_READ unsigned char *render,
                            SCORE_READ unsigned char *near_mask, int w, int h, SCORE_CONST int *wall_twice,
                            int index) {
    unsigned sum = 0, largest = 0;
    bool touches = true, contrast = false;
    for (int c = 0; c < 3; c++) {
        int p = photo[3 * index + c], r = render[3 * index + c], delta = p > r ? p - r : r - p;
        sum += delta;
        if (unsigned(delta) > largest)
            largest = unsigned(delta);
        int dp = 2 * p - wall_twice[c], dr = 2 * r - wall_twice[c];
        touches = touches && dr > -24 && dr < 24;
        contrast = contrast || dp > 50 || dp < -50;
    }
    unsigned result = sum | (largest << 10);
    if (!near_mask[index])
        return result;
    int x = index % w, y = index / w;
    for (int c = 0; c < 3; c++) {
        int above = 0, below = 0;
        for (int j = -3; j <= 3; j++) {
            int row = score_reflect(y + j, h) * w;
            for (int i = -3; i <= 3; i++) {
                int v = 2 * photo[(row + score_reflect(x + i, w)) * 3 + c] - wall_twice[c];
                above += v > 80;
                below += v < -80;
            }
        }
        if (above >= 25 || below >= 25)
            return result | (1u << 18) | ((touches && contrast) ? 1u << 19 : 0);
    }
    return result;
}
