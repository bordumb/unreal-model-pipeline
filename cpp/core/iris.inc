// One work item per direction on a trial circle. Invisible sectors use
// a negative sentinel outside the range of normalised brightness steps.
FN float iris_sample(READ float *image, int w, int h, float x, float y) {
    if (!(x >= 0 && y >= 0 && x < w - 1 && y < h - 1))
        return 0;
    int i = int(x), j = int(y), k = j * w + i;
    float dx = x - i, dy = y - j;
    return (1 - dy) * ((1 - dx) * image[k] + dx * image[k + 1]) +
           dy * ((1 - dx) * image[k + w] + dx * image[k + w + 1]);
}
FN float iris_edge(READ float *grey, READ float *mask, int w, int h, float x, float y, float radius,
                   float wide, float dx, float dy) {
    if (iris_sample(mask, w, h, x + dx * radius, y + dy * radius) <= .5f)
        return -2;
    return iris_sample(grey, w, h, x + dx * (radius + wide), y + dy * (radius + wide)) -
           iris_sample(grey, w, h, x + dx * (radius - wide), y + dy * (radius - wide));
}
