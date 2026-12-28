// Each row of lights packs eye, camera rotation, zoom, pixel centre,
// normal offset, shadow bias, source vector, type, strength, output column.
FN ShadowReal project_component(READ ShadowReal *l, ShadowReal x, ShadowReal y, ShadowReal z, int j) {
    if (l[19] < 0)
        return x * l[j] + y * l[j + 1] + z * l[j + 2] - l[(j - 3) / 3];
    return (x - l[0]) * l[j] + (y - l[1]) * l[j + 1] + (z - l[2]) * l[j + 2];
}
FN void cast_shadow(int i, int faces, int width, READ ShadowReal *p, READ ShadowReal *tri,
                    READ ShadowReal *lights, WRITE ShadowReal *depth) {
    int light = i / faces;
    READ ShadowReal *l = lights + light * 22;
    ShadowReal u[3], v[3], iz[3];
    for (int k = 0; k < 3; k++) {
        int id = int(tri[(i % faces) * 3 + k]) * 3;
        ShadowReal x = p[id], y = p[id + 1], z = p[id + 2];
        ShadowReal d = project_component(l, x, y, z, 9);
        if (d <= 1)
            return;
        iz[k] = 1 / d;
        if (l[19] < 0)
            d = 1;
        u[k] = l[13] + l[12] * project_component(l, x, y, z, 3) / d;
        v[k] = l[13] + l[12] * project_component(l, x, y, z, 6) / d;
    }
    ShadowReal bx = u[1] - u[0], by = v[1] - v[0], cx = u[2] - u[0], cy = v[2] - v[0];
    ShadowReal area = bx * cy - by * cx;
    if (ABS(area) <= 1e-9f)
        return;
    int x0 = int(sat(FLOOR(MINIMUM(u[0], MINIMUM(u[1], u[2]))), 0, ShadowReal(width)));
    int x1 = int(sat(CEIL(MAXIMUM(u[0], MAXIMUM(u[1], u[2]))), -1, ShadowReal(width - 1)));
    int y0 = int(sat(FLOOR(MINIMUM(v[0], MINIMUM(v[1], v[2]))), 0, ShadowReal(width)));
    int y1 = int(sat(CEIL(MAXIMUM(v[0], MAXIMUM(v[1], v[2]))), -1, ShadowReal(width - 1)));
    for (int y = y0; y <= y1; y++)
        for (int x = x0; x <= x1; x++) {
            ShadowReal dx = ShadowReal(x) - u[0], dy = ShadowReal(y) - v[0];
            ShadowReal b = (dx * cy - dy * cx) / area, c = (bx * dy - by * dx) / area, a = 1 - b - c;
            if (a >= -1e-6f && b >= -1e-6f && c >= -1e-6f) {
                int index = (light * width + y) * width + x;
                ShadowReal value = a * iz[0] + b * iz[1] + c * iz[2];
                STORE_NEAR(depth, index, value);
            }
        }
}
FN void gather_light(int i, int width, int count, int cols, READ ShadowReal *pos, READ ShadowReal *lights,
                     READ ShadowReal *depth, WRITE ShadowReal *out) {
    READ ShadowReal *p = pos + i * 6;
    ShadowReal sums[16] = {};
    for (int k = 0; k < count; k++) {
        READ ShadowReal *l = lights + k * 22;
        ShadowReal x = l[16], y = l[17], z = l[18], w = l[20];
        if (l[19] > 0) {
            x = l[0] - p[0];
            y = l[1] - p[1];
            z = l[2] - p[2];
            ShadowReal dist = x * x + y * y + z * z;
            if (dist < 1e-10f)
                continue;
            ShadowReal inv = 1 / SQRT(dist);
            x *= inv;
            y *= inv;
            z *= inv;
            w *= sat(-(x * l[16] + y * l[17] + z * l[18]), 0, 1) * 10000 / dist;
        }
        ShadowReal dot = x * p[3] + y * p[4] + z * p[5];
        if (dot <= 0)
            continue;
        x = p[0] + p[3] * l[14];
        y = p[1] + p[4] * l[14];
        z = p[2] + p[5] * l[14];
        ShadowReal d = project_component(l, x, y, z, 9);
        // Orthographic sky probes have no physical near plane. The
        // blocker pass clips triangles there, leaving the receiver lit.
        if (l[19] >= 0 && d <= 1)
            continue;
        ShadowReal divisor = l[19] < 0 ? 1 : d;
        int u = int(sat(NEAREST(l[13] + l[12] * project_component(l, x, y, z, 3) / divisor), 0,
                        ShadowReal(width - 1)));
        int v = int(sat(NEAREST(l[13] + l[12] * project_component(l, x, y, z, 6) / divisor), 0,
                        ShadowReal(width - 1)));
        ShadowReal iz = depth[(k * width + v) * width + u];
        if ((d - l[15]) * iz >= 1)
            continue;
        ShadowReal energy = w * dot;
        if (l[19] < 0) {
            ShadowReal dx = l[16], dy = l[17], dz = l[18];
            sums[0] += energy;
            sums[1] += energy * dx;
            sums[2] += energy * dy;
            sums[3] += energy * dz;
            sums[4] += energy * dx * dy;
            sums[5] += energy * dy * dz;
            sums[6] += energy * (3 * dz * dz - 1);
            sums[7] += energy * dx * dz;
            sums[8] += energy * (dx * dx - dy * dy);
        } else
            sums[int(l[21])] += energy;
    }
    for (int j = 0; j < cols; j++)
        out[i * cols + j] = sums[j];
}
