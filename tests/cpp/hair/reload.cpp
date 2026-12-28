// Test-only adapter for rechecking stored GLBs against independently assembled body-space triangles.
#include "hair/packed_clearance.hpp"
#include <cstdio>

using namespace hair::packed;
extern "C" int reload_hair(int faces, const double *xyz_cm, const int8_t *orientation, const uint8_t *scalp,
                           int vertices, const float *positions, int count, const uint32_t *indices,
                           int hairs, const uint32_t *starts, uint8_t *flags) {
    try {
        if (faces <= 0 || vertices <= 0 || count <= 0 || hairs <= 0 || !xyz_cm || !orientation || !scalp ||
            !positions || !indices || !starts || !flags)
            return -1;
        std::vector<Triangle> obstacles;
        obstacles.reserve(faces);
        for (int j = 0; j < faces; j++, xyz_cm += 9) {
            if (scalp[j] > 1)
                return -2;
            auto point = [&](int i) { return Point{xyz_cm[i], xyz_cm[i + 1], xyz_cm[i + 2]}; };
            obstacles.push_back({point(0), point(3), point(6), scalp[j] ? Surface::Scalp : Surface::Obstacle,
                                 orientation[j]});
        }
        auto result = Verifier(obstacles).inspect({positions, size_t(vertices) * 3}, {indices, size_t(count)},
                                                  {starts, size_t(hairs) + 1});
        if (result.flags.size() != size_t(hairs))
            return -3;
        std::copy(result.flags.begin(), result.flags.end(), flags);
        return int(result.rejected);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return -4;
    }
}
