// A common preflight for generated lashes and other packed strand primitives.
#include "core/core.h"
#include "packed.hpp"
#include "packed_clearance.hpp"

extern "C" int ll_packed_clearance(int vertex_count, const float *xyz, int face_count,
                                   const uint32_t *faces, int obstacle_count, const double *obstacles,
                                   int *rejected) {
    return checked([&] {
        using namespace hair::packed;
        require(vertex_count > 0 && vertex_count % 3 == 0 && face_count > 0 && face_count % 6 == 0 &&
                    obstacle_count > 0 && xyz && faces && obstacles && rejected,
                "bad packed strand buffers");
        std::vector<Triangle> barriers;
        barriers.reserve(obstacle_count);
        for (int i = 0; i < obstacle_count; ++i, obstacles += 9) {
            auto point = [&](int j) { return Point{obstacles[j], obstacles[j + 1], obstacles[j + 2]}; };
            barriers.push_back({point(0), point(3), point(6)});
        }
        // Each strip connects ring j to ring j+1. A gap in the index stream begins a new strand.
        std::vector<uint32_t> starts{0};
        uint32_t next = 0;
        for (size_t i = 0; i < size_t(face_count) * 3; i += 18) {
            auto ring = faces[i + 2] / 3;
            if (ring != next)
                starts.push_back(ring);
            next = ring + 1;
        }
        starts.push_back(uint32_t(vertex_count / 3));
        auto report = Verifier(barriers).inspect({xyz, size_t(vertex_count) * 3}, {faces, size_t(face_count) * 3}, starts);
        *rejected = int(report.rejected);
    });
}
