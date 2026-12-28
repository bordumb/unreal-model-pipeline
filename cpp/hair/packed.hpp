// Packed glTF XZY metres, six side triangles per section, against outward body XYZ centimetres.
#pragma once
#include <cstdint>

extern "C" int ll_packed_clearance(int vertex_count, const float *xyz, int face_count,
                                   const uint32_t *faces, int obstacle_count, const double *obstacles,
                                   int *rejected);
