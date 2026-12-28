// Inspect exact packed strand geometry against all required poses.
#pragma once
#include "distribution.hpp"
namespace hair {
void inspect_pieces(const StageContext &, const Path &, const Bundles &, int vertices, int elements,
                    const float *xyz, const float *normal, const float *uv, const float *color,
                    const uint32_t *indices, const Checks &checks);
}
