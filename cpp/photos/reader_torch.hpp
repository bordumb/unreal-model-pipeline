// Pass region views to the C++ FP32 fit without exposing Torch types.
#pragma once

#include <filesystem>
namespace reader {
void load_fit(const std::filesystem::path &build);
// Non-owning, row-major views. All arrays remain valid until refinement completes.
struct RegionInput {
    int width, height, cols, rows, lines;
    float x, y;
    const float *bright, *red, *wall, *target;
    const unsigned char *inner, *close;
    const float *behind, *rim, *direction, *candidates;
};
struct RegionFit {
    double cost, shade;
};
RegionFit refine_aten(const RegionInput &in, float *move);
} // namespace reader
