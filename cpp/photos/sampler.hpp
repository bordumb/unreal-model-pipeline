// Crop, align and resample model tensors on CPU or Metal.
#pragma once
#include "inference.hpp"
#include "core/images.hpp"
#ifdef LL_METAL
#import <Metal/Metal.h>
#endif
#include <algorithm>
#include <cmath>

namespace photo {
using Path = std::filesystem::path;
struct Image {
    skin::Bytes rgb;
    int w, h;
    explicit Image(const Path &path);
};
struct Panel {
    const Image &image;
    int left, w, h, px = 0, py = 0;
    explicit Panel(const Image &im, int view = -1);
};
struct Point {
    double x = 0, y = 0;
    Point operator+(Point q) const;
    Point operator-(Point q) const;
    Point operator*(double s) const;
    double norm() const;
};
// Inverse similarity transform, crop coordinates to source coordinates.
struct Warp {
    double a = 1, b = 0, tx = 0, ty = 0;
};
struct Sampler {
    const StageContext &ctx;
#ifdef LL_METAL
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
#endif
    explicit Sampler(const StageContext &ctx);
    struct Sheet {
        const Image &image;
#ifdef LL_METAL
        id<MTLBuffer> pixels = nil;
#endif
    };
    Sheet prepare(const Image &im) const;
    Float tensor(const Sheet &sheet, const Panel &view, int kind, int edge, int width, int height,
                 Warp m = {}) const;
};
} // namespace photo
