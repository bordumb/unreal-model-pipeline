// Measure exposure, colour and pupil brightness on CPU or Metal.
#pragma once
#include "core/transfer.hpp"
#include "core/stand.hpp"
#import <Accelerate/Accelerate.h>
#ifdef LL_METAL
#import <Metal/Metal.h>
#endif
#include <numeric>

namespace feedback {
using V = skin::RGB;
using B = skin::Bytes;
using I = skin::Indices;
using D = skin::Doubles;
using F = skin::Floats;
using Q = std::array<float, 4>;
using Pixels = std::vector<Q>;
using skin::each;
using skin::Path;
using skin::percentile;
void record(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing time = {});
using srgb::linear;
F kernel(double sigma);
int mirror(int i, int n);
Pixels blur(const Pixels &src, int w, int h, double sigma);
struct Exposure {
    V usual;
    std::array<double, 2> spread;
};

struct Engine {
    const StageContext &ctx;
#ifdef LL_METAL
    using Buffer = id<MTLBuffer>;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *states;
#endif
    explicit Engine(const StageContext &ctx);
#ifdef LL_METAL
    struct Batch {
        Engine &owner;
        Timing timing{};
        id<MTLCommandBuffer> cmd;
        id<MTLComputeCommandEncoder> enc;
        explicit Batch(Engine &owner);
        Buffer buffer(size_t bytes, bool host = false);
        template <class T> Buffer upload(const std::vector<T> &data);
        template <class T> void bind(const T *p, size_t n, int k);
        void run(NSString *name, int count, std::initializer_list<Buffer> args);
        void gaussian(Buffer src, Buffer tmp, Buffer dst, int w, int h, double sigma, bool ordered = false);
        void select(Buffer src, Buffer dst, int n, std::initializer_list<double> fractions);
        Timing finish(size_t bytes);
    };
#endif
    B wall(const B &photo, const B &area, int w, int h);
    Pixels smoothed(const B &image, int w, int h);
    Exposure exposure(const Pixels &photo, const Pixels &render, const I &bare);
    V region(const B &image, const I &ids);
    double pupil(const B &image, int w, int h, const I &xy);
};
} // namespace feedback
