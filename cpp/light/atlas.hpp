// Fuse skin texture layers with a Metal image pyramid.
#pragma once
#include "layout.hpp"

#ifdef LL_METAL
namespace skin {
class MetalAtlas {
    using Buffer = id<MTLBuffer>;
    struct Args {
        int size = Size, scale = 1, radius = 0, axis = 0;
        int view = 0, first = 0, last = 0, reserved = 0;
        std::array<float, 4> usual{};
    };
    static_assert(sizeof(Args) == 48);
    static constexpr int N = Size * Size;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *states = [NSMutableDictionary dictionary];
    id<MTLCommandBuffer> commands;
    id<MTLComputeCommandEncoder> encoder;
    const StageContext &ctx;
    double density;
    Timing timing{};
    int64_t photo_bytes = 0;
    Buffer mask, trust, winner, scratch, intermediate, filtered, denom, mixed, broad, output;
    Buffer current[3], known[3], image, sampled;
    struct UV {
        Buffer donors, hits;
    };
    UV maps[2][2];
    UV &mapping(const Layout &layout);
    Buffer allocate(size_t bytes, bool shared = false);
    Buffer upload(const void *data, size_t bytes);
    void begin();
    void dispatch(NSString *name, int count, const Args &args, std::initializer_list<Buffer> buffers,
                  const Floats &weights = {});
    void finish();
    Args blur(Buffer source, double cm, bool coverage = false);
    void carry(int views, const std::array<float, 4> *usual, bool final);
    void pack(Part &part, int views, std::array<float, 4> *usual);

  public:
    explicit MetalAtlas(const StageContext &context);
    void bind(const Photo &photo);
    // A borrowed shared-memory view valid until the next sample() call.
    const float *sample(const Photo &photo, const Floats &xy);
    void soft(const Layout &layout, const Floats &src, const Floats &kernel, int scale, Floats &out);
    Bytes render(Part &part, int views, double level, std::array<float, 3> &usual, Floats *correction);
};
} // namespace skin
#endif
