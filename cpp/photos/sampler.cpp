// Crop, align and resample model tensors on CPU or Metal.
#include "sampler.hpp"

namespace photo {
#define PHOTO_SRC const
#define PHOTO_DST
#include "check_image.inc"
#undef PHOTO_SRC
#undef PHOTO_DST
Image::Image(const Path &path) {
    auto data = skin::read_data(path);
    auto src = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    require(src, "cannot read photo metadata");
    NSDictionary *meta = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
    CFRelease(src);
    w = [meta[(__bridge NSString *)kCGImagePropertyPixelWidth] intValue];
    h = [meta[(__bridge NSString *)kCGImagePropertyPixelHeight] intValue];
    if ([meta[(__bridge NSString *)kCGImagePropertyOrientation] intValue] >= 5)
        std::swap(w, h);
    require(w >= 3 && h >= 3 && w <= 32768 && h <= 32768, "invalid photo dimensions");
    rgb = skin::image(path, w, h);
}

Panel::Panel(const Image &im, int view)
    : image(im), left(view < 0 ? 0 : view * (im.w / 3)), w(view < 0 ? im.w : im.w / 3), h(im.h) {}

Point Point::operator+(Point q) const { return {x + q.x, y + q.y}; }

Point Point::operator-(Point q) const { return {x - q.x, y - q.y}; }

Point Point::operator*(double s) const { return {x * s, y * s}; }

double Point::norm() const { return std::hypot(x, y); }

Sampler::Sampler(const StageContext &ctx) : ctx(ctx) {
    require(ctx.device == 0 || ctx.device == 1, "unsupported check backend");
#ifdef LL_METAL
    if (ctx.device == 1) {
        auto t = Clock::now();
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        auto path = Path(ctx.library).parent_path() / "check.metallib";
        auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
        require(lib && queue, "cannot load check Metal library");
        pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"photo_tensor"]
                                                         error:&error];
        require(pipeline, "cannot compile photo tensor pipeline");
        tick(ctx, "metal.load", t);
    }
#endif
}

Sampler::Sheet Sampler::prepare(const Image &im) const {
    Sheet sheet{im};
#ifdef LL_METAL
    if (ctx.device == 1) {
        auto t = Clock::now();
        sheet.pixels = [device newBufferWithBytes:im.rgb.data()
                                           length:im.rgb.size()
                                          options:MTLResourceStorageModeShared];
        require(sheet.pixels, "photo upload allocation failed");
        // Shared storage is populated synchronously by the host. This
        // operation never creates or submits a Metal command buffer.
        ctx.record_device("check.metal.upload",
                          {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count(), 0,
                           int64_t(im.rgb.size()), 0},
                          DeviceWork::SharedBufferUpload);
    }
#endif
    return sheet;
}

Float Sampler::tensor(const Sheet &sheet, const Panel &view, int kind, int edge, int width, int height,
                      Warp m) const {
    auto t = Clock::now();
    std::vector<int> p(10 + 4 * edge);
    int header[] = {edge, sheet.image.w, view.left, view.w, view.h, kind, width, height};
    std::copy_n(header, 8, p.data());
    p[8 + 4 * edge] = view.px;
    p[9 + 4 * edge] = view.py;
    auto tap = [](int *dest, int i, int extent, int pad, int target) {
        float u = float((i + .5) * (extent + 2 * pad) / target - .5);
        int x = int(std::floor(u));
        dest[0] = x - pad;
        dest[1] = int(std::nearbyint((u - x) * 32768));
    };
    require(width > 0 && height > 0, "empty detection window");
    for (int i = 0; i < edge; i++) {
        auto x = p.data() + 8 + 2 * i, y = x + 2 * edge;
        if (kind == 0) {
            tap(x, i, view.w, view.px, width);
            tap(y, i, view.h, view.py, height);
        } else if (kind == 1) {
            // Landmark crops are axis-aligned. Match the reference's
            // fused FP32 affine coordinates before splitting fractions.
            auto affine = [&](int *dest, double shift) {
                float u = std::fma(float(m.a), float(i), float(shift));
                dest[0] = int(std::floor(u));
                dest[1] = int((u - dest[0]) * 16777216.f);
            };
            affine(x, m.tx);
            affine(y, m.ty);
        } else {
            x[0] = int(std::nearbyint(m.a * i * 32768));
            x[1] = int(std::nearbyint(m.b * i * 32768));
            y[0] = int(std::nearbyint((m.tx - m.b * i) * 32768));
            y[1] = int(std::nearbyint((m.ty + m.a * i) * 32768));
        }
    }
    Float out(3 * edge * edge);
#ifdef LL_METAL
    if (ctx.device == 1) {
        @autoreleasepool {
            size_t length = out.size() * sizeof(float), n = p.size() * sizeof(int);
            auto buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
            auto taps = [device newBufferWithBytes:p.data() length:n options:MTLResourceStorageModeShared];
            auto job = [queue commandBuffer];
            auto enc = [job computeCommandEncoder];
            require(buffer && taps && enc, "photo tensor allocation failed");
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:sheet.pixels offset:0 atIndex:0];
            [enc setBuffer:buffer offset:0 atIndex:1];
            [enc setBuffer:taps offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(edge * edge, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [job commit];
            [job waitUntilCompleted];
            require(job.status == MTLCommandBufferStatusCompleted, "photo tensor dispatch failed");
            std::memcpy(out.data(), buffer.contents, length);
            double first = job.GPUStartTime, last = job.GPUEndTime;
            auto measured =
                first > 0 && last > first && std::isfinite(last) ? int64_t((last - first) * 1e9) : 0;
            ctx.record_device("check.metal.tensor",
                              {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count(),
                               measured, int64_t(n), int64_t(length)},
                              DeviceWork::Command);
        }
        return out;
    }
#endif
    for (int i = 0; i < edge * edge; i++)
        photo_pixel(sheet.image.rgb.data(), out.data(), p.data(), i);
    tick(ctx, "cpu.tensor", t);
    return out;
}
} // namespace photo
