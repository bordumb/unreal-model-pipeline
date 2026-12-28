// Measure exposure, colour and pupil brightness on CPU or Metal.
#include "feedback.hpp"

namespace feedback {
void record(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing time) {
    time.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    ctx.record(name, time);
}

F kernel(double sigma) {
    int radius = int(std::nearbyint(8 * sigma + 1)) / 2;
    double sum = 1;
    for (int i = 1; i <= radius; i++)
        sum += 2 * std::exp(-.5 * i * i / (sigma * sigma));
    F weights(radius + 1);
    for (int i = 0; i <= radius; i++)
        weights[i] = float(std::exp(-.5 * i * i / (sigma * sigma)) / sum);
    return weights;
}

int mirror(int i, int n) {
    int x = std::abs(i) % (2 * n - 2);
    return x >= n ? 2 * n - 2 - x : x;
}

Pixels blur(const Pixels &src, int w, int h, double sigma) {
    auto k = kernel(sigma);
    int r = int(k.size() - 1);
    F filter(2 * r + 1);
    for (int j = -r; j <= r; j++)
        filter[j + r] = k[std::abs(j)];
    Pixels a(w * h), b(w * h);
    auto pass = [&](const Pixels &im, Pixels &dst, int width, int height) {
        auto run = [&](int batch) {
            F line(width + 2 * r), smoothed(width);
            for (int row = 16 * batch; row < std::min(height, 16 * (batch + 1)); row++)
                for (int c = 0; c < 4; c++) {
                    for (int x = -r; x < width + r; x++)
                        line[x + r] = im[row * width + mirror(x, width)][c];
                    vDSP_conv(line.data(), 1, filter.data(), 1, smoothed.data(), 1, width, filter.size());
                    for (int x = 0; x < width; x++)
                        dst[x * height + row][c] = smoothed[x];
                }
        };
        dispatch_apply_f((height + 15) / 16, DISPATCH_APPLY_AUTO, &run,
                         [](void *p, size_t i) { (*static_cast<decltype(run) *>(p))(int(i)); });
    };
    pass(src, a, w, h);
    pass(a, b, h, w);
    return b;
}

Engine::Engine(const StageContext &ctx) : ctx(ctx) {
    if (!ctx.device)
        return;
#ifdef LL_METAL
    auto start = Clock::now();
    require(ctx.device == 1, "feedback supports CPU or Metal");
    device = MTLCreateSystemDefaultDevice();
    queue = [device newCommandQueue];
    auto path = Path(ctx.library).parent_path() / "feedback.metallib";
    library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:nullptr];
    require(library && queue, "missing Metal feedback library");
    states = [NSMutableDictionary dictionary];
    record(ctx, "feedback.metal.load", start);
#else
    throw std::runtime_error("feedback Metal backend not built");
#endif
}

#ifdef LL_METAL
Engine::Batch::Batch(Engine &owner) : owner(owner) {
    cmd = [owner.queue commandBuffer];
    enc = [cmd computeCommandEncoder];
    require(enc, "feedback command encoder unavailable");
}

Engine::Buffer Engine::Batch::buffer(size_t bytes, bool host) {
    auto b = [owner.device
        newBufferWithLength:bytes
                    options:host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    require(b, "feedback Metal buffer allocation failed");
    return b;
}

template <class T> Engine::Buffer Engine::Batch::upload(const std::vector<T> &data) {
    size_t bytes = data.size() * sizeof(T);
    auto b = buffer(bytes, true);
    memcpy(b.contents, data.data(), bytes);
    timing.upload_bytes += bytes;
    return b;
}

template <class T> void Engine::Batch::bind(const T *p, size_t n, int k) {
    require(n * sizeof(T) <= 4096, "feedback Metal constants too large");
    [enc setBytes:p length:n * sizeof(T) atIndex:k];
    timing.upload_bytes += n * sizeof(T);
}

// The gloss stage submits camera bytes and masks from a separate translation unit.
template Engine::Buffer Engine::Batch::upload(const B &);
template Engine::Buffer Engine::Batch::upload(const I &);
template Engine::Buffer Engine::Batch::upload(const Pixels &);
template void Engine::Batch::bind(const float *, size_t, int);
template void Engine::Batch::bind(const int *, size_t, int);

void Engine::Batch::run(NSString *name, int count, std::initializer_list<Buffer> args) {
    auto state = owner.states[name];
    if (!state) {
        auto fn = [owner.library newFunctionWithName:name];
        require(fn, "missing feedback kernel");
        state = [owner.device newComputePipelineStateWithFunction:fn error:nullptr];
        require(state && state.maxTotalThreadsPerThreadgroup >= 256, "failed to create feedback pipeline");
        owner.states[name] = state;
    }
    [enc setComputePipelineState:state];
    int k = 0;
    for (auto buf : args)
        [enc setBuffer:buf offset:0 atIndex:k++];
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Engine::Batch::gaussian(Buffer src, Buffer tmp, Buffer dst, int w, int h, double sigma, bool ordered) {
    auto weights = kernel(sigma);
    // Stride 0 requests a sequential horizontal pass. Match the OpenCV
    // row rounding before quantizing masks used as inputs to the next turn.
    int args[] = {w, h, ordered ? 0 : 1, int(weights.size()) - 1};
    bind(weights.data(), weights.size(), 2);
    bind(args, 4, 3);
    bool tile = ordered || sigma >= 12;
    require(args[3] <= 800, "unsupported Gaussian radius");
    run(tile ? @"fb_tiled" : @"fb_blur", tile ? ((w + 255) / 256) * 256 * h : w * h, {src, tmp});
    args[2] = w;
    bind(args, 4, 3);
    run(tile ? @"fb_tiled" : @"fb_blur", tile ? ((h + 255) / 256) * 256 * w : w * h, {tmp, dst});
}

void Engine::Batch::select(Buffer src, Buffer dst, int n, std::initializer_list<double> fractions) {
    I args{n};
    for (double f : fractions) {
        double k = (n - 1) * f;
        args.push_back(int(k));
        args.push_back(int(std::ceil(k)));
    }
    bind(args.data(), args.size(), 2);
    run(@"fb_select", int(args.size() - 1) * 256, {src, dst});
}

Timing Engine::Batch::finish(size_t bytes) {
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status == MTLCommandBufferStatusCompleted, "Metal feedback dispatch failed");
    timing.gpu_ns = int64_t((cmd.GPUEndTime - cmd.GPUStartTime) * 1.e9);
    timing.download_bytes += bytes;
    return timing;
}
#endif

B Engine::wall(const B &photo, const B &area, int w, int h) {
    auto start = Clock::now();
    Timing timing{};
    int n = w * h;
    V mean{};
    B mask(n);
    for (int i = 0; i < n; i++)
        mask[i] = area[i] == 0;
    mask = skin::erode(mask, w, h, 7);
    Pixels source(n);
    int count = 0;
    for (int i = 0; i < n; i++)
        if (mask[i]) {
            for (int j = 0; j < 3; j++) {
                source[i][j] = photo[3 * i + j];
                mean[j] += source[i][j];
            }
            source[i][3] = 1;
            count++;
        }
    require(count, "no visible wall for studio");
    for (auto &x : mean)
        x /= count;
    constexpr int widths[] = {5, 12, 30, 80, 200};
    Pixels out(n, Q{0, 0, 0, 1});
#ifdef LL_METAL
    if (ctx.device) {
        Batch b(*this);
        size_t size = n * sizeof(Q);
        auto input = b.upload(source), temp = b.buffer(size), dst = b.buffer(size),
             result = b.buffer(size, true);
        int first = 1;
        for (int sigma : widths) {
            b.gaussian(input, temp, dst, w, h, sigma);
            b.bind(&first, 1, 2);
            b.run(@"fb_wall", n, {dst, result});
            first = 0;
        }
        timing = b.finish(size);
        memcpy(out.data(), result.contents, size);
    } else
#endif
    {
        for (int sigma : widths) {
            auto blurred = blur(source, w, h, sigma);
            each(n, [&](int k) {
                auto &v = out[k];
                auto &a = blurred[k];
                float take = v[3] * std::clamp(a[3] / .3f, 0.f, 1.f);
                for (int j = 0; j < 3; j++)
                    v[j] += take * a[j] / std::max(1.e-6f, a[3]);
                v[3] -= take;
            });
        }
    }
    record(ctx, "studio.wall.blur", start, timing);
    start = Clock::now();
    // PCG64 state at the start of the fixed seed-5 wall dither.
    using U = unsigned __int128;
    auto join = [](uint64_t a, uint64_t b) { return U(a) << 64 | b; };
    U state = join(0xe500c1d129ce9183, 0xd973b921e554efee);
    B image(3 * n);
    for (int i = 0; i < n; i++)
        for (int j = 2; j >= 0; j--) {
            state = state * join(0x2360ed051fc65da4, 0x4385df649fccf645) +
                    join(0xaf6f7b8c936ab4a4, 0x4f020b7b2d10234d);
            auto bits = std::rotr(uint64_t(state >> 64) ^ uint64_t(state), int(state >> 122));
            double noise = (bits >> 11) * 0x1.0p-53;
            image[3 * i + j] = static_cast<unsigned char>(
                std::nearbyint(std::clamp(out[i][j] + out[i][3] * mean[j] + noise - .5, 0., 255.)));
        }
    record(ctx, "studio.wall.dither", start);
    return image;
}

Pixels Engine::smoothed(const B &image, int w, int h) {
    auto start = Clock::now();
    Timing timing{};
    int n = w * h;
    Pixels rgb(n);
    each(n, [&](int i) {
        for (int j = 0; j < 3; j++)
            rgb[i][j] = float(linear(image[3 * i + j]));
    });
#ifdef LL_METAL
    if (ctx.device) {
        Batch b(*this);
        size_t size = n * sizeof(Q);
        auto src = b.upload(rgb), tmp = b.buffer(size), out = b.buffer(size, true);
        b.gaussian(src, tmp, out, w, h, 2);
        timing = b.finish(size);
        memcpy(rgb.data(), out.contents, size);
    } else
#endif
        rgb = blur(rgb, w, h, 2);
    record(ctx, "studio.exposure.blur", start, timing);
    return rgb;
}

Exposure Engine::exposure(const Pixels &photo, const Pixels &render, const I &bare) {
    auto start = Clock::now();
    int n = int(bare.size());
    require(n > 0, "no visible bare skin in studio");
    Exposure out{};
    Timing timing{};
#ifdef LL_METAL
    if (ctx.device) {
        Batch b(*this);
        auto p = b.upload(photo), r = b.upload(render), ids = b.upload(bare);
        auto ratio = b.buffer(n * sizeof(Q)), spread = b.buffer(n * sizeof(Q));
        auto med = b.buffer(24, true), percent = b.buffer(16, true);
        b.run(@"fb_ratio", n, {p, r, ids, ratio});
        b.select(ratio, med, n, {.5, .5, .5});
        b.run(@"fb_spread", n, {ratio, med, spread});
        b.select(spread, percent, n, {.5, .9});
        timing = b.finish(40);
        auto a = static_cast<float *>(med.contents), d = static_cast<float *>(percent.contents);
        for (int j = 0; j < 3; j++)
            out.usual[j] = (a[2 * j] + a[2 * j + 1]) * .5f;
        for (int j = 0; j < 2; j++) {
            double q = (n - 1) * (j ? .9 : .5);
            out.spread[j] = d[2 * j] + (q - int(q)) * (d[2 * j + 1] - d[2 * j]);
        }
    } else
#endif
    {
        Pixels ratio(n);
        for (int j = 0; j < 3; j++) {
            F a(n);
            for (int i = 0; i < n; i++)
                a[i] = ratio[i][j] = photo[bare[i]][j] / std::max(render[bare[i]][j], .001f);
            out.usual[j] = float(percentile(a));
        }
        F delta(n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 3; j++)
                delta[i] += std::abs(ratio[i][j] / std::max(float(out.usual[j]), 1.e-20f) - 1.f);
        for (auto &v : delta)
            v /= 3;
        out.spread = {percentile(delta, .5), percentile(delta, .9)};
    }
    for (auto v : out.usual)
        require(std::isfinite(v) && v > 0, "invalid exposure");
    record(ctx, "studio.exposure.ratio_percentiles", start, timing);
    return out;
}

V Engine::region(const B &image, const I &ids) {
    auto start = Clock::now();
    int n = int(ids.size());
    V out{};
    Timing timing{};
    require(n >= 40, "too few samples for eye feedback");
#ifdef LL_METAL
    if (ctx.device) {
        Pixels rgb(n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 3; j++)
                rgb[i][j] = image[3 * ids[i] + j];
        Batch b(*this);
        auto p = b.upload(rgb), result = b.buffer(24, true);
        b.select(p, result, n, {.5, .5, .5});
        timing = b.finish(24);
        auto a = static_cast<float *>(result.contents);
        for (int j = 0; j < 3; j++)
            out[j] = (linear(a[2 * j]) + linear(a[2 * j + 1])) * .5;
    } else
#endif
    {
        for (int j = 0; j < 3; j++) {
            D values(n);
            for (int i = 0; i < n; i++)
                values[i] = linear(image[3 * ids[i] + j]);
            out[j] = percentile(values);
        }
    }
    record(ctx, "eyes.median", start, timing);
    return out;
}

double Engine::pupil(const B &image, int w, int h, const I &xy) {
    auto start = Clock::now();
    Timing timing{};
    Pixels grey(w * h);
    each(w * h, [&](int i) {
        grey[i][0] = float((linear(image[i * 3]) + linear(image[i * 3 + 1]) + linear(image[i * 3 + 2])) / 3.);
    });
    F rays(66);
#ifdef LL_METAL
    if (ctx.device) {
        Batch b(*this);
        size_t bytes = grey.size() * sizeof(Q);
        auto src = b.upload(grey), tmp = b.buffer(bytes), smooth = b.buffer(bytes), coords = b.upload(xy),
             out = b.buffer(66 * 4, true);
        b.gaussian(src, tmp, smooth, w, h, .7);
        int size[] = {w, h};
        b.bind(size, 2, 3);
        b.run(@"fb_pupil", 66, {smooth, coords, out});
        timing = b.finish(66 * 4);
        memcpy(rays.data(), out.contents, 66 * 4);
    } else
#endif
    {
        auto smooth = blur(grey, w, h, .7);
        for (int j = 0; j < 66; j++) {
            F row(23);
            for (int k = 0; k < 23; k++) {
                int x = xy[2 * (23 * j + k)], y = xy[2 * (23 * j + k) + 1];
                int u = x / 32, v = y / 32, a = v * w + u;
                if (x < 0 || y < 0 || u + 1 >= w || v + 1 >= h)
                    continue;
                float f = (x % 32) / 32.f, g = (y % 32) / 32.f;
                row[k] = smooth[a][0] * ((1 - f) * (1 - g)) + smooth[a + 1][0] * (f * (1 - g)) +
                         smooth[a + w][0] * ((1 - f) * g) + smooth[a + w + 1][0] * (f * g);
            }
            rays[j] = float(percentile(row));
        }
    }
    double out = 0;
    for (int j : {0, 33}) {
        float low = *std::min_element(rays.begin() + j, rays.begin() + j + 16);
        F outer(rays.begin() + j + 24, rays.begin() + j + 33);
        float threshold = (low + float(percentile(outer))) * .5f;
        double radius = .05;
        for (int k = 0; k < 24; k++)
            if (rays[j + k] < threshold)
                radius = k * .025;
        out += radius * .5;
    }
    record(ctx, "eyes.pupil", start, timing);
    return out;
}
} // namespace feedback
