// Fuse skin texture layers with a Metal image pyramid.
#include "atlas.hpp"
#include "core/transfer.hpp"

namespace skin {
#ifdef LL_METAL
MetalAtlas::Buffer MetalAtlas::allocate(size_t bytes, bool shared) {
    auto buffer =
        [device newBufferWithLength:bytes
                            options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    require(buffer, "skin Metal allocation failed");
    return buffer;
}

MetalAtlas::Buffer MetalAtlas::upload(const void *data, size_t bytes) {
    auto buf = allocate(bytes, true);
    memcpy(buf.contents, data, bytes);
    timing.upload_bytes += bytes;
    return buf;
}

void MetalAtlas::begin() {
    commands = [queue commandBuffer];
    encoder = [commands computeCommandEncoder];
    require(encoder, "skin Metal command failed");
}

void MetalAtlas::dispatch(NSString *name, int count, const Args &args, std::initializer_list<Buffer> buffers,
                          const Floats &weights) {
    auto pipeline = states[name];
    if (!pipeline) {
        NSError *error = nil;
        auto fn = [library newFunctionWithName:name];
        require(fn, "missing skin Metal kernel");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        states[name] = pipeline;
    }
    [encoder setComputePipelineState:pipeline];
    int index = 0;
    for (auto buf : buffers)
        [encoder setBuffer:buf offset:0 atIndex:index++];
    if (!weights.empty()) {
        [encoder setBytes:weights.data() length:weights.size() * 4 atIndex:8];
        timing.upload_bytes += weights.size() * 4;
    }
    [encoder setBytes:&args length:sizeof(args) atIndex:9];
    timing.upload_bytes += sizeof(args);
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup),
                                          1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void MetalAtlas::finish() {
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(commands.error.localizedDescription.UTF8String ?: "skin Metal job failed");
    timing.gpu_ns += int64_t((commands.GPUEndTime - commands.GPUStartTime) * 1e9);
}

// A workspace belongs to one skin stage and one mesh. Cache the four
// immutable UV maps for all views, including the final seam extension.
MetalAtlas::UV &MetalAtlas::mapping(const Layout &layout) {
    auto &uv = maps[layout.part == Head][layout.size == Size];
    auto start = Clock::now();
    bool found = uv.hits != nil;
    if (!found) {
        uv.donors = upload(layout.donor.data(), layout.donor.size() * sizeof(int));
        uv.hits = upload(layout.hits.data(), layout.hits.size() * sizeof(int));
    }
    if (ctx.record_cache) {
        auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        ctx.record_cache("skin.uv.lookup", {elapsed, 0, 0, 0}, found, !found);
    }
    return uv;
}

void MetalAtlas::bind(const Photo &photo) {
    auto start = Clock::now();
    timing = {};
    image = upload(photo.packed.data(), photo.packed.size() * sizeof(float));
    // Host writes have no GPU timestamps. Account their bytes with the
    // first command consuming them, and retain the CPU preparation span.
    photo_bytes = timing.upload_bytes;
    record(ctx, "sample.photo", start);
}

const float *MetalAtlas::sample(const Photo &photo, const Floats &xy) {
    auto start = Clock::now();
    timing = {};
    size_t bytes = xy.size() / 2 * Photo::channels * sizeof(float);
    require(image && xy.size() % 2 == 0 && xy.size() <= 2 * N, "bad skin query");
    if (sampled.length < bytes)
        sampled = allocate(bytes, true);
    memcpy(output.contents, xy.data(), xy.size() * sizeof(float));
    timing.upload_bytes += xy.size() * sizeof(float) + photo_bytes;
    photo_bytes = 0;
    Args args;
    args.size = photo.cam.width + 2;
    args.scale = photo.cam.height + 2;
    begin();
    dispatch(@"sample_photo", int(xy.size() / 2), args, {image, output, sampled});
    finish();
    timing.download_bytes += bytes;
    record(ctx, "sample", start, timing);
    return static_cast<const float *>(sampled.contents);
}

// Keep reduction, both axes and normalized reconstruction on device. Before
// the final blend starts, the trust and output buffers are free staging space.
void MetalAtlas::soft(const Layout &layout, const Floats &src, const Floats &kernel, int scale, Floats &out) {
    auto start = Clock::now();
    timing = {};
    int n = layout.count(), side = layout.size / scale;
    require(int(src.size()) == n * 3 && out.size() == src.size(), "expected RGB skin map");
    size_t bytes = src.size() * sizeof(float);
    const auto &uv = mapping(layout);
    memcpy(output.contents, src.data(), bytes);
    timing.upload_bytes += bytes;
    Args args;
    args.size = layout.size;
    args.scale = scale;
    args.radius = int(kernel.size() / 2);
    begin();
    dispatch(@"gather_uv", side * side, args, {output, uv.donors, uv.hits, broad});
    dispatch(@"blur4", side * side, args, {broad, intermediate}, kernel);
    args.axis = 1;
    dispatch(@"blur4", side * side, args, {intermediate, filtered}, kernel);
    dispatch(@"resolve_uv", n, args, {filtered, uv.hits, trust});
    finish();
    memcpy(out.data(), trust.contents, bytes);
    timing.download_bytes += bytes;
    record(ctx, "soft", start, timing);
}

MetalAtlas::Args MetalAtlas::blur(Buffer source, double cm, bool coverage) {
    Args args;
    double sigma = cm * density;
    while (sigma >= 8 && args.scale < Size) {
        args.scale *= 2;
        sigma *= .5;
    }
    require(sigma > 0 && sigma < 100, "bad Metal blur width");
    int r = args.radius = int(std::nearbyint(sigma * 8 + 1)) / 2;
    Floats kernel(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++)
        sum += std::exp(-.5 * (i / sigma) * (i / sigma));
    for (int i = -r; i <= r; i++)
        kernel[i + r] = float(std::exp(-.5 * (i / sigma) * (i / sigma)) / sum);
    int n = N / (args.scale * args.scale);
    if (args.scale > 1) {
        dispatch(coverage ? @"reduce1" : @"reduce4", n, args, {source, scratch});
        source = scratch;
    }
    NSString *name = coverage ? @"blur1" : @"blur4";
    dispatch(name, n, args, {source, intermediate}, kernel);
    args.axis = 1;
    dispatch(name, n, args, {intermediate, coverage ? denom : filtered}, kernel);
    return args;
}

void MetalAtlas::carry(int views, const std::array<float, 4> *usual, bool final) {
    for (double cm : {.2, .6, 2., 6., 20.}) {
        blur(mask, cm, true);
        for (int v = 0; v < views; v++) {
            auto src = final ? output : known[v];
            auto args = blur(src, cm);
            args.first = cm == .2;
            args.last = cm == 20.;
            args.view = v;
            args.usual = usual[v];
            dispatch(@"extrapolate", N, args, {filtered, denom, src, current[v], mask, winner});
        }
    }
}

void MetalAtlas::pack(Part &part, int views, std::array<float, 4> *usual) {
    int n = part.full.count();
    auto valid = static_cast<float *>(mask.contents);
    auto t = static_cast<float *>(trust.contents);
    std::fill_n(valid, N, 0.f);
    std::fill_n(t, N * 4, 0.f);
    timing.upload_bytes += N * 20;
    for (int v = 0; v < views; v++) {
        if (!known[v]) {
            known[v] = allocate(N * 16, true);
            current[v] = allocate(N * 16);
        }
        auto c = static_cast<float *>(known[v].contents);
        timing.upload_bytes += N * 16;
        std::fill_n(c, 4 * N, 0.f);
        int groups = (n + 4095) / 4096;
        std::vector<std::array<double, 4>> totals(groups);
        blocks(n, [&](int first) {
            auto &total = totals[first / 4096];
            for (int i = first; i < std::min(n, first + 4096); i++) {
                int pixel = part.full.hits[i], idx = pixel * 4;
                valid[pixel] = 1;
                float tr = part.trust[v * n + i];
                t[idx + v] = tr;
                if (tr > .03f)
                    t[idx + 3] = 1.f;
                float weight = std::clamp((tr - .03f) / .03f, 0.f, 1.f);
                c[idx + 3] = weight;
                total[3] += weight + 1e-9;
                for (int j = 0; j < 3; j++) {
                    float value = std::cbrt(std::max(0.f, part.colour[3 * (v * n + i) + j]));
                    c[idx + j] = value * weight;
                    total[j] += value * (weight + 1e-9);
                }
            }
        });
        std::array<double, 4> sum{};
        for (auto &row : totals)
            for (int j = 0; j < 4; j++)
                sum[j] += row[j];
        for (int j = 0; j < 3; j++)
            usual[v][j] = float(sum[j] / sum[3]);
    }
}

MetalAtlas::MetalAtlas(const StageContext &context) : ctx(context) {
    require(device && queue, "Metal skin device unavailable");
    auto path = Path(ctx.library).parent_path() / "skin.metallib";
    NSError *error = nil;
    library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
    if (!library)
        throw std::runtime_error(error.localizedDescription.UTF8String);
    mask = allocate(N * 4, true);
    trust = allocate(N * 16, true);
    winner = allocate(N);
    scratch = allocate(N * 4);
    intermediate = allocate(N * 16);
    filtered = allocate(N * 16);
    denom = allocate(N * 4);
    mixed = allocate(N * 16);
    broad = allocate(N * 16);
    output = allocate(N * 16, true);
}

Bytes MetalAtlas::render(Part &part, int views, double level, std::array<float, 3> &usual,
                         Floats *correction) {
    auto start = Clock::now();
    timing = {};
    density = part.density;
    std::array<float, 4> background[3]{};
    pack(part, views, background);
    record(ctx, "atlas.pack", start);
    start = Clock::now();
    begin();
    // The ownership blur also filters the binary support in the fourth
    // channel. Normalize it on the UV islands, keeping the map resident.
    blur(mask, .15, true);
    auto args = blur(trust, .15);
    dispatch(@"owner", N, args, {trust, filtered, winner, denom});
    carry(views, background, false);
    for (double cm : {.06, .15, .4, 1., 2.5}) {
        blur(mask, cm, true);
        for (int v = 0; v < views; v++) {
            args = blur(current[v], cm);
            args.view = v;
            args.first = cm == .06;
            args.last = cm == 2.5;
            dispatch(@"pyramid", N, args, {filtered, denom, current[v], mixed, broad, mask});
        }
        dispatch(@"combine", N, args, {mixed, broad, output, trust, mask});
    }
    finish();
    if (!correction)
        timing.download_bytes += N * 16;
    record(ctx, "blend", start, timing);
    start = Clock::now();
    if (!correction) {
        auto rgba = static_cast<const float *>(output.contents);
        RGB sums{};
        int good = 0;
        double weight = 0;
        for (int i : part.full.hits) {
            double t = rgba[4 * i + 3];
            weight += t;
            good += t > .5;
            for (int c = 0; c < 3; c++)
                sums[c] += rgba[4 * i + c] * t;
        }
        if (part.full.part == Head || good > 1000) {
            require(weight > 0, "no trusted skin");
            for (int j = 0; j < 3; j++)
                usual[j] = float(sums[j] / weight);
        }
    }
    for (int j = 0; j < 3; j++)
        background[0][j] = usual[j];
    record(ctx, "background", start);
    start = Clock::now();
    timing = {};
    begin();
    args.reserved = correction ? 1 : 0;
    dispatch(@"weighted", N, args, {output, trust});
    carry(1, background, true);
    if (correction) {
        const auto &uv = mapping(part.full);
        dispatch(@"gather_spread", part.full.count(), args, {current[0], uv.hits, output});
    }
    finish();
    if (correction) {
        size_t bytes = part.full.count() * 3 * sizeof(float);
        correction->resize(part.full.count() * 3);
        memcpy(correction->data(), output.contents, bytes);
        timing.download_bytes += bytes;
        record(ctx, "spread", start, timing);
        return {};
    }
    record(ctx, "spread", start, timing);
    timing = {};
    start = Clock::now();
    std::array<float, 255> cuts;
    for (int k = 0; k < 255; k++) {
        double v = (k + .5) / 255;
        double threshold = srgb::decode(v) / level;
        float bin = float(threshold);
        cuts[k] = bin < threshold ? std::nextafter(bin, INFINITY) : bin;
    }
    const auto &uv = mapping(part.full);
    auto thresholds = upload(cuts.data(), sizeof(cuts));
    auto result = allocate(N * 3, true);
    begin();
    dispatch(@"extend", N, args, {current[0], uv.donors, uv.hits, thresholds, result});
    finish();
    auto buffer = static_cast<unsigned char *>(result.contents);
    Bytes rgb(buffer, buffer + N * 3);
    timing.download_bytes += N * 3;
    record(ctx, "extend", start, timing);
    return rgb;
}
#endif
} // namespace skin
