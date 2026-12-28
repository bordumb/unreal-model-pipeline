// Grade photo and render pairs and report failed checks.
#include "card.hpp"

namespace score {
#define SCORE_READ const
#define SCORE_CONST const
#include "score_pixels.inc"
#undef SCORE_READ
#undef SCORE_CONST

struct PixelPass {
    const StageContext &ctx;
#ifdef LL_METAL
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> state;
#endif
    explicit PixelPass(const StageContext &ctx) : ctx(ctx) {
        if (ctx.device == 0)
            return;
#ifdef LL_METAL
        require(ctx.device == 1, "unsupported score GPU");
        auto start = Clock::now();
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        auto path = Path(ctx.library).parent_path() / "score.metallib";
        auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
        require(lib && queue, "cannot load score Metal library");
        auto fn = [lib newFunctionWithName:@"score_pixels"];
        require(fn, "missing score kernel");
        state = [device newComputePipelineStateWithFunction:fn error:&error];
        require(state, "cannot compile score shader");
        note(ctx, "metal.load", start);
#else
        throw std::runtime_error("score Metal is disabled");
#endif
    }
    std::vector<unsigned> run(Grid g, const B &photo, const B &render, const B &near, V wall) {
        auto start = Clock::now();
        int params[] = {g.w, g.h, int(wall[0] * 2), int(wall[1] * 2), int(wall[2] * 2)};
        std::vector<unsigned> out(g.count());
        Timing t{};
        if (!ctx.device) {
            each(g.count(), [&](int i) {
                out[i] = score_pixel(photo.data(), render.data(), near.data(), g.w, g.h, params + 2, i);
            });
        }
#ifdef LL_METAL
        else {
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            require(enc, "cannot encode score Metal");
            [enc setComputePipelineState:state];
            int k = 0;
            for (auto input : {&photo, &render, &near}) {
                auto buffer = [device newBufferWithBytes:input->data()
                                                  length:input->size()
                                                 options:MTLResourceStorageModeShared];
                require(buffer, "score upload allocation failed");
                [enc setBuffer:buffer offset:0 atIndex:k++];
                t.upload_bytes += input->size();
            }
            auto result = [device newBufferWithLength:out.size() * 4 options:MTLResourceStorageModeShared];
            require(result, "score readback allocation failed");
            [enc setBuffer:result offset:0 atIndex:3];
            [enc setBytes:params length:sizeof(params) atIndex:4];
            t.upload_bytes += sizeof(params);
            [enc dispatchThreads:MTLSizeMake(g.count(), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(
                                          std::min<NSUInteger>(256, state.maxTotalThreadsPerThreadgroup), 1,
                                          1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status == MTLCommandBufferStatusCompleted, "score Metal kernel failed");
            t.gpu_ns = int64_t((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9);
            std::memcpy(out.data(), result.contents, out.size() * 4);
            t.download_bytes = out.size() * 4;
        }
#endif
        note(ctx, ctx.device ? "metal.colour_holes" : "cpu.colour_holes", start, t);
        return out;
    }
};

inline double round_decimal(double v, int decimals) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return std::strtod(buf, nullptr);
}
template <class... T> string format(const char *fmt, T... args) {
    char buf[1024];
    int n = std::snprintf(buf, sizeof(buf), fmt, args...);
    require(n >= 0 && n < int(sizeof(buf)), "score text too long");
    return buf;
}

Eyes detect(photo::Finder &finder, const photo::Image &im) {
    auto sheet = finder.sample.prepare(im);
    auto f = finder.face(sheet, photo::Panel(im), false, true);
    if (!f)
        return {};
    Eyes eyes;
    auto &m = f->marks;
    auto width = [&](int i) {
        auto [lo, hi] =
            std::minmax_element(m.begin() + i, m.begin() + i + 10, [](auto a, auto b) { return a.x < b.x; });
        return (hi->x - lo->x) / 2;
    };
    eyes.radius = std::max(width(33), width(87));
    for (int k : {33, 87})
        if (width(k) > .6 * eyes.radius) {
            XY q{};
            for (int i = k; i < k + 10; i++) {
                q[0] += m[i].x;
                q[1] += m[i].y;
            }
            eyes.spots.push_back({q[0] / 10, q[1] / 10});
        }
    eyes.lines = XY{(m[38].y + m[88].y) * .5, m[0].y};
    return eyes;
}

using Parts = std::map<string, double>;
NSDictionary *result(const Limit &limit, std::optional<double> value, const string &why,
                     const Parts &parts = {}) {
    if (value)
        require(std::isfinite(*value) && *value >= 0, "invalid score value");
    NSMutableDictionary *out = [@{
        @"value" : value ? (id) @(round_decimal(*value, 3)) : [NSNull null],
        @"limit" : @(limit.value),
        @"note" : @(why.c_str()),
        @"ok" : value ? (id) @(*value <= limit.value) : [NSNull null]
    } mutableCopy];
    if (!parts.empty()) {
        NSMutableDictionary *all = [NSMutableDictionary dictionary];
        for (const auto &[name, v] : parts)
            all[@(name.c_str())] = @(round_decimal(v, 2));
        out[@"parts"] = all;
    }
    return out;
}
void grade_outline(NSMutableDictionary *grades, const Outline &edges, const Eyes &eyes, double middle) {
    std::map<string, std::array<D, 3>> grouped;
    if (edges.points.size() >= few) {
        int hi = 0;
        for (auto &p : edges.points)
            hi = std::max(hi, p.y);
        auto [eye, chin] = eyes.lines.value_or(XY{.35 * hi, .65 * hi});
        double gap = chin - eye;
        for (auto &p : edges.points) {
            string where = p.y < eye - .25 * gap    ? "top of the head"
                           : p.y < chin - .15 * gap ? "face"
                           : p.y < chin + .35 * gap ? "jaw and neck"
                                                    : "shoulder";
            where += p.x < middle ? ", left in the picture" : ", right in the picture";
            auto &a = grouped[where];
            a[0].push_back(p.offset);
            a[1].push_back(p.photoWidth);
            a[2].push_back(p.renderWidth);
        }
    }
    Parts width, softness;
    for (auto &[name, columns] : grouped)
        if (columns[0].size() >= few) {
            width[name] = median(columns[0]);
            softness[name] = median(columns[2]) - median(columns[1]);
        }
    auto one = [&](const Limit &limit, const Parts &parts, string plus, string minus) {
        if (parts.empty())
            return result(limit, {}, "he can't be told from the wall");
        auto worst = std::max_element(parts.begin(), parts.end(), [](auto &a, auto &b) {
            return std::abs(a.second) < std::abs(b.second);
        });
        return result(limit, std::abs(worst->second),
                      worst->first + ": " + (worst->second > 0 ? plus : minus) +
                          format("; %.0f%% of the outline is clear enough to measure", 100 * edges.clear),
                      parts);
    };
    grades[@"outline"] = one(limits[1], width, "too far out", "too far in");
    grades[@"softness"] = one(limits[2], softness, "too soft", "too sharp");
}

NSDictionary *measure(const StageContext &ctx, PixelPass &pixels, Grid g, const B &photo, const B &render,
                      const std::shared_future<Eyes> &detection, B &difference) {
    auto start = Clock::now();
    auto bg = g.wall(photo);
    auto him = g.person(photo, bg);
    I where;
    double middle = 0;
    for (int i = 0; i < g.count(); i++)
        if (him[i]) {
            where.push_back(i);
            middle += i % g.w;
        }
    note(ctx, "mask", start);
    auto grades = [NSMutableDictionary dictionary];
    start = Clock::now();
    bool identical = photo == render;
    if (!where.empty()) {
        auto [dx, dy] = identical ? XY{} : g.shift(photo, render, where);
        grades[@"shift"] = result(limits[0], std::hypot(dx, dy),
                                  format("the render has to go %+.2f right, %+.2f down", dx, dy));
    } else
        grades[@"shift"] = result(limits[0], {}, "he can't be told from the wall");
    note(ctx, "registration", start);
    start = Clock::now();
    auto edges = edge(g, photo, render, him);

    note(ctx, "edge", start);
    start = Clock::now();
    auto depth = identical ? g.distance(him, false) : g.distance(g.person(render, bg), false);
    B near(g.count());
    each(g.count(), [&](int i) { near[i] = depth[i] > 1 && depth[i] < 14; });
    note(ctx, "render.mask", start);
    auto samples = pixels.run(g, photo, render, near, bg);
    start = Clock::now();
    int judged = 0, all = 0;
    int64_t sum = 0, person = 0;
    D x, y;
    difference.resize(g.count());
    for (int i = 0; i < g.count(); i++) {
        auto v = samples[i];
        unsigned d = v & 1023;
        sum += d;
        if (him[i])
            person += d;
        all += near[i];
        judged += (v >> 18) & 1;
        if (v & (1 << 19)) {
            x.push_back(i % g.w);
            y.push_back(i / g.w);
        }
        difference[i] = std::min(255u, 6 * ((v >> 10) & 255));
    }
    grades[@"colour"] = result(limits[3], sum / (3. * g.count()),
                               where.empty() ? "on him alone unavailable"
                                             : format("on him alone %.2f", person / (3. * where.size())));
    string location = x.empty() ? "none" : format("around x %d, y %d", int(median(x)), int(median(y)));
    double told = double(judged) / std::max(1, all);
    grades[@"holes"] = result(limits[4], told > .2 ? std::optional<double>(x.size()) : std::nullopt,
                              location + format("; %.0f%% of the edge can be judged", 100 * told));
    note(ctx, "colour_holes.reduce", start);
    const auto &eyes = detection.get();
    start = Clock::now();
    grade_outline(grades, edges, eyes, where.empty() ? 0 : middle / where.size());
    auto error = eye_error(g, photo, render, eyes);
    grades[@"eyes"] =
        result(limits[5], error, error ? std::to_string(eyes.spots.size()) + " seen" : "no eyes found");
    note(ctx, "eyes", start);
    return grades;
}

// CoreText labels occupy a strip above the original samples. Rendering the
// strip separately keeps every pixel of the inputs and heatmap unchanged.
struct View {
    string name;
    Path photo, render;
};
void run(const StageContext &ctx) {
    std::vector<View> views;
    std::vector<Path> comparePaths;
    std::set<string> names;
    Path output;
    auto &args = ctx.args;
    for (size_t k = 0; k < args.size();) {
        auto key = args[k++];
        if (key == "--view" && k + 3 <= args.size()) {
            auto &name = args[k];
            require(!name.empty() && name.size() <= 100 &&
                        name.find_first_not_of(
                            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") ==
                            string::npos &&
                        names.insert(name).second,
                    "invalid or duplicate score view name");
            views.push_back({name, args[k + 1], args[k + 2]});
            k += 3;
        } else if (key == "--out" && k < args.size())
            output = args[k++];
        else if (key == "--compare" && k < args.size()) {
            while (k < args.size() && !args[k].starts_with("--"))
                comparePaths.emplace_back(args[k++]);
        } else
            throw std::invalid_argument("expected --view NAME PHOTO RENDER [--out DIR] or --compare PATH...");
    }
    if (!comparePaths.empty()) {
        compare(ctx, comparePaths);
        return;
    }
    require(!views.empty(), "score needs --view NAME PHOTO RENDER or --compare PATH...");
    auto start = Clock::now();
    photo::init_ort();
    auto path = getenv("LIKENESS_ANTELOPE");
    require(path || getenv("HOME"), "missing local model directory");
    Path models = path ? Path(path) : Path(getenv("HOME")) / ".insightface/models/antelopev2";
    photo::Finder finder(ctx, models, false, false);
    note(ctx, "model.load", start);
    PixelPass pixels(ctx);
    // Only the raw reference determines eye positions. Cache within this run,
    // keyed by the decoded samples and size so changed files cannot go stale.
    using Key = std::tuple<int, int, std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>>;
    std::map<Key, std::shared_future<Eyes>> measured;
    NSMutableDictionary *all = [NSMutableDictionary dictionary];
    for (auto &v : views) {
        @autoreleasepool {
            auto overall = Clock::now();
            photo::Image photo(v.photo), render(v.render);
            Grid g{photo.w, photo.h};
            require(int64_t(g.w + 24) * (g.h + 24) <= INT_MAX / 3, "oversized score input");
            resize(render, g);
            note(ctx, "decode", overall);
            B diff;
            start = Clock::now();
            std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
            CC_SHA256(photo.rgb.data(), CC_LONG(photo.rgb.size()), digest.data());
            auto [it, miss] = measured.try_emplace(Key{photo.w, photo.h, digest});
            if (ctx.record_cache)
                ctx.record_cache(
                    "score.eye_lookup",
                    {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(), 0, 0,
                     0},
                    !miss, miss);
            if (miss) {
                // One inference in flight. A copy owns the image until the
                // task completes, including on a mask or IO exception.
                it->second = std::async(std::launch::async, [&finder, reference = photo] {
                                 @autoreleasepool {
                                     return detect(finder, reference);
                                 }
                             }).share();
            }
            const auto &eyes = it->second;
            NSDictionary *grades = measure(ctx, pixels, g, photo.rgb, render.rgb, eyes, diff);
            all[@(v.name.c_str())] = grades;
            for (auto &limit : limits) {
                NSDictionary *row = grades[@(limit.name)];
                id ok = row[@"ok"];
                string value = ok == NSNull.null ? "None" : [row[@"value"] stringValue].UTF8String;
                const char *status = ok == NSNull.null ? "CAN'T TELL" : [ok boolValue] ? "PASS" : "FAIL";
                std::printf("%-10s %s %s: %s %s (at most %s); %s\n", status, v.name.c_str(), limit.name,
                            value.c_str(), limit.units, limit.display, [row[@"note"] UTF8String]);
            }
            if (!output.empty()) {
                start = Clock::now();
                std::filesystem::create_directories(output);
                picture(output / ("score_" + v.name + ".png"), g, photo.rgb, render.rgb, diff);
                note(ctx, "write.preview", start);
            }
            note(ctx, "view", overall);
        }
    }
    NSDictionary *doc = @{@"views" : all};
    Card card(doc);
    if (!output.empty()) {
        start = Clock::now();
        auto file = output / "score.json";
        NSData *json =
            [NSJSONSerialization dataWithJSONObject:doc
                                            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                              error:nullptr];
        require(json && [json writeToFile:@(file.c_str()) atomically:YES], "cannot publish scorecard");
        note(ctx, "write.card", start);
    }
    std::printf("\n%d failed, total %.2f\n", card.failed, card.total);
    if (card.failed)
        throw StageRejected{};
}
} // namespace score

void stage_score(const StageContext &ctx) {
    @autoreleasepool {
        score::run(ctx);
    }
}
