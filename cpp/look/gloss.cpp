// Fit hair shine from masked photo and double-resolution studio brightness.
#include "gloss.hpp"
#include "lock_colour.hpp"
#include "hair/traits.hpp"
#include "scene.hpp"
#include <opencv2/imgproc.hpp>

namespace feedback {
namespace {
NSArray *styles(const Path &dir, bool beard) {
    std::set<std::string> names;
    if (fs::exists(dir)) {
        require(fs::is_directory(dir) && !fs::is_symlink(dir), "invalid hair directory");
        for (const auto &entry : fs::directory_iterator(dir)) {
            auto stem = entry.path().stem().string();
            if (entry.path().extension() != ".glb" || stem.find('_') != std::string::npos)
                continue;
            require(entry.is_regular_file() && !entry.is_symlink() && !stem.empty(), "invalid hair asset");
            if (stem != "Beard" || beard)
                names.insert(stem);
        }
    }
    require(!beard || names.contains("Beard"), "missing required Beard.glb");
    auto result = [NSMutableArray array];
    for (auto &name : names) {
        NSString *key = @(name.c_str());
        require(key != nil, "invalid strand name");
        [result addObject:key];
    }
    return result;
}

I interior(const View &v) {
    require(v.near > 0 && std::isfinite(v.near) && v.name != "any", "invalid gloss camera");
    cv::Mat hair(v.h, v.w, CV_8U), distance;
    for (int i = 0; i < v.w * v.h; ++i)
        hair.data[i] = v.area[i] == 2;
    cv::distanceTransform(hair, distance, cv::DIST_L2, 5);
    I ids;
    for (int i = 0; i < v.w * v.h; ++i)
        if (distance.ptr<float>()[i] > .5 * v.near)
            ids.push_back(i);
    require(!ids.empty(), "no visible hair interior for gloss");
    return ids;
}

double bright(Engine &engine, const B &image, const I &ids, int w, int h, int scale) {
    auto start = Clock::now();
    Timing timing{};
    require(image.size() == size_t(w) * h * scale * scale * 3, "unexpected gloss frame size");
    auto &lut = srgb::table();
    double total = 0;
#ifdef LL_METAL
    // Uploading full frames costs more than gathering masked pixels on this
    // host. Keep Metal explicitly selectable for machines with different costs.
    auto requested = std::getenv("LIKENESS_GLOSS_METAL");
    if (engine.ctx.device && requested && std::string_view(requested) == "1") {
        Engine::Batch batch(engine);
        auto rgb = batch.upload(image), index = batch.upload(ids);
        size_t bytes = ids.size() * sizeof(float);
        auto pixels = batch.buffer(bytes, true);
        int args[]{w, scale};
        std::array<float, 256> curve;
        std::copy(lut.begin(), lut.end(), curve.begin());
        batch.bind(args, 2, 3);
        batch.bind(curve.data(), curve.size(), 4);
        batch.run(@"fb_gloss", int(ids.size()), {rgb, index, pixels});
        timing = batch.finish(bytes);
        auto p = static_cast<const float *>(pixels.contents);
        total = std::accumulate(p, p + ids.size(), 0.);
    } else
#endif
    {
        // Keep the FP64 reduction order stable without a full-frame temporary.
        constexpr int block = 4096;
        D partial((ids.size() + block - 1) / block);
        skin::blocks(
            int(ids.size()),
            [&](int start) {
                double subtotal = 0;
                int end = std::min(int(ids.size()), start + block);
                for (int i = start; i < end; i++) {
                    int k = ids[i], stride = 6 * w;
                    int offset = scale == 1 ? 3 * k : 2 * stride * (k / w) + 6 * (k % w);
                    double sum = 0;
                    for (int c = 0; c < 3; c++) {
                        int p = offset + c, channel = image[p];
                        // Match the integer 2x INTER_AREA fast path before decoding sRGB.
                        if (scale == 2)
                            channel =
                                (channel + image[p + 3] + image[p + stride] + image[p + stride + 3] + 2) >> 2;
                        sum += lut[channel];
                    }
                    subtotal += std::sqrt(std::clamp(sum / 3., 0., 1.));
                }
                partial[start / block] = subtotal;
            },
            block);
        total = std::accumulate(partial.begin(), partial.end(), 0.);
    }
    record(engine.ctx, scale == 1 ? "gloss.photo" : "gloss.picture", start, timing);
    require(std::isfinite(total), "invalid gloss brightness");
    return total / ids.size();
}

// Fit the middle of the mixture separately from highlights on silver curls.
struct Mixture {
    double middle, highlight;
};
Mixture mixture(const B &rgb, const I &mask, int w, int h, int scale) {
    require(!mask.empty() && rgb.size() == size_t(w) * h * scale * scale * 3, "invalid silver frame");
    cv::Mat input(h * scale, w * scale, CV_8UC3, const_cast<uchar *>(rgb.data())), small;
    cv::resize(input, small, {w, h}, 0, 0, cv::INTER_AREA);
    auto &lut = srgb::table();
    D samples;
    samples.reserve(mask.size());
    for (int p : mask) {
        auto c = small.data + 3 * p;
        samples.push_back(std::sqrt(.2126 * lut[c[0]] + .7152 * lut[c[1]] + .0722 * lut[c[2]]));
    }
    std::sort(samples.begin(), samples.end());
    auto at = [&](double q) { return samples[size_t((samples.size() - 1) * q)]; };
    // The extreme pixel is sensitive to a lone glint. Include the broader
    // upper tail so a whole patch of white still registers.
    return {at(.50), .30 * at(.98) + .50 * at(.995) + .20 * at(.999)};
}

NSDictionary *material(double shine, double scatter = .04, locks::Fit fit = {}, bool field = false,
                       double extra = -1.) {
    NSMutableDictionary *page =
        [@{@"Shine" : @(shine),
           @"Rough" : @.32,
           @"Scatter" : @(scatter)} mutableCopy];
    if (extra >= 0.)
        page[@"SilverScatter"] = @(extra);
    if (field)
        page[@"LockField"] = @1;
    if (fit.active) {
        auto t = fit.log_tint, g = fit.gain;
        page[@"LockTint"] = @[ @(std::exp(t[0])), @(std::exp(t[1])), @(std::exp(t[2])) ];
        page[@"LockContrast"] = @[ @(g[0]), @(g[1]), @(g[2]) ];
        page[@"LockScatter"] = @(fit.scatter);
        if (field && fit.sheen > 0)
            page[@"LockSheen"] = @(fit.sheen);
    }
    return page;
}
} // namespace

void gloss(Studio &studio, int rounds) {
    auto &ctx = studio.engine.ctx;
    auto start = Clock::now();
    require(!studio.views.empty() && rounds >= 0, "invalid gloss plan");
    const hair::GroomTraits traits(studio.home);
    NSArray *hair = styles(studio.home / "hair", traits.beard.enabled);
    D scatter(studio.views.size(), .04), baseline(studio.views.size(), -1);
    auto look = [NSMutableDictionary dictionary];
    std::vector<I> masks;
    const bool pepper = traits.hair.pattern == "coily" && traits.hair.gray_ratio > 0;
    const bool silver = traits.hair.gray_ratio > 0 && rounds >= 2;
    std::vector<locks::Fit> fitted(studio.views.size());
    bool field = false;
    std::vector<B> maps(studio.views.size());
    if (rounds && !traits.hair.gray_ratio && fs::is_regular_file(studio.home / "hair/grain.json")) {
        for (int i : studio.all) {
            auto &v = studio.views[i];
            maps[i] = skin::image(studio.home / "hair" / ("grain_" + v.name + ".png"), v.w, v.h);
        }
    }
    D lower(studio.views.size(), 0.), upper(studio.views.size(), .52);
    D dim(studio.views.size(), -1.), bright_end(studio.views.size(), -1.);
    D target, shine(studio.views.size(), .5);
    D extra(studio.views.size(), pepper ? .12 : -1.), peak(studio.views.size());
    D peakLo(studio.views.size(), -1.), peakHi(studio.views.size(), -1.);
    D extraLo(studio.views.size(), 0.), extraHi(studio.views.size(), .45);
    for (auto &v : studio.views) {
        look[v.key] = material(.5, .04, {}, false, extra.front());
        if (rounds)
            masks.push_back(interior(v));
    }
    record(ctx, "gloss.prepare", start);
    if (rounds)
        for (int i : studio.all) {
            auto &v = studio.views[i];
            if (pepper) {
                auto t = Clock::now();
                auto measured = mixture(v.photo, masks[i], v.w, v.h, 1);
                target.push_back(measured.middle);
                peak[i] = measured.highlight;
                record(ctx, "gloss.photo", t);
            } else
                target.push_back(bright(studio.engine, v.photo, masks[i], v.w, v.h, 1));
        }
    for (int turn = 0; turn < rounds; turn++)
        @autoreleasepool {
            auto pictures = studio.shoot(studio.all, 2, hair, [look copy]);
            for (int i : studio.all) {
                auto &v = studio.views[i];
                double have, highlight = 0.;
                if (pepper) {
                    auto t = Clock::now();
                    auto measured = mixture(pictures.at(i), masks[i], v.w, v.h, 2);
                    have = measured.middle;
                    highlight = measured.highlight;
                    record(ctx, "gloss.picture", t);
                } else
                    have = bright(studio.engine, pictures.at(i), masks[i], v.w, v.h, 2);
                start = Clock::now();
                std::printf("%s gloss round %d, %s: photo %.3f, picture %.3f at %.2f\n", ctx.id.c_str(),
                            turn + 1, v.name.c_str(), target[i], have, shine[i]);
                double adjust = std::pow(target[i] / std::max(have, 1e-3), 1.6);
                if (pepper && turn >= 2) {
                    // Once the base is bracketed, solve the response of the
                    // light curls independently. Never brighten the whole head.
                    double trial = extra[i];
                    if (highlight < peak[i]) {
                        extraLo[i] = trial;
                        peakLo[i] = highlight;
                    } else {
                        extraHi[i] = trial;
                        peakHi[i] = highlight;
                    }
                    if (peakLo[i] >= 0 && peakHi[i] > peakLo[i]) {
                        double fraction = (peak[i] - peakLo[i]) / (peakHi[i] - peakLo[i]);
                        extra[i] = std::lerp(extraLo[i], extraHi[i], std::clamp(fraction, 0., 1.));
                    } else {
                        extra[i] = highlight < peak[i] ? extraHi[i] : extraLo[i];
                    }
                    std::printf("silver %s highlights photo %.3f measured %.3f, extra %.4f -> %.4f\n",
                                v.name.c_str(), peak[i], highlight, trial, extra[i]);
                }
                if (silver && (!pepper || turn < 3)) {
                    // At fixed gloss, measure how much light this camera's silver
                    // fibres scatter. Keep the estimate inside the measured bracket.
                    double aim = target[i];
                    double trial = scatter[i];
                    if (have < aim) {
                        lower[i] = trial;
                        dim[i] = have;
                    } else {
                        upper[i] = trial;
                        bright_end[i] = have;
                    }
                    if (dim[i] >= 0 && bright_end[i] > dim[i]) {
                        double fraction = (aim - dim[i]) / (bright_end[i] - dim[i]);
                        scatter[i] = std::lerp(lower[i], upper[i], std::clamp(fraction, 0., 1.));
                    } else if (turn + 1 < rounds) {
                        scatter[i] = have < aim ? std::min(upper[i], trial + .24) : lower[i];
                    }
                    std::printf("silver %s scatter %.4f -> %.4f\n", v.name.c_str(), trial, scatter[i]);
                } else if (pepper) {
                    // The later captures hold base scatter and shine fixed.
                    shine[i] = .5;
                } else if (baseline[i] >= 0) {
                    double gain = have - baseline[i];
                    double fraction = gain > 0 ? std::clamp((target[i] - baseline[i]) / gain, 0., 1.) : 0.;
                    scatter[i] = .04 + .36 * fraction;
                    baseline[i] = -1;
                } else if (traits.hair.pattern == "coily" && shine[i] == 1 && turn + 1 < rounds &&
                           scatter[i] == .04 && target[i] > 1.08 * have) {
                    baseline[i] = have;
                    scatter[i] = .4;
                } else
                    shine[i] = std::clamp(shine[i] * std::clamp(adjust, .3, 3.), .05, 1.);
                if (!maps[i].empty()) {
                    auto t = Clock::now();
                    cv::Mat small, frame(2 * v.h, 2 * v.w, CV_8UC3, pictures.at(i).data());
                    cv::resize(frame, small, {v.w, v.h}, 0, 0, cv::INTER_AREA);
                    auto error = locks::measure(cv::Mat(v.h, v.w, CV_8UC3, v.photo.data()), small,
                                                cv::Mat(v.h, v.w, CV_8UC3, maps[i].data()), masks[i], v.near);
                    auto &fit = fitted[i];
                    fit.update(error, target[i], turn);
                    std::printf(
                        "locks %s rms %.3f base %.3f %.3f %.3f slope %.3f %.3f %.3f scatter %.3f active %d\n",
                        v.name.c_str(), error.strength, error.base[0], error.base[1], error.base[2],
                        error.contrast[0], error.contrast[1], error.contrast[2], fit.scatter,
                        int(fit.active));
                    if (fit.active && turn + 1 == rounds && turn > 0) {
                        auto map =
                            locks::relief(cv::Mat(v.h, v.w, CV_8UC3, v.photo.data()), small,
                                          cv::Mat(v.h, v.w, CV_8UC3, maps[i].data()), masks[i], v.near);
                        skin::save(studio.look / ("locks_" + v.name + ".png"), v.w, v.h, map.data);
                        field = true;
                    }
                    record(ctx, "gloss.lock_colour.cpu", t);
                }
                look[v.key] = material(shine[i], scatter[i], fitted[i],
                                       fitted[i].active && turn > 0 && turn + 1 == rounds, extra[i]);
                record(ctx, "gloss.adjust", start);
            }
            std::fflush(stdout);
        }
    start = Clock::now();
    locks::Fit shared;
    for (const auto &fit : fitted) {
        shared.active |= fit.active;
        shared.log_tint += fit.log_tint / double(fitted.size());
        shared.gain += fit.gain / double(fitted.size());
        shared.scatter += fit.scatter / fitted.size();
        shared.sheen += fit.sheen / fitted.size();
    }
    look[@"any"] =
        material(std::accumulate(shine.begin(), shine.end(), 0.) / shine.size(),
                 std::accumulate(scatter.begin(), scatter.end(), 0.) / scatter.size(), shared, field,
                 std::accumulate(extra.begin(), extra.end(), 0.) / extra.size());
    save(studio.look / "hair.json", look);
    record(ctx, "gloss.publish", start);
}
} // namespace feedback
