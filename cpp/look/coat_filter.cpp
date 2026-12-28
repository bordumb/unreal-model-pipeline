// Separate per-view specular shine and broad lamp error from UV colour.
#include "coat.hpp"
#include "core/masks.hpp"
#include "photos/guard.hpp"
#include <opencv2/imgproc.hpp>

namespace feedback::paint {
namespace {
// Both convolutions keep the numerator and observed weight together. The
// feedback kernels run through radius 800. Wider images use OpenCV directly.
Pixels smooth(Engine &engine, const View &v, Pixels src, double sigma) {
    auto start = Clock::now();
    require(std::isfinite(sigma) && sigma > 0 && sigma <= 16384, "invalid coat blur scale");
    int n = v.w * v.h;
#ifdef LL_METAL
    if (engine.ctx.device && sigma <= 200) {
        size_t bytes = n * sizeof(Q);
        Engine::Batch batch(engine);
        auto tmp = batch.buffer(bytes);
        auto out = batch.buffer(bytes, true);
        batch.gaussian(batch.upload(src), tmp, out, v.w, v.h, sigma, true);
        auto timing = batch.finish(bytes);
        memcpy(src.data(), out.contents, bytes);
        record(engine.ctx, "coat.filter", start, timing);
        return src;
    }
#endif
    cv::Mat image(v.h, v.w, CV_32FC4, src.data());
    cv::GaussianBlur(image, image, {0, 0}, sigma);
    record(engine.ctx, "coat.filter.cpu", start);
    return src;
}

Matte matt(Engine &engine, const View &v, const B &image, double own) {
    auto start = Clock::now();
    int n = v.w * v.h;
    const auto &lut = srgb::table();
    Pixels colour(n);
    each(n, [&](int i) {
        for (int c = 0; c < 3; c++)
            colour[i][c] = float(lut[image[3 * i + c]]);
    });
    auto broad = smooth(engine, v, std::move(colour), .2 * v.near);
    F wet(n);
    Matte out{F(3 * n), F(n), 0};
    each(n, [&](int i) {
        double red = broad[i][0], blue = broad[i][2];
        double shine = std::clamp((blue - own * red) / (1 - own), 0., blue * .5);
        wet[i] = float(shine);
        out.speaks[i] = float(1 - skin::ramp(shine / std::max(red, .0001), .06, .25));
        for (int j = 0; j < 3; j++)
            broad[i][j] = float(lut[image[3 * i + j]] - .7 * shine);
    });
    for (int i : v.bare)
        out.wet += wet[i];
    out.wet /= v.bare.size();
    auto fine = smooth(engine, v, std::move(broad), .6);
    each(n, [&](int i) {
        for (int c = 0; c < 3; c++)
            out.photo[3 * i + c] = fine[i][c];
    });
    record(engine.ctx, "coat.shine", start);
    return out;
}

std::array<double, 2> measure(const I &bare, const F &off) {
    Base med;
    F data(bare.size());
    for (int c = 0; c < 3; c++) {
        for (size_t k = 0; k < bare.size(); k++)
            data[k] = off[bare[k] * 3 + c];
        med[c] = float(percentile(data));
    }
    for (size_t k = 0; k < bare.size(); k++) {
        float total = 0;
        for (int c = 0; c < 3; c++)
            total += std::abs(off[bare[k] * 3 + c] / med[c] - 1);
        data[k] = total / 3;
    }
    return {percentile(data), percentile(data, .9)};
}

D lamps(Engine &engine, View &v, const Path &look, const F &off, const B &skinMask) {
    auto start = Clock::now();
    int n = v.w * v.h;
    D was(n, 1.);
    if (!v.mask.empty()) {
        auto old = skin::image(v.mask, v.w, v.h);
        const auto &lut = srgb::table();
        each(n, [&](int i) { was[i] = v.most * lut[old[3 * i]]; });
        require(*std::min_element(was.begin(), was.end()) > 0, "zero coat lamp mask");
    }
    Pixels values(n);
    each(n, [&](int i) {
        if (skinMask[i]) {
            float value = 0;
            for (int c = 0; c < 3; c++)
                value += std::log(off[i * 3 + c]);
            values[i] = {value / 3, 1.f, 0, 0};
        }
    });
    auto step = smooth(engine, v, values, .7 * v.near);
    auto wider = smooth(engine, v, std::move(values), 2.8 * v.near);
    D mask(n);
    each(n, [&](int i) {
        auto mean = [&](const Pixels &p) { return p[i][0] / std::max(p[i][1], 1e-6f); };
        float sure = std::clamp(step[i][1] / .2f, 0.f, 1.f);
        double gain = std::exp(.85f * (mean(step) * sure + mean(wider) * (1 - sure)));
        mask[i] = std::clamp(was[i] * gain, .5, 2.2);
    });
    v.most = *std::max_element(mask.begin(), mask.end());
    v.mask = look / ("mask_" + v.name + ".png");
    D grey(3 * n);
    each(n, [&](int i) {
        for (int c = 0; c < 3; c++)
            grey[3 * i + c] = mask[i] / v.most;
        mask[i] /= was[i];
    });
    B rgb(3 * n);
    skin::check(ll_srgb(n, 0, grey.data(), rgb.data()));
    skin::save(v.mask, v.w, v.h, rgb.data());
    record(engine.ctx, "coat.lamps", start);
    return mask;
}
} // namespace

void Meter::set(Engine &engine, const View &v, const B &clean) {
    auto start = Clock::now();
    require(!v.bare.empty() && v.near > 0, "missing studio coat geometry");
    D ratio;
    const auto &lut = srgb::table();
    for (int k : v.bare) {
        double red = lut[v.photo[3 * k]];
        if (red > 0)
            ratio.push_back(lut[v.photo[3 * k + 2]] / red);
    }
    require(!ratio.empty(), "cannot measure skin chromaticity");
    own = percentile(ratio, .3);
    require(std::isfinite(own) && own != 1, "invalid skin chromaticity");
    skin.resize(clean.size());
    B inside(clean.size());
    each(v.w * v.h, [&](int i) {
        skin[i] = clean[i] == 1;
        inside[i] = clean[i] != 0;
    });
    skin = skin::erode(skin, v.w, v.h, 2);
    inside = skin::erode(inside, v.w, v.h, 4);
    NSDictionary *places = [v.page isKindOfClass:NSDictionary.class] ? v.page[@"places"] : nil;
    cv::Mat brow_dist = places ? photo::margins(v.w, v.h, places, true) : cv::Mat();
    cv::Mat area_mat(v.h, v.w, CV_8U, const_cast<unsigned char *>(clean.data()));
    cv::Mat eye_dist = places ? photo::margins(v.w, v.h, places, false, area_mat) : cv::Mat();
    lamp_skin = skin;
    each(v.w * v.h, [&](int i) {
        float bd = brow_dist.empty() ? 1e6f : brow_dist.ptr<float>()[i];
        float ed = eye_dist.empty() ? 1e6f : eye_dist.ptr<float>()[i];
        if (bd < float(.30 * v.near) && ed > float(.10 * v.near))
            skin[i] = 0;
        if (bd < float(.24 * v.near) && ed > float(.28 * v.near))
            lamp_skin[i] = 0;
        else if (bd < float(.65 * v.near) && ed > float(.45 * v.near) && !inside[i])
            lamp_skin[i] = 0;
    });
    goal = matt(engine, v, v.photo, own);
    record(engine.ctx, "coat.meter", start);
}

F Meter::error(Engine &engine, View &v, const B &frame, const Path &look,
               std::array<double, 2> &spread) const {
    int n = v.w * v.h;
    auto seen = matt(engine, v, frame, own);
    auto start = Clock::now();
    double amount = std::clamp(goal.wet / std::max(seen.wet, 1.e-5), .5, 2.);
    v.shine = std::clamp(v.shine * std::pow(amount, .8), .05, 1.);
    F off(n * 3);
    float limits[] = {.004f, .2f, 5.f};
    Job job{Ratio,
            n * 3,
            0,
            0,
            3,
            0,
            engine.ctx.library.c_str(),
            {goal.photo.data(), seen.photo.data(), limits, nullptr},
            {off.size() * 4, off.size() * 4, sizeof(limits), 0},
            off.data(),
            off.size() * 4};
    Timing timer{};
    skin::check(ll_dispatch(engine.ctx.device, &job, &timer));
    engine.ctx.record("coat.ratio", timer);
    require(std::all_of(off.begin(), off.end(), [](float f) { return std::isfinite(f); }),
            "nonfinite coat correction");
    spread = measure(v.bare, off);
    record(engine.ctx, "coat.residual", start);
    auto gain = lamps(engine, v, look, off, lamp_skin);
    start = Clock::now();
    F offsets(4 * (v.w + 2) * (v.h + 2));
    each(n, [&](int i) {
        int k = 4 * ((i / v.w + 1) * (v.w + 2) + i % v.w + 1);
        for (int c = 0; c < 3; c++)
            offsets[k + c] = float(std::log(off[3 * i + c] / gain[i]));
        offsets[k + 3] = skin[i] ? goal.speaks[i] : 1.f;
    });
    record(engine.ctx, "coat.delta", start);
    return offsets;
}
} // namespace feedback::paint
