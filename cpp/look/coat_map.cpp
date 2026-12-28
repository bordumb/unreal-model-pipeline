// Blend corrected views in compact UV space and constrain poorly observed skin.
#include "coat.hpp"

namespace feedback::paint {
Map::Map(const StageContext &ctx, const match::Mesh &mesh, int kind, int views, const D &front,
         skin::MetalAtlas *atlas, const Path &light)
    : part(ctx, mesh, kind, views, front, atlas),
      file(light / (kind == skin::Head ? "skin.png" : "body.png")), confidence(part.trust.size()),
      hides(part.full.count()), scale(part.full.count()) {}

void Map::correct(const StageContext &ctx, int slot, const View &view, const F &offsets) {
    int n = part.full.count();
    F sampled(n * 4);
    Job job{Sample,
            n,
            view.w + 2,
            view.h + 2,
            4,
            0,
            ctx.library.c_str(),
            {offsets.data(), xy[slot].data(), nullptr, nullptr},
            {offsets.size() * 4, xy[slot].size() * 4, 0, 0},
            sampled.data(),
            sampled.size() * 4};
    Timing timer{};
    skin::check(ll_dispatch(ctx.device, &job, &timer));
    ctx.record("coat.delta.sample", timer);
    auto start = Clock::now();
    float limit = std::log(1.8f);
    each(n, [&](int i) {
        int k = n * slot + i, source = slot == 2 ? other[i] : i;
        for (int c = 0; c < 3; c++) {
            auto &value = part.colour[3 * k + c];
            // On the first pass the full PNG has pixels beyond the UV rim.
            // Later bald colours exist only on the UV islands themselves.
            float was = slot == 2 && first ? value : (source < 0 ? 0 : bald[3 * source + c]);
            value = was * std::exp(std::clamp(.85f * sampled[4 * i + c], -limit, limit));
        }
        float speak = slot == 0 ? 1.f : sampled[4 * i + 3];
        part.trust[k] = confidence[k] * speak;
    });
    record(ctx, "coat.delta.apply", start);
}

void Map::tame(const StageContext &ctx, F &spread, Edges &edges) {
    auto t = Clock::now();
    int n = part.full.count();
    F limited(3 * n);
    each(n, [&](int i) {
        for (int j = 3 * i; j < 3 * i + 3; j++)
            limited[j] = spread[j] * held[i];
    });
    auto softened = part.full.soft(ctx, limited, part.density, .6);
    Pixels pieces(n);
    each(n, [&](int i) {
        Q &p = pieces[i];
        for (int c = 0; c < 3; c++) {
            p[1 + c] = std::log(std::max(softened[3 * i + c] / scale[i], .001f));
            p[0] += p[1 + c];
        }
        p[0] /= 3;
        for (int c = 1; c <= 3; c++)
            p[c] -= p[0];
    });
    if (part.full.part == skin::Head) {
        for (int c = 0; c < 4; c++) {
            F sample;
            sample.reserve(n / 2);
            for (int i = 0; i < n; i++)
                if (known[i])
                    sample.push_back(pieces[i][c]);
            double allowance = c ? .04 : .16;
            edges[c] = {percentile(sample, .01) - allowance, percentile(sample, .99) + allowance};
        }
    }
    each(n, [&](int i) {
        auto &p = pieces[i];
        for (int c = 0; c < 4; c++)
            p[c] = std::clamp(p[c], float(edges[c][0]), float(edges[c][1])) - p[c];
        for (int c = 0; c < 3; c++)
            spread[3 * i + c] *= std::exp((p[0] + p[1 + c]) * held[i]);
    });
    record(ctx, "coat.tame", t);
}

B Map::mend(const StageContext &ctx, int views, Base usual, V tone, Edges &edges) {
    F spread;
    skin::blend(ctx, part, views, {1, 1, 1}, 1., usual, &spread);
    tame(ctx, spread, edges);
    bald = std::move(spread);
    first = false;
    auto start = Clock::now();
    int n = part.full.count();
    D bgr(3 * n);
#if LL_PHOTO_HAIRLINE
    colours.create(1, n, CV_64FC3);
#endif
    each(n, [&](int i) {
        for (int c = 0; c < 3; c++) {
            double blend = bald[3 * i + c] * (1. - hides[i]) + tone[c] * hides[i];
            bgr[3 * i + 2 - c] = std::clamp(blend, .002, 1.);
#if LL_PHOTO_HAIRLINE
            colours.ptr<double>()[3 * i + c] = bgr[3 * i + 2 - c];
#endif
        }
    });
    return encode(ctx, bgr, start);
}

B Map::encode(const StageContext &ctx, const D &bgr, Clock::time_point start) const {
    int n = part.full.count();
    require(std::all_of(bgr.begin(), bgr.end(), [](double x) { return std::isfinite(x); }),
            "invalid coat texture");
    B codes(n * 3), image(3 * skin::Size * skin::Size);
    skin::check(ll_srgb(n, 0, bgr.data(), codes.data()));
    each(skin::Size * skin::Size, [&](int i) {
        int j = part.full.donor[i];
        for (int c = 0; c < 3; c++)
            image[3 * i + c] = codes[3 * j + c];
    });
    record(ctx, "coat.extend", start);
    return image;
}
} // namespace feedback::paint
