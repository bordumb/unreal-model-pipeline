// Project, normalize and blend photo textures in a shared atlas.
#include "atlas.hpp"
#include "chin.hpp"
#include <optional>

namespace skin {
Projection::Projection(const StageContext &ctx, const Layout &layout, const Scene &surf, const Photo &photo,
                       Visibility visible, float *unpadded) {
    auto start = Clock::now();
    int n = layout.count(), w = photo.cam.width, h = photo.cam.height;
    Doubles xy, far;
    match::project(photo.cam, surf.at, xy, far);
    padded.resize(2 * n);
    front.resize(n);
    Floats z(n);
    each(n, [&](int i) {
        if (unpadded) {
            unpadded[2 * i] = float(xy[2 * i]);
            unpadded[2 * i + 1] = float(xy[2 * i + 1]);
        }
        padded[2 * i] = float(xy[2 * i]) + 1;
        padded[2 * i + 1] = float(xy[2 * i + 1]) + 1;
        double dot = 0, len = 0;
        for (int j = 0; j < 3; j++) {
            double d = photo.cam.at[j] - surf.at[3 * i + j];
            dot += d * surf.n[3 * i + j];
            len += d * d;
        }
        front[i] = float(ramp(dot / std::sqrt(std::max(len, 1e-18)), .25, .7));
    });
    record(ctx, "project", start);
#ifdef LL_METAL
    if (layout.gpu)
        samples = layout.gpu->sample(photo, padded);
    else
#endif
    {
        storage.resize(n * Photo::channels);
        Job job{Sample,
                n,
                w + 2,
                h + 2,
                Photo::channels,
                0,
                ctx.library.c_str(),
                {photo.packed.data(), padded.data(), nullptr, nullptr},
                {photo.packed.size() * 4, padded.size() * 4, 0, 0},
                storage.data(),
                storage.size() * 4};
        Timing time{};
        check(ll_dispatch(ctx.device, &job, &time));
        ctx.record("skin.sample", time);
        samples = storage.data();
    }
    start = Clock::now();
    each(n, [&](int i) { z[i] = samples[i * Photo::channels + 3]; });
    clear.resize(n);
    check(visible(n, w, h, xy.data(), far.data(), photo.depth.data(), z.data(), .25, clear.data()));
    record(ctx, "visibility", start);
}

void view(const StageContext &ctx, Part &part, const Mesh &mesh, const Doubles &p, const Doubles &normals,
          const Indices *twins, const Photo &photo, int slot, Floats arrives, Normalization &stats,
          Visibility visible) {
    auto &layout = part.full;
    auto surf = layout.surface(ctx, mesh, p, normals, twins);
    Projection projection(ctx, layout, surf, photo, visible);
    const auto &front = projection.front;
    const auto &clear = projection.clear;
    auto samples = projection.samples;
    int n = layout.count();
    auto start = Clock::now();
    if (layout.part == Head) {
        for (int j = 0; j < 3; j++) {
            Floats good;
            good.reserve(n / 2);
            for (int i = 0; i < n; i++)
                if (layout.bare[i])
                    good.push_back(arrives[3 * i + j]);
            stats.light[j] = percentile(good);
            require(stats.light[j] > 0, "no light on face");
        }
    }
    float *trust = part.trust.data() + n * slot;
    float *colour = part.colour.data() + 3 * n * slot;
    Floats source(3 * n);
    each(n, [&](int i) {
        auto s = &samples[Photo::channels * i];
        float bright = arrives[3 * i] / float(stats.light[0]);
        float x_img = projection.padded[2 * i] - 1.f, y_img = projection.padded[2 * i + 1] - 1.f;
        float margin = std::max(float(2.4 * photo.px), 1.f);
        float border = float(ramp((photo.cam.height - 1.f - y_img) / margin, 0., 1.) *
                             ramp(x_img / (.75f * margin), 0., 1.) *
                             ramp((photo.cam.width - 1.f - x_img) / (.75f * margin), 0., 1.));
        trust[i] = clear[i] && s[4] > .99f ? front[i] * ramp(bright, .35, .65) * border : 0;
        part.mine[n * slot + i] = projection.ownership(slot, i) * border;
        part.theirs[n * slot + i] = s[7];
        if (slot == 1 && layout.part == Head)
            part.brow[i] = clear[i] ? photo.sample_brow(projection.padded[2 * i], projection.padded[2 * i + 1]) * border : 0.f;
        for (int j = 0; j < 3; j++) {
            float d = arrives[3 * i + j] / float(stats.light[j]);
            source[3 * i + j] = s[j] / std::max(d, .35f);
        }
    });
    if (layout.part == Head) {
        Floats ratio;
        for (int i = 0; i < n; i++)
            if (layout.bare[i] && trust[i] > .5f && source[3 * i] > 0) {
                ratio.push_back(source[3 * i + 2] / source[3 * i]);
            }
        stats.own = percentile(ratio, .30);
        require(std::isfinite(stats.own) && stats.own != 1, "invalid skin chromaticity");
    }
    record(ctx, "trust", start);
    auto blurred = layout.soft(ctx, source, surf.near, .2);
    start = Clock::now();
    each(n, [&](int i) {
        float hair = samples[i * Photo::channels + 5] / float(photo.px);
        trust[i] *= hair > .1f;
        float red = blurred[3 * i], blue = blurred[3 * i + 2];
        double shine = .7 * std::clamp((blue - stats.own * red) / (1 - stats.own), 0., double(blue) * .5);
        for (int j = 0; j < 3; j++)
            colour[3 * i + j] = float(source[3 * i + j] - shine);
    });
    record(ctx, "dull", start);
}

RGB exposure(const StageContext &ctx, const Part &head) {
    auto start = Clock::now();
    int n = head.full.count();
    RGB ratio{}, med{}, p90{};
    for (int j = 0; j < 3; j++) {
        Doubles values;
        for (int i = 0; i < n; i++)
            if (head.trust[i] > .5f && head.trust[n + i] > .5f && head.full.bare[i])
                values.push_back(head.colour[3 * i + j] / std::max(head.colour[3 * (n + i) + j], 1e-4f));
        require(values.size() >= 100, "front and side show too little of the same skin to match");
        ratio[j] = percentile(values);
        require(std::isfinite(ratio[j]) && ratio[j] > 0, "invalid exposure");
        for (auto &d : values)
            d = std::abs(d / ratio[j] - 1);
        med[j] = 100 * percentile(values, .5);
        p90[j] = 100 * percentile(values, .9);
    }
    std::printf("%s: front and side give the same skin to within %.1f %.1f %.1f %% (red green blue), 9 of 10 "
                "places %.1f %.1f %.1f %%\n",
                ctx.id.c_str(), med[0], med[1], med[2], p90[0], p90[1], p90[2]);
    record(ctx, "exposure", start);
    return ratio;
}

Bytes blend(const StageContext &ctx, Part &part, int views, const RGB &ratio, double level,
            std::array<float, 3> &usual, Floats *correction) {
    auto start = Clock::now();
    int n = part.full.count();
    Floats trust(n), colour(3 * n);
    each(n, [&](int i) {
        for (int j = 1; j < views; j++) {
            int k = n * j + i;
            for (int c = 0; c < 3; c++)
                part.colour[3 * k + c] *= ratio[c];
        }
        float t0_raw = part.trust[i], m0 = part.mine[i];
        float front_own = std::max(t0_raw, m0);
        float t1_raw = views > 1 ? part.trust[n + i] : 0.f;
        float b = views > 1 ? part.brow[i] : 0.f;
        if (b > 0.f && t1_raw > .50f && front_own > .02f) {
            float *c0 = &part.colour[3 * i], *c1 = &part.colour[3 * (n + i)];
            float lum0 = .2126f * c0[0] + .7152f * c0[1] + .0722f * c0[2];
            float lum1 = .2126f * c1[0] + .7152f * c1[1] + .0722f * c1[2];
            float w_dark = b * float(ramp(t1_raw, .52, .86)) *
                           float(ramp((lum0 - lum1) / std::max(lum0, .02f), .04, .20));
            if (w_dark > 0.f) {
                float mix = .94f * w_dark;
                for (int c = 0; c < 3; c++)
                    c0[c] = c0[c] * (1.f - mix) + c1[c] * mix;
            }
        }
        float lateral = b * float(ramp(.54f - front_own, 0., .24)) * float(ramp(t1_raw, .58, .88));
        for (int j = 0; j < views; j++) {
            int k = n * j + i;
            float release = j == 1 ? lateral : 0.f;
            float t = std::max(part.trust[k], part.mine[k]) * (1.f - part.theirs[k] * (1.f - release));
            if (j == 0)
                t *= 1.f - lateral;
            for (int m = 0; m < views; m++)
                if ((m == 0) != (j == 0))
                    t *= 1.f - part.mine[m * n + i] * (1.f - release);
            if (j)
                t *= 1.f - float(ramp(front_own, .15, .5)) * (1.f - release);
            part.trust[k] = t;
            trust[i] = std::max(trust[i], t);
        }
    });
    record(ctx, "ownership", start);
#ifdef LL_METAL
    if (ctx.device == 1) {
        @autoreleasepool {
            return part.full.gpu->render(part, views, level, usual, correction);
        }
    }
#endif
    constexpr double bands[] = {.06, .15, .4, 1., 2.5};
    Timing t{};
    check(ll_atlas(ctx.device, ctx.library.c_str(), Size, Size, n, part.full.hits.data(), part.density,
                   part.colour.data(), part.trust.data(), views, bands, 5, .15, .03f, nullptr, colour.data(),
                   &t));
    ctx.record("skin.blend", t);
    start = Clock::now();
    if (correction) {
        each(3 * n, [&](int i) { colour[i] = std::clamp(colour[i], .002f, 1.f); });
    } else if (part.full.part == Head ||
               std::count_if(trust.begin(), trust.end(), [](float v) { return v > .5f; }) > 1000) {
        RGB avg{};
        double total = 0;
        for (int i = 0; i < n; i++) {
            double w = trust[i];
            total += w;
            for (int j = 0; j < 3; j++)
                avg[j] += colour[3 * i + j] * w;
        }
        require(total > 0, "no trusted skin");
        for (int j = 0; j < 3; j++)
            usual[j] = float(avg[j] / total);
    }
    record(ctx, "background", start);
    // Keep the original weights for exposure and blending. Fade isolated
    // observations only when spreading into the unobserved UV regions.
    Floats support(n);
    each(n, [&](int i) { support[i] = trust[i] > .03f; });
    support = part.full.soft(ctx, support, part.density, .15);
    each(n, [&](int i) { trust[i] *= ramp(support[i], .45, .95); });
    Floats spread(3 * n);
    check(ll_atlas(ctx.device, ctx.library.c_str(), Size, Size, n, part.full.hits.data(), part.density,
                   colour.data(), trust.data(), 1, nullptr, 0, 0, 0, usual.data(), spread.data(), &t));
    ctx.record("skin.spread", t);
    if (correction) {
        *correction = std::move(spread);
        return {};
    }
    start = Clock::now();
    Doubles linear(3 * n);
    each(n, [&](int i) {
        for (int j = 0; j < 3; j++)
            linear[3 * i + j] = level * spread[3 * i + 2 - j];
    });
    Bytes codes(n * 3), rgb(3 * Size * Size);
    check(ll_srgb(n, 0, linear.data(), codes.data()));
    each(Size * Size, [&](int i) {
        int source = part.full.donor[i];
        for (int j = 0; j < 3; j++)
            rgb[3 * i + j] = codes[3 * source + j];
    });
    record(ctx, "extend", start);
    return rgb;
}

// Prepare both PNGs before publishing either. Each replacement is atomic on
// macOS. A failed second rename exchanges the old first map back into place.
struct Pending {
    Path file, temp;
    bool exists;
    explicit Pending(Path output) : file(std::move(output)) {
        auto type = std::filesystem::symlink_status(file).type();
        exists = type == std::filesystem::file_type::regular;
        require(exists || type == std::filesystem::file_type::not_found, "unsafe skin output path");
        auto name = file.string() + ".tmp-XXXXXX";
        int fd = mkstemp(name.data());
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "cannot stage texture");
        close(fd);
        temp = std::move(name);
    }
    ~Pending() {
        if (!temp.empty())
            unlink(temp.c_str());
    }
    Pending(const Pending &) = delete;
    void publish() const {
        if (renamex_np(temp.c_str(), file.c_str(), exists ? RENAME_SWAP : RENAME_EXCL))
            throw std::system_error(errno, std::generic_category(), "cannot publish " + file.string());
    }
    void undo() {
        if (exists ? renamex_np(temp.c_str(), file.c_str(), RENAME_SWAP) : unlink(file.c_str())) {
            auto fallback = std::move(temp);
            temp.clear();
            throw std::runtime_error("texture rollback failed, preserved backup at " + fallback.string());
        }
    }
};
void run(const StageContext &ctx, Visibility visible) {
    auto start = Clock::now();
    NSDictionary *page = photos(ctx.home), *cams = json(ctx.home / "shape/cameras.json"),
                 *found = json(ctx.home / "light/lamps.json");
    require(cams[@"front"] && cams.count == (cams[@"side"] ? 2 : 1),
            "expected a front camera and optional side camera");
    Pending skinFile(ctx.home / "light/skin.png"), bodyFile(ctx.home / "light/body.png");
    Stand stand(json(ctx.home / "shape/stands.json"));
    Mesh mesh = match::heads("models/heads", true);
    bool side = cams[@"side"] != nil;
    int views = side ? 3 : 1;
    Doubles front = stand.person(ctx.home, "front", mesh);
    if (side) {
        auto twin = match::mirror(Doubles(front.begin() + mesh.mean.size(), front.end()));
        for (int k : twin)
            mesh.twins.push_back(k + int(mesh.mean.size() / 3));
        require(mesh.twins.size() == front.size() / 3, "bad twin map");
    }
    record(ctx, "load", start);
    MetalAtlas *gpu = nullptr;
#ifdef LL_METAL
    std::optional<MetalAtlas> workspace;
    if (ctx.device == 1) {
        start = Clock::now();
        gpu = &workspace.emplace(ctx);
        record(ctx, "atlas.prepare", start);
    }
#endif
    Part head(ctx, mesh, Head, views, front, gpu), body(ctx, mesh, Body, views, front, gpu);
    double level = 0;
    for (int k = 0; k < (side ? 2 : 1); k++) {
        @autoreleasepool {
            NSString *name = k ? @"side" : @"front";
            require(page[name] && found[name], "incomplete skin input");
            auto p = k ? stand.person(ctx.home, "side", mesh) : std::move(front);
            require(!side || mesh.twins.size() == p.size() / 3, "inconsistent posed topology");
            start = Clock::now();
            auto normals = match::normals(p, mesh);
            record(ctx, "normals", start);
            Photo photo(ctx, mesh, p, page[name], match::camera(cams[name]), k == 0, !side);
#ifdef LL_METAL
            if (gpu)
                gpu->bind(photo);
#endif
            if (!k)
                level = .18 / photo.wall;
            std::vector<Scene> small;
            std::vector<const Scene *> scenes;
            for (int t = 0; t <= k; t++)
                for (auto part : {&head, &body})
                    small.push_back(part->small.surface(ctx, mesh, p, normals, t ? &mesh.twins : nullptr));
            for (auto &s : small)
                scenes.push_back(&s);
            auto light = match::light(ctx, found[name], p, mesh, scenes);
            int count = 0;
            for (int t = 0; t <= k; t++) {
                Normalization stats{};
                for (auto part : {&head, &body}) {
                    auto arrives = part->daylight(ctx, small.at(count), light.at(count));
                    view(ctx, *part, mesh, p, normals, t ? &mesh.twins : nullptr, photo, k + t,
                         std::move(arrives), stats, visible);
                    count++;
                }
            }
        }
    }
    RGB ratio = side ? exposure(ctx, head) : RGB{1, 1, 1};
    std::array<float, 3> usual{};
    auto save_part = [&](const std::string &name, Bytes pixels) {
        @autoreleasepool {
            auto t = Clock::now();
            const auto &path = name == "skin" ? skinFile.temp : bodyFile.temp;
            NSData *data = encode_png(Size, Size, pixels.data());
            require(data.length && [data writeToFile:@(path.c_str()) atomically:NO],
                    "cannot stage texture PNG");
            record(ctx, "write." + name, t);
        }
    };
    auto head_rgb = blend(ctx, head, views, ratio, level, usual);
    auto front_points = stand.person(ctx.home, "front", mesh);
    repair_chin(ctx, mesh, head.full, match::camera(cams[@"front"]), front_points, page[@"front"], head_rgb);
    if (side)
        repair_chin(ctx, mesh, head.full, match::camera(cams[@"side"]), stand.person(ctx.home, "side", mesh),
                    page[@"side"], head_rgb, {}, nil, true);
    auto first = std::async(std::launch::async, save_part, "skin", std::move(head_rgb));
    save_part("body", blend(ctx, body, views, ratio, level, usual));
    first.get();
    start = Clock::now();
    skinFile.publish();
    try {
        bodyFile.publish();
    } catch (...) {
        skinFile.undo();
        throw;
    }
    record(ctx, "publish", start);
}
} // namespace skin
void stage_skin(const StageContext &ctx) {
    @autoreleasepool {
        skin::run(ctx, ll_clear);
    }
}
