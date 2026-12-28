// Isolate the hair-coverage provider and cache each UV-to-camera correspondence.
#include "coat.hpp"
#include "hair/ground.hpp"
#include "photos/matte.hpp"
#if LL_PHOTO_HAIRLINE
#include "photos/guard.hpp"
#include "photos/fringe.hpp"
#include "photos/lower.hpp"
#include "hair/projected.hpp"
#include "hair/coils.hpp"
#endif

namespace feedback::paint {
namespace {
#if LL_PHOTO_HAIRLINE
// The silhouette from a profile cannot tell where the last hanging strands
// stop at the back. Limit inferred backing by the actual neutral tubes.
F rear_support(const hair::Ground &ground) {
    const auto &ctx = ground.ctx;
    auto root = ctx.home / "hair";
    if (!ground.knot || !fs::exists(root / "Hair.glb") || !fs::exists(root / "Nape.glb"))
        return {};
    auto start = Clock::now();
    auto stand = hair::fitted_stand(ctx.home / "shape");
    auto cam = match::camera(@{@"size": @[@960,@1280], @"mid": @[@479.5,@639.5],
                               @"zoom": @8400, @"at": @[@0,@(-210),@174], @"yaw": @180});
    cv::Mat cover = cv::Mat::zeros(cam.height, cam.width, CV_32F);
    for (auto name : {"Hair.glb", "Nape.glb"}) {
        hair::projection::Geometry groom;
        hair::projection::add(groom, stand, root / name);
        hair::D depth;
        match::raster(ctx, cam, groom.mesh, groom.points, depth);
        for (size_t i = 0; i < depth.size(); ++i)
            if (depth[i] < 1e4)
                cover.ptr<float>()[i] = 1;
    }
    cv::GaussianBlur(cover, cover, {}, .14 * cam.zoom / 210.);
    cover.convertTo(cover, CV_64F);
    F support(ground.p.size(), 1);
    each(int(support.size()), [&](int i) {
        auto p = ground.p[i];
        double rear = skin::ramp(-ground.n[i][1], .2, .65);
        if (!rear) return;
        double fraction = hair::Photo::read(cover, hair::seen(cam, p), 1.);
        support[i] = float(1. - rear * (1. - skin::ramp(fraction, .42, .9)));
    });
    record(ctx, "coat.rear_support", start);
    return support;
}
#endif

F scalp(const hair::Ground &ground, const skin::Scene &scene) {
    auto start = Clock::now();
#if LL_PHOTO_HAIRLINE
    const F support = rear_support(ground);
#endif
    hair::Tree tree(ground.held.front().first);
    F zone(scene.at.size() / 3);
    each(int(zone.size()), [&](int i) {
        auto nearest = tree.query<4>(hair::at(scene.at, i));
        if (nearest.d[0] >= .45)
            return;
        double sum = 0;
        for (int j : nearest.ids)
            sum += ground.cover[j];
        double weight = LL_PHOTO_HAIRLINE ? hair::step(nearest.d[0], .45, .12) : 1.;
#if LL_PHOTO_HAIRLINE
        if (!support.empty()) {
            double occupied = 0;
            for (int j : nearest.ids)
                occupied += support[j];
            // Sparse samples within dense hair are not a scalp opening.
            double interior = skin::ramp(sum * .25, .94, .98);
            weight = std::lerp(weight, hair::step(nearest.d[0], .45, .28), interior) * occupied * .25;
        }
#endif
        zone[i] = float(skin::ramp(sum * .25, .7, .97) * weight);
    });
    record(ground.ctx, "coat.scalp", start);
    return zone;
}

skin::Photograph mapped(const View &view, const hair::Photo &frame) {
    int n = view.w * view.h;
    require(view.name == frame.name && view.w == frame.w && view.h == frame.h && frame.cover.isContinuous() &&
                frame.area.isContinuous(),
            "inconsistent coat photo");
    F coverage(n);
    D packed(3 * n);
    each(n, [&](int i) {
        coverage[i] = float(frame.cover.ptr<double>()[i]);
        packed[3 * i] = frame.area.data[i] != 0;
        packed[3 * i + 1] = coverage[i];
    });
    // Keep studio bare pixels measured before this relabelling. Hair uses posed
    // median depth for cleaning, landmarks use head-centre scale.
    auto clean = photo::clean(view.area, coverage, view.w, view.h, frame.near);
    auto at = view.cam.at;
    double scale = view.cam.zoom / std::hypot(at[0], at[1] - 6, at[2] - 172);
    return {std::move(packed), std::move(clean), scale};
}

double mean(const F &x) { return std::accumulate(x.begin(), x.end(), 0.) / x.size(); }
NSString *checksum(const B &labels) {
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(labels.data(), CC_LONG(labels.size()), bytes);
    NSMutableString *hex = [NSMutableString string];
    for (auto value : bytes)
        [hex appendFormat:@"%02x", value];
    return hex;
}
} // namespace

Exposure::Exposure(Studio &s, const match::Mesh &mesh, Map &head, Map &body) {
    const auto &ctx = s.engine.ctx;
    hair::Ground ground(ctx, LL_PHOTO_HAIRLINE);
    tone = ground.tone;
#if LL_PHOTO_HAIRLINE
    const auto traits = hair::GroomTraits(ctx.home).hair;
    const bool coils = traits.pattern == "coily" && !ground.knot && traits.crop_mm <= 0;
#endif
    F zone;
    meters.resize(s.views.size());
    auto clean = [NSMutableDictionary dictionary], near = [NSMutableDictionary dictionary],
         own = [NSMutableDictionary dictionary];
    for (size_t k = 0; k < s.views.size(); k++) {
        @autoreleasepool {
            const auto &view = s.views[k];
            const auto &frame = ground.views.at(k);
            auto t = Clock::now();
            auto prepared = mapped(view, frame);
            clean[view.key] = checksum(prepared.clean);
            near[view.key] = @(view.near);
            record(ctx, "coat.clean", t);
#if LL_PHOTO_HAIRLINE
            auto &camera = views.emplace_back();
            auto split = photo::split(ctx, frame, tone);
            cv::Mat backingGuard;
            auto home = ctx.home / "hair";
            cv::Mat projected;
            if (frame.name == "side" && std::filesystem::is_regular_file(home / "Hair.glb") &&
                std::filesystem::is_regular_file(home / "Nape_side.glb")) {
                auto field = photo::lower_scalp(ctx, ground, frame);
                if (photo::lower_supported(cv::countNonZero(photo::lower_mask(field)), frame.near)) {
                    auto packed = hair::projection::project_mesh(ctx, frame, s.stand, home, "hair.projection.");
                    projected = packed.cover;
                    cv::Mat occupancy;
                    cv::GaussianBlur(projected, occupancy, {}, .115 * frame.near);
                    auto backing = photo::lower_backing(ctx, field, occupancy);
                    // A cap keeps existing partings open. Carry the guard through
                    // the same visibility and UV projection as the paint.
                    cv::min(split.paint, 1. - backing.skin, split.paint);
                    backingGuard = backing.guard;
                }
            }
            if (coils) {
                auto started = Clock::now();
                NSArray *marks = view.page[@"places"][@"marks"][@"at"];
                require([marks isKindOfClass:NSArray.class] && marks.count == 106, "missing eye row for coils");
                double eyes = .5 * ([marks[38][1] doubleValue] + [marks[88][1] doubleValue]);
                if (projected.empty())
                    projected = hair::projection::project_mesh(ctx, frame, s.stand, home, "hair.projection.").cover;
                hair::coil_backing(split.paint, projected, frame.near, eyes);
                record(ctx, "coat.coil_backing." + frame.name, started);
            }
            camera.paint = wisps::footprint(ctx, split.paint, frame.near);
            if (dynamic_cast<Replay *>(&s.capture)) {
                auto save = [&](const char *name, const cv::Mat &v) {
                    Path file = s.look / (name + frame.name);
                    NSData *raw =
                        [NSData dataWithBytesNoCopy:v.data length:v.total() * v.elemSize() freeWhenDone:NO];
                    require([raw writeToFile:@(file.c_str()) atomically:YES], "cannot retain split evidence");
                };
                save("paint-", split.paint);
                save("strands-", split.strands);
                save("filtered-", camera.paint);
            }
            auto before = Clock::now();
            camera.photo = frame.colour;
            frame.area.convertTo(camera.room, CV_32F);
            cv::threshold(camera.room, camera.room, 0, 1, cv::THRESH_BINARY);
            camera.reserved = photo::brow_mask(view.w, view.h, view.page[@"places"], frame.near);
            record(ctx, "coat.brows", before);
            if (!backingGuard.empty())
                cv::max(camera.reserved, backingGuard, camera.reserved);
#endif
            meters[k].set(s.engine, view, prepared.clean);
            own[view.key] = @(meters[k].own);
            skin::Photo photo(ctx, mesh, frame.points, view.page, view.cam, k == 0, s.views.size() == 1,
                              std::move(prepared), false);
#if LL_PHOTO_HAIRLINE
            // Ownership is camera-specific. Reserve the side's own ear or the front's
            // corresponding "theirs" feature before sampling. A single front has no veto.
            auto guard = Clock::now();
            auto *mask = camera.reserved.ptr<float>();
            each(view.w * view.h, [&](int i) {
                int offset=(i/view.w+1)*(view.w+2)+1+i%view.w;
                float ear=photo.packed[skin::Photo::channels*offset+(k==1?6:7)];
                mask[i]=std::max(mask[i],ear);
            });
            record(ctx,"coat.ear_observation",guard);
#endif
#ifdef LL_METAL
            if (head.part.full.gpu)
                head.part.full.gpu->bind(photo);
#endif
            t = Clock::now();
            auto normals = match::normals(frame.points, mesh);
            record(ctx, "coat.normals", t);
            for (int half = 0; half <= int(k); ++half)
                for (auto map : {&head, &body}) {
                    auto surface = map->part.full.surface(ctx, mesh, frame.points, normals,
                                                          half ? &mesh.twins : nullptr);
                    if (!k && map == &head)
                        zone = scalp(ground, surface);
                    map->project(ctx, surface, photo, int(k) + half);
                }
        }
    }
#if LL_PHOTO_HAIRLINE
    head.project_wisps(s.engine, mesh, views, zone);
    body.project_wisps(s.engine, mesh, views, {});
    for (auto &v : views) {
        v.reserved.release();
        v.room.release();
    }
#endif
    usual = head.finish(ctx, zone);
    body.finish(ctx, {});
    report = @{
        @"tone" : array(tone),
        @"usual" : array({usual[0], usual[1], usual[2]}),
        @"known" : @(std::count(head.known.begin(), head.known.end(), 1)),
        @"zone" : @(mean(zone)),
        @"hides" : @[ @(mean(head.hides)), @(mean(body.hides)) ],
        @"near" : near,
        @"own" : own,
        @"clean" : clean
    };
}

void Map::project(const StageContext &ctx, const skin::Scene &surface, const skin::Photo &photo, int slot) {
    float *unpadded = nullptr;
#if LL_PHOTO_HAIRLINE
    auto count = part.full.count();
    require(int(samples.size()) == slot, "misordered coat projections");
    auto &sample = samples.emplace_back(slot == 0 ? 0 : 1, slot == 2, cv::Mat(1, count, CV_32FC2),
                                        cv::Mat(1, count, CV_32F));
    unpadded = sample.xy.ptr<float>();
#endif
    skin::Projection look(ctx, part.full, surface, photo, ll_clear, unpadded);
    auto t = Clock::now();
    xy[slot] = std::move(look.padded);
    int n = part.full.count();
    // Colour restraint uses the visible front feature before confidence weighting.
    if (slot == 0 && part.full.part == skin::Head)
        held.resize(n);
    double half = slot == 2 ? .4 : 1.;
    each(n, [&](int i) {
        int j = slot * n + i;
        const float *a = look.samples + i * skin::Photo::channels;
        double sees = look.clear[i] ? look.front[i] * half : 0;
#if LL_PHOTO_HAIRLINE
        sample.sees.ptr<float>()[i] = look.clear[i] ? look.front[i] : 0;
#else
        double visible = sees * a[0];
        double cube = visible * visible * visible;
        double weight = cube * cube;
        hides[i] += float(weight * a[1]);
        scale[i] += float(weight);
#endif
        float x_img = xy[slot][2 * i] - 1.f, y_img = xy[slot][2 * i + 1] - 1.f;
        float margin = std::max(float(2.4 * photo.px), 1.f);
        float border = float(skin::ramp((photo.cam.height - 1.f - y_img) / margin, 0., 1.) *
                             skin::ramp(x_img / (.75f * margin), 0., 1.) *
                             skin::ramp((photo.cam.width - 1.f - x_img) / (.75f * margin), 0., 1.));
        confidence[j] = a[4] > .99f && a[5] / photo.px > .1 ? float(sees * border) : 0;
        if (part.full.part == skin::Head) {
            if (slot == 0)
                held[i] = look.clear[i] ? a[6] : 0.f;
            else if (slot == 1 && look.clear[i])
                held[i] = std::max(held[i], a[7]);
        }
        part.mine[j] = look.ownership(slot, i) * border;
        part.theirs[j] = a[7];
        if (slot == 1 && part.full.part == skin::Head)
            part.brow[i] = look.clear[i] ? photo.sample_brow(xy[slot][2 * i], xy[slot][2 * i + 1]) * border : 0.f;
    });
    record(ctx, "coat.visibility", t);
}

Base Map::finish(const StageContext &ctx, const F &zone) {
    auto t = Clock::now();
    auto &layout = part.full;
    bool face = layout.part == skin::Head;
    int n = layout.count();
    auto codes = skin::image(file, skin::Size, skin::Size);
    bald.resize(n * 3);
    held.resize(n, 1.f);
    other.resize(n, -1);
    const auto &lut = srgb::table();
    if (face)
        known.resize(n);
    each(n, [&](int i) {
        int k = layout.hits[i], reversed = k ^ (skin::Size - 1);
        for (int j = 0; j < 3; ++j)
            bald[3 * i + j] = float(lut[codes[3 * k + j]]);
        int nearest = layout.donor[reversed];
        if (layout.hits[nearest] == reversed)
            other[i] = nearest;
        if (confidence.size() > size_t(n))
            for (int j = 0; j < 3; j++)
                part.colour[6 * n + 3 * i + j] = float(lut[codes[3 * reversed + j]]);
#if !LL_PHOTO_HAIRLINE
        double sure = scale[i] + 1e-9;
        double value = skin::ramp(hides[i] / sure, .08, 1.) * skin::ramp(sure, 1e-6, 1e-4);
        hides[i] = float(face ? std::max(value, double(zone[i])) : value);
#endif
        if (face) {
            known[i] = layout.bare[i] && confidence[i] > .6f && zone[i] == 0;
            held[i] = (1 - held[i]) * (1 - zone[i]);
        }
    });
    Base usual{};
    if (face) {
        require(std::count(known.begin(), known.end(), 1) > 1000, "too little well-observed bare skin");
        for (int c = 0; c < 3; c++) {
            F seen;
            seen.reserve(n);
            for (int i = 0; i < n; i++)
                if (zone[i] == 0)
                    seen.push_back(bald[3 * i + c]);
            usual[c] = float(percentile(seen));
        }
    }
    // This scalar denominator is invariant from round to round.
    F weights(3 * n);
    each(n, [&](int i) {
        for (int j = 0; j < 3; j++)
            weights[3 * i + j] = held[i];
    });
    auto result = layout.soft(ctx, weights, part.density, .6);
    each(n, [&](int i) { scale[i] = std::max(result[3 * i], 1e-3f); });
    record(ctx, "coat.ownership", t);
    return usual;
}
} // namespace feedback::paint
