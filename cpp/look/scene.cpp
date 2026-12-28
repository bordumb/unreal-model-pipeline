// Configure cameras, lighting and skin responses for studio feedback.
#include "scene.hpp"
#include "core/photometry.hpp"
#include "photos/hair_islands.hpp"

namespace feedback {
static constexpr double shadow_lift = .0024;
skin::Stand load_stand(const Path &file) {
    auto settings = skin::json(file);
    number(settings[@"scale"]);
    vec(settings[@"start"]);
    vec(settings[@"end"]);
    for (id row in list(settings[@"turn"], 3))
        vec(row);
    return skin::Stand(settings);
}

V unit(const V &v) {
    double length = std::hypot(v[0], v[1], v[2]);
    require(length > 0 && std::isfinite(length), "bad camera vector");
    return {v[0] / length, v[1] / length, v[2] / length};
}

V direction(const skin::Stand &s, const V &v) {
    V result{}, norm = unit(v);
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
            result[j] += s.turn[i][j] * norm[i];
    return result;
}

bool dark_wall(const B &photo, const B &area) {
    std::array<int, 256> bins{};
    int count = 0;
    for (size_t k = 0; k < area.size(); k++)
        if (area[k] == 0) {
            for (int j = 0; j < 3; j++)
                bins[photo[3 * k + j]]++;
            count += 3;
        }
    require(count, "missing visible wall");
    auto value = [&](int rank) {
        for (int i = 0; i < 256; i++)
            if ((rank -= bins[i]) < 0)
                return linear(i);
        return 0.;
    };
    return (value(count / 2) + value((count - 1) / 2)) * .5 < .01;
}

View::View(const Path &home, NSString *key, NSDictionary *cameras, NSDictionary *pages, NSDictionary *lamps,
           const Path &settings, const Path &look, Engine &engine)
    : name(key.UTF8String), key(key), page(object(pages[key])), found(object(lamps[key])),
      cam(match::camera(cameras[key])), w(cam.width), h(cam.height) {
    auto begin = Clock::now();
    require(w >= 2 && h >= 2 && name.size() == [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding] &&
                !name.empty() &&
                name.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-") ==
                    string::npos,
            "invalid camera name or dimensions");
    photo = skin::image(skin::input_path(home, page[@"photo"]), w, h);
    area = skin::image(skin::input_path(home, page[@"areas"]), w, h, 1);
    ::photo::resolve_hair_islands(area, photo, cam);
    wall = look / ("wall_" + name + ".png");
    mask = settings / ("mask_" + name + ".png");
    if (fs::exists(mask))
        most = number(skin::json(settings / "mask.json")[key]);
    else
        mask.clear();
    if (fs::exists(settings / "shine.json"))
        shine = number(skin::json(settings / "shine.json")[key]);
    if (fs::exists(settings / "level.json"))
        level = vec(skin::json(settings / "level.json")[key]);
    require(most > 0 && shine >= 0 && *std::min_element(level.begin(), level.end()) > 0,
            "invalid studio settings");
    dark = dark_wall(photo, area);
    record(engine.ctx, "studio.load_view", begin);
    wall_image(engine, wall, photo, area, w, h);
}

void View::prepare(Engine &engine, const match::Mesh &mesh, const D &points, const D &normals, bool finish) {
    D depth, weights;
    std::vector<int64_t> faces;
    match::raster(engine.ctx, cam, mesh, points, depth, &faces, &weights);
    auto start = Clock::now();
    if (finish) {
        D scale;
        for (int i = 0; i < w * h; ++i)
            if (faces[i] >= 0)
                scale.push_back(cam.zoom / depth[i]);
        near = photometry::median(scale, "no visible face");
        require(std::isfinite(near) && near > 0, "invalid image scale");
    }
    B mask(w * h);
    for (int i = 0; i < w * h; i++)
        mask[i] = area[i] == 1;
    mask = skin::erode(mask, w, h, 4);
    each(w * h, [&](int k) {
        if (!mask[k])
            return;
        mask[k] = 0;
        int f = int(faces[k]);
        auto b = weights.data() + 3 * k;
        if (f < 0 || !match::bare(mesh, f, b))
            return;
        V n{}, way = cam.at;
        for (int i = 0; i < 3; i++) {
            int ix = 3 * mesh.faces[3 * f + i];
            for (int j = 0; j < 3; j++) {
                n[j] += b[i] * normals[ix + j];
                way[j] -= b[i] * points[ix + j];
            }
        }
        auto dot = [](const V &a, const V &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        mask[k] = dot(n, way) > .7 * std::sqrt(dot(n, n) * dot(way, way));
    });
    for (int i = 0; i < w * h; i++)
        if (mask[i])
            bare.push_back(i);
    require(!bare.empty(), "no bare skin for exposure");
    record(engine.ctx, "studio.exposure.mask", start);
    if (!finish)
        target = engine.smoothed(photo, w, h);
}

NSDictionary *View::description(const skin::Stand &stand, int times) const {
    const auto &a = cam.axes;
    V ahead{}, up{};
    double half = .5 / cam.zoom;
    for (int i = 0; i < 3; i++) {
        ahead[i] = a[6 + i] - half * a[i] - half * a[3 + i];
        up[i] = -a[3 + i] - half * a[6 + i];
    }
    V colour = level;
    for (auto &v : colour)
        v *= most;
    double top = *std::max_element(colour.begin(), colour.end());
    for (auto &v : colour) {
        v /= top;
        v = std::floor((v <= .0031308 ? v * 12.92 : 1.055 * std::pow(v, 1 / 2.4) - .055) * 255 + .5) / 255.;
    }
    auto lights = [NSMutableDictionary dictionary];
    auto lamps = object(found[@"lamps"]);
    for (NSString *name in lamps) {
        auto source = object(lamps[name]);
        auto size = list(source[@"size"], 2);
        lights[name] = @{
            @"at" : array(stand.there(vec(source[@"at"]))),
            @"to" : array(stand.there(vec(source[@"to"]))),
            @"size" : @[ @(number(size[0]) * stand.scale), @(number(size[1]) * stand.scale) ],
            @"strength" : @(number(source[@"strength"]) * (stand.scale * stand.scale) * top),
            @"colour" : array(colour),
            @"shine" : @(shine)
        };
    }
    double sky = 34 * number(found[@"sky"]) * ((level[0] + level[1] + level[2]) / 3.);
    return @{
        @"at" : array(stand.there(cam.at)),
        @"ahead" : array(direction(stand, ahead)),
        @"up" : array(direction(stand, up)),
        @"zoom" : @(cam.zoom),
        @"size" : @[ @(w), @(h) ],
        @"lamps" : lights,
        @"sky" : @(sky),
        @"middle" : @(stand.there({0, 6, 172})[2]),
        @"mask" : mask.empty() ? (id)NSNull.null : @(mask.c_str()),
        @"times" : @(times),
        @"wall" :
            @{@"picture" : @(wall.c_str()), @"times" : @(dark ? .33 : 1.), @"plus" : @(dark ? shadow_lift : 0.)}
    };
}

Studio::Studio(const StageContext &ctx, const Path &look, Capture &capture, const Path &textures,
               const Path &initial)
    : engine(ctx), home(fs::absolute(ctx.home)), look(fs::absolute(look)),
      settings(!initial.empty()                      ? fs::absolute(initial)
               : fs::exists(home / "replay/initial") ? home / "replay/initial"
                                                     : home / "look"),
      light(textures.empty() ? home / "light" : fs::absolute(textures)), capture(capture),
      stand(load_stand(home / "shape/stands.json")) {
    auto ordered = [NSMutableArray<NSString *> array];
    auto cams = match::ordered_json(home / "shape/cameras.json", ordered);
    require(cams[@"front"] && ordered.count == cams.count, "missing front camera");
    auto page = skin::photos(home);
    auto lamps = skin::json(home / "light/lamps.json");
    if (fs::exists(settings / "eyes.json"))
        eyes = skin::json(settings / "eyes.json");
    views.reserve(ordered.count);
    for (NSString *key in ordered)
        @autoreleasepool {
            all.push_back(int(views.size()));
            views.emplace_back(home, key, cams, page, lamps, settings, this->look, engine);
            capture.cameras.push_back(views.back().name);
        }
}

Frames Studio::shoot(const I &selected, int times, NSArray *hair, NSDictionary *hairlook) {
    auto start = Clock::now();
    auto plan = [NSMutableDictionary dictionary];
    std::vector<Target> targets;
    for (int i : selected) {
        const auto &v = views[i];
        require(times <= INT_MAX / std::max(v.w, v.h) && int64_t(v.w * times) * (v.h * times) <= INT_MAX / 3,
                "replay scale exceeds image bounds");
        targets.push_back({v.name, v.w * times, v.h * times});
        plan[v.key] = v.description(stand, times);
    }
    auto head = @((light / "skin.png").c_str());
    auto body = @((light / "body.png").c_str());
    NSMutableDictionary *job = [@{
        @"views" : plan,
        @"skin" : @{@"head" : @{@"Basecolor" : head, @"Color_CHEST" : head}, @"body" : @{@"Basecolor" : body}}
    } mutableCopy];
    if (eyes)
        job[@"eyes"] = eyes;
    if (hair) {
        require(hairlook, "missing hair material");
        job[@"hair"] = hair;
        // The shadow correction belongs to studio captures only. Never persist it in hair.json.
        bool per_view = false;
        for (id value in hairlook.allValues)
            per_view |= [value isKindOfClass:NSDictionary.class];
        auto corrected = [](NSDictionary *settings) {
            auto copy = [@{@"ShadowLift" : @(shadow_lift)} mutableCopy];
            if (settings)
                [copy addEntriesFromDictionary:settings];
            return [copy copy];
        };
        if (hair.count && per_view) {
            auto by_view = [NSMutableDictionary dictionary];
            for (NSString *key in plan)
                by_view[key] = corrected(hairlook[key] ?: hairlook[@"any"]);
            job[@"hairlook"] = by_view;
        } else {
            job[@"hairlook"] = hair.count ? corrected(hairlook) : hairlook;
        }
    }
    record(engine.ctx, "studio.plan", start);
    auto frames = capture.take(job, targets, times);
    require(frames.size() == targets.size(), "capture frame count mismatch");
    for (size_t i = 0; i < frames.size(); i++)
        require(frames[i].size() == size_t(targets[i].w) * targets[i].h * 3, "capture frame size mismatch");
    return frames;
}
} // namespace feedback
