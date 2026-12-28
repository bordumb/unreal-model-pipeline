// Keep full-precision colour between both feedback attempts and extend seam donors only at export.
#include "coat.hpp"
#include "hair/ground.hpp"
namespace feedback::paint {
void Map::project_wisps(Engine &engine, const match::Mesh &mesh, const std::vector<wisps::Camera> &views,
                        const F &zone) {
    cv::Mat scalp;
    if (!zone.empty())
        scalp = cv::Mat(1, int(zone.size()), CV_32F, const_cast<float *>(zone.data()));
    flat = wisps::flat(engine, views, samples, scalp);
    require(flat.hides.total() == hides.size(), "wrong number of hairline texels");
    if (part.full.part == skin::Head) {
        auto start = Clock::now();
        auto &layout = part.full;
        cv::Mat inside = cv::Mat::zeros(layout.size, layout.size, CV_8U);
        each(layout.count(), [&](int i) {
            int f = layout.face[i];
            if (hair::ear_patch(&mesh.uv[6 * f]))
                inside.data[layout.hits[i]] = 1;
        });
        auto weight = wisps::ear_distance(inside, part.density);
        each(layout.count(), [&](int i) {
            double free = weight.ptr<float>()[layout.hits[i]];
            flat.hides.ptr<double>()[i] *= free;
            auto &guard = flat.reserved.ptr<double>()[i];
            guard = std::max(guard, 1. - free);
        });
        record(engine.ctx, "coat.ear_guard", start);
    }
    each(int(hides.size()), [&](int i) { hides[i] = float(flat.hides.ptr<double>()[i]); });
}

void Exposure::balance(Studio &studio, Map &head, Map &body) {
    auto &ctx = studio.engine.ctx;
    auto replay = dynamic_cast<Replay *>(&studio.capture);
    double previous = std::numeric_limits<double>::infinity();
    for (int attempt = 1; attempt <= 2; attempt++)
        @autoreleasepool {
            studio.capture.expect_balance(attempt);
            auto frames = studio.shoot(studio.all, 1);
            auto start = Clock::now();
            auto &lut = srgb::table();
            for (int k : studio.all) {
                auto &target = views[k];
                target.render.create(target.photo.size(), CV_64FC3);
                each(int(frames[k].size()),
                     [&](int i) { target.render.ptr<double>()[i] = lut[frames[k][i]]; });
            }
            record(ctx, "coat.wisp_frame", start);
            auto change = wisps::score(studio.engine, views, previous);
            if (replay)
                [replay->updates addObject:@{
                    @"balance" : @(attempt),
                    @"score" : @(change.score),
                    @"accepted" : @(change.updated)
                }];
            if (!change.updated)
                break;
            previous = change.score;
            auto directory = studio.look / ("balance_" + std::to_string(attempt));
            if (replay)
                require(fs::create_directory(directory), "duplicate balance diagnostic");
            for (auto *map : {&head, &body}) {
                wisps::balance(studio.engine, map->samples, map->flat, change, map->colours);
                start = Clock::now();
                auto n = map->part.full.count();
                D bgr(3 * n);
                each(n, [&](int i) {
                    for (int c = 0; c < 3; c++)
                        bgr[3 * i + 2 - c] = map->colours.ptr<double>()[3 * i + c];
                });
                auto image = map->encode(ctx, bgr, start);
                start = Clock::now();
                skin::save(map->file, skin::Size, skin::Size, image.data());
                if (replay)
                    fs::create_hard_link(map->file, directory / map->file.filename());
                record(ctx, "coat.balance_save." + map->file.stem().string(), start);
            }
        }
}
} // namespace feedback::paint
