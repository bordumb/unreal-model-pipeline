// Keep one geometry and two material maps for every skin and lamp correction.
#include "coat.hpp"
#include "light/chin.hpp"
#if LL_PHOTO_HAIRLINE
#include "light/ear.hpp"
#endif
#include "light/crop.hpp"
#include "light/shoulder.hpp"
#include <opencv2/imgproc.hpp>
#include <optional>

namespace feedback {
namespace {
void snapshot(const Studio &studio, int turn) {
    auto dir = studio.look / ("turn_" + std::to_string(turn));
    require(fs::create_directory(dir), "duplicate coat diagnostic turn");
    // Scratch files are atomically replaced. Retain each generation for an
    // offline pixel audit without copying or decoding large texture maps.
    for (const auto &name : {"skin.png", "body.png"})
        fs::create_hard_link(studio.light / name, dir / name);
    for (const auto &name : {"mask.json", "shine.json"})
        fs::create_hard_link(studio.look / name, dir / name);
    for (const auto &view : studio.views)
        fs::create_hard_link(view.mask, dir / view.mask.filename());
}

void save_map(const StageContext &ctx, Path file, B pixels) {
    @autoreleasepool {
        auto start = Clock::now();
        skin::save(file, skin::Size, skin::Size, pixels.data());
        record(ctx, "coat.save." + file.stem().string(), start);
    }
}
} // namespace

void coat(Studio &studio, int rounds, int times) {
    const auto &ctx = studio.engine.ctx;
    auto replay = dynamic_cast<Replay *>(&studio.capture);
    auto start = Clock::now();
    require(rounds >= 0 && times >= 1 && studio.light != studio.home / "light", "invalid coat workspace");
    bool both = studio.views.size() == 2;
    require(studio.views.size() == (both ? 2 : 1) && studio.views.front().name == "front" &&
                (!both || studio.views.back().name == "side"),
            "expected front then optional side for coat");
    int views = both ? 3 : 1;
    auto mesh = match::heads("models/heads", true);
    auto front = studio.stand.person(studio.home, "front", mesh);
    if (both) {
        require(front.size() >= mesh.mean.size(), "missing posed head");
        auto twin = match::mirror(D(front.begin() + mesh.mean.size(), front.end()));
        for (int i : twin)
            mesh.twins.push_back(i + int(mesh.mean.size() / 3));
        require(mesh.twins.size() == front.size() / 3, "bad coat mirror");
    }
    skin::MetalAtlas *gpu = nullptr;
#ifdef LL_METAL
    std::optional<skin::MetalAtlas> workspace;
    if (ctx.device == 1)
        gpu = &workspace.emplace(ctx);
#endif
    record(ctx, "coat.setup", start);
    paint::Map head(ctx, mesh, skin::Head, views, front, gpu, studio.light);
    paint::Map body(ctx, mesh, skin::Body, views, front, gpu, studio.light);
    B cropped;
    auto file = studio.home / "recipe.json";
    auto recipe = fs::is_regular_file(file) ? skin::json(file) : nil;
    if (rounds > 0 && [recipe[@"hair_traits"][@"crop_mm"] isKindOfClass:NSNumber.class])
        cropped = skin::image(head.file, skin::Size, skin::Size);
    paint::Exposure exposure(studio, mesh, head, body);
    if (replay)
        save(studio.look / "geometry.json", exposure.report);
    for (int turn = 1; turn <= rounds; turn++)
        @autoreleasepool {
            auto frames = studio.shoot(studio.all, 1);
            auto begin = Clock::now();
            auto masks = [NSMutableDictionary dictionary], shines = [NSMutableDictionary dictionary];
            std::printf("%s round %d: bare skin off by ", ctx.id.c_str(), turn);
            for (int k : studio.all) {
                auto &view = studio.views[k];
                std::array<double, 2> spread;
                auto error = exposure.meters[k].error(studio.engine, view, frames[k], studio.look, spread);
                masks[view.key] = @(view.most);
                shines[view.key] = @(view.shine);
                std::printf("%s%s %.1f %% (half), %.1f %% (9 of 10)", k ? ", " : "", view.name.c_str(),
                            100 * spread[0], 100 * spread[1]);
                if (replay)
                    [replay->updates addObject:@{
                        @"turn" : @(turn),
                        @"view" : view.key,
                        @"samples" : @(view.bare.size()),
                        @"spread" : @[ @(spread[0]), @(spread[1]) ],
                        @"shine" : @(view.shine),
                        @"most" : @(view.most)
                    }];
                for (int slot = k; slot <= 2 * k; slot++)
                    for (auto *map : {&head, &body})
                        map->correct(ctx, slot, view, error);
            }
            std::printf("\n");
            std::fflush(stdout);
            save(studio.look / "mask.json", masks);
            save(studio.look / "shine.json", shines);
            paint::Edges range{};
            auto first = std::async(std::launch::async, save_map, std::cref(ctx), head.file,
                                    head.mend(ctx, views, exposure.usual, exposure.tone, range));
            save_map(ctx, body.file, body.mend(ctx, views, exposure.usual, exposure.tone, range));
            first.get();
            if (replay)
                snapshot(studio, turn);
            record(ctx, "coat.round", begin);
        }
#if LL_PHOTO_HAIRLINE
    if (rounds > 0)
        exposure.balance(studio, head, body);
#endif
    if (rounds > 0) {
        const auto &view = studio.views.front();
        auto rgb = skin::image(head.file, skin::Size, skin::Size);
        int changed = 0;
        if (!cropped.empty())
            changed = skin::retain_cropped_skin(ctx, mesh, head.part.full, studio.stand, cropped, rgb);
        changed += skin::repair_chin(ctx, mesh, head.part.full, view.cam, front, view.page, rgb);
        if (both) {
            const auto &side = studio.views.back();
            auto pose = studio.stand.person(studio.home, "side", mesh);
            changed += skin::repair_chin(ctx, mesh, head.part.full, side.cam, pose, side.page, rgb, {}, nil, true);
#if LL_PHOTO_HAIRLINE
            auto begin = Clock::now();
            auto band = skin::repair_ear(ctx, mesh, head.part.full, side.cam, pose, side.page, rgb);
            changed += band.changed;
            std::printf("Lower ear: %d samples, P90 %.1f, %d skin texels adjusted\n", band.samples, band.p90, band.changed);
            record(ctx, "coat.ear", begin);
#endif
        }
        if (changed)
            save_map(ctx, head.file, std::move(rgb));
    }
    auto final = studio.shoot(studio.all, times);
    // Historical replays have no extra capture after the recorded final shot.
    // Use the actual matched live exposure, including all preceding skin edits.
    if (!replay && both && rounds > 0) {
        const auto &side = studio.views.back();
        cv::Mat profile;
        cv::resize(cv::Mat(side.h * times, side.w * times, CV_8UC3, final.back().data()), profile,
                   {side.w, side.h}, 0, 0, cv::INTER_AREA);
        auto rgb = skin::image(head.file, skin::Size, skin::Size);
        auto torso = skin::image(body.file, skin::Size, skin::Size);
        if (skin::correct_shoulder(ctx, mesh, head.part.full, body.part.full, studio.stand, side.cam,
                                   studio.stand.person(studio.home, "side", mesh), side.page, rgb, torso,
                                   profile)) {
            save_map(ctx, head.file, std::move(rgb));
            save_map(ctx, body.file, std::move(torso));
            studio.capture.expect_shoulder();
            final.clear();
            studio.shoot(studio.all, times);
        }
    }
}
} // namespace feedback
