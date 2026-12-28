// Fit exposure and lighting feedback from queued or recorded frames.
#include "finish.hpp"

namespace feedback {
static void expose(Studio &studio, const Options &options) {
    const auto &ctx = studio.engine.ctx;
    auto &capture = studio.capture;
    auto start = Clock::now();
    auto mesh = match::heads("models/heads", false);
    auto points = match::read_head(ctx.home / "shape/worn.npy", mesh.mean.size());
    auto norms = match::normals(points, mesh);
    record(ctx, "studio.exposure.mesh", start);
    for (auto &view : studio.views)
        view.prepare(studio.engine, mesh, points, norms);
    I todo = studio.all;
    for (int turn = 1; turn <= 6; turn++)
        @autoreleasepool {
            auto frames = studio.shoot(todo, 1);
            I next;
            for (size_t i = 0; i < todo.size(); i++) {
                auto &view = studio.views[todo[i]];
                auto ours = studio.engine.smoothed(frames[i], view.w, view.h);
                auto [ratio, spread] = studio.engine.exposure(view.target, ours, view.bare);
                std::printf("%s %s: the photo's skin is %.3f %.3f %.3f times the picture's (red green blue); "
                            "apart from that half the places are within %.1f %%, 9 of 10 within %.1f %%\n",
                            ctx.id.c_str(), view.name.c_str(), ratio[0], ratio[1], ratio[2], 100 * spread[0],
                            100 * spread[1]);
                bool close =
                    std::all_of(ratio.begin(), ratio.end(), [](double r) { return std::abs(r - 1) < .02; });
                if (!close) {
                    next.push_back(todo[i]);
                    for (int j = 0; j < 3; j++)
                        view.level[j] *= ratio[j];
                }
                [capture.updates addObject:@{
                    @"turn" : @(turn),
                    @"view" : view.key,
                    @"samples" : @(view.bare.size()),
                    @"ratio" : array(ratio),
                    @"spread" : @[ @(spread[0]), @(spread[1]) ],
                    @"close" : @(close),
                    @"level" : array(view.level)
                }];
            }
            auto levels = [NSMutableDictionary dictionary];
            for (auto &view : studio.views)
                levels[view.key] = array(view.level);
            save(studio.look / "level.json", levels);
            if (next.empty()) {
                if (options.times > 1)
                    studio.shoot(studio.all, options.times);
                return;
            }
            if (turn < 6)
                capture.expect_exposure(turn);
            todo = std::move(next);
        }
    std::fprintf(stderr, "%s: the light of", ctx.id.c_str());
    for (int i : todo)
        std::fprintf(stderr, " %s", studio.views[i].name.c_str());
    std::fprintf(stderr, " could not be matched in 6 pictures\n");
    throw StageRejected{};
}
} // namespace feedback

void stage_studio_replay(const StageContext &ctx) {
    @autoreleasepool {
        feedback::Replay replay(ctx, false);
        replay.execute(false, [&] {
            feedback::Studio studio(ctx, replay.look, replay);
            feedback::expose(studio, replay.options);
        });
    }
}

#ifdef LL_EDITOR_CAPTURE
void stage_studio_live(const StageContext &ctx) { feedback::capture_live(ctx, "studio", feedback::expose); }
#endif
