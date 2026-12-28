// Replay preset selection and iterative head conformation.
#include "conformation.hpp"
#include <charconv>

namespace wear {
static int turns(const StageContext &ctx) {
    if (ctx.args.empty())
        return 1;
    require(ctx.args.size() == 1 && ctx.args.front().starts_with("TIMES="), "expected TIMES for wear");
    auto &arg = ctx.args.front();
    int times = 0;
    auto end = arg.data() + arg.size();
    auto result = std::from_chars(arg.data() + 6, end, times);
    require(result.ec == std::errc{} && result.ptr == end && times >= 1 && times < INT_MAX,
            "invalid wear TIMES");
    return times;
}

static void run(const StageContext &ctx) {
    auto t = Clock::now();
    require(std::getenv("LIKENESS_STEP") && std::string_view(std::getenv("LIKENESS_STEP")) == "wear-replay",
            "offline wear replay only");
    int count = turns(ctx);
    NSString *preset = @"Ada";
    Replay bridge(ctx, preset);
    auto shape = ctx.home / "shape", models = ctx.home.parent_path().parent_path() / "models/heads";
    auto stock_path = models / "Ada.bin";
    auto recipe_path = ctx.home / "recipe.json";
    auto recipe = skin::json(recipe_path);
    bridge.verify_input(recipe_path);
    bridge.verify_input(shape / "head.npy");
    bridge.verify_input(stock_path);
    auto mesh = match::heads(models, false);
    auto stock = positions(skin::read_data(stock_path), mesh.mean.size());
    auto solved = match::read_head(shape / "head.npy", stock.size());
    auto triangles = binary<int>(models / "body_faces.bin");
    require(!triangles.empty() && triangles.size() % 3 == 0, "invalid body topology");
    auto [low, high] = std::minmax_element(triangles.begin(), triangles.end());
    require(*low == 0 && *high < INT_MAX / 3, "bad body indices");
    note(ctx, "wear.load", t);
    t = Clock::now();
    auto [here, torso] = bridge.prepare(recipe, preset, stock.size(), 3 * size_t(*high + 1));
    note(ctx, "wear.body_replay", t);
    auto goal = fit(ctx, mesh, stock, here, solved);
    F asked(goal.wanted.begin(), goal.wanted.begin() + columns), now;
    auto stats = [NSMutableArray array];
    for (int turn = 1; turn <= count; ++turn)
        @autoreleasepool {
            t = Clock::now();
            now = bridge.take(turn, asked, stock.size());
            note(ctx, "wear.shape_replay", t);
            t = Clock::now();
            [stats addObject:feedback(goal, now, asked, turn)];
            note(ctx, "wear.feedback", t);
        }
    t = Clock::now();
    bridge.verify(count, now);
    note(ctx, "wear.reload_replay", t);
    t = Clock::now();
    Stand st(goal.page);
    auto worn = npy(st, now);
    note(ctx, "wear.inverse", t);
    t = Clock::now();
    save(
        bridge.trace / "wear.json", @{
            @"version" : @1,
            @"offline" : @YES,
            @"device" : @"CPU/Accelerate",
            @"requests" : bridge.requests,
            @"turns" : stats,
            @"preset_max_mm" : @(goal.worst_mm)
        });
    write(shape / "preset.bin", bytes(here));
    write(shape / "body.bin", bytes(torso));
    write(shape / "face.bin", bytes(goal.face));
    write(shape / "wanted.bin", bytes(goal.wanted));
    write(shape / "worn.bin", bytes(now));
    write(shape / "worn.npy", worn);
    save(shape / "stands.json", goal.page);
    note(ctx, "wear.publish", t);
    std::printf("%s: head %.3f times Epic's size, %.1f cm higher; offline wear replay only\n", ctx.id.c_str(),
                st.scale, st.end[2] - st.start[2]);
}
} // namespace wear
void stage_wear_replay(const StageContext &ctx) { wear::run(ctx); }
