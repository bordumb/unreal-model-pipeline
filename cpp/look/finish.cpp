// Isolate all texture updates until a complete feedback run has been verified.
#include "finish.hpp"
#ifdef LL_COAT
#include "coat.hpp"
#endif
#ifdef LL_GLOSS
#include "gloss.hpp"
#endif

namespace feedback {
void finish_material(const StageContext &ctx, Capture &capture, const Path &look, const Path &initial,
                     const Options &options, Treatment treat) {
    auto start = Clock::now();
    auto light = look / "light";
    require(!fs::is_symlink(ctx.home / "light") && fs::create_directory(light), "invalid lighting folder");
    for (const char *name : {"skin.png", "body.png"}) {
        auto source = ctx.home / "light" / name;
        require(!fs::is_symlink(source) && fs::is_regular_file(source) && fs::copy_file(source, light / name),
                "missing or invalid initial texture");
    }
    record(ctx, "studio.textures", start);
    Studio studio(ctx, look, capture, light, initial);
    for (const auto &view : studio.views)
        if (!view.mask.empty()) {
            auto t = Clock::now();
            require(!fs::is_symlink(view.mask) && fs::is_regular_file(view.mask), "invalid studio mask");
            skin::image(view.mask, view.w, view.h);
            record(ctx, "studio.validate_mask", t);
        }
    // Studio prepares the exposure mesh in its own loop. Eyes only needs the measured iris.
    if (capture.stage == "studio" || capture.stage == "eyes")
        return treat(studio, options);
    start = Clock::now();
    auto mesh = match::heads("models/heads", false);
    auto points = match::read_head(ctx.home / "shape/worn.npy", mesh.mean.size());
    auto normals = match::normals(points, mesh);
    record(ctx, "studio.exposure.mesh", start);
    for (auto &view : studio.views)
        view.prepare(studio.engine, mesh, points, normals, true);
    treat(studio, options);
}

static void run(const StageContext &ctx, const string &stage, Treatment treat) {
    @autoreleasepool {
        Replay replay(ctx, stage);
        replay.execute(true, [&] { finish_material(ctx, replay, replay.look, {}, replay.options, treat); });
    }
}

#ifdef LL_COAT
static void paint_coat(Studio &studio, const Options &options) {
    coat(studio, options.rounds, options.times);
}
#endif
#ifdef LL_GLOSS
static void polish(Studio &studio, const Options &options) { gloss(studio, options.rounds); }
#endif
} // namespace feedback

#ifdef LL_COAT
void stage_coat_replay(const StageContext &ctx) { feedback::run(ctx, "coat", feedback::paint_coat); }
#ifdef LL_EDITOR_CAPTURE
void stage_coat_live(const StageContext &ctx) { feedback::capture_live(ctx, "coat", feedback::paint_coat); }
#endif
#endif
#ifdef LL_GLOSS
void stage_gloss_replay(const StageContext &ctx) { feedback::run(ctx, "gloss", feedback::polish); }
#ifdef LL_EDITOR_CAPTURE
void stage_gloss_live(const StageContext &ctx) { feedback::capture_live(ctx, "gloss", feedback::polish); }
#endif
#endif
