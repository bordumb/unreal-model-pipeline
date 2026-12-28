// Validate and replay recorded editor requests and RGB frames.
#include "capture.hpp"
#ifdef LL_GLOSS
#include "hair/traits.hpp"
#endif

namespace feedback {
NSDictionary *object(id x) {
    require([x isKindOfClass:NSDictionary.class], "invalid feedback settings");
    return x;
}

NSArray *list(id x, int size) {
    require([x isKindOfClass:NSArray.class] && [x count] == NSUInteger(size), "invalid feedback array");
    return x;
}

double number(id x) {
    require([x isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)x) != CFBooleanGetTypeID() &&
                std::isfinite([x doubleValue]),
            "missing or invalid feedback number");
    return [x doubleValue];
}

V vec(id x) {
    auto a = list(x, 3);
    return {number(a[0]), number(a[1]), number(a[2])};
}

NSArray *array(const V &v) { return @[ @(v[0]), @(v[1]), @(v[2]) ]; }

void save(const Path &p, NSDictionary *doc) {
    require([NSJSONSerialization isValidJSONObject:doc], "nonfinite feedback output");
    auto data = [NSJSONSerialization dataWithJSONObject:doc options:NSJSONWritingPrettyPrinted error:nullptr];
    require([data writeToFile:@(p.c_str()) atomically:YES], "cannot save feedback settings");
}

void Options::parse(const StageContext &ctx, bool rounds_allowed, bool gloss, int *wait_ms) {
    if (gloss) {
        times = 2;
        rounds = 3;
#ifdef LL_GLOSS
        const hair::GroomTraits traits(ctx.home);
        // Two additional probes isolate the bright fibres at fitted base exposure.
        if (traits.hair.pattern == "coily" && traits.hair.gray_ratio > 0)
            rounds += 2;
#endif
    }
    std::set<string> seen;
    for (const auto &arg : ctx.args) {
        auto eq = arg.find('=');
        require(eq != string::npos && seen.insert(arg.substr(0, eq)).second, "duplicate feedback option");
        int n = 0;
        auto [end, error] = std::from_chars(arg.data() + eq + 1, arg.data() + arg.size(), n);
        require(error == std::errc{} && end == arg.data() + arg.size(), "invalid feedback option");
        if (wait_ms && arg == "FRESH=1")
            fresh = true;
        else if (wait_ms && arg == "KEEP_FRAMES=1")
            keep_frames = true;
        else if (wait_ms && arg.starts_with("WAIT_MS=") && n > 0)
            *wait_ms = n;
        else if (!gloss && arg.starts_with("TIMES=") && n > 0)
            times = n;
        else if (rounds_allowed && arg.starts_with("ROUNDS=") && n >= 0 && n < INT_MAX)
            rounds = n;
        else
            throw std::invalid_argument("invalid option for this stage");
    }
}

Replay::Replay(const StageContext &ctx, bool eyes) : Replay(ctx, string(eyes ? "eyes" : "studio")) {}

Replay::Replay(const StageContext &ctx, const string &name)
    : Capture(name), ctx(ctx), root(ctx.home / "replay"), source(root / stage),
      look(root / "results" / (stage + "_" + NSUUID.UUID.UUIDString.UTF8String)) {
    require(!fs::is_symlink(root) && !fs::is_symlink(root / "results") && fs::create_directories(look),
            "invalid feedback output directory");
    jobs = [NSMutableArray array];
    report = [@{
        @"mode" : @"offline_replay",
        @"stage" : @(stage.c_str()),
        @"engine_frames" : NSNull.null,
        @"engine_time_s" : NSNull.null,
        @"engine_status" : @"unavailable: no editor, capture, warm-up or render fences observed",
        @"modeled_settings" : schedule.settings(),
        @"look" : @(look.c_str()),
        @"jobs" : jobs,
        @"updates" : updates
    } mutableCopy];
    if (auto run = std::getenv("LIKENESS_RUN_ID"))
        report[@"run_id"] = @(run);
}

void Replay::publish(NSString *status) {
    report[@"status"] = status;
    report[@"modeled_capture_calls"] = @(schedule.calls);
    report[@"modeled_ticks"] = @(schedule.ticks);
    report[@"modeled_view_count"] = @(schedule.views);
    report[@"requested_jobs"] = @(requested);
    report[@"completed_jobs"] = @(completed);
    report[@"expected_view_frames"] = @(wanted);
    report[@"replayed_frames"] = @(received);
    save(look / "replay.json", report);
    save(root / (stage + "_replay.json"), report);
}

void Replay::execute(bool eyes, const std::function<void()> &run) {
    try {
        publish(@"running");
        options.parse(ctx, eyes, stage == "gloss");
        report[@"TIMES"] = @(options.times);
        if (eyes)
            report[@"ROUNDS"] = @(options.rounds);
        run();
        finish();
        publish(@"complete");
    } catch (StageRejected &) {
        publish(@"rejected");
        throw;
    } catch (...) {
        publish(@"failed");
        throw;
    }
}

void Replay::exact(const Path &directory, std::set<string> names, bool directories) {
    require(!fs::is_symlink(directory) && fs::is_directory(directory), "missing replay directory");
    for (const auto &file : fs::directory_iterator(directory)) {
        require(!file.is_symlink() && (directories ? file.is_directory() : file.is_regular_file()) &&
                    names.erase(file.path().filename().string()) == 1,
                "unexpected replay job or view");
    }
    require(names.empty(), "missing replay job or view");
}

Frames Replay::take(NSDictionary *job, const std::vector<Target> &targets, int times) {
    auto start = Clock::now();
    string name = "job_" + std::to_string(++requested);
    wanted += targets.size();
    auto views = [NSMutableArray array];
    std::set<string> files;
    for (const auto &t : targets) {
        [views addObject:@(t.name.c_str())];
        files.insert(t.name + ".png");
    }
    NSMutableDictionary *entry = [@{
        @"job" : @(requested),
        @"views" : views,
        @"scale" : @(times),
        @"replayed_frames" : @0,
        @"completed" : @NO
    } mutableCopy];
    entry[@"schedule"] = schedule.add(job, views);
    [jobs addObject:entry];
    Frames frames;
    try {
        save(look / (name + ".json"), job);
        save(look / "studio.json", job);
        exact(source / name, files, false);
        for (const auto &t : targets)
            @autoreleasepool {
                auto begin = Clock::now();
                NSData *data = skin::read_data(source / name / (t.name + ".png"));
                require(data.length > 8 && !png_sig_cmp(static_cast<const unsigned char *>(data.bytes), 0, 8),
                        "expected a replay PNG");
                B &rgb = frames.emplace_back(size_t(t.w) * t.h * 3);
                skin::decode_png(data, rgb.data(), t.w, t.h, 3);
                Path dest = look / ("render_" + t.name + ".png");
                require([data writeToFile:@(dest.c_str()) atomically:YES], "could not save replay frame");
                received++;
                entry[@"replayed_frames"] = @(frames.size());
                record(ctx, "capture.replay.frame", begin);
            }
        completed++;
        entry[@"completed"] = @YES;
    } catch (...) {
        record(ctx, "capture.replay.failed", start);
        throw;
    }
    entry[@"replay_ns"] =
        @(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    record(ctx, "capture.replay", start);
    return frames;
}

void Replay::finish() const {
    std::set<string> expected;
    for (int i = 0; i < requested; i++)
        expected.insert("job_" + std::to_string(i + 1));
    exact(source, expected, true);
}
} // namespace feedback
