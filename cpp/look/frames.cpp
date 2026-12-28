// Validate fresh studio frames and stage all material outputs before publication.
#include "finish.hpp"
#include "editor.hpp"
#include "core/trace.hpp"
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace feedback {
namespace {
struct Lease {
    int fd;
    explicit Lease(const Path &home) {
        require(fs::is_directory(home) && !fs::is_symlink(home) && !fs::is_symlink(home.parent_path()),
                "invalid capture home");
        fd = open((home / ".capture-lock").c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) {
            if (fd >= 0)
                close(fd);
            throw std::runtime_error("character already in capture or lock unavailable");
        }
    }
    ~Lease() { close(fd); }
};

void regular(const Path &file) {
    require(fs::is_regular_file(file) && !fs::is_symlink(file), "expected a regular capture file");
}

// Foundation dictionaries do not preserve insertion order. The helper
// iterates the view object in file order, so write cameras in action order.
void request(const Path &page, NSDictionary *job, const std::vector<Target> &targets) {
    NSMutableDictionary *rest = [job mutableCopy];
    [rest removeObjectForKey:@"views"];
    NSMutableData *data = [[NSJSONSerialization dataWithJSONObject:rest options:0 error:nullptr] mutableCopy];
    require(data.length > 2, "invalid studio manifest");
    [data setLength:data.length - 1];
    auto append = [&](const string &text) { [data appendBytes:text.data() length:text.size()]; };
    append(",\"views\":{");
    for (size_t i = 0; i < targets.size(); ++i) {
        const auto &v = targets[i];
        append((i ? ",\"" : "\"") + v.name + "\":");
        auto info = object(job[@"views"][@(v.name.c_str())]);
        auto view = [NSJSONSerialization dataWithJSONObject:info options:0 error:nullptr];
        require(view, "invalid view settings");
        [data appendData:view];
    }
    append("}}");
    require([data writeToFile:@(page.c_str()) atomically:YES], "cannot write studio manifest");
}

Path workspace(const StageContext &ctx) {
    const char *run = std::getenv("LIKENESS_RUN_ID");
    require(run && trace::digits(run), "missing capture run id");
    Path root = fs::absolute("out") / ctx.id / "captures";
    require(!fs::is_symlink(root), "invalid capture workspace");
    fs::create_directories(root);
    return root / run;
}

// A stale picture must not make a successful-looking job. Retain the last
// complete set until every new output, including alternate views, is valid.
struct Bridge final : Capture {
    const StageContext &ctx;
    const Path home, dest, pending, work;
    int wait_ms, expected, requested = 0;
    const bool fresh, keep_frames;
    const int scale;
    bool started = false, waiting = false;
    NSData *latest = nil;
    std::set<string> tickets;
    std::set<Path> replaced;
    std::vector<Target> last_targets;
    NSMutableDictionary *last_frames = [NSMutableDictionary dictionary];
    NSMutableArray *jobs = [NSMutableArray array];

    Bridge(const StageContext &ctx, const string &stage, int wait_ms, int expected, const Options &options)
        : Capture(stage), ctx(ctx), home(fs::absolute(ctx.home)), dest(home / "look"),
          pending(dest / ".capture-pending"), work(workspace(ctx)), wait_ms(wait_ms), expected(expected),
          fresh(options.fresh), keep_frames(options.keep_frames), scale(options.times) {
        require(!fs::is_symlink(dest) && !fs::is_symlink(home / "replay"), "invalid capture destination");
        fs::create_directories(dest);
        require(!fs::is_symlink(pending) && !fs::exists(pending),
                "capture is quarantined, inspect look/.capture-pending first");
        require(fs::create_directory(work) && fs::create_directory(work / "previous"),
                "cannot allocate capture workspace");
    }

    void status(NSString *value) const {
        save(
            work / "capture.json", @{
                @"stage" : @(stage.c_str()),
                @"status" : value,
                @"helper" : @"ue.py",
                @"engine_elapsed_ns" : NSNull.null,
                @"jobs" : jobs,
                @"feedback" : report,
                @"updates" : updates,
                @"expected_jobs" : @(expected),
                @"requested_jobs" : @(requested),
                @"fresh" : @(fresh),
                @"keep_frames" : @(keep_frames),
                @"wait_ms" : @(wait_ms)
            });
    }

    void begin() {
        if (!started) {
            require(fs::create_directory(pending), "could not reserve live capture");
            started = true;
            save(
                pending / "owner.json",
                @{@"workspace" : @(work.c_str()),
                  @"stage" : @(stage.c_str())});
        }
    }

    void clear(const Path &file) {
        require(!fs::is_symlink(file), "unexpected symlink at capture output");
        if (fs::exists(file))
            regular(file);
        if (replaced.contains(file)) {
            fs::remove(file);
            return;
        }
        auto backup = work / "previous" / file.filename();
        if (fs::exists(file))
            fs::rename(file, backup);
        replaced.insert(file);
    }

    void release() {
        if (started) {
            fs::remove(pending / "owner.json");
            require(fs::remove(pending), "could not clear capture reservation");
            started = false;
        }
    }

    void rollback(NSString *failed = @"failed") {
        if (!waiting) {
            for (auto &file : replaced) {
                auto original = work / "previous" / file.filename();
                if (fs::exists(original))
                    fs::rename(original, file);
                else
                    fs::remove(file);
            }
            release();
        }
        status(waiting ? @"quarantined" : failed);
    }

    Frames take(NSDictionary *job, const std::vector<Target> &targets, int times) override {
        int64_t start = trace::ns();
        require(!targets.empty() && ++requested <= expected, "unexpected capture request");
        std::vector<string> names;
        for (const auto &t : targets)
            names.push_back(t.name);
        auto folder = work / ("job_" + std::to_string(requested));
        require(fs::create_directory(folder), "capture job already exists");
        NSMutableDictionary *entry =
            [@{@"job" : @(requested),
               @"scale" : @(times),
               @"views" : @(targets.size()),
               @"complete" : @NO} mutableCopy];
        [jobs addObject:entry];
        status(@"running");
        try {
            begin();
            auto manifest = dest / "studio.json";
            if (latest)
                require([latest isEqualToData:skin::read_data(manifest)],
                        "studio request changed between captures");
            clear(manifest);
            // Eyes requests just the front first. Protect all camera outputs
            // before allowing a helper to overwrite even one of them.
            if (requested == 1)
                for (const auto &name : cameras)
                    clear(dest / ("render_" + name + ".png"));
            else
                for (const auto &t : targets)
                    clear(dest / ("render_" + t.name + ".png"));
            last_targets = targets;
            request(manifest, job, targets);
            latest = skin::read_data(manifest);
            require([latest writeToFile:@((folder / "studio.json").c_str()) atomically:YES],
                    "cannot record studio request");
            string ticket = run_helper(ctx, folder, requested, wait_ms, fresh, waiting);
            require(tickets.insert(ticket).second, "duplicate studio ticket");
            waiting = false;
            regular(manifest);
            require([latest isEqualToData:skin::read_data(manifest)],
                    "studio request changed during capture");
            entry[@"ticket"] = @(ticket.c_str());
            Frames frames;
            auto hashes = [NSMutableDictionary dictionary];
            for (const auto &t : targets)
                @autoreleasepool {
                    auto begin = Clock::now();
                    auto output = dest / ("render_" + t.name + ".png");
                    regular(output);
                    auto held = work / "previous" / output.filename();
                    require(!fs::exists(held) || !fs::equivalent(held, output), "stale studio frame");
                    auto data = skin::read_data(output);
                    B &rgb = frames.emplace_back(size_t(t.w) * t.h * 3);
                    skin::decode_png(data, rgb.data(), t.w, t.h, 3);
                    if (keep_frames) {
                        auto copy = folder / (t.name + ".png");
                        require([data writeToFile:@(copy.c_str()) options:NSDataWritingWithoutOverwriting
                                            error:nullptr], "cannot archive studio frame");
                    }
                    hashes[@(t.name.c_str())] = @(digest(data.bytes, data.length).c_str());
                    record(ctx, "capture.frame", begin);
                }
            // A converged studio view can sit out several later passes.
            // It must still be the exact frame whose exposure was accepted.
            if (targets.size() < cameras.size())
                for (const auto &name : cameras) {
                    auto key = @(name.c_str());
                    if (hashes[key])
                        continue;
                    auto path = dest / ("render_" + name + ".png");
                    if (!last_frames[key]) {
                        require(!fs::exists(path) && !fs::is_symlink(path), "unrequested studio frame");
                        continue;
                    }
                    regular(path);
                    auto data = skin::read_data(path);
                    require([last_frames[key] isEqualToString:@(digest(data.bytes, data.length).c_str())],
                            "settled studio frame changed");
                }
            [last_frames addEntriesFromDictionary:hashes];
            entry[@"sha256"] = hashes;
            entry[@"complete"] = @YES;
            status(@"running");
            ctx.record_helper({"capture", ticket, start, trace::ns(), 0, requested, 0, times, names, fresh});
            return frames;
        } catch (...) {
            ctx.record_helper({"capture", {}, start, trace::ns(), 0, requested, 2, times, names, fresh});
            throw;
        }
    }

#if LL_PHOTO_HAIRLINE
    int balances = 0;
    void expect_balance(int pass) override {
        require(stage == "coat" && expected > 1 && pass == balances + 1 && pass <= 2 &&
                    requested == expected - 1 && int(tickets.size()) == requested && expected < INT_MAX,
                "invalid residual capture schedule");
        ++balances;
        ++expected;
    }
#endif
    bool shoulder = false;
    void expect_shoulder() override {
        require(stage == "coat" && expected > 1 && expected < INT_MAX && !shoulder &&
                    requested == expected && int(tickets.size()) == requested && last_targets.size() == 2,
                "invalid shoulder recapture");
        shoulder = true;
        report[@"shoulder_recapture"] = @YES;
        ++expected;
    }

    void expect_exposure(int turn) override {
        require(stage == "studio" && turn == requested && turn >= 1 && turn < 6 &&
                    int(tickets.size()) == requested && expected == requested + int(scale > 1),
                "invalid studio continuation");
        ++expected;
    }

    void finish() const override {
        require(requested == expected && int(tickets.size()) == expected, "incomplete capture plan");
        require(!requested || last_frames.count == cameras.size(), "missing final view");
    }

    void canonical_manifest() const {
        if (!requested)
            return;
        auto page = dest / "studio.json";
        regular(page);
        require([latest isEqualToData:skin::read_data(page)], "studio request changed before publication");
        NSMutableDictionary *plan = [skin::json(page) mutableCopy];
        auto head = @((home / "light/skin.png").c_str());
        auto body = @((home / "light/body.png").c_str());
        plan[@"skin"] =
            @{@"head" : @{@"Basecolor" : head, @"Color_CHEST" : head},
              @"body" : @{@"Basecolor" : body}};
        NSMutableDictionary *views = [object(plan[@"views"]) mutableCopy];
        for (const auto &view : last_targets) {
            NSString *key = @(view.name.c_str());
            NSMutableDictionary *info = [object(views[key]) mutableCopy];
            NSMutableDictionary *wall = [object(info[@"wall"]) mutableCopy];
            wall[@"picture"] = @((dest / ("wall_" + view.name + ".png")).c_str());
            info[@"wall"] = wall;
            if (info[@"mask"] != NSNull.null)
                info[@"mask"] = @((dest / ("mask_" + view.name + ".png")).c_str());
            views[key] = info;
        }
        plan[@"views"] = views;
        request(page, plan, last_targets);
    }

    void publish() {
        finish();
        auto start = Clock::now();
        std::vector<Path> outputs;
        if (stage == "studio")
            outputs.push_back("level.json");
        else if (stage == "eyes")
            outputs.push_back("eyes.json");
        else if (stage == "gloss")
            outputs.push_back("hair.json");
        else if (stage == "coat" && requested > 1)
            outputs = {"shine.json", "mask.json", "light/skin.png", "light/body.png"};
        for (auto &entry : fs::directory_iterator(work)) {
            auto f = entry.path().filename();
            if (f.extension() == ".png" &&
                (f.string().starts_with("wall_") || f.string().starts_with("mask_") ||
                 (stage == "gloss" && f.string().starts_with("locks_"))))
                outputs.push_back(f);
        }
        for (auto &f : outputs)
            regular(work / f);
        begin();
        for (auto &f : outputs) {
            auto target = (f.has_parent_path() ? home : dest) / f;
            clear(target);
            fs::copy_file(work / f, target);
        }
        canonical_manifest();
        record(ctx, "capture.publish", start);
        status(@"complete");
        release();
        // No rollback after release. Retain manifests and frame hashes, not
        // duplicate map pixels and private backups, on a successful run.
        replaced.clear();
        std::error_code error;
        fs::remove_all(work / "previous", error);
        fs::remove_all(work / "light", error);
        for (const auto &f : outputs)
            if (!f.has_parent_path())
                fs::remove(work / f, error);
    }
};
} // namespace

void capture_live(const StageContext &ctx, const string &stage, Treatment treat) {
    @autoreleasepool {
        auto start = Clock::now();
        Options options;
        int wait_ms = 3300000;
        options.parse(ctx, stage != "studio", stage == "gloss", &wait_ms);
        Lease owner(ctx.home);
        record(ctx, "capture.lock", start);
        int jobs = stage == "studio" ? 1 + int(options.times > 1)
                                    : options.rounds + int(stage != "gloss");
        Bridge bridge(ctx, stage, wait_ms, jobs, options);
        bridge.report[@"TIMES"] = @(options.times);
        if (stage != "studio")
            bridge.report[@"ROUNDS"] = @(options.rounds);
        try {
            finish_material(ctx, bridge, bridge.work, bridge.dest, options, treat);
            bridge.publish();
        } catch (StageRejected &) {
            bridge.rollback(@"rejected");
            throw;
        } catch (...) {
            bridge.rollback();
            throw;
        }
    }
}
} // namespace feedback
