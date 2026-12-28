// Share settings and feedback between recorded and explicitly queued captures.
#pragma once
#include <bit>
#include "feedback.hpp"
#include "schedule.hpp"
#include <charconv>
#include <set>
#include <cstdlib>
#include <string_view>

namespace feedback {
namespace fs = std::filesystem;
using std::string;

NSDictionary *object(id x);
NSArray *list(id x, int size);
double number(id x);
V vec(id x);
NSArray *array(const V &v);
void save(const Path &p, NSDictionary *doc);
struct Options {
    int times = 1, rounds = 4;
    bool fresh = false, keep_frames = false;
    void parse(const StageContext &ctx, bool rounds_allowed, bool gloss = false, int *wait_ms = nullptr);
};

struct Target {
    string name;
    int w, h;
};
using Frames = std::vector<B>;

// Each capture provider receives the complete job and must return one
// fresh RGB8 frame per target, in order, after its render fence.
struct Capture {
    const string stage;
    std::vector<string> cameras;
    explicit Capture(const string &name) : stage(name) {}
    NSMutableDictionary *report = [NSMutableDictionary dictionary];
    NSMutableArray *updates = [NSMutableArray array];
    virtual ~Capture() = default;
    // Only a measured, unconverged exposure can authorize another 1x job.
    virtual void expect_exposure(int) {}
    // One final paired capture after a confirmed material change.
    virtual void expect_shoulder() {}
    virtual Frames take(NSDictionary *job, const std::vector<Target> &targets, int times) = 0;
    virtual void finish() const = 0;
#if LL_PHOTO_HAIRLINE
    // Schedule one more measured residual pass immediately before handoff.
    virtual void expect_balance(int) {}
#endif
};
struct Replay final : Capture {
    const StageContext &ctx;
    const Path root, source, look;
    Options options;
    Schedule schedule;
    NSMutableArray *jobs;
    int requested = 0, completed = 0;
    int64_t wanted = 0, received = 0;
    explicit Replay(const StageContext &ctx, bool eyes);
    Replay(const StageContext &ctx, const string &name);
    void publish(NSString *status);
    void execute(bool eyes, const std::function<void()> &run);
    static void exact(const Path &directory, std::set<string> names, bool directories);
    Frames take(NSDictionary *job, const std::vector<Target> &targets, int times) override;
    void finish() const override;
};
} // namespace feedback
