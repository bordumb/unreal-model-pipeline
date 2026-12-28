// Exercise the pure C++ capture scheduler without editor libraries.
// Offline only. Compile with a regular C++ compiler, no engine libraries.
#include "../../../unreal/Plugins/Likeness/Source/LikenessEditor/Private/LikenessCapturePlan.h"
#include "../../../unreal/Plugins/Likeness/Source/LikenessEditor/Private/LikenessCaptureFiles.h"
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace LikenessCapture;
using Job = Key<std::string>;
void check(bool pass) {
    if (!pass)
        throw std::runtime_error("capture invariant failed");
}
void files() {
    namespace fs = std::filesystem;
    fs::create_directories("out/capture-check");
    char dir[] = "out/capture-check/identity.XXXXXX";
    check(mkdtemp(dir) != nullptr);
    fs::path path = fs::path(dir) / "map.png";
    std::ofstream(path) << "1111";
    const auto stamp = fs::last_write_time(path);
    FileDigest<std::string> entry;
    int reads = 0;
    auto read = [&]() {
        ++reads;
        std::ifstream in(path);
        std::string bytes;
        in >> bytes;
        return bytes;
    };
    auto get = [&]() { return entry.Resolve(path.c_str(), false, read); };
    check(get() && entry.Digest == "1111");
    for (int i = 0; i < 1000; ++i)
        check(get() && entry.Digest == "1111");
    check(reads == (entry.Identity.Cacheable ? 1 : 1001));
    std::cout << "Content reads for 1,001 lookups: " << reads << "\n";
    // Both edits preserve size, path, and original mtime.
    std::ofstream(path) << "2222";
    fs::last_write_time(path, stamp);
    check(get() && entry.Digest == "2222");
    fs::path next = fs::path(dir) / "replacement";
    std::ofstream(next) << "3333";
    fs::last_write_time(next, stamp);
    fs::rename(next, path);
    check(get() && entry.Digest == "3333");
    check(!entry.Resolve(path.c_str(), true, [&]() {
        auto old = read();
        std::ofstream(path) << "changed";
        return old;
    }));
    check(get() && entry.Digest == "changed");
    fs::remove(path);
    check(!get());
    fs::remove(dir);
}
int main() {
    files();
    check(ReuseTexture<std::string>(true, "content one", "content one"));
    check(!ReuseTexture<std::string>(true, "content one", "content two"));
    check(!ReuseTexture<std::string>(false, "content one", "content one"));
    check(!ReuseTexture<std::string>(true, "", ""));
    Plan<std::string> plan;
    Job front{"project",  "session", "person", "revision", "skin+eyes", "front",
              "lighting", 1024,      1536,     30,         true};
    Job side = front;
    side.View = "side";
    side.Scene = "wall2";
    int sequence = 0;
    auto begin = [&](Job job, bool live, bool force = false) {
        return plan.Begin(job, live, std::to_string(++sequence), force);
    };
    auto shot = [&](Job job, Mode mode, bool live = true, bool success = true, bool force = false) {
        check(begin(job, live, force) == mode);
        check(begin(job, live) == Mode::Reject);
        check(!plan.Cancel("stale"));
        check(plan.Begin(job, live, std::to_string(sequence - 1)) == Mode::Reject);
        check(plan.Bind());
        for (int i = 1; i <= job.Wait; ++i) {
            auto expected = i < 4 ? Action::Idle : i == job.Wait ? Action::CaptureAndRead : Action::Capture;
            check(plan.Tick(i) == expected);
        }
        check(plan.Frames == job.Wait - 3);
        check(plan.Finish(success) == success && plan.Valid() == success);
    };
    shot(front, Mode::Cold);
    for (const auto& request : {front, side, front, front})
        shot(request, Mode::Cold, true, true, true);
    shot(side, Mode::Rig);
    shot(front, Mode::Rig);
    // New values on already bound parameters keep the same schema.
    shot(front, Mode::Scene);
    front.Scene = "changed hairlook";
    shot(front, Mode::Rig);
    shot(front, Mode::Scene);
    front.Layout = "no eye overrides";
    shot(front, Mode::Cold);
    front.Project = "another";
    shot(front, Mode::Cold);
    front.Person = "new";
    shot(front, Mode::Cold);
    front.Revision = "new mesh";
    shot(front, Mode::Cold);
    front.Session = "new sequence";
    shot(front, Mode::Cold);
    front.Width *= 2;
    front.Height *= 2;
    shot(front, Mode::Rig);
    front.Wait = 4;
    shot(front, Mode::Scene);
    shot(front, Mode::Cold, false);
    shot(front, Mode::Scene, true, false);
    shot(front, Mode::Cold);
    auto absent = front;
    absent.CanRepose = false;
    shot(absent, Mode::Cold);
    absent.View = "missing";
    shot(absent, Mode::Cold);
    shot(front, Mode::Cold);
    check(begin(front, true) == Mode::Scene && plan.Bind());
    check(plan.Tick(2) == Action::Fail);
    shot(front, Mode::Cold);
    check(begin(front, true) == Mode::Scene);
    plan.Fail();
    shot(front, Mode::Cold);
    front.Wait = 3;
    check(begin(front, true) == Mode::Reject);
    front.Wait = 30;
    front.Width = 0;
    check(begin(front, true) == Mode::Reject);
    std::cout << "Capture scheduling and invalidation passed. No editor operations.\n";
}
