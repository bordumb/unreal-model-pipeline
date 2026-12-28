// Keep stage order, replay restrictions and worker dispatch together.
#include "plan.hpp"
#include "journal.hpp"
#include <iostream>
namespace supervisor {
using namespace std;
const vector<Stage> plan = {
    {"check", "scripts/check_photos.py", false},     {"read", "src/likeness/photos/read.py", true},
    {"solve", "src/likeness/shape/solve.py", false}, {"match", "src/likeness/light/match.py", false},
    {"wear", "src/likeness/shape/wear.py", true},    {"pose", "src/likeness/shape/pose.py", true},
    {"skin", "src/likeness/light/skin.py", false},   {"studio", "src/likeness/look/studio.py", true},
    {"coat", "src/likeness/look/coat.py", true},     {"eyes", "src/likeness/look/eyes.py", true},
};
int list_stages() {
    for (auto &s : plan)
        cout << s.name << " "
             << (lookup_stage(s.name) ? (s.name == "read" ? "native-replay" : "native") : "adapter")
             << (s.editor ? " editor" : " offline") << "\n";
    for (auto name : {"hair", "lashes"})
        cout << name << " " << (lookup_stage(name) ? "native" : "adapter") << " offline\n";
    for (auto name : {"holdout", "pose-replay", "score", "wear-replay", "studio-replay", "eyes-replay", "coat-replay",
                      "gloss-replay"})
        if (lookup_stage(name))
            cout << name << " native offline\n";
    for (auto name : {"studio-live", "eyes-live", "coat-live", "gloss-live"})
        if (lookup_stage(name))
            cout << name << " native+ue.py editor\n";
    return 0;
}
bool finish_live(const string &step) {
    return step == "studio-live" || step == "eyes-live" || step == "coat-live" || step == "gloss-live";
}
bool rounds(const string &step) {
    return finish_live(step) || step == "coat-replay" || step == "gloss-replay" || step == "eyes-replay" ||
           step == "studio-replay" || step == "wear-replay";
}
vector<Stage> select_stages(const string &step, const string &backend, bool native_only, bool allow,
                            bool adapter, bool replay, int64_t timeout_ms) {
    vector<Stage> selected;
    for (auto &stage : plan)
        if (step.empty() || step == stage.name)
            selected.push_back(stage);
    if (step == "hair" || step == "lashes")
        selected.push_back(
            {step, "src/likeness/hair/" + string(step == "hair" ? "comb" : "lashes") + ".py", false});
    if (finish_live(step)) {
        require(allow && !native_only && !adapter && backend != "reference" && lookup_stage(step),
                "live capture requires a compiled live stage and --allow-editor");
        selected.push_back({step, "", true});
    }
    if (step == "coat-replay" || step == "gloss-replay" || step == "pose-replay" || step == "wear-replay" ||
        step == "eyes-replay" || step == "studio-replay" || step == "score" || step == "holdout") {
        require(native_only && !allow, "offline replay requires --native-only without editor permission");
        selected.push_back({step, "", false});
    }
    require(!selected.empty(), "unknown step");
    for (const auto &stage : selected)
        require(!stage.editor || allow || (replay && stage.name == "read"),
                "editor operations disabled by default");
    require(!timeout_ms || !allow, "watchdog is for offline workers only");
    for (auto &stage : selected) {
        stage.native = !adapter && backend != "reference" && (stage.name != "read" || replay) &&
                       lookup_stage(stage.name);
        if (!stage.native && native_only)
            throw runtime_error("native stage unavailable: " + stage.name);
        if (!stage.native && !fs::is_regular_file(stage.path))
            throw runtime_error("missing stage adapter " + stage.path);
    }
    return selected;
}
int worker(int argc, char **argv, const std::filesystem::path &build) {
    require(argc >= 5, "invalid worker invocation");
    string name = argv[2], id = argv[3];
    require(name.find('_') == string::npos, "expected canonical stage name");
    bool replay = argc == 6 && string(argv[5]) == "--replay-tracker" && name == "read";
    bool live = finish_live(name);
    bool permission = argc >= 6 && string(argv[5]) == "--allow-editor";
    require(!live || permission, "missing live capture permission");
    bool extra_args = name == "score" || rounds(name);
    require(argc == 5 || extra_args || replay || (argc == 6 && permission), "invalid worker command");
    if (string(argv[2]) == "read")
        require(replay, "read worker only supports tracker replay");
    valid(name);
    valid(id);
    for (const auto &s : plan)
        require(s.name != name || !s.editor || argc == 6, "editor operations disabled by default");
    return native_worker(lookup_stage(name), name, id, argv[4], build,
                         extra_args ? vector<string>(argv + (live ? 6 : 5), argv + argc) : vector<string>{});
}
} // namespace supervisor
