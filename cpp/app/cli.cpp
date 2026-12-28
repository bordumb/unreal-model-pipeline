// Time the complete stage boundary, including child setup, waits and failures.
// The Python stage adapters remain available during the native migration.
#include "plan.hpp"
#include "trace.hpp"
#include <thread>
#include <array>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>
#include "journal.hpp"
using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;
using trace::ns;
using trace::Row;
using namespace supervisor;
int main(int argc, char **argv) try {
    const int64_t requested = ns();
    const auto self = executable(argv[0]);
    if (argc == 3 && string(argv[1]) == "recover") {
        valid(argv[2]);
        recover(fs::absolute("out") / argv[2], argv[2]);
        return 0;
    }
    const auto build = self.parent_path();
    if (argc == 2 && string(argv[1]) == "--list-stages")
        return list_stages();
    require(argc >= 3,
            "usage: likeness run ID | stage STEP ID [--tag LABEL] [--backend "
            "cpu|metal|cuda|reference] [--native-only|--adapter] [--allow-editor|--replay-tracker] "
            "[--bun matched|twist] [--retry-of ID] [--timeout-ms N] | likeness recover ID");
    string command = argv[1], step, backend = "cpu", tag = "";
    int at = 2;
    if (command == "_worker")
        return worker(argc, argv, build);
    if (command == "stage") {
        require(argc >= 4, "missing step or ID");
        step = argv[at++];
        valid(step);
    } else
        require(command == "run", "expected stage or run");
    string id = argv[at++];
    valid(id);
    bool allow = false, native_only = false, adapter = false, replay = false, bun_given = false;
    const bool gloss = step == "gloss-live" || step == "gloss-replay";
    string gloss_metal, retry, bun = "matched";
    int64_t timeout_ms = 0;
    vector<string> worker_args;
    while (at < argc) {
        string arg = argv[at++];
        if (arg == "--timeout-ms" && at < argc && !timeout_ms) {
            timeout_ms = trace::number(argv[at++]);
            require(timeout_ms > 0 && timeout_ms <= INT32_MAX, "invalid stage timeout");
#ifdef _WIN32
            throw runtime_error("stage watchdog requires POSIX");
#endif
        } else if (arg == "--retry-of" && at < argc && retry.empty()) {
            retry = argv[at++];
            require(trace::digits(retry) && retry.size() <= 20, "invalid previous run ID");
        } else if (step == "hair" && arg == "--bun" && at < argc && !bun_given) {
            bun = argv[at++];
            bun_given = true;
        } else if (gloss && gloss_metal.empty() && (arg == "GLOSS_METAL=1" || arg == "GLOSS_METAL=0")) {
            gloss_metal = arg.back();
        } else if (arg == "--allow-editor")
            allow = true;
        else if (arg == "--replay-tracker")
            replay = true;
        else if (arg == "--native-only")
            native_only = true;
        else if (arg == "--adapter")
            adapter = true;
        else if (rounds(step) && (arg.starts_with("TIMES=") || arg.starts_with("ROUNDS=") ||
                                  (finish_live(step) && (arg.starts_with("WAIT_MS=") || arg == "FRESH=1")) ||
                                  ((step == "studio-live" || step == "eyes-live") && arg == "KEEP_FRAMES=1"))) {
            worker_args.push_back(arg);
        } else if (step == "score" && (arg == "--view" || arg == "--out" || arg == "--compare")) {
            worker_args.push_back(arg);
            int count = arg == "--view" ? 3 : 1;
            require(at + count <= argc, "incomplete score argument");
            while (count--) {
                require(!string_view(argv[at]).starts_with("--"), "missing score argument");
                worker_args.emplace_back(argv[at++]);
            }
            if (arg == "--compare")
                while (at < argc && !string_view(argv[at]).starts_with("--"))
                    worker_args.emplace_back(argv[at++]);
        } else if (arg == "--tag" && at < argc)
            tag = argv[at++];
        else if (arg == "--backend" && at < argc)
            backend = argv[at++];
        else if (arg == "--plan" && at < argc && string(argv[at++]) == "likeness")
            continue;
        else
            throw invalid_argument("unknown or incomplete argument");
    }
    const bool tagged = !tag.empty();
    const string archive_tag = tag.empty() ? "local_likeness" : tag;
    if (tag.empty())
        tag = "likeness";
    valid(tag);
    require(backend == "metal" || backend == "cuda" || backend == "cpu" || backend == "reference",
            "invalid backend");
    require(!replay || (step == "read" && native_only && !allow),
            "tracker replay requires native-only read without editor permission");
    require(!native_only || (!adapter && backend != "reference"), "conflicting native selection");
    auto epoch = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
    int64_t start = ns();
    auto selected = select_stages(step, backend, native_only, allow, adapter, replay, timeout_ms);
    if (step == "hair") {
        require(bun == "matched" || bun == "twist", "invalid bun mode");
        require(bun == "matched" || selected.front().native, "twist requires native hair");
    }
    if (gloss_metal.empty())
        gloss_metal = "0";
    require(gloss_metal == "0" || backend == "metal", "GLOSS_METAL=1 requires Metal");
    env("LIKENESS_GLOSS_METAL", gloss_metal);
    env("LIKENESS_BUN", bun);
    const bool offline = replay || step.ends_with("-replay") || step == "score" || step == "holdout";
    const char *python = getenv("LIKENESS_PYTHON");
    string exe = python ? python : ".venv_mica/bin/python";
    string uid = to_string(epoch);
    fs::path out = fs::absolute("out") / id, root = out / "runs" / uid;
    recover(out, id);
    int attempt = 1;
    string task = step.empty() ? "run" : step;
    if (!retry.empty()) {
        string prior = line_file(out / "runs" / retry / "summary.json");
        trace::Fields previous(prior);
        trace::Fields delivery(previous.get("delivery"));
        require(previous.get("run_id") == retry && previous.get("id") == id && previous.get("task") == task &&
                    delivery.get("status") != "pending" && delivery.integer("exit_code") != 0,
                "retry requires a failed run of the same stage or plan");
        auto prev = previous.integer("attempt");
        require(prev > 0 && prev < INT32_MAX, "invalid prior attempt");
        attempt = int(prev) + 1;
    }
    fs::create_directories(out / "active");
    require(!fs::is_symlink(out / "active"), "invalid journal root");
    JournalGuard guard(out / "active" / guard_name(uid));
    require(guard.held && fs::create_directories(root), "duplicate run id");
    auto journal = out / "active" / journal_name(uid);
    ostringstream metadata;
    metadata << "{\"run_id\":" << quoted(uid) << ",\"id\":" << quoted(id) << ",\"task\":" << quoted(task)
             << ",\"backend\":" << quoted(backend) << ",\"tag\":" << quoted(tag)
             << ",\"monotonic_origin_ns\":" << start << ",\"utc_origin_ns\":" << epoch
             << ",\"attempt\":" << attempt << ",\"retry_of\":";
    if (retry.empty())
        metadata << "null";
    else
        metadata << quoted(retry);
    if (step == "hair")
        metadata << R"(,"bun":)" << quoted(bun);
    if (gloss)
        metadata << R"(,"gloss_metal":)" << (gloss_metal == "1" ? "true" : "false");
    if (finish_live(step))
        metadata << R"(,"capture_helper":"ue.py","engine_elapsed_ns":null)";
    if (offline)
        metadata << R"(,"offline":true,"engine_invoked":false,"engine_elapsed_ns":null)";
    if (timeout_ms)
        metadata << ",\"timeout_ms\":" << timeout_ms;
    publish(journal, metadata.str() + "}");
    env("LIKENESS_ATTEMPT", to_string(attempt));
    env("LIKENESS_TRACE", root.string());
    env("LIKENESS_ID", id);
    env("LIKENESS_RUN_ID", uid);
    env("LIKENESS_BACKEND", backend == "reference" ? "python" : backend);
    env("PYTHONUNBUFFERED", "1");
    if (!getenv("LIKENESS_BUILD"))
        env("LIKENESS_BUILD", build.string());
    vector<Row> rows;
    ofstream journal_out;
    string boundaries;
    journal_out.exceptions(ios::failbit | ios::badbit);
    journal_out.open(root / "events.jsonl");
    env("LIKENESS_ORIGIN_NS", to_string(start));
    EventLog events{journal_out, boundaries, uid, backend, start, attempt, rows};
    cout << "Plan: likeness, local, " << backend << ", stages";
    for (auto &stage : selected)
        cout << " " << stage.name;
    cout << endl;
    int code = 0;
    for (auto &stage : selected) {
        env("LIKENESS_STEP", stage.name);
        cout << "== stage: " << stage.name << " ==" << endl;
        Row row{stage.name, ns(), 0, 0};
        row.implementation = stage.native ? "native" : "adapter";
        cout << "  implementation " << row.implementation << endl;
        events.record(row, false);
        if (stage.native) {
            vector<string> args{self.string(), "_worker", stage.name, id, backend};
            if (allow)
                args.push_back("--allow-editor");
            if (replay)
                args.push_back("--replay-tracker");
            args.insert(args.end(), worker_args.begin(), worker_args.end());
            code = run(std::move(args), row, timeout_ms);
        } else {
            code = run({exe, "-B", stage.path, id}, row, timeout_ms);
        }
        row.end = ns();
        row.code = code;
        if (code && row.outcome == "completed")
            row.outcome = stage.native && code == 1 ? "rejected" : "failed";
        events.record(row, true);
        rows.push_back(row);
        cout << "  [" << row.name << "] finished in " << human((row.end - row.begin) * 1e-9) << " ("
             << (code ? "FAIL" : "OK") << ")" << endl;
        if (code)
            break;
    }
    auto total = rows.back().end - start;
    journal_out.close();
    trace::Audit audit;
    {
        auto path = root / "events.jsonl";
        ifstream persisted(path);
        string actual((istreambuf_iterator<char>(persisted)), istreambuf_iterator<char>());
        if (persisted.bad() || actual != boundaries) {
            // Preserve the exact observed boundaries for diagnostics, but
            // disqualify a run even if the in-memory journal can repair it.
            cerr << "Telemetry failed: stage journal incomplete\n";
            audit.valid = false;
            audit.unknown_loss = true;
            publish(path, boundaries.substr(0, boundaries.size() - 1));
        }
    }

    try {
        audit.inspect(root, rows, uid, backend, start, attempt);
    } catch (const exception &) {
        cerr << "Telemetry failed: invalid worker stream or missing worker receipt\n";
        audit.valid = false;
        audit.unknown_loss = true;
    }
    string data = summary(rows, total, id, backend, offline);
    string timings = "timings_" + tag + ".json";
    publish(root / timings, data);
    bool report_ok = true;
    try {
        publish(out / timings, data);
    } catch (const exception &) {
        report_ok = false;
        cerr << "Telemetry failed: cannot publish latest report\n";
    }
    ostringstream doc;
    doc << metadata.str() << ",\"elapsed_ns\":" << total << ",\"exit_code\":" << code
        << ",\"telemetry\":" << audit.json(rows, backend, start, total)
        << ",\"request_start_ns\":" << requested << ",\"startup_ns\":" << start - requested
        << ",\"elapsed_2_to_10_ns\":";
    if (rows.size() == plan.size() && !code)
        doc << rows.back().end - rows[1].begin;
    else
        doc << "null";
    doc << ",\"build_type\":" << quoted(LL_BUILD_TYPE) << ",\"compiler\":" << quoted(LL_COMPILER)
        << ",\"cpu_threads\":" << thread::hardware_concurrency() << ",\"timing\":" << data;
    publish(root / "summary.json", doc.str() + ",\"delivery\":{\"status\":\"pending\"}}");
    try {
        if (fs::exists("source-manifest.json")) {
            require(fs::is_regular_file("source-manifest.json"), "invalid source manifest");
            fs::copy_file("source-manifest.json", root / "source-manifest.json");
        }
    } catch (const exception &) {
        report_ok = false;
        cerr << "Telemetry failed: source manifest unavailable\n";
    }
    time_t when = epoch / 1000000000;
    ostringstream config;
    string launch = "likeness " + command + " " + (step.empty() ? string() : step + " ") + id +
                    " --backend " + backend + (tagged ? " --tag " + tag : string()) +
                    (allow    ? " --allow-editor"
                     : replay ? " --replay-tracker"
                              : "") +
                    (native_only ? " --native-only"
                     : adapter   ? " --adapter"
                                 : "");
    if (timeout_ms)
        launch += " --timeout-ms " + to_string(timeout_ms);
    if (!retry.empty())
        launch += " --retry-of " + retry;
    if (rounds(step))
        for (const auto &arg : worker_args) {
            auto pos = arg.find('=') + 1;
            if (pos < arg.size() && arg.size() <= 20 &&
                arg.find_first_not_of("0123456789", pos) == string::npos)
                launch += " " + arg;
        }
    config << "{\"schema_version\":1,\"character\":" << quoted(id);
    if (step == "hair") {
        launch += " --bun " + bun;
        config << R"(,"bun":)" << quoted(bun);
    }
    if (gloss) {
        launch += " GLOSS_METAL=" + gloss_metal;
        config << R"(,"gloss_metal":)" << (gloss_metal == "1" ? "true" : "false");
    }
    if (finish_live(step))
        config << R"(,"capture_helper":"ue.py")";
    config << stage_environment(rows);
    if (step == "score" && !worker_args.empty())
        config << ",\"score_arguments_redacted\":true";
    const auto config_prefix = config.str();
    config.str("");
    config.clear();
    config << ",\"output_label\":" << quoted(archive_tag) << ",\"created_at_utc\":\""
           << put_time(gmtime(&when), "%Y-%m-%dT%H:%M:%SZ") << "\",\"reproduce_command\":" << quoted(launch)
           << ",\"workflow\":{\"profile\":\"likeness\",\"backend\":" << quoted(backend)
           << "},\"timing\":{\"total_s\":" << fixed << setprecision(2) << total * 1e-9
           << ",\"total_human\":" << quoted(human(total * 1e-9)) << "},\"stages_executed\":[";
    for (size_t i = 0; i < rows.size(); i++)
        config << (i ? "," : "") << "{\"stage\":" << quoted(rows[i].name)
               << ",\"elapsed_s\":" << (rows[i].end - rows[i].begin) * 1e-9
               << ",\"ok\":" << (rows[i].code ? "false" : "true") << "}";
    config << "],\"stage_placement\":{";
    for (size_t i = 0; i < rows.size(); i++)
        config << (i ? "," : "") << quoted(rows[i].name) << ":" << quoted(backend);
    config << "},\"files\":[";
    vector<string> files{"config.json"};
    for (auto &file : fs::directory_iterator(root))
        if (file.is_regular_file())
            files.push_back(file.path().filename().string());
    sort(files.begin(), files.end());
    for (size_t i = 0; i < files.size(); i++)
        config << (i ? "," : "") << quoted(files[i]);
    config << "]}";
    auto save_config = [&](bool ok) {
        publish(root / "config.json", config_prefix + ",\"ok\":" + (ok ? "true" : "false") + config.str());
    };
    save_config(!code && report_ok && audit.valid);
    auto home = fs::path("characters") / id;
    if (step == "score" && !fs::exists(home))
        home = out;
    // Keep independent telemetry copies outside the character package tree.
    auto archive = out / "outputs" / (archive_tag + "_" + uid);
    auto finish = [&](const string &status, int result) {
        auto elapsed = ns() - start;
        return doc.str() + ",\"delivery\":{\"status\":\"" + status + "\",\"exit_code\":" + to_string(result) +
               ",\"elapsed_ns\":" + to_string(elapsed) +
               ",\"request_to_delivery_ns\":" + to_string(elapsed + start - requested) +
               ",\"report_archive_ns\":" + to_string(elapsed - total) + "}}";
    };
    if (!code && !report_ok) {
        code = 2;
        publish(root / "summary.json", finish("report_failed", code));
    } else if (!code && !audit.valid) {
        code = 2;
        publish(root / "summary.json", finish("telemetry_failed", code));
    } else if (!code) {
        try {
            require(fs::is_directory(home), "missing character for archive");
            auto pending = archive;
            pending += ".part";
            require(fs::create_directories(pending), "duplicate temporary archive");
            for (const auto &name : files)
                fs::copy_file(root / name, pending / name);
            verify_bundle(root, pending, files);
            require(!fs::exists(archive), "duplicate archive");
            fs::rename(pending, archive);
            // Only the receipt itself is outside the delivery interval.
            auto receipt = finish("ok", 0);
            publish(archive / "summary.json", receipt);
            publish(root / "summary.json", receipt);
            verify_bundle(root, archive, {"summary.json"});
        } catch (const exception &e) {
            cerr << "Archive failed: " << e.what() << "\n";
            code = 2;
            publish(root / "summary.json", finish("archive_failed", code));
        }
    } else {
        publish(root / "summary.json", finish("stage_failed", code));
    }
    if (code && !rows.back().code) {
        // Stage success and delivery failure are independent outcomes.
        save_config(false);
    }
    fs::remove(journal);
    cout << "  saved " << ((report_ok ? out : root) / timings) << "\n  trace " << root << "\n";
    return code;
} catch (const std::exception &e) {
    cerr << "FAILS " << e.what() << "\n";
    return 2;
}
