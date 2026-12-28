// Lock, recover, verify and publish supervisor reports.
#include <thread>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include "journal.hpp"
using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;
using trace::ns;
using trace::Row;
namespace supervisor {
string human(double seconds) {
    ostringstream s;
    if (seconds >= 60)
        s << int(seconds / 60) << "m " << setfill('0') << setw(4);
    s << fixed << setprecision(1) << fmod(seconds, 60.) << "s";
    return s.str();
}
void publish(const fs::path &file, const string &data) {
    auto tmp = file;
    tmp += "." + to_string(ns()) + ".part";
    ofstream out;
    out.exceptions(ios::badbit | ios::failbit);
    out.open(tmp);
    out << data << "\n";
    out.close();
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw runtime_error("cannot publish timing report");
#else
    fs::rename(tmp, file);
#endif
}
// Validate the actual published bundle before reporting a successful delivery.
void verify_bundle(const fs::path &root, const fs::path &dst, const vector<string> &files) {
    array<char, 65536> a, b;
    for (const auto &file : files) {
        ifstream src(root / file, ios::binary), copy(dst / file, ios::binary);
        require(src && copy, "missing archived artifact");
        do {
            src.read(a.data(), a.size());
            copy.read(b.data(), b.size());
            require(!src.bad() && !copy.bad() && src.gcount() == copy.gcount() &&
                        equal(a.begin(), a.begin() + src.gcount(), b.begin()),
                    "invalid archived artifact");
        } while (!src.eof());
    }
}

string summary(const vector<Row> &rows, int64_t total, const string &id, const string &backend, bool offline,
               bool print) {
    double secs = total * 1e-9;
    ostringstream j;
    j << fixed << setprecision(2) << "{\"character\":\"" << id << "\",\"profile\":\"likeness\","
      << "\"compute\":\"local\",\"renderer\":" << quoted(offline ? "offline" : "unreal")
      << ",\"reconstructor\":\"likeness\","
      << "\"skin_mode\":\"detail\",\"stage_placement\":{";
    for (size_t i = 0; i < rows.size(); i++)
        j << (i ? "," : "") << quoted(rows[i].name) << ":" << quoted(backend);
    j << "},\"total_s\":" << secs << ",\"total_human\":" << quoted(human(secs)) << ",\"stages\":[";
    if (print)
        cout << "== pipeline timing telemetry ==\n";
    for (size_t i = 0; i < rows.size(); i++) {
        auto &row = rows[i];
        double dt = (row.end - row.begin) * 1e-9, pct = secs ? 100 * dt / secs : 0;
        if (print)
            cout << "  " << left << setw(24) << row.name << " " << right << setw(9) << human(dt) << "  ("
                 << fixed << setprecision(1) << pct << "%)  [" << (row.code ? "FAIL" : "OK") << "]\n";
        j << (i ? "," : "") << "{\"stage\":" << quoted(row.name) << ",\"elapsed_s\":" << setprecision(2) << dt
          << ",\"pct\":" << setprecision(1) << pct << ",\"ok\":" << (row.code ? "false" : "true") << "}";
    }
    if (print)
        cout << "  TOTAL " << human(secs) << "  (100.0%)\n";
    return j.str() + "]}";
}
void valid(const string &s) {
    require(!s.empty() && s.size() < 128 &&
                s.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-") ==
                    string::npos,
            "invalid character or label");
}
JournalGuard::JournalGuard(fs::path path) : file(std::move(path)) {
#ifdef _WIN32
    handle = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    held = handle != INVALID_HANDLE_VALUE;
    require(held || GetLastError() == ERROR_SHARING_VIOLATION, "cannot open run guard");
#else
    fd = open(file.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    require(fd >= 0, "cannot open run guard");
    held = flock(fd, LOCK_EX | LOCK_NB) == 0;
    require(held || errno == EWOULDBLOCK, "cannot lock run guard");
#endif
}
JournalGuard::~JournalGuard() {
#ifdef _WIN32
    if (handle != INVALID_HANDLE_VALUE)
        CloseHandle(handle);
#else
    if (fd >= 0)
        close(fd);
#endif
    if (held) {
        error_code ignored;
        fs::remove(file, ignored);
    }
}
string line_file(const fs::path &path) {
    ifstream in(path);
    string line;
    require(bool(getline(in, line)) && in.peek() == EOF, "invalid supervisor metadata");
    return line;
}
string journal_name(const string &uid) { return uid + ".pending"; }
string guard_name(const string &uid) { return uid + ".lock"; }
void recover(const fs::path &out, const string &id) {
    fs::path active = out / "active";
    if (!fs::exists(active))
        return;
    require(!fs::is_symlink(active), "invalid journal folder");
    for (const auto &file : fs::directory_iterator(active)) {
        if (file.path().extension() != ".pending")
            continue;
        string uid = file.path().stem().string();
        require(trace::digits(uid) && !file.is_symlink(), "invalid pending journal");
        JournalGuard guard(active / guard_name(uid));
        if (!guard.held || !fs::exists(file.path()))
            continue;
        string metadata = line_file(file.path());
        trace::Fields meta(metadata);
        auto root = out / "runs" / uid;
        require(!fs::is_symlink(root) && fs::is_directory(root) && meta.get("run_id") == uid &&
                    meta.get("id") == id,
                "invalid recovery target");
        if (fs::exists(root / "summary.json")) {
            string old = line_file(root / "summary.json");
            trace::Fields doc(old);
            trace::Fields delivery(doc.get("delivery"));
            if (delivery.get("status") != "pending") {
                fs::remove(file.path());
                continue;
            }
        }
        string tag(meta.get("tag")), backend(meta.get("backend"));
        valid(tag);
        valid(backend);
        int64_t start = meta.integer("monotonic_origin_ns");
        auto path = root / "events.jsonl";
        require(!fs::is_symlink(path), "invalid event journal");
        ifstream input(path);
        string line, opened;
        int64_t seq = 0, seen = 0;
        vector<Row> rows;
        bool interrupted = false;
        while (getline(input, line)) {
            trace::Fields e(line);
            require(e.get("run_id") == uid && e.integer("seq") == ++seq, "invalid recovery sequence");
            if (e.get("status") == "started") {
                require(opened.empty(), "unexpected parallel journal stage");
                opened = line;
                seen = e.integer("start_ns");
            } else {
                require(!opened.empty(), "missing journal start");
                trace::Fields begin(opened);
                require(e.get("stage") == begin.get("stage") && e.integer("start_ns") == seen,
                        "orphan journal event");
                if (e.get("status") == "interrupted") {
                    interrupted = true;
                } else {
                    auto end = e.integer("end_ns");
                    require(end >= seen, "negative recovered span");
                    rows.push_back(
                        {string(e.get("stage")), start + seen, start + end, int(e.integer("exit_code"))});
                    rows.back().implementation = e.get("implementation");
                    seen = end;
                }
                opened.clear();
            }
        }
        require(!input.bad(), "cannot recover journal");
        if (!opened.empty()) {
            // Preserve every ID, dependency and offset. No time is invented
            // for the interval between the last flush and this restart.
            auto sequence = opened.find("\"seq\":");
            auto terminal = opened.rfind("\"status\":\"started\"}");
            require(sequence != string::npos && terminal != string::npos, "malformed interrupted span");
            opened.replace(
                terminal, string::npos,
                R"("end_ns":null,"exit_code":null,"error_code":null,"outcome":"supervisor_lost","status":"interrupted"})");
            opened.replace(sequence + 6, opened.find(',', sequence) - sequence - 6, to_string(++seq));
            ofstream events;
            events.exceptions(ios::failbit | ios::badbit);
            events.open(path, ios::app);
            events << opened << endl;
            events.close();
            interrupted = true;
        }
        auto data = summary(rows, seen, id, backend, meta.get("offline") == "true", false);
        publish(root / ("timings_" + tag + ".json"), data);
        ostringstream doc;
        doc << metadata.substr(0, metadata.size() - 1) << ",\"timing\":" << data
            << ",\"elapsed_ns\":null,\"elapsed_2_to_10_ns\":null,\"exit_code\":125"
            << ",\"last_observed_ns\":" << seen
            << ",\"interrupted_stage\":" << (interrupted ? "true" : "false")
            << R"(,"telemetry":{"version":2,"valid":false,"dropped_events":null,"reason":"supervisor_lost"})"
            << R"(,"delivery":{"status":"interrupted","exit_code":125,"elapsed_ns":null,"report_archive_ns":null}})";
        publish(root / "summary.json", doc.str());
        fs::remove(file.path());
        cerr << "Recovered interrupted run " << uid << "; unknown end time\n";
    }
}
void EventLog::record(const Row &r, bool ended) {
    ostringstream events;
    events << "{\"version\":1,\"seq\":" << ++seq << ",\"run_id\":" << quoted(uid)
           << ",\"span_id\":" << quoted(r.name) << ",\"attempt\":" << attempt
           << ",\"stage\":" << quoted(r.name) << ",\"backend\":" << quoted(backend)
           << ",\"start_ns\":" << r.begin - start;
    events << ",\"implementation\":" << quoted(r.implementation)
           << ",\"operation\":\"stage\",\"parent_id\":null,\"dependency_ids\":[";
    if (!rows.empty())
        events << quoted(rows.back().name);
    events << "]"
           << ",\"device\":" << quoted(backend) << ",\"supervisor_pid\":"
#ifdef _WIN32
           << _getpid()
#else
           << getpid()
#endif
           << ",\"supervisor_thread\":" << hash<thread::id>{}(this_thread::get_id());
    if (ended) {
        events << ",\"end_ns\":" << r.end - start << ",\"exit_code\":" << r.code;
        events << ",\"error_code\":" << r.code << ",\"outcome\":" << quoted(r.outcome)
               << ",\"termination_signal\":" << r.signal;
        if (r.spawn_begin)
            events << ",\"spawn_start_ns\":" << r.spawn_begin - start
                   << ",\"spawn_end_ns\":" << r.spawn_end - start
                   << ",\"spawn_ns\":" << r.spawn_end - r.spawn_begin
                   << ",\"wait_ns\":" << r.end - r.spawn_end;
        if (r.pid)
            events << ",\"pid\":" << r.pid << ",\"user_cpu_ns\":" << r.user_ns
                   << ",\"system_cpu_ns\":" << r.system_ns << ",\"peak_rss_bytes\":" << r.max_rss
                   << ",\"input_blocks\":" << r.input_blocks << ",\"output_blocks\":" << r.output_blocks
                   << ",\"major_page_faults\":" << r.page_faults;
        else
            events << ",\"peak_rss_bytes\":null,\"resource_status\":\"unavailable\"";
    }
    events << ",\"status\":" << quoted(!ended ? "started" : r.code ? "failed" : "ok") << "}" << endl;
    boundaries += events.str();
    journal_out << events.str() << flush;
}
} // namespace supervisor
