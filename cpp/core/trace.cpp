// Parse, time and reconcile worker telemetry with stage boundaries.
#include "trace.hpp"
namespace trace {
using namespace std::chrono;
int64_t ns() { return duration_cast<nanoseconds>(Clock::now().time_since_epoch()).count(); }
int64_t covered(vector<Interval> spans) {
    sort(spans.begin(), spans.end());
    int64_t end = 0, total = 0;
    for (auto [a, b] : spans) {
        require(0 <= a && a <= b, "invalid timing interval");
        total += max<int64_t>(0, b - max(a, end));
        end = max(end, b);
    }
    return total;
}

int64_t number(string_view s) {
    int64_t n = 0;
    auto [ptr, ec] = from_chars(s.data(), s.data() + s.size(), n);
    require(ec == errc{} && ptr == s.data() + s.size(), "invalid trace integer");
    return n;
}

bool digits(string_view s) { return !s.empty() && s.find_first_not_of("0123456789") == string_view::npos; }

void Fields::spaces() {
    pos = data.find_first_not_of(" \r\n\t", pos);
    require(pos < data.size(), "incomplete trace row");
}

string_view Fields::string_value() {
    require(data[pos++] == '"', "invalid trace string");
    size_t start = pos;
    while (pos < data.size()) {
        char c = data[pos++];
        if (c == '"')
            return data.substr(start, pos - start - 1);
        if (c == '\\')
            ++pos;
    }
    throw runtime_error("incomplete trace string");
}

string_view Fields::value(unsigned depth) {
    require(depth < 32, "trace object too deep");
    spaces();
    auto start = pos;
    if (data[pos] == '"')
        return string_value();
    if (data[pos] == '{' || data[pos] == '[') {
        char close = data[pos++] == '{' ? '}' : ']';
        spaces();
        if (data[pos] != close)
            for (;;) {
                if (close == '}') {
                    string_value();
                    spaces();
                    require(data[pos++] == ':', "missing trace value");
                }
                value(depth + 1);
                spaces();
                if (data[pos] == close)
                    break;
                require(data[pos++] == ',', "invalid trace list");
                spaces();
            }
        ++pos;
    } else {
        pos = data.find_first_of(" \t,]}\r\n", pos);
        require(pos != string_view::npos && pos > start, "invalid trace primitive");
    }
    return data.substr(start, pos - start);
}

Fields::Fields(string_view line) : data(line) {
    spaces();
    require(data[pos++] == '{', "invalid trace row");
    for (;;) {
        spaces();
        auto key = string_value();
        spaces();
        require(data[pos++] == ':', "missing trace field");
        require(fields.emplace(key, value(0)).second, "repeated trace field");
        spaces();
        if (data[pos++] == '}')
            break;
        require(data[pos - 1] == ',', "invalid trace row");
    }
    require(data.find_first_not_of(" \r\n\t", pos) == string_view::npos, "extra trace content");
}

string_view Fields::get(string_view name, string_view fallback) const {
    auto found = fields.find(name);
    return found == fields.end() ? fallback : found->second;
}

int64_t Fields::integer(string_view name) const { return number(get(name)); }

void Stream::update(string_view s) {
    ++samples;
    bytes += s.size();
    for (unsigned char c : s) {
        checksum ^= c;
        checksum *= 1099511628211ull;
    }
}

string Stream::digest() const {
    ostringstream os;
    os << hex << setw(16) << setfill('0') << checksum;
    return os.str();
}

string Stream::json() const {
    ostringstream os;
    os << "{\"samples\":" << samples << ",\"bytes\":" << bytes << ",\"checksum\":" << quoted(digest()) << "}";
    return os.str();
}

bool accelerator(string_view backend) { return backend == "metal" || backend == "cuda"; }

bool cpu_stage(string_view stage) { return stage == "wear-replay" || stage == "lashes"; }

string gpu_reason(string_view backend, string_view stage, int64_t samples, int64_t missing) {
    if (samples)
        return missing ? "partial" : "measured";
    if (!accelerator(backend))
        return "cpu_backend";
    if (cpu_stage(stage))
        return "cpu_only_stage";
    return "missing_gpu_timestamps";
}

void Audit::inspect(const fs::path &root, const vector<Row> &rows, string_view uid, string_view backend,
                    int64_t start, int attempt) {
    for (auto &file : fs::directory_iterator(root)) {
        string name = file.path().filename().string();
        if (!name.starts_with("ops-") || !name.ends_with(".jsonl"))
            continue;
        require(!file.is_symlink() && file.is_regular_file(), "invalid trace file");
        auto key = string_view(name).substr(4, name.size() - 10);
        require(digits(key), "invalid trace pid");
        auto pid = number(key);
        auto &stream = streams[name];
        string line;
        ifstream input(file.path(), ios::binary);
        require(input.good(), "unreadable trace");
        while (getline(input, line)) {
            require(!input.eof(), "truncated worker event");
            line += '\n';
            stream.update(line);
            Fields e(line);
            string stage(e.get("stage"));
            auto row = find_if(rows.begin(), rows.end(), [&](auto &r) { return r.name == stage; });
            require(row != rows.end() && e.get("parent_id") == stage && e.get("run_id") == uid &&
                        e.get("backend") == backend && e.integer("pid") == pid && e.integer("version") == 1 &&
                        !e.get("operation").empty(),
                    "orphan worker event");
            if (e.integer("seq") != stream.samples) {
                dropped += max<int64_t>(0, e.integer("seq") - stream.samples);
                throw runtime_error("trace sequence mismatch");
            }
            int64_t a = e.integer("start_ns") - start, b = e.integer("end_ns") - start;
            require(row->begin - start <= a && a <= b && b <= row->end - start, "worker outside stage");
            if (row->implementation == "native") {
                require(e.get("implementation") == "native" && e.integer("attempt") == attempt &&
                            (!row->pid || row->pid == pid) && e.integer("start_offset_ns") == a &&
                            e.integer("end_offset_ns") == b && e.integer("elapsed_ns") == b - a,
                        "inconsistent native trace");
            }
            auto &work = by_stage[stage];
            work.spans.emplace_back(a, b);
            work.sum += b - a;
            auto counter = [&](string_view k) {
                auto v = number(e.get(k, "0"));
                require(v >= 0, "negative worker counter");
                return v;
            };
            int64_t gpu = counter("gpu_ns"), up = counter("upload_bytes"), down = counter("download_bytes");
            auto kind = e.get("device_work");
            bool transfer = kind == "shared_buffer_upload";
            if (!kind.empty()) {
                require(row->implementation == "native" && accelerator(backend),
                        "unexpected device operation");
                if (transfer)
                    require(backend == "metal" && up > 0 && down == 0 && gpu == 0 &&
                                e.get("gpu_elapsed_ns") == "null" && e.get("gpu_status") == "host_transfer",
                            "inconsistent shared-buffer upload");
                else
                    require(kind == "gpu_command" &&
                                e.get("gpu_status") == (gpu ? "measured" : "missing_gpu_timestamps") &&
                                e.get("gpu_elapsed_ns") == (gpu ? to_string(gpu) : "null"),
                            "inconsistent device operation");
            }
            work.upload += up;
            work.download += down;
            work.hits += counter("hits");
            work.misses += counter("misses");
            if (gpu > 0) {
                work.gpu += gpu;
                ++work.measured;
            } else if (accelerator(backend) && !transfer && (up || down || kind == "gpu_command"))
                ++work.missing;
        }
        require(input.eof() && !input.bad(), "trace read failure");
    }
    for (auto &row : rows)
        if (row.implementation == "native") {
            const auto seal = root / ("worker-" + row.name + ".json");
            ifstream f(seal);
            string line;
            require(bool(getline(f, line)), "missing worker receipt");
            Fields doc(line);
            string key = "ops-" + to_string(doc.integer("pid")) + ".jsonl";
            require(doc.get("run_id") == uid && doc.get("stage") == row.name &&
                        doc.integer("attempt") == attempt && doc.integer("exit_code") == row.code &&
                        (!row.pid || doc.integer("pid") == row.pid) && streams.contains(key),
                    "invalid worker receipt");
            auto &stream = streams.at(key);
            dropped += max<int64_t>(0, doc.integer("samples") - stream.samples);
            require(stream.samples == doc.integer("samples") && stream.bytes == doc.integer("bytes") &&
                        stream.digest() == doc.get("checksum"),
                    "lost or corrupted worker events");
        }
}

string Audit::json(const vector<Row> &rows, const string &backend, int64_t start, int64_t elapsed) {
    ostringstream j;
    j << "{\"version\":2,\"valid\":" << (valid ? "true" : "false")
      << ",\"dropped_events\":" << (unknown_loss && !dropped ? "null" : to_string(dropped))
      << ",\"streams\":{";
    bool first = true;
    for (auto &[name, stream] : streams) {
        j << (first ? "" : ",") << quoted(name) << ':' << stream.json();
        first = false;
    }
    j << "},\"stages\":{";
    int64_t count = 0, stage_sum = 0;
    vector<Interval> inclusive;
    first = true;
    for (auto &r : rows) {
        auto &work = by_stage[r.name];
        int64_t wall = r.end - r.begin, united = covered(work.spans);
        inclusive.emplace_back(r.begin - start, r.end - start);
        count += work.spans.size();
        stage_sum += wall;
        j << (first ? "" : ",") << quoted(r.name) << ":{\"inclusive_ns\":" << wall
          << ",\"exclusive_ns\":" << (valid ? to_string(wall - united) : "null")
          << ",\"child_union_ns\":" << (valid ? to_string(united) : "null")
          << ",\"child_overlap_ns\":" << (valid ? to_string(work.sum - united) : "null")
          << ",\"samples\":" << work.spans.size() << ",\"gpu_samples\":" << work.measured
          << ",\"gpu_missing\":" << work.missing
          << ",\"gpu_work_ns\":" << (work.measured ? to_string(work.gpu) : "null")
          << ",\"gpu_status\":" << quoted(gpu_reason(backend, r.name, work.measured, work.missing))
          << ",\"upload_bytes\":" << work.upload << ",\"download_bytes\":" << work.download
          << ",\"cache_hits\":" << work.hits << ",\"cache_misses\":" << work.misses << '}';
        first = false;
    }
    auto wall = covered(inclusive);
    // The current supervisor runs a serialized dependency chain. If this
    // changes, compute the longest path from explicit dependencies.
    j << "},\"samples\":" << count << ",\"stage_events\":" << 2 * rows.size()
      << ",\"stage_union_ns\":" << wall << ",\"stage_overlap_ns\":" << stage_sum - wall
      << ",\"critical_path_ns\":" << (stage_sum == wall ? to_string(wall) : "null")
      << ",\"critical_path_basis\":\"serial stage dependency chain\",\"unassigned_ns\":" << elapsed - wall
      << ",\"counter_limits\":{\"peak_device_bytes\":null,\"device_allocations\":null,\"thread_cpu_ns\":"
         "null,"
         "\"reason\":\"not exposed by worker timing ABI\"}}";
    return j.str();
}
} // namespace trace
