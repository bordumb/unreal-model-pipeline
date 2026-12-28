// Dispatch native workers and seal each operation trace.
#include <algorithm>
#include "stage.h"
#include "trace.hpp"

#define NATIVE_STAGE(name) void stage_##name(const StageContext &);
#include "stages.inc"
#undef NATIVE_STAGE

StageFunction lookup_stage(const std::string &stage) {
    std::string key = stage;
    std::replace(key.begin(), key.end(), '-', '_');
#define NATIVE_STAGE(name)                                                                                   \
    if (key == #name)                                                                                        \
        return stage_##name;
#include "stages.inc"
#undef NATIVE_STAGE
    return nullptr;
}

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <pthread.h>
#endif

namespace {
using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

using trace::ns;

string required_env(const char *name) {
    const char *value = getenv(name);
    require(value && *value, "worker must be invoked through the supervisor");
    return value;
}

uint64_t thread_id() {
#ifdef __APPLE__
    uint64_t id = 0;
    pthread_threadid_np(nullptr, &id);
    return id;
#else
    return hash<thread::id>{}(this_thread::get_id());
#endif
}

int backend_device(const string &backend, const fs::path &library) {
    if (backend == "cpu")
        return 0;
#ifdef LL_METAL
    if (backend == "metal") {
        require(fs::is_regular_file(library), "missing kernels.metallib");
        return 1;
    }
#endif
#ifdef LL_CUDA
    if (backend == "cuda")
        return 2;
#endif
    throw runtime_error("requested native backend was not compiled");
}

struct Recorder {
    ofstream output;
    mutex gate;
    string stage, backend, run;
    int64_t origin, pid;
    uint64_t sequence = 0;
    int attempt = 1;
    trace::Stream stream;
    fs::path root;
    const int64_t started = ns();
    Recorder(string stage_, string backend_)
        : stage(std::move(stage_)), backend(std::move(backend_)), run(required_env("LIKENESS_RUN_ID")),
          origin(stoll(required_env("LIKENESS_ORIGIN_NS"))),
#ifdef _WIN32
          pid(_getpid())
#else
          pid(getpid())
#endif
    {
        require(run.find_first_not_of("0123456789") == string::npos, "invalid worker run ID");
        auto trace = fs::path(required_env("LIKENESS_TRACE"));
        root = trace;
        attempt = stoi(required_env("LIKENESS_ATTEMPT"));
        require(trace.filename() == run, "worker run ID mismatch");
        output.exceptions(ios::failbit | ios::badbit);
        output.open(trace / ("ops-" + to_string(pid) + ".jsonl"), ios::binary);
    }

    void finish(int code) {
        output.close();
        auto receipt = root / ("worker-" + stage + ".json");
        auto tmp = receipt;
        tmp += ".part";
        ofstream file;
        file.exceptions(ios::badbit | ios::failbit);
        file.open(tmp);
        auto body = stream.json();
        body.pop_back();
        file << body << ",\"run_id\":" << quoted(run) << ",\"pid\":" << pid << ",\"stage\":" << quoted(stage)
             << ",\"attempt\":" << attempt << ",\"exit_code\":" << code
             << ",\"worker_start_offset_ns\":" << started - origin
             << ",\"worker_end_offset_ns\":" << ns() - origin << "}\n";
        file.close();
        fs::rename(tmp, receipt);
    }

    void record(const string &operation, const Timing &timing, int hits = 0, int misses = 0,
                string_view kind = {}, const HelperSpan *helper = nullptr) {
        int64_t observed = ns(), end = helper ? helper->end : observed;
        require(!helper || (helper->begin >= started && helper->begin <= end && end <= observed &&
                            helper->pid >= 0 && helper->job > 0 && helper->code >= 0),
                "invalid external helper span");
        auto thread = thread_id();
        require(!operation.empty() &&
                    none_of(operation.begin(), operation.end(), [](unsigned char ch) { return ch < 32; }),
                "invalid operation name");
        require(hits >= 0 && misses >= 0 && timing.elapsed_ns >= 0 && timing.elapsed_ns <= end - origin &&
                    timing.gpu_ns >= 0 && timing.upload_bytes >= 0 && timing.download_bytes >= 0,
                "invalid timing counters");
        int64_t start = end - timing.elapsed_ns;
        lock_guard lock(gate);
        ++sequence;
        // Preserve absolute monotonic times for existing readers. Relative
        // offsets share the supervisor clock and never contain wall-clock time.
        const bool measured = timing.gpu_ns > 0;
        const bool transfer = kind == "shared_buffer_upload";
        const char *gpu_status = transfer                                         ? "host_transfer"
                                 : kind == "gpu_command" && !measured             ? "missing_gpu_timestamps"
                                 : measured                                       ? "measured"
                                 : !trace::accelerator(backend)                   ? "cpu_backend"
                                 : trace::cpu_stage(stage)                        ? "cpu_only_stage"
                                 : (timing.upload_bytes || timing.download_bytes) ? "missing_gpu_timestamps"
                                                                                  : "no_device_sample";
        ostringstream row;
        if (!kind.empty())
            row << "{\"device_work\":" << quoted(kind) << ',';
        else
            row << '{';
        if (helper) {
            row << "\"helper_pid\":" << helper->pid << ",\"job\":" << helper->job
                << ",\"command\":\"studio\",";
            if (helper->scale) {
                row << R"("scale":)" << helper->scale << R"(,"fresh":)" << (helper->fresh ? "true" : "false")
                    << R"(,"views":[)";
                for (size_t i = 0; i < helper->views.size(); ++i)
                    row << (i ? "," : "") << quoted(helper->views[i]);
                row << "],";
            }
            if (!helper->ticket.empty())
                row << "\"ticket\":" << quoted(helper->ticket) << ',';
        }
        int code = helper ? helper->code : 0;
        row << "\"version\":1,\"run_id\":" << quoted(run) << ",\"parent_id\":" << quoted(stage)
            << ",\"stage\":" << quoted(stage) << ",\"operation\":" << quoted(operation)
            << ",\"backend\":" << quoted(backend) << ",\"pid\":" << pid << ",\"thread\":" << thread
            << ",\"seq\":" << sequence << ",\"span_id\":\"" << pid << "-" << sequence
            << "\",\"attempt\":" << attempt << ",\"status\":" << quoted(code ? "failed" : "ok")
            << ",\"error_code\":" << code << ",\"dependency_ids\":[],\"start_ns\":" << start
            << ",\"end_ns\":" << end << ",\"start_offset_ns\":" << start - origin
            << ",\"end_offset_ns\":" << end - origin << ",\"elapsed_ns\":" << timing.elapsed_ns
            << ",\"gpu_ns\":" << timing.gpu_ns
            << ",\"gpu_elapsed_ns\":" << (measured ? to_string(timing.gpu_ns) : "null")
            << ",\"gpu_status\":" << quoted(gpu_status) << ",\"device\":" << quoted(backend)
            << ",\"queue\":null,\"queue_reason\":\"not exposed by worker timing ABI\""
            << ",\"cache_outcome\":"
            << quoted(hits && misses ? "mixed"
                      : hits         ? "hit"
                      : misses       ? "miss"
                                     : "not_recorded")
            << ",\"hits\":" << hits << ",\"misses\":" << misses << ",\"upload_bytes\":" << timing.upload_bytes
            << ",\"download_bytes\":" << timing.download_bytes << ",\"implementation\":\"native\"}\n";
        auto line = row.str();
        output << line;
        stream.update(line);
        // Preserve completed spans if a later operation crashes.
        output.flush();
    }
};
} // namespace

int native_worker(StageFunction fn, const std::string &stage, const std::string &id,
                  const std::string &backend, const std::filesystem::path &build,
                  std::vector<std::string> args) {
    require(fn && stage == required_env("LIKENESS_STEP") && id == required_env("LIKENESS_ID") &&
                backend == required_env("LIKENESS_BACKEND"),
            "worker invocation mismatch");
    auto library = build / "kernels.metallib";
    Recorder recorder(stage, backend);
    int device;
    try {
        device = backend_device(backend, library);
    } catch (...) {
        recorder.finish(2);
        throw;
    }
    StageContext ctx{id,
                     std::filesystem::path("characters") / id,
                     device,
                     library.string(),
                     [&](const std::string &op, const Timing &timing) { recorder.record(op, timing); },
                     [&](const std::string &op, const Timing &timing, int hits, int misses) {
                         recorder.record(op, timing, hits, misses);
                     },
                     std::move(args),
                     [&](const string &op, const Timing &timing, DeviceWork kind) {
                         recorder.record(op, timing, 0, 0,
                                         kind == DeviceWork::SharedBufferUpload ? "shared_buffer_upload"
                                                                                : "gpu_command");
                     },
                     [&](const HelperSpan &e) {
                         recorder.record(e.operation, {e.end - e.begin, 0, 0, 0}, 0, 0, {}, &e);
                     }};
    try {
#ifdef __OBJC__
        @autoreleasepool {
            fn(ctx);
        }
#else
        fn(ctx);
#endif
    } catch (const StageRejected &) {
        recorder.finish(1);
        return 1;
    } catch (...) {
        recorder.finish(2);
        throw;
    }
    recorder.finish(0);
    return 0;
}
