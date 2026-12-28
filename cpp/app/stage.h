// Immutable input and telemetry callbacks for a single native stage.
#pragma once

#include "core.h"
#include <filesystem>
#include <functional>
#include <vector>

// Separate host-side staging from submitted commands. Timing is shared
// with the Python bridge and retains its existing four-counter layout.
enum class DeviceWork { SharedBufferUpload, Command };

// The studio helper runs in a separate process on the same monotonic clock.
// Keep the observed interval instead of shifting it to the receipt read time.
struct HelperSpan {
    std::string operation, ticket;
    int64_t begin, end, pid;
    int job, code;
    int scale = 0;
    std::vector<std::string> views{};
    bool fresh = false;
};

// One immutable context per stage invocation. Workers must join before returning.
// Record operations immediately on completion, on any thread. Trace writes are
// serialised and use the same monotonic clock as the supervising CLI.
struct StageContext {
    std::string id;
    std::filesystem::path home;
    int device;          // 0 CPU, 1 Metal, 2 CUDA
    std::string library; // absolute path to kernels.metallib
    std::function<void(const std::string &, const Timing &)> record;
    std::function<void(const std::string &, const Timing &, int hits, int misses)> record_cache;
    std::vector<std::string> args;
    std::function<void(const std::string &, const Timing &, DeviceWork)> record_device;
    std::function<void(const HelperSpan &)> record_helper;
};

// A rejected input is a completed check with exit status 1. File and runtime errors use status 2.
struct StageRejected {};
using StageFunction = void (*)(const StageContext &);
StageFunction lookup_stage(const std::string &stage);

// The supervisor supplies a private trace directory for each invocation.
int native_worker(StageFunction fn, const std::string &stage, const std::string &id,
                  const std::string &backend, const std::filesystem::path &build,
                  std::vector<std::string> args);
