// Launch one stage and collect resource use without altering the parent environment.
#include <iostream>
#include <thread>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <ctime>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <process.h>
#else
#include <spawn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
extern char **environ;
#endif
#include "journal.hpp"
using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;
using trace::ns;
using trace::Row;
namespace supervisor {
void env(const char *key, const string &value) {
#ifdef _WIN32
    require(!_putenv_s(key, value.c_str()), "cannot set environment");
#else
    require(!setenv(key, value.c_str(), 1), "cannot set environment");
#endif
}
fs::path executable(const char *fallback) {
#ifdef __APPLE__
    uint32_t length = 0;
    _NSGetExecutablePath(nullptr, &length);
    vector<char> path(length);
    require(!_NSGetExecutablePath(path.data(), &length), "cannot resolve executable path");
    return fs::canonical(path.data());
#elif defined(__linux__)
    return fs::canonical("/proc/self/exe");
#elif defined(_WIN32)
    vector<wchar_t> path(32768);
    auto n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    require(n && n < path.size(), "cannot resolve executable path");
    return fs::canonical(path.data());
#else
    return fs::canonical(fallback);
#endif
}

// The solve stage parallelizes independent column batches itself. In the
// hair and coat stages Accelerate's parallel sparse factorization changes low bits
// from run to run. Read also needs repeatable floating-point reductions.
// Set the limit before the library initializes.
static bool serial_accelerate(const Row &row) {
    return row.implementation == "native" &&
           (row.name == "solve" || row.name == "hair" || row.name == "read" ||
            row.name == "coat-live" || row.name == "coat-replay");
}

string stage_environment(const vector<Row> &rows) {
    string entries;
#ifndef _WIN32
    for (const auto &row : rows) {
        if (!serial_accelerate(row))
            continue;
        if (!entries.empty())
            entries += ",";
        entries += "\"" + row.name + R"(":{"VECLIB_MAXIMUM_THREADS":"1"})";
    }
#endif
    return entries.empty() ? string() : R"(,"stage_environment":{)" + entries + "}";
}

int run(vector<string> args, Row &row, int64_t timeout_ms) {
    const auto &exe = args.front();
    vector<char *> argv;
    for (auto &a : args)
        argv.push_back(a.data());
    argv.push_back(nullptr);
#ifdef _WIN32
    return int(_spawnvp(_P_WAIT, exe.c_str(), argv.data()));
#else
    pid_t pid;
    char **child_env = environ;
    vector<char *> serial;
    char setting[] = "VECLIB_MAXIMUM_THREADS=1";
    if (serial_accelerate(row)) {
        for (auto p = environ; *p; ++p)
            if (!string_view(*p).starts_with("VECLIB_MAXIMUM_THREADS="))
                serial.push_back(*p);
        serial.push_back(setting);
        serial.push_back(nullptr);
        child_env = serial.data();
    }
    row.spawn_begin = ns();
    int code = posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), child_env);
    row.spawn_end = ns();
    if (code) {
        row.outcome = "spawn_failed";
        cerr << "spawn failed " << code << "\n";
        return 127;
    }
    row.pid = pid;
    int status;
    struct rusage usage {};
    // Default to a blocking wait. An opt-in offline watchdog targets
    // only this process's own child and never an external editor or group.
    bool expired = false;
    for (;;) {
        auto result = wait4(pid, &status, timeout_ms && !expired ? WNOHANG : 0, &usage);
        if (result == pid)
            break;
        if (result < 0) {
            if (errno == EINTR)
                continue;
            row.outcome = "wait_failed";
            return 126;
        }
        if (ns() - row.spawn_begin >= timeout_ms * 1000000) {
            if (kill(pid, SIGKILL) == 0)
                expired = true;
            else if (errno != ESRCH) {
                row.outcome = "wait_failed";
                return 126;
            }
        } else
            this_thread::sleep_for(milliseconds(1));
    }
    auto to_ns = [](timeval t) { return int64_t(t.tv_sec) * 1000000000LL + int64_t(t.tv_usec) * 1000LL; };
    row.user_ns = to_ns(usage.ru_utime);
    row.system_ns = to_ns(usage.ru_stime);
    row.max_rss = usage.ru_maxrss;
    row.input_blocks = usage.ru_inblock;
    row.output_blocks = usage.ru_oublock;
    row.page_faults = usage.ru_majflt;
#ifndef __APPLE__
    row.max_rss *= 1024;
#endif
    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    row.signal = WTERMSIG(status);
    if (expired && row.signal == SIGKILL) {
        row.outcome = "timed_out";
        return 124;
    }
    row.outcome = row.signal == SIGINT || row.signal == SIGTERM ? "cancelled" : "signalled";
    return 128 + row.signal;
#endif
}
} // namespace supervisor
