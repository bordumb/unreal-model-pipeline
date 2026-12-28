// Supervisor process, replay and timing journal interfaces.
#pragma once
#include "core/trace.hpp"
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
namespace supervisor {
namespace fs = std::filesystem;
using std::string;
using std::vector;
using trace::Row;
string stage_environment(const vector<Row> &rows);
int run(vector<string> args, Row &row, int64_t timeout_ms);
void env(const char *key, const string &value);
fs::path executable(const char *fallback);
string human(double seconds);
void publish(const fs::path &file, const string &data);
void verify_bundle(const fs::path &root, const fs::path &dst, const vector<string> &files);
string summary(const vector<Row> &rows, int64_t total, const string &id, const string &backend, bool offline,
               bool print = true);
void valid(const string &s);
string line_file(const fs::path &path);
string journal_name(const string &uid);
string guard_name(const string &uid);
void recover(const fs::path &out, const string &id);
struct EventLog {
    std::ofstream &journal_out;
    string &boundaries;
    const string &uid, &backend;
    int64_t start;
    int attempt;
    const vector<Row> &rows;
    int seq = 0;
    void record(const Row &r, bool ended);
};
// Keep the supervisor lock separate from archived data. Only the owner
// writes events. On POSIX the spawned worker inherits the lock, so a dead
// supervisor cannot be recovered while its last worker still writes spans.
struct JournalGuard {
    fs::path file;
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool held = false;
    explicit JournalGuard(fs::path path);
    ~JournalGuard();
};
} // namespace supervisor
