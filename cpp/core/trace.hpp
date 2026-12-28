// Stage rows, monotonic clocks and sealed operation stream declarations.
#pragma once
#include "core.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string_view>
#include <vector>

namespace trace {
using namespace std;
namespace fs = std::filesystem;
struct Row {
    string name;
    int64_t begin, end;
    int code;
    int64_t pid = 0, user_ns = 0, system_ns = 0, max_rss = 0;
    string implementation;
    int64_t spawn_begin = 0, spawn_end = 0;
    int signal = 0;
    string outcome = "completed";
    int64_t input_blocks = 0, output_blocks = 0, page_faults = 0;
};
using Interval = pair<int64_t, int64_t>;

int64_t ns();
int64_t covered(vector<Interval> spans);

int64_t number(string_view s);
bool digits(string_view s);

// Read only top-level, ASCII protocol fields. Never search the contents of
// user-supplied values or diagnostics for IDs or timing. The independent
// auditor decodes the complete JSON and checks every persisted field.
class Fields {
    map<string_view, string_view> fields;
    string_view data;
    size_t pos = 0;
    void spaces();
    string_view string_value();
    string_view value(unsigned depth);

  public:
    explicit Fields(string_view line);
    string_view get(string_view name, string_view fallback = {}) const;
    int64_t integer(string_view name) const;
};

// A worker seals its own byte stream. The supervisor then verifies the
// persisted length, digest and monotonic sequence before committing delivery.
// This checksum detects accidental trace loss, it does not authenticate data.
struct Stream {
    uint64_t checksum = 14695981039346656037ull;
    int64_t bytes = 0, samples = 0;
    void update(string_view s);
    string digest() const;
    string json() const;
};

bool accelerator(string_view backend);
bool cpu_stage(string_view stage);
string gpu_reason(string_view backend, string_view stage, int64_t samples, int64_t missing);
struct Work {
    vector<Interval> spans;
    int64_t sum = 0, gpu = 0, measured = 0, missing = 0;
    int64_t upload = 0, download = 0, hits = 0, misses = 0;
};
struct Audit {
    map<string, Work> by_stage;
    map<string, Stream> streams;
    bool valid = true;
    int64_t dropped = 0;
    bool unknown_loss = false;

    void inspect(const fs::path &root, const vector<Row> &rows, string_view uid, string_view backend,
                 int64_t start, int attempt);
    string json(const vector<Row> &rows, const string &backend, int64_t start, int64_t elapsed);
};
} // namespace trace
