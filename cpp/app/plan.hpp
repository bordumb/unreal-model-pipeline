// Plan order and stage availability for the supervisor and private worker.
#pragma once
#include "stage.h"
namespace supervisor {
using std::string;
using std::vector;
struct Stage {
    string name, path;
    bool editor;
    bool native = false;
};
extern const vector<Stage> plan;
int list_stages();
bool finish_live(const string &step);
bool rounds(const string &step);
vector<Stage> select_stages(const string &step, const string &backend, bool native_only, bool allow,
                            bool adapter, bool replay, int64_t timeout_ms);
int worker(int argc, char **argv, const std::filesystem::path &build);
} // namespace supervisor
