// Validate recorded asset requests and conformation replies.
#pragma once
#include "calibration.hpp"

// Asset requests and replies have explicit operation IDs, an ordered source
// mesh, and centimetre coordinates. The replay transport reads immutable files.
// It cannot enqueue live jobs, open an asset, or report an editor save.
namespace wear {
NSString *sha(NSData *data);
void write(const fs::path &file, NSData *data);
void save(const fs::path &file, NSDictionary *doc);
template <class T> NSData *bytes(const std::vector<T> &p);
F positions(NSData *data, size_t count);

NSDictionary *body(NSDictionary *recipe, NSArray *available, NSString *preset);
NSDictionary *conform(NSString *asset, int turn, NSString *digest);

struct Replay {
    fs::path dir, trace;
    NSString *asset, *who;
    NSDictionary *manifest;
    NSMutableArray *requests = [NSMutableArray array];
    explicit Replay(const StageContext &ctx, NSString *preset);
    void verify_input(const fs::path &file) const;
    NSDictionary *exchange(NSString *op, int turn, NSDictionary *payload);
    F read(NSDictionary *files, NSString *name, size_t n) const;
    std::pair<F, F> prepare(NSDictionary *recipe, NSString *preset, size_t head, size_t torso);
    F take(int turn, const F &asked, size_t n);
    void verify(int turn, const F &now);
};
} // namespace wear
