// Fit a regularized deformation with cached landmark responses.
#pragma once
#include "rim.hpp"
namespace solve {
using Rows = std::vector<std::vector<std::pair<int, double>>>;
void coalesce(Rows &rows);

// The anchored cotangent Laplacian and its mass-weighted square define
// elastic cost. Only store the lower triangle consumed by Accelerate.
Rows costs(const Basis &basis);

struct Responses {
    void *handle = nullptr;
    std::vector<int64_t> columns;
    I rows;
    D values;
    fs::path cache;
    F table;
    int n = 0;
    Responses() = default;
    Responses(const Responses &) = delete;
    ~Responses();
    void factor(const StageContext &ctx, Rows cost, const I &twins, int sign);
    void know(const StageContext &ctx, const I &ids);
};

struct Pull {
    Spot spot;
    V way;
    double gap, weight;
    Params camera;
    int view, part;
    Pair piece;
};
using Pulls = std::vector<Pull>;
struct Elastic {
    Responses response[2];
    int n, count = 0;
    I place;
    Elastic(const StageContext &ctx, const Basis &basis);
    void know(const StageContext &ctx, const Pulls &pulls);
    // For both parity operators interpolate response columns once per
    // spot, then gather only the one to three active rows in each pull.
    D common(const Pulls &pulls) const;
    D move(const Pulls &pulls, const D &force) const;
};
} // namespace solve
