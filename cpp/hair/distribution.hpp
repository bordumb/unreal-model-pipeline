// Sample deterministic hair and lash bundles and export strand attributes.
#pragma once
#include "core/vector.hpp"
#include "core/stand.hpp"
#include <numbers>
#include <numpy/random/bitgen.h>
#include <bit>
#include <numeric>
#include <unordered_set>
#include <memory>
#include <fstream>
#include <sstream>
#include <iomanip>

extern "C" {
double random_standard_normal(bitgen_t *);
double random_standard_exponential(bitgen_t *);
double random_gamma(bitgen_t *, double, double);
uint64_t random_bounded_uint64(bitgen_t *, uint64_t, uint64_t, uint64_t, bool);
int ll_strands(int, int, int, int, const double *, const double *, const double *, const double *, float *,
               float *, float *, float *, uint32_t *);
}

namespace hair {
namespace packed {
class Verifier;
}
using Checks = std::vector<std::shared_ptr<const packed::Verifier>>;
using V = skin::RGB;
using Points = std::vector<V>;
using I = skin::Indices;
using D = skin::Doubles;
using F = skin::Floats;
using B = skin::Bytes;
using match::Camera;
using match::check;
using match::Mesh;
using skin::each;
using skin::Path;
using skin::percentile;
using skin::Stand;
constexpr double pi = std::numbers::pi;
using geometry::operator+;
using geometry::operator-;
using geometry::operator*;
using geometry::cross;
using geometry::dot;
using geometry::length;
using geometry::operator/;
V unit(V v, double lo = 1e-9);
V lay(V v, V n);
double square(double v);
double step(double v, double a, double b);
V flip(V v);
V at(const D &p, int i);
V axis(const Camera &c, int j);
V seen(const Camera &c, V p);
void event(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing t = {});

// PCG64 stream starts for the fixed reference seeds, preserving sampling
// order and geometric identity. The static C distribution library needs no
// interpreter, Python symbols, NumPy runtime or array marshaling.
class Random {
    using U = unsigned __int128;
    static constexpr U join(uint64_t hi, uint64_t lo);
    U state, increment;
    bool pending = false;
    uint32_t saved = 0;
    bitgen_t api;
    uint64_t next();
    uint32_t small();

  public:
    explicit Random(int seed);
    Random(const Random &) = delete;
    double unit();
    double normal();
    double exponential();
    double gamma(double scale);
    int integer(int lo, int hi);
    D uniform(int n, double lo = 0, double hi = 1);
    D normal(int n);
    Points normals(int n);
    I choice(int n, int count);
    I sample(const D &weights, int count);
};

struct Bundle {
    int steps;
    Points p;
    D width;
    Points tint;
    D roughness; // Optional minimum per fibre, packed as one minus vertex alpha.
    int count() const;
    explicit Bundle(int k, int n = 0);
    void join(const Bundle &other);
    void append(const Bundle &src, int hair, const V *begin);
};
using Bundles = std::vector<Bundle>;

Stand fitted_stand(const Path &shape);
int write(const StageContext &ctx, const Path &path, const Bundles &bundles, const Stand &stand,
          bool guarded = false, const Checks &checks = {});
int write(const StageContext &ctx, const Path &path, const Bundles &bundles, const Stand &stand,
          const D &obstacles);
} // namespace hair
