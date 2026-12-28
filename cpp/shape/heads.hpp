// Read the head basis, skin topology and tracked landmark attachments.
#pragma once
#include "core/vector.hpp"
#include "core/masks.hpp"
#include "core/scene.hpp"
#include "core/images.hpp"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <map>
#include <unordered_map>
#include <set>
#include <span>
#include <sstream>
#include <iomanip>
#include <cstdio>

extern "C" {
int ll_cached(void *, const char *, int, int, const int *, float *, int *);
int ll_near6(int, const double *, int, const double *, int *);
}

namespace solve {
namespace fs = std::filesystem;
using match::Camera;
using match::check;
using match::D;
using match::Mesh;
using match::note;
using match::V;
using I = std::vector<int>;
using F = std::vector<float>;
using Pair = std::array<double, 2>;
using Tri = std::array<int, 3>;
using Edge = std::array<int, 2>;
using Params = std::array<double, 7>;
using Line = std::vector<Pair>;
constexpr V pivot{0, 6, 175};
constexpr int modes = 28;
constexpr double deg = std::numbers::pi / 180;
constexpr double unit = .03;
constexpr Params touch{.01, .01, .01, .1, .1, .001, .0001};
using geometry::operator+;
using geometry::operator-;
using geometry::operator*;
using geometry::cross;
using geometry::dot;
using geometry::length;
using geometry::normal;
using geometry::Vec;
V vertex(const double *p, int i);
double num(id value);
int index(id value, int count);
NSArray *array(id value, size_t size = SIZE_MAX);
NSDictionary *dict(id value);
template <size_t N> Vec<N> vec(NSArray *a);
Line line(NSArray *a);
I unique(I ids);
I thin(const I &ids, int n);
using skin::parallel;

struct Spot {
    Tri ids;
    V weights;
    V get(const double *p) const;
};
using Places = std::map<std::string, std::vector<Spot>>;
Places read_places(const fs::path &path, int n);

// NumPy savez writes a sequence of stored ZIP64 records. Model files are
// read only in memory, validating shape, byte order and CRC for every entry.
struct MarkFile {
    std::map<std::string, std::vector<unsigned char>> files;
    explicit MarkFile(const fs::path &file);
    template <class T> std::vector<T> read(const std::string &prefix, int yaw, int cols) const;
};

struct Basis {
    Mesh mesh, skin;
    I verts;
    int n, dim;
    D ways;
    explicit Basis(const fs::path &path, bool direct_svd = false);
    D whole(const D &x, const D &moved) const;
};
} // namespace solve
