// Measure alignment, foreground and edge quality independently of rendering.
#pragma once
#include "core/masks.hpp"
#include "core/transfer.hpp"
#include "app/stage.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <dispatch/dispatch.h>
#include <vector>
#include <optional>
#include <numeric>
#include <map>

// This image-space checker deliberately has no dependencies on the camera,
// segmentation, texture, rasterisation or geometry code that generated the render.
namespace score {
using B = std::vector<unsigned char>;
using D = std::vector<double>;
using I = std::vector<int>;
using V = std::array<double, 3>;
using XY = std::array<double, 2>;
constexpr int reach = 8, few = 12, contrast = 25;
using skin::each;
using skin::parallel;
void note(const StageContext &ctx, const std::string &key, Clock::time_point start, Timing t = {});
double sq(double v);
int reflect(int i, int n);
double quantile(double *p, int n, double fraction = .5);
double median(D &x);
using srgb::linear;

struct Grid {
    int w, h;
    int count() const;
    D blur(const D &source, double sigma) const;
    V wall(const B &rgb) const;
    B person(const B &rgb, V bg) const;
    // Exact Euclidean distances via the lower envelope of one parabola
    // per occupied column. No dependence on the production depth buffer.
    D distance(const B &mask, bool to) const;
    // Integer sample plane to cubic B-spline coefficients. Repeated edge
    // samples and a 12-pixel pad reproduce nearest extension at the boundary.
    D spline(const D &src) const;

    // Solve the robust local alignment after removing the fitted DC offset.
    // A rank-one patch only constrains the displacement along its gradient.
    XY shift(const B &photo, const B &render, const I &where) const;
};
struct Edge {
    int x, y;
    double offset, photoWidth, renderWidth;
};
struct Outline {
    std::vector<Edge> points;
    double clear;
};
using Line = std::array<V, 129>;
V line_level(const Line &line, int first, int end);
V difference(const Line &line, V &outer);
XY crossing(const Line &line);
Outline edge(Grid g, const B &photo, const B &render, const B &him);

struct Eyes {
    std::vector<XY> spots;
    double radius = 0;
    std::optional<XY> lines;
};
std::optional<double> eye_error(Grid g, const B &photo, const B &render, const Eyes &eyes);
} // namespace score
