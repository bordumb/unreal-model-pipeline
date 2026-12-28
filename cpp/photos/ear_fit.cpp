// Optimize the ear shape against measured features.
// Reverse derivatives for the local ear/nose fit. Each trial owns its
// optimiser and scratch arrays. Only one bilinear neighbourhood per sample.
#include "ear_fit.hpp"
#include "core/core.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
namespace reader {
float cubic(float x) {
    x = std::abs(x);
    if (x < 1)
        return (1.25f * x - 2.25f) * x * x + 1;
    return ((-0.75f * x + 3.75f) * x - 6) * x + 3;
}
} // namespace reader

namespace {
using reader::cubic;
constexpr int dim = 6 + 2 * 64;
using Vec = std::array<double, dim>;
struct Spline {
    int index[16];
    float weight[16];
};
Spline spline(float x, float y) {
    Spline result;
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) {
            int u = int(std::floor(x)) + i - 1, v = int(std::floor(y)) + j - 1, k = j * 4 + i;
            result.index[k] = 8 * std::clamp(v, 0, 7) + std::clamp(u, 0, 7);
            result.weight[k] = cubic(x - u) * cubic(y - v);
        }
    return result;
}

struct Pixel {
    float value, dx, dy;
};
struct Bilinear {
    const float *s[4];
    float x, y;
    Bilinear(const float *im, int w, int h, float u, float v) {
        int l = int(std::floor(u)), t = int(std::floor(v));
        x = u - l;
        y = v - t;
        static const float black[6] = {};
        for (int k = 0; k < 4; k++) {
            int a = l + (k & 1), b = t + (k >> 1);
            s[k] = (a < 0 || b < 0 || a >= w || b >= h) ? black : im + (b * w + a) * 6;
        }
    }
    Pixel sample(int k) const {
        float a = s[0][k], b = s[1][k], c = s[2][k], d = s[3][k];
        float u = a + x * (b - a), v = c + x * (d - c);
        return {u + y * (v - u), (b - a) + y * (d - c - b + a), v - u};
    }
};
struct Model {
    int w, h, inner, edges, count;
    const float *image, *points, *info;
    const double *limit;
    std::vector<Spline> weights;
    double variance = 0;

    void refine(double *input, double *moments, double *result, int rounds, int initial, double stiff) const {
        const bool deform = stiff > 0;
        int n = deform ? dim : 6;
        double *first = moments, *second = moments + dim;
        std::vector<Pixel> sampled(inner);
        std::vector<float> dx(count), dy(count);
        for (int iter = initial + 1; iter <= initial + rounds; iter++) {
            Vec g{};
            double a = input[2] * limit[2], c = cos(a), s = sin(a);
            double sx = exp(input[3] * limit[3]), sy = exp(input[4] * limit[4]), shear = input[5] * limit[5];
            double tx = info[6] + input[0] * limit[0], ty = info[7] + input[1] * limit[1];
            double sum = 0, squares = 0, dot = 0, edge = 0, wall = 0;
            for (int i = 0; i < count; i++) {
                const float *p = points + 5 * i;
                double u = sx * p[0] + shear * p[1], v = sy * p[1];
                double x = tx + c * u - s * v, y = ty + s * u + c * v;
                if (deform) {
                    auto &b = weights[i];
                    for (int k = 0; k < 16; k++) {
                        x += b.weight[k] * input[6 + b.index[k]];
                        y += b.weight[k] * input[70 + b.index[k]];
                    }
                }
                Bilinear sample(image, w, h, x, y);
                if (i < inner) {
                    Pixel pix = sample.sample(0);
                    sampled[i] = pix;
                    double value = pix.value;
                    sum += value;
                    squares += value * value;
                    dot += value * p[2];
                } else if (i < inner + edges) {
                    Pixel gx = sample.sample(1), gy = sample.sample(2), rx = sample.sample(3),
                          ry = sample.sample(4);
                    float tint = rx.value * p[3] + ry.value * p[4];
                    float value = gx.value * p[3] + gy.value * p[4] + 2 * std::abs(tint);
                    float denom = std::abs(value) + info[3], k = tint > 0 ? 2 : (tint < 0 ? -2 : 0);
                    edge += value / denom;
                    float r = -info[4] * info[3] / (edges * denom * denom);
                    dx[i] = r * ((gx.dx + k * rx.dx) * p[3] + (gy.dx + k * ry.dx) * p[4]);
                    dy[i] = r * ((gx.dy + k * rx.dy) * p[3] + (gy.dy + k * ry.dy) * p[4]);
                } else {
                    Pixel pix = sample.sample(5);
                    float delta = pix.value - p[2],
                          r = info[5] * ((delta > 0) - (delta < 0)) / (count - inner - edges);
                    wall += std::abs(delta);
                    dx[i] = r * pix.dx;
                    dy[i] = r * pix.dy;
                }
            }
            double mean = sum / inner, den = sqrt(std::max(0., squares - mean * sum) * variance + 1e-12);
            double normal = dot * variance / (den * den * den);
            result[1] = 1 - dot / den;
            result[0] = result[1] + info[4] * (1 - edge / edges) + info[5] * wall / (count - inner - edges);
            // Coarse trial selection compares the regularised objective.
            // The reported post-warp misfit excludes these optimisation priors.
            if (!deform)
                for (int j = 0; j < 6; ++j)
                    result[0] += .005 * input[j] * input[j];
            for (int i = 0; i < count; i++) {
                const float *p = points + 5 * i;
                if (i < inner) {
                    auto pix = sampled[i];
                    double r = normal * (pix.value - mean) - p[2] / den;
                    dx[i] = pix.dx * r;
                    dy[i] = pix.dy * r;
                }
                double gu = dx[i] * c + dy[i] * s, gv = -dx[i] * s + dy[i] * c;
                g[0] += dx[i];
                g[1] += dy[i];
                g[2] += gv * (sx * p[0] + shear * p[1]) - gu * sy * p[1];
                g[3] += gu * sx * p[0];
                g[4] += gv * sy * p[1];
                g[5] += gu * p[1];
                if (deform) {
                    auto &b = weights[i];
                    for (int k = 0; k < 16; k++) {
                        g[6 + b.index[k]] += b.weight[k] * dx[i];
                        g[70 + b.index[k]] += b.weight[k] * dy[i];
                    }
                }
            }
            for (int j = 0; j < 6; j++)
                g[j] = g[j] * limit[j] + 0.01 * input[j];
            if (deform) {
                for (int j = 6; j < dim; j++) {
                    g[j] += 0.0006 / 128 * input[j];
                    for (int stride : {1, 8}) {
                        if (((j - 6) / stride) % 8 > 5)
                            continue;
                        double r = stiff / 48 * (input[j] - 2 * input[j + stride] + input[j + 2 * stride]);
                        g[j] += r;
                        g[j + stride] -= 2 * r;
                        g[j + 2 * stride] += r;
                    }
                }
            }
            double bias1 = 1 - std::pow(.9, iter), bias2 = 1 - std::pow(.999, iter);
            for (int j = 0; j < n; j++) {
                first[j] = .9 * first[j] + .1 * g[j];
                second[j] = .999 * second[j] + .001 * g[j] * g[j];
                double lr = deform ? (j < 6 ? .01 : .15) : .05;
                input[j] -= lr * (first[j] / bias1) / (sqrt(second[j] / bias2) + 1e-8);
            }
        }
    }
};
} // namespace

extern "C" int ll_fit(int w, int h, const float *image, const float *points, const float *info,
                      const double *limit, int trials, int rounds, int initial, double stiff, double *params,
                      double *states, double *result) {
    return checked([&] {
        int a = int(info[0]), b = int(info[1]), n = a + b + int(info[2]);
        require(w > 0 && h > 0 && a > 0 && b > 0 && n > a + b && rounds > 0 && trials > 0,
                "empty fitting inputs");
        Model model{w, h, a, b, n, image, points, info, limit, {}};
        for (int i = 0; i < a; i++)
            model.variance += double(points[i * 5 + 2]) * points[i * 5 + 2];
        if (stiff > 0) {
            model.weights.reserve(n);
            for (int i = 0; i < n; i++) {
                model.weights.push_back(
                    spline((points[i * 5] + info[8]) * info[10], (points[i * 5 + 1] + info[9]) * info[11]));
            }
        }
        auto fit = [&](int i) {
            model.refine(params + i * dim, states + i * 2 * dim, result + i * 2, rounds, initial, stiff);
        };
#ifdef __APPLE__
        dispatch_apply_f(trials, DISPATCH_APPLY_AUTO, &fit,
                         [](void *ctx, size_t i) { (*static_cast<decltype(fit) *>(ctx))(int(i)); });
#else
        for (int i = 0; i < trials; i++)
            fit(i);
#endif
    });
}
