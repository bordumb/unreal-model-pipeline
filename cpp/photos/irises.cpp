// Fit the iris and pupil from radial gradients.
#include "core/core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
#define FN static inline
#define READ const
#include "core/iris.inc"

namespace {
using Point = std::array<double, 5>;
constexpr int samples = 90;
double score(float *steps) {
    auto last = std::remove(steps, steps + samples, -2.f);
    int n = int(last - steps);
    if (n < 18)
        return 0;
    auto mid = steps + n / 2;
    std::nth_element(steps, mid, last);
    double cap = .05 + (n % 2 ? *mid : (*mid + *std::max_element(steps, mid)) * .5);
    double sum = 0, square = 0, trim = 0;
    for (int i = 0; i < n; ++i) {
        double v = steps[i];
        sum += v;
        square += v * v;
        trim += std::min(cap, std::max(-.02, v));
    }
    return trim / n - .3 * std::sqrt(std::max(0., square / n - (sum / n) * (sum / n)));
}
struct Trial {
    Point q;
    double cost;
};
template <class F> Point refine(Point first, double dx, double dr, F cost) {
    std::array<Trial, 6> simplex;
    for (int i = 0; i < 6; ++i) {
        Point q = first;
        if (i)
            q[i - 1] += i == 5 ? dr : dx;
        simplex[i] = {q, cost(q)};
    }
    for (int iter = 0; iter < 2000; ++iter) {
        std::stable_sort(simplex.begin(), simplex.end(), [](auto &a, auto &b) { return a.cost < b.cost; });
        auto &worst = simplex.back();
        Point mid{};
        double width = 0;
        for (int k = 0; k < 5; ++k)
            for (int i = 0; i < 5; ++i) {
                mid[k] += simplex[i].q[k] / 5;
                width = std::max(width, std::abs(simplex[i + 1].q[k] - simplex[0].q[k]));
            }
        if (width <= .02 && worst.cost - simplex[0].cost <= 1e-5)
            break;
        auto trial = [&](double factor) {
            Point q{};
            for (int i = 0; i < 5; ++i)
                q[i] = mid[i] + factor * (mid[i] - worst.q[i]);
            return Trial{q, cost(q)};
        };
        auto r = trial(1);
        if (r.cost < simplex[0].cost) {
            auto e = trial(2);
            worst = e.cost < r.cost ? e : r;
        } else if (r.cost < simplex[4].cost)
            worst = r;
        else {
            bool outside = r.cost < worst.cost;
            auto c = trial(outside ? .5 : -.5);
            if (outside ? c.cost <= r.cost : c.cost < worst.cost)
                worst = c;
            else
                for (int i = 1; i < 6; ++i) {
                    auto &a = simplex[i];
                    for (int k = 0; k < 5; ++k)
                        a.q[k] = .5 * (a.q[k] + simplex[0].q[k]);
                    a.cost = cost(a.q);
                }
        }
    }
    return simplex[0].q;
}
} // namespace
extern "C" int ll_circles(int device, const char *path, int w, int h, const float *grey, const float *masks,
                          const double *at, double low, double high, double reach, double wide, double *out,
                          Timing *time) {
    return checked([&] {
        auto start = Clock::now();
        require(grey && masks && at && out && time && w > 1 && h > 1 && int64_t(w) * h <= INT32_MAX / 2 &&
                    low > 0 && high > low && wide > 0 && reach > 0,
                "bad eye search");
        *time = {};
        constexpr int count = 11 * 11 * 11 * 2;
        std::vector<float> rays(samples * 2), trials(count * 4), steps(count * samples);
        for (int i = 0; i < samples; ++i) {
            double theta = i * 2 * std::acos(-1.) / samples;
            rays[2 * i] = float(std::cos(theta));
            rays[2 * i + 1] = float(std::sin(theta));
        }
        for (int i = 0; i < count; ++i) {
            int eye = i % 2, k = i / 2;
            trials[4 * i] = float(at[2 * eye] + reach * ((k / 11) % 11 - 5) / 5);
            trials[4 * i + 1] = float(at[2 * eye + 1] + reach * (k % 11 - 5) / 5);
            trials[4 * i + 2] = float(low + (high - low) * (k / 121) / 10);
            trials[4 * i + 3] = float(wide);
        }
        Job job{Iris,
                count * samples,
                w,
                h,
                1,
                samples,
                path,
                {grey, masks, trials.data(), rays.data()},
                {size_t(w) * h * 4, size_t(w) * h * 8, trials.size() * 4, rays.size() * 4},
                steps.data(),
                steps.size() * 4};
        execute(device, job, *time);
        Point first{};
        double best = -1e10;
        for (int k = 0; k < 11; ++k) {
            double top[2] = {-1e10, -1e10};
            Point q{};
            for (int i = k * 242; i < (k + 1) * 242; ++i) {
                int eye = i % 2;
                double v = score(steps.data() + i * samples);
                if (v >= top[eye]) {
                    top[eye] = v;
                    q[2 * eye] = trials[i * 4];
                    q[2 * eye + 1] = trials[i * 4 + 1];
                    q[4] = trials[i * 4 + 2];
                }
            }
            if (top[0] + top[1] > best) {
                best = top[0] + top[1];
                first = q;
            }
        }
        auto evaluate = [&](const Point &q, int eye) {
            float edge[samples];
            for (int i = 0; i < samples; ++i)
                edge[i] = iris_edge(grey, masks + eye * w * h, w, h, float(q[eye * 2]), float(q[eye * 2 + 1]),
                                    float(q[4]), float(wide), rays[2 * i], rays[2 * i + 1]);
            return score(edge);
        };
        auto q = refine(first, reach / 10, (high - low) / 11, [&](const Point &p) {
            if (p[4] <= 0)
                return 10.;
            return -evaluate(p, 0) - evaluate(p, 1);
        });
        for (int i = 0; i < 2; ++i) {
            out[4 * i] = q[2 * i];
            out[4 * i + 1] = q[2 * i + 1];
            out[4 * i + 2] = q[4];
            out[4 * i + 3] = evaluate(q, i);
        }
        time->elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    });
}

extern "C" int ll_fold(int n, int m, const double *cost, int *path) {
    return checked([&] {
        require(n > 0 && m > 0 && int64_t(n) * m < INT32_MAX && cost && path, "bad lid strip");
        std::vector<double> best(n), next(n);
        std::vector<int> back(n * m);
        for (int i = 0; i < n; ++i)
            best[i] = cost[i * m];
        for (int j = 1; j < m; ++j) {
            for (int i = 0; i < n; ++i) {
                double value = INFINITY;
                for (int k = std::max(0, i - 3); k <= std::min(i + 3, n - 1); ++k) {
                    double trial = best[k] + .1 * std::abs(i - k);
                    if (trial < value) {
                        value = trial;
                        back[j * n + i] = k;
                    }
                }
                next[i] = value + cost[i * m + j];
            }
            next.swap(best);
        }
        path[m - 1] = int(std::min_element(best.begin(), best.end()) - best.begin());
        for (int j = m - 1; j > 0; --j)
            path[j - 1] = back[j * n + path[j]];
    });
}
