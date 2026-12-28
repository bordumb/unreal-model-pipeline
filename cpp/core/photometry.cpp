// Measure lighting and convert between sRGB and linear colour.
#include "photometry.hpp"
#include "transfer.hpp"
#include "core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif

namespace photometry {
double median(std::vector<double> &v, const char *empty) {
    require(!v.empty(), empty);
    auto mid = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), mid, v.end());
    return v.size() % 2 ? *mid : (*mid + *std::max_element(v.begin(), mid)) * .5;
}
} // namespace photometry

namespace {
using photometry::median;
using Vec = std::vector<double>;
using Indices = std::vector<int>;
// Active-set NNLS on the regularised normal matrix. Recompute Cholesky
// only for the selected lamps. Each inactive coefficient stays zero.
Vec nonnegative(const Vec &gram, const Vec &rhs, int n) {
    Vec x(n), trial(n), lower(n * n);
    Indices active;
    double tol = 1e-13 * std::max(1., *std::max_element(rhs.begin(), rhs.end()));
    for (int round = 0; round < 6 * n + 10; round++) {
        double max_gain = tol;
        int add = -1;
        for (int j = 0; j < n; ++j) {
            if (x[j] > 0)
                continue;
            double gain = rhs[j];
            for (int k : active)
                gain -= gram[j * n + k] * x[k];
            if (gain > max_gain) {
                add = j;
                max_gain = gain;
            }
        }
        if (add < 0)
            return x;
        active.push_back(add);
        while (!active.empty()) {
            int m = int(active.size());
            std::fill(trial.begin(), trial.end(), 0.);
            for (int i = 0; i < m; ++i) {
                int u = active[i];
                for (int j = 0; j <= i; ++j) {
                    double v = gram[u * n + active[j]];
                    for (int k = 0; k < j; ++k)
                        v -= lower[i * n + k] * lower[j * n + k];
                    if (i == j)
                        require(v > 0, "singular lamp system");
                    lower[i * n + j] = i == j ? std::sqrt(v) : v / lower[j * n + j];
                }
                double value = rhs[u];
                for (int j = 0; j < i; ++j)
                    value -= lower[i * n + j] * trial[active[j]];
                trial[u] = value / lower[i * n + i];
            }
            for (int i = m - 1; i >= 0; --i) {
                double value = trial[active[i]];
                for (int j = i + 1; j < m; ++j)
                    value -= lower[j * n + i] * trial[active[j]];
                trial[active[i]] = value / lower[i * n + i];
            }
            double alpha = 1;
            int remove = -1;
            for (int j : active)
                if (trial[j] <= 0) {
                    double fraction = x[j] > 0 ? x[j] / (x[j] - trial[j]) : 0;
                    if (fraction <= alpha) {
                        alpha = fraction;
                        remove = j;
                    }
                }
            if (remove < 0) {
                x = trial;
                break;
            }
            for (int j : active)
                x[j] = std::max(0., x[j] + alpha * (trial[j] - x[j]));
            x[remove] = 0;
            active.erase(std::find(active.begin(), active.end(), remove));
        }
    }
    throw std::runtime_error("lamp NNLS did not converge");
}

// Only rows that can influence the solution enter the repeated matrix
// products. Report residuals for all spots at the end.
Vec fit(const double *light, const double *seen, const double *trust, int columns, const Indices &use,
        const Indices &valid, const Vec &even, int rounds, double hold, Vec &power) {
    int m = int(valid.size()), n = int(use.size());
    Vec a(m * n), weighted(m * n), gram(n * n), rhs(n), x(n), robust(m, 1.), diff(m), errors;
    errors.reserve(m);
    for (int i = 0; i < m; ++i) {
        int row = valid[i];
        for (int j = 0; j < n; ++j) {
            double value = light[row * columns + use[j]];
            a[i * n + j] = value;
            power[j] += value * trust[row];
        }
    }
    for (int iteration = 0; iteration < rounds; ++iteration) {
        std::fill(rhs.begin(), rhs.end(), 0.);
        for (int i = 0; i < m; ++i) {
            int row = valid[i];
            double w = trust[row] * robust[i] * even[row] * even[row];
            for (int j = 0; j < n; ++j) {
                double v = weighted[i * n + j] = a[i * n + j] * w;
                rhs[j] += v * seen[row];
            }
        }
#ifdef __APPLE__
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, m, 1., weighted.data(), n, a.data(), n, 0.,
                    gram.data(), n);
#else
        std::fill(gram.begin(), gram.end(), 0.);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    gram[j * n + k] += weighted[i * n + j] * a[i * n + k];
#endif
        double trace = 0;
        for (int j = 0; j < n; ++j)
            trace += gram[j * n + j];
        require(trace > 0 && std::isfinite(trace), "no light on reliable samples");
        for (int j = 0; j < n; ++j)
            gram[j * n + j] += hold * hold * trace / n;
        x = nonnegative(gram, rhs, n);
        if (iteration + 1 == rounds)
            break;
        errors.clear();
        for (int i = 0; i < m; ++i) {
            int row = valid[i];
            double v = std::inner_product(x.begin(), x.end(), a.begin() + i * n, 0.);
            diff[i] = (v - seen[row]) * even[row];
            if (trust[row] > .3)
                errors.push_back(std::abs(diff[i]));
        }
        double scale = 3 * median(errors) + .01;
        for (int i = 0; i < m; ++i) {
            double d = diff[i] / scale;
            robust[i] = 1 / (1 + d * d);
        }
    }
    for (int j = 0; j < n; ++j)
        power[j] *= x[j];
    return x;
}

template <class F> void blocks(int n, F fn) {
    int count = (n - 1) / 8192 + 1;
#ifdef __APPLE__
    dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &fn,
                     [](void *f, size_t k) { (*static_cast<F *>(f))(int(k)); });
#else
    for (int k = 0; k < count; ++k)
        fn(k);
#endif
}
} // namespace

extern "C" int ll_lamps(int n, int columns, const double *light, const double *seen, const double *trust,
                        int keep, int rounds, double hold, int *which, double *strength, double *off) {
    return checked([&] {
        require(n > 0 && columns > 0 && columns <= 256 && int64_t(n) * columns <= INT32_MAX && keep > 0 &&
                    keep <= columns && rounds > 0 && hold > 0 && light && seen && trust && which &&
                    strength && off,
                "invalid lamp fit");
        Vec reliable, even(n);
        Indices valid, use(columns);
        std::iota(use.begin(), use.end(), 0);
        for (int i = 0; i < n; ++i) {
            require(std::isfinite(seen[i]) && std::isfinite(trust[i]) && trust[i] >= 0,
                    "invalid observation");
            if (trust[i] > .3)
                reliable.push_back(seen[i]);
            if (trust[i] > 0)
                valid.push_back(i);
        }
        double floor = .05 * median(reliable);
        require(floor > 0, "no exposed skin");
        for (int i = 0; i < n; ++i)
            even[i] = 1 / (seen[i] + floor);
        while (true) {
            int count = int(use.size());
            Vec power(count);
            auto x = fit(light, seen, trust, columns, use, valid, even, rounds, hold, power);
            if (count == keep) {
                std::copy(use.begin(), use.end(), which);
                std::copy(x.begin(), x.end(), strength);
                for (int i = 0; i < n; ++i) {
                    double v = 0;
                    for (int j = 0; j < count; ++j)
                        v += light[i * columns + use[j]] * x[j];
                    off[i] = (v - seen[i]) * even[i];
                }
                return;
            }
            // Last column is the sky. Break equal-power ties by input order.
            Indices order(count - 1);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return power[i] < power[j]; });
            int drop = std::max(1, std::min(count - keep, count / 4));
            for (int i = 0; i < drop; ++i)
                use[order[i]] = -1;
            use.erase(std::remove(use.begin(), use.end(), -1), use.end());
        }
    });
}

// The table is indexed by the exact 8-bit code. The inverse thresholds
// are stored in linear space so a full map needs no per-pixel powers.
extern "C" int ll_srgb(int n, int decode, const void *src, void *dst) {
    return checked([&] {
        require(n > 0 && n < INT32_MAX / 3 && src && dst, "invalid colour image");
        const auto &linear = srgb::table();
        static const auto cuts = [] {
            std::array<double, 255> lut{};
            for (int i = 0; i < 255; ++i) {
                double v = (i + .5) / 255.;
                lut[i] = srgb::decode(v);
            }
            return lut;
        }();
        blocks(n, [&](int k) {
            for (int i = k * 8192; i < std::min(n, (k + 1) * 8192); ++i)
                for (int j = 0; j < 3; ++j) {
                    int a = i * 3 + j, b = i * 3 + 2 - j;
                    if (decode)
                        static_cast<double *>(dst)[b] = linear[static_cast<const uint8_t *>(src)[a]];
                    else {
                        double value = static_cast<const double *>(src)[a];
                        static_cast<uint8_t *>(dst)[b] =
                            uint8_t(std::upper_bound(cuts.begin(), cuts.end(), value) - cuts.begin());
                    }
                }
        });
    });
}
