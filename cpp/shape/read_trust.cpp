// Solve a robust camera fit in scaled coordinates, with a thin-SVD trust region.
#include "read_trust.hpp"

namespace solve {
ThinSvd::ThinSvd(D &matrix, int m, int n) {
    require(m > 0 && n > 0 && matrix.size() == size_t(m) * n, "invalid singular value input");
    int rank = std::min(m, n);
    u.resize(size_t(m) * rank);
    s.resize(rank);
    vt.resize(size_t(n) * rank);
    I ints(8 * rank);
    D work(1);
    int info = 0, len = -1;
    auto svd = [&] {
        dgesdd_("S", &m, &n, matrix.data(), &m, s.data(), u.data(), &m, vt.data(), &rank, work.data(), &len,
                ints.data(), &info);
        require(!info, "thin SVD failed");
    };
    svd();
    require(work[0] > 0 && work[0] < INT_MAX, "invalid SVD workspace");
    len = int(work[0]);
    work.resize(len);
    svd();
}

// Pairwise FP64 summation of contiguous samples in the camera fit.
double grouped(const double *first, size_t n) {
    if (n > 128) {
        size_t m = (n / 2) & ~size_t(7);
        return grouped(first, m) + grouped(first + m, n - m);
    }
    std::array<double, 8> v{};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++)
            v[k] += first[i + k];
    double s = (v[0] + v[1] + (v[2] + v[3])) + (v[4] + v[5] + (v[6] + v[7]));
    for (; i < n; i++)
        s += first[i];
    return s;
}

namespace {
double norm(const D &v) { return std::sqrt(cblas_ddot(v.size(), v.data(), 1, v.data(), 1)); }
double loss(const D &r) {
    D values;
    values.reserve(r.size());
    for (double v : r)
        values.push_back(4 * (std::sqrt(1 + v * v * .25) - 1));
    return grouped(values.data(), values.size());
}
// The unconstrained step is cheap once U and V have been computed.
// If it is too long, bracket the secular root, updating the multiplier
// and reusing it on rejected trials at the smaller radius.
D trial(int m, const ThinSvd &fit, const D &uf, double radius, double &lambda) {
    int n = uf.size();
    const auto &s = fit.s;
    const auto &vt = fit.vt;
    D suf(n);
    for (int i = 0; i < n; i++)
        suf[i] = s[i] * uf[i];
    D v(n), w(n), den(n);
    auto transform = [&] {
        cblas_dgemv(CblasColMajor, CblasTrans, n, n, -1, vt.data(), n, w.data(), 1, 0, v.data(), 1);
    };
    auto full = s.back() > DBL_EPSILON * m * s[0];
    if (full) {
        for (int i = 0; i < n; i++)
            w[i] = uf[i] / s[i];
        transform();
    }
    int relax = 0;
    if (full && norm(v) <= radius)
        lambda = 0;
    else {
        auto correction = [&](double alpha) {
            for (int i = 0; i < n; i++) {
                double d = s[i] * s[i] + alpha;
                w[i] = suf[i] / d;
                den[i] = suf[i] * suf[i] / std::pow(d, 3.);
            }
            double length = norm(w), slope = -grouped(den.data(), n) / length;
            return std::pair{length - radius, (length - radius) / slope};
        };
        double low = full ? -correction(0).second : 0, high = norm(suf) / radius;
        while (relax < 10) {
            ++relax;
            if (lambda < low || lambda > high || (!full && lambda == 0))
                lambda = std::max(.001 * high, std::sqrt(low * high));
            auto [err, ratio] = correction(lambda);
            if (err < 0)
                high = lambda;
            low = std::max(low, lambda - ratio);
            lambda -= (err + radius) * ratio / radius;
            if (std::abs(err) < .01 * radius)
                break;
        }
        for (int i = 0; i < n; i++)
            w[i] = suf[i] / (s[i] * s[i] + lambda);
        transform();
        double factor = radius / norm(v);
        for (auto &a : v)
            a *= factor;
    }
    return v;
}
} // namespace

void refine_cameras(D &x, const D &scales, const std::function<D(const D &)> &residual) {
    auto r = residual(x);
    int n = x.size(), m = r.size();
    require(n && m >= n && scales.size() == x.size(), "invalid camera system");
    D init(n);
    for (int i = 0; i < n; i++)
        init[i] = x[i] * (1 / scales[i]);
    double radius = norm(init), lambda = 0;
    if (radius == 0)
        radius = 1;
    int calls = 1;
    while (calls < 40) {
        // Match the signed forward step and apply the soft-L1 curvature before scaling columns.
        D jac(m * n), a(m * n), b(m);
        for (int i = 0; i < n; i++) {
            auto q = x;
            q[i] += (x[i] < 0 ? -1. : 1.) * std::sqrt(DBL_EPSILON) * std::max(1., std::abs(x[i]));
            auto hi = residual(q);
            for (int k = 0; k < m; k++)
                jac[i * m + k] = (hi[k] - r[k]) / (q[i] - x[i]);
        }
        for (int k = 0; k < m; k++) {
            double t = 1 + r[k] * r[k] * .25;
            double r1 = std::pow(t, -.5), r2 = -.125 * std::pow(t, -1.5);
            double w = std::sqrt(std::max(DBL_EPSILON, r1 + 2 * r2 * (r[k] * r[k])));
            for (int i = 0; i < n; i++) {
                jac[i * m + k] *= w;
                a[i * m + k] = jac[i * m + k] * scales[i];
            }
            b[k] = r[k] * (r1 / w);
        }
        D g(n);
        cblas_dgemv(CblasColMajor, CblasTrans, m, n, 1, jac.data(), m, b.data(), 1, 0, g.data(), 1);
        double gnorm = 0.;
        for (int i = 0; i < n; i++) {
            gnorm = std::max(gnorm, std::abs(g[i]));
            g[i] *= scales[i];
        }
        if (gnorm < 1e-8)
            break;
        D uf(n), at(a);
        ThinSvd fit(at, m, n);
        cblas_dgemv(CblasColMajor, CblasTrans, m, n, 1, fit.u.data(), m, b.data(), 1, 0, uf.data(), 1);

        double start = loss(r);
        bool done = false;
        while (calls < 40) {
            auto v = trial(m, fit, uf, radius, lambda);
            auto xt = x;
            D dx(n), ap(m);
            for (int i = 0; i < n; i++)
                xt[i] += (dx[i] = v[i] * scales[i]);
            auto y = residual(xt);
            cblas_dgemv(CblasColMajor, CblasNoTrans, m, n, 1, a.data(), m, v.data(), 1, 0, ap.data(), 1);
            double decrease = start - loss(y);
            double pred =
                -cblas_ddot(n, g.data(), 1, v.data(), 1) - .5 * cblas_ddot(m, ap.data(), 1, ap.data(), 1);
            double ratio = pred > 0 ? decrease / pred : (pred == 0 && decrease == 0 ? 1. : 0.);
            double next = ratio < .25                             ? .25 * norm(v)
                          : ratio > .75 && norm(v) > .95 * radius ? 2 * radius
                                                                  : radius;
            done = (decrease < 1e-8 * start && ratio > .25) || norm(dx) < 1e-8 * (1e-8 + norm(x));
            ++calls;
            lambda *= radius / next;
            radius = next;
            if (decrease > 0) {
                x.swap(xt);
                r.swap(y);
                break;
            }
            if (done)
                break;
        }
        if (done)
            break;
    }
}
} // namespace solve
