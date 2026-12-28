// Solve the sparse smoothness constraints, then fit and refine the scalp silhouette.
#define ACCELERATE_NEW_LAPACK
#include "hair/ground.hpp"
#include "hair/taper.hpp"
#include <opencv2/imgproc.hpp>
#include <Accelerate/Accelerate.h>
#include <map>
#include <iostream>

namespace hair {
using Edge = std::pair<int, double>;
using Graph = std::vector<std::vector<Edge>>;
// cKDTree accumulates squared distances using fused operations. Its row
// sums use the first coefficient followed by a pairwise reduction over the
// others. Preserve both orders before applying diagonal regularization.
static double weight_sum(const Edge *v, int n) {
    if (n < 8) {
        double total = 0;
        for (int j = 0; j < n; j++)
            total += v[j].second;
        return total;
    }
    if (n > 128) {
        int k = (n / 16) * 8;
        return weight_sum(v, k) + weight_sum(v + k, n - k);
    }
    double lanes[8];
    for (int j = 0; j < 8; j++)
        lanes[j] = v[j].second;
    int i = 8;
    for (; i + 7 < n; i += 8)
        for (int j = 0; j < 8; j++)
            lanes[j] += v[i + j].second;
    double value =
        ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (; i < n; i++)
        value += v[i].second;
    return value;
}

template <int K> Graph laplace(const Tree &tree, const Points &p) {
    int n = int(p.size());
    Graph result(n);
    std::vector<Neighbours<K + 1>> all(n);
    each(n, [&](int i) { all[i] = tree.query<K + 1>(p[i]); });
    for (int i = 0; i < n; i++)
        for (int t = 1; t <= K; t++) {
            int j = all[i].ids[t];
            V delta = p[i] - p[j];
            double r =
                std::sqrt(std::fma(delta[2], delta[2], std::fma(delta[1], delta[1], delta[0] * delta[0])));
            double weight = -.5 / square(std::max(r, 1e-3));
            result[i].emplace_back(j, weight);
            result[j].emplace_back(i, weight);
        }
    each(n, [&](int i) {
        auto &row = result[i];
        std::sort(row.begin(), row.end());
        int count = 0;
        for (auto [j, w] : row) {
            if (count && row[count - 1].first == j)
                row[count - 1].second += w;
            else
                row[count++] = {j, w};
        }
        row.resize(count);
        double diagonal = -(row[0].second + weight_sum(row.data() + 1, count - 1));
        row.insert(std::lower_bound(row.begin(), row.end(), Edge{i, 0}), {i, diagonal});
    });
    return result;
}

// Symmetric positive definite scalp field. Accelerate vector updates preserve
// double precision across the long and poorly conditioned sparse recurrence.
static D solve_field(const StageContext &ctx, const Graph &graph, const D &sure, D said, bool current,
                     bool front, Clock::time_point start) {
    const bool strict = (current || LL_FRONT_JACOBI) && front;
    const bool jacobi = current || strict;
    const char *solver = front ? "hair.scalp.jacobi" : "hair.scalp.paired_jacobi";
    int n = int(said.size());
    I col(n + 1), index;
    D values, diagonal(jacobi ? n : 0), rhs(jacobi ? n : 0), z(jacobi ? n : 0);
    for (int i = 0; i < n; i++) {
        for (auto [j, w] : graph[i]) {
            index.push_back(j);
            // Keep SciPy's two roundings (.02 * L, then scaling by 1/200).
            // Collapsing them can change the CG stop and the root population.
            values.push_back(w * .02 * .005 + (i == j ? sure[i] : 0.));
            if (jacobi && i == j) {
                require(std::isfinite(values.back()) && values.back() > 0, "invalid scalp diagonal");
                diagonal[i] = 1. / values.back();
            }
        }
        col[i + 1] = int(index.size());
    }
    D d(n), r(n), ad(n);
    constexpr int batch = 4096;
    auto mul = [&](const D &x) {
        skin::blocks(
            n,
            [&](int first) {
                for (int i = first; i < std::min(n, first + batch); ++i) {
                    // Pairwise accumulation bounds the serial dependency
                    // chain for typical 11-16 entry scalp rows.
                    alignas(64) double acc[16] = {};
                    for (int k = col[i]; k < col[i + 1]; ++k) {
                        double &z = acc[(k - col[i]) % 16];
                        z = std::fma(values[k], x[index[k]], z);
                    }
                    for (int span = 8; span; span /= 2)
                        for (int j = 0; j < span; j++)
                            acc[j] += acc[j + span];
                    ad[i] = acc[0];
                }
            },
            batch);
    };
    mul(said);
    double norm = 0;
    for (int i = 0; i < n; i++) {
        double b = sure[i] * said[i];
        norm += b * b;
        d[i] = r[i] = b - ad[i];
        if (jacobi) {
            rhs[i] = b;
            d[i] *= diagonal[i];
        }
    }
    // SciPy returns the homogeneous solution directly when no samples carry a value.
    if (current && !strict && norm == 0 && std::all_of(said.begin(), said.end(), [](double x) { return x == 0; })) {
        event(ctx, solver, start);
        event(ctx, "hair.scalp.converged", start);
        return said;
    }
    auto dot = [&](const D &a, const D &b) { return cblas_ddot(n, a.data(), 1, b.data(), 1); };
    double err = dot(r, r);
    double target = norm * (strict ? 1e-20 : current ? 1e-14 : 1e-8);
    double delta = jacobi ? dot(r, d) : err;
    int iterations = 0;
    for (; iterations < 3000 && err > target; ++iterations) {
        mul(d);
        double denom = dot(d, ad);
        if (jacobi)
            require(std::isfinite(denom) && denom > 0 && std::isfinite(delta) && delta > 0,
                    "invalid scalp search direction");
        double alpha = delta / denom;
        cblas_daxpy(n, alpha, d.data(), 1, said.data(), 1);
        cblas_daxpy(n, -alpha, ad.data(), 1, r.data(), 1);
        err = dot(r, r);
        if (jacobi)
            for (int i = 0; i < n; i++)
                z[i] = r[i] * diagonal[i];
        double next = jacobi ? dot(r, z) : err;
        cblas_dscal(n, next / delta, d.data(), 1);
        cblas_daxpy(n, 1., jacobi ? z.data() : r.data(), 1, d.data(), 1);
        delta = next;
    }
    if (jacobi) {
        // Test the original equations, independently of the preconditioner
        // and accumulated recurrence error.
        mul(said);
        for (int i = 0; i < n; i++)
            r[i] = rhs[i] - ad[i];
        err = dot(r, r);
    }
    require(std::isfinite(err) && std::isfinite(norm) && norm > 0 &&
                std::all_of(said.begin(), said.end(), [](double y) { return std::isfinite(y); }),
            "non-finite or empty hair coverage");
    bool converged = err <= target && (!current || iterations < 3000);
    if (jacobi)
        event(ctx, solver, start);
    event(ctx,
          converged            ? "hair.scalp.converged"
          : iterations == 3000 ? "hair.scalp.iteration_limit"
                               : "hair.scalp.residual_failure",
          start);
    std::cout << "hair coverage iterations " << iterations << " relative residual " << std::sqrt(err / norm)
              << " converged " << (converged ? "yes" : "no") << std::endl;
    require(!jacobi || converged, front ? "front-only scalp coverage failed to converge"
                                       : "paired scalp coverage failed to converge");
    if (!converged)
        std::cerr << "warning: hair coverage reached the 3000 iteration limit" << std::endl;
    for (auto &v : said)
        v = std::clamp(v, 0., 1.);
    return said;
}
D Ground::coverage(const D &sure, D said) {
    auto start = Clock::now();
    auto graph = laplace<10>(tree, p);
    return solve_field(ctx, graph, sure, std::move(said), current_fit, views.size() == 1, start);
}

struct Stiffness {
    std::vector<long> offsets;
    I rows, diag;
    D values;
    explicit Stiffness(Graph L) {
        int n = int(L.size());
        double sum = 0;
        for (int i = 0; i < n; i++)
            for (auto [j, w] : L[i])
                if (i == j)
                    sum += w;
        for (auto &col : L)
            for (auto &item : col)
                item.second /= sum / n;
        offsets.push_back(0);
        for (int k = 0; k < n; k++) {
            std::map<int, double> col;
            for (auto [i, w] : L[k]) {
                if (i >= k)
                    col[i] += .02 * w;
                for (auto [j, v] : L[i])
                    if (j >= k)
                        col[j] += 14 * w * v;
            }
            diag.push_back(int(rows.size()));
            for (auto [i, v] : col) {
                rows.push_back(i);
                values.push_back(v);
            }
            offsets.push_back(long(rows.size()));
        }
    }
    D solve(const D &pull, D b) {
        int n = int(diag.size());
        D data = values;
        for (int i = 0; i < n; i++)
            data[diag[i]] += pull[i];
        SparseMatrixStructure m{};
        m.rowCount = n;
        m.columnCount = n;
        m.blockSize = 1;
        m.columnStarts = offsets.data();
        m.rowIndices = rows.data();
        m.attributes.kind = SparseSymmetric;
        m.attributes.triangle = SparseLowerTriangle;
        auto factor = SparseFactor(SparseFactorizationCholesky, SparseMatrix_Double{m, data.data()});
        bool ok = factor.status == SparseStatusOK;
        if (ok)
            SparseSolve(factor, DenseVector_Double{n, b.data()});
        SparseCleanup(factor);
        require(ok, "hair stiffness solve failed");
        return b;
    }
};

struct Ground::Thickness {
    static constexpr int Coarse = 5000;
    Ground &g;
    std::unique_ptr<Stiffness> stiff;
    D high, free;
    I some;
    std::vector<Neighbours<8>> fine;
    std::vector<cv::Mat> outside, hairy;
    explicit Thickness(Ground &ground) : g(ground) {
        auto start = Clock::now();
        for (const auto &v : g.views) {
            auto person = outline(v);
            cv::Mat rim, dilated;
            cv::morphologyEx(person, rim, cv::MORPH_GRADIENT, cv::Mat::ones(3, 3, CV_8U));
            auto donor = closest(rim);
            cv::dilate(v.hair, dilated, cv::Mat::ones(9, 9, CV_8U));
            auto &mask = hairy.emplace_back(v.h, v.w, CV_8U);
            for (int i = 0; i < v.h * v.w; i++)
                mask.data[i] = dilated.data[donor[i]];
            if (g.knot && v.name == "side")
                person.setTo(0, g.knot->shown);
            outside.push_back(beyond(person, v.near));
        }
        some = g.chance.choice(g.p.size(), Coarse);
        Points coarse(Coarse);
        free.resize(Coarse);
        high.resize(Coarse);
        for (int i = 0; i < Coarse; i++) {
            coarse[i] = g.p[some[i]];
            free[i] = std::min(1e3, .02 + 1.8 * std::max(0., g.edge[some[i]] - .1));
            high[i] = std::min(.24, free[i]);
        }
        Tree base(coarse);
        stiff = std::make_unique<Stiffness>(laplace<8>(base, coarse));
        fine.resize(g.p.size());
        each(g.p.size(), [&](int i) {
            auto q = base.query<8>(g.p[i]);
            if (g.current_fit) {
                taper(q.d);
                fine[i] = q;
                return;
            }
            double total = 0;
            for (auto &v : q.d) {
                v = 1 / square(std::max(.001, v));
                total += v;
            }
            for (auto &v : q.d)
                v /= total;
            fine[i] = q;
        });
        event(g.ctx, "hair.coarse", start);
        start = Clock::now();
        for (int i = 0; i < 12; i++)
            fit({});
        expand();
        event(g.ctx, "hair.fit", start);
    }

    void fit(const std::vector<cv::Mat> &drawn) {
        D pull(Coarse, .001), want(Coarse, .0003);
        for (int j = 0; j < int(g.views.size()); j++) {
            auto &v = g.views[j];
            auto &s = g.held[j];
            for (int i = 0; i < Coarse; i++) {
                int k = some[i];
                if (g.cover[k] <= .5)
                    continue;
                V n = s.second[k], p = s.first[k] + n * high[i], q = v.at(p);
                double cosine = std::abs(v.front(p, n)), outside = v.read(this->outside[j], q);
                double delta = outside + (drawn.empty() ? 4 * square(std::min(.22, cosine)) + .15
                                                        : std::max(0., -v.read(drawn[j], q)));
                bool rim = cosine < .22 && std::abs(delta) < 3 && v.read(hairy[j], q) > .5 &&
                           (!g.knot || !j || v.read(g.knot->near, q) < .5);
                double w = 12. * (rim ? 1. - cosine / .22 : outside > 0 ? .3 : 0.);
                pull[i] += w;
                want[i] += w * (high[i] - (rim ? delta : outside));
            }
        }
        for (int i = 0; i < Coarse; i++)
            if (g.edge[some[i]] < .35) {
                pull[i] += 12.;
                want[i] += 12. * std::min(high[i], free[i]);
            }
        auto next = stiff->solve(pull, std::move(want));
        for (int i = 0; i < Coarse; i++)
            high[i] = std::clamp(next[i], std::min(.12 * step(g.edge[some[i]], 0, .6), free[i]), free[i]);
    }
    void expand() {
        g.coat.resize(g.p.size());
        each(g.p.size(), [&](int i) {
            auto &q = fine[i];
            double total = 0;
            for (int j = 0; j < 8; j++)
                total += high[q.ids[j]] * q.d[j];
            g.coat[i] = g.cover[i] > SOME ? std::max(total, .02) : 0;
        });
    }
};
Ground::~Ground() = default;
void Ground::fit_height() { thickness = std::make_shared<Thickness>(*this); }
Ground::Fit Ground::snapshot() const { return {knot, thickness->high, coat}; }
void Ground::restore(Fit state) {
    require(state.high.size() == thickness->high.size() && state.coat.size() == coat.size() &&
                state.knot.has_value() == knot.has_value(),
            "incompatible selected fit");
    knot = std::move(state.knot);
    coat = std::move(state.coat);
    thickness->high = std::move(state.high);
}
void Ground::mend(const std::vector<cv::Mat> &ours) {
    require(ours.size() == views.size(), "wrong number of hair silhouettes");
    auto t = Clock::now();
    std::vector<cv::Mat> drawn;
    for (size_t i = 0; i < views.size(); i++) {
        auto &v = views[i];
        auto mask = ours[i];
        require(mask.type() == CV_8U && mask.size() == v.area.size(), "bad hair silhouette");
        if (knot && v.name == "side") {
            knot->mend(v, outline(v), mask);
            mask = mask.clone();
            mask.setTo(0, knot->shown);
        }
        drawn.push_back(beyond(mask, v.near));
    }
    thickness->fit(drawn);
    thickness->expand();
    event(ctx, "hair.mend", t);
}
} // namespace hair
