// Calibrate the target head and body against a preset.
#include "calibration.hpp"

namespace wear {
V point(const F &p, int i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }

NSArray *row(V p) { return @[ @(p[0]), @(p[1]), @(p[2]) ]; }

double determinant(const Mat &r) { return dot(r[0], cross(r[1], r[2])); }

NSDictionary *calibrate(const F &stock, const F &here, const Bytes &face) {
    V a{}, b{};
    int n = 0;
    for (int i = 0; i < skin_count; ++i)
        if (face[i]) {
            a = a + point(stock, i);
            b = b + point(here, i);
            ++n;
        }
    require(n >= 4, "insufficient preset landmarks");
    a = a * (1. / n);
    b = b * (1. / n);
    double norm = 0;
    Mat cov{};
    for (int i = 0; i < skin_count; ++i)
        if (face[i]) {
            V x = point(stock, i) - a, y = point(here, i) - b;
            norm += dot(x, x);
            // LAPACK sees a column-major X^T Y.
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    cov[k][j] += x[j] * y[k];
        }
    Mat u{}, vt{};
    V values{};
    double work[64];
    char job = 'A';
    int size = 3, lwork = 64, info = 0;
    dgesvd_(&job, &job, &size, &size, cov[0].data(), &size, values.data(), u[0].data(), &size, vt[0].data(),
            &size, work, &lwork, &info);
    require(info == 0 && norm > 0 && values[2] > values[0] * 1e-12, "degenerate preset fit");
    // u and vt are still column-major. Correct a reflection on the
    // smallest singular direction before converting to row-major.
    if (determinant(u) * determinant(vt) < 0) {
        values[2] *= -1;
        u[2] = u[2] * -1;
    }
    Mat turn{};
    for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k)
            for (int l = 0; l < 3; ++l)
                turn[j][k] += u[l][j] * vt[k][l];
    double scale = (values[0] + values[1] + values[2]) / norm;
    require(std::abs(determinant(turn) - 1) < 1e-10 && std::isfinite(scale) && scale > 0,
            "invalid preset transform");
    return @{
        @"turn" : @[ row(turn[0]), row(turn[1]), row(turn[2]) ],
        @"start" : row(a),
        @"end" : row(b),
        @"scale" : @(scale)
    };
}

Target fit(const StageContext &ctx, const Mesh &mesh, const F &stock, const F &here, const D &solved) {
    auto t = Clock::now();
    size_t n = stock.size() / 3;
    require(n >= skin_count && stock.size() == mesh.mean.size() && stock.size() == here.size() &&
                solved.size() == stock.size(),
            "wrong preset topology");
    Bytes mask(n);
    for (size_t i = 0; i < mesh.kinds.size(); ++i)
        if (mesh.kinds[i] == 0)
            for (int j = 0; j < 3; ++j) {
                int index = mesh.faces[3 * i + j];
                require(index >= 0 && index < skin_count, "skin order changed");
                mask[index] = 1;
            }
    for (int i = 0; i < skin_count; ++i) {
        require(mask[i], "incomplete skin topology");
        mask[i] = stock[3 * i + 1] > 4 && stock[3 * i + 2] > 169;
    }
    NSDictionary *page = calibrate(stock, here, mask);
    Stand st(page);
    note(ctx, "wear.calibrate", t);
    t = Clock::now();
    F wanted(stock.size());
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        V shift = point(here, i) - st.there(point(stock, i));
        if (mask[i])
            worst = std::max(worst, dot(shift, shift));
        // Keep this body's own nape below 159 cm. Smooth the join to
        // the solved head across 9 cm of the shared neutral mesh.
        double u = std::clamp((mesh.mean[3 * i + 2] - 159.) / 9., 0., 1.);
        auto p = st.there(vertex(solved.data(), i)) + shift * (1 - u * u * (3 - 2 * u));
        std::copy_n(p.data(), 3, wanted.data() + 3 * i);
    }
    worst = 10 * std::sqrt(worst);
    if (worst > .5)
        throw std::runtime_error("preset face exceeds 0.5 mm limit: " + std::to_string(worst) + " mm");
    require(std::all_of(wanted.begin(), wanted.end(), [](float v) { return std::isfinite(v); }),
            "invalid fitted vertex");
    note(ctx, "wear.neck", t);
    return {std::move(wanted), std::move(mask), page, worst};
}

NSDictionary *feedback(const Target &goal, const F &now, F &asked, int turn) {
    require(now.size() == goal.wanted.size() && asked.size() == columns, "wrong feedback vertex count");
    double total = 0;
    D front;
    front.reserve(skin_count);
    for (int i = 0; i < skin_count; ++i) {
        auto delta = point(goal.wanted, i) - point(now, i);
        auto d = 10 * length(delta);
        total += d;
        if (goal.face[i])
            front.push_back(d);
        for (int k = 0; k < 3; ++k)
            asked[3 * i + k] = float(double(asked[3 * i + k]) + .8 * delta[k]);
    }
    require(!front.empty(), "empty feedback mask");
    auto p = front.begin() + front.size() * 19 / 20;
    std::nth_element(front.begin(), p, front.end());
    double mean = std::accumulate(front.begin(), front.end(), 0.) / front.size();
    double worst = *std::max_element(front.begin(), front.end());
    std::printf("turn %d: whole head %.2f mm off, the face %.2f, 95 of 100 places within %.2f, worst %.2f\n",
                turn, total / skin_count, mean, *p, worst);
    return @{
        @"turn" : @(turn),
        @"whole_mm" : @(total / skin_count),
        @"face_mm" : @(mean),
        @"p95_mm" : @(*p),
        @"worst_mm" : @(worst)
    };
}

NSData *npy(const Stand &st, const F &now) {
    size_t n = now.size() / 3;
    std::string header =
        "{'descr': '<f8', 'fortran_order': False, 'shape': (" + std::to_string(n) + ", 3), }";
    header.append((64 - (header.size() + 11) % 64) % 64, ' ');
    header += '\n';
    auto out = [NSMutableData dataWithBytes:"\x93NUMPY\1\0" length:8];
    uint16_t length = uint16_t(header.size());
    [out appendBytes:&length length:2];
    [out appendBytes:header.data() length:header.size()];
    size_t offset = out.length;
    [out increaseLengthBy:sizeof(double) * now.size()];
    double *p = reinterpret_cast<double *>(static_cast<uint8_t *>(out.mutableBytes) + offset);
    for (size_t i = 0; i < n; ++i) {
        auto v = pose::back(st, point(now, i));
        std::copy_n(v.data(), 3, p + 3 * i);
    }
    return out;
}
} // namespace wear
