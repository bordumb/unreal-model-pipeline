// Fit upper-body joint angles to the silhouette.
#include "pose_fit.hpp"

namespace pose {
Trials::Trials(const Rig &r, const StageContext &context, NSDictionary *camera, const cv::Mat &area)
    : rig(r), ctx(context), cam(match::camera(camera, 4)) {
    auto t = Clock::now();
    double cut = seen(cam, {0, 6, 166})[1];
    cv::Mat small, wall;
    cv::resize(area, small, {cam.width, cam.height}, 0, 0, cv::INTER_NEAREST);
    cv::dilate(small == 0, wall, cv::Mat());
    std::vector<cv::Point> edge;
    cv::findNonZero((small == 1) & wall, edge);
    std::erase_if(edge, [&](auto p) {
        return p.y <= cut || p.x <= 1 || p.x >= cam.width - 2 || p.y >= cam.height - 2;
    });
    if (edge.size() >= 20) {
        int count = std::min(int(edge.size()), 160);
        double interval = (edge.size() - 1.) / (count - 1);
        for (int i = 0; i < count; i++) {
            auto p = edge[i == count - 1 ? edge.size() - 1 : size_t(i * interval)];
            queries.push_back(p.x);
            queries.push_back(p.y);
        }
        basis.reserve(rig.active.size() * 32);
        for (int v : rig.active)
            basis.insert(basis.end(), rig.basis[v].begin(), rig.basis[v].end());
        for (int i = 0; i < 3; i++) {
            auto direction = row(cam, i);
            for (int j = 0; j < 3; j++)
                projection[i][j] =
                    dot(direction, V{rig.stand.turn[0][j], rig.stand.turn[1][j], rig.stand.turn[2][j]}) /
                    rig.stand.scale;
            offset[i] = dot(rig.stand.start - cam.at, direction) - dot(rig.stand.end, projection[i]);
        }
    }
    note(ctx, "pose.bind", t);
}

F Trials::evaluate(std::span<const Angles> poses) const {
    auto t = Clock::now();
    D mats(poses.size() * 32 * 3);
    for (size_t i = 0; i < poses.size(); i++) {
        auto tr = rig.turns(poses[i]);
        for (int j = 0; j < 8; j++) {
            Mat a = multiply(projection, tr[j].r);
            V shift = apply3(projection, tr[j].shift) + offset;
            double *b = mats.data() + (i * 8 + j) * 12;
            for (int k = 0; k < 3; k++) {
                for (int d = 0; d < 3; d++)
                    b[d * 3 + k] = a[k][d];
                b[9 + k] = shift[k];
            }
        }
    }
    D residual(poses.size() * (queries.size() / 2));
    check(ll_pose(int(rig.active.size()), int(rig.tri.size() / 3), int(poses.size()), int(queries.size() / 2),
                  32, cam.width, cam.height, basis.data(), mats.data(), rig.tri.data(), queries.data(),
                  cam.zoom, cam.mid[0], cam.mid[1], residual.data()));
    note(ctx, "pose.project", t);
    return F(residual.begin(), residual.end());
}

Result Trials::fit() const {
    int n = int(queries.size() / 2);
    if (!n)
        return {};
    auto t = Clock::now();
    auto error = [&](const float *r) {
        double sum = 0;
        for (int i = 0; i < n; ++i)
            sum += std::abs(r[i]);
        return sum * 4 / n;
    };
    auto loss = [&](const Angles &x, const float *r) {
        double value = 0;
        for (int i = 0; i < n; i++)
            value += std::log1p(r[i] * r[i]);
        for (int j = 0; j < 14; ++j) {
            double v = (x[j] - usual[j]) / deviation[j];
            value += v * v;
        }
        return value;
    };
    Angles x = usual;
    F r = evaluate({&x, 1});
    double before = error(r.data()), best = loss(x, r.data()), step = 2;
    for (int round = 0; round < 12; ++round) {
        std::array<Angles, 28> candidates;
        candidates.fill(x);
        for (int j = 0; j < 14; j++) {
            candidates[j][j] += step;
            candidates[14 + j][j] -= step;
        }
        auto offsets = evaluate(candidates);
        F J(n * 14), W(n * 14);
        for (int i = 0; i < n; ++i) {
            float weight = 1 / (1 + r[i] * r[i]);
            for (int j = 0; j < 14; j++) {
                J[j * n + i] = (offsets[j * n + i] - offsets[(j + 14) * n + i]) / float(2 * step);
                W[j * n + i] = J[j * n + i] * weight;
            }
        }
        float gram[14 * 14], rhs[14];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 14, 14, n, 1, W.data(), n, J.data(), n, 0, gram,
                    14);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, 14, n, 1, W.data(), n, r.data(), 1, 0, rhs, 1);
        double matrix[14 * 14];
        Angles go;
        for (int j = 0; j < 14; j++) {
            for (int k = 0; k < 14; k++)
                matrix[k * 14 + j] = gram[j * 14 + k];
            double prior = 1 / (deviation[j] * deviation[j]);
            matrix[14 * j + j] += prior;
            go[j] = -rhs[j] - (x[j] - usual[j]) * prior;
        }
        int neq = 14, nrhs = 1, ipiv[14], info = 0;
        dgesv_(&neq, &nrhs, matrix, &neq, ipiv, go.data(), &neq, &info);
        require(!info, "singular pose system");
        std::array<Angles, 3> proposals{x + go * .3, x + go * .6, x + go};
        auto next = evaluate(proposals);
        int choice = 0;
        double value = INFINITY;
        for (int j = 0; j < 3; j++) {
            double score = loss(proposals[j], next.data() + j * n);
            if (score < value) {
                choice = j;
                value = score;
            }
        }
        if (value > best - .05) {
            step *= .5;
            if (step < .5)
                break;
            continue;
        }
        best = value;
        x = proposals[choice];
        std::copy_n(next.data() + choice * n, n, r.data());
    }
    note(ctx, "pose.fit", t);
    return {x, before, error(r.data())};
}
} // namespace pose
