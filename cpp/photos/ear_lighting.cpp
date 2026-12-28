// Estimate ear illumination and shadow reach.
#include "ear_lighting.hpp"

namespace reader {
Reach::Reach(const StageContext &ctx, const Mesh &m, const D &p, const Camera &cam, int samples) {
    auto t = Clock::now();
    D weights;
    match::raster(ctx, cam, m, p, depth, &faces, &weights);
    auto normals = match::normals(p, m);
    bare = Mat::zeros(cam.height, cam.width, CV_8U);
    features = Mat::zeros(cam.height, cam.width, CV_64FC(9));
    D spots;
    I hits;
    for (int i = 0; i < int(faces.size()); i++)
        if (faces[i] >= 0) {
            V at{}, q{}, n{};
            for (int j = 0; j < 3; j++) {
                int k = m.faces[3 * faces[i] + j];
                double w = weights[3 * i + j];
                at = at + vertex(p.data(), k) * w;
                q = q + vertex(m.mean.data(), k) * w;
                n = n + vertex(normals.data(), k) * w;
            }
            n = solve::normal(n);
            spots.insert(spots.end(), at.begin(), at.end());
            spots.insert(spots.end(), n.begin(), n.end());
            hits.push_back(i);
            bool eye = abs(abs(q[0]) - 3.4) < 2.6 && abs(q[2] - 179.9) < 2.4;
            bare.data[i] = !m.kinds[faces[i]] && q[1] > 5 && q[2] > 175.1 && q[2] < 184.8 && !eye;
        }
    cv::erode(bare, bare, Mat::ones(5, 5, CV_8U));
    require(!hits.empty(), "empty surface in projected crop");
    D faces64(m.faces.begin(), m.faces.end());
#ifdef LL_READ_PRECISE
    // A single ULP in the target can send Adam to a different local minimum.
    // Metal still proposes triangle hits and image hypotheses.
    constexpr bool precise = true;
#else
    const bool precise = !ctx.device;
#endif
    F points(p.begin(), p.end()), tri(m.faces.begin(), m.faces.end()), hits32(spots.begin(), spots.end()),
        out(hits.size() * 9);
    for (int first = 0; first < samples; first += 24) {
        D rows;
        int count = min(24, samples - first), width = 0;
        for (int j = 0; j < count; j++) {
            double k = first + j + .5, down = acos(1 - 2 * k / samples),
                   phi = numbers::pi * (1 + sqrt(5.)) * k;
            V d{cos(phi) * sin(down), sin(phi) * sin(down), cos(down)};
            V a = solve::normal(cross(d, abs(d[2]) >= .9 ? V{1, 0, 0} : V{0, 0, 1})), b = cross(d, a);
            for (auto axis : {a, b}) {
                double lo = INFINITY, hi = -INFINITY;
                for (int i = 0; i < int(p.size() / 3); i++) {
                    double x = dot(axis, vertex(p.data(), i));
                    lo = min(lo, x);
                    hi = max(hi, x);
                }
                lo -= .2;
                width = max(width, int((hi - lo) * 12 + 4));
                rows.push_back(lo);
            }
            rows.push_back(-100);
            for (V v : {a, b, d * (-1.)})
                rows.insert(rows.end(), v.begin(), v.end());
            rows.insert(rows.end(), {12, 0, .06, .03});
            rows.insert(rows.end(), d.begin(), d.end());
            rows.insert(rows.end(), {-1, 4 * numbers::pi / samples, 0});
        }
        if (precise) {
            auto start = Clock::now();
            D exact(hits.size() * 9);
            match::check(ll_visibility(int(p.size() / 3), int(m.kinds.size()), int(hits.size()), width,
                                       count, 9, p.data(), faces64.data(), spots.data(), rows.data(),
                                       exact.data()));
            for (size_t i = 0; i < hits.size(); i++) {
                auto &q = features.at<Nine>(hits[i]);
                for (int k = 0; k < 9; k++)
                    q[k] += exact[9 * i + k];
            }
            match::note(ctx, "read.light_harmonics_fp64", start);
            continue;
        }
        F rows32(rows.begin(), rows.end());
        Job j{Lighting,
              int(hits.size()),
              int(m.kinds.size()),
              width,
              9,
              count,
              ctx.library.c_str(),
              {points.data(), tri.data(), hits32.data(), rows32.data()},
              {points.size() * 4, tri.size() * 4, spots.size() * 4, rows.size() * 4},
              out.data(),
              out.size() * 4};
        Timing tm{};
        match::check(ll_dispatch(ctx.device, &j, &tm));
        ctx.record("read.light_harmonics", tm);
        for (size_t i = 0; i < hits.size(); i++) {
            auto &q = features.at<Nine>(hits[i]);
            for (int k = 0; k < 9; k++)
                q[k] += out[9 * i + k];
        }
    }
    match::note(ctx, "read.reach", t);
}

Camera resized(Camera c, cv::Size size, double scale) {
    c.width = size.width;
    c.height = size.height;
    c.zoom *= scale;
    for (auto &v : c.mid)
        v = (v + .5) * scale - .5;
    return c;
}

std::array<Nine, 2> lamps(const StageContext &ctx, const Mesh &m, const D &p, const Camera &c,
                          const Mat &green) {
    Mat image;
    cv::resize(green, image, {}, .5, .5, cv::INTER_AREA);
    Reach lighting(ctx, m, p, resized(c, image.size(), .5), 60);
    cv::GaussianBlur(image, image, {}, 2);
    cv::GaussianBlur(lighting.features, lighting.features, {}, 2);
    I hit;
    for (int i = 0; i < int(image.total()); i++)
        if (lighting.bare.data[i])
            hit.push_back(i);
    int n = int(hit.size());
    require(n > 0, "no bare skin for lighting");
    std::array<Nine, 2> out;
    for (int test = 0; test < 2; test++) {
        D w(n, 1), err(n);
        auto &light = out[test];
        for (int step = 0; step < 12; step++) {
            cv::Matx<double, 9, 9> gram = cv::Matx<double, 9, 9>::zeros();
            Nine rhs{};
            for (int i = 0; i < n; i++) {
                auto a = lighting.features.at<Nine>(hit[i]);
                double y = image.at<float>(hit[i]);
                for (int j = 0; j < 9; j++) {
                    rhs[j] += w[i] * a[j] * y;
                    for (int k = 0; k <= j; k++)
                        gram(j, k) += w[i] * a[j] * a[k];
                }
            }
            for (int j = 0; j < 9; j++) {
                gram(j, j) += n * (test && j ? 5. : 1e-3);
                for (int k = 0; k < j; k++)
                    gram(k, j) = gram(j, k);
            }
            light = gram.solve(rhs, cv::DECOMP_CHOLESKY);
            for (int i = 0; i < n; i++)
                err[i] = abs(image.at<float>(hit[i]) - lighting.features.at<Nine>(hit[i]).dot(light));
            double robust = 1.5 * quantile(err) + 1e-6;
            for (int i = 0; i < n; i++)
                w[i] = 1 / (1 + pow(err[i] / robust, 2));
        }
    }
    return out;
}
} // namespace reader
