// Remove a photographed shadow or displaced lobe from exposed skin next to the
// fitted pinna.
#pragma once
#include "hair/ground.hpp"
#include "light/layout.hpp"
#include <opencv2/imgproc.hpp>

namespace skin {
struct EarBand {
    cv::Mat target, weight;
    int samples = 0, changed = 0;
    double p90 = 0;
};

// Fit a slowly varying skin field from a ring outside the shadow. Comparing
// colour channels independently catches a grey cast even at similar luma.
inline EarBand ear_band(const cv::Mat &rgb, const cv::Mat &ear, const cv::Mat &skin, double px) {
    EarBand band;
    auto box = cv::boundingRect(ear);
    if (px < 3 || box.height < 2.5 * px || box.width < px || box.height > 10 * px)
        return band;
    cv::Mat distance;
    cv::distanceTransform(ear == 0, distance, cv::DIST_L2, 5);
    distance /= px;
    cv::Mat margin;
    cv::distanceTransform(skin | ear, margin, cv::DIST_L2, 5);
    margin /= px;
    cv::Mat donors(rgb.size(), CV_32FC4, cv::Scalar::all(0));
    for (int i = 0; i < int(rgb.total()); ++i) {
        float d = distance.ptr<float>()[i];
        if (!skin.data[i] || d < .78 || d > 2.2)
            continue;
        auto c = rgb.ptr<cv::Vec3b>()[i];
        donors.ptr<cv::Vec4f>()[i] = {float(c[0]), float(c[1]), float(c[2]), 1.f};
    }
    cv::GaussianBlur(donors, donors, {}, .58 * px, .58 * px, cv::BORDER_CONSTANT);
    band.target = cv::Mat::zeros(rgb.size(), CV_32FC3);
    band.weight = cv::Mat::zeros(rgb.size(), CV_32F);
    cv::Mat error = cv::Mat::zeros(rgb.size(), CV_32F);
    Floats residual;
    for (int i = 0; i < int(rgb.total()); ++i) {
        float d = distance.ptr<float>()[i];
        if (!skin.data[i] || ear.data[i] || d > 1.25)
            continue;
        auto sample = donors.ptr<cv::Vec4f>()[i];
        double lower = (i / rgb.cols - box.y) / double(box.height);
        float trust = ramp(lower, .42, .72) * (1 - ramp(d, .46, 1.25)) * ramp(sample[3], .012, .09);
        trust *= ramp(margin.ptr<float>()[i], .01, .22);
        if (!trust)
            continue;
        auto &target = band.target.ptr<cv::Vec3f>()[i];
        auto c = rgb.ptr<cv::Vec3b>()[i];
        float e = 0;
        for (int j = 0; j < 3; ++j) {
            target[j] = sample[j] / sample[3];
            e = std::max(e, std::abs(target[j] - c[j]));
        }
        if (trust > .75)
            residual.push_back(e);
        error.ptr<float>()[i] = e;
        band.weight.ptr<float>()[i] = trust;
    }
    band.samples = int(residual.size());
    if (band.samples < .15 * px * px) {
        band.weight.release();
        return band;
    }
    band.p90 = percentile(residual, .9);
    cv::GaussianBlur(error, error, {}, std::max(.6, .06 * px));
    // Keep texture where the atlas already agrees with the surrounding skin.
    for (int i = 0; i < int(rgb.total()); ++i)
        band.weight.ptr<float>()[i] *= ramp(error.ptr<float>()[i], 3, 9);
    return band;
}

inline EarBand repair_ear(const StageContext &ctx, const Mesh &mesh, const Layout &layout, const Camera &cam,
                          const Doubles &points, NSDictionary *view, Bytes &rgb) {
    const int w = cam.width, h = cam.height, size = layout.size;
    auto labels = image(input_path(ctx.home, view[@"areas"]), w, h, 1);
    Doubles depth, weights;
    std::vector<int64_t> faces;
    match::raster(ctx, cam, mesh, points, depth, &faces, &weights);
    Bytes pinna(mesh.kinds.size());
    for (int f : layout.triangles)
        pinna[f] = hair::ear_patch(&mesh.uv[6 * f]);
    cv::Mat ear = cv::Mat::zeros(h, w, CV_8U), valid = ear.clone();
    cv::Mat uv(h, w, CV_32FC2, cv::Scalar(-1, -1));
    Doubles depths;
    for (int i = 0; i < w * h; ++i) {
        auto f = faces[i];
        if (f < 0 || mesh.kinds[f] != Head)
            continue;
        if (pinna[f]) {
            ear.data[i] = 255;
            depths.push_back(depth[i]);
        } else if (labels[i] == 1) {
            valid.data[i] = 255;
            cv::Vec2f coord{};
            for (int j = 0; j < 3; ++j)
                for (int a = 0; a < 2; ++a)
                    coord[a] += mesh.uv[6 * f + 2 * j + a] * weights[3 * i + j];
            uv.ptr<cv::Vec2f>()[i] = coord * size - cv::Vec2f(.5, .5);
        }
    }
    if (depths.empty())
        return {};
    cv::Mat projected;
    cv::remap(cv::Mat(size, size, CV_8UC3, rgb.data()), projected, uv, {}, cv::INTER_LINEAR);
    auto band = ear_band(projected, ear, valid, cam.zoom / percentile(depths));
    if (band.weight.empty() || band.p90 < 8)
        return band;
    auto normal = match::normals(points, mesh);
    // A single profile is projected onto both sides during texture fitting.
    // A mirrored texel must independently show the same signed colour error.
    for (int mirror = 0; mirror <= int(mesh.twins.size() == points.size() / 3); ++mirror) {
        auto surf = layout.surface(ctx, mesh, points, normal, mirror ? &mesh.twins : nullptr);
        Doubles xy, z;
        match::project(cam, surf.at, xy, z);
        for (int i = 0; i < layout.count(); ++i) {
            if (pinna[layout.face[i]])
                continue;
            int x = cvRound(xy[2 * i]), y = cvRound(xy[2 * i + 1]);
            if (x < 0 || x >= w || y < 0 || y >= h)
                continue;
            float weight = band.weight.at<float>(y, x);
            if (!weight || std::abs(depth[y * w + x] - z[i]) > .1 + 1.5 * z[i] / cam.zoom)
                continue;
            auto target = band.target.at<cv::Vec3f>(y, x);
            auto c = projected.at<cv::Vec3b>(y, x);
            auto p = rgb.data() + 3 * layout.hits[i];
            if (mirror) {
                float evidence = 0;
                for (int k = 0; k < 3; ++k)
                    evidence += (target[k] - p[k]) * (target[k] - c[k]);
                weight *= ramp(evidence, 40, 190);
            }
            bool edited = false;
            for (int k = 0; k < 3; ++k) {
                auto value =
                    cv::saturate_cast<uchar>(p[k] + weight * std::clamp(target[k] - p[k], -40.f, 40.f));
                edited |= value != p[k];
                p[k] = value;
            }
            band.changed += edited;
        }
    }
    return band;
}
} // namespace skin
