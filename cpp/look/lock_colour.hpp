// Fit a low-dimensional pigment response to measured locks, never a copy of the photograph.
#pragma once
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace feedback::locks {
using RGB = cv::Vec3d;

struct Error {
    RGB base{}, contrast{};
    double strength = 0;
    bool resolved_colour = false;
};

// Project local colour error onto the signed, object-space grain already on the hair.
// Low frequencies calibrate diffuse tint. Only errors aligned with measured locks
// contribute to contrast, so a broad lighting gradient cannot draw a new streak.
inline Error measure(const cv::Mat &photo, const cv::Mat &studio, const cv::Mat &grain,
                     const std::vector<int> &ids, double px) {
    CV_Assert(photo.type() == CV_8UC3 && studio.type() == CV_8UC3 && grain.type() == CV_8UC3 &&
              photo.size() == studio.size() && photo.size() == grain.size() && px > 0);
    if (ids.size() < px * px || px < 10)
        return {};
    auto log_rgb = [&](const cv::Mat &rgb) {
        cv::Mat image;
        rgb.convertTo(image, CV_32F, 1. / 255.);
        cv::GaussianBlur(image, image, {}, .05 * px);
        cv::pow(image, 2.2, image);
        cv::log(image + cv::Scalar::all(.002), image);
        return image;
    };
    cv::Mat error = log_rgb(photo) - log_rgb(studio), broad;
    cv::GaussianBlur(error, broad, {}, .18 * px);
    double variance = 0, samples = 0;
    RGB sum{}, slope{}, pigment{};
    double usable = 0;
    for (int i : ids) {
        const auto g = grain.ptr<cv::Vec3b>()[i];
        if (!g[2])
            continue;
        // Measure the source cast on the same supported interior as the fit.
        // Ignore the noise floor and clipped highlights. A few bright pixels
        // alone must not switch on the correction for a black groom.
        auto p = photo.ptr<cv::Vec3b>()[i];
        int peak = std::max({p[0], p[1], p[2]});
        if (peak >= 16 && peak < 245) {
            pigment += RGB(p);
            ++usable;
        }
        double x = g[0] / 255. - .5;
        const auto fine = error.ptr<cv::Vec3f>()[i], low = broad.ptr<cv::Vec3f>()[i];
        for (int c = 0; c < 3; c++) {
            sum[c] += std::clamp(double(fine[c]), -1.6, 1.6);
            slope[c] += std::clamp(double(fine[c] - low[c]), -.6, .6) * x;
        }
        variance += x * x;
        ++samples;
    }
    if (samples < px * px)
        return {};
    // Look for consistent colour across the patch, not the average of
    // per-pixel saturation (which would also promote chromatic noise).
    auto spread = [](RGB v) { return std::max({v[0], v[1], v[2]}) - std::min({v[0], v[1], v[2]}); };
    const bool resolved = usable >= std::max(px * px, .5 * samples) &&
                          spread(pigment / usable) >= 4. && spread(sum / samples) >= .20;
    return {sum / samples, slope / (variance + .0025 * samples), std::sqrt(variance / samples), resolved};
}

// Store only the signed discrepancy at lock widths. The inner mask also
// excludes the background and scalp from the normalization near the part.
inline cv::Mat relief(const cv::Mat &photo, const cv::Mat &render, const cv::Mat &grain,
                      const std::vector<int> &ids, double px) {
    cv::Mat weight = cv::Mat::zeros(photo.size(), CV_32F), delta = weight.clone();
    for (int i : ids) {
        auto q = grain.ptr<cv::Vec3b>()[i];
        if (!q[2])
            continue;
        auto light = [](cv::Vec3b rgb) { return .213 * rgb[0] + .715 * rgb[1] + .072 * rgb[2]; };
        double p = light(photo.ptr<cv::Vec3b>()[i]), r = light(render.ptr<cv::Vec3b>()[i]);
        // Censor specular clipping, with a floor for dark noise.
        if (p >= 245 || r >= 245)
            continue;
        delta.ptr<float>()[i] = std::clamp(2.2 * std::log((p + 10) / (r + 10)), -1., 1.);
        weight.ptr<float>()[i] = 1;
    }
    auto smooth = [&](double cm, cv::Mat &w) {
        cv::Mat sum;
        cv::GaussianBlur(delta, sum, {}, px * cm);
        cv::GaussianBlur(weight, w, {}, px * cm);
        cv::divide(sum, cv::max(w, .001), sum);
        return sum;
    };
    cv::Mat local, wide;
    auto fine = smooth(.065, local), broad = smooth(.75, wide);
    cv::Mat out(photo.size(), CV_8UC3, cv::Scalar(128, 0, 0));
    for (int i : ids) {
        if (!weight.ptr<float>()[i])
            continue;
        double w = std::clamp((local.ptr<float>()[i] - .50) * 2., 0., 1.);
        double error = fine.ptr<float>()[i] - broad.ptr<float>()[i];
        out.ptr<cv::Vec3b>()[i] = {cv::saturate_cast<uchar>(128 + 170 * error),
                                   cv::saturate_cast<uchar>(255 * w), 0};
    }
    return out;
}

struct Fit {
    RGB log_tint{}, gain{};
    double scatter = 0, sheen = 0;
    bool active = false;
    void update(const Error &e, double brightness, int turn) {
        // Dark locks can have a reliable hue even at low exposure.
        if (!turn)
            active = (brightness > .15 || e.resolved_colour) && e.strength > .045 &&
                     (cv::norm(e.base, cv::NORM_INF) > .14 || cv::norm(e.contrast, cv::NORM_INF) > .18);
        if (!active || !e.strength)
            return;
        double mean = (e.base[0] + e.base[1] + e.base[2]) / 3.;
        for (int k = 0; k < 3; ++k) {
            // At low exposure the specular fit already handles brightness.
            // Preserve the common response and fit the channel ratios directly.
            double change = brightness <= .15 ? 1.6 * (e.base[k] - mean)
                                              : e.base[k] + .38 * (e.base[k] - mean);
            log_tint[k] =
                std::clamp(log_tint[k] + std::clamp(change * (turn ? 1.55 : 1.9), -1.0, 2.0), -1.6, 3.25);
            gain[k] = std::clamp(gain[k] + (turn ? .95 : 1.45) * e.contrast[k], -.75, 3.);
        }
        // Dark pigment has little influence on highlights. Send only the
        // remaining common-mode strand contrast to the reflection term.
        double slope = (e.contrast[0] + e.contrast[1] + e.contrast[2]) / 3.;
        sheen = brightness <= .15 ? std::clamp(2. * (slope - .25), 0., 1.) : 0.;
        if (brightness > .15)
            scatter = std::clamp(scatter + .20 * mean, 0., .42);
    }
};
} // namespace feedback::locks
