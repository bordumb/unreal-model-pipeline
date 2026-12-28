#include "lower.hpp"
#include "look/feedback.hpp"
#include <opencv2/imgproc.hpp>

namespace photo {
namespace {
using std::abs;
#define LOWER_INPUT const unsigned char *
#include "lower.inc"
#undef LOWER_INPUT
} // namespace
cv::Mat lower_filter(const StageContext &ctx, const cv::Mat &src, int r) {
    require(src.type() == CV_8U && src.isContinuous() && !src.empty() && r >= 1 && r <= 20, "bad taper field");
    auto start = Clock::now();
    cv::Mat dst(src.size(), CV_8U);
    int n = int(src.total());
    Timing timing{};
    if (!ctx.device) {
        skin::each(n, [&](int i) { dst.data[i] = lower_pixel(src.data, i, src.cols, src.rows, r); });
    } else {
#ifdef LL_METAL
        feedback::Engine engine(ctx);
        feedback::Engine::Batch batch(engine);
        auto input = batch.buffer(n, true), output = batch.buffer(n, true);
        memcpy(input.contents, src.data, n);
        batch.timing.upload_bytes += n;
        int dims[] = {src.cols, src.rows, r};
        batch.bind(dims, 3, 2);
        batch.run(@"fb_lower", n, {input, output});
        timing = batch.finish(n);
        memcpy(dst.data, output.contents, n);
#else
        throw std::runtime_error("Metal taper unavailable");
#endif
    }
    feedback::record(ctx, "hair.taper.filter", start, timing);
    return dst;
}

Backing lower_backing(const StageContext &ctx, const cv::Mat &signal, const cv::Mat &coverage) {
    auto start = Clock::now();
    require(!signal.empty() && signal.type() == CV_64F && coverage.type() == CV_32F &&
            signal.size() == coverage.size() && signal.total() <= INT_MAX &&
            cv::checkRange(signal) && cv::checkRange(coverage), "invalid taper backing inputs");
    cv::Mat planes[2], input, output(signal.size(), CV_16UC2);
    signal.convertTo(planes[0], CV_16U, 1024);
    coverage.convertTo(planes[1], CV_16U, 1024);
    cv::merge(planes, 2, input);
    cv::min(input, cv::Scalar::all(1024), input);
    int n = int(signal.total());
    Timing timing{};
    if (!ctx.device) {
        skin::each(n, [&](int i) {
            auto pair = input.ptr<cv::Vec2w>()[i];
            int share = lower_share(pair[0], pair[1]);
            output.ptr<cv::Vec2w>()[i] = cv::Vec2w(share, lower_guard(share, pair[1]));
        });
    } else {
#ifdef LL_METAL
        feedback::Engine engine(ctx);
        feedback::Engine::Batch batch(engine);
        size_t bytes = output.total() * output.elemSize();
        auto src = batch.buffer(bytes, true), dst = batch.buffer(bytes, true);
        memcpy(src.contents, input.data, bytes);
        batch.timing.upload_bytes += bytes;
        batch.run(@"fb_backing", n, {src, dst});
        timing = batch.finish(bytes);
        memcpy(output.data, dst.contents, bytes);
#else
        throw std::runtime_error("Metal backing unavailable");
#endif
    }
    Backing result;
    cv::split(output, planes);
    planes[0].convertTo(result.skin, CV_64F, 1. / 1024);
    planes[1].convertTo(result.guard, CV_32F, 1. / 1024);
    feedback::record(ctx, "hair.taper.backing", start, timing);
    return result;
}

cv::Mat lower_scalp(const StageContext &ctx, const hair::Ground &g, const hair::Photo &v) {
    using hair::step;
    cv::Mat out = cv::Mat::zeros(v.area.size(), CV_64F);
    if (v.name != "side" || std::abs(v.cam.axes[1]) < .92)
        return out;
    double top = 1e9, bottom = -1e9;
    for (auto &ear : g.ears)
        for (auto p : ear)
            if (p[0] * v.cam.at[0] > 0) {
                auto q = v.at(p);
                top = std::min(top, q[1]);
                bottom = std::max(bottom, q[1]);
            }
    if (bottom - top < 2 * v.near)
        return out;
    // Distance to skin, not the backdrop. The latter can be just as bright as
    // scalp.
    cv::Mat dist;
    cv::distanceTransform(v.area != 1, dist, cv::DIST_L2, 5);
    cv::Mat raw(v.area.size(), CV_8U, cv::Scalar(255));
    skin::each(v.w * v.h, [&](int i) {
        if (!v.hair.data[i] || !v.clear.data[i] || v.far.ptr<double>()[i] >= 1e4)
            return;
        double d = dist.ptr<float>()[i] / v.near;
        double band = step((i / v.w - top) / (bottom - top), -.94, -.48) * (1 - step(d, 2.5, 4.0));
        if (band <= 0)
            return;
        auto c = v.colour.ptr<hair::V>()[i];
        auto s = v.bare.ptr<cv::Vec3f>()[i];
        // Fit a hair/skin mixture in linear light. The chromatic component
        // rejects neutral highlights on otherwise dark hair.
        double a = 0, b = 0;
        for (int k = 0; k < 3; k++) {
            double delta = s[k] - g.tone[k];
            a += (c[k] - g.tone[k]) * delta;
            b += delta * delta;
        }
        double warm = s[0] - s[2], tint = g.tone[0] - g.tone[2];
        if (b < .002 || warm - tint < .012 || s[0] < g.tone[0] * 1.6)
            return;
        double lum = std::clamp(a / b, 0., 1.);
        double colour = std::clamp((c[0] - c[2] - tint) / (warm - tint), 0., 1.);
        double skin = std::sqrt(lum * colour);
        double confidence = step(colour, .004, .05) * step(v.cover.ptr<double>()[i], .30, .72);
        raw.data[i] = uchar(cvRound(254 * std::sqrt(skin) * band * confidence));
    });
    auto strength = lower_filter(ctx, raw, std::clamp(cvRound(.21 * v.near), 2, 20));
    strength.convertTo(out, CV_64F, 1. / 254);
    return out;
}
} // namespace photo
