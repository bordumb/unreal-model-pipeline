// Reference support for a swept crown. All distances are in projected cm.
#include "layers.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
using cv::Mat;
double crown_limit(const Ground &g, const Photo &v) {
    double height = 0, top = INFINITY;
    for (auto &ear : g.ears) {
        if (ear.empty() || (v.name == "side" && ear.front()[0] * v.cam.at[0] < 0))
            continue;
        double lo = INFINITY, hi = -INFINITY;
        for (auto p : ear) {
            auto y = v.at(p)[1];
            lo = std::min(lo, y);
            hi = std::max(hi, y);
        }
        top = std::min(top, lo);
        height = std::max(height, hi - lo);
    }
    return height > 0 ? top - .47 * height : 0;
}

// A monotone remapping leaves a band of different depths around the contour.
// The surface becomes more compact while deeper backing remains undisturbed.
double crown_compression(double inward, double offset) {
    double d = inward - offset;
    double weight = 1 - step(d, .50, 1.48);
    return -weight * std::clamp(.86 * d, -.88, .57);
}

Crown crown_map(const Photo &v, const Layers &field, const Mat &openings, double bottom) {
    Crown out;
    const double px = v.near;
    auto shape = outline(v);
    auto distance = -beyond(shape, px);
    cv::GaussianBlur(distance, out.distance, {}, .17 * px);
    Mat paired;
    Mat(field.id != 0).convertTo(paired, CV_32F, 1. / 255);
    cv::GaussianBlur(paired, paired, {}, 1.16 * px);
    out.weight = Mat::zeros(shape.size(), CV_32F);
    out.relief = out.weight.clone();
    if (bottom <= 0 || !cv::countNonZero(field.id))
        return out;
    // Measure the contrast of whole locks. Normalize the blurs by the
    // valid area to avoid picking up the bright background or forehead.
    Mat valid, loglight(v.h, v.w, CV_32F), edge;
    Mat(v.hair & v.clear & (v.cover > .90) & (openings < .02)).convertTo(valid, CV_32F);
    cv::distanceTransform(valid > 0, edge, cv::DIST_L2, 5);
    for (int y = 0; y < v.h; y++)
        for (int x = 0; x < v.w; x++) {
            auto p = v.colour.at<V>(y, x);
            loglight.at<float>(y, x) = std::log(.002 + .213 * p[0] + .715 * p[1] + .072 * p[2]);
        }
    auto blur = [&](double sigma) {
        Mat a, b;
        cv::GaussianBlur(loglight.mul(valid), a, {}, sigma * px);
        cv::GaussianBlur(valid, b, {}, sigma * px);
        cv::divide(a, cv::max(b, 1e-6), a);
        return a;
    };
    Mat lock = blur(.105), base = blur(.55);
    Mat seams = Mat::zeros(shape.size(), CV_8U);
    for (auto &s : field.major)
        cv::polylines(seams, s.path, false, 255, std::max(1, cvRound(px * .06)));
    Mat groove;
    cv::distanceTransform(seams == 0, groove, cv::DIST_L2, 5);
    for (int y = 0; y < std::min(v.h, int(bottom)); ++y)
        for (int x = 0; x < v.w; ++x) {
            cv::Point p(x, y);
            double w = step((bottom - y) / px, 0, 1.45) * step(paired.at<float>(p), .012, .14);
            out.weight.at<float>(p) = w;
            if (w == 0 || valid.at<float>(p) == 0)
                continue;
            double signal = lock.at<float>(p) - base.at<float>(p);
            double path = std::exp(-.5 * square(groove.at<float>(p) / (.115 * px)));
            double strength = w * step(edge.at<float>(p) / px, .20, .62) *
                              step(cv::norm(v.grain.at<cv::Vec2d>(p)), .2, .65);
            out.relief.at<float>(p) =
                strength * std::clamp(.84 * signal - .19 * path * step(-signal, .01, .17), -.34, .24);
        }
    return out;
}
// Missing optical depth in the outer band, in units of existing fibres.
// Suppress marginal or already dense pixels instead of forcing an opaque rim.
double backing_demand(double target, double cover, double depth) {
    if (target <= cover || target < .70 || depth <= 0 || depth >= 1.6)
        return 0;
    double wanted = -std::log1p(-std::min(.993, target));
    double have = -std::log1p(-std::clamp(cover, 0., .999));
    return step(depth, 0, .12) * (1 - step(depth, .95, 1.6)) *
           std::clamp(wanted / std::max(.35, have) - 1., 0., 7.);
}
} // namespace hair
