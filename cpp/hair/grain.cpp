// Recover directional reflectance only where accepted fibres and the photographed scalp agree.
#include "grain.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
namespace {
cv::Mat contrast(const Photo &v) {
    cv::Mat mask = v.hair & (v.cover > .97) & v.clear, weight, edge;
    mask.convertTo(weight, CV_32F);
    cv::distanceTransform(mask, edge, cv::DIST_L2, 5);
    cv::Mat loglight(v.h, v.w, CV_32F);
    for (int i = 0; i < v.w * v.h; ++i) {
        auto p = v.colour.ptr<V>()[i];
        loglight.ptr<float>()[i] = std::log(float((p[0] + p[1] + p[2]) / 3 + .002));
    }
    auto smooth = [&](double cm) {
        cv::Mat top, bottom;
        cv::GaussianBlur(loglight.mul(weight), top, {}, cm * v.near);
        cv::GaussianBlur(weight, bottom, {}, cm * v.near);
        cv::divide(top, cv::max(bottom, 1e-6), top);
        return top;
    };
    auto fine = smooth(.025), lock = smooth(.16);
    auto wide = smooth(.36);
    cv::Mat band = cv::Mat::zeros(v.h, v.w, CV_32F);
    for (int y = 1; y < v.h - 1; ++y)
        for (int x = 1; x < v.w - 1; ++x) {
            int i = y * v.w + x;
            double d = edge.ptr<float>()[i] / v.near, q = cv::norm(v.grain.ptr<cv::Vec2d>()[i]);
            double patch = lock.ptr<float>()[i];
            double ribbon = (patch - wide.ptr<float>()[i]) * step(d,.55,1.08) * step(q,.4,.8);
            double change = fine.ptr<float>()[i] - patch + .65 * ribbon;
            band.ptr<float>()[i] = std::clamp(change, -.5, .5) * step(d,.04,.24) * step(q,.2,.65);
        }
    return band;
}
NSArray *triple(V p) { return @[@(p[0]), @(p[1]), @(p[2])]; }
} // namespace

NSDictionary *grain_map(const Photo &v, const Stand &stand, const Bundles &fixed,
                        const Bundles &posed, const Path &out, const cv::Mat &crown) {
    cv::Mat surface(v.h, v.w, CV_64F, cv::Scalar(1e5));
    for (auto *layer : {&fixed, &posed})
        for (const auto &bundle : *layer)
            for (const auto &p : bundle.p) {
                auto q = v.at(p);
                if (!(q[2] > 0 && q[0] >= -.5 && q[0] < v.w && q[1] >= -.5 && q[1] < v.h))
                    continue;
                int x = std::nearbyint(q[0]), y = std::nearbyint(q[1]);
                if (x < v.w && y < v.h) {
                    double &z = surface.at<double>(y,x);
                    z = std::min(z,q[2]);
                }
            }
    int side = 2 * std::max(1, int(std::nearbyint(.12 * v.near))) + 1;
    cv::erode(surface, surface, cv::getStructuringElement(cv::MORPH_RECT, {side,side}));
    cv::Mat depth = v.far.clone();
    cv::Mat extra = (depth >= 1e4) & (v.hair != 0) & (surface < 1e4);
    cv::add(surface, .5, depth, extra);
    cv::Mat known = depth < 1e4;
    depth *= stand.scale;
    double low, high;
    cv::minMaxLoc(depth, &low, &high, nullptr, nullptr, known);
    double span = std::max(1., high-low);
    auto band = contrast(v);
    if (!crown.empty())
        cv::addWeighted(band, 1., crown, .75, 0., band);
    B rgb(3 * v.w * v.h);
    for (int i = 0; i < v.w * v.h; ++i) {
        rgb[3*i] = cv::saturate_cast<uchar>(255 * (band.ptr<float>()[i] + .5));
        rgb[3*i+1] = cv::saturate_cast<uchar>(255 * ((depth.ptr<double>()[i] - low) / span));
        rgb[3*i+2] = known.data[i];
    }
    skin::save(out, v.w, v.h, rgb.data());
    auto axes = [NSMutableArray array];
    for (int j = 0; j < 3; ++j) {
        auto a = axis(v.cam,j);
        double factor = j == 2 ? 1 : v.cam.zoom / (j == 0 ? v.w : v.h);
        [axes addObject:triple((stand.turn[0]*a[0] + stand.turn[1]*a[1] + stand.turn[2]*a[2])*factor)];
    }
    return @{@"eye":triple(stand.there(v.cam.at)), @"axes":axes,
             @"mid":@[@((v.cam.mid[0]+.5)/v.w), @((v.cam.mid[1]+.5)/v.h)], @"low":@(low), @"span":@(span)};
}
} // namespace hair
