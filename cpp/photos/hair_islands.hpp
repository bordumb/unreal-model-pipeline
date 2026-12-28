// Recover bright locks mistaken for skin without filling real partings or scalp gaps.
#pragma once
#include <opencv2/imgproc.hpp>

namespace photo {
// A bright lock must have directional texture *inside* the patch that continues
// into the surrounding hair. Ignore the contour itself: even a bare part has
// strong gradients there. Use doubled angles so opposite fibre directions agree.
inline int repair_hair_islands(cv::Mat labels, const cv::Mat &rgb, double px) {
    CV_Assert(labels.type() == CV_8U && rgb.type() == CV_8UC3 && labels.size() == rgb.size());
    if (!(px >= 6 && px <= std::min(labels.rows, labels.cols)))
        return 0;
    cv::Mat ids, stats, centers;
    int count = cv::connectedComponentsWithStats(labels == 1, ids, stats, centers, 8, CV_32S, cv::CCL_WU);
    const int pad = std::max(4, cvRound(.28 * px));
    int recovered = 0;
    for (int k = 1; k < count; ++k) {
        const auto *s = stats.ptr<int>(k);
        int n = s[cv::CC_STAT_AREA];
        if (n < 24 || n > 2 * px * px)
            continue;
        cv::Rect box(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP], s[cv::CC_STAT_WIDTH], s[cv::CC_STAT_HEIGHT]);
        if (box.width > 6 * px || box.height > 6 * px)
            continue;
        box += cv::Size(2 * pad, 2 * pad);
        box -= cv::Point(pad, pad);
        if ((box & cv::Rect({}, labels.size())) != box)
            continue;
        cv::Mat patch = ids(box) == k;
        std::vector<cv::Point> points;
        cv::findNonZero(patch, points);
        auto size = cv::minAreaRect(points).size;
        double width = std::min(size.width, size.height), length = std::max(size.width, size.height);
        if (width > .85 * px || length < std::max(3 * width, .6 * px))
            continue;
        cv::Mat ring, core, guard;
        int radius = std::clamp(cvRound(.06 * px), 1, pad / 2);
        auto kernel = [](int r) {
            return cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * r + 1, 2 * r + 1});
        };
        cv::dilate(patch, ring, kernel(pad));
        if (cv::countNonZero(ring & ~patch & (labels(box) != 2)))
            continue;
        cv::erode(patch, core, kernel(radius));
        if (cv::countNonZero(core) < std::max(16, n / 4))
            continue;
        cv::dilate(patch, guard, kernel(radius));
        ring.setTo(0, guard);

        cv::Mat gray, dx, dy;
        cv::cvtColor(rgb(box), gray, cv::COLOR_RGB2GRAY);
        cv::Sobel(gray, dx, CV_32F, 1, 0, 3, .125);
        cv::Sobel(gray, dy, CV_32F, 0, 1, 3, .125);
        auto flow = [&](const cv::Mat &mask) {
            double xx = cv::mean(dx.mul(dx), mask)[0], yy = cv::mean(dy.mul(dy), mask)[0];
            double xy = cv::mean(dx.mul(dy), mask)[0];
            return cv::Vec3d(yy - xx, -2 * xy, xx + yy);
        };
        auto a = flow(core), b = flow(ring);
        double inside = std::hypot(a[0], a[1]), outside = std::hypot(b[0], b[1]);
        if (a[2] < 9 || b[2] < 9 || a[2] < .1 * b[2] || inside < .45 * a[2] || outside < .45 * b[2] ||
            a[0] * b[0] + a[1] * b[1] < .8 * inside * outside)
            continue;
        // A neutral highlight raises all three channels. Do not erase a pink
        // parting or import neighbouring skin into a dark groom.
        auto c = cv::mean(rgb(box), core), d = cv::mean(rgb(box), ring);
        if (cv::mean(gray, core)[0] <= cv::mean(gray, ring)[0] || c[0] - c[1] > d[0] - d[1] + 12)
            continue;
        labels(box).setTo(2, patch);
        recovered += n;
    }
    return recovered;
}

// Use the same head-plane scale for geometry, atlas projection and feedback.
template <class Camera>
inline void resolve_hair_islands(std::vector<unsigned char> &area, const std::vector<unsigned char> &rgb,
                                 const Camera &cam) {
    int w = cam.width, h = cam.height;
    CV_Assert(area.size() == size_t(w) * h && rgb.size() == area.size() * 3);
    double scale = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6., cam.at[2] - 172.);
    int repaired = repair_hair_islands(cv::Mat(h, w, CV_8U, area.data()),
                                      cv::Mat(h, w, CV_8UC3, const_cast<unsigned char *>(rgb.data())), scale);
    if (repaired)
        std::printf("Hair mask recovered %d pixels in enclosed bright locks\n", repaired);
}
} // namespace photo
