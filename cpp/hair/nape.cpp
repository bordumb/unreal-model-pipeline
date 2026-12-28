// Profiles below tied hair. Use both the neck surface and its visible background.
#include "photos/fringe.hpp"
#include <opencv2/imgproc.hpp>

namespace photo {
namespace {
using Pixel = cv::Vec3d;
double level(Pixel p) { return (p[0] + p[1] + p[2]) / 3; }
double range(Pixel p) { return std::max({p[0], p[1], p[2]}) - std::min({p[0], p[1], p[2]}); }
Pixel median(const std::vector<Pixel> &p) {
    Pixel out;
    for (int k = 0; k < 3; ++k) {
        hair::D values;
        values.reserve(p.size());
        for (const auto &rgb : p)
            values.push_back(rgb[k]);
        out[k] = hair::percentile(values);
    }
    return out;
}
} // namespace

// Estimate the share of unobstructed background or skin. A single colour
// channel may have little contrast or reversed polarity on light hair.
double nape_transmission(Pixel p, Pixel ink, Pixel bare, Pixel back, double noise) {
    if (level(ink) <= .20 * level(back)) {
        if (level(p) >= 1.12 * level(bare))
            return 0;
        double amount = 1;
        for (int k = 0; k < 3; ++k)
            amount = std::min(amount, (p[k] - ink[k]) / std::max(.04, bare[k] - ink[k]));
        return std::max(0., amount);
    }
    auto axis = bare - ink;
    if (cv::norm(axis) < std::max(.04, 8 * noise))
        return 0;
    double amount = std::clamp((p - ink).dot(axis) / axis.dot(axis), 0., 1.);
    double residual = cv::norm((p - ink) - amount * axis);
    return amount * (1. - hair::step(residual, std::max(.025, 4 * noise), std::max(.09, 10 * noise)));
}

cv::Mat transmission(const hair::Photo &v, const hair::Knot &knot, cv::Mat &loose) {
    if (v.name != "side")
        return {};
    cv::Rect box = cv::boundingRect(knot.shown);
    int centre = box.x + (box.width - 1) / 2, high = box.y + box.height - 1, radius = (box.height - 1) / 2;
    int first = std::max(0, high - radius / 2), last = std::min(v.h, high + 2 * radius);
    if (first >= last || radius < .75 * v.near)
        return {};
    std::vector<Pixel> wall, dark;
    for (int y = box.y; y <= high; ++y)
        for (int x = box.x; x < box.x + box.width; ++x)
            if (knot.shown.at<unsigned char>(y, x))
                dark.push_back(v.colour.at<Pixel>(y, x));
    const int sign = centre > v.w / 2 ? 1 : -1;
    hair::I edge(v.h);
    for (int y = first; y < last; ++y) {
        int rear = sign == 1 ? v.w - 1 : 0;
        while (rear >= 0 && rear < v.w && v.far.at<double>(y, rear) >= 1e4)
            rear -= sign;
        if (rear < 0 || rear >= v.w)
            rear = sign == 1 ? v.w - 1 : 0;
        edge[y] = rear;
        for (int x = 0; x < v.w; ++x) {
            int delta = (centre - x) * sign;
            if ((x - rear) * sign > .5 * v.near && delta > -radius && delta < 2 * radius &&
                !v.area.at<unsigned char>(y, x))
                wall.push_back(v.colour.at<Pixel>(y, x));
        }
    }
    if (wall.size() < v.near * v.near || dark.empty())
        return {};
    Pixel back = median(wall), ink = median(dark);
    hair::D errors;
    for (auto p : wall)
        for (int i = 0; i < 3; ++i)
            errors.push_back(std::abs(p[i] - back[i]));
    double contrast = cv::norm(back-ink) / std::max(.01,cv::norm(back));
    double noise = hair::percentile(errors);
    std::printf("nape: wall %.4f knot %.4f contrast %.3f median wall noise %.4f\n",level(back),level(ink),contrast,noise);
    if (level(back) < .09 || range(back) > .13 * level(back) ||
        noise > .08 * level(back) || contrast < .28 || cv::norm(back-ink) < 8 * noise)
        return {};
    cv::Mat light = cv::Mat::zeros(v.h, v.w, CV_64F);
    auto warm = [](Pixel p) { return p[0] - p[2] > .25 * level(p); };
    for (int y = first; y < last; ++y) {
        if ((centre - edge[y]) * sign <= .75 * v.near)
            continue;
        int skin = 0;
        for (int x = 0; x < v.w; ++x) {
            double d = (x - edge[y]) * sign / v.near;
            Pixel p = v.colour.at<Pixel>(y, x);
            if (d > -3.5 && d < -1.6 && v.area.at<unsigned char>(y, x) == 1 && v.far.at<double>(y, x) < 1e4 &&
                warm(p) && level(p) > .30 * level(v.bare.at<cv::Vec3f>(y, x)))
                ++skin;
        }
        if (skin <= .55 * v.near)
            continue;
        for (int x = 0; x < v.w; ++x) {
            double d = (x - edge[y]) * sign / v.near;
            if (d <= -2 || (centre - x) * sign <= 0)
                continue;
            Pixel p = v.colour.at<Pixel>(y, x);
            bool neutral = range(p) < .24 * level(p);
            if (!(neutral && d > -.55) && !(warm(p) && v.far.at<double>(y, x) < 1e4))
                continue;
            Pixel bare = neutral ? back : Pixel(v.bare.at<cv::Vec3f>(y, x));
            double amount = nape_transmission(p,ink,bare,back,noise);
            light.at<double>(y, x) = std::max(0., (amount - .04) / .96);
        }
    }
    loose = cv::Mat::zeros(v.h, v.w, CV_64F);
    int run = std::max(1, int(std::nearbyint(.22 * v.near)));
    for (int y = first; y < last; ++y) {
        for (int x = 0; x < v.w; ++x) {
            if (!light.at<double>(y, x))
                continue;
            double support = 0;
            for (int i = 1; i <= run && y + i < last; ++i)
                support += light.at<double>(y + i, x) / run;
            double d = (x - edge[y]) * sign / v.near;
            double amount = light.at<double>(y, x) * hair::step(support, .025, .16) * hair::step(d, -2, -1) *
                hair::step((centre - x) * sign, 0, .35 * radius);
            loose.at<double>(y,x) = float(amount);
            light.at<double>(y,x) = float(amount * (.16 + .84 * hair::step(d, -.12, .38)));
        }
    }
    int size = 2 * std::max(1, int(std::nearbyint(.20 * v.near))) + 1;
    cv::dilate(loose, loose, cv::Mat::ones(size,size,CV_8U));
    return cv::countNonZero(light) ? light : cv::Mat{};
}
} // namespace photo
