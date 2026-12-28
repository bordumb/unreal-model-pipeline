// Known colour and contrast errors on parallel fibres, with no character data.
#include "look/lock_colour.hpp"
#include <iostream>
#include <stdexcept>

using namespace feedback::locks;
void expect(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

int main() try {
    constexpr int n = 144;
    cv::Mat source(n, n, CV_8UC3), grain(n, n, CV_8UC3);
    cv::Mat flat(n, n, CV_8UC3, cv::Scalar::all(75));
    std::vector<int> ids;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            double s = std::sin(x * CV_PI / 8);
            grain.at<cv::Vec3b>(y, x) = {uchar(128 + 80 * s), 0, 255};
            source.at<cv::Vec3b>(y, x) = {uchar(106 + 24 * s), uchar(82 + 15 * s), uchar(65 + 9 * s)};
            if (x >= 8 && x < n - 8 && y >= 8 && y < n - 8)
                ids.push_back(y * n + x);
        }
    auto e = measure(source, flat, grain, ids, 24);
    Fit fit;
    fit.update(e, .3, 0);
    expect(fit.active && fit.log_tint[0] > fit.log_tint[1] && fit.log_tint[2] < 0, "lost the warm tint");
    expect(fit.gain[0] > .3 && fit.gain[0] > fit.gain[2], "missed aligned highlights");
    auto inverse = measure(flat, source, grain, ids, 24);
    expect(cv::norm(inverse.contrast + e.contrast) < 1e-6, "overstated highlights should decrease");
    auto field = relief(source, flat, grain, ids, 24);
    expect(field.at<cv::Vec3b>(72, 68)[0] > 150 && field.at<cv::Vec3b>(72, 76)[0] < 106,
           "lost lock placement");
    expect(field.at<cv::Vec3b>(0, 0)[1] == 0, "correction escaped the hair mask");
    cv::Mat tint(n, n, CV_8UC3, cv::Scalar(140, 112, 90));
    auto constant = relief(tint, flat, grain, ids, 24);
    expect(constant.at<cv::Vec3b>(72, 72)[0] == 128, "uniform tint baked into local correction");
    Fit same, dark, absent;
    same.update(measure(source, source, grain, ids, 24), .3, 0);
    cv::Mat low(n, n, CV_8UC3, cv::Scalar::all(26)), brown;
    source.convertTo(brown, CV_8U, .30);
    Fit warm, matched, black;
    warm.update(measure(brown, low, grain, ids, 24), .10, 0);
    expect(warm.active && warm.log_tint[0] > warm.log_tint[2] && warm.gain[0] > 0,
           "dark hair with a resolved warm pattern was left neutral");
    expect(warm.sheen > 0 && fit.sheen == 0, "unsupported highlight change");
    warm.update(measure(brown, brown, grain, ids, 24), .10, 1);
    expect(warm.sheen == 0, "highlight correction stayed on after convergence");
    dark.update(measure(low, flat, grain, ids, 24), .10, 0);
    matched.update(measure(brown, brown, grain, ids, 24), .10, 0);
    cv::Mat noise(n, n, CV_8UC3, cv::Scalar(8, 3, 1));
    black.update(measure(noise, low, grain, ids, 24), .02, 0);
    expect(!matched.active && !black.active, "amplified noise or an already matching dark tint");
    grain.setTo(cv::Scalar(128, 0, 0));
    absent.update(measure(source, flat, grain, ids, 24), .3, 0);
    expect(!same.active && !dark.active && !absent.active, "modified unsupported material");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
