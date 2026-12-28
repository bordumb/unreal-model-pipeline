// Reclassify an enclosed highlight only when hair flow continues through its core.
#include "photos/hair_islands.hpp"
#include <iostream>

int main() try {
    const cv::Rect lock(32, 36, 64, 10);
    for (int turn : {0, 1}) {
        cv::Mat labels(82, 128, CV_8U, cv::Scalar(2)), rgb(labels.size(), CV_8UC3);
        labels(lock).setTo(1);
        for (int y = 0; y < rgb.rows; ++y)
            for (int x = 0; x < rgb.cols; ++x) {
                int b = 80 + 12 * (y % 4) + 35 * lock.contains(cv::Point(x, y));
                rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(b + 30, b, b - 25);
            }
        cv::Mat smooth = rgb.clone(), crossing = rgb.clone(), pink = rgb.clone(), open = labels.clone();
        smooth(lock).setTo(cv::Scalar(179, 144, 121));
        for (int y = lock.y; y < lock.y + lock.height; ++y)
            for (int x = lock.x; x < lock.x + lock.width; ++x) {
                crossing.at<cv::Vec3b>(y, x) = rgb.at<cv::Vec3b>(lock.y + (x % 4), x);
                pink.at<cv::Vec3b>(y, x)[0] += 30;
            }
        open.at<unsigned char>(lock.y - 1, lock.x) = 0;
        if (turn)
            for (auto *m : {&labels, &rgb, &smooth, &crossing, &pink, &open})
                cv::rotate(*m, *m, cv::ROTATE_90_CLOCKWISE);
        for (auto &negative : {smooth, crossing, pink})
            CV_Assert(photo::repair_hair_islands(labels.clone(), negative, 24.) == 0);
        CV_Assert(photo::repair_hair_islands(open, rgb, 24.) == 0);
        CV_Assert(photo::repair_hair_islands(labels, rgb, 24.) == lock.area());
        CV_Assert(!cv::countNonZero(labels != 2));
        CV_Assert(photo::repair_hair_islands(labels, rgb, 24.) == 0);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
