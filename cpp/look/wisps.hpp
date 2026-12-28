// Project static masks once, then measure only fresh translucent-pixel feedback.
#pragma once
#include "feedback.hpp"
#include <opencv2/core.hpp>
namespace feedback::wisps {
struct Camera {
    cv::Mat paint, room, reserved, photo, render;
};
struct Samples {
    int camera;
    bool mirrored;
    cv::Mat xy, sees;
};
struct Flat {
    cv::Mat hides, reserved;
};
struct Correction {
    std::vector<cv::Mat> errors;
    double score;
    bool updated;
};
cv::Mat footprint(const StageContext &, const cv::Mat &paint, double near);
cv::Mat ear_distance(const cv::Mat &inside, double near);
Flat flat(Engine &engine, const std::vector<Camera> &views, const std::vector<Samples> &samples,
          const cv::Mat &scalp);
Correction score(Engine &engine, const std::vector<Camera> &views, double previous);
void balance(Engine &engine, const std::vector<Samples> &samples, const Flat &flat, const Correction &change,
             cv::Mat &paint);
} // namespace feedback::wisps
