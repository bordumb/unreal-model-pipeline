// Resample linear RGB without changing the optimizer input by an ULP.
#pragma once
#include <opencv2/core.hpp>
namespace reader {
cv::Mat shrink(const cv::Mat &image, int width, int height, double scale = 0);
cv::Mat enlarge(const cv::Mat &image, int width, int height, double scale = 0);
} // namespace reader
