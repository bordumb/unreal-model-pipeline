// Exercise local photo interpolation on scalar tails, edges and interior pixels.
#include "photos/reader_resample.hpp"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    int w = std::stoi(argv[1]), h = std::stoi(argv[2]);
    double scale = std::stod(argv[3]);
    if (w <= 0 || w > 8192 || h <= 0 || h > 8192 || !(scale > 0 && scale <= 4))
        return 2;
    cv::Mat input(h, w, CV_32FC3);
    for (int i = 0; i < 3 * h * w; ++i)
        input.ptr<float>()[i] = ((i * 193u + 71u) % 997u) / 997.f;
    int cols = cvRound(scale * w), rows = cvRound(scale * h);
    auto image =
        scale < 1 ? reader::shrink(input, cols, rows, scale) : reader::enlarge(input, cols, rows, scale);
    std::cout.write(reinterpret_cast<const char *>(image.data), image.total() * image.elemSize());
    return std::cout.good() ? 0 : 2;
}
