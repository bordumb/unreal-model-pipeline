// Cubic and area filtering with the arm64 reference's float operation order.
#include "reader_resample.hpp"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <vector>
namespace reader {
using cv::Mat;
using std::pair;
using std::vector;
using F3 = cv::Vec3f;
namespace {
struct CubicTap {
    int i[4];
    float q[4];
    CubicTap(int position, int size, double inv_scale) {
        float a = float((position + .5) * inv_scale - .5);
        int base = int(std::floor(a));
        float x = a - base;
        for (int k = 0; k < 4; ++k)
            i[k] = std::clamp(base + k - 1, 0, size - 1);
        float d = x + 1;
        q[0] = std::fma(std::fma(std::fma(-.75f, d, 3.75f), d, -6.f), d, 3.f);
        auto middle = [](float u) { return std::fma(std::fma(1.25f, u, -2.25f) * u, u, 1.f); };
        q[1] = middle(x);
        q[2] = middle(1.f - x);
        q[3] = 1.f - q[0] - q[1] - q[2];
    }
};
inline void cubic_rgb(const float *src, int width, int height, float *dst, int cols, int rows, double sx,
                      double sy) {
    std::vector<CubicTap> x;
    x.reserve(cols);
    for (int i = 0; i < cols; ++i)
        x.emplace_back(i, width, 1 / sx);
    const int stride = cols * 3;
    std::vector<float> pool(4 * stride);
    int valid[4]{-1, -1, -1, -1};
    for (int y = 0; y < rows; ++y) {
        CubicTap t(y, height, 1 / sy);
        const float *line[4];
        for (int j = 0; j < 4; ++j) {
            const int r = t.i[j], slot = r % 4;
            float *out = pool.data() + stride * slot;
            line[j] = out;
            if (valid[slot] == r)
                continue;
            valid[slot] = r;
            const float *p = src + 3 * width * r;
            for (const auto &a : x)
                for (int c = 0; c < 3; ++c) {
                    float v = p[3 * a.i[0] + c] * a.q[0];
                    for (int i = 1; i < 4; ++i)
                        v = std::fma(p[3 * a.i[i] + c], a.q[i], v);
                    *out++ = v;
                }
        }
        int k = 0;
        // Four-wide vector blocks evaluate the vertical taps in reverse.
        for (; k < stride - stride % 4; ++k) {
            float v = line[3][k] * t.q[3];
            for (int j = 2; j >= 0; --j)
                v = std::fma(line[j][k], t.q[j], v);
            dst[k] = v;
        }
        for (; k < stride; ++k) {
            float v = std::fma(line[0][k], t.q[0], line[1][k] * t.q[1]);
            dst[k] = std::fma(line[3][k], t.q[3], std::fma(line[2][k], t.q[2], v));
        }
        dst += stride;
    }
}

} // namespace
cv::Mat enlarge(const cv::Mat &image, int w, int h, double scale) {
    CV_Assert(w > 0 && h > 0 && w < INT_MAX / 12 && image.isContinuous() && image.type() == CV_32FC3);
    if (image.cols == w && image.rows == h)
        return image.clone();
    cv::Mat output(h, w, CV_32FC3);
    cubic_rgb(image.ptr<float>(), image.cols, image.rows, output.ptr<float>(), w, h,
              scale > 0 ? scale : double(w) / image.cols, scale > 0 ? scale : double(h) / image.rows);
    return output;
}
Mat shrink(const Mat &im, int w, int h, double scale) {
    CV_Assert(w > 0 && h > 0 && w < INT_MAX / 3 && im.type() == CV_32FC3);
    // Whole pixel bins have a dedicated integer-area routine. Preserve its
    // row reduction and treatment of partial blocks along the lower edges.
    double sx = scale > 0 ? 1 / scale : double(im.cols) / w;
    double sy = scale > 0 ? 1 / scale : double(im.rows) / h;
    if (sx < 1 || sy < 1 || (sx == std::round(sx) && sy == std::round(sy)) ||
        (im.cols == w && im.rows == h)) {
        Mat v;
        cv::resize(im, v, scale > 0 ? cv::Size() : cv::Size(w, h), scale, scale, cv::INTER_AREA);
        return v;
    }
    auto taps = [scale](int src, int dst) {
        vector<vector<pair<int, float>>> taps(dst);
        double step = scale > 0 ? 1. / scale : 1. / (double(dst) / src);
        for (int j = 0; j < dst; ++j) {
            double lo = j * step, hi = lo + step, area = std::min(step, src - lo);
            for (int x = int(lo); x < std::min(src, int(std::ceil(hi))); x++) {
                double weight = std::min(double(x + 1), hi) - std::max(double(x), lo);
                if (weight > .001)
                    taps[j].emplace_back(x, float(weight / area));
            }
        }
        return taps;
    };
    Mat tmp(im.rows, w, CV_32FC3), out(h, w, CV_32FC3);
    auto xs = taps(im.cols, w), ys = taps(im.rows, h);
    for (int y = 0; y < im.rows; y++)
        for (int x = 0; x < w; x++) {
            F3 sum{};
            for (auto [i, k] : xs[x])
                for (int c = 0; c < 3; c++)
                    sum[c] = std::fma(k, im.at<F3>(y, i)[c], sum[c]);
            tmp.at<F3>(y, x) = sum;
        }
    // Vertical SIMD blocks are not fused. A final one to four scalars are.
    const int first_tail = ((3 * w - 1) / 4) * 4;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            F3 sum{};
            for (auto [i, k] : ys[y])
                for (int c = 0; c < 3; c++)
                    sum[c] = 3 * x + c < first_tail ? (sum[c] + k * tmp.at<F3>(i, x)[c])
                                                    : std::fma(k, tmp.at<F3>(i, x)[c], sum[c]);
            out.at<F3>(y, x) = sum;
        }
    return out;
}

} // namespace reader
