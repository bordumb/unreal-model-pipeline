// Stash optional fit diagnostics in the supervised trace directory.
#pragma once
#include "comb.hpp"
namespace hair {
struct Audit {
    Path root;
    Audit();
    static Path trace();
    static void payload(const std::string &name, const Bundles &, int vertices, int elements,
                        const float *xyz, const float *normal, const float *uv, const float *colour,
                        const uint32_t *indices);
    static void capture(std::string name, const void *data, size_t bytes);
    static void masks(const Photo &view, const cv::Mat &paint, const cv::Mat &cover, V tone);
    void points(const Bundles &);
    void raw(std::string name, const void *data, size_t bytes);
    void write(int turn, const Ground &g, const Bundles &bundles, const std::vector<cv::Mat> &masks,
               const I &roots);
    void selected(const Ground::Fit &state);
};
} // namespace hair
