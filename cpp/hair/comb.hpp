// Guide, grow, measure and package hair over a fitted scalp.
#pragma once
#include "hair/ground.hpp"
#include "traits.hpp"
#include "hair/clearance.hpp"
#include <span>

namespace hair {
constexpr double WIDE = .009, SPREAD = .15;
struct Gap {
    double missing, extra, outline;
};
struct Comb {
    const StageContext &ctx;
    Ground g;
    Points flow;
    D sweep_strength;
    std::vector<cv::Mat> rest, openings, crown_bands;
    void split();
    Bundle temples(int steps) const;
    void feather(Bundle &, Random &, int layer, int turn) const;
    void decimate(Bundles &) const;
    void nape(Bundles &) const;
    void separate(Bundles &) const;
    Points displacement;
    void *scalp = nullptr;
    explicit Comb(const StageContext &ctx);
    ~Comb();
    Comb(const Comb &) = delete;
    void guide();
    std::optional<Clearance> clearance;
    void protect(const Stand &);
    void outside(Bundles &) const;
    I roots();
    Points carry(std::span<const V> points) const;
    double fine(int root) const;
    std::pair<Bundle, D> follow(const I &roots, Random &chance, bool layer) const;
    std::pair<Bundle, I> hairs(const I &roots, Random &chance) const;
    I chosen(const I &pool) const;
    Bundles grown(const I &roots, int turn) const;
    std::vector<cv::Mat> drawn(const Bundles &bundles, std::vector<cv::Mat> *coverage = nullptr) const;
    void publish(const Bundles &bundles, const Stand &stand, const FibreTraits &beard);
};
std::vector<std::array<int, 12>> neighbourhoods(const Points &roots);
void lower_hairline(Comb &, Bundles &);
void sweep(const Comb &, Bundles &);
void cut(Bundle &b, const D &stop);
I gather(Bundle &b, Random &chance, double hold, std::span<const double> cling = {});
Bundle loose(const Ground &g, const Bundle &b, Random &chance, int count);
std::pair<Bundle, I> wound(const Knot &knot, Random &chance, int count, double deep = .05, int steps = 26,
                           double lean = 0, bool smooth_ridge = false);
Bundle escaping(const Knot &, Random &, int count);
struct Target {
    cv::Mat want, rim, near;
    double px;
    explicit Target(const Photo &v);
    Gap apart(const cv::Mat &have) const;
};
} // namespace hair
