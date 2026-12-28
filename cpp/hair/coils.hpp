// Short loose coils keep their root draw and tuft membership through the
// outline fit.
#pragma once
#include "comb.hpp"
#include "traits.hpp"

namespace hair {
struct Coils {
    struct Site {
        V foot, normal, flow;
        double edge, coat;
    };
    FibreTraits traits;
    double diameter;
    I roots;
    D strength;
    void sample(const Points &p, const D &edge, const D &support, double area);
    Bundle springs(const std::vector<Site> &sites, V tone, Random &rng) const;
    Bundles layers(const Bundle &top, const std::vector<Site> &sites, const B &keep, V tone) const;
    Bundles grow(const Comb &) const;
    void finish_geometry(Bundles &) const;
};
void finish_fibre_colour(Bundle &, const FibreTraits &, const std::array<Points, 2> &ears);
cv::Mat coil_transition(const cv::Mat &rgb, const cv::Mat &hair, const cv::Mat &skin, double px,
                        cv::Mat &openings);
cv::Mat silver_detail(const cv::Mat &rgb, const cv::Mat &hair, double px);
void coil_backing(cv::Mat &paint, const cv::Mat &coverage, double px, double eye_row);
void coil_density(const cv::Mat &hair, double near, cv::Mat &strands);
std::optional<Coils> prepare_coils(Comb &, const Stand &, const FibreTraits &);
} // namespace hair
