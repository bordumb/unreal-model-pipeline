// Map posed geometry to studio coordinates and measure sample percentiles.
#pragma once
#include "masks.hpp"
#include "scene.hpp"
namespace skin {
template <class T> double percentile(std::vector<T> &v, double f = .5);

struct Stand {
    RGB turn[3], start, end;
    double scale;
    explicit Stand(NSDictionary *doc);
    RGB there(const RGB &v) const;
    Doubles person(const Path &home, const std::string &view, const match::Mesh &mesh) const;
};

} // namespace skin
