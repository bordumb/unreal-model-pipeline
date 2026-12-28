// Correct centerlines against every pose while preserving the order of surviving strands.
#pragma once
#include "hair/distribution.hpp"
#include "hair/solid.hpp"
#include <span>
namespace hair {
Solid scene(const Mesh &, const D &, const B &, const B &, const Stand &, Checks &);
using Carry = std::function<Points(std::span<const V>)>;
struct Clearance {
    std::vector<Solid> solids;
    Checks packed;
    using Counts = std::array<int, 6>;
    I repair(Points &points, int steps, const Carry &carry, Counts *counts = nullptr) const;
    I intersections(std::span<const V> points, int steps, std::span<const V> posed) const;
    void exterior(Bundle &, const Carry &, int id) const;
    int fault(size_t pose, std::span<const V> path, double width) const;
    void verify(const Bundles &still, const std::vector<Bundles> &moving) const;
};
} // namespace hair
