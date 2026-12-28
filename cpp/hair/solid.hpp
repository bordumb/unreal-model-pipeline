// Query an oriented surface for strand clearance, lifting and flow guidance.
#pragma once
#include "core/vector.hpp"
#include <memory>
#include <span>
#include <vector>

namespace hair {
class Solid {
  public:
    using V = geometry::Vec<3>;
    struct Triangle {
        V a, b, c;
        double way;
        bool raised, scalp = false;
    };
    explicit Solid(std::span<const Triangle>);
    V past(V point, V normal, V flow) const;
    V lift(V point) const;
    int first(std::span<const V> line) const;
    bool inside(V p) const;
    bool envelope(std::span<const V> line, double diameter, std::span<V> correction = {}) const;
    static double facing(std::span<const Triangle>);

  private:
    struct Surface;
    std::shared_ptr<const Surface> mesh;
};
} // namespace hair
