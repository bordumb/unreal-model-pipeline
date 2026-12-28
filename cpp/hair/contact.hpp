// Compute the exact closest segment and triangle pair for a tapered strand envelope.
#pragma once
#include "hair/solid.hpp"

namespace hair::contact {
using V = Solid::V;
struct Face {
    V a, b, c, n, out;
    bool raised, scalp = false;
};
struct Push {
    double depth = 0;
    V direction{};
};
V nearest(V p, const Face &face);
bool touches(const Face &face, V a, V b, double radius, bool exits, Push &first, Push &second);
} // namespace hair::contact
