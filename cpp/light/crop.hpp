#pragma once
#include "light/layout.hpp"

namespace skin {
// Recover exposed scalp under closely cut hair and feather around the ear.
void expose_cropped_scalp(const StageContext &, NSDictionary *, const Camera &, Photograph &);
} // namespace skin

namespace skin {
int retain_cropped_skin(const StageContext &, const Mesh &, const Layout &, const Stand &,
                        const Bytes &source, Bytes &target, const Path &mask = {});
}
