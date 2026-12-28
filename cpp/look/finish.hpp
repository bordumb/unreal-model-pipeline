// Run the same material loop against recorded frames or an explicit external capture helper.
#pragma once
#include "scene.hpp"

namespace feedback {
using Treatment = void (*)(Studio &, const Options &);
void finish_material(const StageContext &ctx, Capture &capture, const Path &look, const Path &initial,
                     const Options &options, Treatment treat);
#ifdef LL_EDITOR_CAPTURE
void capture_live(const StageContext &ctx, const string &stage, Treatment treat);
#endif
} // namespace feedback
