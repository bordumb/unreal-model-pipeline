// Collect the external studio helper's own queue, startup and completion intervals.
#pragma once
#include "capture.hpp"
namespace feedback {
string run_helper(const StageContext &ctx, const Path &folder, int job, int wait_ms, bool fresh,
                  bool &waiting);
} // namespace feedback
