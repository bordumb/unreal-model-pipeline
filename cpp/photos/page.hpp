// Save the completed per-view photo measurements.
#pragma once
#include "marks.hpp"

namespace reader {
// Install the two images before publishing the JSON that references them.
// Keep old files alongside this transaction until every rename succeeds.
void publish(const StageContext &ctx, const vector<Photo> &views, NSData *previous);
} // namespace reader
