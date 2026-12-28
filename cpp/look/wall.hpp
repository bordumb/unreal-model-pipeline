// Cache background images using validated input digests.
#pragma once
#include "feedback.hpp"
#include <CommonCrypto/CommonDigest.h>

namespace feedback {
// Content identity includes the decoded camera buffers, dimensions, algorithm
// revision and backend. A damaged cache entry is a miss, never a replacement
// for validating both current inputs.
std::string digest(const void *data, size_t length);
void wall_image(Engine &engine, const Path &wall, const B &photo, const B &area, int w, int h);
} // namespace feedback
