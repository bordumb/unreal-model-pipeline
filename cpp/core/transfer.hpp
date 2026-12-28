// Decode sRGB channels for texture processing, feedback and scoring.
#pragma once
#include <array>

namespace srgb {
template <class T> T decode(T v);

const std::array<double, 256> &table();

double linear(unsigned char c);
} // namespace srgb
