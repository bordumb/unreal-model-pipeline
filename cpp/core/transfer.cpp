// Decode sRGB channels for texture processing, feedback and scoring.
#include "transfer.hpp"
#include <array>
#include <cmath>

namespace srgb {
template <class T> T decode(T v) {
    return v <= T(.04045) ? v / T(12.92) : std::pow((v + T(.055)) / T(1.055), T(2.4));
}

template double decode(double);
template float decode(float);

const std::array<double, 256> &table() {
    static const auto lut = []() {
        std::array<double, 256> table{};
        for (int i = 0; i < 256; i++)
            table[i] = decode(i / 255.);
        return table;
    }();
    return lut;
}

double linear(unsigned char c) { return table()[c]; }
} // namespace srgb
