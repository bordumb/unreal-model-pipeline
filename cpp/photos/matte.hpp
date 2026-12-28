// Share continuous hair coverage and estimated bare skin between grooming and texturing.
#pragma once

#include "app/stage.h"
#import <Foundation/Foundation.h>
#include <span>

namespace photo {
struct Matte {
    std::vector<float> cover, bare;
};

// Linear RGB in row-major order, interleaved. Area labels are wall, skin, hair, eye (0..3).
Matte matte(const StageContext &ctx, std::span<const double> linear_rgb, std::span<const unsigned char> area,
            int w, int h, double near, NSDictionary *places = nil, bool protect_eyes = false);
void add_silver_cover(const StageContext &ctx, std::span<const double> linear_rgb,
                      std::span<const unsigned char> area, int w, int h, double near, NSDictionary *places,
                      std::span<float> cover);
std::vector<unsigned char> clean(std::span<const unsigned char> area, std::span<const float> cover, int w,
                                 int h, double near);
} // namespace photo
