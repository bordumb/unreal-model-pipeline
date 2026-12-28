#pragma once
#include "ground.hpp"
namespace hair {
NSDictionary *grain_map(const Photo &, const Stand &, const Bundles &, const Bundles &, const Path &,
                        const cv::Mat &);
}
