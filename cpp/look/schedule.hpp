// Count requested capture operations and detect changed view settings.
#pragma once
#import <Foundation/Foundation.h>
#include "core/core.h"
#include <vector>

namespace feedback {
// Source model for unreal/studio.py. These are requests that the current
// script would make, never GPU frame counts or measurements of editor work.
struct Schedule {
    int64_t ticks = 0, calls = 0, views = 0;
    NSDictionary *previousViews = nil, *previousJob = nil;
    NSDictionary *settings() const;
    static NSArray *changed(NSDictionary *current, NSDictionary *previous, NSArray *keys);
    NSDictionary *add(NSDictionary *job, NSArray<NSString *> *order);
};
} // namespace feedback
