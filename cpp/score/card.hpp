// Declare score limits, card comparisons and annotated previews.
#pragma once
#include "measure.hpp"
#include "photos/face.hpp"
#import <CoreText/CoreText.h>
#include <set>
#include <iostream>
#include <cstdio>

namespace score {
using Path = std::filesystem::path;
using std::string;
struct Limit {
    const char *name;
    double value;
    const char *units;
    const char *display;
};
constexpr Limit limits[] = {{"shift", .1, "px", "0.1"},      {"outline", 1, "px", "1.0"},
                            {"softness", .75, "px", "0.75"}, {"colour", 2, "of 255", "2.0"},
                            {"holes", 0, "pixels", "0"},     {"eyes", .15, "share", "0.15"}};
// Preserve the two independently rounded BOX passes used on renders
// captured at a larger resolution than their reference.
void resize(photo::Image &im, Grid g);

void picture(const Path &path, Grid g, const B &photo, const B &render, const B &difference);

struct Card {
    std::map<std::pair<string, string>, double> values;
    int failed = 0;
    double total = 0;
    explicit Card(NSDictionary *doc);
};

void compare(const StageContext &ctx, const std::vector<Path> &paths);

} // namespace score
