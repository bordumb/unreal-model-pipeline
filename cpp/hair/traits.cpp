#include "traits.hpp"
#include "core/images.hpp"
#include <cmath>
#include <limits>

namespace hair {
namespace {
void keys(NSDictionary *d, NSArray *allowed) {
    require(!d || [d isKindOfClass:NSDictionary.class], "expected a hair trait object");
    for (NSString *name in d)
        require([allowed containsObject:name], "unknown hair trait");
}
double number(id v, double lo, double hi) {
    require([v isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID(),
            "expected a numeric hair trait");
    double x = [v doubleValue];
    require(std::isfinite(x) && lo <= x && x <= hi, "hair trait outside supported range");
    return x;
}
FibreTraits parse(NSDictionary *d) {
    FibreTraits t;
    keys(d, @[@"pattern", @"thickness", @"diameter_um", @"curl_class", @"ellipticity",
              @"graying", @"representation", @"crop_mm", @"adaptive_length"]);
    if (!d.count)
        return t;
    t.enabled = true;
    if (id adaptive = d[@"adaptive_length"]) {
        require([adaptive isKindOfClass:NSNumber.class] &&
                    CFGetTypeID((__bridge CFTypeRef)adaptive) == CFBooleanGetTypeID(),
                "adaptive_length expects true or false");
        t.adaptive_length = [adaptive boolValue];
    }
    require(!d[@"representation"] || [d[@"representation"] isEqual:@"strands"], "unsupported hair representation");
    NSString *kind = d[@"pattern"] ?: @"wavy";
    NSString *size = d[@"thickness"] ?: @"medium";
    require([@[@"straight", @"wavy", @"curly", @"coily"] containsObject:kind] &&
            [@[@"fine", @"medium", @"coarse"] containsObject:size], "invalid fibre type");
    t.pattern = kind.UTF8String;
    t.thickness = size.UTF8String;
    if (id curl = d[@"curl_class"]) {
        double x = number(curl, 1, 8);
        require(x == std::floor(x), "curl_class must be an integer");
        t.curl_class = int(x);
    }
    if (id crop = d[@"crop_mm"])
        t.crop_mm = number(crop, .4, 3.);
    if (id diameter = d[@"diameter_um"])
        t.diameter_um = number(diameter, std::numeric_limits<double>::min(), INFINITY);
    if (id e = d[@"ellipticity"])
        t.ellipticity = number(e, 1, 2.2);
    NSDictionary *gray = d[@"graying"];
    keys(gray, @[@"ratio", @"white_roughness", @"distribution"]);
    NSString *pattern = gray[@"distribution"] ?: @"none";
    require([@[@"none", @"temples", @"salt_and_pepper", @"uniform"] containsObject:pattern],
            "invalid silver distribution");
    t.gray_distribution = pattern.UTF8String;
    if (id ratio = gray[@"ratio"])
        t.gray_ratio = number(ratio, 0, 1);
    if (id roughness = gray[@"white_roughness"])
        t.white_roughness = number(roughness, 0, 1);
    require(!t.gray_ratio || t.gray_distribution != "none", "positive graying requires a distribution");
    return t;
}
} // namespace

GroomTraits::GroomTraits(const std::filesystem::path &home) {
    auto file = home / "recipe.json";
    if (!std::filesystem::exists(file))
        return;
    auto recipe = skin::json(file);
    hair = parse(recipe[@"hair_traits"]);
    beard = parse(recipe[@"beard_traits"]);
    require(!beard.crop_mm, "crop_mm applies to scalp hair");
}
} // namespace hair
