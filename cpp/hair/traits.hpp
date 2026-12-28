#pragma once
#include <string>
#include <filesystem>

namespace hair {
struct FibreTraits {
    std::string pattern = "wavy", thickness = "medium", gray_distribution = "none";
    int curl_class = 0;
    double crop_mm = 0, diameter_um = 0, gray_ratio = 0, white_roughness = .58, ellipticity = 1;
    bool enabled = false, adaptive_length = false;
    double drift() const {
        double spread = thickness == "fine" ? 1.2 : thickness == "coarse" ? .8 : 1;
        return spread * (pattern == "straight" ? .65 : pattern == "curly" ? 1.15 : pattern == "coily" ? 1.25 : 1);
    }
    double on_head(double scale) const {
        return diameter_um ? diameter_um / (10000 * scale) :
               (thickness == "fine" ? .0065 : thickness == "coarse" ? .010 : .009);
    }
};
struct GroomTraits {
    FibreTraits hair, beard;
    explicit GroomTraits(const std::filesystem::path &home);
};
} // namespace hair
