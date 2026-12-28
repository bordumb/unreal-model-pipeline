// Native controls for the experimental photographed hairline.
#pragma once
#include "hair/ground.hpp"
namespace photo {
struct Split {
    cv::Mat strands, paint; // CV_64F, in the same pixel coordinates as view.cover
    cv::Mat openings; // CV_64F, measured optical transmission inside dense hair
    cv::Mat cover;          // CV_32F, before separating the surviving strands
};
double nape_transmission(cv::Vec3d p, cv::Vec3d ink, cv::Vec3d bare, cv::Vec3d back, double noise);
cv::Mat transmission(const hair::Photo &, const hair::Knot &, cv::Mat &loose);
Split split(const StageContext &ctx, const hair::Photo &view, hair::V tone);
Split split(const StageContext &ctx, const cv::Mat &colour, const cv::Mat &bare, const cv::Mat &cover,
            const cv::Mat &clear, double near, hair::V tone);
} // namespace photo
