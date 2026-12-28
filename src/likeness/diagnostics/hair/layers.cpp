// Draw grooming evidence at camera resolution, never onto the material.
#include "hair/layers.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace hair {
void layer_report(const Photo &v, const Layers &field, const cv::Mat &gaps, const Path &folder) {
    std::filesystem::create_directories(folder);
    cv::Mat source(v.h, v.w, CV_8UC3);
    auto encode = [](double x) {
        double s = x < .0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - .055;
        return cv::saturate_cast<uchar>(255 * s);
    };
    for (int i = 0; i < v.w * v.h; ++i) {
        auto p = v.colour.ptr<V>()[i];
        source.ptr<cv::Vec3b>()[i] = {encode(p[2]), encode(p[1]), encode(p[0])};
    }
    auto region = cv::boundingRect(v.hair);
    if (region.empty())
        region = cv::Rect(0, 0, v.w, v.h);
    region = (region + cv::Size(24, 24) - cv::Point(12, 12)) & cv::Rect(0, 0, v.w, v.h);
    auto evidence = source.clone(), groups = source.clone();
    for (const auto &s : field.minor)
        cv::polylines(evidence, s.path, false, {246, 221, 84}, 1, cv::LINE_AA);
    for (const auto &s : field.major)
        cv::polylines(evidence, s.path, false, {255, 101, 36}, 3, cv::LINE_AA);
    for (int y = 0; y < v.h; ++y)
        for (int x = 0; x < v.w; ++x) {
            int id = field.id.at<int>(y, x);
            if (!id)
                continue;
            auto &p = groups.at<cv::Vec3b>(y, x);
            uint32_t hash = uint32_t(id) * 2654435761u;
            for (int c = 0; c < 3; ++c)
                p[c] = uchar(.45 * p[c] + .55 * (60 + ((hash >> (8 * c)) & 175)));
        }
    groups.setTo(cv::Scalar(45, 154, 255), gaps > .02);
    int w = region.width, h = region.height;
    cv::Mat sheet(h + 62, 3 * w + 32, CV_8UC3, cv::Scalar(28, 24, 22));
    auto panel = [&](int i, const cv::Mat &im, const std::string &title) {
        int x = 8 + i * (w + 8);
        im(region).copyTo(sheet(cv::Rect(x, 32, w, h)));
        cv::putText(sheet, title, {x, 22}, cv::FONT_HERSHEY_SIMPLEX, .5, {240, 240, 240}, 1, cv::LINE_AA);
    };
    panel(0, source, v.name + "  /  Reference");
    panel(1, evidence, "Broad seams and fine seams");
    panel(2, groups, "Inferred lock sections and gaps");
    cv::putText(sheet,
                "Blue   broad boundaries       Cyan   smaller divisions       "
                "Orange   visible skin estimate",
                {8, h + 52}, cv::FONT_HERSHEY_SIMPLEX, .46, {220, 225, 220}, 1, cv::LINE_AA);
    auto file = folder / (v.name + "-layers");
    require(cv::imwrite(file.string() + ".png", sheet), "cannot save layers report");
    cv::FileStorage data(file.string() + ".json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    require(data.isOpened(), "cannot save layers measurements");
    data << "pixels_per_cm" << v.near << "guided_pixels" << cv::countNonZero(field.id) << "skin_pixels"
         << cv::countNonZero(gaps > .02);
    for (auto list : {&field.major, &field.minor}) {
        data << (list == &field.major ? "major" : "minor") << "[";
        for (const auto &s : *list)
            data << "{"
                 << "contrast" << s.contrast << "length_cm" << cv::arcLength(s.path, false) / v.near << "path"
                 << s.path << "}";
        data << "]";
    }
}
} // namespace hair
