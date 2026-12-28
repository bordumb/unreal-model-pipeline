// Matched-view facial residuals. Uses the shared posed surface atlas
// projection.
#include <opencv2/opencv.hpp>
#include "core/core.h"
#include "core/images.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>

namespace fs = std::filesystem;
using V = cv::Vec3d;

template <class T> std::vector<T> read(const fs::path &file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size < 0 || size % sizeof(T))
        throw std::runtime_error(file.string());
    std::vector<T> data(size / sizeof(T));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(data.data()), size))
        throw std::runtime_error(file.string());
    return data;
}

V vec(cv::FileNode node) {
    V output;
    for (int i = 0; i < 3; ++i)
        output[i] = double(node[i]);
    return output;
}

struct Camera {
    cv::Size size;
    double zoom;
    cv::Point2d center;
    V at, right, down, forward;

    explicit Camera(cv::FileNode data)
        : size(int(data["size"][0]), int(data["size"][1])), zoom(double(data["zoom"])),
          center(double(data["mid"][0]), double(data["mid"][1])), at(vec(data["at"])) {
        constexpr double degree = CV_PI / 180;
        double yaw = double(data["yaw"]) * degree, pitch = double(data["pitch"]) * degree;
        double roll = double(data["roll"]) * degree;
        forward = V(-std::sin(yaw) * std::cos(pitch), -std::cos(yaw) * std::cos(pitch), std::sin(pitch));
        V across(std::cos(yaw), -std::sin(yaw), 0), vertical = forward.cross(across);
        if (vertical[2] > 0)
            vertical *= -1;
        right = std::cos(roll) * across + std::sin(roll) * vertical;
        down = -std::sin(roll) * across + std::cos(roll) * vertical;
    }

    V project(V point) const {
        V relative = point - at;
        double depth = relative.dot(forward);
        return V(center.x + zoom * relative.dot(right) / depth, center.y + zoom * relative.dot(down) / depth,
                 depth);
    }
};

struct Vertex {
    V xyz, normal;
    cv::Point2d uv;
};
using Triangle = std::array<Vertex, 3>;

struct Person {
    std::vector<Triangle> faces;
    Person(const fs::path &home, const fs::path &models, const std::string &view) {
        const auto indices = read<std::int32_t>(models / "head_faces.bin");
        const auto kinds = read<std::int32_t>(models / "head_kinds.bin");
        const auto uv = read<float>(models / "head_uv.bin");
        const auto points = read<float>(home / "shape" / ("posed_" + view + "_head.bin"));
        const auto normals = read<float>(home / "shape" / ("posed_" + view + "_head_normals.bin"));
        cv::FileStorage stand((home / "shape/stands.json").string(),
                              cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
        const auto begin = vec(stand["start"]), end = vec(stand["end"]);
        const double scale = double(stand["scale"]);
        auto a = vec(stand["turn"][0]), b = vec(stand["turn"][1]), c = vec(stand["turn"][2]);
        const cv::Matx33d rotation(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
        for (size_t f = 0; f < kinds.size(); ++f) {
            if (kinds[f] != 0)
                continue;
            Triangle triangle;
            for (int j = 0; j < 3; ++j) {
                size_t i = 3 * indices[3 * f + j];
                V p(points.at(i), points.at(i + 1), points.at(i + 2));
                V n(normals.at(i), normals.at(i + 1), normals.at(i + 2));
                triangle[j] = {rotation * (p - end) / scale + begin, rotation * n,
                               cv::Point2d(uv.at(6 * f + 2 * j), uv.at(6 * f + 2 * j + 1))};
            }
            faces.push_back(triangle);
        }
    }
};

struct SurfaceRaster {
    cv::Size size;
    std::vector<int64_t> face;
    std::vector<double> weights, depth;
    SurfaceRaster(const Person &person, cv::Size size, const Camera *camera)
        : size(size), face(size.area()), weights(3 * size.area()), depth(size.area()) {
        std::vector<double> xy, z;
        std::vector<int32_t> order(person.faces.size());
        std::iota(order.begin(), order.end(), 0);
        for (const auto &f : person.faces)
            for (const auto &v : f) {
                V p = camera ? camera->project(v.xyz)
                             : V(v.uv.x * size.width - .5, v.uv.y * size.height - .5, 2.);
                xy.insert(xy.end(), {p[0], p[1]});
                z.push_back(p[2]);
            }
        Timing time{};
        if (ll_raster(0, "", order.size(), size.width, size.height, 0, xy.data(), z.data(), order.data(),
                      face.data(), weights.data(), depth.data(), &time))
            throw std::runtime_error(ll_error());
    }

    template <class F> auto sample(int i, const Person &person, F attribute) const {
        const auto &f = person.faces.at(face[i]);
        return attribute(f[0]) * weights[3 * i] + attribute(f[1]) * weights[3 * i + 1] +
               attribute(f[2]) * weights[3 * i + 2];
    }
};

using Marks = std::vector<cv::Point2d>;
std::array<Marks, 4> landmarks(fs::path path) {
    std::ifstream files(path);
    std::array<Marks, 4> views;
    for (auto &v : views) {
        std::string line;
        std::getline(files, line);
        cv::FileStorage s("{\"points\":" + line + "}",
                          cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
        for (auto p : s["points"])
            v.emplace_back(double(p[0]), double(p[1]));
        if (v.size() != 106)
            throw std::runtime_error("expected 106 landmarks per view");
    }
    return views;
}
double ramp(double v, double a, double b) {
    double x = std::clamp((v - a) / (b - a), 0., 1.);
    return x * x * (3 - 2 * x);
}
cv::Point2d mean(const Marks &m, int first, int count) {
    return std::accumulate(m.begin() + first, m.begin() + first + count, cv::Point2d{}) / count;
}
// Recover low-frequency silhouette displacement on a short crop. Ignore
// isolated hairs and rows without a reliable neutral background on both sides.
cv::Mat edge_delta(cv::Mat photo, cv::Mat studio, double px) {
    cv::Mat displacement = cv::Mat::zeros(photo.rows, 1, CV_64F);
    auto edge = [](const cv::Mat &im, int y) {
        auto row = im.ptr<cv::Vec3b>(y);
        const cv::Vec3d wall = row[0];
        int run = 0;
        for (int x = 1; x < im.cols * .78; ++x) {
            run = cv::norm(cv::Vec3d(row[x]) - wall) > 22 ? run + 1 : 0;
            if (run == 5)
                return x - 4;
        }
        return -1;
    };
    for (int y = 0; y < photo.rows; ++y) {
        int a = edge(photo, y), b = edge(studio, y);
        if (a > 0 && b > 0 && std::abs(a-b) < .85 * px)
            displacement.at<double>(y) = std::clamp((a-b)/px, -.38, .38);
    }
    cv::GaussianBlur(displacement, displacement, {}, .38 * px);
    return displacement;
}
void fit(const fs::path &base, const fs::path &output, const std::array<Marks, 4> &m, double gain,
         std::optional<cv::Point2d> ear_shift = std::nullopt, cv::Mat photo = {}, cv::Mat studio = {},
         bool sockets_only = false, bool orbital = false) {
    cv::FileStorage cameras((base / "shape/cameras.json").string(),
                            cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    Camera front(cameras["front"]), side(cameras["side"]);
    if (std::abs(side.right[1]) < .85)
        throw std::runtime_error("profile required");
    const int visible = side.at[0] > 0 ? 87 : 33;
    const auto eye = mean(m[1], visible, 10), other = mean(m[1], 120 - visible, 10);
    const auto lip = m[1][60], chin = m[1][0];
    double ipd = cv::norm(eye - other), scale = front.zoom / cv::norm(front.at - V(0, 10, 175));
    double sideScale = side.zoom / cv::norm(side.at - V(3, 10, 175));
    cv::Mat top, outline;
    if (!photo.empty() || !studio.empty()) {
        if (photo.size() != side.size || studio.size() != side.size)
            throw std::runtime_error("matched lateral grids required");
        cv::FileStorage recipe((base / "recipe.json").string(), cv::FileStorage::READ);
        double crop = recipe["hair_traits"]["crop_mm"];
        if (!(crop >= .4 && crop <= 3.))
            throw std::runtime_error("requires cropped scalp");
        top = edge_delta(photo.t(), studio.t(), sideScale);
        if (side.right[1] > 0) {
            cv::flip(photo, photo, 1);
            cv::flip(studio, studio, 1);
        }
        outline = edge_delta(photo, studio, sideScale);
        std::cout << "maximum crown and facial corrections (cm) " << cv::norm(top, cv::NORM_INF)
                  << " " << cv::norm(outline, cv::NORM_INF) << "\n";
    }
    auto dx = [&](int i, int n) { return mean(m[2], i, n).x - mean(m[3], i, n).x; };
    if (ipd < 4 * scale || ipd > 9 * scale || chin.y <= lip.y)
        throw std::runtime_error("invalid measured features");
    // Resolve profile displacement relative to the nose and lips. Never move
    // an eye independently of its socket, cornea, eyelid or lash roots.
    double bias = (dx(52, 20) + dx(72, 15)) * .5;
    double setback = std::clamp((dx(visible, 10) - bias) / (sideScale * side.right[1]), -.32, .32) * gain;
    double drop = std::clamp((m[0][0].y - chin.y) / scale, -.18, .18) * gain;
    double spread = 0;
    for (int j = 3; j <= 7; j++)
        spread += (m[0][j + 16].x - m[0][j].x - m[1][j + 16].x + m[1][j].x) / 10.;
    spread = std::clamp(spread / scale, -.18, .18) * gain;
    if (sockets_only) {
        drop = spread = 0.;
        // Establish direction from the matched lid arc. A foreshortened
        // far eye must not take part in the depth estimate.
        if (std::abs(m[2][visible+6].x - m[2][visible+2].x) < .6*sideScale)
            throw std::runtime_error("insufficient profile eye width");
    }
    // A single socket translation cannot reduce a brow-to-lid spacing
    // error. Share vertical movement between the two cameras and reserve
    // the lateral view for depth. Reject the occluded far eye.
    const auto residual = [&](int start, int n) {
        return mean(m[2], start, n) - mean(m[3], start, n);
    };
    const auto vertical = [&](int start, int n) {
        double frontError = (mean(m[0], start, n).y - mean(m[1], start, n).y) / scale;
        return std::clamp(.5 * (frontError + residual(start,n).y / sideScale), -.10, .10);
    };
    const double lidDrop = vertical(visible, 10), archDrop = vertical(visible+10, 9);
    if (orbital) {
        setback = std::clamp((residual(visible,10).x - bias) / (sideScale * side.right[1]), -.10, .10) * gain;
        std::cout << "eye and brow drop (cm) " << lidDrop * gain << ' ' << archDrop * gain << '\n';
    }
    auto bytes = read<unsigned char>(base / "shape/head.npy");
    if (bytes.size() < 128 || std::string((char *)&bytes[8], 118).find("<f8") == std::string::npos)
        throw std::runtime_error("expected little-endian float64 array");
    size_t offset = 10 + bytes[8] + 256 * bytes[9];
    if (offset >= bytes.size() || (bytes.size() - offset) % 24)
        throw std::runtime_error("invalid npy shape");
    double profile_drop =
        ear_shift
            ? std::clamp(((m[2][0].y - m[3][0].y) - (m[2][86].y - m[3][86].y)) / sideScale, -.52, .52) * gain
            : 0.;
    double mouth_drop =
        ear_shift
            ? std::clamp(((m[2][60].y - m[3][60].y) - (m[2][86].y - m[3][86].y)) / sideScale, -.28, .28) *
                  gain
            : 0.;
    for (size_t i = offset; i < bytes.size(); i += 24) {
        V p;
        std::memcpy(p.val, bytes.data() + i, 24);
        auto q = front.project(p);
        auto orbit = [&](cv::Point2d e) {
            return 1 - ramp(std::hypot(q[0] - e.x, 1.25 * (q[1] - e.y)) / ipd, .235, .52);
        };
        double face = ramp(p[1], 3., 7.);
        double lower =
            ramp(q[1], lip.y - .20 * ipd, lip.y + .44 * ipd) * (1 - ramp(q[1], chin.y, chin.y + .26 * ipd));
        double x = (q[0] - lip.x) / ipd;
        if (!top.empty()) {
            auto s = side.project(p);
            double midline = 1 - ramp(std::abs(p[0]), 1.2, 5.);
            double above = (eye.y - q[1]) / scale;
            if (s[0] >= 0 && s[0] < top.rows)
                p[2] -= gain * midline * ramp(above, 4., 7.) * top.at<double>(int(s[0]));
            if (s[1] >= 0 && s[1] < outline.rows)
                p[1] += gain * midline * face * ramp(above, -4.6, -3.6) * (1 - ramp(above, 5., 7.))
                      * outline.at<double>(int(s[1])) / side.right[1];
        }
        double shift = face * setback * std::max(orbit(eye), orbit(other));
        if (sockets_only) {
            // Hold the nose bridge and the top of the arch fixed. Move
            // the ball and eyelids together through the centre of the orbit.
            shift *= ramp(std::abs(x), .06, .235) *
                     (1.-ramp(std::abs(q[1]-.5*(eye.y+other.y))/ipd,.185,.365));
        }
        if (orbital) {
            const auto center = std::abs(q[0]-eye.x) < std::abs(q[0]-other.x) ? eye : other;
            const double above = (center.y-q[1])/ipd;
            const double arch = ramp(above, .085, .225);
            const double zone = face * std::max(orbit(eye), orbit(other)) * ramp(std::abs(x), .07, .235)
                                * (1.-ramp(std::abs(above), .25, .42));
            p[2] -= gain * zone * std::lerp(lidDrop, archDrop, arch);
            shift *= 1.-.6*arch;
        }
        p[1] += shift;
        p[2] -= face * lower * drop * (1 - ramp(std::abs(x), .38, .93));
        if (ear_shift) {
            double ear = ramp(std::abs(p[0]), 6.6, 7.9) * (1 - ramp(std::abs(p[1] + .45), 2.3, 4.7)) *
                         (1 - ramp(std::abs(p[2] - 176.7), 4.1, 6.4));
            p[1] += ear * ear_shift->x / (sideScale * side.right[1]) * gain;
            p[2] -= ear * ear_shift->y / sideScale * gain;
            double frontLock = .39 + .43 * ramp(std::abs(x), .28, .99);
            double jaw = ramp(q[1], lip.y + .18 * ipd, chin.y - .12 * ipd) *
                         (1 - ramp(q[1], chin.y + .06 * ipd, chin.y + .29 * ipd));
            double mouth =
                (1 - ramp(std::abs(q[1] - lip.y) / ipd, .055, .22)) * (1 - ramp(std::abs(x), .38, .76));
            p[2] -= frontLock * (profile_drop * jaw + mouth_drop * mouth) * ramp(p[1], .4, 5.) *
                    (1 - ramp(std::abs(x), .86, 1.30));
        }
        p[0] += lower * spread * std::tanh(3 * x) * ramp(p[1], -.5, 4.);
        std::memcpy(bytes.data() + i, p.val, 24);
    }
    std::cout << "socket depth " << setback << " cm, chin drop " << drop << " cm, jaw half width " << spread
              << " cm\n";
    if (ear_shift)
        std::cout << "profile chin delta " << profile_drop << " cm, mouth " << mouth_drop << " cm, ear x/y "
                  << ear_shift->x << ' ' << ear_shift->y << " px\n";
    std::ofstream out(output / "head.npy", std::ios::binary);
    if (!out.write((char *)bytes.data(), bytes.size()))
        throw std::runtime_error("write failed");
}
// Reuse the fitted body's stand and neck join. The solver changes only the
// canonical head. Apply its delta to the existing calibrated template.
void wear_delta(const fs::path &base, const fs::path &solved, const fs::path &out, bool invert) {
    auto npy = read<unsigned char>(base / (invert ? "worn.npy" : "head.npy"));
    if (npy.size() < 128 || std::string((char *)&npy[8], 118).find("<f8") == std::string::npos)
        throw std::runtime_error("expected float64 NPY");
    size_t offset = 10 + npy[8] + 256 * npy[9];
    if (offset >= npy.size() || (npy.size() - offset) % 24)
        throw std::runtime_error("invalid shared head layout");
    cv::FileStorage stand((base / "stands.json").string(),
                          cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    V start = vec(stand["start"]), end = vec(stand["end"]);
    auto a = vec(stand["turn"][0]), b = vec(stand["turn"][1]), c = vec(stand["turn"][2]);
    cv::Matx33d turn(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    double scale = double(stand["scale"]);
    if (!(scale > 0.))
        throw std::runtime_error("invalid stand scale");
    if (invert) {
        auto worn = read<float>(solved);
        if (worn.size() * 8 != npy.size() - offset)
            throw std::runtime_error("inconsistent worn head");
        for (size_t i = 0; i < worn.size(); i += 3) {
            V p = turn * (V(worn[i], worn[i + 1], worn[i + 2]) - end) / scale + start;
            std::memcpy(npy.data() + offset + 8 * i, p.val, 24);
        }
        std::ofstream stream(out, std::ios::binary);
        if (!stream.write((char *)npy.data(), npy.size()))
            throw std::runtime_error("cannot write worn head");
        return;
    }
    auto wanted = read<float>(base / "wanted.bin");
    auto next = read<unsigned char>(solved);
    if (wanted.size() * 8 != npy.size() - offset || next.size() != npy.size() ||
        std::memcmp(next.data(), npy.data(), offset))
        throw std::runtime_error("inconsistent wanted head");
    for (size_t i = 0; i < wanted.size(); i += 3) {
        V before, after;
        std::memcpy(before.val, npy.data() + offset + 8 * i, 24);
        std::memcpy(after.val, next.data() + offset + 8 * i, 24);
        auto d = turn.t() * (after - before) * scale;
        for (int j = 0; j < 3; j++)
            wanted[i + j] += float(d[j]);
    }
    std::ofstream stream(out, std::ios::binary);
    if (!stream.write((char *)wanted.data(), wanted.size() * sizeof(float)))
        throw std::runtime_error("cannot write wanted head");
}

cv::Point2d ear_registration(const fs::path &home, const fs::path &photo, const fs::path &capture) {
    // The tracked ear gives a search window. Compare the fine luminance of
    // the living fold inside that window, so an area of flat skin or the
    // extra painted rim cannot determine the displacement.
    auto text = read<char>(home / "measured.json");
    std::string json(text.begin(), text.end());
    for (size_t i = 0; (i = json.find("\\/", i)) != std::string::npos;)
        json.erase(i, 1);
    cv::FileStorage measures(json,
                             cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    auto a = cv::imread((photo / "images/profile/original.png").string(), cv::IMREAD_GRAYSCALE);
    auto b = cv::imread((capture / "images/profile/studio.png").string(), cv::IMREAD_GRAYSCALE);
    if (a.empty() || a.size() != b.size())
        throw std::runtime_error("profile images must share a grid");
    cv::FileStorage camera((home / "shape/cameras.json").string(),
                           cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    Camera cam(camera["side"]);
    auto ear = measures["side"]["places"][cam.at[0] > 0 ? "ear_l" : "ear_r"]["at"];
    std::vector<cv::Point2f> points;
    for (auto point : ear)
        points.emplace_back(double(point[0]), double(point[1]));
    if (points.size() < 12)
        return {};
    auto rect = cv::boundingRect(points);
    cv::Rect core(rect.x - rect.width / 9, rect.y + rect.height / 5, rect.width * 5 / 6, rect.height * 3 / 5);
    double px = cam.zoom / cv::norm(cam.at - V(3, 10, 175));
    auto margin = cvRound(.92 * px);
    auto region = (core + cv::Size(2 * margin, 2 * margin) - cv::Point(margin, margin)) &
                  cv::Rect(0, 0, a.cols, a.rows);
    if ((region & core) != core || region.width <= core.width || region.height <= core.height)
        return {};
    auto features = [&](cv::Mat im) {
        cv::Mat f, slow;
        im.convertTo(f, CV_32F);
        cv::GaussianBlur(f, slow, {}, .17 * px);
        return cv::Mat(f - slow);
    };
    cv::Mat score;
    cv::matchTemplate(features(a)(region), features(b)(core), score, cv::TM_CCOEFF_NORMED);
    cv::Point match;
    double confidence;
    cv::minMaxLoc(score, nullptr, &confidence, nullptr, &match);
    auto shift = match + region.tl() - core.tl();
    std::cout << "Ear image match " << confidence << ", displacement " << shift.x << ' ' << shift.y
              << " px\n";
    if (confidence < .36 || abs(shift.x) >= margin || abs(shift.y) >= margin)
        return {};
    return {std::clamp(double(shift.x), -.58 * px, .58 * px),
            std::clamp(double(shift.y), -.32 * px, .32 * px)};
}

// Estimate a *single* shared material update. Never paste a view onto
// occluded texels. Limit low frequencies so the studio lights stay dynamic.
cv::FileStorage measured_photos(const fs::path &home) {
    auto text = read<char>(home / "measured.json");
    std::string json(text.begin(), text.end());
    for (size_t i = 0; (i = json.find("\\/", i)) != std::string::npos;)
        json.erase(i, 1);
    return cv::FileStorage(json,
                           cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
}

cv::Mat eyelid_window(const cv::FileNode &measured, const std::string &view, cv::Mat &opening, double orbit_px = 0) {
    auto marks = measured["places"]["marks"]["at"];
    if (marks.size() != 106)
        throw std::runtime_error("need the " + view + " eyelid landmarks");
    cv::Mat mask = cv::Mat::zeros(opening.size(), CV_32F);
    for (int first : {33, 87}) {
        std::vector<cv::Point2f> points;
        for (int i = first; i < first + 10; ++i)
            points.emplace_back(double(marks[i][0]), double(marks[i][1]));
        auto box = cv::boundingRect(points);
        if (box.width < 18 || box.height < 5)
            continue; // The far eye can be occluded in profile.
        std::vector<cv::Point2f> hull;
        cv::convexHull(points, hull);
        std::vector<cv::Point> polygon(hull.begin(), hull.end());
        cv::fillConvexPoly(opening, polygon, 255);
        if (orbit_px > 0) {
            // A foreshortened lid box can end a full brow height too low.
            // Include the arch on the same side only after validating the lid.
            for (int i = first+10; i < first+19; ++i)
                points.emplace_back(double(marks[i][0]), double(marks[i][1]));
            cv::convexHull(points, hull);
            polygon.assign(hull.begin(), hull.end());
            cv::fillConvexPoly(mask, polygon, 1.);
        }
        auto center = (box.tl() + box.br()) * .5;
        cv::ellipse(mask, center + cv::Point(0, box.height / 7),
                    {int(.88 * box.width), int(1.6 * box.height)}, 0, 0, 360, 1., -1);
    }
    if (cv::countNonZero(mask) == 0)
        throw std::runtime_error("invalid " + view + " eye bounds");
    if (orbit_px > 0) {
        int r = cvRound(.44 * orbit_px);
        cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*r+1,2*r+1}));
    }
    cv::GaussianBlur(mask, mask, {}, 6.);
    return mask;
}

cv::Mat local_skin_tone(const cv::Mat &tone, const cv::Mat &skin, double radius) {
    cv::Mat mask, numerator, denominator;
    skin.convertTo(mask, CV_32F, 1. / 255.);
    cv::GaussianBlur(tone.mul(mask), numerator, {}, radius);
    cv::GaussianBlur(mask, denominator, {}, radius);
    cv::max(denominator, .025, denominator);
    cv::divide(numerator, denominator, numerator);
    return numerator;
}

cv::Mat source_photo(const fs::path &file, cv::Size size) {
    @autoreleasepool {
        auto rgb = skin::image(file, size.width, size.height);
        cv::Mat bgr;
        cv::cvtColor(cv::Mat(size, CV_8UC3, rgb.data()), bgr, cv::COLOR_RGB2BGR);
        return bgr;
    }
}

#include "../ears/helix.inc"
void ear_shape(const fs::path &home, const fs::path &out, bool rim = false) {
    const auto measured = measured_photos(home);
    cv::FileStorage cameras((home / "shape/cameras.json").string(), cv::FileStorage::READ);
    Camera camera(cameras["side"]);
    if (std::abs(camera.right[1]) < .85)
        throw std::runtime_error("ear outline requires a lateral camera");
    const int sign = camera.at[0] > 0 ? 1 : -1;
    auto ear = measured["side"]["places"][sign > 0 ? "ear_l" : "ear_r"];
    auto ids = ear["points"], target = ear["at"], trust = ear["sure"], across = ear["across"];
    if (ids.size() < 24 || target.size() != ids.size() || trust.size() != ids.size() || across.size() != ids.size())
        throw std::runtime_error("insufficient ear contour correspondences");
    const auto posed = read<float>(home / "shape/posed_side_head.bin");
    cv::FileStorage stand((home / "shape/stands.json").string(), cv::FileStorage::READ);
    V begin = vec(stand["start"]), end = vec(stand["end"]);
    V a = vec(stand["turn"][0]), b = vec(stand["turn"][1]), c = vec(stand["turn"][2]);
    cv::Matx33d rotation(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    const double scale = double(stand["scale"]);
    struct Match {
        cv::Point2d model, photo, normal;
        double weight;
        int vertex;
    };
    std::vector<Match> matches;
    cv::Point2d centre;
    double total = 0, depth = 0;
    for (int i = 0; i < int(ids.size()); ++i) {
        const int vertex = int(ids[i]);
        const size_t index = 3 * size_t(vertex);
        const V local = rotation * (V(posed.at(index), posed.at(index + 1), posed.at(index + 2)) - end) / scale + begin;
        const V projected = camera.project(local);
        const cv::Point2d to{double(target[i][0]), double(target[i][1])};
        cv::Point2d normal{double(across[i][0]), double(across[i][1])};
        const double weight = double(trust[i]), length = cv::norm(normal);
        if (weight < .25 || projected[2] <= 1. || length < .5 || cv::norm(to - cv::Point2d(projected[0], projected[1])) > 48.)
            continue;
        cv::Point2d from(projected[0], projected[1]);
        matches.push_back({from, to, normal * (1 / length), weight, vertex});
        centre += from * weight;
        depth += projected[2] * weight;
        total += weight;
    }
    if (matches.size() < 24)
        throw std::runtime_error("ear contour fit has too few confident points");
    centre *= 1 / total;
    const double px = camera.zoom * total / depth;
    cv::Vec4d fit{};
    for (int pass = 0; pass < 6; ++pass) {
        cv::Matx44d system = cv::Matx44d::eye() * .2;
        cv::Vec4d rhs{};
        for (const auto &m : matches) {
            auto q = (m.model - centre) * (1 / px);
            const cv::Vec4d row(m.normal.x, m.normal.y, m.normal.x * q.x, m.normal.y * q.y);
            const double distance = (m.photo - m.model).dot(m.normal);
            const double w = m.weight * std::min(1., .16 * px / std::max(1e-6, std::abs(distance - row.dot(fit))));
            for (int u = 0; u < 4; ++u) {
                rhs[u] += w * row[u] * distance;
                for (int v = 0; v < 4; ++v)
                    system(u, v) += w * row[u] * row[v];
            }
        }
        fit = system.solve(rhs, cv::DECOMP_CHOLESKY);
        for (int i = 0; i < 4; ++i) {
            const double bound = px * (i < 2 ? .45 : .16);
            fit[i] = std::clamp(fit[i], -bound, bound);
        }
    }
    auto move = [&](cv::Point2d point) {
        auto offset = (point - centre) * (1 / px);
        return cv::Point2d(fit[0] + fit[2] * offset.x, fit[1] + fit[3] * offset.y);
    };
    auto original = source_photo(home / std::string(measured["side"]["photo"]), camera.size);
    Helix boundary;
    if (rim) {
      std::vector<cv::Point2f> points;
      for (const auto &m : matches)
        points.emplace_back(m.photo);
      boundary = helix(home, out, camera, original, points, px);
      if (boundary.spread > .22 * px || std::abs(boundary.shift) < .12 * px ||
          -camera.right[1] * boundary.shift <= 0)
        return;
    }
    if (!rim) {
      auto proposed = original.clone();
      auto current = original.clone();
      double before = 0, after = 0;
      for (const auto &m : matches) {
        auto candidate = m.model + move(m.model);
        before += m.weight * std::abs((m.photo - m.model).dot(m.normal));
        after += m.weight * std::abs((m.photo - candidate).dot(m.normal));
        cv::circle(original, m.photo, 1, {231, 218, 39}, -1, cv::LINE_AA);
        cv::circle(current, m.model, 1, {54, 142, 255}, -1, cv::LINE_AA);
        cv::circle(proposed, candidate, 1, {87, 248, 143}, -1, cv::LINE_AA);
      }
      cv::Rect region(cvRound(centre.x - 3.5 * px),
                      cvRound(centre.y - 4.2 * px), cvRound(7 * px),
                      cvRound(8.4 * px));
      region &= cv::Rect(0, 0, camera.size.width, camera.size.height);
      cv::Mat sheet;
      cv::hconcat(std::vector<cv::Mat>{original(region), current(region),
                                       proposed(region)},
                  sheet);
      cv::imwrite((out / "outline.png").string(), sheet);
      std::ofstream report(out / "outline.tsv");
      report << "samples\tbefore_px\tpredicted_px\tx_px\ty_px\twidth_"
                "scale\theight_scale\n"
             << matches.size() << '\t' << before / total << '\t'
             << after / total << '\t' << fit[0] << '\t' << fit[1] << '\t'
             << 1 + fit[2] / px << '\t' << 1 + fit[3] / px << '\n';
      if (after >= .90 * before)
        return;
    }
    auto bytes = read<unsigned char>(home / "shape/head.npy");
    if (bytes.size() < 128 ||
        std::string((char *)&bytes[8], 118).find("<f8") == std::string::npos)
      throw std::runtime_error("expected little-endian float64 array");
    const size_t start = 10 + bytes[8] + 256 * bytes[9];
    if (start >= bytes.size() || (bytes.size() - start) % 24)
      throw std::runtime_error("invalid head array");
    V canonical{};
    for (const auto &m : matches) {
      V point;
      const size_t index = start + 24 * size_t(m.vertex);
      if (index + 24 > bytes.size())
        throw std::runtime_error("ear vertex outside head");
      std::memcpy(point.val, bytes.data() + index, 24);
      canonical += point * m.weight;
    }
    canonical *= 1 / total;
    for (size_t i = start; i < bytes.size(); i += 24) {
      V p;
      std::memcpy(p.val, bytes.data() + i, 24);
      const V local = p - canonical;
      if (rim) {
        // Retain the concha and attachment. Widen the free part of the
        // helix, easing down into the lobe. The scalp behind the ear
        // must remain stationary at the depth discontinuity.
        auto projected =
            centre +
            cv::Point2d(local.dot(camera.right), local.dot(camera.down)) * px;
        double behind = -camera.right[1] * (projected.x - boundary.rear) / px;
        double height = (projected.y - boundary.top) / boundary.height;
        double shell = ramp(sign * local[0], -1.0, -.20);
        double band = ramp(behind, -1.27, .06) * (1. - ramp(behind, .18, 2.1));
        double weight = shell * band * ramp(height, -.17, .10) *
                        (1. - ramp(height, .48, .96));
        p[1] += weight *
                std::clamp(boundary.shift / (px * camera.right[1]), -.95, .95) *
                .92;
        std::memcpy(bytes.data() + i, p.val, 24);
        continue;
      }
      const double blend = ramp(sign * local[0], -1.55, -.57) *
                           (1 - ramp(std::abs(local[1]), 1.65, 2.8)) *
                           (1 - ramp(std::abs(local[2]), 3., 4.6));
      const auto d = move(
          centre +
          cv::Point2d(local.dot(camera.right), local.dot(camera.down)) * px);
      p += (camera.right * d.x + camera.down * d.y) * (blend / px);
      std::memcpy(bytes.data() + i, p.val, 24);
    }
    std::ofstream head(out / "head.npy", std::ios::binary);
    if (!head.write((char *)bytes.data(), bytes.size()))
      throw std::runtime_error("could not write ear fit");
}

cv::Mat behind_ear(const cv::FileNode &measured, const Camera &camera, double scale) {
    cv::Mat support = cv::Mat::zeros(camera.size, CV_32F);
    const double backwards = -camera.right[1];
    if (std::abs(backwards) < .85)
        return support;
    auto places = measured["places"];
    auto ear = places["ear_l"]["at"];
    if (ear.empty())
        ear = places["ear_r"]["at"];
    std::vector<cv::Point2f> points;
    for (auto point : ear)
        points.emplace_back(double(point[0]), double(point[1]));
    if (points.size() < 12)
        return support;
    auto box = cv::boundingRect(points);
    if (box.width < .8 * scale || box.height < 2. * scale)
        return support;
    std::vector<cv::Point2f> hull;
    cv::convexHull(points, hull);
    std::vector<cv::Point> polygon(hull.begin(), hull.end());
    cv::Mat mask = cv::Mat::zeros(camera.size, CV_8U);
    cv::fillConvexPoly(mask, polygon, 255);
    cv::Mat distance;
    cv::distanceTransform(mask == 0, distance, cv::DIST_L2, 5);
    const int posterior = backwards > 0 ? box.x + box.width : box.x;
    for (int i = 0; i < camera.size.area(); ++i) {
        const double behind = std::copysign(1., backwards) * (i % camera.size.width - posterior);
        const double down = i / camera.size.width - box.y;
        support.ptr<float>()[i] =
            ramp(behind, -.16 * scale, .36 * scale) * (1 - ramp(behind, 2.65 * scale, 4.2 * scale)) *
            ramp(down, -.3 * scale, .5 * scale) *
            (1 - ramp(down - box.height, .45 * scale, 1.8 * scale)) *
            ramp(distance.ptr<float>()[i], .14 * scale, .37 * scale);
    }
    return support;
}

cv::Mat skin_detail(const fs::path &out, const std::string &view, const Person &mesh,
                    const SurfaceRaster &screen, const cv::Mat &atlas, const cv::Mat &photo,
                    const cv::Mat &area, const cv::Mat &window, const cv::Mat &from_eye,
                    const cv::Mat &posterior, double scale) {
    cv::Mat uv(screen.size, CV_32FC2, cv::Scalar(-1, -1));
    cv::Mat skin = area == 1;
    for (int i = 0; i < screen.size.area(); ++i) {
        if (screen.face[i] < 0) {
            skin.data[i] = 0;
            continue;
        }
        const auto sample = screen.sample(i, mesh, [](const Vertex &v) { return v.uv; });
        uv.ptr<cv::Vec2f>()[i] = {float(sample.x * atlas.cols - .5), float(sample.y * atlas.rows - .5)};
    }
    cv::Mat projection, refLab, mapLab;
    cv::remap(atlas, projection, uv, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    cv::imwrite((out / (view + "-unlit.png")).string(), projection);
    cv::cvtColor(photo, refLab, cv::COLOR_BGR2Lab);
    cv::cvtColor(projection, mapLab, cv::COLOR_BGR2Lab);
    cv::Mat refTone, mapTone;
    cv::extractChannel(refLab, refTone, 0);
    cv::extractChannel(mapLab, mapTone, 0);
    refTone.convertTo(refTone, CV_32F);
    mapTone.convertTo(mapTone, CV_32F);
    cv::Mat raw = mapTone - refTone;
    cv::Mat local = raw - local_skin_tone(raw, skin, .42 * scale);
    cv::Mat mismatch = local_skin_tone(local, skin, .035 * scale);
    auto patch = [&](const cv::Mat &difference) {
        cv::Mat relative = difference - local_skin_tone(difference, skin, 1.25 * scale);
        return local_skin_tone(relative, skin, .14 * scale);
    };
    cv::Mat broad = patch(raw);
    cv::Mat chroma[2];
    for (int channel = 1; channel <= 2; ++channel) {
        cv::Mat mapped, original, difference;
        cv::extractChannel(mapLab, mapped, channel);
        cv::extractChannel(refLab, original, channel);
        cv::subtract(mapped, original, difference, {}, CV_32F);
        chroma[channel - 1] = patch(difference);
    }
    cv::Mat colour;
    cv::magnitude(chroma[0], chroma[1], colour);
    cv::Mat residual;
    cv::subtract(photo, projection, residual, {}, CV_32F);
    std::vector<cv::Mat> channels;
    cv::split(residual, channels);
    cv::Mat ear_colour[3], eye_anchor[3];
    for (int channel = 0; channel < 3; ++channel) {
        ear_colour[channel] = local_skin_tone(channels[channel], skin, .25 * scale);
        cv::Mat source;
        cv::extractChannel(photo, source, channel);
        source.convertTo(source, CV_32F);
        eye_anchor[channel] = local_skin_tone(source, skin, .18 * scale);
    }
    cv::Mat pale = local_skin_tone(raw, skin, .25 * scale);
    // A compact highlight can have a dark rim in the same baked patch. Let
    // the strong positive core claim a small neighbourhood on both sides.
    cv::Mat glints = (mismatch > 20.) & (raw > 23.) & (window > .42) & (from_eye > .18 * scale) & skin;
    const int reach = std::max(1, cvRound(.31 * scale));
    cv::dilate(glints, glints, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * reach + 1, 2 * reach + 1}));
    glints &= skin & (from_eye > .15 * scale) & (window > .14);
    cv::Mat filled;
    cv::inpaint(projection, glints, filled, .12 * scale, cv::INPAINT_TELEA);
    cv::Mat glint_support;
    glints.convertTo(glint_support, CV_32F, 1. / 255.);
    cv::GaussianBlur(glint_support, glint_support, {}, .05 * scale);
    cv::Mat correction = cv::Mat::zeros(screen.size, CV_32FC3);
    cv::Mat flags = cv::Mat::zeros(screen.size, CV_8UC3);
    cv::Mat groups = cv::Mat::zeros(screen.size, CV_8U);
    cv::Mat from_edge;
    cv::distanceTransform(skin, from_edge, cv::DIST_L2, 5);
    for (int i = 0; i < screen.size.area(); ++i) {
        if (!skin.data[i] || from_eye.ptr<float>()[i] < .09 * scale)
            continue;
        const double wide = broad.ptr<float>()[i];
        const double hue = colour.ptr<float>()[i];
        if (from_edge.ptr<float>()[i] > .10 * scale && (std::abs(wide) >= 14. || hue >= 8.)) {
            groups.data[i] = 255;
            auto level = cv::saturate_cast<unsigned char>(7 * std::abs(wide));
            if (std::abs(wide) >= 14.)
                flags.ptr<cv::Vec3b>()[i] = wide > 0 ? cv::Vec3b(0, 115, level) : cv::Vec3b(level, 90, 0);
            else
                flags.ptr<cv::Vec3b>()[i] = cv::Vec3b(35, cv::saturate_cast<unsigned char>(18 * hue), 50);
        }
        const double excess = mismatch.ptr<float>()[i];
        const double detail = local.ptr<float>()[i];
        const double signal = detail * excess > 0 ? ramp(std::abs(excess), 6., 17.) : 0.;
        const double support = window.ptr<float>()[i] * ramp(from_eye.ptr<float>()[i], .09 * scale, .16 * scale);
        const double texture = std::clamp(-(.48 * detail + .27 * excess), -52., 46.) * signal;
        // Require excess lightness in the unlit projection as well as a
        // local mismatch. Smooth away photo stubble before moving the atlas.
        const double ear = posterior.ptr<float>()[i] * ramp(from_edge.ptr<float>()[i], .10 * scale, .30 * scale) *
                           ramp(pale.ptr<float>()[i], 3., 13.) * ramp(wide, 2.5, 11.);
        auto &pixel = correction.ptr<cv::Vec3f>()[i];
        for (int channel = 0; channel < 3; ++channel) {
            const double fill = std::lerp(double(filled.ptr<cv::Vec3b>()[i][channel]),
                                          double(eye_anchor[channel].ptr<float>()[i]), .72);
            const double spot = std::clamp(fill - projection.ptr<cv::Vec3b>()[i][channel], -81., 57.);
            const double cast = std::clamp(1.40 * ear_colour[channel].ptr<float>()[i], -38., 0.);
            pixel[channel] = std::lerp(texture * support, spot, glint_support.ptr<float>()[i]) + ear * cast;
        }
    }
    cv::imwrite((out / (view + "-skin-flags.png")).string(), flags);
    cv::Mat labels, bounds, centers;
    const int count = cv::connectedComponentsWithStats(groups, labels, bounds, centers);
    std::ofstream report(out / (view + "-skin-flags.tsv"));
    report << "x\ty\twidth\theight\tpixels\tmean_local_lightness_difference\tmean_local_colour_difference\n";
    std::vector<int> ranking(count - 1);
    std::iota(ranking.begin(), ranking.end(), 1);
    std::stable_sort(ranking.begin(), ranking.end(), [&](int a, int b) {
        return bounds.at<int>(a, cv::CC_STAT_AREA) > bounds.at<int>(b, cv::CC_STAT_AREA);
    });
    for (int id : ranking) {
        if (bounds.at<int>(id, cv::CC_STAT_AREA) < std::max(8., .028 * scale * scale))
            break;
        for (int column = cv::CC_STAT_LEFT; column <= cv::CC_STAT_AREA; ++column)
            report << bounds.at<int>(id, column) << '\t';
        const cv::Mat component = labels == id;
        report << cv::mean(broad, component)[0] << '\t' << cv::mean(colour, component)[0] << '\n';
    }
    return correction;
}

cv::Mat nose_window(const cv::FileNode &measured, cv::Size size, double px) {
    auto marks = measured["places"]["marks"]["at"];
    if (marks.size() != 106)
        throw std::runtime_error("missing nose landmarks");
    std::vector<cv::Point> points, hull;
    for (int i=72; i<=86; ++i)
        points.emplace_back(cvRound(double(marks[i][0])), cvRound(double(marks[i][1])));
    cv::convexHull(points,hull);
    cv::Mat mask = cv::Mat::zeros(size, CV_32F);
    cv::fillConvexPoly(mask,hull,1.);
    cv::GaussianBlur(mask,mask,{},.15*px);
    return mask;
}

enum class Region { Skin, EyeDetail, Lids, Orbit, Nose, Crop, Rim, Ear };
void material(const fs::path &home, const fs::path &photo, const fs::path &capture, const fs::path &out,
              double gain, Region region = Region::Skin) {
    const bool unlit = region == Region::EyeDetail, rim = region == Region::Rim;
    const bool crop = region == Region::Crop || rim, orbit = region == Region::Orbit;
    const bool nose = region == Region::Nose;
    const bool earTone = region == Region::Ear;
    const bool lids = unlit || orbit || region == Region::Lids;
    using Pix = cv::Vec3f;
    cv::Mat texture = cv::imread((home / "light/skin.png").string());
    if (texture.empty())
        throw std::runtime_error("missing fitted albedo");
    cv::FileStorage cameras((home / "shape/cameras.json").string(),
                            cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    auto measured = region != Region::Skin ? measured_photos(home) : cv::FileStorage{};
    if (crop) {
        cv::FileStorage recipe((home / "recipe.json").string(), cv::FileStorage::READ);
        double mm = recipe["hair_traits"]["crop_mm"];
        if (!(mm >= .4 && mm <= 3.))
            throw std::runtime_error("requires measured crop_mm in [0.4,3]");
    }
    cv::Mat change = cv::Mat::zeros(texture.size(), CV_32FC3),
            weight = cv::Mat::zeros(texture.size(), CV_32F);
    for (std::string view : {"front", "side"}) {
        std::string dir = view == "side" ? "profile" : "front";
        if (earTone && view != "side") continue;
        Person mesh(home, "models/heads", view);
        Camera cam(cameras[view]);
        SurfaceRaster screen(mesh, cam.size, &cam), atlas(mesh, texture.size(), nullptr);
        auto source = unlit ? home / std::string(measured[view]["photo"]) : photo / "images" / dir / "original.png";
        auto ref = unlit ? source_photo(source, cam.size) : cv::imread(source.string());
        auto lit = unlit ? ref : cv::imread((capture / "images" / dir / "studio.png").string());
        auto area = cv::imread((home / "measured" / (view + "_areas.png")).string(), cv::IMREAD_GRAYSCALE);
        if (ref.size() != cam.size || lit.size() != cam.size || area.size() != cam.size)
            throw std::runtime_error("calibrated grids required");
        double px = cam.zoom / cv::norm(cam.at - V(0, 8, 175));
        if (view == "front" && !unlit) {
            cv::Mat iris;
            cv::erode(area == 3, iris, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
            auto peak = [&](const cv::Mat &image) {
                cv::Mat luminance, smooth;
                cv::cvtColor(image, luminance, cv::COLOR_BGR2GRAY);
                cv::GaussianBlur(luminance, smooth, {}, .12 * px);
                std::vector<int> signal;
                for (int i = 0; i < iris.size().area(); ++i)
                    if (iris.data[i])
                        signal.push_back(luminance.data[i] - smooth.data[i]);
                if (signal.size() < 100)
                    return 0;
                std::sort(signal.begin(), signal.end());
                return signal[signal.size() - 1 - signal.size() / 200];
            };
            int goal = peak(ref), have = peak(lit);
            std::cout << "Eye peak contrast original " << goal << ", current " << have;
            if (goal > 0 && have > 0)
                std::cout << ", cornea roughness multiplier "
                          << std::clamp(std::sqrt(double(have) / goal), .54, 1.2);
            std::cout << "\n";
        }
        cv::Mat delta, soft, base, mask, valid = area == 1, diffuse, from_hair, from_eye;
        cv::Mat window;
        cv::Mat opening = area == 3;
        if (lids)
            window = eyelid_window(measured[view], view, opening, orbit ? px : 0.);
        if (nose)
            window = nose_window(measured[view], cam.size, px);
        cv::distanceTransform(area != 2, from_hair, cv::DIST_L2, 5);
        cv::distanceTransform(opening == 0, from_eye, cv::DIST_L2, 5);
        // Guard against unlabelled silver temple/sideburn hair occluded by 3D strands in lit,
        // and against 3D eyelash shadow fringes along the lid margin.
        for (int i = 0; i < cam.size.area(); i++) {
            if (!valid.data[i])
                continue;
            if (from_hair.ptr<float>()[i] < .22f * px || from_eye.ptr<float>()[i] < .14f * px) {
                valid.data[i] = 0;
                continue;
            }
            if (from_hair.ptr<float>()[i] < 4.8f * px) {
                auto r_bgr = ref.ptr<cv::Vec3b>()[i], l_bgr = lit.ptr<cv::Vec3b>()[i];
                int r_warm = int(r_bgr[2]) - int(r_bgr[0]);
                int r_lum = (int(r_bgr[0]) + 2 * int(r_bgr[1]) + int(r_bgr[2])) / 4;
                int l_lum = (int(l_bgr[0]) + 2 * int(l_bgr[1]) + int(l_bgr[2])) / 4;
                if (r_warm < 28 || r_lum - l_lum > 16 || l_lum - r_lum > 22)
                    valid.data[i] = 0;
            }
        }
        if (lids)
            valid = (area == 1) & (from_eye > (orbit ? .09 : .16) * px) & (window > .02);
        if (nose)
            valid = (area == 1) & (from_eye > .22 * px) & (window > .02);
        if (earTone) {
            auto points = measured[view]["places"][cam.at[0] > 0 ? "ear_l" : "ear_r"]["at"];
            std::vector<cv::Point> contour, hull;
            for (auto p : points)
                contour.emplace_back(cvRound(double(p[0])), cvRound(double(p[1])));
            if (contour.size() < 24 || std::abs(cam.right[1]) < .85)
                throw std::runtime_error("clear side ear required");
            cv::convexHull(contour,hull);
            cv::Mat inner = cv::Mat::zeros(cam.size, CV_8U), distance;
            cv::fillConvexPoly(inner,hull,255);
            cv::distanceTransform(inner == 0,distance,cv::DIST_L2,5);
            window = cv::Mat::zeros(cam.size,CV_32F);
            for (int i=0;i<cam.size.area();++i)
                window.ptr<float>()[i] = 1-ramp(distance.ptr<float>()[i]/px,.48,1.15);
            valid = (area == 1) & (window > .02);
        }
        cv::distanceTransform(valid, mask, cv::DIST_L2, 5);
        cv::subtract(ref, lit, delta, {}, CV_32F);
        delta.setTo(cv::Scalar(), valid == 0);
        cv::GaussianBlur(delta, soft, {}, .032 * px);
        cv::GaussianBlur(delta, base, {}, .48 * px);
        cv::GaussianBlur(delta, diffuse, {}, .32 * px);
        // Use progressively less chroma at high frequencies to avoid
        // amplifying compressed colour noise around the mouth, and damp
        // positive updates on bright specular forehead/nose skin.
        for (int i = 0; i < cam.size.area(); i++) {
            auto d = delta.ptr<Pix>()[i], s = soft.ptr<Pix>()[i], b = base.ptr<Pix>()[i];
            auto r_bgr = ref.ptr<cv::Vec3b>()[i];
            float r_lum = .114f * r_bgr[0] + .587f * r_bgr[1] + .299f * r_bgr[2];
            float spec_damp = 1.f - float(ramp(r_lum, 166., 178.));
            Pix fine = d - s;
            Pix correction = .80f * Pix::all(fine.dot(Pix(.114, .587, .299))) + 1.12f * (s - b) + .65f * b;
            for (int k = 0; k < 3; k++) {
                float &c = correction.val[k];
                c = std::clamp(c, -26.f, 26.f);
                if (c > 0.f)
                    c *= spec_damp;
            }
            delta.ptr<Pix>()[i] = correction * ramp(mask.ptr<float>()[i], 1., px * .28);
        }
        if (crop) {
            // The scalp is visible between short fibres. Recover broad tone only
            // so individual dark hairs cannot imprint on the diffuse texture.
            auto posterior = behind_ear(measured[view], cam, px);
            if (rim) {
                if (view != "side" || cv::countNonZero(posterior) == 0)
                    continue;
                // The reference helix can extend past the fitted ear. Near its
                // boundary compare to neighbouring scalp, never the red helix.
                cv::Mat donor;
                cv::GaussianBlur(ref, donor, {}, .21 * px);
                int shift = cvRound(std::copysign(1.12 * px, -cam.right[1]));
                for (int y = 0; y < ref.rows; ++y)
                    for (int x = 0; x < ref.cols; ++x) {
                        int at = x + shift;
                        auto &weight = posterior.at<float>(y,x);
                        if (weight <= 0 || at < 0 || at >= ref.cols ||
                            posterior.at<float>(y,at) < .6 || area.at<uchar>(y,at) == 0) {
                            weight = 0;
                            continue;
                        }
                        auto sample = donor.at<cv::Vec3b>(y, at);
                        auto pixel = lit.at<cv::Vec3b>(y,x);
                        double cast = (int(pixel[2])-pixel[1]) - (int(sample[2])-sample[1]);
                        double excess = int(pixel[2])-sample[2];
                        weight = std::sqrt(weight) * ramp(std::max(cast,excess), 8., 31.);
                        ref.at<cv::Vec3b>(y,x) = sample;
                    }
            }
            valid = (area == 2) | ((area == 1) & (posterior > .01));
            if (rim)
                valid = ((area == 1) | (area == 2)) & (posterior > .01);
            cv::Mat mass, residual;
            valid.convertTo(mass, CV_32F, 1./255.);
            cv::subtract(ref, lit, residual, {}, CV_32F);
            residual.setTo(cv::Scalar(), valid == 0);
            cv::GaussianBlur(residual, residual, {}, .16 * px);
            cv::GaussianBlur(mass, mass, {}, .16 * px);
            for (int i = 0; i < cam.size.area(); ++i) {
                float m = mass.ptr<float>()[i];
                double rear = posterior.ptr<float>()[i];
                auto &d = delta.ptr<Pix>()[i];
                d = Pix::all(0);
                if (m < .1 || !valid.data[i])
                    continue;
                double mix = rim ? ramp(m, .05, .4) * rear :
                                   ramp(m, .1, .85) * (area.data[i] == 2 ? .7 : rear);
                for (int c = 0; c < 3; ++c)
                    d[c] = mix * std::clamp(residual.ptr<Pix>()[i][c] / m, -48.f, 24.f);
            }
        }
        if (unlit) {
            auto posterior = behind_ear(measured[view], cam, px);
            delta = skin_detail(out, view, mesh, screen, texture, ref, area, window, from_eye, posterior, px);
            valid = (area == 1) & (from_eye > .09 * px) & ((window > .02) | (posterior > .02));
        } else if (lids || nose || earTone) {
            // Use the medium- and low-frequency residual only. In particular,
            // avoid copying a second fine crease into the skin map.
            cv::Mat stable, correction, spot;
            cv::subtract(ref, lit, stable, {}, CV_32F);
            stable.setTo(cv::Scalar(), valid == 0);
            cv::GaussianBlur(stable, correction, {}, (orbit || nose ? .075 : .13) * px);
            cv::GaussianBlur(stable, spot, {}, .049 * px);
            for (int i = 0; i < cam.size.area(); ++i) {
                double weight = window.ptr<float>()[i] * ramp(mask.ptr<float>()[i], 0., .13 * px);
                auto fine = spot.ptr<Pix>()[i];
                double excess = -(fine.dot(Pix(.114, .587, .299)));
                double spec = ramp(excess, 18., 38.);
                for (int j = 0; j < 3; ++j) {
                    double broad = (orbit || nose ? 1.05 : 1.35) * correction.ptr<Pix>()[i][j];
                    double value = std::lerp(broad, std::min(broad, 1.25 * fine[j]), spec);
                    delta.ptr<Pix>()[i][j] = std::clamp(value, -48., 31.) * weight;
                }
            }
        }
        cv::Mat diagnostic;
        delta.convertTo(diagnostic, CV_8U, 2, 128);
        cv::imwrite((out / (view + "-residual.png")).string(), diagnostic);
        for (int i = 0; i < texture.size().area(); i++) {
            if (atlas.face[i] < 0)
                continue;
            auto vertex = atlas.sample(i, mesh, [](const Vertex &v) { return v.xyz; });
            V p = cam.project(vertex);
            int x = int(std::floor(p[0])), y = int(std::floor(p[1]));
            if (x < 0 || y < 0 || x + 1 >= cam.size.width || y + 1 >= cam.size.height)
                continue;
            int near = cvRound(p[1]) * cam.size.width + cvRound(p[0]);
            if (screen.face[near] < 0 || std::abs(screen.depth[near] - p[2]) > .08 + 1.35 * p[2] / cam.zoom)
                continue;
            V normal = cv::normalize(atlas.sample(i, mesh, [](const Vertex &v) { return v.normal; }));
            double cos = normal.dot(cv::normalize(cam.at - vertex));
            double w = (unlit || earTone ? ramp(cos, .12, .64) : ramp(cos, view == "side" ? .28 : .20, .86)) *
                       ramp(vertex[2], 155., 165.);
            if ((lids || crop || nose || earTone) && !valid.data[near])
                continue;
            if (w <= 0)
                continue;
            float u = p[0] - x, v = p[1] - y;
            Pix diff = (delta.at<Pix>(y, x) * (1 - u) + delta.at<Pix>(y, x + 1) * u) * (1 - v) +
                       (delta.at<Pix>(y + 1, x) * (1 - u) + delta.at<Pix>(y + 1, x + 1) * u) * v;
            if (unlit && cv::norm(diff) < .2)
                continue;
            // A shifted helix can otherwise produce a second dark rim in
            // the albedo. Use only diffuse colour in the ear UV islands.
            const double u0 = (i % texture.cols + .5) / texture.cols,
                         v0 = (i / texture.cols + .5) / texture.rows;
            const double ear =
                1 - ramp(std::hypot((std::min(u0, 1 - u0) - .147) / .056, (v0 - .463) / .112), .86, 1.12);
            if (earTone) {
                if (ear == 0) continue;
                diff *= ear;
            } else if (crop)
                diff *= 1 - ear;
            else if (!lids)
                diff = diff * (1 - .9 * ear) + diffuse.at<Pix>(y, x) * (.48 * ear);
            change.ptr<Pix>()[i] += diff * w;
            weight.ptr<float>()[i] += w;
        }
    }
    std::cout << "weighted visible UV texels " << cv::countNonZero(weight) << "\n";
    if (!cv::countNonZero(weight))
        throw std::runtime_error("no visible face");
    for (int i = 0; i < texture.size().area(); i++) {
        auto &v = texture.ptr<cv::Vec3b>()[i];
        v = Pix(v) + change.ptr<Pix>()[i] * (gain / std::max(.62f, weight.ptr<float>()[i]));
    }
    if (!cv::imwrite((out / "skin.png").string(), texture))
        throw std::runtime_error("cannot save material");
}
// Detector positions on a full profile can reflect its learned frontal
// prior. Check displacement independently against visible image detail.
void patches(const fs::path &original, const fs::path &run) {
    auto m = landmarks(run / "pair.marks");
    for (int j : {0,2}) {
        auto label = j ? "profile" : "front";
        auto sourceRGB = cv::imread((original / "images" / label / "original.png").string());
        auto litRGB = cv::imread((run / "images" / label / "studio.png").string());
        if (sourceRGB.empty() || sourceRGB.size()!=litRGB.size())
            throw std::runtime_error("need matched grids");
        cv::Mat source, lit;
        cv::cvtColor(sourceRGB,source,cv::COLOR_BGR2GRAY);
        cv::cvtColor(litRGB,lit,cv::COLOR_BGR2GRAY);
        double scale = cv::norm(mean(m[0],33,10)-mean(m[0],87,10))/200.;
        int search = std::max(3,cvRound(13*scale));
        auto compare = [&](const char *feature, cv::Point2d c, double w, double h) {
            int x = cvRound(w*scale), y = cvRound(h*scale);
            cv::Rect target(cvRound(c.x)-x,cvRound(c.y)-y,2*x+1,2*y+1);
            auto box = target + cv::Size(2*search,2*search) - cv::Point(search,search);
            if ((box & cv::Rect({},lit.size())) != box)
                return;
            cv::Mat corr;
            cv::matchTemplate(source(box),lit(target),corr,cv::TM_CCOEFF_NORMED);
            cv::Point peak;
            double maximum;
            cv::minMaxLoc(corr,nullptr,&maximum,nullptr,&peak);
            auto shift = peak-cv::Point(search,search);
            bool valid = maximum>.55 && std::max(std::abs(shift.x),std::abs(shift.y)) < search;
            std::printf("%s %-9s MAE %5.2f correlation %.3f best %.3f dx %+d dy %+d %s\n", label,
                feature, cv::norm(source(target),lit(target),cv::NORM_L1)/target.area(),
                corr.at<float>(search,search), maximum,shift.x,shift.y,valid?"":"uncertain");
        };
        for (int k : {33,87}) {
            if (j && std::abs(m[j][k+6].x-m[j][k+2].x) < 20*scale)
                continue;
            compare(k==33?"eye_L":"eye_R",mean(m[j],k,10),j?40:54,19);
            compare(k==33?"brow_L":"brow_R",mean(m[j],k+10,9),j?44:64,19);
        }
        compare("tip",m[j][86],24,23);
        compare("alar_L",m[j][78],22,17);
        compare("alar_R",m[j][84],22,17);
        compare("upper_lip",m[j][62],36,21);
        compare("lower_lip",m[j][53],36,21);
        if (j) {
            auto left = m[j][86].x < source.cols/2;
            auto edge = [&](const cv::Mat &im, int row) {
                auto at = [&](int x) {return cv::Vec3d(im.at<cv::Vec3b>(row,left ? x : im.cols-1-x));};
                const auto wall = at(0); int span = 0;
                for (int x = 1; x < im.cols/2; ++x) {
                    span = cv::norm(at(x)-wall) >= 32 ? span+1 : 0;
                    if (span >= 3) return x-2;
                }
                return -1;
            };
            int y0 = std::max(0,cvRound(m[j][80].y-12*scale));
            int y1 = std::min(source.rows,cvRound(m[j][53].y+15*scale));
            std::cout << "row original_edge studio_edge outward_correction_px (from nose-side border)\n";
            for (int y=y0; y<y1; y+=std::max(1,cvRound(4*scale))) {
                int a=edge(sourceRGB,y), b=edge(litRGB,y);
                if (a>0 && b>0)
                    std::cout << y << ' ' << a << ' ' << b << ' ' << b-a << '\n';
            }
        }
    }
}
int main(int argc, char **argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--patches") { patches(argv[2], argv[3]); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "--offsets") {
        const auto m = landmarks(argv[2]);
        std::cout << "id front_x front_y dx dy profile_x profile_y dx dy (original minus Studio, px)\n";
        for (int i = 0; i < 106; ++i) {
            std::cout << i;
            for (int j : {0, 2}) {
                const auto p = m[j+1][i], d = m[j][i]-p;
                std::printf(" %.1f %.1f %+.1f %+.1f", p.x, p.y, d.x, d.y);
            }
            std::cout << '\n';
        }
        return 0;
    }
    if (argc == 4 && (std::string_view(argv[1]) == "--ear-shape" || std::string_view(argv[1]) == "--helix")) {
        if (!fs::create_directories(argv[3]))
            throw std::runtime_error("use a new output folder");
        ear_shape(argv[2], argv[3], std::string_view(argv[1]) == "--helix");
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--eye-detail") {
        if (!fs::create_directories(argv[3]))
            throw std::runtime_error("use a new output folder");
        material(argv[2], {}, {}, argv[3], 1., Region::EyeDetail);
        return 0;
    }
    if (argc == 7 && (std::string_view(argv[1]) == "--lids" || std::string_view(argv[1]) == "--crop" ||
                      std::string_view(argv[1]) == "--crop-rim" || std::string_view(argv[1]) == "--orbit" ||
                      std::string_view(argv[1]) == "--nose" || std::string_view(argv[1]) == "--ear-tone")) {
        double gain = std::stod(argv[6]);
        if (!std::isfinite(gain) || gain < 0 || gain > 1.5 || !fs::create_directories(argv[5]))
            throw std::runtime_error("use a new output folder and gain in [0,1.5]");
        const std::string_view mode(argv[1]);
        const auto region = mode == "--ear-tone" ? Region::Ear : mode == "--crop-rim" ? Region::Rim : mode == "--crop" ? Region::Crop :
                            mode == "--nose" ? Region::Nose : mode == "--orbit" ? Region::Orbit : Region::Lids;
        material(argv[2], argv[3], argv[4], argv[5], gain, region);
        return 0;
    }
    if (argc == 5 && (std::string_view(argv[1]) == "--wear-delta" || std::string_view(argv[1]) == "--worn")) {
        wear_delta(argv[2], argv[3], argv[4], std::string_view(argv[1]) == "--worn");
        return 0;
    }
    if (argc == 6 && (std::string_view(argv[1]) == "--sockets" || std::string_view(argv[1]) == "--orbital")) {
        double gain = std::stod(argv[5]);
        if (!std::isfinite(gain) || gain < 0 || gain > 1.5 || !fs::create_directories(argv[4]))
            throw std::runtime_error("use a fresh output and gain in [0,1.5]");
        fit(argv[2], argv[4], landmarks(argv[3]), gain, std::nullopt, {}, {}, true, std::string_view(argv[1]) == "--orbital");
        return 0;
    }
    if (argc == 8 && (std::string_view(argv[1]) == "--profile-shape" || std::string_view(argv[1]) == "--crop-outline")) {
        double gain = std::stod(argv[7]);
        if (!std::isfinite(gain) || gain < 0 || gain > 1.5)
            throw std::runtime_error("gain must be in [0,1.5]");
        if (!fs::create_directories(argv[6]))
            throw std::runtime_error("use a new output folder");
        bool crop = std::string_view(argv[1]) == "--crop-outline";
        fit(argv[2], argv[6], landmarks(argv[3]), gain, ear_registration(argv[2], argv[4], argv[5]),
            crop ? cv::imread(std::string(argv[4]) + "/images/profile/original.png") : cv::Mat{},
            crop ? cv::imread(std::string(argv[5]) + "/images/profile/studio.png") : cv::Mat{});
        return 0;
    }
    if (argc != 5 && argc != 6) {
        std::cerr << "refine_face --eye-detail HOME OUT\n"
                     "refine_face --helix HOME OUT\n"
                     "refine_face --lids|--orbit|--ear-tone|--nose|--crop|--crop-rim HOME ORIGINAL_REVIEW STUDIO_REVIEW OUT GAIN\n"
                     "refine_face --offsets LANDMARKS\n"
                     "refine_face --patches ORIGINAL_REVIEW STUDIO_REVIEW\n"
                     "refine_face --sockets or --orbital HOME LANDMARKS OUT GAIN\n"
                     "refine_face --profile-shape|--crop-outline HOME LANDMARKS ORIGINAL_REVIEW STUDIO_REVIEW OUT GAIN\n"
                     "refine_face HOME LANDMARKS OUT GAIN\nrefine_face HOME ORIGINAL_REVIEW STUDIO_REVIEW "
                     "OUT GAIN\n";
        return 2;
    }
    double gain = std::stod(argv[argc - 1]);
    if (!std::isfinite(gain) || gain < 0 || gain > 1.5)
        throw std::runtime_error("gain must be in [0,1.5]");
    fs::path output(argv[argc - 2]);
    if (fs::exists(output))
        throw std::runtime_error("use a new output folder");
    fs::create_directories(output);
    auto start = std::chrono::steady_clock::now();
    if (argc == 5)
        fit(argv[1], output, landmarks(argv[2]), gain);
    else
        material(argv[1], argv[2], argv[3], output, gain);
    std::cout << "refine_face CPU "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
