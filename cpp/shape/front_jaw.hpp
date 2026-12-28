// One photographic jaw measurement for both the fitter and the finished portrait audit.
#pragma once
#include "core/stand.hpp"
#include <array>
#include <opencv2/imgproc.hpp>
namespace front_jaw {
using namespace cv;
struct Edge {
    double offset = NAN, contrast = 0;
};
struct Probe {
    Point2d at, normal;
    int radius;
    Point2d point(double k) const { return at + k * normal; }
    // A transition from face to shadow or background, after Gaussian smoothing.
    Edge visible(const Mat &gray) const {
        Mat strip;
        // Interpolate the samples to avoid measuring a staircase at diagonal edges.
        Mat map(1, 2 * radius + 1, CV_32FC2);
        for (int i = -radius; i <= radius; ++i) {
            auto p = point(i);
            if (p.x < 2 || p.y < 2 || p.x >= gray.cols - 2 || p.y >= gray.rows - 2)
                return {};
            map.at<Vec2f>(0, i + radius) = Vec2f(p.x, p.y);
        }
        remap(gray, strip, map, Mat(), INTER_LINEAR);
        const float *s = strip.ptr<float>();
        int w = std::max(2, cvRound(.18 * radius));
        Edge best;
        double peak = 0;
        for (int i = w; i <= 2 * radius - w; ++i) {
            double drop = s[i - w] - s[i + w];
            double score = drop * std::exp(-.8 * std::pow((i - radius) / double(radius), 2));
            if (drop > 6 && score > peak) {
                best = {double(i - radius), drop};
                peak = score;
            }
        }
        return best;
    }
    double boundary(const Mat &depth) const {
        double peak = 0, offset = NAN;
        for (int i = -radius; i < radius; ++i) {
            cv::Point a = point(i), b = point(i + 1);
            if (!cv::Rect({}, depth.size()).contains(a) || !cv::Rect({}, depth.size()).contains(b))
                continue;
            double x = depth.at<double>(a), y = depth.at<double>(b);
            if (!std::isfinite(x))
                continue;
            // A ray passing the jaw sees a deeper neck surface or the background.
            double gap = std::isfinite(y) ? y - x : 5.;
            double score = std::min(gap, 5.) / (1 + std::abs(i) / double(radius));
            if (gap > .6 && score > peak) {
                peak = score;
                offset = i + .5;
            }
        }
        return offset;
    }
};
inline bool persistent_gap(bool beard, int supported, double spacing, double left, double center,
                           double right) {
    return !beard && supported >= 60 && std::min({left, center, right}) > .04 * spacing;
}

struct Arc {
    std::array<Point2d, 106> marks;
    double ipd() const { return norm(marks[33] - marks[87]); }
    Mat gray(const Mat &image, int code) const {
        Mat v;
        cvtColor(image, v, code);
        v.convertTo(v, CV_32F);
        GaussianBlur(v, v, {}, ipd() * .012);
        return v;
    }
    Point2d sample(double u) const {
        constexpr int arc[] = {16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32};
        int j = std::clamp(int(u), 0, 15);
        return marks[arc[j]] * (1 - (u - j)) + marks[arc[j + 1]] * (u - j);
    }
    Probe operator()(int j) const {
        double u = .1 * j;
        Point2d v = sample(std::min(16., u + .55)) - sample(std::max(0., u - .55));
        CV_Assert(norm(v) > 1);
        return {sample(u), Point2d(-v.y, v.x) / norm(v), cvRound(.11 * ipd())};
    }
};
// Evaluate one bounded displacement on a copy before accepting any changes.
struct Trial {
    struct Anchor {
        Vec3d center, shift;
    };
    std::vector<Anchor> anchors;
    std::vector<double> before, after;
    int sideChanged = 0;
    double peakTilt = 0;
    Mat depth;
    match::D candidate;
    std::array<std::vector<double>, 3> bands;
    bool supported(double ipd) {
        auto median = [&](int i) { return bands[i].size() >= 15 ? skin::percentile(bands[i]) : -INFINITY; };
        return persistent_gap(false, int(anchors.size()), ipd, median(0), median(1), median(2));
    }
    bool improves() const {
        return before.size() >= 60 && sideChanged == 0 && peakTilt <= 5. &&
               mean(before)[0] - mean(after)[0] >= .5;
    }
    void fit(const StageContext &ctx, const match::Mesh &head, const match::D &current,
             const match::Camera &front, const match::Camera &side, const Arc &arc, const Mat &gray,
             const Mat &original) {
        for (int j = 30; j <= 130; ++j) {
            auto p = arc(j);
            auto edge = p.visible(gray);
            double offset = p.boundary(original) - edge.offset;
            if (std::isfinite(offset))
                bands[j < 60 ? 0 : j <= 100 ? 1 : 2].push_back(offset);
            observe(p, edge, original, front);
        }
        evaluate(ctx, head, current, front, side);
        if (depth.empty())
            return;
        for (int j = 30; j <= 130; ++j) {
            auto p = arc(j);
            double ref = p.visible(gray).offset;
            double a = p.boundary(original) - ref, b = p.boundary(depth) - ref;
            if (std::isfinite(a) && std::isfinite(b)) {
                before.push_back(std::abs(a));
                after.push_back(std::abs(b));
            }
        }
    }

    void observe(const Probe &p, const Edge &ref, const Mat &z, const match::Camera &cam) {
        double d = p.boundary(z);
        if (!std::isfinite(d) || !std::isfinite(ref.offset) || std::abs(ref.offset) > p.radius * .65 ||
            ref.contrast < 8 || d - ref.offset < p.radius * .27)
            return;
        // Sample just inside the depth break. Do not anchor on the neck.
        cv::Point at = p.point(d - 1.5);
        if (!cv::Rect({}, z.size()).contains(at))
            return;
        double distance = z.at<double>(at);
        if (!std::isfinite(distance) || distance <= 0)
            return;
        Vec3d center, shift;
        const double cm = std::min(.3, (d - ref.offset - .12 * p.radius) * distance / cam.zoom);
        for (int k = 0; k < 3; k++) {
            center[k] = cam.at[k] + distance * (cam.axes[k + 6] + ((at.x - cam.mid[0]) * cam.axes[k] +
                                                                   (at.y - cam.mid[1]) * cam.axes[k + 3]) /
                                                                      cam.zoom);
            // Vertical evidence can be a cast shadow. Bias the pull towards the measured taper.
            shift[k] = -cm * (p.normal.x * cam.axes[k] + .6 * p.normal.y * cam.axes[k + 3]);
        }
        anchors.push_back({center, shift});
    }
    // The outline alone cannot detect interior folds revealed by grazing light.
    static double normal_change(const match::Mesh &mesh, const match::D &from, const match::D &to) {
        double least = 1.;
        for (size_t i = 0; i < mesh.kinds.size(); ++i) {
            if (mesh.kinds[i] != 0)
                continue;
            auto normal = [&](const match::D &points) {
                const int *f = mesh.faces.data() + 3 * i;
                Vec3d a(&points[3 * f[0]]), b(&points[3 * f[1]]), c(&points[3 * f[2]]);
                return (b - a).cross(c - a);
            };
            Vec3d a = normal(from), b = normal(to);
            double oldArea = norm(a), newArea = norm(b);
            if (oldArea < 1e-10)
                continue;
            if (newArea < 1e-10)
                return 180.;
            least = std::min(least, a.dot(b) / (oldArea * newArea));
        }
        return std::acos(std::clamp(least, -1., 1.)) * (180. / CV_PI);
    }
    void evaluate(const StageContext &ctx, const match::Mesh &head, match::D current,
                  const match::Camera &front, const match::Camera &side, bool lateral = false) {
        if (anchors.size() < 25)
            return;
        auto mask = [&]() {
            match::D z;
            match::raster(ctx, side, head, current, z);
            Mat m(side.height, side.width, CV_8U);
            for (int i = 0; i < int(z.size()); ++i)
                m.data[i] = std::isfinite(z[i]) ? 255 : 0;
            return m;
        };
        Mat old = mask();
        const auto original = current;
        for (size_t i = 0; i < current.size() / 3; i++) {
            // Taper in canonical space. A screen-distance fade put a ridge along
            // the profile's medial axis, especially visible under direct sun.
            // Keep the centre 1.35 cm either side of the midline stationary.
            double t = std::clamp((std::abs(current[3 * i]) - 1.35) / 3.25, 0., 1.);
            if (!t)
                continue;
            Vec3d here(current[i * 3], current[i * 3 + 1], current[i * 3 + 2]), delta{};
            // A broad compact support and a rest prior prevent individual
            // samples from producing a groove on the cheek.
            double total = 9.;
            for (auto &a : anchors) {
                Vec3d d = here - a.center;
                // A dense row of adjacent side anchors should fade like
                // one broad pull. Normalizing by a vanishing local weight
                // can create a narrow bend where the beard meets the ear.
                double radius = lateral ? 8.0 : 4.5;
                double k = 1. - d.dot(d) / (radius * radius);
                if (k <= 0)
                    continue;
                double w = lateral ? std::pow(k, 4) : k * k * k;
                delta += a.shift * w;
                if (!lateral)
                    total += w;
            }
            if (lateral) {
                total = std::max(1., .5 * anchors.size());
                Vec3d ray = here - Vec3d(side.at[0], side.at[1], side.at[2]);
                if (std::abs(ray[0]) < .85 * norm(ray))
                    continue;
                delta = ray * (delta[0] / ray[0]);
                if (norm(delta) > .30 * total)
                    delta *= .30 * total / norm(delta);
            }
            for (int j = 0; j < 3; j++)
                current[i * 3 + j] += delta[j] * t * t * (3. - 2. * t) / total;
        }
        peakTilt = normal_change(head, original, current);
        sideChanged = countNonZero(mask() != old);
        match::D trial;
        match::raster(ctx, front, head, current, trial);
        depth = Mat(front.height, front.width, CV_64F, trial.data()).clone();
        candidate = std::move(current);
    }
};


// The beard hides the skin edge. Only observe the outer contour against a
// plain background, between the ear lobe and the point where the neck takes
// over. An independent landmark contour must support space for short fibres.
struct BeardEdge {
    int y, sign;
    double landmark, photo, skin;
};
inline double wall_edge(const Mat &gray, int y, int sign, double landmark, double ipd) {
    int radius = cvRound(ipd * .16);
    int start = cvRound(landmark) + sign * radius;
    if (y < 0 || y >= gray.rows || start < 0 || start >= gray.cols ||
        start - sign * 2 * radius < 0 || start - sign * 2 * radius >= gray.cols)
        return NAN;
    const auto *row = gray.ptr<float>(y);
    double wall = row[sign < 0 ? 2 : gray.cols - 3];
    int span = std::max(2, cvRound(.018 * ipd));
    for (int k = 0; k <= span; ++k)
        if (std::abs(row[start - sign * k] - wall) > 9)
            return NAN;
    for (int k = span; k <= 2 * radius - span; ++k) {
        int x = start - sign * k;
        double contrast = row[x - sign * span] - wall;
        if (std::abs(contrast) >= 23 && (row[x] - wall) / contrast >= .5)
            return x;
    }
    return NAN;
}
inline double skin_edge(const Mat &depth, int y, int sign) {
    for (int i = 0; i < depth.cols / 2; ++i) {
        int x = sign < 0 ? i : depth.cols - 1 - i;
        if (std::isfinite(depth.at<double>(y, x)))
            return x;
    }
    return NAN;
}
inline std::vector<BeardEdge> beard_rows(const Arc &arc, const Mat &gray, const Mat &z) {
    std::vector<BeardEdge> result;
    for (int side : {0, 1}) {
        int sign = side ? 1 : -1;
        for (int j = 0; j < 4; ++j) {
            auto a = arc.marks[13 + side * 16 + j];
            auto b = arc.marks[j == 3 ? 2 + side * 16 : 14 + side * 16 + j];
            if (b.y <= a.y || a.y < 0 || b.y >= gray.rows)
                continue;
            for (int y = cvCeil(a.y); y < b.y; ++y) {
                double m = std::lerp(a.x, b.x, (y - a.y) / (b.y - a.y));
                double photo = wall_edge(gray, y, sign, m, arc.ipd());
                double skin = skin_edge(z, y, sign);
                if (std::isfinite(photo) && std::abs(photo - m) < .085 * arc.ipd() &&
                    std::abs(skin - m) < .085 * arc.ipd())
                    result.push_back({y, sign, m, photo, skin});
            }
        }
    }
    return result;
}

inline bool beard_wide(const std::array<std::vector<double>, 2> &errors, double ipd) {
    for (auto row : errors)
        if (row.size() < std::max(12., .12 * ipd) || skin::percentile(row) < .015 * ipd)
            return false;
    return true;
}

inline bool beard_fit(Trial &trial, const StageContext &ctx, const match::Mesh &head, const match::D &p,
                      const match::Camera &front, const match::Camera &side, const Arc &arc,
                      const Mat &gray, const Mat &depth) {
    auto rows = beard_rows(arc, gray, depth);
    std::array<std::vector<double>, 2> errors;
    std::vector<BeardEdge> support;
    for (auto r : rows) {
        int x = cvRound(r.skin) - r.sign * 2;
        if (x < 0 || x >= depth.cols)
            continue;
        double z = depth.at<double>(r.y, x);
        if (!std::isfinite(z) || z <= 0)
            continue;
        // Allocate room only where the contour detector agrees with a
        // narrower jaw. Limit to the normal reach of a short cheek fibre.
        double px = front.zoom / z;
        // A fuzzy outline can fall just inside the landmark. Reserve at
        // least a millimetre there only when the skin also exceeds the mark.
        double room = std::clamp(r.sign * (r.photo - r.landmark), .10 * px, .25 * px);
        if (r.sign * (r.skin - r.landmark) < .04 * px)
            continue;
        r.photo -= r.sign * room;
        double excess = r.sign * (r.skin - r.photo);
        support.push_back(r);
        errors[r.sign > 0].push_back(excess);
        if (excess <= .05 * px)
            continue;
        Vec3d center;
        for (int k = 0; k < 3; ++k)
            center[k] = front.at[k] + z * (front.axes[k + 6] +
                        ((x - front.mid[0]) * front.axes[k] + (r.y - front.mid[1]) * front.axes[k + 3]) / front.zoom);
        Vec3d ray = center - Vec3d(side.at[0], side.at[1], side.at[2]);
        if (std::abs(ray[0]) < .85 * norm(ray))
            continue;
        trial.anchors.push_back({center, ray * (-r.sign * std::min(.30, excess / px) / ray[0])});
    }
    for (auto e : errors)
        if (!e.empty())
            std::printf("Short beard allowance: %zu rows, median %.2f px.\n", e.size(), skin::percentile(e));
    if (!beard_wide(errors, arc.ipd()) || trial.anchors.size() < 60)
        return false;
    trial.evaluate(ctx, head, p, front, side, true);
    if (trial.depth.empty())
        return false;
    for (auto r : support) {
        double x = skin_edge(trial.depth, r.y, r.sign);
        if (std::isfinite(x)) {
            trial.before.push_back(std::abs(r.skin - r.photo));
            trial.after.push_back(std::abs(x - r.photo));
        }
    }
    return trial.improves();
}

} // namespace front_jaw
