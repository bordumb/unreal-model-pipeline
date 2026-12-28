// Trace persistent valleys across the flow. Never interpret their darkness as
// exposed skin.
#include "layers.hpp"
#include <deque>
#include <opencv2/imgproc.hpp>

namespace hair {
namespace layer_math {
using P = cv::Point2d;
using cv::Mat;
cv::Point pixel(P p) { return {cvRound(p.x), cvRound(p.y)}; }
P across(P p) { return {-p.y, p.x}; }
P tangent(const Mat &grain, cv::Point p) {
    auto g = grain.at<cv::Vec2d>(p);
    double t = .5 * std::atan2(g[1], g[0]);
    return {std::cos(t), std::sin(t)};
}
bool inside(const Mat &m, cv::Point p) {
    return unsigned(p.x) < unsigned(m.cols) && unsigned(p.y) < unsigned(m.rows);
}

} // namespace layer_math
namespace {
using namespace layer_math;
std::vector<Seam> trace(const Mat &ink, const Mat &grain, const Mat &edge, double scale, double span) {
    Mat smoothed, value = Mat::zeros(ink.size(), CV_32F);
    cv::GaussianBlur(ink, smoothed, {}, std::max(.65, scale * .25));
    std::vector<cv::Point> seeds;
    for (int y = 0; y < ink.rows; ++y) {
        for (int x = 0; x < ink.cols; ++x) {
            cv::Point p(x, y);
            if (edge.at<float>(p) < scale + 1 || cv::norm(grain.at<cv::Vec2d>(p)) < .38)
                continue;
            P d = across(tangent(grain, p)) * scale;
            auto a = pixel(P(p) - d), b = pixel(P(p) + d);
            if (!inside(ink, a) || !inside(ink, b))
                continue;
            // Both flanks must be brighter. This rejects single step edges.
            float v = std::min(smoothed.at<float>(a), smoothed.at<float>(b)) - smoothed.at<float>(p);
            value.at<float>(p) = v;
            if (v > .085)
                seeds.push_back(p);
        }
    }
    std::stable_sort(seeds.begin(), seeds.end(),
                     [&](auto a, auto b) { return value.at<float>(a) > value.at<float>(b); });
    Mat taken = Mat::zeros(ink.size(), CV_8U), rejected = taken.clone();
    std::vector<Seam> out;
    double stride = std::max(1.5, .29 * scale);
    for (auto seed : seeds) {
        if (taken.at<uchar>(seed) || rejected.at<uchar>(seed))
            continue;
        std::deque<cv::Point> line{seed};
        double signal = value.at<float>(seed);
        for (int side : {-1, 1}) {
            P pos(seed), dir = tangent(grain, seed) * side;
            int weak = 0;
            for (int j = 0; j < (ink.rows + ink.cols) / stride; ++j) {
                P next = pos + dir * stride;
                double best = -.065;
                cv::Point pick;
                for (int k = -3; k <= 3; ++k) {
                    auto q = pixel(next + across(dir) * (stride * k * .22));
                    if (!inside(ink, q) || taken.at<uchar>(q) || edge.at<float>(q) < scale + 1)
                        continue;
                    double score = value.at<float>(q) - .009 * k * k;
                    if (score > best) {
                        best = score;
                        pick = q;
                    }
                }
                if (best <= -.065 || (best < .025 && ++weak > 2))
                    break;
                if (best >= .025)
                    weak = 0;
                auto t = tangent(grain, pick);
                if (dir.dot(t) < 0)
                    t = -t;
                if (dir.dot(t) < .8 || (P(pick) - pos).dot(dir) < .5)
                    break;
                if (j > 6 && cv::norm(P(pick) - P(seed)) < 2 * stride)
                    break;
                dir = dir * .42 + t * .58;
                dir *= 1 / cv::norm(dir);
                pos = pick;
                if (side > 0)
                    line.push_back(pick);
                else
                    line.push_front(pick);
                signal += value.at<float>(pick);
            }
        }
        // Reject tiny highlights and short curved loops, even at high contrast.
        if (line.size() * stride < span || cv::norm(line.front() - line.back()) < span * .7 ||
            signal / line.size() < .059) {
            cv::circle(rejected, seed, 2, 1, -1);
            continue;
        }
        out.push_back({{line.begin(), line.end()}, signal / line.size()});
        cv::polylines(taken, out.back().path, false, 1, std::max(2, cvRound(scale * 1.75)));
    }
    return out;
}
} // namespace

Layers measure_layers(const Mat &linear, const Mat &grain, const Mat &dense, double px) {
    require(linear.type() == CV_64FC3 && grain.type() == CV_64FC2 && dense.type() == CV_8U &&
                dense.size() == linear.size() && grain.size() == linear.size() && px > 0 && std::isfinite(px),
            "invalid lock observations");
    using namespace layer_math;
    Layers out;
    out.shift = Mat::zeros(dense.size(), CV_32FC3);
    out.id = Mat::zeros(dense.size(), CV_32S);
    if (px < 10 || !cv::countNonZero(dense))
        return out;
    Mat edge, ink(linear.size(), CV_32F);
    cv::distanceTransform(dense, edge, cv::DIST_L2, 5);
    for (int y = 0; y < linear.rows; ++y)
        for (int x = 0; x < linear.cols; ++x) {
            V s = linear.at<V>(y, x);
            ink.at<float>(y, x) = std::log(.002 + .213 * s[0] + .715 * s[1] + .072 * s[2]);
        }
    out.major = trace(ink, grain, edge, .51 * px, 2.1 * px);
    out.minor = trace(ink, grain, edge, .14 * px, .8 * px);
    if (out.major.size() < 2 || out.major.size() >= 32768)
        return out;
    Mat borders = Mat::zeros(dense.size(), CV_32S);
    for (size_t i = 0; i < out.major.size(); ++i)
        cv::polylines(borders, out.major[i].path, false, double(i + 1), 2);
    each(
        dense.rows,
        [&](int y) {
            for (int x = 0; x < dense.cols; ++x) {
                cv::Point p(x, y);
                if (edge.at<float>(p) < .33 * px || cv::norm(grain.at<cv::Vec2d>(p)) < .35)
                    continue;
                auto normal = across(tangent(grain, p));
                int ids[2]{}, dist[2]{};
                for (int s : {0, 1}) {
                    for (int d = 1; d <= 2.55 * px; ++d) {
                        auto q = pixel(P(p) + normal * (d * (s ? 1 : -1)));
                        if (!inside(dense, q) || !dense.at<uchar>(q))
                            break;
                        int label = borders.at<int>(q);
                        if (label) {
                            ids[s] = label;
                            dist[s] = d;
                            break;
                        }
                    }
                }
                double width = (dist[0] + dist[1]) / px;
                if (!ids[0] || !ids[1] || ids[0] == ids[1] || width < .42 || width > 2.55)
                    continue;
                out.id.at<int>(p) = std::min(ids[0], ids[1]) * 32768 + std::max(ids[0], ids[1]);
                // Compress towards a shared centre. Lower both flanks to give the
                // groove depth without erasing any backing fibres or opening a part.
                double t = double(dist[0]) / (dist[0] + dist[1]);
                double lateral = std::min(.10, .078 * width) * std::sin(2 * pi * t);
                double recess = std::min(.14, .115 * width) * square(std::cos(pi * t));
                out.shift.at<cv::Vec3f>(p) = cv::Vec3f(normal.x * lateral, normal.y * lateral, recess);
            }
        },
        4);
    return out;
}
cv::Mat temple_support(const cv::Mat &hair, const cv::Mat &clear, const cv::Mat &cover, const cv::Mat &gaps,
                       double px) {
    // The semantic mask often ends in the middle of tapering hair. Follow a
    // continuous matte from a confident seed, never jump across bare skin.
    cv::Mat dist, labels, support = cv::Mat::zeros(cover.size(), CV_64F);
    cv::distanceTransform(hair == 0, dist, cv::DIST_L2, 5);
    auto eligible = (cover > .20) & (gaps < .02) & (clear != 0) & (dist < 2.25 * px);
    int count = cv::connectedComponents(eligible, labels, 8);
    std::vector<bool> live(count);
    for (int y = 0; y < cover.rows; ++y)
        for (int x = 0; x < cover.cols; ++x)
            if (hair.at<uchar>(y, x) && cover.at<double>(y, x) > .75)
                live[labels.at<int>(y, x)] = true;
    live[0] = false;
    for (int y = 0; y < cover.rows; ++y)
        for (int x = 0; x < cover.cols; ++x)
            if (live[labels.at<int>(y, x)])
                support.at<double>(y, x) =
                    cover.at<double>(y, x) * (1 - step(dist.at<float>(y, x) / px, .93, 2.25));
    return support;
}
// Outside the semantic boundary the image matte includes both the roots
// and their overhanging tips. Reserve room for tips from the dense interior.
double temple_weight(double deficit, double inward) {
    return std::sqrt(deficit) * (.25 + .75 * step(inward, -.16, .37));
}
double temple_deficit(double cover, double hidden, double opening) {
    if (opening >= .02 || cover <= hidden)
        return 0.;
    return step(cover, .32, .87) * step(cover - hidden, .03, .58);
}
} // namespace hair

namespace hair {
// Silver against skin can be brighter than the background estimated by the
// dark-hair matte. Require both neutral chroma and fine, connected texture.
cv::Mat silver_support(const cv::Mat &rgb, const cv::Mat &hair, const cv::Mat &clear, const cv::Mat &gaps,
                       double px, cv::Mat *contrast) {
    cv::Mat neutral(hair.size(), CV_64F), light(hair.size(), CV_64F), low, texture, reach;
    for (int y = 0; y < hair.rows; ++y)
        for (int x = 0; x < hair.cols; ++x) {
            V c = rgb.at<V>(y, x);
            double l = .21 * c[0] + .72 * c[1] + .07 * c[2];
            neutral.at<double>(y, x) = std::abs(c[0] - c[2]) / (.018 + l);
            light.at<double>(y, x) = std::log(.02 + l);
        }
    cv::GaussianBlur(light, low, {}, px * .098);
    cv::GaussianBlur(cv::abs(light - low), texture, {}, px * .14);
    cv::GaussianBlur(neutral, neutral, {}, px * .09);
    cv::distanceTransform(hair == 0, reach, cv::DIST_L2, 5);
    // Compare with nearby smooth, visible skin outside the uncertain fringe.
    // Normalize by sample weight so a cropped camera or background is not a black donor.
    cv::Mat donors, total;
    cv::Mat((clear != 0) & (reach > 1.2 * px) & (reach < 6.5 * px) & (texture < .051) & (gaps < .02))
        .convertTo(donors, CV_64F, 1. / 255);
    int r = cvRound(3.25 * px);
    cv::Size window(2 * r + 1, 2 * r + 1);
    cv::boxFilter(donors, total, -1, window, {-1, -1}, false, cv::BORDER_CONSTANT);
    auto local = [&](const cv::Mat &src) {
        cv::Mat avg;
        cv::boxFilter(src.mul(donors), avg, -1, window, {-1, -1}, false, cv::BORDER_CONSTANT);
        cv::divide(avg, cv::max(total, 1.), avg);
        return avg;
    };
    cv::Mat skin = local(light), warmth = local(neutral), peaks, excess;
    cv::GaussianBlur(cv::max(light - skin, 0.), peaks, {}, px * .10);
    cv::GaussianBlur(low, low, {}, px * .09);
    excess = low - skin;
    if (contrast) {
        *contrast = excess.clone();
        contrast->setTo(0, (total < .35 * px * px) | (clear == 0));
    }
    for (int y = 0; y < hair.rows; ++y)
        for (int x = 0; x < hair.cols; ++x) {
            double &chroma = neutral.at<double>(y, x);
            double achromatic = 1 - step(chroma, .28, .94);
            if (total.at<double>(y, x) < .35 * px * px) {
                chroma = achromatic * step(low.at<double>(y, x), -3.2, -2.);
                continue;
            }
            double pale = step(warmth.at<double>(y, x) - chroma, .09, .46);
            double bright = step(peaks.at<double>(y, x), .07, .31);
            double fine = step(texture.at<double>(y, x), .048, .115);
            // Individual silver threads often have brighter peaks even if
            // the mean of a salt-and-pepper patch is darker than the cheek.
            // On translucent tips the skin shows through. A sustained loss
            // of local warmth plus bright fine detail distinguishes these
            // from an isolated highlight or a texture on normally lit skin.
            double mixed = step(warmth.at<double>(y,x)-chroma,.09,.30) *
                           step(peaks.at<double>(y,x),.018,.14);
            chroma = std::max(achromatic * std::max({bright, pale, .82 * fine}), mixed);
        }
    cv::Mat mask = (clear != 0) & (gaps < .02) & (reach < 5. * px) & (texture > .031) & (neutral > .18);
    cv::Mat labels;
    std::vector<int> anchors(cv::connectedComponents(mask, labels));
    for (int y = 0; y < hair.rows; y++)
        for (int x = 0; x < hair.cols; x++)
            if (hair.at<uchar>(y, x))
                ++anchors[labels.at<int>(y, x)];
    anchors[0] = 0;
    for (int y = 0; y < hair.rows; y++)
        for (int x = 0; x < hair.cols; x++) {
            double &w = neutral.at<double>(y, x);
            w = anchors[labels.at<int>(y, x)] < .05 * px * px
                    ? 0.
                    : step(w, .17, .65) * step(texture.at<double>(y, x), .029, .086) *
                          (1. - step(reach.at<float>(y, x) / px, 3.15, 5.));
        }
    return neutral;
}
} // namespace hair
