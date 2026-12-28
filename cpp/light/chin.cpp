#include "light/chin.hpp"
#include "core/transfer.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace skin {
namespace {
double sample(const cv::Mat &a, int x, double y) {
    int row = int(y);
    double frac = y - row;
    return a.at<float>(row, x) * (1 - frac) + a.at<float>(row + 1, x) * frac;
}

double trough(const cv::Mat &luma, int x, double y, double radius) {
    return .5 * (sample(luma, x, y - radius) + sample(luma, x, y + radius)) - sample(luma, x, y);
}

void write_report(const Path &folder, const ChinBand &band, int changed, bool profile) {
    NSDictionary *page = @{
        @"offset_cm" : @(band.offset_cm),
        (profile ? @"rise_codes" : @"lift_codes") : @(band.strength),
        @"support" : @(band.support),
        @"atlas_texels" : @(changed)
    };
    auto data = [NSJSONSerialization dataWithJSONObject:page options:NSJSONWritingPrettyPrinted error:nil];
    require([data writeToFile:@((folder / "chin.json").c_str()) atomically:YES], "cannot save chin report");
}
} // namespace

ChinBand chin_band(const cv::Mat &atlas, const cv::Mat &photo, const cv::Mat &valid,
                   std::span<const cv::Point2d> jaw, double px) {
    ChinBand result{cv::Mat::zeros(atlas.size(), CV_32F)};
    if (!std::isfinite(px) || px < 10 || jaw.size() < 5)
        return result;
    cv::Mat a, b;
    // Low-pass in the direction of the line. Keep freckles, pores and
    // stubble out of the correction field.
    cv::GaussianBlur(atlas, a, {}, .16 * px, .053 * px);
    cv::GaussianBlur(photo, b, {}, .16 * px, .053 * px);
    const double flank = .23 * px;
    const int left = std::max(1, int(std::ceil(jaw.front().x)));
    const int right = std::min(atlas.cols - 2, int(jaw.back().x));
    if (right - left < 3 * px)
        return result;
    std::vector<double> curve(atlas.cols);
    size_t segment = 0;
    for (int x = left; x <= right; ++x) {
        while (segment + 2 < jaw.size() && x > jaw[segment + 1].x)
            ++segment;
        auto from = jaw[segment], to = jaw[segment + 1];
        curve[x] = std::lerp(from.y, to.y, (x - from.x) / (to.x - from.x));
    }
    std::vector<float> selected(atlas.cols);
    double best = 0;
    for (double offset = .10; offset <= .56; offset += .035) {
        std::vector<float> values(atlas.cols);
        int seen = 0, supported = 0;
        double total = 0;
        for (int x = left; x <= right; ++x) {
            double y = curve[x] + offset * px;
            int top = int(std::floor(y - flank));
            int bottom = int(std::ceil(y + flank));
            if (top < 1 || bottom >= atlas.rows - 1 || !valid.at<uchar>(top, x) ||
                !valid.at<uchar>(bottom, x) || !valid.at<uchar>(cvRound(y), x))
                continue;
            ++seen;
            double dark = trough(a, x, y, flank);
            double source = std::max(0., trough(b, x, y, flank));
            double extra = dark - source;
            if (dark < 5 || extra < 3.5)
                continue;
            ++supported;
            values[x] = float(std::min(24., extra));
            total += values[x];
        }
        if (seen < .80 * (right - left + 1) || supported < .46 * seen)
            continue;
        double score = total / seen;
        if (score > best) {
            best = score;
            result.offset_cm = offset;
            result.support = double(supported) / seen;
            selected = std::move(values);
        }
    }
    if (best < 3.0)
        return result;
    result.strength = best;
    cv::Mat row(1, atlas.cols, CV_32F, selected.data()), smooth;
    cv::GaussianBlur(row, smooth, {}, .26 * px);
    for (int x = left; x <= right; ++x) {
        double center = curve[x] + result.offset_cm * px;
        double taper = ramp(std::min(x - left, right - x) / px, 0., .6);
        int lo = std::max(0, cvRound(center - flank)), hi = std::min(atlas.rows - 1, cvRound(center + flank));
        for (int y = lo; y <= hi; ++y)
            if (valid.at<uchar>(y, x))
                result.lift.at<float>(y, x) =
                    .82 * taper * smooth.at<float>(x) * (1. - ramp(std::abs(y - center) / px, .025, .23));
    }
    return result;
}

// In profile the defect can invert polarity. A bright diagonal strip at
// the underside of the jaw gives a second edge above the real silhouette.
// Fit its direction in centimetres, rejecting rises also visible in the photo.
ChinBand profile_band(const cv::Mat &atlas, const cv::Mat &photo, const cv::Mat &valid, cv::Point2d tip,
                      int facing, double px) {
    ChinBand result{cv::Mat::zeros(atlas.size(), CV_32F)};
    if (!std::isfinite(px) || px < 10 || px > std::min(atlas.rows, atlas.cols) / 4. ||
        !(tip.x >= 0 && tip.x < atlas.cols && tip.y >= 0 && tip.y < atlas.rows) || std::abs(facing) != 1)
        return result;
    // Normalize all filters at the jaw edge so the background cannot
    // masquerade as a dark rim and the lift cannot spill onto the neck.
    cv::Mat weights;
    valid.convertTo(weights, CV_32F, 1. / 255.);
    auto blur = [&](const cv::Mat &input, double radius) {
        cv::Mat sum, n;
        cv::GaussianBlur(input.mul(weights), sum, {}, radius * px);
        cv::GaussianBlur(weights, n, {}, radius * px);
        cv::divide(sum, cv::max(n, .001), sum);
        return sum;
    };
    const auto a = blur(atlas, .075), b = blur(photo, .075);
    const double flank = .33 * px;
    const double mid = tip.x - facing * 2.65 * px;
    auto height = [&](int x, double offset, double slope) {
        return tip.y + offset * px + slope * facing * (x - mid);
    };
    double best = 0, incline = 0;
    int first = 0, last = 0;
    for (int s = 2; s <= 16; ++s) {
        for (int i = -38; i <= 2; ++i) {
            const double offset = .06 * i, slope = .05 * s;
            int seen = 0, supported = 0, lo = atlas.cols, hi = -1;
            double total = 0;
            for (int x = std::max(0, cvRound(mid - 1.95 * px));
                 x <= std::min(atlas.cols - 1, cvRound(mid + 1.95 * px)); ++x) {
                double y = height(x, offset, slope);
                if (y - flank < 1 || y + flank >= atlas.rows - 2 || !valid.at<uchar>(cvRound(y - flank), x) ||
                    !valid.at<uchar>(cvRound(y + flank), x) || !valid.at<uchar>(cvRound(y), x))
                    continue;
                ++seen;
                double rise = sample(a, x, y + flank) - sample(a, x, y - flank);
                double reference = sample(b, x, y + flank) - sample(b, x, y - flank);
                if (rise < 9 || reference > -3)
                    continue;
                ++supported;
                lo = std::min(lo, x);
                hi = std::max(hi, x);
                total += std::min(26., rise);
            }
            if (seen < 2 * px || supported < std::max(1.5 * px, .52 * seen) ||
                supported < .70 * (hi - lo + 1) || total <= best)
                continue;
            best = total;
            result.strength = total / supported;
            result.offset_cm = offset;
            result.support = double(supported) / seen;
            incline = slope;
            first = lo;
            last = hi;
        }
    }
    if (!best)
        return result;
    // Restore the local skin level sampled inwards from the ridge. Keep
    // the fine residual, including pores. Let Unreal shade the contour.
    result.target = cv::Mat::zeros(atlas.size(), CV_32F);
    result.weight = cv::Mat::zeros(atlas.size(), CV_32F);
    auto local = blur(atlas, .35);
    for (int x = std::max(0, first - cvRound(px)); x <= std::min(atlas.cols - 1, last + cvRound(px)); ++x) {
        double y0 = height(x, result.offset_cm, incline);
        double anchor = y0 - 1.22 * px;
        if (anchor < 1 || anchor >= atlas.rows - 2 || !valid.at<uchar>(cvRound(anchor), x))
            continue;
        double base = sample(local, x, anchor);
        double taper = 1. - ramp(std::max({0, first - x, x - last}) / px, .08, .96);
        for (int y = std::max(0, cvRound(y0 - 1.25 * px));
             y <= std::min(atlas.rows - 1, cvRound(y0 + 1.35 * px)); ++y) {
            if (!valid.at<uchar>(y, x))
                continue;
            double d = (y - y0) / px;
            double weight = taper * ramp(d, -1.24, -.56) * (1. - ramp(d, .70, 1.34));
            result.target.at<float>(y, x) = base;
            result.weight.at<float>(y, x) = weight;
            result.lift.at<float>(y, x) = weight * std::clamp(base - a.at<float>(y, x), -24., 16.);
        }
    }
    return result;
}

// A reviewed stroke can recover a line also visible in the original, where
// the automatic test cannot separate a photographic fold from excess shadow.
ChinBand traced_band(const cv::Mat &atlas, const cv::Mat &photo, const cv::Mat &valid, NSDictionary *patch,
                     double px) {
    ChinBand result{cv::Mat::zeros(atlas.size(), CV_32F)};
    NSArray *nodes = patch[@"points"];
    require([nodes isKindOfClass:NSArray.class] && nodes.count >= 2 &&
                [patch[@"stroke"] isKindOfClass:NSNumber.class],
            "expected stroke width and points");
    int width = [patch[@"stroke"] intValue];
    require(width >= 1 && width <= 2 * px, "stroke must be at most 2 cm wide");
    std::vector<cv::Point> line;
    for (id node in nodes) {
        require([node isKindOfClass:NSArray.class] && [node count] == 2 &&
                    [node[0] isKindOfClass:NSNumber.class] && [node[1] isKindOfClass:NSNumber.class],
                "expected a pair of photo coordinates");
        double x = [node[0] doubleValue], y = [node[1] doubleValue];
        require(x >= 0 && x < atlas.cols && y >= 0 && y < atlas.rows, "stroke outside photo");
        line.emplace_back(cvRound(x), cvRound(y));
    }
    cv::Mat mask = cv::Mat::zeros(atlas.size(), CV_8U), feather, smooth, repaired, delta;
    cv::polylines(mask, line, false, cv::Scalar(255), width, cv::LINE_8);
    cv::bitwise_and(mask, valid, mask);
    require(cv::countNonZero(mask) > 0, "stroke misses visible skin");
    mask.convertTo(feather, CV_32F, 1. / 255.);
    cv::GaussianBlur(feather, feather, {}, .13 * px);
    // Inpaint only the smooth luminance. The resulting lift leaves the
    // original high-frequency stubble and chroma in the atlas.
    cv::GaussianBlur(atlas, smooth, {}, .07 * px);
    smooth.convertTo(smooth, CV_8U);
    cv::inpaint(smooth, mask, repaired, std::max(2., .2 * px), cv::INPAINT_NS);
    cv::subtract(repaired, smooth, delta, {}, CV_32F);
    cv::GaussianBlur(delta, delta, {}, .095 * px);
    cv::max(delta, 0., delta);
    // Optionally use the actual rendered brightness residual as additional
    // evidence. The matched Studio grid is supplied explicitly.
    if (patch[@"studio"]) {
        require([patch[@"studio"] isKindOfClass:NSString.class], "expected Studio image path");
        auto lit = cv::imread([patch[@"studio"] UTF8String], cv::IMREAD_GRAYSCALE);
        require(!lit.empty() && lit.size() == photo.size(), "Studio image must match the front grid");
        cv::Mat residual;
        cv::subtract(photo, lit, residual, {}, CV_32F);
        cv::GaussianBlur(residual, residual, {}, .18 * px, .095 * px);
        cv::min(cv::max(residual, 0.), 32., residual);
        delta = .55 * delta + .45 * residual;
    }
    cv::min(delta, 24., delta);
    result.lift = delta.mul(feather);
    result.lift.setTo(0, valid == 0);
    result.strength = cv::mean(result.lift, mask)[0];
    return result;
}

int repair_chin(const StageContext &ctx, const Mesh &mesh, const Layout &layout, const Camera &cam,
                const Doubles &points, NSDictionary *view, Bytes &rgb, const Path &report,
                NSDictionary *patch, bool profile) {
    auto start = Clock::now();
    std::vector<cv::Point2d> jaw;
    cv::Point2d tip(-1, -1);
    int facing = 0;
    if (!patch) {
        NSArray *marks = view[@"places"][@"marks"][@"at"];
        if ([marks isKindOfClass:NSArray.class] && marks.count == 106) {
            if (profile) {
                for (int index : {0, 1, 17}) {
                    id node = marks[index];
                    require([node isKindOfClass:NSArray.class] && [node count] == 2 &&
                                [node[0] isKindOfClass:NSNumber.class] &&
                                [node[1] isKindOfClass:NSNumber.class],
                            "invalid side jaw landmark");
                }
                tip = {[marks[0][0] doubleValue], [marks[0][1] doubleValue]};
                double shift = tip.x - .5 * ([marks[1][0] doubleValue] + [marks[17][0] doubleValue]);
                if (std::abs(shift) > .04 * cam.width)
                    facing = shift > 0 ? 1 : -1;
            } else
                for (int index : {4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20}) {
                    id value = marks[index];
                    if (![value isKindOfClass:NSArray.class] || [value count] != 2 ||
                        ![value[0] isKindOfClass:NSNumber.class] ||
                        ![value[1] isKindOfClass:NSNumber.class]) {
                        jaw.clear();
                        break;
                    }
                    cv::Point2d p([value[0] doubleValue], [value[1] doubleValue]);
                    if (!(p.x >= 0 && p.y >= 0 && p.x < cam.width && p.y < cam.height &&
                          (jaw.empty() || p.x > jaw.back().x))) {
                        jaw.clear();
                        break;
                    }
                    jaw.push_back(p);
                }
        }
        if (jaw.empty() && !facing && report.empty()) {
            record(ctx, profile ? "chin.profile" : "chin.shadow", start);
            return 0;
        }
    }

    const int w = cam.width, h = cam.height, size = layout.size;
    auto source = image(input_path(ctx.home, view[@"photo"]), w, h);
    auto labels = image(input_path(ctx.home, view[@"areas"]), w, h, 1);
    Doubles depth, weights;
    std::vector<int64_t> faces;
    match::raster(ctx, cam, mesh, points, depth, &faces, &weights);
    cv::Mat uv(h, w, CV_32FC2, cv::Scalar(-1, -1)), valid(h, w, CV_8U, cv::Scalar(0));
    for (int i = 0; i < w * h; ++i) {
        auto face = faces[i];
        if (face < 0 || mesh.kinds[face] != Head || labels[i] != 1)
            continue;
        cv::Vec2f coord{};
        for (int j = 0; j < 3; ++j)
            for (int axis = 0; axis < 2; ++axis)
                coord[axis] += mesh.uv[6 * face + 2 * j + axis] * weights[3 * i + j];
        uv.ptr<cv::Vec2f>()[i] = coord * size - cv::Vec2f(.5, .5);
        valid.data[i] = 255;
    }
    if (!profile)
        cv::erode(valid, valid, cv::getStructuringElement(cv::MORPH_ELLIPSE, {11, 11}));
    cv::Mat projected, a, b;
    cv::Mat atlas(size, size, CV_8UC3, rgb.data()), photo(h, w, CV_8UC3, source.data());
    cv::remap(atlas, projected, uv, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    cv::cvtColor(projected, a, cv::COLOR_RGB2GRAY);
    cv::cvtColor(photo, b, cv::COLOR_RGB2GRAY);
    a.convertTo(a, CV_32F);
    b.convertTo(b, CV_32F);
    double px = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6, cam.at[2] - 172);
    auto band = profile ? profile_band(a, b, valid, tip, facing, px)
                : patch ? traced_band(a, b, valid, patch, px)
                        : chin_band(a, b, valid, jaw, px);
    int changed = 0;
    if (band.strength > 0) {
        auto normals = match::normals(points, mesh);
        const auto &lut = srgb::table();
        Floats correction(layout.count()), tone;
        if (profile) {
            require(mesh.twins.size() == points.size() / 3, "missing profile twin map");
            tone.resize(layout.count());
            for (int i = 0; i < layout.count(); ++i) {
                auto p = rgb.data() + 3 * layout.hits[i];
                tone[i] = .299 * p[0] + .587 * p[1] + .114 * p[2];
            }
            tone = layout.soft(ctx, tone, layout.density(mesh, points), .036);
        }
        // The single profile also supplies the far side in skin and coat.
        // Only adjust a twin whose own local tone confirms the same error.
        for (int twin = 0; twin <= int(profile); ++twin) {
            auto surface = layout.surface(ctx, mesh, points, normals, twin ? &mesh.twins : nullptr);
            Doubles xy, z;
            match::project(cam, surface.at, xy, z);
            for (int i = 0; i < layout.count(); ++i) {
                if (!std::isfinite(xy[2 * i]) || !std::isfinite(xy[2 * i + 1]) || !std::isfinite(z[i]))
                    continue;
                int x = cvRound(xy[2 * i]), y = cvRound(xy[2 * i + 1]);
                if (x < 0 || x >= w || y < 0 || y >= h || !valid.at<uchar>(y, x) ||
                    std::abs(depth[y * w + x] - z[i]) > .08 + 1.4 * z[i] / cam.zoom)
                    continue;
                float delta = band.lift.at<float>(y, x);
                if (profile) {
                    float weight = band.weight.at<float>(y, x);
                    if (!weight || (twin && correction[i] != 0))
                        continue;
                    float residual = band.target.at<float>(y, x) - tone[i];
                    if (twin && residual * delta <= 0)
                        continue;
                    float estimate = weight * std::clamp(residual, -24.f, 16.f);
                    delta =
                        twin ? std::copysign(std::min(std::abs(estimate), std::abs(delta)), delta) : estimate;
                }
                correction[i] = delta;
            }
        }
        if (profile) {
            // Near the silhouette a single camera pixel can span many texels.
            // Feather within the visible footprint to avoid a new line head-on.
            auto smooth = layout.soft(ctx, correction, layout.density(mesh, points), .115);
            for (int i = 0; i < layout.count(); ++i) {
                float &v = correction[i];
                if (v != 0)
                    v = .33f * v + .67f * smooth[i];
            }
        }
        for (float d : correction)
            changed += std::abs(d) >= .5;
        // Donors include padding around islands. Apply the identical update
        // there so that texture filtering cannot produce a seam at the edge.
        each(size * size, [&](int i) {
            float delta = correction[layout.donor[i]];
            if (std::abs(delta) < .5f)
                return;
            auto *p = rgb.data() + 3 * i;
            float lum = .299 * p[0] + .587 * p[1] + .114 * p[2];
            int code = std::clamp(cvRound(lum), 0, 255);
            int goal = std::clamp(cvRound(lum + delta), 0, 255);
            double gain = std::clamp(lut[goal] / std::max(.0001, lut[code]), profile ? .65 : 1., 1.55);
            for (int j = 0; j < 3; ++j) {
                double linear = std::min(1., lut[p[j]] * gain);
                double encoded =
                    linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1. / 2.4) - .055;
                p[j] = cv::saturate_cast<uchar>(255 * encoded);
            }
        });
    }
    if (!report.empty()) {
        save(report / "unlit.png", w, h, projected.data);
        cv::remap(atlas, projected, uv, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        save(report / "repaired-unlit.png", w, h, projected.data);
        cv::Mat visible_lift;
        band.lift.convertTo(visible_lift, CV_8U, 10);
        if (profile) {
            cv::Mat lower;
            band.lift.convertTo(lower, CV_8U, -10);
            require(cv::imwrite((report / "lower.png").string(), lower), "cannot save chin suppression");
        }
        require(cv::imwrite((report / "lift.png").string(), visible_lift), "cannot save chin mask");
        write_report(report, band, changed, profile);
    }
    std::printf("chin %s: %d atlas texels, offset %.2f cm, support %.0f%%\n", profile ? "profile" : "shadow",
                changed, band.offset_cm, 100 * band.support);
    record(ctx, profile ? "chin.profile" : "chin.shadow", start);
    return changed;
}
} // namespace skin
