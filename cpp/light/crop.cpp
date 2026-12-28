#include "light/crop.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace skin {
void expose_cropped_scalp(const StageContext &ctx, NSDictionary *places, const Camera &cam,
                          Photograph &photo) {
    auto started = Clock::now();
    NSArray *marks = places[@"marks"][@"at"];
    if (marks.count != 106)
        return;
    NSDictionary *recipe = json(ctx.home / "recipe.json");
    if (![recipe[@"hair_traits"][@"crop_mm"] isKindOfClass:NSNumber.class])
        return;

    const int w = cam.width, h = cam.height;
    const double px = photo.scale;
    const double brow = std::min([marks[46][1] doubleValue], [marks[100][1] doubleValue]);
    const bool profile = std::abs(cam.at[0]) > std::abs(cam.at[1]);
    const double sign = cam.at[0] > 0 ? 1. : -1.;
    NSArray *ear = places[sign > 0 ? @"ear_l" : @"ear_r"][@"at"];
    double rear = -INFINITY, low = 0;
    for (NSArray *point in ear) {
        rear = std::max(rear, sign * [point[0] doubleValue]);
        low = std::max(low, [point[1] doubleValue]);
    }
    auto valid_ear = feature_patch(places, w, h, true);
    cv::Mat region(h, w, CV_8U, cv::Scalar(0)), donors = region.clone();
    cv::Mat rgb(h, w, CV_64FC3, photo.linear.data());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            unsigned area = photo.clean[i];
            bool cap = y < brow - .60 * px;
            bool side = profile && ear.count && y < low + .68 * px && sign * x > rear - .45 * px;
            if ((cap || side) && (area == 1 || area == 2) && !valid_ear[i]) {
                region.data[i] = 255;
                auto tone = rgb.ptr<cv::Vec3d>()[i];
                // Reject dark strands and warm rim contamination below; the
                // light envelope comes from the gaps between short fibres.
                donors.data[i] = 255;
                if (side && y > brow && sign * x < rear + 1.3 * px &&
                    (tone[0] - tone[1]) / (.03 + tone[0]) > .46)
                    donors.data[i] = 0;
            }
        }
    if (!cv::countNonZero(donors))
        return;
    cv::Mat top, envelope, domain, local, samples;
    cv::Mat src = rgb.clone();
    src.setTo(cv::Scalar(), donors == 0);
    int radius = std::max(1, cvRound(.13 * px));
    auto neighbourhood = cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * radius + 1, 2 * radius + 1});
    cv::dilate(src, top, neighbourhood);
    donors.convertTo(samples, CV_64F, 1. / 255.);
    cv::GaussianBlur(src, local, {}, .12 * px);
    cv::GaussianBlur(samples, samples, {}, .12 * px);
    cv::dilate(donors, domain, neighbourhood);
    top.setTo(cv::Scalar(), region == 0);
    domain.setTo(0, region == 0);
    domain.convertTo(domain, CV_64F, 1. / 255.);
    cv::GaussianBlur(top, envelope, {}, .32 * px);
    cv::GaussianBlur(domain, domain, {}, .32 * px);
    cv::Mat inside;
    cv::distanceTransform(region, inside, cv::DIST_L2, 5);
    for (int i = 0; i < w * h; ++i) {
        if (!region.data[i] || domain.ptr<double>()[i] < .2)
            continue;
        auto &value = rgb.ptr<cv::Vec3d>()[i];
        auto skin = envelope.ptr<cv::Vec3d>()[i] / domain.ptr<double>()[i];
        double weight = .96 * ramp(inside.ptr<float>()[i], 1.5, .46 * px);
        if (photo.clean[i] == 2) {
            if (weight < .28)
                continue;
            photo.clean[i] = 1;
            weight = std::max(weight, .83);
        }
        // Blend the exposed-skin estimate with the local diffuse tone.
        // Preserving half the low-frequency pigment prevents a pale patch
        // where the filtered scalp meets the darker shaved nape.
        double support = samples.ptr<double>()[i];
        if (support > .21)
            skin = .48 * skin + (.52 / support) * local.ptr<cv::Vec3d>()[i];
        int x = i % w, y = i / w;
        bool behind = profile && ear.count && y > brow && sign * x > rear - .45 * px;
        if (!behind && photo.clean[i] == 1)
            weight *= .67;
        value = value * (1. - weight) + skin * weight;
    }
    record(ctx, "crop.exposed_skin", started);
}
} // namespace skin

namespace skin {
int retain_cropped_skin(const StageContext &ctx, const Mesh &mesh, const Layout &layout, const Stand &stand,
                        const Bytes &source, Bytes &target, const Path &mask) {
    auto start = Clock::now();
    NSDictionary *page = photos(ctx.home), *cameras = json(ctx.home / "shape/cameras.json");
    require(source.size() == target.size() && source.size() == size_t(3) * layout.size * layout.size,
            "incorrect cropped skin atlas dimensions");
    Floats confidence(layout.count()), ear_confidence(layout.count());
    for (NSString *view in @[ @"front", @"side" ]) {
        if (!cameras[view] || !page[view])
            continue;
        auto cam = match::camera(cameras[view]);
        auto p = stand.person(ctx.home, view.UTF8String, mesh);
        auto surface = layout.surface(ctx, mesh, p, match::normals(p, mesh), nullptr);
        auto labels = image(input_path(ctx.home, page[view][@"areas"]), cam.width, cam.height, 1);
        double px = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6, cam.at[2] - 172);
        cv::Mat area(cam.height, cam.width, CV_8U, labels.data()), dist, screen;
        cv::distanceTransform(area != 2, dist, cv::DIST_L2, 5);
        NSDictionary *places = page[view][@"places"];
        NSArray *marks = places[@"marks"][@"at"];
        if (marks.count != 106)
            continue;
        double brow = std::min([marks[46][1] doubleValue], [marks[100][1] doubleValue]);
        bool profile = [view isEqualToString:@"side"];
        double side = cam.at[0] > 0 ? 1. : -1.;
        NSArray *ear = places[side > 0 ? @"ear_l" : @"ear_r"][@"at"];
        double rear = -INFINITY, bottom = 0., top = cam.height;
        for (NSArray *point in ear) {
            rear = std::max(rear, side * [point[0] doubleValue]);
            bottom = std::max(bottom, [point[1] doubleValue]);
            top = std::min(top, [point[1] doubleValue]);
        }
        Doubles xy, z, depth;
        match::project(cam, surface.at, xy, z);
        match::raster(ctx, cam, mesh, p, depth);
        each(layout.count(), [&](int i) {
            double u = xy[2 * i], v = xy[2 * i + 1];
            if (!(u >= 1 && u < cam.width - 1 && v >= 1 && v < cam.height - 1))
                return;
            int x = cvRound(u), y = cvRound(v), j = y * cam.width + x;
            if (std::abs(depth[j] - z[i]) > .12 + 1.5 * z[i] / cam.zoom)
                return;
            double hair = (1. - ramp(dist.at<float>(y, x), .18 * px, 1.08 * px)) *
                          (1. - ramp(v, brow - .61 * px, brow + .35 * px));
            if (profile && ear.count) {
                double back = side * u - rear;
                double behind = ramp(back, -.35 * px, .95 * px) *
                                (1. - ramp(v, bottom - .25 * px, bottom + 1.35 * px)) *
                                ramp(v, top - 1.55 * px, top + .12 * px);
                ear_confidence[i] = std::max(ear_confidence[i], float(behind));
            }
            confidence[i] = std::max(confidence[i], float(hair));
        });
    }
    cv::Mat broad;
    cv::Mat a(layout.size, layout.size, CV_8UC3, const_cast<unsigned char *>(source.data()));
    cv::Mat b(layout.size, layout.size, CV_8UC3, target.data());
    cv::subtract(a, b, broad, {}, CV_32F);
    // Remove the broad tint introduced by switching atlases at the rear
    // ear. Keep only the local correction in that zone, where a shade
    // boundary is more conspicuous than a small exposure mismatch.
    cv::GaussianBlur(broad, broad, {}, .014 * layout.size);
    float *values = confidence.data();
    int changed = 0;
    for (int i = 0; i < layout.count(); ++i)
        changed += std::max(values[i], ear_confidence[i]) > .01f;
    Bytes evidence(mask.empty() ? 0 : size_t(layout.size) * layout.size);
    each(layout.size * layout.size, [&](int i) {
        int donor = layout.donor[i];
        float scalp = values[donor], ear = ear_confidence[donor], w = std::max(scalp, ear);
        auto bias = broad.ptr<cv::Vec3f>()[i];
        for (int j = 0; j < 3; ++j) {
            float change = w * (float(source[3 * i + j]) - target[3 * i + j]);
            target[3 * i + j] = cv::saturate_cast<uchar>(target[3 * i + j] + change - .85f * ear * bias[j]);
        }
        if (!evidence.empty())
            evidence[i] = cv::saturate_cast<uchar>(255 * w);
    });
    if (!mask.empty()) {
        require(cv::imwrite(mask.string(), cv::Mat(layout.size, layout.size, CV_8U, evidence.data())),
                "cannot save cropped skin ownership");
    }
    record(ctx, "crop.retain", start);
    return changed;
}
} // namespace skin
