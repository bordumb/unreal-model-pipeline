// Separate localized colour discontinuities in the chest texture from broad differences in lighting.
#include "light/shoulder.hpp"
#include <opencv2/imgproc.hpp>

namespace skin {
using Pixel = cv::Vec3f;
Shoulder shoulder_error(const cv::Mat &source, const cv::Mat &studio, const cv::Mat &unlit,
                        const cv::Mat &valid, double px) {
    Shoulder result;
    result.delta = cv::Mat::zeros(valid.size(), CV_32FC3);
    result.pixels = cv::countNonZero(valid);
    if (result.pixels < 5 * px * px)
        return result;
    cv::Mat distance;
    cv::distanceTransform(valid, distance, cv::DIST_L2, 5);
    auto blur = [&](const cv::Mat &m, double cm) {
        cv::Mat b;
        cv::GaussianBlur(m, b, {}, std::max(.65, cm * px));
        return b;
    };
    auto rect = cv::boundingRect(valid);
    cv::Mat mask, weight;
    valid(rect).convertTo(mask, CV_32F, 1. / 255);
    cv::merge(std::vector<cv::Mat>{mask, mask, mask}, weight);
    cv::Mat fine = blur(weight, .062) + cv::Scalar::all(.00001);
    cv::Mat wide = blur(weight, 2.1) + cv::Scalar::all(.00001);
    auto detail = [&](const cv::Mat &img) {
        cv::Mat a;
        img(rect).convertTo(a, CV_32FC3);
        a = a.mul(weight);
        cv::Mat smooth = blur(a, .062) / fine, base = blur(a, 2.1) / wide;
        return cv::Mat(smooth - base);
    };
    auto photo = detail(source), render = detail(studio), texture = detail(unlit);
    // Pool evidence across channels and neighbouring texels. Channel-wise vetoes
    // would leave coloured fringes where the signed residual crosses zero.
    cv::Mat agreement;
    cv::transform((render - photo).mul(texture), agreement, cv::Matx13f(.333f, .333f, .334f));
    cv::max(agreement, 0, agreement);
    cv::min(agreement, 64, agreement);
    agreement = blur(agreement, .23);
    Doubles peaks;
    int curves = 0;
    auto lum = [](Pixel c) { return c.dot(Pixel(.299, .587, .114)); };
    for (int y = 0; y < rect.height; ++y)
        for (int x = 0; x < rect.width; ++x) {
            cv::Point q(x, y), p = q + rect.tl();
            float fade = std::clamp(float(distance.at<float>(p) / px - .08) * 2, 0.f, 1.f);
            if (!fade)
                continue;
            auto a = photo.at<Pixel>(q), b = render.at<Pixel>(q), u = texture.at<Pixel>(q);
            // Keep the broad light field. Undo a coloured line only where it also
            // exists unlit. Allow small recovery of an observed missing crease.
            Pixel d = a - b;
            float dy = lum(d);
            float common = std::clamp(-u.dot(d) / 33.f, 0.f, 1.f);
            float edge = std::clamp((-lum(a) - 2.f) / 6.f, 0.f, 1.f);
            if (fade > .8) {
                peaks.push_back(std::sqrt(common * d.dot(d) / 3));
                if (edge > .4) {
                    result.sourceCurve -= lum(a);
                    result.renderCurve -= lum(b);
                    ++curves;
                }
            }
            for (int c = 0; c < 3; ++c) {
                float strength = std::clamp(agreement.at<float>(q) / 9.f, 0.f, 1.f);
                float line = d[c] * strength;
                float crease = std::clamp(dy, -8.f, 0.f) * edge * (1 - strength);
                result.delta.at<Pixel>(p)[c] = fade * (.86f * line + .83f * crease);
            }
            // Limit the full RGB vector together. Independent clipping left
            // a yellow streak on the strongest blue-channel corrections.
            auto &offset = result.delta.at<Pixel>(p);
            offset *= 46. / std::max(46., cv::norm(offset));
        }
    if (curves) {
        result.sourceCurve /= curves;
        result.renderCurve /= curves;
    }
    if (!peaks.empty())
        result.stripe = percentile(peaks, .98);
    if (result.stripe < 4)
        result.delta.setTo(0);
    return result;
}

// The same deltoid crosses two UV atlases. Include a narrow strip on the arm
// side of the visible head material, without following it down the whole torso.
cv::Mat shoulder_domain(const cv::Mat &valid, const cv::Mat &material, double px) {
    cv::Mat upper = valid & (material == Head);
    if (!cv::countNonZero(upper))
        return upper;
    cv::Mat distance;
    cv::distanceTransform(upper == 0, distance, cv::DIST_L2, 5);
    return upper | (valid & (material == Body) & (distance <= 4.0 * px));
}

int correct_shoulder(const StageContext &ctx, const Mesh &mesh, const Layout &head, const Layout &body,
                     const Stand &stand, const Camera &cam, const Doubles &points, NSDictionary *view,
                     Bytes &rgb, Bytes &torso, const cv::Mat &studio, const Path &report,
                     cv::Mat *footprint) {
    auto start = Clock::now();
    int w = cam.width, h = cam.height, size = head.size;
    require(head.part == Head && body.part == Body && body.size == size && torso.size() == rgb.size() &&
                rgb.size() == size_t(3 * size * size) && studio.size() == cv::Size(w, h) &&
                studio.type() == CV_8UC3,
            "bad shoulder grids");
    auto src = image(input_path(ctx.home, view[@"photo"]), w, h);
    auto labels = image(input_path(ctx.home, view[@"areas"]), w, h, 1);
    cv::Mat photo(h, w, CV_8UC3, src.data());
    cv::Mat material(h, w, CV_8U, cv::Scalar(255));
    Doubles depth, weights;
    std::vector<int64_t> faces;
    match::raster(ctx, cam, mesh, points, depth, &faces, &weights);
    cv::Mat uv(h, w, CV_32FC2, cv::Scalar(-1, -1)), valid = cv::Mat::zeros(h, w, CV_8U);
    // Select the visible lateral upper torso in body coordinates, never the face, neck or background.
    double sign = cam.at[0] < 0 ? -1 : 1;
    double px = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6, cam.at[2] - 172);
    for (int i = 0; i < w * h; ++i) {
        auto f = faces[i];
        if (f < 0 || (mesh.kinds[f] != Head && mesh.kinds[f] != Body) || labels[i] != 1)
            continue;
        material.data[i] = mesh.kinds[f];
        cv::Vec2f coord{};
        RGB v{};
        for (int j = 0; j < 3; ++j) {
            double t = weights[3 * i + j];
            for (int k = 0; k < 2; ++k)
                coord[k] += mesh.uv[6 * f + 2 * j + k] * t;
            for (int k = 0; k < 3; ++k)
                v[k] += points[3 * mesh.faces[3 * f + j] + k] * t;
        }
        auto pos = stand.there(v);
        uv.ptr<cv::Vec2f>()[i] = coord * size - cv::Vec2f(.5, .5);
        if (sign * pos[0] > 3.5 * stand.scale && pos[2] > stand.end[2] - 39 * stand.scale &&
            pos[2] < stand.end[2] - 11 * stand.scale)
            valid.data[i] = 255;
    }
    valid = shoulder_domain(valid, material, px);
    auto project_atlas = [&] {
        cv::Mat out, lower;
        cv::remap(cv::Mat(size, size, CV_8UC3, rgb.data()), out, uv, {}, cv::INTER_LINEAR);
        cv::remap(cv::Mat(size, size, CV_8UC3, torso.data()), lower, uv, {}, cv::INTER_LINEAR);
        lower.copyTo(out, material == Body);
        return out;
    };
    auto projected = project_atlas();
    if (footprint)
        *footprint = valid;
    auto fit = shoulder_error(photo, studio, projected, valid, px);
    int changed = 0, upperChanged = 0;
    if (fit.stripe >= 4) {
        auto normals = match::normals(points, mesh);
        auto repair = [&](const Layout &layout, Bytes &pixels) {
            auto surface = layout.surface(ctx, mesh, points, normals, nullptr);
            Doubles xy, z;
            match::project(cam, surface.at, xy, z);
            std::vector<Pixel> shifts(layout.count());
            for (int i = 0; i < layout.count(); ++i) {
                if (!(z[i] > 0 && xy[2 * i] >= 0 && xy[2 * i] < w - 1 && xy[2 * i + 1] >= 0 &&
                      xy[2 * i + 1] < h - 1))
                    continue;
                int x = cvRound(xy[2 * i]), y = cvRound(xy[2 * i + 1]);
                if (!valid.at<uchar>(y, x) || material.at<uchar>(y, x) != layout.part ||
                    std::abs(depth[y * w + x] - z[i]) > .08 + 1.4 * z[i] / cam.zoom)
                    continue;
                float u = xy[2 * i], v = xy[2 * i + 1];
                int a = int(u), b = int(v);
                u -= a;
                v -= b;
                auto row = [&](int j) {
                    return fit.delta.at<Pixel>(j, a) * (1 - u) + fit.delta.at<Pixel>(j, a + 1) * u;
                };
                shifts[i] = row(b) * (1 - v) + row(b + 1) * v;
                if (shifts[i].dot(shifts[i]) >= .75)
                    ++changed;
            }
            for (int i = 0; i < size * size; ++i) {
                Pixel d = shifts[layout.donor[i]];
                for (int c = 0; c < 3; ++c)
                    pixels[3 * i + c] = cv::saturate_cast<uchar>(pixels[3 * i + c] + d[c]);
            }
        };
        repair(head, rgb);
        upperChanged = changed;
        repair(body, torso);
    }
    if (!report.empty()) {
        save(report / "candidate-body.png", size, size, torso.data());
        save(report / "candidate-unlit.png", w, h, project_atlas().data);
        save(report / "unlit.png", w, h, projected.data);
        save(report / "candidate-skin.png", size, size, rgb.data());
        cv::Mat display;
        fit.delta.convertTo(display, CV_8UC3, 6, 128);
        display.setTo(cv::Scalar::all(25), valid == 0);
        save(report / "correction.png", w, h, display.data);
        if (fit.pixels) {
            auto box = cv::boundingRect(valid);
            cv::Mat sheet;
            cv::hconcat(std::vector<cv::Mat>{photo(box), studio(box), projected(box), display(box)}, sheet);
            cv::copyMakeBorder(sheet, sheet, 30, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(25));
            int k = 0;
            for (auto label : {"Original", "Studio", "Unlit", "Proposed RGB delta"})
                cv::putText(sheet, label, {k++ * box.width + 5, 21}, cv::FONT_HERSHEY_SIMPLEX, .52,
                            cv::Scalar::all(240));
            save(report / "shoulder.png", sheet.cols, sheet.rows, sheet.data);
        }
        cv::FileStorage log((report / "metrics.json").string(), cv::FileStorage::WRITE);
        require(log.isOpened(), "cannot write shoulder report");
        log << "pixels" << fit.pixels << "unlit_confirmed_error_p98" << fit.stripe << "reference_crease"
            << fit.sourceCurve << "studio_crease" << fit.renderCurve << "candidate_texels" << changed
            << "candidate_head_texels" << upperChanged << "candidate_body_texels" << changed - upperChanged
            << "visible_body_pixels" << cv::countNonZero(valid & (material == Body));
    }
    printf("shoulder: %d pixels, unlit-confirmed p98 %.2f, crease original %.2f studio %.2f, %d texels\n",
           fit.pixels, fit.stripe, fit.sourceCurve, fit.renderCurve, changed);
    record(ctx, "coat.shoulder", start);
    return changed;
}
} // namespace skin
