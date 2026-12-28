// Pre-render ("one-shot") offline audit of matting, skin maps, roughness and 3D wearer+groom fit.
#include "hair/layers.hpp"
#include "hair/coils.hpp"
#include "photos/fringe.hpp"
#include "core/images.hpp"
#include "core/masks.hpp"
#include "core/transfer.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace hair;
using cv::Mat;
namespace fs = std::filesystem;

constexpr int Super = 2;


// Measure visible tubes on the posed surface. An opaque skin texture or
// a dark wall can conceal missing geometry in a conventional mask test.
NSDictionary *coil_coverage(const Photo &v, const Mat &frame, const Mat &strands,
                            Mat gaps, double eye_y, const Mat &guard, Path out) {
    Mat transition = coil_transition(v.colour, v.hair, (v.area == 1) & v.clear, v.near, gaps);
    Mat inside, outside, local;
    cv::distanceTransform(v.hair != 0, inside, cv::DIST_L2, 5);
    cv::distanceTransform(v.hair == 0, outside, cv::DIST_L2, 5);
    cv::GaussianBlur(strands, local, {}, .20 * v.near);
    Mat eligible = (v.clear != 0) & (guard > .25 * v.near);
    int end = std::clamp(cvRound(eye_y), 0, v.h);
    if (end < v.h)
        eligible.rowRange(end, v.h).setTo(0);
    Mat core = eligible & (inside > .45 * v.near) & (gaps < .02);
    Mat thin = core & (local < .65);
    Mat spill = Mat::zeros(frame.size(), CV_8U);
    Mat fringe = spill.clone();
    if (!transition.empty()) {
        Mat band = eligible & (outside > .12 * v.near) & (outside < 3. * v.near);
        Mat distance;
        cv::distanceTransform(transition < .10, distance, cv::DIST_L2, 5);
        spill = band & (distance > .22 * v.near) & (local > .35);
        fringe = band & (transition > .60) & (local < .25);
    }
    Mat components, stats, centres;
    int labels = cv::connectedComponentsWithStats(thin, components, stats, centres);
    int largest = 0;
    for (int i = 1; i < labels; ++i)
        largest = std::max(largest, stats.at<int>(i, cv::CC_STAT_AREA));
    Mat annotated = frame.clone(), density;
    annotated.setTo(cv::Scalar(38, 48, 230), thin);
    annotated.setTo(cv::Scalar(245, 142, 40), spill);
    annotated.setTo(cv::Scalar(0, 206, 255), fringe);
    local.convertTo(density, CV_8U, 255.);
    cv::cvtColor(density, density, cv::COLOR_GRAY2BGR);
    Mat panel(v.h + 42, 3 * v.w, CV_8UC3, cv::Scalar(26, 25, 24));
    auto draw = [&](int k, const Mat &image, const std::string &title) {
        image.copyTo(panel(cv::Rect(k * v.w, 42, v.w, v.h)));
        cv::putText(panel, title, {k * v.w + 9, 27}, cv::FONT_HERSHEY_SIMPLEX,
                    std::min(.60, v.w / 1220.), {240, 240, 240}, 1, cv::LINE_AA);
    };
    draw(0, frame, v.name + " / Original");
    draw(1, density, "Projected curl coverage / white = covered");
    draw(2, annotated, "Red: thin core    Gold: weak fringe    Blue: overreach");
    require(cv::imwrite((out / ("coils_" + v.name + ".png")).string(), panel),
            "cannot write curl coverage");
    double area = v.near * v.near;
    return @{@"core_px": @(cv::countNonZero(core)),
             @"mean_cover": cv::countNonZero(core) ? @(cv::mean(strands, core)[0]) : NSNull.null,
             @"thin_cm2": @(cv::countNonZero(thin) / area),
             @"largest_thin_cm2": @(largest / area),
             @"weak_fringe_cm2": @(cv::countNonZero(fringe) / area),
             @"overreach_cm2": @(cv::countNonZero(spill) / area),
             @"contrast_available": @(!transition.empty())};
}

struct PackedGroom {
    Mesh mesh;
    D points;
    std::vector<std::array<float, 3>> face_pigment;
    int total_tubes = 0;
    int bright_blocker_tubes = 0;
};

void load_glb(PackedGroom &g, const Stand &stand, const Path &file, bool check_blockers) {
    if (!fs::is_regular_file(file))
        return;
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t header[5]{};
    in.read(reinterpret_cast<char *>(header), sizeof header);
    require(header[0] == 0x46546c67 && header[1] == 2 && header[2] == fs::file_size(file) &&
                header[3] < 1 << 24 && header[4] == 0x4e4f534a,
            "expected glTF 2.0 mesh");
    std::string json(header[3], ' ');
    in.read(json.data(), json.size());
    auto data = [NSData dataWithBytes:json.data() length:json.size()];
    NSDictionary *doc = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    uint32_t bin[2]{};
    in.read(reinterpret_cast<char *>(bin), sizeof bin);
    auto base = in.tellg();
    require(doc && bin[1] == 0x004e4942 && size_t(base) + bin[0] == header[2], "invalid glTF buffer");
    auto fetch = [&](NSNumber *number, int type, int size, auto &values) {
        NSArray *accessors = doc[@"accessors"], *views = doc[@"bufferViews"];
        require(number && number.unsignedIntegerValue < accessors.count, "missing accessor");
        NSDictionary *a = accessors[number.unsignedIntegerValue];
        size_t index = [a[@"bufferView"] unsignedIntegerValue];
        require(index < views.count && [a[@"componentType"] intValue] == type, "wrong attribute type");
        NSDictionary *v = views[index];
        size_t start = [v[@"byteOffset"] unsignedIntegerValue],
               bytes = [v[@"byteLength"] unsignedIntegerValue];
        require(start <= bin[0] && bytes <= bin[0] - start && bytes > 0 && bytes % (4 * size) == 0 &&
                    bytes / (4 * size) == [a[@"count"] unsignedIntegerValue] &&
                    ![a[@"byteOffset"] intValue] && ![v[@"byteStride"] intValue] && ![v[@"buffer"] intValue],
                "unexpected strand layout");
        values.resize(bytes / 4);
        in.seekg(base + std::streamoff(start));
        in.read(reinterpret_cast<char *>(values.data()), bytes);
    };
    for (NSDictionary *mesh in doc[@"meshes"])
        for (NSDictionary *prim in mesh[@"primitives"]) {
            F xyz, rgba, uv0;
            I faces;
            fetch(prim[@"attributes"][@"POSITION"], 5126, 3, xyz);
            fetch(prim[@"indices"], 5125, 1, faces);
            bool has_col = prim[@"attributes"][@"COLOR_0"] != nil;
            bool has_uv = prim[@"attributes"][@"TEXCOORD_0"] != nil;
            if (has_col)
                fetch(prim[@"attributes"][@"COLOR_0"], 5126, 4, rgba);
            if (has_uv)
                fetch(prim[@"attributes"][@"TEXCOORD_0"], 5126, 2, uv0);
            int offset = int(g.points.size() / 3);
            size_t vcount = xyz.size() / 3;
            require(faces.size() % 3 == 0 && vcount < INT_MAX - offset, "invalid strand primitive");
            std::vector<V> head_pts(vcount);
            for (size_t i = 0; i < vcount; ++i) {
                V world{100. * xyz[3 * i], 100. * xyz[3 * i + 2], 100. * xyz[3 * i + 1]};
                V local{};
                for (int j = 0; j < 3; ++j)
                    local[j] = dot(world - stand.end, stand.turn[j]) / stand.scale + stand.start[j];
                head_pts[i] = local;
                for (int j = 0; j < 3; ++j)
                    g.points.push_back(local[j]);
            }
            for (size_t t = 0; t < faces.size(); t += 3) {
                int a = faces[t], b = faces[t + 1], c = faces[t + 2];
                require(size_t(a) < vcount && size_t(b) < vcount && size_t(c) < vcount, "invalid vertex");
                g.mesh.faces.push_back(offset + a);
                g.mesh.faces.push_back(offset + b);
                g.mesh.faces.push_back(offset + c);
                g.mesh.kinds.push_back(0);
                std::array<float, 3> pig{.04f, .03f, .025f};
                if (has_col) {
                    for (int ch = 0; ch < 3; ++ch) {
                        float mean_c = (rgba[4 * a + ch] + rgba[4 * b + ch] + rgba[4 * c + ch]) / 3.f;
                        pig[ch] = mean_c * mean_c;
                    }
                }
                g.face_pigment.push_back(pig);
            }
            if (check_blockers && has_col && vcount >= 6) {
                // Packed tubes emit 3 vertices per ring with UV.x == 0 at each root ring.
                for (size_t r = 0; r + 2 < vcount; r += 3) {
                    if (has_uv && uv0[2 * r] > 1e-4f)
                        continue;
                    double d01 = length(head_pts[r] - head_pts[r + 1]);
                    double d12 = length(head_pts[r + 1] - head_pts[r + 2]);
                    double d20 = length(head_pts[r + 2] - head_pts[r]);
                    double diam = (d01 + d12 + d20) / (3. * 0.8660254);
                    if (diam > 0.022) {
                        float cr = rgba[4 * r], cg = rgba[4 * r + 1], cb = rgba[4 * r + 2];
                        double luma = .2126 * cr * cr + .7152 * cg * cg + .0722 * cb * cb;
                        ++g.total_tubes;
                        if (luma > 0.22)
                            ++g.bright_blocker_tubes;
                    }
                }
            }
        }
}

double srgb_byte(double linear) {
    linear = std::clamp(linear, 0., 1.);
    double s = linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1. / 2.4) - .055;
    return std::clamp(255. * s, 0., 255.);
}

Mat person_mask(const skin::Bytes &rgb, int w, int h, std::array<double, 3> &wall_out) {
    int k = std::max(8, w / 25);
    for (int c = 0; c < 3; ++c) {
        D samples;
        for (int y = 0; y < std::min(k, h); ++y)
            for (int x = 0; x < std::min(k, w); ++x) {
                samples.push_back(rgb[(y * w + x) * 3 + c]);
                samples.push_back(rgb[(y * w + (w - 1 - x)) * 3 + c]);
            }
        wall_out[c] = percentile(samples);
    }
    Mat src(h, w, CV_8UC3, const_cast<unsigned char *>(rgb.data())), blurred;
    cv::GaussianBlur(src, blurred, {0, 0}, 0.7);
    const int count = w * h;
    std::vector<unsigned char> outside(count, 1);
    for (int i = 0; i < count; ++i)
        for (int c = 0; c < 3; ++c)
            if (std::abs(double(blurred.data[3 * i + c]) - wall_out[c]) >= 9.)
                outside[i] = 0;
    auto neighbours = [&](int i, auto fn) {
        int x = i % w;
        if (x > 0)
            fn(i - 1);
        if (x + 1 < w)
            fn(i + 1);
        if (i >= w)
            fn(i - w);
        if (i + w < count)
            fn(i + w);
    };
    I queue;
    auto mark = [&](int i) {
        if (outside[i] == 1) {
            outside[i] = 2;
            queue.push_back(i);
        }
    };
    for (int x = 0; x < w; ++x)
        mark(x);
    for (size_t q = 0; q < queue.size(); ++q)
        neighbours(queue[q], mark);
    I biggest;
    auto visit = [&](int i) {
        if (outside[i] != 2) {
            outside[i] = 2;
            queue.push_back(i);
        }
    };
    for (int i = 0; i < count; ++i)
        if (outside[i] != 2) {
            queue.clear();
            visit(i);
            for (size_t q = 0; q < queue.size(); ++q)
                neighbours(queue[q], visit);
            if (queue.size() > biggest.size())
                biggest.swap(queue);
        }
    Mat mask = Mat::zeros(h, w, CV_8U);
    for (int i : biggest)
        mask.data[i] = 1;
    return mask;
}

struct SkinAudit {
    int uv_hotspots_px = 0;
    double max_uv_spike = 0.;
    double chest_crop_step_srgb = 0.;
    double photo_shine_ratio = 0.;
    double photo_wrinkle_relief = 0.;
    double recipe_roughness_scale = 1.;
    double effective_roughness_ui = 0.83;
    int skin_texture_number = 0;
    bool shine_risk = false;
};

SkinAudit audit_skin(const StageContext &ctx, const Path &home, const Mesh &mesh, const Photo &front_view,
                     const skin::Bytes &front_rgb) {
    SkinAudit out;
    auto recipe_path = home / "recipe.json";
    if (fs::is_regular_file(recipe_path)) {
        NSDictionary *rec = skin::json(recipe_path);
        NSDictionary *sk = [rec[@"skin"] isKindOfClass:NSDictionary.class] ? rec[@"skin"] : nil;
        if (sk) {
            if ([sk[@"number"] isKindOfClass:NSNumber.class])
                out.skin_texture_number = [sk[@"number"] intValue];
            if ([sk[@"roughness"] isKindOfClass:NSNumber.class])
                out.recipe_roughness_scale = [sk[@"roughness"] doubleValue];
        }
    }
    out.effective_roughness_ui = 0.83 * out.recipe_roughness_scale;

    // 1. Front photo shine ratio & bare-forehead wrinkle/pore micro-relief.
    NSDictionary *page = skin::photos(home);
    NSDictionary *places = page[@"front"][@"places"];
    NSArray *marks = places[@"marks"][@"at"];
    if ([marks isKindOfClass:NSArray.class] && marks.count == 106) {
        auto pt = [&](int idx) -> cv::Point2d {
            NSArray *p = marks[idx];
            return {[p[0] doubleValue], [p[1] doubleValue]};
        };
        auto eye_l = pt(38), eye_r = pt(88), chin = pt(0), nose_tip = pt(86), brow_l = pt(46), brow_r = pt(100);
        auto eyes = (eye_l + eye_r) * 0.5;
        double fh = chin.y - eyes.y;
        const auto &lut = srgb::table();
        auto sample_luma = [&](cv::Rect box, D &vals) {
            box &= cv::Rect(0, 0, front_view.w, front_view.h);
            for (int y = box.y; y < box.br().y; ++y)
                for (int x = box.x; x < box.br().x; ++x)
                    if (front_view.area.at<uchar>(y, x) == 1) {
                        int k = 3 * (y * front_view.w + x);
                        double l = .2126 * lut[front_rgb[k]] + .7152 * lut[front_rgb[k + 1]] +
                                   .0722 * lut[front_rgb[k + 2]];
                        vals.push_back(l);
                    }
        };
        D cheeks, shine_zone;
        int cw = std::max(6, cvRound(0.16 * fh)), ch = std::max(6, cvRound(0.18 * fh));
        sample_luma(cv::Rect(cvRound(eye_l.x - 0.55 * cw), cvRound(eyes.y + 0.22 * fh), cw, ch), cheeks);
        sample_luma(cv::Rect(cvRound(eye_r.x - 0.45 * cw), cvRound(eyes.y + 0.22 * fh), cw, ch), cheeks);
        double brow_y = std::min(brow_l.y, brow_r.y);
        cv::Rect fh_box(cvRound(eyes.x - 0.26 * fh), cvRound(brow_y - 0.30 * fh), cvRound(0.52 * fh),
                        cvRound(0.24 * fh));
        cv::Rect nose_box(cvRound(nose_tip.x - 0.08 * fh), cvRound(eyes.y + 0.04 * fh), cvRound(0.16 * fh),
                          cvRound(0.32 * fh));
        sample_luma(fh_box, shine_zone);
        sample_luma(nose_box, shine_zone);
        if (cheeks.size() >= 20 && shine_zone.size() >= 20) {
            double cheek_med = percentile(cheeks, 0.50);
            double hi95 = percentile(shine_zone, 0.95);
            if (cheek_med > 1e-4)
                out.photo_shine_ratio = hi95 / cheek_med;
        }
        // Measure high-frequency skin micro-relief on bare forehead + outer eye corners.
        Mat gray(front_view.h, front_view.w, CV_32F);
        for (int i = 0; i < front_view.w * front_view.h; ++i)
            gray.ptr<float>()[i] = float(.299 * front_rgb[3 * i] + .587 * front_rgb[3 * i + 1] +
                                         .114 * front_rgb[3 * i + 2]);
        Mat lo1, lo2;
        cv::GaussianBlur(gray, lo1, {0, 0}, std::max(0.8, 0.03 * front_view.near));
        cv::GaussianBlur(gray, lo2, {0, 0}, std::max(2.0, 0.14 * front_view.near));
        Mat band = cv::abs(lo1 - lo2);
        cv::Rect relief_box = fh_box & cv::Rect(0, 0, front_view.w, front_view.h);
        D relief_vals;
        for (int y = relief_box.y; y < relief_box.br().y; ++y)
            for (int x = relief_box.x; x < relief_box.br().x; ++x)
                if (front_view.area.at<uchar>(y, x) == 1)
                    relief_vals.push_back(band.at<float>(y, x));
        if (!relief_vals.empty())
            out.photo_wrinkle_relief = percentile(relief_vals, 0.75);
    }
    out.shine_risk = (out.photo_shine_ratio > 1.30 && out.effective_roughness_ui < 0.92) ||
                     (out.photo_wrinkle_relief > 3.05 && out.effective_roughness_ui < 0.95);

    // 2. Inspect light/skin.png for UV hotspots (e.g. unguarded residual injection) and lower-crop step.
    Path skin_file = home / "light/skin.png";
    if (fs::is_regular_file(skin_file)) {
        constexpr int S = 2048;
        auto tex = skin::image(skin_file, S, S);
        Mat uv_rgb(S, S, CV_8UC3, tex.data()), uv_f;
        uv_rgb.convertTo(uv_f, CV_32FC3, 1. / 255.);
        // Build bare-face UV mask from mesh triangles.
        Mat bare_uv = Mat::zeros(S, S, CV_8U);
        constexpr double third[3] = {1. / 3., 1. / 3., 1. / 3.};
        for (size_t i = 0; i < mesh.kinds.size(); ++i) {
            if (mesh.kinds[i] != 0 || !match::bare(mesh, int(i), third))
                continue;
            const float *uv = &mesh.uv[6 * i];
            cv::Point pts[3];
            for (int k = 0; k < 3; ++k)
                pts[k] = {cvRound(uv[2 * k] * S), cvRound(uv[2 * k + 1] * S)};
            cv::fillConvexPoly(bare_uv, pts, 3, cv::Scalar(255));
        }
        cv::erode(bare_uv, bare_uv, Mat::ones(9, 9, CV_8U));
        Mat smooth_uv;
        cv::GaussianBlur(uv_f, smooth_uv, {0, 0}, 22.0);
        for (int i = 0; i < S * S; ++i) {
            if (!bare_uv.data[i])
                continue;
            auto c = uv_f.ptr<cv::Vec3f>()[i], bg = smooth_uv.ptr<cv::Vec3f>()[i];
            if (bg[0] < 0.38f)
                continue;
            // Neon red/orange or bright white blowouts have large positive red/chroma spike over bare skin.
            double dr = std::log((c[0] + .03) / (bg[0] + .03));
            double dg = std::log((c[1] + .03) / (bg[1] + .03));
            double db = std::log((c[2] + .03) / (bg[2] + .03));
            double chroma_spike = std::abs(dr - db);
            double luma_spike = 0.5 * (dr + dg);
            double spike = std::max({dr, chroma_spike, luma_spike});
            if ((chroma_spike > 0.42 && c[0] > 0.78f) || (spike > 0.48 && c[0] > 0.90f)) {
                ++out.uv_hotspots_px;
                out.max_uv_spike = std::max(out.max_uv_spike, spike);
            }
        }
        // Check posed mesh chest boundary step near bottom of front camera.
        D depth;
        std::vector<int64_t> tri_id;
        D bary;
        match::raster(ctx, front_view.cam, mesh, front_view.points, depth, &tri_id, &bary);
        Path body_file = home / "light/body.png";
        skin::Bytes body_tex;
        if (fs::is_regular_file(body_file))
            body_tex = skin::image(body_file, S, S);
        auto sample_mesh_srgb = [&](int64_t f, const double *w) -> cv::Vec3d {
            int kind = mesh.kinds[f];
            const auto &buf = (kind == 10 && !body_tex.empty()) ? body_tex : tex;
            const float *uv = &mesh.uv[6 * f];
            double u = uv[0] * w[0] + uv[2] * w[1] + uv[4] * w[2];
            double v = uv[1] * w[0] + uv[3] * w[1] + uv[5] * w[2];
            int px = std::clamp(int(u * S), 0, S - 1), py = std::clamp(int(v * S), 0, S - 1);
            int idx = 3 * (py * S + px);
            return {double(buf[idx]), double(buf[idx + 1]), double(buf[idx + 2])};
        };
        // Project side view to inspect lower neck / chest transition visible in profile!
        if (fs::is_regular_file(home / "shape/posed_side_head.bin")) {
            Stand stand = fitted_stand(home / "shape");
            auto cams = skin::json(home / "shape/cameras.json");
            if (cams[@"side"]) {
                Camera scam = match::camera(cams[@"side"]);
                D spoints = stand.person(home, "side", mesh), sdepth, sbary;
                std::vector<int64_t> stri;
                match::raster(ctx, scam, mesh, spoints, sdepth, &stri, &sbary);
                Mat side_map = Mat::zeros(scam.height, scam.width, CV_64FC3);
                Mat side_valid = Mat::zeros(scam.height, scam.width, CV_8U);
                int y_start = int(scam.height * 0.72);
                for (int y = y_start; y < scam.height; ++y)
                    for (int x = 0; x < scam.width; ++x) {
                        int idx = y * scam.width + x;
                        if (stri[idx] >= 0 && (mesh.kinds[stri[idx]] == 0 || mesh.kinds[stri[idx]] == 10)) {
                            side_map.at<cv::Vec3d>(y, x) = sample_mesh_srgb(stri[idx], &sbary[3 * idx]);
                            side_valid.at<uchar>(y, x) = 1;
                        }
                    }
                D steps;
                for (int y = y_start + 2; y + 2 < scam.height; ++y)
                    for (int x = 2; x + 2 < scam.width; ++x) {
                        if (!side_valid.at<uchar>(y, x) || !side_valid.at<uchar>(y - 2, x) ||
                            !side_valid.at<uchar>(y + 2, x) || !side_valid.at<uchar>(y, x - 2) ||
                            !side_valid.at<uchar>(y, x + 2))
                            continue;
                        auto gx = side_map.at<cv::Vec3d>(y, x + 2) - side_map.at<cv::Vec3d>(y, x - 2);
                        auto gy = side_map.at<cv::Vec3d>(y + 2, x) - side_map.at<cv::Vec3d>(y - 2, x);
                        double g = std::sqrt((gx.dot(gx) + gy.dot(gy)) / 3.);
                        steps.push_back(g);
                    }
                if (!steps.empty())
                    out.chest_crop_step_srgb = percentile(steps, 0.995);
            }
        }
    }
    return out;
}

} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        int device = 0;
        std::vector<std::string> positional;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--backend" && i + 1 < argc) {
                std::string b = argv[++i];
                require(b == "cpu" || b == "metal", "backend must be cpu or metal");
                device = (b == "metal") ? 1 : 0;
            } else {
                positional.push_back(arg);
            }
        }
        require(positional.size() == 2,
                "usage: preflight CHARACTER_HOME FRESH_OUT_DIR [--backend cpu|metal]");
        auto t0 = Clock::now();
        Path exe = fs::weakly_canonical(fs::absolute(argv[0]));
        Path lib = exe.parent_path() / "kernels.metallib";
        Path home = fs::canonical(positional[0]);
        Path out = fs::weakly_canonical(fs::absolute(positional[1]));
        Path out_root = fs::canonical("out");
        require(!fs::exists(out) && *out.lexically_relative(out_root).begin() != "..",
                "choose a fresh output folder under out/");

        std::mutex timing_mu;
        std::map<std::string, double> timing_map;
        StageContext ctx{home.filename().string(), home, device, lib.string(),
                         [&](const std::string &name, const Timing &t) {
                             std::lock_guard<std::mutex> lock(timing_mu);
                             timing_map[name] += t.elapsed_ns * 1e-6;
                         }};

        Stand stand = fitted_stand(home / "shape");
        Mesh mesh = match::heads("models/heads", true);
        Ground ground(ctx, true, true);
        GroomTraits traits(home);
        NSDictionary *page = skin::photos(home);

        constexpr int TexSize = 2048;
        bool have_skin = fs::is_regular_file(home / "light/skin.png");
        bool have_body = fs::is_regular_file(home / "light/body.png");
        skin::Bytes skin_tex = have_skin ? skin::image(home / "light/skin.png", TexSize, TexSize) : skin::Bytes{};
        skin::Bytes body_tex = have_body ? skin::image(home / "light/body.png", TexSize, TexSize) : skin::Bytes{};

        skin::Bytes front_raw =
            skin::image(skin::input_path(home, page[@"front"][@"photo"]), ground.views[0].w, ground.views[0].h);
        SkinAudit skin_audit = audit_skin(ctx, home, mesh, ground.views[0], front_raw);

        require(fs::create_directories(out), "output directory already exists");

        NSMutableDictionary *views_report = [NSMutableDictionary dictionary];
        int total_issues = 0;
        if (skin_audit.uv_hotspots_px > 25)
            ++total_issues;
        if (skin_audit.shine_risk)
            ++total_issues;

        for (size_t vi = 0; vi < ground.views.size(); ++vi) {
            auto tv = Clock::now();
            const auto &v = ground.views[vi];
            NSString *vkey = @(v.name.c_str());
            auto raw_rgb = skin::image(skin::input_path(home, page[vkey][@"photo"]), v.w, v.h);
            std::array<double, 3> wall_rgb{};
            Mat photo_person = person_mask(raw_rgb, v.w, v.h, wall_rgb);

            // 1. Silver/hair matting bleed check: connected fibrous neutral hair left out of cover.
            NSDictionary *places = page[vkey][@"places"];
            NSArray *marks = places[@"marks"][@"at"];
            double eye_y = 0.35 * v.h, chin_y = 0.65 * v.h;
            if ([marks isKindOfClass:NSArray.class] && marks.count == 106) {
                eye_y = 0.5 * ([marks[38][1] doubleValue] + [marks[88][1] doubleValue]);
                chin_y = [marks[0][1] doubleValue];
            }
            double fgap = chin_y - eye_y;
            auto gaps = photo::split(ctx, v, ground.tone).openings;
            auto face_guard_vec = skin::feature_patch(places, v.w, v.h, false);
            Mat face_guard(v.h, v.w, CV_8U, face_guard_vec.data()), guard_dist;
            cv::distanceTransform(face_guard == 0, guard_dist, cv::DIST_L2, 5);
            Mat scalp_seed = v.hair.clone();
            int scalp_y_limit = std::clamp(int(chin_y + 0.05 * fgap), 0, v.h);
            if (scalp_y_limit < v.h)
                scalp_seed.rowRange(scalp_y_limit, v.h).setTo(0);
            Mat silver = silver_support(v.colour, scalp_seed, v.clear, gaps, v.near);
            if (scalp_y_limit < v.h)
                silver.rowRange(scalp_y_limit, v.h).setTo(0.);
            Mat unmatted_silver = (silver > 0.35) & (v.cover < 0.35) & (guard_dist > 0.35 * v.near);
            double silver_bleed_cm2 = cv::countNonZero(unmatted_silver) / (v.near * v.near);

            // 2. Rasterize posed 3D mesh (head + body + eyes) at 1x and 4x.
            D mesh_depth, mesh_bary;
            std::vector<int64_t> mesh_tri;
            match::raster(ctx, v.cam, mesh, v.points, mesh_depth, &mesh_tri, &mesh_bary);

            Camera super_cam = v.cam;
            super_cam.width *= Super;
            super_cam.height *= Super;
            super_cam.zoom *= Super;
            for (auto &m : super_cam.mid)
                m = (m + 0.5) * Super - 0.5;
            D super_mesh_depth;
            match::raster(ctx, super_cam, mesh, v.points, super_mesh_depth);

            // 3. Load and rasterize 3D groom at 4x with per-triangle vertex pigment.
            PackedGroom groom;
            Path hair_dir = home / "hair";
            load_glb(groom, stand, hair_dir / "Hair.glb", vi == 0);
            load_glb(groom, stand, hair_dir / ("Nape_" + v.name + ".glb"), false);
            load_glb(groom, stand, hair_dir / "Lashes.glb", false);
            if (traits.beard.enabled)
                load_glb(groom, stand, hair_dir / "Beard.glb", false);

            D groom_depth;
            std::vector<int64_t> groom_tri;
            if (!groom.mesh.faces.empty()) {
                match::raster(ctx, super_cam, groom.mesh, groom.points, groom_depth, &groom_tri, nullptr);
            } else {
                groom_depth.assign(size_t(super_cam.width) * super_cam.height, INFINITY);
                groom_tri.assign(size_t(super_cam.width) * super_cam.height, -1);
            }

            // Optional grain contrast map for realistic offline strand preview.
            skin::Bytes grain_rgb;
            Path grain_path = hair_dir / ("grain_" + v.name + ".png");
            if (fs::is_regular_file(grain_path))
                grain_rgb = skin::image(grain_path, v.w, v.h);

            // 4. Composite offline 3D preview & measure coverage, holes, outline & spatial correlation.
            Mat preview(v.h, v.w, CV_8UC3);
            Mat comp_person = Mat::zeros(v.h, v.w, CV_8U);
            Mat strand_cov = Mat::zeros(v.h, v.w, CV_32F);
            Mat strand_luma = Mat::zeros(v.h, v.w, CV_32F);

            std::vector<double> corr_photo, corr_strand;
            for (int y = 0; y < v.h; ++y) {
                for (int x = 0; x < v.w; ++x) {
                    int idx = y * v.w + x;
                    // Base background wall or mesh texel.
                    std::array<double, 3> base_srgb = wall_rgb;
                    bool has_mesh = mesh_tri[idx] >= 0 && mesh_depth[idx] < 1e4;
                    if (has_mesh && have_skin) {
                        int64_t f = mesh_tri[idx];
                        int kind = mesh.kinds[f];
                        if (kind == 0 || (kind == 10 && have_body)) {
                            const auto &buf = (kind == 10) ? body_tex : skin_tex;
                            const float *uv = &mesh.uv[6 * f];
                            const double *w = &mesh_bary[3 * idx];
                            double u = uv[0] * w[0] + uv[2] * w[1] + uv[4] * w[2];
                            double vv = uv[1] * w[0] + uv[3] * w[1] + uv[5] * w[2];
                            int tx = std::clamp(int(u * TexSize), 0, TexSize - 1);
                            int ty = std::clamp(int(vv * TexSize), 0, TexSize - 1);
                            int tidx = 3 * (ty * TexSize + tx);
                            base_srgb = {double(buf[tidx]), double(buf[tidx + 1]), double(buf[tidx + 2])};
                        } else {
                            // Eye / lash / mouth attachment proxy in offline preview.
                            base_srgb = {double(raw_rgb[3 * idx]), double(raw_rgb[3 * idx + 1]),
                                         double(raw_rgb[3 * idx + 2])};
                        }
                    }
                    int scount = 0, mcount = 0;
                    std::array<double, 3> pig_sum{};
                    for (int sy = 0; sy < Super; ++sy) {
                        for (int sx = 0; sx < Super; ++sx) {
                            size_t sidx = size_t(y * Super + sy) * super_cam.width + (x * Super + sx);
                            double md = super_mesh_depth[sidx];
                            double gd = groom_depth[sidx];
                            if (std::isfinite(md) && md < 1e4)
                                ++mcount;
                            if (groom_tri[sidx] >= 0 && gd < md && gd < 1e4) {
                                ++scount;
                                const auto &p = groom.face_pigment[groom_tri[sidx]];
                                pig_sum[0] += p[0];
                                pig_sum[1] += p[1];
                                pig_sum[2] += p[2];
                            }
                        }
                    }
                    double alpha = double(scount) / (Super * Super);
                    double malpha = double(mcount) / (Super * Super);
                    strand_cov.at<float>(y, x) = float(alpha);
                    if (alpha + malpha >= 0.5 || has_mesh)
                        comp_person.at<uchar>(y, x) = 1;

                    std::array<double, 3> hair_srgb = base_srgb;
                    if (scount > 0) {
                        double band = 0.;
                        if (!grain_rgb.empty() && grain_rgb[3 * idx + 2] > 0)
                            band = (double(grain_rgb[3 * idx]) / 255. - 0.5);
                        double gain = std::exp(band);
                        // Approximate diffuse+scatter studio reflectance from strand base pigment.
                        std::array<double, 3> pig = {pig_sum[0] / scount, pig_sum[1] / scount,
                                                     pig_sum[2] / scount};
                        double pluma = .2126 * pig[0] + .7152 * pig[1] + .0722 * pig[2];
                        strand_luma.at<float>(y, x) = float(pluma);
                        for (int c = 0; c < 3; ++c) {
                            double lit = std::clamp((0.36 * pig[c] + 0.012) * gain, 0., 1.);
                            hair_srgb[c] = srgb_byte(lit);
                        }
                        if (scount >= (3 * Super * Super) / 4 && v.hair.at<uchar>(y, x) && v.clear.at<uchar>(y, x) &&
                            gaps.at<double>(y, x) < 0.02) {
                            auto pc = v.colour.at<V>(y, x);
                            corr_photo.push_back(.2126 * pc[0] + .7152 * pc[1] + .0722 * pc[2]);
                            corr_strand.push_back(pluma);
                        }
                    }
                    // OpenCV Mat is BGR.
                    auto &out_px = preview.at<cv::Vec3b>(y, x);
                    for (int c = 0; c < 3; ++c) {
                        double val = base_srgb[c] * (1. - alpha) + hair_srgb[c] * alpha;
                        out_px[2 - c] = cv::saturate_cast<uchar>(std::nearbyint(val));
                    }
                }
            }

            // 5. Geometric holes & temple gaps inside photo silhouette (1..16 px inward from photo edge).
            Mat photo_inward, comp_inward, comp_outward;
            cv::distanceTransform(photo_person, photo_inward, cv::DIST_L2, 5);
            cv::distanceTransform(comp_person, comp_inward, cv::DIST_L2, 5);
            cv::distanceTransform(comp_person == 0, comp_outward, cv::DIST_L2, 5);

            int geo_holes_px = 0, wall_camo_px = 0;
            D hole_xs, hole_ys;
            Mat fault_map(v.h, v.w, CV_8UC3, cv::Scalar(18, 18, 20));
            for (int y = 0; y < v.h; ++y) {
                for (int x = 0; x < v.w; ++x) {
                    int idx = y * v.w + x;
                    // Faint backdrop reference in fault panel.
                    int gray = (raw_rgb[3 * idx] + raw_rgb[3 * idx + 1] + raw_rgb[3 * idx + 2]) / 9;
                    fault_map.at<cv::Vec3b>(y, x) = cv::Vec3b(gray, gray, gray);
                    if (unmatted_silver.at<uchar>(y, x))
                        fault_map.at<cv::Vec3b>(y, x) = cv::Vec3b(220, 190, 40); // Cyan-gold: unmatted silver

                    bool contrast_photo = false;
                    for (int c = 0; c < 3; ++c)
                        if (std::abs(double(raw_rgb[3 * idx + c]) - wall_rgb[c]) > 25.)
                            contrast_photo = true;

                    // Internal or rim hole: photo has person with clear wall contrast, composite has neither mesh nor hair!
                    if (photo_person.at<uchar>(y, x) && photo_inward.at<float>(y, x) > 1.5f &&
                        contrast_photo && !comp_person.at<uchar>(y, x) && comp_inward.at<float>(y, x) == 0.f) {
                        // Distinguish an inward contour recession from an enclosed/temple gap: check if composite exists outward or nearby.
                        bool has_outer_hair = false;
                        for (int dx = -28; dx <= 28 && !has_outer_hair; dx += 4) {
                            int nx = x + dx;
                            if (nx >= 0 && nx < v.w && strand_cov.at<float>(y, nx) > 0.35f &&
                                ((nx < x && x < v.w / 2) || (nx > x && x >= v.w / 2)))
                                has_outer_hair = true;
                        }
                        if (has_outer_hair || comp_outward.at<float>(y, x) < 2.0f) {
                            ++geo_holes_px;
                            hole_xs.push_back(x);
                            hole_ys.push_back(y);
                            fault_map.at<cv::Vec3b>(y, x) = cv::Vec3b(40, 40, 255); // Bright red: geometric hole
                        }
                    }
                    // Wall-camouflage check in 1..14 px rim band (matches stage score hole detector).
                    if (comp_inward.at<float>(y, x) > 1.f && comp_inward.at<float>(y, x) < 14.f &&
                        contrast_photo && strand_cov.at<float>(y, x) > 0.5f) {
                        auto pv = preview.at<cv::Vec3b>(y, x); // BGR
                        bool near_wall = std::abs(double(pv[2]) - wall_rgb[0]) < 12. &&
                                         std::abs(double(pv[1]) - wall_rgb[1]) < 12. &&
                                         std::abs(double(pv[0]) - wall_rgb[2]) < 12.;
                        if (near_wall) {
                            ++wall_camo_px;
                            fault_map.at<cv::Vec3b>(y, x) = cv::Vec3b(230, 60, 230); // Magenta: wall camouflage
                        }
                    }
                }
            }

            // 6. Regional silhouette outline offset (composite vs photo_person), matching stage score zones.
            double mid_x = 0.5 * v.w;
            {
                double sx = 0;
                int cnt = 0;
                for (int y = 0; y < v.h; ++y)
                    for (int x = 0; x < v.w; ++x)
                        if (photo_person.at<uchar>(y, x)) {
                            sx += x;
                            ++cnt;
                        }
                if (cnt > 0)
                    mid_x = sx / cnt;
            }
            Mat signed_comp = Mat(v.h, v.w, CV_32F);
            for (int i = 0; i < v.w * v.h; ++i)
                signed_comp.ptr<float>()[i] = comp_inward.ptr<float>()[i] - comp_outward.ptr<float>()[i];

            std::map<std::string, D> zone_offsets;
            for (int y = 10; y < v.h - 10; ++y) {
                for (int x = 10; x < v.w - 10; ++x) {
                    if (!photo_person.at<uchar>(y, x))
                        continue;
                    if (photo_person.at<uchar>(y, x - 1) && photo_person.at<uchar>(y, x + 1) &&
                        photo_person.at<uchar>(y - 1, x) && photo_person.at<uchar>(y + 1, x))
                        continue;
                    // Positive signed_comp at photo boundary means composite extends OUTSIDE photo boundary.
                    double off = signed_comp.at<float>(y, x);
                    std::string zone = y < eye_y - 0.25 * fgap    ? "top of the head"
                                       : y < chin_y - 0.15 * fgap ? "face"
                                       : y < chin_y + 0.35 * fgap ? "jaw and neck"
                                                                  : "shoulder";
                    zone += (x < mid_x) ? ", left in the picture" : ", right in the picture";
                    zone_offsets[zone].push_back(off);
                    if (std::abs(off) > 1.0) {
                        fault_map.at<cv::Vec3b>(y, x) =
                            off > 0 ? cv::Vec3b(30, 145, 255) : cv::Vec3b(255, 210, 40);
                    }
                }
            }
            NSMutableDictionary *zones_json = [NSMutableDictionary dictionary];
            double worst_outline = 0.;
            std::string worst_zone = "none";
            for (auto &[zname, vals] : zone_offsets) {
                if (vals.size() < 16)
                    continue;
                double med = percentile(vals, 0.5);
                zones_json[@(zname.c_str())] = @(std::nearbyint(med * 100.) / 100.);
                if (std::abs(med) > std::abs(worst_outline)) {
                    worst_outline = med;
                    worst_zone = zname;
                }
            }

            // Spatial correlation between photo hair brightness and strand albedo.
            double spatial_corr = 0.;
            if (corr_photo.size() >= 100) {
                double mp = std::accumulate(corr_photo.begin(), corr_photo.end(), 0.) / corr_photo.size();
                double ms = std::accumulate(corr_strand.begin(), corr_strand.end(), 0.) / corr_strand.size();
                double num = 0., dp = 0., ds = 0.;
                for (size_t i = 0; i < corr_photo.size(); ++i) {
                    double a = corr_photo[i] - mp, b = corr_strand[i] - ms;
                    num += a * b;
                    dp += a * a;
                    ds += b * b;
                }
                if (dp > 1e-12 && ds > 1e-12)
                    spatial_corr = num / std::sqrt(dp * ds);
            }

            if (std::abs(worst_outline) > 1.15 || geo_holes_px > 12 || silver_bleed_cm2 > 0.35 ||
                groom.bright_blocker_tubes > 0)
                ++total_issues;

            // Assemble 3-panel visual diagnostic sheet.
            Mat panel1(v.h, v.w, CV_8UC3);
            for (int y = 0; y < v.h; ++y)
                for (int x = 0; x < v.w; ++x) {
                    int idx = 3 * (y * v.w + x);
                    cv::Vec3b bgr(raw_rgb[idx + 2], raw_rgb[idx + 1], raw_rgb[idx]);
                    if (unmatted_silver.at<uchar>(y, x))
                        bgr = cv::Vec3b(cv::saturate_cast<uchar>(0.35 * bgr[0] + 165),
                                        cv::saturate_cast<uchar>(0.35 * bgr[1] + 155),
                                        cv::saturate_cast<uchar>(0.35 * bgr[2]));
                    panel1.at<cv::Vec3b>(y, x) = bgr;
                }
            Mat sheet(v.h + 44, v.w * 3 + 32, CV_8UC3, cv::Scalar(24, 24, 26));
            auto place_panel = [&](int slot, const Mat &img, const std::string &title) {
                int x0 = 8 + slot * (v.w + 8);
                img.copyTo(sheet(cv::Rect(x0, 36, v.w, v.h)));
                cv::putText(sheet, title, {x0, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.56, {240, 240, 240}, 1,
                            cv::LINE_AA);
            };
            place_panel(0, panel1, v.name + " / Reference + Unmatted Silver (cyan)");
            place_panel(1, preview, "Offline 3D Wearer + Groom Preview");
            place_panel(2, fault_map, "Pre-Render Faults (red=hole, orange=wide, magenta=camo)");
            require(cv::imwrite((out / ("preflight_" + v.name + ".png")).string(), sheet),
                    "cannot write preflight sheet");

            std::string hole_loc = hole_xs.empty()
                                       ? "none"
                                       : "around x " + std::to_string(int(percentile(hole_xs, 0.5))) + ", y " +
                                             std::to_string(int(percentile(hole_ys, 0.5)));
            NSMutableDictionary *vrep = [@{
                @"silver_bleed_cm2" : @(std::nearbyint(silver_bleed_cm2 * 1000.) / 1000.),
                @"geometric_holes_px" : @(geo_holes_px),
                @"hole_location" : @(hole_loc.c_str()),
                @"wall_camouflage_px" : @(wall_camo_px),
                @"worst_outline_px" : @(std::nearbyint(worst_outline * 1000.) / 1000.),
                @"worst_outline_zone" : @(worst_zone.c_str()),
                @"outline_zones_px" : zones_json,
                @"hair_albedo_correlation" : @(std::nearbyint(spatial_corr * 1000.) / 1000.)
            } mutableCopy];
            if (vi == 0) {
                vrep[@"undercoat_blocker_tubes"] = @(groom.total_tubes);
                vrep[@"bright_blocker_tubes"] = @(groom.bright_blocker_tubes);
            }
            if (traits.hair.pattern == "coily" && !ground.knot) {
                Mat source;
                cv::cvtColor(Mat(v.h, v.w, CV_8UC3, raw_rgb.data()), source, cv::COLOR_RGB2BGR);
                auto coverage = coil_coverage(v, source, strand_cov, gaps.clone(), eye_y, guard_dist, out);
                vrep[@"coils"] = coverage;
                if ([coverage[@"largest_thin_cm2"] doubleValue] > .50)
                    ++total_issues;
                std::cout << v.name << " coil coverage " << [coverage.description UTF8String] << "\n";
            }
            views_report[vkey] = vrep;
            double view_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - tv).count() * 1e-6;
            {
                std::lock_guard<std::mutex> lock(timing_mu);
                timing_map["preflight." + v.name] += view_ms;
            }
        }

        NSMutableDictionary *timings = [NSMutableDictionary dictionary];
        for (const auto &[k, val] : timing_map)
            timings[@(k.c_str())] = @(std::nearbyint(val * 100.) / 100.);
        double total_ms = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count() * 1e-6;
        NSDictionary *report = @{
            @"character" : @(home.filename().string().c_str()),
            @"backend" : @(device ? "metal" : "cpu"),
            @"elapsed_ms" : @(std::nearbyint(total_ms * 10.) / 10.),
            @"timings_ms" : timings,
            @"issues" : @(total_issues),
            @"skin" : @{
                @"uv_hotspots_px" : @(skin_audit.uv_hotspots_px),
                @"max_uv_spike" : @(std::nearbyint(skin_audit.max_uv_spike * 1000.) / 1000.),
                @"chest_crop_step_srgb" : @(std::nearbyint(skin_audit.chest_crop_step_srgb * 100.) / 100.),
                @"photo_shine_ratio" : @(std::nearbyint(skin_audit.photo_shine_ratio * 1000.) / 1000.),
                @"photo_wrinkle_relief" : @(std::nearbyint(skin_audit.photo_wrinkle_relief * 1000.) / 1000.),
                @"skin_texture_number" : @(skin_audit.skin_texture_number),
                @"recipe_roughness_scale" : @(skin_audit.recipe_roughness_scale),
                @"effective_roughness_ui" : @(std::nearbyint(skin_audit.effective_roughness_ui * 1000.) / 1000.),
                @"shine_risk" : @(skin_audit.shine_risk)
            },
            @"views" : views_report
        };
        NSData *json_bytes =
            [NSJSONSerialization dataWithJSONObject:report
                                            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                              error:nullptr];
        Path json_path = out / "preflight.json";
        require(json_bytes && [json_bytes writeToFile:@(json_path.c_str()) atomically:YES],
                "cannot write preflight.json");
        std::cout << "preflight (" << (device ? "metal" : "cpu") << ") finished in " << int(std::nearbyint(total_ms))
                  << " ms, issues=" << total_issues << " -> " << json_path.string() << "\n";
        return 0;
    }
} catch (const std::exception &e) {
    std::cerr << "preflight: " << e.what() << "\n";
    return 1;
}
