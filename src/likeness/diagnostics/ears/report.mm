// Camera-matched crops, unlit albedo and physical ear surface measurements.
#include "light/ear.hpp"
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <map>
#include <set>

namespace {
using namespace hair;
using cv::Mat;
using cv::Point2d;
using cv::Scalar;
namespace fs = std::filesystem;
constexpr int W = 400, H = 448, Strip = 28, Gap = 6;
const Scalar dark(20, 20, 20);
struct Window {
    std::string name;
    Point2d centre;
    double pitch, depth;
};
struct Ears {
    std::array<std::set<int>, 2> ids;
    std::map<std::pair<int, int>, int> edges;
    B mask;
    explicit Ears(const Mesh &mesh) : mask(mesh.kinds.size()) {
        for (size_t i = 0; i < mask.size(); i++) {
            const auto *uv = mesh.uv.data() + 6 * i;
            if (mesh.kinds[i] != 0 || !ear_patch(uv))
                continue;
            mask[i] = 1;
            auto &side = ids[(uv[0] + uv[2] + uv[4]) >= 1.5f];
            auto face = mesh.faces.data() + 3 * i;
            for (int k = 0; k < 3; k++) {
                int a = face[k], b = face[(k + 1) % 3];
                side.insert(a);
                edges[std::minmax(a, b)]++;
            }
        }
    }
    Tree boundary(const D &world) const {
        // Sampling pitch <= 0.2 mm bounds the worst distance error to 0.1 mm.
        Points p;
        for (auto [edge, count] : edges)
            if (count == 1) {
                V a = at(world, edge.first), b = at(world, edge.second);
                int n = std::max(1, int(std::ceil(length(b - a) / .02)));
                for (int i = 0; i < n; i++)
                    p.push_back(a + (b - a) * (double(i) / n));
                p.push_back(b);
            }
        require(!p.empty(), "no ear boundary");
        return Tree(p);
    }
    std::vector<Window> windows(std::string view, const D &xy, const D &z) const {
        std::vector<Window> out;
        for (auto &ear : ids) {
            require(!ear.empty(), "missing ear");
            double x = 1e9, y = 1e9, r = -x, b = -y, d = 0;
            for (int i : ear) {
                require(z[i] > 0, "ear behind camera");
                x = std::min(x, xy[i * 2]);
                y = std::min(y, xy[i * 2 + 1]);
                r = std::max(r, xy[i * 2]);
                b = std::max(b, xy[i * 2 + 1]);
                d += z[i];
            }
            double pitch = 1.8 * std::max((r - x) / W, (b - y) / H);
            require(pitch > 0, "collapsed ear");
            out.push_back({view, {(x + r + 1) / 2, (y + b + 1) / 2 + .1 * (b - y)}, pitch, d / ear.size()});
        }
        if (view != "front")
            return {out[out[1].depth < out[0].depth]};
        if (out[0].centre.x > out[1].centre.x)
            std::swap(out[0], out[1]);
        out[0].name += "_left";
        out[1].name += "_right";
        return out;
    }
};

Mat capture(const Path &dir, const std::string &view) {
    for (auto prefix : {"", "render_"}) {
        auto file = dir / (prefix + view + ".png");
        if (!fs::is_regular_file(file))
            continue;
        Mat image = cv::imread(file.string(), cv::IMREAD_COLOR);
        require(!image.empty(), "invalid capture");
        return image;
    }
    throw std::runtime_error("missing capture for " + view + " in " + dir.string());
}

Mat crop(const Mat &image, const Camera &cam, const Window &box) {
    require(int64_t(image.cols) * cam.height == int64_t(image.rows) * cam.width,
            "capture aspect ratio differs");
    double s = double(image.cols) / cam.width, pitch = s * box.pitch;
    cv::Matx23d matrix(pitch, 0, s * box.centre.x - (W - 1) * pitch * .5 - .5, 0, pitch,
                       s * box.centre.y - (H - 1) * pitch * .5 - .5);
    Mat dst;
    cv::warpAffine(image, dst, matrix, {W, H}, cv::INTER_LANCZOS4 | cv::WARP_INVERSE_MAP);
    return dst;
}

void caption(Mat panel, const std::string &text, int centre, int top, int height) {
    int base;
    double scale = .54;
    auto size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &base);
    scale *= std::min(1., double(W - 12) / size.width);
    size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &base);
    cv::putText(panel, text, {centre - size.width / 2, top + (height + size.height) / 2},
                cv::FONT_HERSHEY_SIMPLEX, scale, Scalar::all(255), 1, cv::LINE_AA);
}
using Panes = std::vector<std::pair<std::string, Mat>>;
Mat sheet(const Panes &panes, int cols) {
    int h = panes[0].second.rows + Strip;
    Mat page((h + Gap) * int(panes.size()) / cols - Gap, (W + Gap) * cols - Gap, CV_8UC3, dark);
    for (int i = 0; i < int(panes.size()); i++) {
        int x = i % cols * (W + Gap), y = i / cols * (h + Gap);
        panes[i].second.copyTo(page(cv::Rect(x, y + Strip, W, h - Strip)));
        caption(page, panes[i].first, x + W / 2, y, Strip);
    }
    return page;
}
Mat heat(const Mat &values, const Mat &hit, double lo = 0, double hi = 0) {
    if (lo == hi) {
        F samples;
        for (int i = 0; i < W * H; ++i)
            if (hit.data[i])
                samples.push_back(values.ptr<float>()[i]);
        lo = percentile(samples, .01);
        hi = percentile(samples, .99);
    }
    Mat page(H + 46, W, CV_8UC3, dark), bytes, map;
    double k = 255 / std::max(1e-9, hi - lo);
    values.convertTo(bytes, CV_8U, k, -lo * k);
    cv::applyColorMap(bytes, map, cv::COLORMAP_TURBO);
    map.setTo(Scalar::all(0), hit == 0);
    map.copyTo(page(cv::Rect(0, 0, W, H)));
    Mat ramp(10, W - 24, CV_8U);
    for (int x = 0; x < ramp.cols; ++x)
        ramp.col(x).setTo(cvRound(x * 255. / (ramp.cols - 1)));
    cv::applyColorMap(ramp, page(cv::Rect(12, H + 6, ramp.cols, 10)), cv::COLORMAP_TURBO);
    for (int i = 0; i < 3; i++)
        caption(page, cv::format("%.1f", std::lerp(lo, hi, .5 * i)), 54 + i * (W / 2 - 54), H + 16, 29);
    return page;
}

Mat unlit(const Mat &texture, const Mat &uv) {
    Mat grid, output;
    cv::multiply(uv, Scalar(texture.cols, texture.rows), grid);
    grid -= Scalar(.5, .5);
    cv::remap(texture, output, grid, Mat(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, Scalar::all(96));
    return output;
}

std::pair<V, V> surface(const int *f, const double *weights, const D &world, const D &normals) {
    V point{}, normal{};
    for (int j = 0; j < 3; j++) {
        point = point + at(world, f[j]) * weights[j];
        normal = normal + at(normals, f[j]) * weights[j];
    }
    return {point, unit(normal)};
}

void report(const StageContext &ctx, const Path &out, const Mesh &mesh, const Ears &ears, const Stand &stand,
            const Camera &cam, const std::string &view, const Panes &shots, const Panes &textures) {
    D points = stand.person(ctx.home, view, mesh), world(points.size()), xy, z;
    match::project(cam, points, xy, z);
    for (int i = 0; i < int(points.size() / 3); i++) {
        auto p = stand.there(at(points, i));
        std::copy_n(p.begin(), 3, world.begin() + 3 * i);
    }
    D normals = match::normals(world, mesh);
    V eye = stand.there(cam.at);
    auto edge = ears.boundary(world);
    for (auto box : ears.windows(view, xy, z)) {
        Camera local = cam;
        local.width = W;
        local.height = H;
        local.zoom /= box.pitch;
        local.mid = {(cam.mid[0] + .5 - box.centre.x) / box.pitch + (W - 1) * .5,
                     (cam.mid[1] + .5 - box.centre.y) / box.pitch + (H - 1) * .5};
        D depth, weights;
        std::vector<int64_t> face;
        match::raster(ctx, local, mesh, points, depth, &face, &weights);
        std::array<Mat, 6> fields;
        for (auto &field : fields)
            field = Mat::zeros(H, W, CV_32F);
        Mat hit = Mat::zeros(H, W, CV_8U), uv(H, W, CV_32FC2, Scalar(-1, -1));
        skin::each(W * H, [&](int i) {
            int id = face[i];
            if (id < 0 || mesh.kinds[id] != 0)
                return;
            hit.data[i] = ears.mask[id] ? 255 : 1;
            auto w = &weights[i * 3];
            auto [point, normal] = surface(&mesh.faces[3 * id], w, world, normals);
            double u = 0, v = 0;
            for (int k = 0; k < 3; k++) {
                auto idx = 6 * id + 2 * k;
                u += w[k] * mesh.uv[idx];
                v += w[k] * mesh.uv[idx + 1];
                fields[k + 3].ptr<float>()[i] = point[k];
            }
            uv.ptr<cv::Vec2f>()[i] = {float(u), float(v)};
            fields[0].ptr<float>()[i] = (ears.mask[id] ? -1 : 1) * edge.query<1>(point).d[0];
            fields[1].ptr<float>()[i] = depth[i] * stand.scale;
            fields[2].ptr<float>()[i] =
                std::acos(std::clamp(dot(normal, unit(eye - point)), -1., 1.)) * 180 / hair::pi;
        });
        require(cv::countNonZero(hit == 255) > 0, "no visible ear");
        Panes row;
        for (auto &[title, image] : shots)
            row.push_back({title, crop(image, cam, box)});
        for (auto &[title, image] : textures)
            row.push_back({title, unlit(image, uv)});
        auto prefix = (out / ("ear_" + box.name)).string();
        require(cv::imwrite(prefix + ".png", sheet(row, int(row.size()))), "cannot write ear sheet");
        Panes maps;
        const char *labels[] = {"Distance to ear contour (cm, negative inside)",
                                "Camera depth (cm)",
                                "Normal to viewing ray (deg)",
                                "Posed X (cm)",
                                "Posed Y (cm)",
                                "Posed Z (cm)"};
        for (int j = 0; j < 6; ++j)
            maps.push_back({labels[j], heat(fields[j], hit, j == 0 ? -1 : 0, j == 0 ? 1 : j == 2 ? 90 : 0)});
        require(cv::imwrite(prefix + "_maps.png", sheet(maps, 3)), "cannot write surface maps");
    }
}

// Exercise the pose, texture and depth conventions independently of a fitted character.
void self_test() {
    {
        Mat skin(128, 128, CV_8UC3, Scalar(84, 55, 45)), ear = Mat::zeros(128, 128, CV_8U);
        cv::ellipse(ear, {64, 55}, {16, 30}, 0, 0, 360, Scalar(255), -1);
        auto clean = skin::ear_band(skin, ear, ear == 0, 10);
        require(clean.samples > 0 && clean.p90 < .001 && cv::countNonZero(clean.weight) == 0,
                "clean ear triggered");
        cv::rectangle(skin, {54, 86, 21, 4}, Scalar(45, 34, 36), -1);
        auto line = skin::ear_band(skin, ear, ear == 0, 10);
        require(line.p90 > 10 && line.weight.at<float>(87, 64) > .95 && !line.weight.at<float>(84, 64) &&
                    !line.weight.at<float>(100, 64),
                "lower ear band missed or escaped skin");
        require(skin::ear_band(skin, ear, Mat::zeros(ear.size(), CV_8U), 10).samples == 0, "no skin support");
    }
    Mesh mesh;
    mesh.kinds = {0, 0};
    mesh.faces = {0, 1, 2, 3, 4, 5};
    for (float x : {.147f, .853f})
        for (int i = 0; i < 3; ++i)
            mesh.uv.insert(mesh.uv.end(), {x, .463f});
    Ears ears(mesh);
    D xy{80, 12, 95, 20, 81, 30, 5, 14, 12, 28, 3, 22}, depth{120, 120, 120, 140, 140, 140};
    auto windows = ears.windows("front", xy, depth);
    require(windows.size() == 2 && windows[0].name == "front_left" && windows[1].name == "front_right" &&
                windows[0].centre.x < windows[1].centre.x,
            "front crop order");
    for (size_t i = 0; i < xy.size(); i += 2) {
        xy[i] += 50;
        xy[i + 1] -= 4;
    }
    for (int i : {1, 0}) {
        auto side = ears.windows("side", xy, depth);
        require(side.size() == 1 && cv::norm(side[0].centre - windows[i].centre - Point2d(50, -4)) < 1e-8 &&
                    side[0].pitch == windows[i].pitch,
                "wrong profile ear");
        std::reverse(depth.begin(), depth.end());
    }

    Mat image = Mat::zeros(80, 100, CV_8U);
    image(cv::Rect(23, 40, 14, 10)).setTo(255);
    Camera cam{};
    cam.width = 100;
    cam.height = 80;
    Window box{"front", {30, 45}, .16, 0};
    for (int times : {1, 2, 5, 6}) {
        Mat shot;
        cv::resize(image, shot, {}, times, times, cv::INTER_NEAREST);
        auto m = cv::moments(crop(shot, cam, box) > 127, true);
        require(m.m00 > 0 && std::abs(m.m10 / m.m00 - (W - 1) * .5) < 1e-6 &&
                    std::abs(m.m01 / m.m00 - (H - 1) * .5) < 1e-6,
                "pixel centre moved");
    }
    cam.height = 70;
    bool rejected = false;
    try {
        crop(image, cam, box);
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "wrong aspect ratio accepted");

    mesh.faces = {0, 1, 2, 1, 3, 2};
    auto edge = Ears(mesh).boundary({0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 2, 0});
    require(std::abs(edge.query<1>({1, 1, 0}).d[0] - 1) < 1e-6 &&
                std::abs(edge.query<1>({1, 0, 3}).d[0] - 3) < 1e-6 &&
                edge.query<1>({.77, 2, 0}).d[0] <= .01001,
            "invalid distance to outer contour");

    Mat texture(2, 3, CV_8UC3), uv(1, 3, CV_32FC2);
    std::iota(texture.data, texture.data + 18, 0);
    uv.at<cv::Vec2f>(0, 0) = {.5f / 3, .25f};
    uv.at<cv::Vec2f>(0, 1) = {-1, -1};
    uv.at<cv::Vec2f>(0, 2) = {2.5f / 3, .75f};
    Mat mapped = unlit(texture, uv);
    require(mapped.at<cv::Vec3b>(0, 0) == texture.at<cv::Vec3b>(0, 0) &&
                mapped.at<cv::Vec3b>(0, 1) == cv::Vec3b(96, 96, 96) &&
                mapped.at<cv::Vec3b>(0, 2) == texture.at<cv::Vec3b>(1, 2),
            "invalid UV or occlusion");

    D axes{1, 0, 0, 0, 1, 0, 0, 0, 1}, weights{.25, .25, .5};
    auto [point, normal] = surface(mesh.faces.data(), weights.data(), axes, axes);
    require(length(point - V{.25, .25, .5}) < 1e-8 && length(normal - unit({1, 1, 2})) < 1e-8,
            "surface normals");
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        auto start = Clock::now();
        require(argc == 8, "usage: ear_report HOME RENDER OUT BEFORE INITIAL FLAT LABEL");
        Path home = argv[1], render = argv[2], out = argv[3], before = argv[4], initial = argv[5],
             flat = argv[6];
        StageContext ctx{home.filename().string(), home, 0, "", [](auto &, const Timing &) {}};
        auto mesh = match::heads("models/heads", true);
        Ears ears(mesh);
        auto stand = fitted_stand(home / "shape");
        auto cams = skin::json(home / "shape/cameras.json"), photos = skin::photos(home);
        require(cams[@"front"] && cams.count == (cams[@"side"] ? 2 : 1), "invalid camera list");
        fs::create_directories(out);
        bool shadow = false;
        Panes textures;
        auto add = [&](std::string title, Path file) {
            Mat tex = cv::imread(file.string(), cv::IMREAD_COLOR);
            require(!tex.empty(), "unreadable skin image");
            textures.emplace_back(title, tex);
        };
        if (!initial.empty())
            add("Initial albedo (unlit)", initial);
        add("Current albedo (unlit)", home / "light/skin.png");
        for (NSString *key in cams) {
            std::string view = key.UTF8String;
            Camera cam = match::camera(cams[key]);
            auto data = skin::image(skin::input_path(home, photos[key][@"photo"]), cam.width, cam.height);
            Mat original;
            cv::cvtColor(Mat(cam.height, cam.width, CV_8UC3, data.data()), original, cv::COLOR_RGB2BGR);
            Panes shots{{"Reference Image", original}};
            if (!before.empty())
                shots.emplace_back("Before", capture(before, view));
            shots.emplace_back(argv[7], capture(render, view));
            if (!flat.empty())
                shots.emplace_back("Constant albedo (lit)", capture(flat, view));
            Panes shown = textures;
            if (view == "side") {
                auto rgb = skin::image(home / "light/skin.png", skin::Size, skin::Size);
                skin::Layout layout(ctx, mesh, skin::Head, skin::Size, nullptr);
                auto band = skin::repair_ear(ctx, mesh, layout, cam, stand.person(home, view, mesh),
                                             photos[key], rgb);
                double after = band.p90;
                if (band.changed) {
                    auto test = rgb;
                    after = skin::repair_ear(ctx, mesh, layout, cam, stand.person(home, view, mesh),
                                             photos[key], test)
                                .p90;
                }
                std::ofstream stats(out / "ear-shadow.json");
                stats << "{\"samples\":" << band.samples << ",\"p90_rgb_codes\":" << band.p90
                      << ",\"predicted_p90_rgb_codes\":" << after << ",\"candidate_texels\":" << band.changed
                      << "}\n";
                require(stats.good(), "cannot write ear shadow report");
                std::cout << "Lower ear: " << band.samples << " samples, P90 " << band.p90 << ", "
                          << band.changed << " candidate skin texels\n";
                if (band.changed) {
                    shadow = band.p90 >= 14;
                    Mat trial;
                    cv::cvtColor(Mat(skin::Size, skin::Size, CV_8UC3, rgb.data()), trial, cv::COLOR_RGB2BGR);
                    shown.emplace_back("Predicted albedo (unlit)", trial);
                }
            }
            report(ctx, out, mesh, ears, stand, cam, view, shots, shown);
        }
        std::cout << "ear_report cpu " << std::chrono::duration<double>(Clock::now() - start).count()
                  << " s\n";
        if (shadow) {
            std::cerr << "FAIL lower ear albedo discontinuity. Check ear_side.png and run apply --ears.\n";
            return 1;
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
