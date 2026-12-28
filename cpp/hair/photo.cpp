// Read aligned hair evidence, distances and image-space fibre orientation.
#include "hair/ground.hpp"
#include "photos/matte.hpp"
#include "photos/hair_islands.hpp"
#include "core/transfer.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
cv::Mat round_(double cm, double near) {
    int r = int(cm * near);
    return cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * r + 1, 2 * r + 1});
}
cv::Mat outline(const Photo &v) {
    cv::Mat person;
    cv::morphologyEx((v.area != 0) & 1, person, cv::MORPH_OPEN, round_(FINE, v.near));
    return person;
}
// Exact squared Euclidean transform. First solve each vertical column.
// The lower envelope of the resulting parabolas gives horizontal donors.
I closest(const cv::Mat &seeds) {
    require(seeds.isContinuous() && seeds.type() == CV_8U, "non-contiguous hair mask");
    int w = seeds.cols, h = seeds.rows;
    auto mask = seeds.data;
    I tmp((w * h), -1), out((w * h));
    for (int x = 0; x < w; x++) {
        int last = -1;
        for (int i = x; i < (w * h); i += w) {
            if (mask[i])
                last = i;
            tmp[i] = last;
        }
        last = -1;
        for (int i = (w * h) - w + x; i >= 0; i -= w) {
            if (mask[i])
                last = i;
            if (last >= 0 && (tmp[i] < 0 || last - i < i - tmp[i]))
                tmp[i] = last;
        }
    }
    I at(w);
    D bound(w);
    for (int y = 0; y < h; y++) {
        int top = -1;
        auto dist = [&](int x) { return square(y - tmp[y * w + x] / w); };
        for (int x = 0; x < w; x++)
            if (tmp[y * w + x] >= 0) {
                double cut = -std::numeric_limits<double>::infinity();
                while (top >= 0) {
                    int a = at[top];
                    cut = (dist(x) + x * x - dist(a) - a * a) / (2. * (x - a));
                    if (cut > bound[top])
                        break;
                    top--;
                }
                ++top;
                at[top] = x;
                bound[top] = top ? cut : -std::numeric_limits<double>::infinity();
            }
        require(top >= 0, "empty outline");
        int active = 0;
        for (int x = 0; x < w; x++) {
            while (active < top && bound[active + 1] < x)
                active++;
            out[y * w + x] = tmp[y * w + at[active]];
        }
    }
    return out;
}

static cv::Mat distance(const cv::Mat &seeds, double px) {
    auto ids = closest(seeds);
    int w = seeds.cols;
    cv::Mat result(seeds.size(), CV_64F);
    each(int(ids.size()), [&](int i) {
        int j = ids[i];
        result.ptr<double>()[i] = std::sqrt(square(i % w - j % w) + square(i / w - j / w)) / px;
    });
    return result;
}
cv::Mat beyond(const cv::Mat &person, double px) { return distance(person, px) - distance(person == 0, px); }

cv::Mat smooth(const cv::Mat &src, double sigma) {
    int radius = int(4 * sigma + .5);
    cv::Mat kernel = cv::getGaussianKernel(2 * radius + 1, sigma), dst;
    if (src.depth() == CV_32F) {
        // ndimage preserves the output type between axes.
        cv::Mat tmp;
        src.convertTo(tmp, CV_64F);
        cv::filter2D(tmp, tmp, -1, kernel, {-1, -1}, 0, cv::BORDER_REFLECT);
        tmp.convertTo(tmp, CV_32F);
        tmp.convertTo(tmp, CV_64F);
        cv::filter2D(tmp, tmp, -1, kernel.t(), {-1, -1}, 0, cv::BORDER_REFLECT);
        tmp.convertTo(dst, CV_32F);
    } else
        cv::sepFilter2D(src, dst, -1, kernel, kernel, {-1, -1}, 0, cv::BORDER_REFLECT);
    return dst;
}

static cv::Mat filled(const cv::Mat &area, double near, bool dark) {
    cv::Mat whole = area == 2;
    if (dark) {
        cv::Mat pad;
        cv::copyMakeBorder(whole, pad, 99, 99, 99, 99, cv::BORDER_CONSTANT);
        cv::morphologyEx(pad, pad, cv::MORPH_CLOSE, round_(.3, near));
        whole = pad(cv::Rect(99, 99, area.cols, area.rows));
    }
    cv::Mat labels, stats, mid;
    int count = cv::connectedComponentsWithStats((area == 0) & (whole == 0), labels, stats, mid);
    require(count > 1, "no open background for hair");
    int best = 1;
    for (int i = 2; i < count; i++)
        if (stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA))
            best = i;
    cv::Mat result = area.clone();
    result.setTo(2, (area == 0) & (labels != best));
    return result;
}

static cv::Mat structure(const cv::Mat &colour, const cv::Mat &some, double near) {
    const int w = colour.cols, h = colour.rows;
    cv::Mat ink(h, w, CV_64F);
    each(w * h, [&](int i) {
        auto p = colour.ptr<V>()[i];
        ink.ptr<double>()[i] = std::log((p[0] + p[1] + p[2]) / 3 + .004);
    });
    ink = smooth(ink, .04 * near) - smooth(ink, .25 * near);
    cv::Mat moments(h, w, CV_64FC3);
    each(w * h, [&](int i) {
        int x = i % w, y = i / w;
        auto values = ink.ptr<double>() + i;
        double dx = (values[x + 1 < w] - values[-int(x > 0)]) / (x > 0 && x + 1 < w ? 2 : 1);
        double dy = (values[y + 1 < h ? w : 0] - values[y > 0 ? -w : 0]) / (y > 0 && y + 1 < h ? 2 : 1);
        moments.ptr<V>()[i] =
            V{dx * dx, dy * dy, dx * dy} * std::clamp(some.ptr<float>()[i] / .15f, 0.f, 1.f);
    });
    moments = smooth(moments, .13 * near);
    cv::Mat result(h, w, CV_64FC2);
    each(w * h, [&](int i) {
        auto [xx, yy, xy] = moments.ptr<V>()[i];
        // Doubled angles let strands pointing in opposite directions agree.
        result.ptr<cv::Vec2d>()[i] = cv::Vec2d(yy - xx, -2 * xy) / std::max(xx + yy, 1e-9);
    });
    return result;
}

Photo::Photo(const StageContext &ctx, const Mesh &mesh, const Stand &stand, NSString *key, NSDictionary *item,
             const Camera &c, bool protect_eyes, bool silver_matte)
    : name(key.UTF8String), cam(c), w(c.width), h(c.height) {
    auto t = Clock::now();
    require(w >= 3 && h >= 3 && w <= 16384 && h <= 16384, "invalid hair photo size");
    points = stand.person(ctx.home, name, mesh);
    D depth, finite;
    match::raster(ctx, cam, mesh, points, depth);
    far.create(h, w, CV_64F);
    for (int i = 0; i < w * h; i++) {
        if (depth[i] < 1e4)
            finite.push_back(depth[i]);
        far.ptr<double>()[i] = std::isfinite(depth[i]) ? depth[i] : 1e5;
    }
    near = cam.zoom / percentile(finite);
    require(std::isfinite(near) && near >= 2 && near <= std::min(w, h), "unsupported hair photo scale");
    auto rgb = skin::image(skin::input_path(ctx.home, item[@"photo"]), w, h);
    auto mask = skin::image(skin::input_path(ctx.home, item[@"areas"]), w, h, 1);
    photo::resolve_hair_islands(mask, rgb, cam);
    D background;
    auto &lut = srgb::table();
    colour.create(h, w, CV_64FC3);
    double *linear = colour.ptr<double>();
    for (int i = 0; i < w * h * 3; i++) {
        linear[i] = lut[rgb[i]];
        if (!mask[i / 3])
            background.push_back(linear[i]);
    }
    area = filled(cv::Mat(h, w, CV_8U, mask.data()), near, percentile(background) < .01);
    hair = (area == 2) & 1;
    event(ctx, "hair.photo." + name, t);
    NSDictionary *places = item[@"places"];
    require(!places || [places isKindOfClass:NSDictionary.class], "invalid photo landmarks");
    auto matte = photo::matte(ctx, {linear, colour.total() * 3}, {area.data, area.total()}, w, h, near,
                              places, protect_eyes);
    require(matte.cover.size() == area.total(), "invalid hair matte");
    if (silver_matte && name == "front")
        photo::add_silver_cover(ctx, {linear, colour.total() * 3}, {area.data, area.total()}, w, h, near,
                                places, matte.cover);
    t = Clock::now();
    cv::Mat cover32(h, w, CV_32F, matte.cover.data());
    cover32.convertTo(cover, CV_64F);
    if (silver_matte && name == "front")
        hair |= ((area == 1) & (cover32 >= .45f)) & 1;
    require(matte.bare.size() == area.total() * 3, "invalid bare estimate");
    bare = cv::Mat(h, w, CV_32FC3, matte.bare.data()).clone();
    auto ears = skin::feature_patch(places, w, h, true);
    cv::Mat barrier = (area == 0) | cv::Mat(h, w, CV_8U, ears.data());
    clear = (distance(barrier, 1) > .08 * near) & 1;
    cv::Mat some;
    cv::GaussianBlur(cover32, some, {0, 0}, .1 * near);
    empty = distance((area != 1) | (some >= .05), near);
    grain = structure(colour, some, near);
    event(ctx, "hair.grain." + name, t);
}

V Photo::at(V p) const { return seen(cam, p); }
double Photo::front(V p, V n) const {
    V way = cam.at - p;
    return dot(way, n) / length(way);
}

template <class T, class U> static U bilinear(const cv::Mat &sheet, V xyz, U off) {
    double x = xyz[0], y = xyz[1];
    if (!(x >= 0 && x <= sheet.cols - 1 && y >= 0 && y <= sheet.rows - 1))
        return off;
    int u = int(x), v = int(y), r = u + (u + 1 < sheet.cols);
    auto a = sheet.ptr<T>(v), b = sheet.ptr<T>(v + (v + 1 < sheet.rows));
    x -= u;
    y -= v;
    return (a[u] * (1 - x) + a[r] * x) * (1 - y) + (b[u] * (1 - x) + b[r] * x) * y;
}

double Photo::read(const cv::Mat &sheet, V xyz, double off) {
    if (sheet.type() == CV_64F)
        return bilinear<double>(sheet, xyz, off);
    require(sheet.type() == CV_8U, "invalid hair sample type");
    return bilinear<unsigned char>(sheet, xyz, off);
}
double Photo::sees(V p, V n, double room) const {
    V q = at(p);
    return read(far, q, 1e5) > q[2] - room ? std::clamp((front(p, n) - .08) / .6, 0., 1.) : 0.;
}
std::pair<V, double> Photo::along(V p, V n, V flow) const {
    V q = at(p), across = cross(n, flow);
    auto a = (at(p + flow * .05) - q) / .05, b = (at(p + across * .05) - q) / .05;
    auto turn = bilinear<cv::Vec2d>(grain, q, cv::Vec2d(0, 0));
    double angle = .5 * std::atan2(turn[1], turn[0]), x = std::cos(angle), y = std::sin(angle);
    if (x * a[0] + y * a[1] + 1e-12 < 0) {
        x = -x;
        y = -y;
    }
    double det = a[0] * b[1] - a[1] * b[0];
    bool ok = std::abs(det) > .25 * near * near;
    if (!ok)
        det = 1;
    V line = flow * ((x * b[1] - y * b[0]) / det) + across * ((y * a[0] - x * a[1]) / det);
    return {unit(line), ok ? std::hypot(turn[0], turn[1]) : 0.};
}
} // namespace hair
