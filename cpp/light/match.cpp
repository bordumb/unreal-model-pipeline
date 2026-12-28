// Fit illumination and publish per-view visibility samples.
#include "core/photometry.hpp"
#include "core/scene.hpp"
#include "core/images.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>

extern "C" {
int ll_lamps(int, int, const double *, const double *, const double *, int, int, double, int *, double *,
             double *);
int ll_srgb(int, int, const void *, void *);
int ll_surface(int, int, int, int, const int64_t *, const double *, const int *, const double *,
               const double *, double *, double *);
}

namespace match {
using Bytes = std::vector<unsigned char>;
namespace fs = std::filesystem;
constexpr double deg = std::numbers::pi / 180;

static std::vector<Lamp> candidates() {
    std::vector<Lamp> lamps;
    constexpr V aim{0, 8, 174};
    for (int up : {-30, 8, 40, 70}) {
        int start = up < 0 ? -60 : -180, stop = up < 0 ? 61 : 180, step = up == 70 ? 60 : 30;
        double e = up * deg;
        for (int angle = start; angle < stop; angle += step) {
            double a = angle * deg;
            V dir{std::cos(e) * std::sin(a), std::cos(e) * std::cos(a), std::sin(e)};
            V at{};
            for (int k = 0; k < 3; k++)
                at[k] = std::nearbyint(10 * (aim[k] + 170 * dir[k])) / 10;
            lamps.push_back({"a" + std::to_string(angle) + "_" + std::to_string(up), at, aim, {80, 80}, 1});
        }
    }
    return lamps;
}
static double median(D &a) { return photometry::median(a, "no reliable bare skin"); }
static double percentile(const D &sorted, double q) {
    double pos = q * (sorted.size() - 1);
    size_t lo = size_t(pos);
    return sorted[lo] + (pos - lo) * (sorted[size_t(std::ceil(pos))] - sorted[lo]);
}
struct Observed : Scene {
    Bytes bare_skin;
    Observed(const StageContext &ctx, const Camera &cam, const Mesh &mesh, const D &p, const D &normals) {
        width = cam.width;
        height = cam.height;
        D depth, weights;
        std::vector<int64_t> face;
        raster(ctx, cam, mesh, p, depth, &face, &weights);
        auto t = Clock::now();
        D scale;
        for (int i = 0; i < width * height; ++i)
            if (face[i] >= 0) {
                hits.push_back(i);
                bare_skin.push_back(bare(mesh, int(face[i]), weights.data() + 3 * i));
                scale.push_back(cam.zoom / depth[i]);
            }
        require(!hits.empty(), "camera sees no mesh");
        near = median(scale);
        at.resize(3 * hits.size());
        n.resize(at.size());
        check(ll_surface(width * height, int(hits.size()), int(p.size() / 3), int(mesh.kinds.size()),
                         face.data(), weights.data(), mesh.faces.data(), p.data(), normals.data(), at.data(),
                         n.data()));
        note(ctx, "surface", t);
    }
};
struct Found {
    std::vector<Lamp> lamps;
    double sky, median_error, p90;
    V skin;
    NSDictionary *json() const {
        auto objects = [NSMutableDictionary dictionary];
        for (const auto &l : lamps) {
            objects[@(l.name.c_str())] = @{
                @"at" : @[ @(l.at[0]), @(l.at[1]), @(l.at[2]) ],
                @"to" : @[ @(l.to[0]), @(l.to[1]), @(l.to[2]) ],
                @"size" : @[ @(l.size[0]), @(l.size[1]) ],
                @"strength" : @(l.strength)
            };
        }
        return @{
            @"lamps" : objects,
            @"sky" : @(sky),
            @"off" : @[ @(median_error), @(p90) ],
            @"skin" : @[ @(skin[0]), @(skin[1]), @(skin[2]) ]
        };
    }
};

// A complete 4x4 coverage window must belong to the skin mask. When a
// photo size has a remainder, area masks span the full original image.
static bool skin_window(const Bytes &areas, int x, int y, int w, int h) {
    if ((w | h) % 4 == 0) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                if (areas[(4 * y + i) * w + 4 * x + j] != 1)
                    return false;
        return true;
    }
    double dx = double(w) / (w / 4), dy = double(h) / (h / 4);
    double x0 = dx * x, x1 = dx * (x + 1), y0 = dy * y, y1 = dy * (y + 1), cover = 0;
    for (int i = int(y0); i < std::min(h, int(std::ceil(y1))); ++i)
        for (int j = int(x0); j < std::min(w, int(std::ceil(x1))); ++j)
            if (areas[i * w + j] == 1)
                cover += (std::min(x1, j + 1.) - std::max(x0, double(j))) *
                         (std::min(y1, i + 1.) - std::max(y0, double(i)));
    return cover > .99 * dx * dy;
}
static Found find(const StageContext &ctx, const Mesh &mesh, const D &p, const Observed &s, const Camera &cam,
                  const D &photo, const Bytes &areas) {
    auto t = Clock::now();
    int n = int(s.hits.size());
    D trust(n), seen(n), reds;
    std::vector<V> rgb(n);
    Bytes mask(s.width * s.height);
    for (int index : s.hits)
        mask[index] = skin_window(areas, index % s.width, index / s.width, cam.width, cam.height);
    for (int i = 0; i < n; i++) {
        int x = s.hits[i] % s.width, y = s.hits[i] / s.width;
        for (int j = 0; j < 3; j++) {
            float sum = 0;
            for (int k = 0; k < 4; ++k)
                for (int a = 0; a < 4; ++a)
                    sum += float(photo[3 * ((4 * y + k) * cam.width + 4 * x + a) + j]);
            rgb[i][j] = sum / 16;
        }
        seen[i] = rgb[i][0];
        if (!s.bare_skin[i])
            continue;
        bool good = true;
        for (int k = std::max(0, y - 1); k <= std::min(s.height - 1, y + 1); ++k)
            for (int a = std::max(0, x - 1); a <= std::min(s.width - 1, x + 1); ++a)
                good &= mask[k * s.width + a] != 0;
        if (!good)
            continue;
        double r2 = 0, front = 0;
        for (int j = 0; j < 3; j++) {
            double d = cam.at[j] - s.at[3 * i + j];
            r2 += d * d;
            front += d * s.n[3 * i + j];
        }
        trust[i] = std::clamp((front / std::sqrt(r2) - .3) / (.7 - .3), 0., 1.);
        if (trust[i] > .5)
            reds.push_back(seen[i]);
    }
    double dark = .3 * median(reds);
    for (int i = 0; i < n; i++)
        if (seen[i] <= dark)
            trust[i] = 0;
    note(ctx, "match.samples", t);
    auto lamps = candidates();
    auto lit = columns(ctx, s, p, mesh, lamps);
    t = Clock::now();
    constexpr int keep = 7;
    int chosen[keep];
    double strength[keep];
    D off(n);
    check(ll_lamps(n, int(lamps.size()) + 1, lit.data(), seen.data(), trust.data(), keep, 25, .02, chosen,
                   strength, off.data()));
    note(ctx, "lamps.fit", t);
    Found out{};
    for (int j = 0; j < keep - 1; ++j) {
        Lamp l = lamps[chosen[j]];
        l.strength = strength[j];
        out.lamps.push_back(l);
    }
    out.sky = strength[keep - 1];
    D error;
    D ratios[3];
    for (int i = 0; i < n; i++)
        if (trust[i] > .5) {
            error.push_back(std::abs(off[i]));
            for (int j = 0; j < 3; ++j)
                ratios[j].push_back(rgb[i][j] / seen[i]);
        }
    for (int j = 0; j < 3; ++j)
        out.skin[j] = std::nearbyint(1e4 * median(ratios[j])) / 1e4;
    std::sort(error.begin(), error.end());
    out.median_error = percentile(error, .5);
    out.p90 = percentile(error, .9);
    return out;
}

// The shared colour converter takes BGR at its byte boundary. File IO uses RGB.
static void swap_rb(Bytes &bytes) {
    for (size_t j = 0; j < bytes.size(); j += 3)
        std::swap(bytes[j], bytes[j + 2]);
}
static void diagnostic(const StageContext &ctx, const Mesh &m, const D &p, const Observed &s,
                       const Found &found, const D &photo, const Bytes &original, Bytes &canvas, int pitch,
                       int row) {
    // Match the visibility precision used by the fit, including shadow boundaries.
    auto batch = illuminate(ctx, p, m, {&s}, found.lamps, found.sky, found.skin, true);
    const D &arrives = batch[0];
    auto t = Clock::now();
    V level;
    for (int j = 0; j < 3; ++j) {
        D bare;
        for (size_t i = 0; i < s.hits.size(); ++i)
            if (s.bare_skin[i])
                bare.push_back(arrives[3 * i + j]);
        level[j] = median(bare);
        require(std::isfinite(level[j]) && level[j] > 0, "unlit skin");
    }
    // Quantise only visible pixels. Outside the mesh the original photo
    // remains unchanged in columns one and three.
    D values(6 * s.hits.size());
    for (size_t i = 0; i < s.hits.size(); ++i) {
        for (int j = 0; j < 3; ++j) {
            double ratio = arrives[3 * i + j] / level[j];
            require(std::isfinite(ratio), "non-finite lamp estimate");
            values[6 * i + j] = .4 * ratio;
            values[6 * i + 3 + j] = photo[3 * s.hits[i] + j] / std::max(.2, ratio);
        }
    }
    Bytes encoded(values.size());
    check(ll_srgb(int(values.size() / 3), 0, values.data(), encoded.data()));
    for (int y = 0; y < s.height; y++) {
        auto dst = canvas.data() + 3 * size_t(row + y) * pitch;
        auto src = original.data() + 3 * y * s.width;
        std::copy_n(src, 3 * s.width, dst);
        std::copy_n(src, 3 * s.width, dst + 6 * s.width);
    }
    for (size_t i = 0; i < s.hits.size(); ++i) {
        int x = s.hits[i] % s.width, y = s.hits[i] / s.width;
        auto dst = canvas.data() + 3 * (size_t(row + y) * pitch + x + s.width);
        for (int j = 0; j < 3; j++) {
            dst[j] = encoded[6 * i + 2 - j];
            dst[3 * s.width + j] = encoded[6 * i + 5 - j];
        }
    }
    note(ctx, "match.diagnostic", t);
}
static void run(const StageContext &ctx) {
    auto t = Clock::now();
    auto home = ctx.home;
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    NSDictionary *page = skin::photos(home), *cams = ordered_json(home / "shape/cameras.json", names);
    require(cams[@"front"] && cams.count <= 64, "expected front camera");
    Mesh mesh = heads(home.parent_path().parent_path() / "models/heads", false);
    D p = read_head(home / "shape/head.npy", mesh.mean.size());
    auto normal = normals(p, mesh);
    auto result = [NSMutableDictionary dictionary];
    int pitch = 0, height = 0;
    for (NSString *name in names) {
        auto cam = camera(cams[name]);
        require(cam.width >= 4 && cam.height >= 4 && page[name], "camera without measured image");
        pitch = std::max(pitch, cam.width * 3);
        height += cam.height + 8;
    }
    require(size_t(pitch) * height <= INT32_MAX / 3, "diagnostic too large");
    Bytes canvas(size_t(pitch) * height * 3);
    note(ctx, "match.load", t);
    int row = 0;
    for (NSString *name in names)
        @autoreleasepool {
            auto view = Clock::now();
            auto cam = camera(cams[name]);
            NSDictionary *item = page[name];
            Bytes bytes = skin::image(skin::input_path(home, item[@"photo"]), cam.width, cam.height);
            Bytes areas = skin::image(skin::input_path(home, item[@"areas"]), cam.width, cam.height, 1);
            note(ctx, "match.decode", view);
            t = Clock::now();
            D photo(bytes.size());
            swap_rb(bytes);
            check(ll_srgb(cam.width * cam.height, 1, bytes.data(), photo.data()));
            swap_rb(bytes);
            note(ctx, "srgb", t);
            Observed small(ctx, camera(cams[name], 4), mesh, p, normal);
            auto found = find(ctx, mesh, p, small, cam, photo, areas);
            result[name] = found.json();
            Observed full(ctx, cam, mesh, p, normal);
            diagnostic(ctx, mesh, p, full, found, photo, bytes, canvas, pitch, row);
            row += cam.height + 8;
            std::printf("%s %s: %zu lamps; under them bare skin has one colour to within %.1f %%, 9 of 10 "
                        "places %.1f %%\n",
                        ctx.id.c_str(), name.UTF8String, found.lamps.size(), 100 * found.median_error,
                        100 * found.p90);
            ctx.record(
                "match.view",
                {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - view).count(), 0, 0, 0});
        }
    t = Clock::now();
    auto out = home / "light";
    fs::create_directories(out);
    require([NSJSONSerialization isValidJSONObject:result], "invalid fitted light");
    auto json = [NSMutableData data];
    [json appendBytes:"{" length:1];
    for (NSString *name in names) {
        if (json.length > 1)
            [json appendBytes:"," length:1];
        NSData *key = [NSJSONSerialization dataWithJSONObject:name
                                                      options:NSJSONWritingFragmentsAllowed
                                                        error:nullptr];
        NSData *body =
            [NSJSONSerialization dataWithJSONObject:result[name]
                                            options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys
                                              error:nullptr];
        require(key && body, "cannot encode fitted light");
        [json appendData:key];
        [json appendBytes:":" length:1];
        [json appendData:body];
    }
    [json appendBytes:"}\n" length:2];
    skin::save(out / "seen.jpg", pitch, height, canvas.data());
    require([json writeToFile:@((out / "lamps.json").c_str()) atomically:YES], "cannot write lamp settings");
    note(ctx, "match.publish", t);
}
} // namespace match

void stage_match(const StageContext &ctx) { match::run(ctx); }
