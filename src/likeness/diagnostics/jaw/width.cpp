// Trace the first fitted skin against the front photograph in the solve camera.
#include "width.hpp"
#import <CoreText/CoreText.h>

namespace solve {
namespace {
using skin::Bytes;
using Flags = std::array<bool, 2>;

struct Scan {
    int y;
    Pair mask{}, photo{NAN, NAN}, landmarks{}, fit{}, bare{};
    Flags hair{}, neck{}, ear{};
};

struct Error {
    int rows = 0;
    double actual = 0, reference = 0, absolute = 0;
    Pair outward{}, edges{};

    void add(Pair fit, Pair target) {
        if (!std::isfinite(target[0]) || !std::isfinite(target[1]))
            return;
        ++rows;
        actual += fit[1] - fit[0];
        reference += target[1] - target[0];
        Pair delta{target[0] - fit[0], fit[1] - target[1]};
        absolute += std::abs(delta[0] + delta[1]);
        for (int side : {0, 1}) {
            outward[side] += delta[side];
            edges[side] += std::abs(delta[side]);
        }
    }

    NSDictionary *json() const {
        if (!rows)
            return @{@"rows" : @0};
        return @{
            @"rows" : @(rows),
            @"actual_px" : @(actual / rows),
            @"reference_px" : @(reference / rows),
            @"signed_px" : @((actual - reference) / rows),
            @"absolute_px" : @(absolute / rows),
            @"outward_px" : @[ @(outward[0] / rows), @(outward[1] / rows) ],
            @"absolute_edge_px" : @[ @(edges[0] / rows), @(edges[1] / rows) ]
        };
    }
};

NSDictionary *band(const std::vector<Scan> &scans, double low, double high) {
    Error full, bare, verified, cheek, landmarks, extension;
    int ears = 0, hair = 0, neck = 0;
    for (const auto &s : scans) {
        if (s.y < low || s.y >= high)
            continue;
        bool e = s.ear[0] || s.ear[1], h = s.hair[0] || s.hair[1], n = s.neck[0] || s.neck[1];
        ears += e;
        hair += h;
        neck += n;
        full.add(s.fit, s.mask);
        if (e)
            extension.add(s.fit, s.bare);
        if (n)
            continue;
        landmarks.add(s.bare, s.landmarks);
        if (!e)
            bare.add(s.bare, s.mask);
        if (h)
            continue;
        verified.add(s.fit, s.photo);
        if (!e)
            cheek.add(s.bare, s.photo);
    }
    return @{
        @"rows" : @(full.rows),
        @"ear_rows" : @(ears),
        @"hair_rows" : @(hair),
        @"neck_rows" : @(neck),
        @"fit_vs_mask" : full.json(),
        @"bare_vs_mask" : bare.json(),
        @"fit_vs_photo" : verified.json(),
        @"bare_vs_photo" : cheek.json(),
        @"bare_vs_landmarks" : landmarks.json(),
        @"ear_extension" : extension.json()
    };
}

NSArray *numbers(Pair p) {
    auto value = [](double x) -> id { return std::isfinite(x) ? @(x) : (id)NSNull.null; };
    return @[ value(p[0]), value(p[1]) ];
}

NSDictionary *report(const std::vector<Scan> &scans, double eye, double high) {
    auto samples = [NSMutableArray array];
    for (const auto &s : scans) {
        [samples addObject:@{
            @"y" : @(s.y),
            @"mask" : numbers(s.mask),
            @"photo" : numbers(s.photo),
            @"landmarks" : numbers(s.landmarks),
            @"fit" : numbers(s.fit),
            @"without_ears" : numbers(s.bare),
            @"possible_hair" : @[ @(s.hair[0]), @(s.hair[1]) ],
            @"possible_neck" : @[ @(s.neck[0]), @(s.neck[1]) ],
            @"ear" : @[ @(s.ear[0]), @(s.ear[1]) ]
        }];
    }
    auto bands = [NSMutableDictionary dictionary];
    double low = eye;
    for (auto [key, end] : {std::pair{"ear", .35}, {"cheek", .55}, {"jaw", .75}, {"lower", .96}}) {
        double top = eye + high * end;
        bands[@(key)] = band(scans, low, top);
        low = top;
    }
    return @{
        @"stage" : @"solve",
        @"view" : @"front",
        @"eye_y" : @(eye),
        @"chin_y" : @(eye + high),
        @"bands" : bands,
        @"samples" : samples
    };
}

// Detector points along the cheek need not follow the visible ear silhouette.
double interpolate(const Line &curve, int y) {
    auto next = std::upper_bound(curve.begin(), curve.end(), y, [](int v, Pair p) { return v < p[1]; });
    if (next == curve.begin() || y > curve.back()[1])
        return NAN;
    auto a = next[-1];
    if (next == curve.end())
        return a[0];
    return std::lerp(a[0], (*next)[0], (y - a[1]) / ((*next)[1] - a[1]));
}

Pair span(int width, auto present) {
    int left = 0, right = width - 1;
    while (left < width && !present(left))
        ++left;
    require(left < width, "missing front silhouette in width report");
    while (right > left && !present(right))
        --right;
    return {double(left), double(right)};
}

void measure(std::vector<Scan> &scans, const Line &marks, double high, int width, const Bytes &rgb,
             const Bytes &labels) {
    Line arcs[2];
    for (int side : {0, 1}) {
        auto &arc = arcs[side];
        arc.push_back(marks[0]);
        for (int i = 1; i <= 16; i++)
            arc.push_back(marks[16 * side + i]);
        std::stable_sort(arc.begin(), arc.end(), [](Pair a, Pair b) { return a[1] < b[1]; });
    }
    // Skip the antialiased border itself, often marked as hair even on exposed ears.
    int count = std::max(3, int(std::nearbyint(.025 * high)) - 1);
    for (auto &s : scans) {
        auto row = labels.data() + s.y * width;
        s.mask = span(width, [&](int x) { return row[x] != 0; });
        for (int side : {0, 1}) {
            int x = int(s.mask[side]), sign = side ? 1 : -1;
            s.landmarks[side] = interpolate(arcs[side], s.y);
            int dark = 0;
            for (int k = 1; k <= count; k++)
                dark += row[std::clamp(x - sign * k, 0, width - 1)] == 2;
            s.hair[side] = 2 * dark >= count;
            if (x >= 6 && x < width - 7)
                s.photo[side] = x + sign * crossing(rgb, width, {double(x), double(s.y)}, {double(sign), 0});
        }
    }
}

void project_skin(const StageContext &ctx, const Camera &cam, const Mesh &skin, const D &mean, const D &head,
                  std::vector<Scan> &scans) {
    Mesh cut;
    Bytes neck;
    const auto &faces = skin.faces;
    for (size_t i = 0; i < faces.size(); i += 3) {
        auto point = [&](int k) { return vertex(mean.data(), faces[i + k]); };
        V a = point(0), b = point(1), c = point(2);
        if (ear_point(a) || ear_point(b) || ear_point(c))
            continue;
        cut.faces.insert(cut.faces.end(), faces.begin() + i, faces.begin() + i + 3);
        // Low rearward faces can take over the jaw contour near the neck blend.
        V mid = (a + b + c) * (1. / 3);
        neck.push_back(mid[2] < 170 && mid[1] < 3);
    }
    D depth;
    std::vector<int64_t> face;
    match::raster(ctx, cam, skin, head, depth);
    for (auto &s : scans)
        s.fit = span(cam.width, [&](int x) { return std::isfinite(depth[s.y * cam.width + x]); });
    match::raster(ctx, cam, cut, head, depth, &face);
    for (auto &s : scans) {
        auto row = face.data() + s.y * cam.width;
        s.bare = span(cam.width, [&](int x) { return row[x] >= 0; });
        for (int side : {0, 1}) {
            s.ear[side] = s.fit[side] != s.bare[side];
            s.neck[side] = neck.at(row[int(s.bare[side])]);
        }
    }
}

void labels(Bytes &rgb, int panel, int width, int top) {
    Bytes strip(4 * width * top, 22);
    auto space = CGColorSpaceCreateDeviceRGB();
    auto draw =
        CGBitmapContextCreate(strip.data(), width, top, 8, 4 * width, space, kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(space);
    require(draw, "cannot create front width labels");
    CGContextSetRGBFillColor(draw, 1, 1, 1, 1);
    auto font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), std::min(top * .48, panel / 18.), nullptr);
    NSDictionary *style = @{
        (__bridge NSString *)kCTFontAttributeName : (__bridge id)font,
        (__bridge NSString *)kCTForegroundColorFromContextAttributeName : @YES
    };
    int x = 0;
    for (NSString *name in
         @[ @"Photo mask + RGB edge", @"Fitted skin + RGB edge", @"Ears removed + landmarks" ]) {
        auto text = [[NSAttributedString alloc] initWithString:name attributes:style];
        auto line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
        double length = CTLineGetTypographicBounds(line, nullptr, nullptr, nullptr);
        CGContextSetTextPosition(draw, x + (panel - length) * .5, top * .33);
        CTLineDraw(line, draw);
        CFRelease(line);
        x += panel + 6;
    }
    CFRelease(font);
    CGContextRelease(draw);
    for (int k = 0; k < width * top; ++k)
        std::copy_n(&strip[4 * k], 3, &rgb[3 * k]);
}

void overlay(const fs::path &path, const Camera &cam, const Bytes &photo, const Line &marks,
             const std::vector<Scan> &scans) {
    int pad = std::max(3, int(scans.size()) / 12), left = cam.width, right = 0;
    for (auto &s : scans) {
        left = std::min({left, int(s.mask[0]), int(s.fit[0])});
        right = std::max({right, int(s.mask[1]), int(s.fit[1])});
    }
    left = std::max(0, left - pad);
    int panel = std::min(cam.width, right + pad + 1) - left;
    int y0 = std::max(0, scans.front().y - pad), y1 = std::min(cam.height, scans.back().y + pad + 1);
    int top = std::max(26, panel / 16), width = panel * 3 + 12, height = top + y1 - y0;
    require(int64_t(width) * height <= INT_MAX / 4, "oversized front width image");
    Bytes rgb(3 * width * height, 22);
    labels(rgb, panel, width, top);
    for (int k = 0; k < 3; ++k) {
        auto cell = [&](int x, int y) {
            return &rgb[3 * ((y - y0 + top) * width + k * (panel + 6) + x - left)];
        };
        for (int y = y0; y < y1; y++)
            std::copy_n(&photo[3 * (cam.width * y + left)], 3 * panel, cell(left, y));
        using Color = std::array<unsigned char, 3>;
        constexpr Color colors[] = {{255, 218, 70}, {255, 106, 46}, {70, 160, 255}};
        int r = std::max(1, int(scans.size()) / 250);
        auto trace = [&](double x, int y, int radius, Color color) {
            if (!std::isfinite(x) || x < left || x >= left + panel || y < y0 || y >= y1)
                return;
            int mid = int(std::nearbyint(x));
            for (int i = std::max(left, mid - radius); i <= std::min(left + panel - 1, mid + radius); ++i)
                std::copy_n(color.data(), 3, cell(i, y));
        };
        for (auto &s : scans) {
            Pair span = k == 0 ? s.mask : k == 1 ? s.fit : s.bare;
            for (int side : {0, 1}) {
                trace(span[side], s.y, r, colors[k]);
                if (k < 2)
                    trace(s.photo[side], s.y, r / 2, {39, 255, 223});
            }
        }
        if (k == 2)
            for (int i = 0; i <= 32; ++i) {
                auto [x, y] = marks[i];
                if (y >= y0 && y < y1)
                    for (int j = -2 * r; j <= 2 * r; ++j)
                        trace(x, int(std::nearbyint(y)) + j, 2 * r - std::abs(j), {154, 255, 72});
            }
    }
    skin::save(path, width, height, rgb.data());
}
} // namespace

void write_width(const StageContext &ctx, const Camera &cam, const Mesh &skin, const D &mean, const D &head,
                 const Line &marks, const skin::Bytes &rgb, const skin::Bytes &areas, const fs::path &dir) {
    require(areas.size() == size_t(cam.width) * cam.height && rgb.size() == 3 * areas.size(),
            "front photo and width measurement grids differ");
    require(marks.size() == 106, "missing front landmarks");
    double eye = (marks[38][1] + marks[88][1]) * .5, high = marks[0][1] - eye;
    double first = std::nearbyint(eye - .16 * high), end = std::ceil(eye + .96 * high);
    require(first >= 0 && end < cam.height && end - first >= 4, "front width bands outside photograph");
    std::vector<Scan> scans;
    for (int y = int(first); y < int(end); y++)
        scans.push_back({y});
    measure(scans, marks, high, cam.width, rgb, areas);
    project_skin(ctx, cam, skin, mean, head, scans);
    fs::create_directories(dir);
    auto data = [NSJSONSerialization dataWithJSONObject:report(scans, eye, high)
                                                options:NSJSONWritingSortedKeys
                                                  error:nullptr];
    require([data writeToFile:@((dir / "width.json").c_str()) atomically:YES], "cannot save width report");
    overlay(dir / "width.png", cam, rgb, marks, scans);
}

void report_width(const StageContext &ctx, const Basis &basis, const D &head, const std::vector<View> &views,
                  const D &x) {
    auto start = Clock::now();
    auto front = std::find_if(views.begin(), views.end(), [](const View &v) { return v.frontal(); });
    require(front != views.end(), "missing front camera for width report");
    Camera cam = front->cam(parameters(x, int(front - views.begin())));
    auto photo = dict(skin::photos(ctx.home)[@"front"]);
    Line marks = line(photo[@"places"][@"marks"][@"at"]);
    auto rgb = skin::image(skin::input_path(ctx.home, photo[@"photo"]), cam.width, cam.height);
    auto areas = skin::image(skin::input_path(ctx.home, photo[@"areas"]), cam.width, cam.height, 1);
    const char *trace = std::getenv("LIKENESS_TRACE");
    require(trace && *trace, "missing run directory for front width report");
    fs::path dir = fs::path(trace) / "diagnostics/jaw";
    write_width(ctx, cam, basis.skin, basis.mesh.mean, head, marks, rgb, areas, dir);
    std::printf("Front width report in %s\n", dir.c_str());
    note(ctx, "solve.width", start);
}
} // namespace solve
