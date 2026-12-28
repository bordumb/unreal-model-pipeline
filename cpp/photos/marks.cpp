// Decode photos, measurements and tracked landmarks.
#include "marks.hpp"

namespace reader {
double rounded(double a, double scale) {
    require(isfinite(a), "nonfinite photo measurement");
    return nearbyint(a * scale) / scale;
}

double quantile(D v, double q) {
    require(!v.empty(), "empty photo sample");
    double pos = (v.size() - 1) * q;
    int k = int(pos);
    nth_element(v.begin(), v.begin() + k, v.end());
    if (pos == k)
        return v[k];
    return v[k] + (pos - k) * (*min_element(v.begin() + k + 1, v.end()) - v[k]);
}

NSArray *xy(const Curve &curve, double scale) {
    auto result = [NSMutableArray arrayWithCapacity:curve.size()];
    for (auto p : curve)
        [result addObject:@[ @(rounded(p.x, scale)), @(rounded(p.y, scale)) ]];
    return result;
}

NSMutableDictionary *place(const Curve &curve, const D &sure) {
    require(sure.size() == curve.size(), "confidence count mismatch");
    auto confidence = [NSMutableArray arrayWithCapacity:sure.size()];
    for (double q : sure)
        [confidence addObject:@(rounded(q))];
    return [@{@"at" : xy(curve), @"sure" : confidence, @"by" : @"program"} mutableCopy];
}

NSMutableDictionary *place(const Curve &curve, double confidence) {
    return place(curve, D(curve.size(), confidence));
}

Curve even(const Curve &input, int n) {
    require(n >= 2 && input.size() >= 2, "empty tracker curve");
    D lengths(input.size());
    for (size_t i = 1; i < input.size(); i++)
        lengths[i] = lengths[i - 1] + cv::norm(input[i] - input[i - 1]);
    Curve out(n);
    int j = 1;
    for (int i = 0; i < n; i++) {
        double u = lengths.back() * i / (n - 1);
        while (j + 1 < int(lengths.size()) && lengths[j] <= u)
            ++j;
        double f = lengths[j] == lengths[j - 1] ? 1 : (u - lengths[j - 1]) / (lengths[j] - lengths[j - 1]);
        out[i] = input[j - 1] + (input[j] - input[j - 1]) * f;
    }
    return out;
}

double separation(const Curve &a, const Curve &b) {
    D off;
    for (auto p : a) {
        double best = INFINITY;
        for (auto q : b)
            best = min(best, (p - q).dot(p - q));
        off.push_back(sqrt(best));
    }
    return quantile(std::move(off));
}

Tracks tracker(const StageContext &ctx, const string &digest, int w, bool profile) {
    auto t = Clock::now();
    auto path = fs::path("out/reader/seen") / (digest + ".json");
    try {
        if (!fs::is_regular_file(path) || fs::is_symlink(path)) {
            throw runtime_error("offline tracker cache miss, no editor launched");
        }
        auto held = skin::read_data(path);
        auto manifest = skin::json("source-manifest.json");
        unsigned char hash[CC_SHA256_DIGEST_LENGTH];
        require(held.length < 1048576, "oversize tracker cache item");
        CC_SHA256(held.bytes, CC_LONG(held.length), hash);
        char hex[65];
        for (int i = 0; i < 32; i++)
            snprintf(hex + 2 * i, 3, "%02x", hash[i]);
        require([@(hex) isEqualToString:manifest[@(path.c_str())]], "tracker cache digest mismatch");
        auto items = solve::array([NSJSONSerialization JSONObjectWithData:held options:0 error:nullptr], 2);
        auto left = dict(items[0]), right = dict(items[1]);
        Tracks result;
        const bool paired = left.count == 16 && right.count == 16;
        const bool single_profile = profile && ((left.count == 16 && right.count == 0) ||
                                                (left.count == 0 && right.count == 16));
        require(paired || single_profile, "incomplete tracker cache");
        if (single_profile)
            std::fprintf(stderr, "Profile tracker saw only the %s orientation; curves are unconfirmed.\n",
                         left.count ? "original" : "mirrored");
        for (string side : {"l", "r"})
            for (auto prefix : {"lip_upper_outer", "lip_upper_inner", "lip_lower_outer", "lip_lower_inner",
                                "lip_philtrum", "nasolabial", "eyelid_lower", "eyelid_upper"}) {
                NSString *k = @(("crv_" + string(prefix) + "_" + side).c_str());
                int count = string(prefix) == "lip_philtrum"                                        ? 8
                            : string(prefix) == "lip_upper_outer" || string(prefix) == "nasolabial" ? 25
                            : string(prefix) == "lip_lower_outer"                                   ? 29
                            : string(prefix).starts_with("eyelid")                                  ? 20
                                                                                                    : 26;
                if (left.count)
                    solve::array(left[k], count);
                if (right.count)
                    solve::array(right[k], count);
            }
        NSDictionary *keys = left.count ? left : right;
        for (NSString *key in keys) {
            string name = key.UTF8String, twin = name;
            require(!twin.empty() && (twin.back() == 'l' || twin.back() == 'r'), "bad tracker curve name");
            twin.back() = twin.back() == 'l' ? 'r' : 'l';
            if (single_profile) {
                Curve curve;
                for (auto p : line(keys[key]))
                    curve.emplace_back(left.count ? p[0] : w - 1 - p[0], p[1]);
                result[left.count ? name : twin] = {even(curve), INFINITY};
                continue;
            }
            Curve a, b;
            for (auto p : line(left[key]))
                a.emplace_back(p[0], p[1]);
            for (auto p : line(right[@(twin.c_str())]))
                b.emplace_back(w - 1 - p[0], p[1]);
            a = even(a);
            b = even(b);
            auto x = even(a, 200), y = even(b, 200);
            for (int i = 0; i < 60; i++)
                a[i] = (a[i] + b[i]) * .5;
            result[name] = {std::move(a), max(separation(x, y), separation(y, x))};
        }
        ctx.record_cache("read.tracker",
                         {chrono::duration_cast<chrono::nanoseconds>(Clock::now() - t).count(), 0, 0, 0}, 1,
                         0);
        return result;
    } catch (...) {
        ctx.record_cache("read.tracker",
                         {chrono::duration_cast<chrono::nanoseconds>(Clock::now() - t).count(), 0, 0, 0}, 0,
                         1);
        throw;
    }
}

string photo_hash(NSData *data) {
    uint8_t raw[CC_SHA1_DIGEST_LENGTH];
    CC_SHA1(data.bytes, CC_LONG(data.length), raw);
    char hex[41];
    for (int j = 0; j < 20; j++)
        snprintf(hex + 2 * j, 3, "%02x", raw[j]);
    return hex;
}

bool Photo::front() const { return name == "front"; }

Photo::Photo(string tag)
    : name(tag), file("reference/" + string(front() ? "albedo_prop" : "side_profile") + ".jpg") {}

void Photo::decode(const StageContext &ctx, photo::Finder &app) {
    auto t = Clock::now();
    auto path = ctx.home / file;
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    require(data && data.length <= INT_MAX, "cannot read photo");
    digest = photo_hash(data);
    auto img = photo::Image(path);
    require([data isEqualToData:skin::read_data(path)], "photo changed during decode");
    cv::cvtColor(Mat(img.h, img.w, CV_8UC3, img.rgb.data()), im, cv::COLOR_RGB2BGR);
    match::note(ctx, "read.decode", t);
    if (name != "three_quarter")
        tracks = tracker(ctx, digest, im.cols, !front());
    auto sheet = app.sample.prepare(img);
    auto got = app.face(sheet, photo::Panel(img), false, true);
    require(got.has_value(), "no face found in reference");
    yaw = got->angles.x;
    high = got->height;
    for (auto p : got->marks)
        marks.emplace_back(p.x, p.y);
    places[@"marks"] = place(marks, .6);
}

NSDictionary *Photo::result() const {
    auto &c = camera;
    auto lens = @{
        @"yaw" : @(rounded(q[0], 1e4)),
        @"pitch" : @(rounded(q[1], 1e4)),
        @"roll" : @(rounded(q[2], 1e4)),
        @"zoom" : @(rounded(c.zoom, 1e4)),
        @"size" : @[ @(im.cols), @(im.rows) ],
        @"mid" : @[ @(c.mid[0]), @(c.mid[1]) ],
        @"at" : @[ @(rounded(c.at[0], 1e4)), @(rounded(c.at[1], 1e4)), @(rounded(c.at[2], 1e4)) ]
    };
    return @{
        @"photo" : @(file.c_str()),
        @"sha1" : @(digest.c_str()),
        @"size" : lens[@"size"],
        @"camera" : lens,
        @"places" : places,
        @"areas" : @(("measured/" + name + "_areas.png").c_str())
    };
}
} // namespace reader
