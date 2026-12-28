// Check photo suitability, pose and identity before reading landmarks.
// Offline photo acceptance. Models and calibration are read locally.
// Scores stay in memory, only the reference-compatible decisions are saved.
#include "face.hpp"
#include "core/transfer.hpp"
#include <sstream>
#include <iomanip>

namespace photo {
using namespace std;
using Maybe = optional<Face>;

string number(double value, int decimals = 0) {
    ostringstream out;
    out << fixed << setprecision(decimals) << value;
    return out.str();
}
const char *request(const string &key) {
    if (key == "side")
        return "Strict 90 degree side profile. Only ONE eye, ONE eyebrow and ONE nostril side are visible. "
               "The far eye, far lashes and far eyebrow are completely hidden behind the bridge of the nose. "
               "The nose points exactly at the edge of the picture. Shoulders edge-on: only the near "
               "shoulder is visible, the chest does not face the camera at all";
    if (key == "front")
        return "Exactly from the front, head and shoulders square to the camera, eyes level";
    if (key == "neck")
        return "Completely flat, shadowless light from all sides, also from below: the neck under the chin "
               "is as bright as the cheeks";
    if (key == "shine")
        return "Matte skin without any shine: no bright spots on forehead, nose or cheeks";
    if (key == "sides")
        return "Both halves of the face equally bright, no main light from one side";
    if (key == "wall")
        return "Plain, even background in neutral mid-grey #787878, no gradient, no vignette, no shadow";
    if (key == "person")
        return "The same person as in the attached front photo: same bone structure, same nose, lips, brows "
               "and hairline";
    if (key == "size")
        return "Larger picture: the head at least 600 pixels high";
    return nullptr;
}
struct Report {
    NSMutableArray *lines = [NSMutableArray array];
    int fail = 0, pass = 0, warn = 0;
    void add(const string &sheet, const string &rule, bool good, const string &measured,
             const string &ask = "", bool only_warn = false) {
        string status = good ? "PASS" : only_warn ? "WARN" : "FAIL";
        if (good)
            pass++;
        else if (only_warn)
            warn++;
        else
            fail++;
        cout << status << "  " << sheet << ": " << rule << ": " << measured << "\n";
        NSMutableDictionary *line = [@{
            @"sheet" : @(sheet.c_str()),
            @"rule" : @(rule.c_str()),
            @"measured" : @(measured.c_str()),
            @"result" : @(status.c_str())
        } mutableCopy];
        auto why = request(ask);
        if (!good && why) {
            line[@"ask_for"] = @(why);
            if (!only_warn)
                cout << "      ask for: " << why << "\n";
        }
        [lines addObject:line];
    }
    void finish() {
        cout << "\n"
             << (fail ? "REJECT: " + to_string(fail) + " failed" : "OK: nothing failed") << ", " << warn
             << " to look at yourself, " << pass << " passed\n";
        auto data =
            [NSJSONSerialization dataWithJSONObject:@{
                @"ok" : @(!fail),
                @"checks" : lines
            }
                                            options:NSJSONWritingSortedKeys | NSJSONWritingPrettyPrinted
                                              error:nullptr];
        auto path = Path(getenv("LIKENESS_TRACE")) / "check.json";
        require(data && [data writeToFile:@(path.c_str()) atomically:YES], "cannot publish photo checks");
        if (fail)
            throw StageRejected{};
    }
    void angle(const string &name, const Maybe &face, const string &want, bool warn_only = false) {
        if (!face)
            return add(name, "face found", false, "no face found", want, warn_only);
        auto yaw = abs(face->angles.x), roll = abs(face->angles.y);
        if (want == "side") {
            string look = yaw >= 80 && yaw < 83
                              ? " Look yourself: far eye, far lashes and far brow must not show at all"
                              : "";
            add(name, "true 90 degree profile", yaw >= 83,
                "reads " + number(yaw) + " degrees; 83 or more passes, below 80 fails." + look, "side",
                warn_only || yaw >= 80);
        } else if (want == "front")
            add(name, "straight from the front", yaw <= 5 && roll <= 5,
                "turned " + number(yaw) + ", tilted " + number(roll) + " degrees; at most 5", "front",
                warn_only);
        else
            add(name, "three-quarter view", yaw >= 35 && yaw <= 55,
                "reads " + number(yaw) + " degrees; 45 is asked for, 35 to 55 is fine", "", true);
    }
    void person(const string &name, const Maybe &a, const Maybe &b, double minimum) {
        if (!a || !b)
            return;
        double similarity = 0;
        for (int i = 0; i < 512; i++)
            similarity += double(a->embedding[i]) * b->embedding[i];
        add(name, "same person as the front photo", similarity >= minimum,
            "likeness " + number(similarity, 2) + "; at least " + number(minimum, 2), "person");
    }
    void wall(const string &name, const Image &im, bool warn_only) {
        int r = max(6, im.w / 50);
        double dark = 256, bright = 0, tint = 0;
        for (int top : {r / 2, im.h / 4})
            for (int left : {r / 2, im.w - 3 * r}) {
                double sums[3] = {};
                int count = 0;
                for (int y = max(0, top); y < min(im.h, top + 2 * r); ++y)
                    for (int x = max(0, left); x < min(im.w, left + 2 * r); ++x, ++count)
                        for (int c = 0; c < 3; c++)
                            sums[c] += im.rgb[(y * im.w + x) * 3 + c];
                require(count > 0, "photo too small for wall measurement");
                double mid = (sums[0] + sums[1] + sums[2]) / (3 * count);
                dark = min(dark, mid);
                bright = max(bright, mid);
                tint = max(tint, (*max_element(sums, sums + 3) - *min_element(sums, sums + 3)) / count);
            }
        add(name, "grey wall", dark >= 110 && bright <= 130 && tint <= 6,
            number(dark) + " to " + number(bright) + ", colour cast " + number(tint) +
                "; 120 is asked for, 10 more or less is fine",
            "wall", warn_only);
    }
    void lighting(const string &name, const Image &im, const Face &f) {
        const auto &lut = srgb::table();
        auto m = f.marks;
        auto eyes = (m[38] + m[88]) * .5, chin = m[0], nose = m[86], across = m[88] - m[38];
        double high = (chin - eyes).norm();
        require(across.norm() > 0 && high > 0, "invalid face landmarks");
        across = across * (.42 * high / across.norm());
        int r = max(3, int(high * .03));
        vector<double> samples;
        auto area = [&](int cx, int cy, int sx, int sy, int end) {
            for (int y = max(0, cy - sy); y < min(im.h, cy + sy + end); y++)
                for (int x = max(0, cx - sx); x < min(im.w, cx + sx + end); x++) {
                    auto rgb = &im.rgb[(y * im.w + x) * 3];
                    samples.push_back(.2126 * lut[rgb[0]] + .7152 * lut[rgb[1]] + .0722 * lut[rgb[2]]);
                }
        };
        auto percentile = [&](double q) {
            if (samples.empty())
                return numeric_limits<double>::quiet_NaN();
            sort(samples.begin(), samples.end());
            double pos = (samples.size() - 1) * q;
            auto from = size_t(pos);
            return samples[from] + (pos - from) * (samples[size_t(ceil(pos))] - samples[from]);
        };
        auto spot = [&](Point at) {
            samples.clear();
            area(int(nearbyint(at.x)), int(nearbyint(at.y)), r, r, 1);
            return percentile(.5);
        };
        double left = spot(nose - across), right = spot(nose + across), cheeks = (left + right) / 2,
               neck = spot(chin + Point{0, high * .08});
        for (double down : {.11, .14, .17})
            neck = min(neck, spot(chin + Point{0, high * down}));
        add(name, "no shadow under the chin", neck >= .5 * cheeks,
            "the neck has " + number(neck / cheeks * 100) +
                "% of the light on the cheeks; at least 50% is needed",
            "neck");
        add(name, "both sides equally lit", abs(left - right) <= .15 * cheeks,
            "the cheeks differ by " + number(abs(left - right) / cheeks * 100) + "%; at most 15%", "sides");
        samples.clear();
        for (auto p : {eyes - Point{0, high * .45}, (eyes + nose) * .5, nose})
            area(int(p.x), int(p.y), 3 * r, 2 * r, 0);
        double top = percentile(.95);
        add(name, "no shine", top <= 1.4 * cheeks,
            "forehead and nose are up to " + number(top / cheeks, 2) +
                " times as bright as the cheeks; at most 1.40",
            "shine");
    }
};

struct SheetResult {
    string name;
    unique_ptr<Image> image;
    array<Maybe, 3> faces;
};

void run(const StageContext &ctx) {
    auto dir = ctx.home / "reference";
    require(filesystem::is_directory(dir), "missing photo directory");
    auto t = Clock::now();
    init_ort();
    auto model_path = getenv("LIKENESS_ANTELOPE");
    require(model_path || getenv("HOME"), "missing local model directory");
    Path models = model_path ? Path(model_path) : Path(getenv("HOME")) / ".insightface/models/antelopev2";
    Finder finder(ctx, models);
    tick(ctx, "cpu.model_load", t);
    array<string, 5> kinds{"albedo_prop", "side_profile", "three_quarter", "matte_clay", "full_body"};
    array<future<SheetResult>, 5> tasks;
    for (int i = 0; i < 5; i++) {
        for (auto ext : {".png", ".jpg", ".jpeg"}) {
            auto path = dir / (kinds[i] + ext);
            if (!filesystem::is_regular_file(path))
                continue;
            tasks[i] = async(launch::async, [&, i, path]() {
                @autoreleasepool {
                    SheetResult result;
                    result.name = path.filename().string();
                    auto start = Clock::now();
                    result.image = make_unique<Image>(path);
                    tick(ctx, kinds[i] + ".decode", start);
                    auto sheet = finder.sample.prepare(*result.image);
                    for (int j = 0; j < (i < 3 ? 1 : 3); j++)
                        result.faces[j] =
                            finder.face(sheet, Panel(*result.image, i < 3 ? -1 : j), j == 0, i == 0);
                    return result;
                }
            });
            break;
        }
    }
    Report rep;
    Maybe front;
    for (int i = 0; i < 5; i++) {
        if (!tasks[i].valid()) {
            if (i < 2)
                rep.add(kinds[i], "the sheet is there", false, "missing");
            continue;
        }
        auto result = tasks[i].get();
        t = Clock::now();
        const auto &name = result.name;
        auto &f = result.faces[0];
        if (i >= 3) {
            const char *angles[] = {"front", "three-quarter", "side"};
            for (int j = 0; j < 3; j++)
                rep.angle(name + ", " + angles[j] + " view", result.faces[j], angles[j], i == 4);
            if (i == 4)
                rep.wall(name, *result.image, true);
            rep.person(name + ", front view", f, front, .35);
        } else {
            rep.angle(name, f, i == 0 ? "front" : i == 1 ? "side" : "three-quarter");
            rep.wall(name, *result.image, false);
            if (f) {
                rep.add(name, "large enough", f->height >= 450,
                        "the face is " + number(f->height) +
                            " pixels high; 450 or more keeps pores and lashes",
                        "size", true);
                if (i == 0)
                    rep.lighting(name, *result.image, *f);
                else
                    rep.person(name, f, front, .5);
            }
            if (i == 0)
                front = f;
        }
        tick(ctx, kinds[i] + ".rules", t);
    }
    rep.finish();
}
} // namespace photo
void stage_check(const StageContext &ctx) { photo::run(ctx); }
