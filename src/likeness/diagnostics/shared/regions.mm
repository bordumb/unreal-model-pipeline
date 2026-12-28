// Estimate sensitivity to local reference residuals. No diagnostic pixels are saved.
#include "photos/face.hpp"
#include <iomanip>
#include <fstream>
#import <Foundation/Foundation.h>
#include <map>
#include <numeric>
#include <mutex>
#include <sstream>
using namespace photo;

static double similarity(const Face &a, const Face &b) {
    return std::inner_product(a.embedding.begin(), a.embedding.end(), b.embedding.begin(), 0.);
}

// The four inputs alternate reference and render, front before profile.
// Keep the control in the report without using it to fail the fitted pair.
static int studio(Finder &finder, char **args) {
    std::array<Face, 4> faces;
    Path out(args[4]);
    std::ofstream marks(out / "pair.marks");
    marks << std::setprecision(17);
    for (int i = 0; i < 4; ++i) {
        Image im(args[i]);
        auto hit = finder.face(finder.sample.prepare(im), Panel(im), true, true);
        require(bool(hit), ("no face in Studio check input " + std::to_string(i)).c_str());
        faces[i] = *hit;
        marks << "[";
        for (size_t j = 0; j < hit->marks.size(); ++j) {
            auto p = hit->marks[j];
            marks << (j ? "," : "") << "[" << p.x << "," << p.y << "]";
        }
        marks << "]\n";
    }
    marks.close();
    require(bool(marks), "could not write pair.marks");
    NSMutableArray *rows = [NSMutableArray array];
    bool ok = true;
    auto check = [&](int a, int b, NSString *sheet, NSString *rule, bool control = false) {
        double score = similarity(faces[a], faces[b]);
        require(std::isfinite(score), "invalid embedding similarity");
        bool pass = score >= .8;
        ok &= pass || control;
        NSMutableDictionary *row = [NSMutableDictionary dictionaryWithDictionary:@{
            @"sheet" : sheet,
            @"rule" : rule,
            @"result" : pass ? @"PASS" : @"FAIL",
            @"measured" : [NSString stringWithFormat:@"likeness %.2f; at least 0.80", score]
        }];
        if (!pass)
            row[@"ask_for"] = @"The same person as in the attached front photo: same bone structure, same "
                              @"nose, lips, brows and hairline";
        [rows addObject:row];
    };
    check(0, 1, @"front", @"Studio front against original front");
    check(2, 3, @"profile", @"Studio profile against original profile");
    check(1, 3, @"Studio pair", @"Studio front against Studio profile");
    check(0, 2, @"Original pair", @"Original front against original profile (control)", true);
    NSData *data = [NSJSONSerialization dataWithJSONObject:rows options:NSJSONWritingPrettyPrinted error:nil];
    require([data writeToFile:@((out / "likeness.json").c_str()) atomically:YES],
            "could not write likeness.json");
    return ok ? 0 : 2;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            const bool alignment = argc == 5 && std::string_view(argv[4]) == "--alignment";
            const bool controls = argc == 6 && std::string_view(argv[4]) == "--pair";
            const bool paired = argc == 7 && std::string_view(argv[1]) == "--studio";
            require(argc == 4 || alignment || controls || paired,
                    "usage: regions ORIGINAL STUDIO OTHER_STUDIO [--alignment | --pair OTHER_ORIGINAL]");
            auto start = Clock::now();
            StageContext ctx{};
            std::map<std::string, int64_t> spans;
            std::mutex telemetry;
            ctx.record = [&](const auto &name, const Timing &t) {
                std::lock_guard lock(telemetry);
                spans[name] += t.elapsed_ns;
            };
            init_ort();
            auto path = getenv("LIKENESS_ANTELOPE");
            require(path || getenv("HOME"), "missing local model directory");
            Finder finder(ctx, path ? Path(path) : Path(getenv("HOME")) / ".insightface/models/antelopev2",
                          true, false);
            if (paired) {
                int result = studio(finder, argv + 2);
                for (const auto &[name, ns] : spans)
                    std::cerr << name << " ms " << ns / 1e6 << "\n";
                return result;
            }
            Image ref(argv[1]), lit(argv[2]), other(argv[3]);
            require(ref.w == lit.w && ref.h == lit.h, "matched original and Studio grids required");
            auto face = [&](const Image &im) {
                auto hit = finder.face(finder.sample.prepare(im), Panel(im), true, false);
                require(bool(hit), "face missing");
                return *hit;
            };
            auto a = face(ref), b = face(lit), c = face(other);
            auto box = finder.detect(finder.sample.prepare(lit), Panel(lit));
            require(bool(box), "need an uncropped detection");
            double base = similarity(a, b), pair = similarity(b, c);
            std::cout << std::fixed << std::setprecision(4) << "native control " << base << " pair " << pair
                      << "\n";
            double step = b.height / 5.;
            if (controls) {
                Image second(argv[5]);
                require(second.w == other.w && second.h == other.h, "opposite grid mismatch");
                auto d = face(second);
                // The reference difference contains pose, expression and
                // lighting together. This is a projection, not a pose estimator.
                double original = similarity(a, d), length = std::sqrt(std::max(0., 2. - 2. * original));
                require(length > 1e-3, "reference pair is indistinguishable");
                double along = (base - similarity(a, c) - similarity(b, d) + similarity(c, d)) / length;
                double squared = std::max(0., 2. - 2. * pair);
                std::cout << "original_pair " << original << " other_same_view " << similarity(c, d)
                          << " studio_vs_other_original " << similarity(b, d) << " other_studio_vs_original "
                          << similarity(c, a) << '\n'
                          << "distance " << std::sqrt(squared) << " threshold_distance " << std::sqrt(.4)
                          << " parallel " << along << " perpendicular "
                          << std::sqrt(std::max(0., squared - along * along)) << '\n';
            }
            require(step >= 8 && step <= lit.h, "unusable face scale");
            if (alignment) {
                const auto orig = finder.detect(finder.sample.prepare(ref), Panel(ref));
                require(bool(orig), "need an uncropped original detection");
                const auto src = orig->align(), dst = box->align();
                auto scale = [](Warp w) { return std::hypot(w.a, w.b); };
                std::cout << "scale_ratio " << scale(dst) / scale(src) << " angle_delta_deg "
                          << (std::atan2(dst.b, dst.a) - std::atan2(src.b, src.a)) * 180 / std::numbers::pi
                          << "\n";
                std::cout << "anchor ref_x ref_y studio_x studio_y drift_px\n";
                for (size_t i = 0; i < orig->kps.size(); ++i) {
                    auto u = orig->kps[i], v = box->kps[i];
                    std::cout << i << ' ' << u.x << ' ' << u.y << ' ' << v.x << ' ' << v.y << ' '
                              << (u - v).norm() << '\n';
                }
                // Hold one transform fixed to isolate the contribution of
                // detector drift. These ablations never enter the scorecard.
                auto fixed = [&](const Image &im, Warp transform) {
                    auto tensor = finder.sample.tensor(finder.sample.prepare(im), Panel(im), 2, 112, 112, 112,
                                                       transform);
                    auto begin = Clock::now();
                    auto result = finder.identity->run(tensor);
                    auto values = Network::values(result[0], 512);
                    Face f{};
                    std::copy_n(values, 512, f.embedding.begin());
                    auto norm = std::sqrt(similarity(f, f));
                    require(norm > 0, "invalid diagnostic embedding");
                    for (auto &v : f.embedding)
                        v /= norm;
                    tick(ctx, "cpu.embedding", begin);
                    return f;
                };
                auto same = fixed(lit, src);
                std::cout << "diagnostic_only original_alignment same_view " << similarity(a, same)
                          << " opposite_view " << similarity(same, c) << '\n';
                std::cout << "diagnostic_only studio_alignment same_view " << similarity(fixed(ref, dst), b)
                          << '\n';
            } else if (!controls)
                std::cout << "x y radius mean_abs_delta local_sensitivity pair_sensitivity\n";
            // Independent probes share immutable inputs and inference sessions.
            // Collect by grid index so completion order never changes the report.
            if (!alignment && !controls) {
                std::array<std::string, 49> lines;
                auto probeAt = [&](int index) {
                    int j = index / 7 - 1, k = index % 7 - 3;
                    int cx = std::lround((box->x + box->right) / 2 + step * k);
                    int cy = std::lround(box->y + step * (j + .5));
                    int r = std::lround(step * 1.15);
                    if (cx < 0 || cy < 0 || cx >= lit.w || cy >= lit.h)
                        return;
                    Image probe = lit;
                    double change = 0, weight = 0;
                    for (int y = std::max(0, cy - r); y < std::min(lit.h, cy + r); ++y)
                        for (int x = std::max(0, cx - r); x < std::min(lit.w, cx + r); ++x) {
                            double d = std::hypot(x - cx, y - cy) / r;
                            if (d >= 1)
                                continue;
                            double w = .5 * (1 + std::cos(std::numbers::pi * d));
                            for (int t = 0; t < 3; ++t) {
                                auto index = 3 * (size_t(y) * lit.w + x) + t;
                                auto delta = int(ref.rgb[index]) - lit.rgb[index];
                                change += w * std::abs(delta);
                                weight += w;
                                probe.rgb[index] = std::lround(lit.rgb[index] + w * delta);
                            }
                        }
                    auto f = face(probe);
                    std::ostringstream row;
                    row << std::fixed << std::setprecision(4) << cx << ' ' << cy << ' ' << r << ' '
                        << change / weight << ' ' << similarity(a, f) - base << ' ' << similarity(c, f) - pair
                        << '\n';
                    lines[index] = row.str();
                };
                std::array<std::future<void>, 4> workers;
                for (int i = 0; i < 4; ++i)
                    workers[i] = std::async(std::launch::async, [&, i] {
                        for (int j = i; j < int(lines.size()); j += 4)
                            probeAt(j);
                    });
                for (auto &w : workers)
                    w.get();
                for (const auto &line : lines)
                    std::cout << line;
            }
            for (const auto &[name, ns] : spans)
                std::cerr << name << " ms " << ns / 1e6 << "\n";
            std::cerr << "CPU total s " << std::chrono::duration<double>(Clock::now() - start).count()
                      << "\n";
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
    return 0;
}
