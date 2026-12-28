// Fit the whole hairstyle and publish the best static and articulated meshes together.
#include "comb.hpp"
#include "beard.hpp"
#include "coils.hpp"
#include "layers.hpp"
#include "grain.hpp"
#include "photos/fringe.hpp"
#include "bun.hpp"
#include "comb_audit.hpp"
#include <cstdlib>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <system_error>

namespace hair {
namespace fs = std::filesystem;
namespace {
// Prepare each complete GLB before replacing any previous version. Retain
// hard links to the old files until all renames succeed, including the nape.
class Pending {
    Path target, temp;
    std::vector<std::string> files;
    bool keep = false;

  public:
    explicit Pending(const Path &dest) : target(dest) {
        require(!fs::is_symlink(target), "invalid hair destination");
        fs::create_directories(target);
        std::string pattern = (target / ".comb-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw std::system_error(errno, std::generic_category(), "cannot stage hair");
        temp = pattern;
    }
    ~Pending() {
        std::error_code ec;
        if (!keep)
            fs::remove_all(temp, ec);
    }
    Path file(const std::string &stem, const std::string &extension = ".glb") {
        auto path = stem + extension;
        auto existing = target / path;
        require(!fs::is_symlink(existing) && (!fs::exists(existing) || fs::is_regular_file(existing)),
                "unsafe hair output");
        if (fs::exists(existing))
            fs::create_hard_link(existing, temp / (path + ".old"));
        files.push_back(path);
        return temp / path;
    }
    void publish() {
        size_t done = 0;
        try {
            for (auto &f : files) {
                fs::rename(temp / f, target / f);
                ++done;
            }
        } catch (...) {
            keep = true;
            while (done) {
                auto &name = files[--done];
                Path old = temp / (name + ".old");
                if (fs::exists(old))
                    fs::rename(old, target / name);
                else
                    fs::remove(target / name);
            }
            keep = false;
            throw;
        }
    }
};
int count(const Bundles &bundles) {
    int total = 0;
    for (auto &b : bundles)
        total += b.count();
    return total;
}
} // namespace

void Comb::publish(const Bundles &bundles, const Stand &stand, const FibreTraits &beard) {
    auto t = Clock::now();
    if constexpr (LL_PHOTO_HAIRLINE)
        require(g.photo_hairline && clearance && clearance->packed.size() == 1 + g.views.size(),
                "missing posed geometry");
    int promoted = 0;
    Bundles still;
    std::vector<Bundles> moving(1 + g.views.size());
    for (auto &b : bundles) {
        auto held = carry(b.p);
        int k = b.steps;
        B keep(b.count(), 1), moves(b.count());
        each(
            b.count(),
            [&](int i) {
                auto line = b.p.data() + i * k;
                for (size_t v = 0; v < g.views.size(); v++) {
                    auto pose = held.data() + v * b.p.size() + i * k;
                    for (int j = 0; j < k; j++) {
                        if (j && length(pose[j] - pose[j - 1]) >= 1.8 * length(line[j] - line[j - 1]) + .1)
                            keep[i] = 0;
                        if (length(pose[j] - line[j]) > .03)
                            moves[i] = 1;
                    }
                }
            },
            128);
        if constexpr (LL_PHOTO_HAIRLINE) {
            // These hairs would be stationary in the output. If the rest path
            // intersects a posed surface, retain its already-cleared motion.
            int prior = std::count(moves.begin(), moves.end(), 1);
            each(
                b.count(),
                [&](int i) {
                    if (!keep[i] || moves[i])
                        return;
                    auto rest = std::span<const V>(b.p).subspan(i * k, k);
                    for (size_t v = 1; v < clearance->solids.size(); v++)
                        if (clearance->fault(v, rest, b.width[i])) {
                            moves[i] = 1;
                            break;
                        }
                },
                64);
            promoted += std::count(moves.begin(), moves.end(), 1) - prior;
        }
        still.emplace_back(k);
        for (auto &v : moving)
            v.emplace_back(k);
        for (int i = 0; i < b.count(); i++) {
            if (!keep[i])
                continue;
            auto p = b.p.data() + i * k;
            if (!moves[i])
                still.back().append(b, i, p);
            else {
                moving[0].back().append(b, i, p);
                for (size_t v = 0; v < g.views.size(); v++)
                    moving[v + 1].back().append(b, i, held.data() + v * b.p.size() + i * k);
            }
        }
    }
    event(ctx, "hair.partition", t);
    if constexpr (LL_PHOTO_HAIRLINE) {
        std::printf("solid retained %d sub-threshold motions for clearance\n", promoted);
        t = Clock::now();
        try {
            clearance->verify(still, moving);
        } catch (...) {
            event(ctx, "hair.solid.clear", t);
            throw;
        }
        event(ctx, "hair.solid.clear", t);
    }
    Pending pending(ctx.home / "hair");
    int triangles = write(ctx, pending.file("Hair"), still, stand, g.photo_hairline,
                          g.photo_hairline ? clearance->packed : Checks{});
    for (size_t j = 0; j < moving.size(); j++) {
        auto name = j ? "Nape_" + g.views[j - 1].name : "Nape";
        int n = write(ctx, pending.file(name), moving[j], stand, g.photo_hairline,
                      g.photo_hairline ? Checks{clearance->packed.at(j)} : Checks{});
        if (!j)
            triangles += n;
    }
    t = Clock::now();
    if constexpr (LL_PHOTO_HAIRLINE) {
        clearance.reset();
        auto page = [NSMutableDictionary dictionary];
        for (size_t j = 0; j < g.views.size(); ++j) {
            const auto &v = g.views[j];
            page[@(v.name.c_str())] = grain_map(v, stand, still, moving[j+1], pending.file("grain_"+v.name, ".png"),
                                                  crown_bands.empty() ? cv::Mat() : crown_bands.at(j));
        }
        auto data = [NSJSONSerialization dataWithJSONObject:page options:NSJSONWritingSortedKeys error:nullptr];
        auto grain = pending.file("grain", ".json");
        require([data writeToFile:@(grain.c_str()) atomically:YES], "cannot save grain maps");
        event(ctx, "hair.reflectance", t);
        if (beard.enabled) {
            t = Clock::now();
            write_beard(g, stand, pending.file("Beard"), beard);
            event(ctx, "hair.beard", t);
        }
        t = Clock::now();
    }
    pending.publish();
    event(ctx, "hair.publish", t);
    std::cout << ctx.id << " " << (g.knot ? "tied" : "loose") << " hair, " << count(bundles) << " hairs, "
              << triangles << " triangles, " << count(moving.front()) << " hairs go with the neck\n";
}

namespace {
void twist_best(const Comb &comb, const Knot &knot, Bundles &best, const std::vector<Target> &targets,
                double fitted_outline, const std::vector<cv::Mat> &fitted, Audit &audit) {
    require(best.size() == 6, "missing tied hair layers");
    const auto &views = comb.g.views;
    auto start = Clock::now();
    refine_bun(best[3], best[4], best[5], knot);
    event(comb.ctx, "hair.twist", start);
    auto measure = [&](const std::vector<cv::Mat> &masks) {
        auto t = Clock::now();
        std::vector<Gap> gaps;
        double worst = 0, area = 0;
        for (size_t i = 0; i < views.size(); ++i) {
            auto gap = targets[i].apart(masks[i]);
            worst = std::max(worst, gap.outline);
            area += gap.missing + gap.extra;
            gaps.push_back(gap);
        }
        event(comb.ctx, "hair.twist_gaps", t);
        return std::pair{std::pair{worst, area}, gaps};
    };
    auto styled = comb.drawn(best);
    auto result = measure(styled);
    // A longer wrap can change density at the measured edge. If that
    // worsens the outline, try the same contour fit as the original knot.
    for (size_t i = 0; i < views.size(); ++i) {
        if (views[i].name != "side" || result.first.first <= fitted_outline)
            continue;
        start = Clock::now();
        Knot adjusted = knot;
        adjusted.mend(views[i], targets[i].want, styled[i]);
        std::array<Points, 3> previous;
        for (int j = 0; j < 3; ++j) {
            auto &path = best[3 + j].p;
            previous[j] = path;
            each(
                path.size(),
                [&](int k) {
                    V r = path[k] - knot.mid;
                    path[k] = knot.mid + r * (adjusted.swollen(r) / knot.swollen(r));
                },
                512);
        }
        event(comb.ctx, "hair.twist_fit", start);
        auto candidate = comb.drawn(best);
        auto next = measure(candidate);
        if (next.first < result.first) {
            result = std::move(next);
            styled = std::move(candidate);
        } else
            for (int j = 0; j < 3; ++j)
                best[3 + j].p.swap(previous[j]);
    }
    start = Clock::now();
    for (size_t i = 0; i < views.size(); ++i) {
        auto gap = result.second[i];
        double area = cv::countNonZero(styled[i] != fitted[i]) / square(targets[i].px);
        std::printf("twist %s silhouette xor %.12g cm2\n", views[i].name.c_str(), area);
        auto m = styled[i].isContinuous() ? styled[i] : styled[i].clone();
        audit.raw("twist-" + views[i].name, m.data, m.total());
        std::printf("twist %s missing %.12g cm2 extra %.12g cm2 outline %.12g cm\n", views[i].name.c_str(),
                    gap.missing, gap.extra, gap.outline);
    }
    event(comb.ctx, "hair.twist_outline", start);
}

void color_photo_fibres(const Comb &comb, Bundles &bundles, const FibreTraits &traits) {
    if (!traits.gray_ratio && traits.ellipticity <= 1.5)
        return;
    const auto &g = comb.g;
    double floor = traits.ellipticity > 1.5 ? .32 + .08 * (traits.ellipticity - 1.5) : 0.;

    const bool pepper = traits.pattern == "coily" && traits.gray_ratio > 0 && traits.gray_distribution != "uniform";
    // Build normalized per-view observed hair brightness + silver evidence maps.
    std::vector<cv::Mat> view_score(g.views.size());
    std::vector<cv::Mat> strand_front_depth(g.views.size());
    for (size_t v = 0; v < g.views.size(); ++v) {
        const auto &view = g.views[v];
        cv::Mat log_luma(view.h, view.w, CV_64F);
        D samples;
        samples.reserve(view.w * view.h / 4);
        for (int y = 0; y < view.h; ++y)
            for (int x = 0; x < view.w; ++x) {
                V c = view.colour.at<V>(y, x);
                double l = .2126 * c[0] + .7152 * c[1] + .0722 * c[2];
                double lv = std::log(l + .008);
                log_luma.at<double>(y, x) = lv;
                if (view.hair.at<uchar>(y, x) && view.clear.at<uchar>(y, x))
                    samples.push_back(lv);
            }
        cv::GaussianBlur(log_luma, log_luma, {}, .10 * view.near);
        cv::Mat silv = cv::Mat::zeros(view.h, view.w, CV_64F);
#if LL_PHOTO_HAIRLINE
        if (v < comb.openings.size()) {
            silv = silver_support(view.colour, view.hair, view.clear, comb.openings[v], view.near);
            cv::GaussianBlur(silv, silv, {}, .12 * view.near);
        }
#endif
        double med = samples.empty() ? -2.8 : percentile(samples, .50);
        double spread = samples.size() >= 32
                            ? std::max(.20, percentile(samples, .82) - percentile(samples, .18))
                            : .45;
        cv::Mat flecks;
        if (pepper)
            flecks = silver_detail(view.colour, view.hair, view.near);
        cv::Mat sc(view.h, view.w, CV_64F);
        for (int y = 0; y < view.h; ++y)
            for (int x = 0; x < view.w; ++x) {
                double z = (log_luma.at<double>(y, x) - med) / spread;
                double grey = silv.at<double>(y, x);
                if (pepper) {
                    double signal = flecks.at<double>(y, x);
                    sc.at<double>(y, x) = std::clamp(12 * signal + .48 * grey + .28 * std::min(z, 1.), -1., 3.);
                } else
                    sc.at<double>(y, x) = std::clamp(z + 1.15 * grey, -2.2, 2.8);
            }
        view_score[v] = std::move(sc);
        strand_front_depth[v] = cv::Mat(view.h, view.w, CV_64F, cv::Scalar(1e5));
    }

    // Pre-project frontmost strand depth in each view so buried fibres don't steal surface highlights.
    std::vector<Points> carried(bundles.size());
    for (size_t bi = 0; bi < bundles.size(); ++bi) {
        if (bi == 1 || !bundles[bi].count())
            continue;
        carried[bi] = comb.carry(bundles[bi].p);
        const auto &b = bundles[bi];
        int k = b.steps;
        for (size_t v = 0; v < g.views.size(); ++v) {
            const auto &view = g.views[v];
            auto &zbuf = strand_front_depth[v];
            for (int i = 0; i < b.count(); ++i) {
                const V *line = carried[bi].data() + v * b.p.size() + i * k;
                bool mirror = view.name == "side" && line[0][0] * view.cam.at[0] < 0;
                if (mirror)
                    continue;
                for (int j = 1; j < k; ++j) {
                    V q = view.at(line[j]);
                    int px = cvRound(q[0]), py = cvRound(q[1]);
                    if (px >= 0 && px < view.w && py >= 0 && py < view.h && q[2] > 0)
                        zbuf.at<double>(py, px) = std::min(zbuf.at<double>(py, px), q[2]);
                }
            }
        }
    }
    for (size_t v = 0; v < g.views.size(); ++v)
        cv::erode(strand_front_depth[v], strand_front_depth[v], cv::Mat::ones(5, 5, CV_8U));

    Random rng(29);
    for (size_t bi = 0; bi < bundles.size(); ++bi) {
        // Keep best[1] (the thick 0.05 cm undercoat core blocker layer) dark in shadow.
        if (bi == 1 || !bundles[bi].count())
            continue;
        auto &b = bundles[bi];
        int n = b.count(), k = b.steps;
        b.roughness.assign(n, floor);
        if (!(traits.gray_ratio > 0.))
            continue;
        if (traits.gray_distribution == "uniform") {
            finish_fibre_colour(b, traits, g.ears);
            continue;
        }

        // Preserve strands already explicitly tinted white by fill_temples(..., true).
        B pre_white(n, 0);
        int already_white = 0;
        Points roots(n);
        for (int i = 0; i < n; ++i) {
            roots[i] = b.p[i * k];
            if (b.tint[i][0] > .50) {
                pre_white[i] = 1;
                b.roughness[i] = std::max(floor, traits.white_roughness);
                ++already_white;
            }
        }
        int target_white = std::clamp(int(std::nearbyint(n * traits.gray_ratio)), 0, n);
        int need = std::max(0, target_white - already_white);
        if (!need)
            continue;

        // Micro-lock coherence (~1.8 mm root neighborhood) so adjacent hairs form crisp silver/dark threads.
        Tree root_tree(roots);
        D raw_noise(n), cluster(n);
        for (int i = 0; i < n; ++i)
            raw_noise[i] = rng.normal();
        each(n, [&](int i) {
            auto nb = root_tree.query<6>(roots[i]);
            double s = 0., wsum = 0.;
            for (int m = 0; m < 6; ++m) {
                double w = std::exp(-square(nb.d[m] / .18));
                s += w * raw_noise[nb.ids[m]];
                wsum += w;
            }
            cluster[i] = (wsum > 1e-9) ? (s / std::sqrt(wsum)) : raw_noise[i];
        });

        // Multi-view photo evidence along visible mid/outer strand segments.
        D photo_ev(n, 0.);
        const auto &held = carried[bi];
        each(n, [&](int i) {
            double num = 0., den = 0.;
            for (size_t v = 0; v < g.views.size(); ++v) {
                const auto &view = g.views[v];
                const V *line = held.data() + v * b.p.size() + i * k;
                bool mirror = view.name == "side" && line[0][0] * view.cam.at[0] < 0;
                double vw = mirror ? .28 : 1.;
                for (int j = 1; j < k; ++j) {
                    V pt = mirror ? flip(line[j]) : line[j];
                    V q = view.at(pt);
                    if (q[0] < 0 || q[0] >= view.w - 1 || q[1] < 0 || q[1] >= view.h - 1)
                        continue;
                    if (q[2] > view.read(view.far, q, 1e5) + .05)
                        continue;
                    double front_z = strand_front_depth[v].at<double>(cvRound(q[1]), cvRound(q[0]));
                    double vis = mirror ? .5 : (1. - step(q[2] - front_z, .12, .65));
                    double tip_w = vw * (.35 + .65 * double(j) / std::max(1, k - 1)) * std::max(.12, vis);
                    num += tip_w * view.read(view_score[v], q, 0.);
                    den += tip_w;
                }
            }
            if (den > 1e-6)
                photo_ev[i] = num / den;
        });

        D temple_dist(n, INFINITY);
        for (const auto &ear : g.ears) {
            if (ear.empty())
                continue;
            V center{};
            double low = INFINITY, high = -INFINITY;
            for (V p : ear) {
                center = center + p;
                low = std::min(low, p[2]);
                high = std::max(high, p[2]);
            }
            double eh = std::max(1e-3, high - low);
            center = center / ear.size() + V{0, .45, .50} * eh;
            for (int i = 0; i < n; ++i)
                temple_dist[i] = std::min(temple_dist[i], length(roots[i] - center) / eh);
        }

        I candidates;
        candidates.reserve(n - already_white);
        D rank(n, -1e9);
        for (int i = 0; i < n; ++i) {
            if (pre_white[i])
                continue;
            double gumbel = -std::log(-std::log1p(-rng.unit()));
            double temple_boost = 1. - step(temple_dist[i], .55, 1.55);
            double r = gumbel + .78 * photo_ev[i] + 1.15 * temple_boost + .68 * cluster[i];
            if (traits.gray_distribution == "temples")
                r -= .5 * square(temple_dist[i]);
            if (pepper) {
                // Root noise preserves separate dark and silver curls even at a
                // bright temple. Let direct camera evidence outrank the prior.
                double prior = traits.gray_distribution == "temples" ? .60 * temple_boost : 0.;
                r = .75 * gumbel + 1.75 * photo_ev[i] + prior + .48 * cluster[i];
            }
            rank[i] = r;
            candidates.push_back(i);
        }
        need = std::min<int>(need, candidates.size());
        if (pepper)
            std::printf("Photo silver %d of %d retained curls, %zu views\n", need, n, g.views.size());
        std::nth_element(candidates.begin(), candidates.begin() + need, candidates.end(),
                         [&](int a, int c) { return rank[a] == rank[c] ? a < c : rank[a] > rank[c]; });
        for (int j = 0; j < need; ++j) {
            int i = candidates[j];
            double temple_boost = 1. - step(temple_dist[i], .55, 1.45);
            double ev = std::clamp(photo_ev[i], -1.0, 1.8);
            double white_val = std::clamp(.48 + .09 * ev + .18 * temple_boost + .16 * rng.unit(), .44, .92);
            if (pepper)
                white_val = std::clamp(.63 + .13 * ev + .10 * rng.unit(), .53, .97);
            b.tint[i].fill(white_val);
            b.roughness[i] = std::max(floor, traits.white_roughness);
        }
    }
}
} // namespace
namespace {
// A short cut can contain smooth scalp and dense stubble under the same
// segmentation label. Estimate local strand support in physical units.
// Exclude silhouette pixels, which otherwise look like very coarse hairs.
D crop_support(const Ground &ground) {
    D weighted(ground.p.size()), confidence(ground.p.size());
    for (int j = 0; j < int(ground.views.size()); ++j) {
        const auto &v = ground.views[j];
        cv::Mat green, contrast, distance;
        cv::extractChannel(v.colour, green, 1);
        cv::sqrt(green, green);
        cv::absdiff(green, smooth(green, .043 * v.near), contrast);
        cv::distanceTransform(v.area != 0, distance, cv::DIST_L2, 5);
        cv::Mat valid;
        cv::Mat(distance > .12 * v.near).convertTo(valid, CV_64F, 1. / 255.);
        cv::Mat weight = smooth(valid, .24 * v.near);
        cv::Mat detail = smooth(contrast.mul(valid), .24 * v.near);
        auto accumulate = [&](const auto &pose, double scale) {
            for (size_t i = 0; i < weighted.size(); ++i) {
                const V p = pose.first[i], q = v.at(p);
                const double seen = scale * v.sees(p, pose.second[i]);
                weighted[i] += seen * v.read(detail, q);
                confidence[i] += seen * v.read(weight, q);
            }
        };
        accumulate(ground.held[j], 1.);
        if (v.name == "side")
            accumulate(ground.twin(j), .4);
    }
    for (size_t i = 0; i < weighted.size(); ++i) {
        const double signal = weighted[i] / std::max(confidence[i], 1e-6);
        weighted[i] = std::lerp(.6, step(signal, .009, .038), step(confidence[i], .01, .24));
    }
    return weighted;
}
// A close shave exposes skin between individual roots. Do not fit a long
// guide and scale its silhouette down. Grow each fibre from the supported
// scalp with a measured length ceiling and a small random inclination.
void cropped(Comb &comb, const Stand &stand, const GroomTraits &traits) {
    auto start = Clock::now();
    auto &ground = comb.g;
    const D support = crop_support(ground);
    D density(ground.p.size());
    for (size_t i = 0; i < ground.p.size(); ++i)
        density[i] = step(ground.cover[i], .24, .89) * (.055 + .945 * support[i]);
    const double amount = std::accumulate(density.begin(), density.end(), 0.);
    const int count = std::min(115000, int(440 * ground.area * amount / density.size()));
    require(count > 0, "no observed stubble coverage");
    Random rng(97);
    auto roots = rng.sample(density, count);
    Bundle hairs(4, count);
    for (int i = 0; i < count; ++i) {
        int root = roots[i];
        V normal = ground.n[root];
        V jitter = lay({rng.normal(), rng.normal(), rng.normal()}, normal);
        auto [point, nearby_normal, unused] =
            ground.near(ground.p[root] + jitter * (.06 * rng.unit()));
        double width = traits.hair.on_head(stand.scale) * (.76 + .49 * rng.unit());
        double span = traits.hair.crop_mm / (10. * stand.scale) * (.45 + .55 * rng.unit()) * (.55 + .45 * support[root]);
        V launch = unit(nearby_normal + lay(V{0, -1., -.6} + jitter * .32, nearby_normal) * .95);
        for (int j = 0; j < hairs.steps; ++j)
            hairs.p[i * hairs.steps + j] =
                point + nearby_normal * (.006 + .5 * width) + launch * (span * j / (hairs.steps - 1));
        hairs.width[i] = width;
        hairs.tint[i] = ground.tone * std::exp(.27 * rng.normal());
    }
    Bundles bundles;
    bundles.push_back(std::move(hairs));
    comb.outside(bundles);
    if (traits.hair.gray_ratio > 0)
        finish_fibre_colour(bundles.front(), traits.hair, ground.ears);
    std::printf("scalp stubble: %d of %d follicles, maximum %.2f mm\n",
                bundles.front().count(), count, traits.hair.crop_mm);
    event(comb.ctx, "hair.crop", start);
    comb.publish(bundles, stand, traits.beard);
}
} // namespace

void run_comb(const StageContext &ctx) {
    require(ctx.args.empty(), "unexpected hair options");
    auto stand = fitted_stand(ctx.home / "shape");
    auto t = Clock::now();
    if constexpr (LL_PHOTO_HAIRLINE)
        require(!twisted_bun(), "photographic hair requires --bun matched");
    GroomTraits traits(ctx.home);
    require(LL_PHOTO_HAIRLINE || !(traits.beard.enabled || traits.hair.pattern == "coily" || traits.hair.crop_mm),
            "rebuild with LIKENESS_PHOTO_HAIRLINE=ON for coils or beards");
    Comb comb(ctx);
    if constexpr (LL_PHOTO_HAIRLINE) {
        comb.protect(stand);
        comb.split();
    }
    if (traits.hair.crop_mm > 0) {
        cropped(comb, stand, traits);
        return;
    }
    auto &g = comb.g;
    for (auto &v : g.views)
        require(!v.name.empty() && v.name.find_first_not_of(
                                       "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
                                       std::string::npos,
                "invalid hair view");
    std::vector<Target> targets;
    for (auto &view : g.views)
        targets.emplace_back(view);
    auto coils = prepare_coils(comb, stand, traits.hair);
    std::vector<Layers> layers;
    if constexpr (LL_PHOTO_HAIRLINE)
        if (!coils && !g.knot)
            layers = plan_layers(comb);
    auto pool = coils ? coils->roots : comb.roots();
    event(ctx, "hair.prepare", t);
    Audit audit;
    audit.raw("pool", pool.data(), pool.size() * sizeof(int));
    audit.raw("flow", comb.flow.data(), comb.flow.size() * sizeof(V));
    audit.raw("samples", g.p.data(), g.p.size() * sizeof(V));
    audit.raw("cover", g.cover.data(), g.cover.size() * sizeof(double));
    if (!audit.root.empty()) {
        for (size_t v = 0; v < comb.rest.size(); v++) {
            const auto &m = comb.rest[v];
            require(m.isContinuous() && m.type() == CV_64F, "wrong residual format");
            audit.raw("strands-" + g.views[v].name, m.data, m.total() * sizeof(double));
        }
    }
    I root = coils ? coils->roots : I{};
    Bundles best;
    std::optional<Knot> best_knot;
    std::optional<Ground::Fit> selection, initial;
    if (LL_PHOTO_HAIRLINE && !audit.root.empty())
        initial = g.snapshot();
    std::vector<cv::Mat> fitted;
    const bool twist = twisted_bun();
    int last = 0, selected = 0;
    double minimum = INFINITY;
    for (int turn = 0; turn <= 6; turn++) {
        t = Clock::now();
        if (!coils && (turn == 0 || turn == 3))
            root = comb.chosen(pool);
        auto bundles = coils ? coils->grow(comb) : comb.grown(root, turn);
        auto ours = comb.drawn(bundles);
        auto measured = Clock::now();
        double worst = 0;
        for (size_t i = 0; i < g.views.size(); i++) {
            auto &view = g.views[i];
            auto gap = targets[i].apart(ours[i]);
            worst = std::max(worst, gap.outline);
            std::printf("turn %d %zu roots %s missing %.12g cm2 extra %.12g cm2 outline %.12g cm\n", turn,
                        root.size(), view.name.c_str(), gap.missing, gap.extra, gap.outline);
        }
        event(ctx, "hair.gaps", measured);
        audit.write(turn, g, bundles, ours, root);
        if (worst < minimum) {
            if (worst < .97 * minimum)
                last = turn;
            best = std::move(bundles);
            if constexpr (LL_PHOTO_HAIRLINE) {
                selection = g.snapshot();
                fitted = ours;
            }
            if (twist) {
                best_knot = g.knot;
                fitted = ours;
            }
            minimum = worst;
            selected = turn;
        }
        event(ctx, "hair.turn." + std::to_string(turn), t);
        std::fflush(stdout);
        if (worst < .12 || turn == 6 || turn > std::max(last, 3) + 1)
            break;
        t = Clock::now();
        g.mend(ours);
        event(ctx, "hair.mend", t);
    }
    std::printf("best turn %d outline %.12g cm\n", selected, minimum);
    if constexpr (LL_PHOTO_HAIRLINE) {
        auto selection_start = Clock::now();
        require(bool(selection), "missing chosen fit");
        audit.selected(*selection);
        // Exercise the same restoration when the winner is also the last fit.
        if (initial)
            g.restore(std::move(*initial));
        g.restore(std::move(*selection));
        if (!audit.root.empty()) {
            auto check = comb.drawn(best);
            for (size_t i = 0; i < fitted.size(); ++i)
                require(!cv::countNonZero(fitted[i] != check.at(i)), "selected silhouette changed");
        }
        event(ctx, "hair.restore", selection_start);
    }
    // Optional styling comes after fitting. It cannot affect the selected
    // roots, random stream, corrections or reference-mode comparison.
    if (best_knot)
        twist_best(comb, *best_knot, best, targets, minimum, fitted, audit);
    if constexpr (LL_PHOTO_HAIRLINE) {
        if (coils)
            coils->finish_geometry(best);
        else
            comb.decimate(best);
        comb.nape(best);
        comb.separate(best);
        if (!coils && !g.knot) {
            shape_layers(comb, best.front(), layers);
            fill_temples(comb, best);
            const bool filled_roof = fit_crown_roof(comb, best);
            dress_crown(comb, best, layers, filled_roof);
            if (filled_roof)
                support_volume(comb, best);
            if (traits.hair.gray_ratio > 0)
                fill_temples(comb, best, true);
            if (filled_roof) {
                fill_fringe(comb, best, traits.hair);
                balance_roof(comb, best);
            }
        }
    }
    if (!audit.root.empty()) {
        auto start = Clock::now();
        audit.points(best);
        event(ctx, "hair.audit.input", start);
    }
    if constexpr (LL_PHOTO_HAIRLINE)
        if (!coils)
            sweep(comb, best);
    if constexpr (LL_PHOTO_HAIRLINE)
        if (!coils)
            lower_hairline(comb, best);
    if constexpr (LL_PHOTO_HAIRLINE)
        comb.outside(best);
    if (traits.hair.gray_ratio > 0 || traits.hair.ellipticity > 1.5)
        color_photo_fibres(comb, best, traits.hair);
    comb.publish(best, stand, traits.beard);
}
} // namespace hair

void stage_hair(const StageContext &ctx) {
    @autoreleasepool {
        hair::run_comb(ctx);
    }
}
