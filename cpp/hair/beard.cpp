// Fit short facial fibres to visible contrast and flow. Static tubes may never exit through skin.
#include "hair/beard.hpp"
#include "shape/front_jaw.hpp"
#include "hair/clearance.hpp"
#include "hair/traits.hpp"
#include "core/transfer.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
namespace beard {
namespace {
constexpr int Segments = 12;
constexpr double RootsPerCm2 = 145., Gap = .006;

double pixels(const Camera &camera) {
    double px = camera.zoom / length(camera.at - V{0, 6, 172});
    require(std::isfinite(px) && px >= 2 && px <= std::min(camera.width, camera.height),
            "invalid beard scale");
    return px;
}

// The contrast thresholds refer to the original 8-bit photograph. Photo stores
// exact entries from the transfer table, so recover them without rereading the file.
struct Evidence {
    cv::Mat density, silver, a, b, length_support;
    Evidence(const cv::Mat &colour, double px) {
        require(colour.type() == CV_64FC3 && colour.isContinuous(), "invalid beard photo");
        auto blur = [&](const cv::Mat &image, double cm) {
            cv::Mat result;
            cv::GaussianBlur(image, result, {0, 0}, std::max(.6, cm * px));
            return result;
        };
        auto size = colour.size();
        cv::Mat rgb(size, CV_8UC3), grey;
        const auto &lut = srgb::table();
        each(3 * size.area(), [&](int i) {
            auto q = std::lower_bound(lut.begin(), lut.end(), colour.ptr<double>()[i]);
            rgb.data[i] = std::min<int>(255, int(q - lut.begin()));
        });
        cv::cvtColor(rgb, grey, cv::COLOR_RGB2GRAY);
        grey.convertTo(grey, CV_32F);
        cv::Mat fine = grey - blur(grey, .075);
        auto bright = blur(cv::max(fine, 0), .16), dark = blur(cv::max(-fine, 0), .16);
        cv::Mat white(size, CV_64F), pale(size, CV_64F);
        each(size.area(), [&](int i) {
            double y = grey.ptr<float>()[i];
            double neutral = 1 - step((rgb.data[3 * i] - rgb.data[3 * i + 2]) / (y + 10.), .12, .47);
            white.ptr<double>()[i] = neutral * step(fine.ptr<float>()[i], 5, 29);
            pale.ptr<double>()[i] = neutral * step(y, 77, 134);
        });
        white = blur(white, .16);
        pale = blur(pale, .18);
        // Doubled tangent angles preserve orientation without cancelling opposing ridges.
        cv::Mat soft = blur(fine, .022), dx, dy;
        cv::Sobel(soft, dx, CV_32F, 1, 0, 1, .5);
        cv::Sobel(soft, dy, CV_32F, 0, 1, 1, .5);
        auto xx = blur(dx.mul(dx), .12), xy = blur(dx.mul(dy), .12), yy = blur(dy.mul(dy), .12);
        auto tone = blur(grey, .15), surround = blur(grey, .72);
        for (auto *m : {&density, &silver, &a, &b, &length_support})
            m->create(size, CV_64F);
        each(size.area(), [&](int i) {
            double detail = 2 * std::sqrt(bright.ptr<float>()[i] * dark.ptr<float>()[i]);
            double light = white.ptr<double>()[i];
            density.ptr<double>()[i] = step(detail, 5.5, 17) * (.36 + .64 * step(light, .008, .105));
            // Continuous dark fibres cause a sustained drop in local
            // brightness. High-frequency dots alone are cheek stubble.
            double light_code = tone.ptr<float>()[i];
            double contrast = surround.ptr<float>()[i] - light_code;
            length_support.ptr<double>()[i] = step(contrast, 9, 32) * (1. - step(light_code, 90, 131));
            silver.ptr<double>()[i] =
                .25 * step(light, .012, .175) + .54 * step(pale.ptr<double>()[i], .035, .29);
            double x = xx.ptr<float>()[i], y = yy.ptr<float>()[i];
            a.ptr<double>()[i] = (y - x) / (x + y + .01);
            b.ptr<double>()[i] = -2 * xy.ptr<float>()[i] / (x + y + .01);
        });
    }
};

double boundary(double x, std::initializer_list<std::pair<double, double>> knots) {
    auto [left, first] = *knots.begin();
    for (auto [right, next] : knots) {
        if (x <= left)
            return first;
        if (x < right)
            return first + (next - first) * ((x - left) / (right - left));
        left = right;
        first = next;
    }
    return first;
}

bool region(V center, const float *uv) {
    double u = (uv[0] + uv[2] + uv[4]) / 3., v = (uv[1] + uv[3] + uv[5]) / 3.;
    if (u <= .19 || u >= .81 || v <= .38 || v >= .76 || ear_patch(uv))
        return false;
    double x = std::abs(center[0]);
    double top = boundary(x, {{0, 173.95}, {2.5, 173.9}, {4, 173.3}, {6, 175.5}, {7.6, 178.8}});
    return center[2] <= top && center[2] > 166 && center[1] > std::max(3.1, 9 - 1.4 * x);
}

struct Root {
    std::array<int, 3> face;
    V weights, position, normal, flow, along{};
    double density = 0, silver = 0, trust = 0, room = 0, long_fibre = 0;
    bool lip, eligible;
    double profile_depth = 0, cheek = 0;
    V tuft_tone{};

    V sample(const D &points, const I *twins = nullptr) const {
        V p{};
        for (int j = 0; j < 3; j++)
            p = p + at(points, twins ? (*twins)[face[j]] : face[j]) * weights[j];
        return p;
    }

    void observe(const View &view, const D &normals, const Evidence &field, const I *twins = nullptr) {
        V p = sample(view.positions, twins);
        if (!twins && length(p - position) > .03)
            eligible = false; // A static beard cannot follow an articulated jaw.
        V q = seen(view.camera, p);
        if (!(q[2] > 0 && q[2] < Photo::read(view.depth, q) + .13))
            return;
        V n = unit(sample(normals, twins)), ray = unit(view.camera.at - p);
        double weight = square(step(dot(n, ray), .08, .85)) * (twins ? .4 : 1.);
        if (!weight)
            return;
        trust += weight;
        density += weight * Photo::read(field.density, q);
        silver += weight * Photo::read(field.silver, q);
        long_fibre += weight * Photo::read(field.length_support, q);
        // Intersect the plane spanned by the image stroke and viewing ray with the skin tangent plane.
        double a = Photo::read(field.a, q), b = Photo::read(field.b, q);
        double angle = .5 * std::atan2(b, a);
        V line = axis(view.camera, 0) * std::cos(angle) + axis(view.camera, 1) * std::sin(angle);
        V tangent = unit(cross(n, cross(line, ray)));
        if (twins)
            tangent = flip(tangent);
        if (dot(tangent, flow) < 0)
            tangent = tangent * -1;
        along = along + tangent * (weight * std::hypot(a, b));
    }
};

std::vector<Root> scatter(const Mesh &mesh, const D &rest, Mesh &skin, Random &rng) {
    D areas;
    I faces;
    std::vector<Solid::Triangle> triangles;
    for (int i = 0; i < int(mesh.kinds.size()); ++i) {
        if (mesh.kinds[i] != 0)
            continue;
        auto f = mesh.faces.data() + 3 * i;
        skin.kinds.push_back(0);
        skin.faces.insert(skin.faces.end(), f, f + 3);
        auto a = at(rest, f[0]), b = at(rest, f[1]), c = at(rest, f[2]);
        triangles.push_back({a, b, c, 1, false});
        V center = (at(mesh.mean, f[0]) + at(mesh.mean, f[1]) + at(mesh.mean, f[2])) / 3;
        if (region(center, mesh.uv.data() + 6 * i)) {
            faces.push_back(i);
            areas.push_back(length(cross(b - a, c - a)) * .5);
        }
    }
    double orientation = Solid::facing(triangles);
    double count = std::nearbyint(std::accumulate(areas.begin(), areas.end(), 0.) * RootsPerCm2);
    require(count >= 1 && count < 750000, "empty or oversized facial hair area");
    auto chosen = rng.sample(areas, int(count));
    std::vector<Root> roots(chosen.size());
    for (size_t i = 0; i < roots.size(); ++i) {
        auto &r = roots[i];
        std::copy_n(mesh.faces.data() + 3 * faces[chosen[i]], 3, r.face.begin());
        V w{rng.exponential(), rng.exponential(), rng.exponential()};
        r.weights = w * (1. / (w[0] + w[1] + w[2]));
        r.position = r.sample(rest);
        auto a = at(rest, r.face[0]), b = at(rest, r.face[1]), c = at(rest, r.face[2]);
        r.normal = unit(cross(b - a, c - a)) * orientation;
        V mid = r.sample(mesh.mean);
        r.cheek = step(std::abs(mid[0]), 2.8, 4.6) * step(mid[2], 167., 170.);
        r.lip = std::abs(mid[0]) < 3.7 && mid[2] > 171.5;
        double top = boundary(mid[1], {{4.9, 179}, {5.7, 176}, {7.7, 174.5}, {9.6, 174}});
        r.eligible = mid[2] <= top;
        double sweep = std::tanh(mid[0]) * (r.lip ? .78 : -.14);
        r.flow = lay({sweep, r.lip ? 0. : .31, -1.}, r.normal);
    }
    return roots;
}

} // namespace
// A front-view lip guard limits travel along the skin. Estimate travel away
// from it independently where a dark profile silhouette extends past skin.
D profile_reach(const View &view, I *skin_edge) {
    if (skin_edge)
        skin_edge->clear();
    if (std::abs(view.camera.axes[1]) < .94)
        return {};
    const int width = view.depth.cols, height = view.depth.rows;
    const int direction = view.camera.axes[1] < 0 ? 1 : -1;
    const double px = pixels(view.camera);
    D reach(height);
    if (skin_edge)
        skin_edge->resize(height);
    for (int y = 0; y < height; ++y) {
        auto column = [&](int x) { return direction > 0 ? x : width - 1 - x; };
        int edge = 0;
        // Photo::far stores a finite background sentinel outside the head.
        while (edge < width && !(view.depth.at<double>(y, column(edge)) < 1e4))
            ++edge;
        if (skin_edge)
            (*skin_edge)[y] = edge;
        if (edge == width || edge < 1.6 * px)
            continue;
        auto green = [&](int x) { return view.colour.at<cv::Vec3d>(y, column(x))[1]; };
        const double wall = green(edge - cvRound(1.5 * px));
        if (wall < .08 || std::abs(green(edge - cvRound(1.3 * px)) - wall) > .04)
            continue;
        int span = 0;
        while (span < px && green(edge - span - 1) < .65 * wall)
            ++span;
        if (span > .08 * px && span < px)
            reach[y] = span / px;
    }
    return reach;
}

// Displacement is in canonical centimetres along the forward axis. A bright
// break between foreground and skin leaves the measured span at zero.
double tip_adjustment(const View &side, const I &edge, const D &reach, V end, double lateral,
                      double length_support) {
    const int y = cvRound(end[1]);
    if (edge.size() != reach.size() || y < 2 || y + 2 >= int(edge.size()) || reach[y] < .08)
        return 0;
    const double px = pixels(side.camera);
    const double x = side.camera.axes[1] < 0 ? end[0] : side.depth.cols - 1 - end[0];
    std::array<double, 5> envelope;
    for (int k = -2; k <= 2; ++k)
        envelope[k+2] = edge[y+k] - reach[y+k] * px;
    std::sort(envelope.begin(), envelope.end());
    const double extra = (x - envelope[2]) / px;
    const double strength = lateral * step(length_support, .08, .30) * (1. - step(extra, .55, 1.05));
    return strength * std::clamp(extra, -.19, .64);
}
namespace {
void profile_depth(const View &view, std::vector<Root> &roots) {
    I edge;
    auto reach = profile_reach(view, &edge);
    if (reach.empty())
        return;
    const int height = view.depth.rows;
    const double px = pixels(view.camera);
    // Continue a supported tuft over small interruptions from individual
    // bright hairs, then feather its reach towards the lips and nose.
    cv::Mat outline(height, 1, CV_64F, reach.data()), envelope;
    const int radius = std::max(1, cvRound(.17 * px));
    cv::dilate(outline, envelope, cv::Mat::ones(2 * radius + 1, 1, CV_8U));
    cv::GaussianBlur(envelope, envelope, {}, .14 * px);
    // The upper lip recedes under the nose. Adjacent follicles start at
    // different depths even when their tips share a single silhouette.
    const bool left = view.camera.axes[1] < 0;
    const int width = view.depth.cols;
    // In lateral view, dark fibres outside the skin silhouette provide a
    // pigment sample with much less skin contamination than the front view.
    Points tuft(height);
    for (int y = 0; y < height; ++y) {
        int count = 0;
        for (int row = std::max(0,y-radius); row <= std::min(height-1,y+radius); ++row) {
            int span = cvRound(px * reach[row]);
            for (int j = 2; j < span-1; ++j) {
                int x = edge[row]-j;
                auto colour = view.colour.at<cv::Vec3d>(row,left ? x : width-1-x);
                if (colour[1] > .08)
                    continue;
                tuft[y] = tuft[y] + V{colour[0],colour[1],colour[2]};
                ++count;
            }
        }
        tuft[y] = count >= 12 ? tuft[y]/count : V{};
    }
    for (auto &root : roots) {
        if (std::abs(root.position[0]) > 2.8)
            continue;
        auto q = seen(view.camera, root.sample(view.positions));
        int y = cvRound(q[1]);
        if (y < 2 || y >= height - 2)
            continue;
        std::array<double, 5> samples;
        std::copy_n(reach.begin() + y - 2, samples.size(), samples.begin());
        std::sort(samples.begin(), samples.end());
        const double lateral = 1 - step(std::abs(root.position[0]), .55, 2.8);
        root.profile_depth = (.3 * samples[2] + .7 * envelope.at<double>(y)) * lateral;
        if (root.lip && root.profile_depth > .08 && root.trust > .05) {
            root.tuft_tone = tuft[y];
            double inset = ((left ? q[0] : width - 1 - q[0]) - edge[y]) / px;
            double forward = dot(root.normal, V{0., 1., 0.});
            if (inset >= 0 && inset < .55 && forward > .55)
                root.profile_depth = std::min(1.15, (root.profile_depth + lateral * inset) / forward);
        }
        if (root.profile_depth > .08 && root.trust > .05) {
            const double confidence = step(root.long_fibre, .04, .32);
            root.density = std::max(root.density, .92 * confidence * lateral);
        }
    }
}

// Continue the underside of the chin only as far as the nearest observed beard supports.
void finish(std::vector<Root> &roots) {
    Points visible;
    I ids;
    for (int i = 0; i < int(roots.size()); ++i) {
        auto &r = roots[i];
        r.density /= std::max(r.trust, .002);
        r.silver /= std::max(r.trust, .002);
        r.long_fibre /= std::max(r.trust, .002);
        r.flow = lay(r.flow + r.along * (2.8 / std::max(r.trust, .002)), r.normal);
        if (r.trust > .002) {
            visible.push_back(r.position);
            ids.push_back(i);
        }
    }
    if (visible.empty()) {
        for (auto &r : roots)
            r.density = 0;
        return;
    }
    if (visible.size() == roots.size())
        return;
    Tree tree(visible);
    each(roots.size(), [&](int i) {
        auto &r = roots[i];
        if (r.trust > .002)
            return;
        auto q = tree.query<1>(r.position);
        const auto &other = roots[ids[q.ids[0]]];
        r.density = other.density * (1 - step(q.d[0], .3, 1.4));
        r.silver = other.silver;
        r.long_fibre = other.long_fibre * (1. - step(q.d[0], .18, .75));
    });
}

Bundle fibres(const std::vector<Root> &roots, const I &selected, const FibreTraits &traits, double scale,
              Random &rng) {
    int n = int(selected.size()), groups = std::max(1, n / 7);
    Bundle out(Segments + 1, n);
    if (!n)
        return out;
    Points guides;
    for (int i : rng.choice(n, groups))
        guides.push_back(roots[selected[i]].position);
    Tree tree(guides);
    // Keep the draw order independent of worker scheduling, rejection and pose.
    auto bends = rng.normal(groups), scatter = rng.normal(n);
    auto lengths = rng.uniform(n, .61, 1.31), rises = rng.uniform(n, .26, .62),
         widths = rng.uniform(n, .77, 1.23);
    auto turns = rng.uniform(n, .72, 1.25), phases = rng.uniform(groups, -pi, pi), noise = rng.normal(n);
    D sign(groups);
    for (double &s : sign)
        s = rng.integer(0, 2) ? 1 : -1;
    auto white = rng.uniform(n), dark = rng.uniform(n, .009, .037), bright = rng.uniform(n, .33, .74);
    double curl = traits.pattern == "straight" ? 0
                  : traits.pattern == "wavy"   ? .38
                  : traits.pattern == "curly"  ? .76
                                               : 1.;
    double revolutions = .55 + (traits.curl_class ? traits.curl_class : 4) * .115;
    // A three-sided tube projects narrower than the diameter of its circumcircle.
    double diameter = traits.on_head(scale);
    if (traits.diameter_um)
        diameter /= 3 * std::sin(pi / 3) / pi;
    each(
        n,
        [&](int i) {
            const auto &r = roots[selected[i]];
            int group = tree.query<1>(r.position).ids[0];
            double bend = traits.drift() * (.26 * bends[group] + .21 * scatter[i]);
            V down = unit(r.flow + cross(r.flow, r.normal) * bend), across = cross(r.normal, down);
            double extent = std::min((.32 + .36 * r.density) * lengths[i], r.room * .87);
            // A few bright hairs amid visible skin should not produce a
            // full-length dark underlayer. Keep dense tufts and the chin.
            double open = r.cheek * (1 - step(r.long_fibre, .09, .42)) *
                          (1 - step(r.silver, .28, .58));
            if (!traits.adaptive_length)
                extent *= 1. - .50 * open;
            if (traits.adaptive_length)
                extent *= std::lerp(.23, 1., step(r.long_fibre, .17, .59));
            double phase = phases[group] + .56 * noise[i],
                   turn = sign[group] * turns[i] * revolutions * 2 * pi;
            out.width[i] = diameter * widths[i];
            for (int j = 0; j <= Segments; ++j) {
                double t = double(j) / Segments, angle = phase + turn * t;
                double rise = rises[i] * extent * (1.5 * t - .5 * t * t);
                if (traits.adaptive_length && r.profile_depth > 0) {
                    const double target = r.profile_depth * step(r.long_fibre, .04, .32);
                    double arch = r.lip ? std::sin(1.85 * t) : t * (2. - t);
                    rise = std::max(rise, target * (.78 + .55 * rises[i]) * arch);
                }
                double radius =
                    std::min(extent * curl * (r.lip ? .071 : .133) * step(t, 0, .35), .8 * rise);
                double height = rise + radius * std::sin(angle) + .5 * out.width[i] + Gap;
                out.p[i * out.steps + j] = r.position + r.normal * height + down * (extent * t) +
                                           across * (radius * std::cos(angle));
            }
            // Boost intermittent silver only with measured local evidence.
            double silver = r.silver + open * .27 * step(r.silver, .012, .14);
            if (traits.gray_ratio > 0) {
                double distribution =
                    traits.gray_distribution == "temples" ? step(std::abs(r.position[0]), 4, 7) : 1.;
                silver = std::max(silver, traits.gray_ratio * distribution);
            }
            out.tint[i] = white[i] < silver ? V{1, .97, .91} * bright[i] : V{1, .80, .68} * dark[i];
            if (white[i] >= silver && r.tuft_tone[0] > .001) {
                double strength = step(r.long_fibre,.06,.34);
                for (int k=0; k<3; ++k) {
                    double pigment = std::clamp(r.tuft_tone[k]*4., .003, .18);
                    out.tint[i][k] = std::lerp(out.tint[i][k], pigment * dark[i]/.023, strength);
                }
            }
        },
        128);
    return out;
}

// Fit the ends at their observed height. Lower lip-adjacent fibres are
// often rooted behind the leading edge. Extending them downward instead
// would bring the tips into the protected opening in the front camera.
void contour_ends(Bundle &b, const View &side, const std::vector<Root> &roots, const I &selected) {
    I edge;
    const D reach = profile_reach(side, &edge);
    if (reach.empty())
        return;
    int affected = 0;
    for (int i = 0; i < b.count(); ++i) {
        const auto &r = roots[selected[i]];
        const double lateral = 1.-step(std::abs(r.position[0]), .88, 2.15);
        if (!r.lip || !lateral || r.long_fibre < .08 || r.trust < .05)
            continue;
        auto p = b.p.data() + i*b.steps;
        const auto end = seen(side.camera, p[b.steps-1]);
        const double displacement = tip_adjustment(side, edge, reach, end, lateral, r.long_fibre);
        // Backlit coarse tips can be substantially lighter than the hair at
        // the root. Transfer the local dark-to-light spread, keeping the
        // sampled fibre colour constant along its entire length.
        const int y = cvRound(end[1]);
        const double px = pixels(side.camera);
        D values;
        for (int row = std::max(0,y-3); row <= std::min(int(edge.size())-1,y+3); ++row) {
            for (int k=2;k<reach[row]*px-2;++k) {
                int x = edge[row]-k;
                auto c = side.colour.at<cv::Vec3d>(row,side.camera.axes[1]<0 ? x : side.depth.cols-1-x);
                values.push_back(c[1]);
            }
        }
        if (values.size()>=18 && b.tint[i][0] < .33 && r.tuft_tone[1] > .001) {
            std::sort(values.begin(),values.end());
            const double bright = values[values.size()*9/10], mid = values[values.size()/2];
            const double rank = step(b.tint[i][1]/r.tuft_tone[1], 4.0, 6.5);
            double factor = 1. + rank * std::clamp(bright/std::max(.003,mid) - 1., 0., 3.);
            b.tint[i] = b.tint[i] * std::min(factor, .32/std::max(.001,b.tint[i][0]));
        }
        if (displacement == 0)
            continue;
        for (int j=1; j<b.steps; ++j) {
            double t = double(j)/(b.steps-1);
            p[j][1] += displacement * step(t, .05, .93);
        }
        ++affected;
    }
    std::printf("profile supported depth adjustments %d\n",affected);
}
// Check projected segments too. A correction can take a sparse pair of samples
// across an otherwise protected lip even when both endpoints are outside it.
Bundle guarded(const Bundle &b, const Camera &camera, const cv::Mat &room) {
    Bundle safe(b.steps);
    for (int i = 0; i < b.count(); ++i) {
        auto path = b.p.data() + i * b.steps;
        V last = seen(camera, path[0]);
        bool clear = true;
        for (int j = 0; j < b.steps && clear; ++j) {
            V q = seen(camera, path[j]);
            if (!(q[2] > 0 && q[0] >= 0 && q[0] < room.cols && q[1] >= 0 && q[1] < room.rows)) {
                clear = false;
                break;
            }
            int n = std::max(1, int(std::ceil(std::hypot(q[0] - last[0], q[1] - last[1]))));
            for (int k = 1; k <= n && clear; ++k)
                clear = Photo::read(room, last + (q - last) * (double(k) / n)) > .02 + .5 * b.width[i];
            last = q;
        }
        if (clear)
            safe.append(b, i, path);
    }
    return safe;
}

cv::Mat protection(const StageContext &ctx, const Camera &camera) {
    NSDictionary *places = skin::photos(ctx.home)[@"front"][@"places"];
    int w = camera.width, h = camera.height;
    // The shared mask includes nose, lips, lids and brows. Reject a failed fit
    // instead of silently growing through a missing landmark region.
    auto mask = skin::feature_patch(places, w, h, false);
    cv::Mat features(h, w, CV_8U, mask.data()), dist;
    require(cv::countNonZero(features) > 0, "missing beard landmarks");
    cv::distanceTransform(features == 0, dist, cv::DIST_L2, 5);
    dist.convertTo(dist, CV_64F, 1. / pixels(camera));
    return dist;
}
} // namespace

Bundle grow(const Mesh &mesh, const D &rest, std::span<const View> views, const cv::Mat &room,
            const FibreTraits &traits, double scale) {
    require(views.size() == 1 || views.size() == 2, "beard requires front and optional side");
    require(scale > 0 && std::isfinite(scale) && room.type() == CV_64F &&
                room.size() == views.front().depth.size(),
            "invalid beard fit");
    require(rest.size() >= mesh.mean.size() && mesh.faces.size() == 3 * mesh.kinds.size() &&
                mesh.uv.size() == 2 * mesh.faces.size(),
            "incomplete beard topology");
    if (views.size() > 1)
        require(mesh.twins.size() * 3 == mesh.mean.size(), "missing profile correspondence");
    Random rng(137);
    Mesh skin;
    auto roots = scatter(mesh, rest, skin, rng);
    for (size_t i = 0; i < views.size(); ++i) {
        const auto &v = views[i];
        require(v.positions.size() == rest.size() && v.depth.size() == v.colour.size() &&
                    v.depth.type() == CV_64F && v.depth.cols == v.camera.width &&
                    v.depth.rows == v.camera.height,
                "incomplete beard observations");
        auto normals = match::normals(v.positions, skin);
        Evidence field(v.colour, pixels(v.camera));
        each(
            roots.size(),
            [&](int j) {
                auto &r = roots[j];
                r.observe(v, normals, field);
                if (i == 0)
                    r.room = Photo::read(room, seen(v.camera, r.sample(v.positions)));
                else
                    r.observe(v, normals, field, &mesh.twins);
            },
            256);
    }
    finish(roots);
    if (traits.adaptive_length && views.size() == 2)
        profile_depth(views.back(), roots);
    I selected;
    for (int i = 0; i < int(roots.size()); ++i) {
        auto &r = roots[i];
        r.density *= step(r.room, .08, .29);
        if (rng.unit() < r.density && r.eligible)
            selected.push_back(i);
    }
    auto b = fibres(roots, selected, traits, scale, rng);
    if (traits.adaptive_length && views.size() == 2)
        contour_ends(b, views.back(), roots, selected);
    return guarded(b, views.front().camera, room);
}

// Give the cheek fringe the space measured between skin and background.
// Compress each entire curve about its root before the usual solid checks.
// Never clip the central beard to the silhouette of the neck.
void taper(const StageContext &ctx, const Photo &front, Bundle &b) {
    auto page = skin::photos(ctx.home)[@"front"];
    NSArray *landmarks = page[@"places"][@"marks"][@"at"];
    if (landmarks.count != 106 || std::abs(front.cam.axes[6]) > .35)
        return;
    front_jaw::Arc arc;
    for (int i = 0; i < 106; ++i)
        arc.marks[i] = {[landmarks[i][0] doubleValue], [landmarks[i][1] doubleValue]};
    if (arc.ipd() < 60 || arc.ipd() >= .7 * front.w)
        return;
    auto rgb = skin::image(skin::input_path(ctx.home, page[@"photo"]), front.w, front.h);
    auto gray = arc.gray(cv::Mat(front.h, front.w, CV_8UC3, rgb.data()), cv::COLOR_RGB2GRAY);
    cv::Mat depth = front.far.clone();
    depth.setTo(INFINITY, depth >= 1e4);
    auto rows = front_jaw::beard_rows(arc, gray, depth);
    int count = 0;
    for (int i = 0; i < b.count(); ++i) {
        V *p = b.p.data() + i * b.steps;
        V q = front.at(p[0]);
        if (std::abs(q[0] - arc.marks[0].x) < .64 * arc.ipd())
            continue;
        double weight = 0., room = 0.;
        int sign = q[0] > arc.marks[0].x ? 1 : -1;
        for (const auto &r : rows) {
            if (r.sign != sign)
                continue;
            double dy = (r.y - q[1]) / (.065 * arc.ipd());
            double w = std::max(0., 1. - dy * dy);
            weight += w;
            room += w * (r.photo - q[0]) * sign;
        }
        if (!weight)
            continue;
        double reach = 0.;
        for (int j = 1; j < b.steps; ++j)
            reach = std::max(reach, sign * (front.at(p[j])[0] - q[0]));
        double bound = std::max(.025 * front.near, room / weight);
        if (reach <= bound)
            continue;
        double confidence = step(weight / arc.ipd(), .005, .055);
        double factor = std::lerp(1., std::max(.15, bound / reach), confidence);
        for (int j = 1; j < b.steps; ++j)
            p[j] = p[0] + (p[j] - p[0]) * factor;
        ++count;
    }
    std::printf("Front beard taper: %zu measured rows, %d of %d fibres shortened.\n", rows.size(), count, b.count());
}
} // namespace beard

int write_beard(const Ground &g, const Stand &stand, const Path &path, const FibreTraits &traits) {
    auto start = Clock::now();
    require(traits.enabled && !g.views.empty() && g.views.front().name == "front", "invalid beard request");
    auto mesh = match::heads("models/heads", true);
    auto rest = stand.person(g.ctx.home, "", mesh);
    std::vector<beard::View> views;
    for (const auto &v : g.views)
        views.push_back({v.cam, v.points, v.colour, v.far});
    auto room = beard::protection(g.ctx, views.front().camera);
    auto b = beard::grow(mesh, rest, views, room, traits, stand.scale);
    int candidates = b.count();
    require(candidates > 0, "no stationary beard supported by the photographs");
    beard::taper(g.ctx, g.views.front(), b);
    event(g.ctx, "beard.grow", start);

    // No scalp exemption, including for outward-facing roots. Corrections keep
    // one stationary path and the same radius in rest and every photographed pose.
    start = Clock::now();
    Clearance clearance;
    B ears(mesh.kinds.size()), noScalp(mesh.kinds.size());
    for (size_t i = 0; i < ears.size(); ++i)
        ears[i] = mesh.kinds[i] == 0 && ear_patch(mesh.uv.data() + 6 * i);
    auto add = [&](const D &p) {
        clearance.solids.push_back(scene(mesh, p, ears, noScalp, stand, clearance.packed));
    };
    add(rest);
    for (const auto &v : views)
        add(v.positions);
    event(g.ctx, "beard.solids", start);
    start = Clock::now();
    clearance.exterior(
        b,
        [&](std::span<const V> points) {
            Points poses;
            poses.reserve(points.size() * views.size());
            for (size_t i = 0; i < views.size(); ++i)
                poses.insert(poses.end(), points.begin(), points.end());
            return poses;
        },
        0);
    Bundles bundles;
    bundles.push_back(beard::guarded(b, views.front().camera, room));
    auto &safe = bundles.front();
    require(safe.count() > 0, "no beard fibres cleared all poses");
    clearance.verify(bundles, std::vector<Bundles>(clearance.solids.size()));
    event(g.ctx, "beard.clearance", start);
    int silver = 0;
    for (auto colour : safe.tint) {
        bool light = colour[0] >= .33;
        silver += light;
        safe.roughness.push_back(light ? traits.white_roughness : 0.);
    }
    int triangles = write(g.ctx, path, bundles, stand, true, clearance.packed);
    std::printf("%s beard: %d of %d fibres, %d silver, %d triangles\n", g.ctx.id.c_str(), safe.count(),
                candidates, silver, triangles);
    return triangles;
}
} // namespace hair
