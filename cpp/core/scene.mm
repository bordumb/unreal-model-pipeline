// Compute seam-preserving normals, view transforms and direct and indirect light.
#include "vector.hpp"
#include "scene.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>
#include <unordered_map>

extern "C" {
int ll_visibility(int, int, int, int, int, int, const double *, const double *, const double *,
                  const double *, double *);
}

namespace match {
namespace fs = std::filesystem;
using F = std::vector<float>;
using I = std::vector<int>;
using std::numbers::pi;
constexpr V middle{0, 6, 172};
constexpr double deg = pi / 180;
void check(int result) {
    if (result)
        throw std::runtime_error(ll_error());
}
void note(const StageContext &ctx, const char *tag, Clock::time_point t) {
    ctx.record(tag,
               {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count(), 0, 0, 0});
}
static V vertex(const D &p, int i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }
using geometry::operator+;
using geometry::operator-;
using geometry::operator*;
using geometry::cross;
using geometry::dot;
using geometry::length;
static V unit(V a) {
    double l = length(a);
    require(l > 1e-10, "degenerate direction");
    return a * (1 / l);
}
static double number(id value) {
    require([value isKindOfClass:NSNumber.class] && std::isfinite([value doubleValue]),
            "invalid numeric field");
    return [value doubleValue];
}
template <size_t N> static std::array<double, N> values(NSArray *a) {
    require([a isKindOfClass:NSArray.class] && a.count == N, "invalid numeric array");
    std::array<double, N> out;
    for (size_t i = 0; i < N; i++)
        out[i] = number(a[i]);
    return out;
}
D normals(const D &p, const Mesh &m) {
    struct Hash {
        size_t operator()(const std::array<int, 3> &q) const {
            return uint32_t(q[0]) * 73856093u ^ uint32_t(q[1]) * 19349663u ^ uint32_t(q[2]) * 83492791u;
        }
    };
    require(p.size() % 3 == 0 && m.faces.size() == 3 * m.kinds.size(), "inconsistent mesh");
    std::unordered_map<std::array<int, 3>, int, Hash> seams;
    I group(p.size() / 3);
    seams.reserve(group.size());
    for (size_t i = 0; i < group.size(); ++i) {
        std::array<int, 3> key;
        for (int j = 0; j < 3; j++) {
            double q = p[3 * i + j];
            require(std::isfinite(q) && std::abs(q) < 1e5, "invalid world position");
            key[j] = int(std::nearbyint(q * 1e4));
        }
        group[i] = seams.try_emplace(key, int(seams.size())).first->second;
    }
    // Sum triangles by corner first, matching the reference's seam accumulation.
    std::vector<V> n(m.kinds.size()), total(seams.size());
    double flux = 0;
    V centre{}, normal{};
    int count = 0;
    for (size_t i = 0; i < m.kinds.size(); ++i) {
        auto f = m.faces.data() + 3 * i;
        for (int j = 0; j < 3; ++j)
            require(size_t(f[j]) < group.size(), "face outside vertex array");
        auto a = vertex(p, f[0]), b = vertex(p, f[1]), c = vertex(p, f[2]);
        n[i] = cross(b - a, c - a);
        if (!m.kinds[i]) {
            V sum = a + b + c;
            flux += dot(sum, n[i]);
            centre = centre + sum;
            normal = normal + n[i];
            ++count;
        }
    }
    require(count > 0, "mesh has no skin");
    double sign = flux > dot(centre, normal) / count ? 1 : -1;
    for (int j = 0; j < 3; ++j)
        for (size_t i = 0; i < n.size(); ++i) {
            V &q = total[group[m.faces[3 * i + j]]];
            q = q + n[i];
        }
    for (auto &v : total)
        v = v * (sign / std::max(length(v), 1e-12));
    D result(p.size());
    for (size_t i = 0; i < group.size(); ++i)
        std::copy_n(total[group[i]].data(), 3, result.data() + 3 * i);
    return result;
}
static V usual(const Mesh &m, int face, const double *weights) {
    V a{};
    for (int k = 0; k < 3; k++) {
        int j = m.faces[3 * face + k];
        if (size_t(j) < m.mean.size() / 3)
            a = a + vertex(m.mean, j) * weights[k];
    }
    a[0] = std::abs(a[0]);
    return a;
}
static bool oval(V a, double x, double z, double w, double h) {
    double u = (a[0] - x) / w, v = (a[2] - z) / h;
    return u * u + v * v < 1;
}
bool bare(const Mesh &m, int face, const double *weights) {
    if (m.kinds[face] != 0)
        return false;
    V a = usual(m, face, weights);
    if (a[1] <= 2 || a[2] <= 165 || (a[0] > 7 && a[1] < 3 && a[2] > 172 && a[2] < 182.5))
        return false;
    return a[1] <= 4 || !(oval(a, 3.3, 181.6, 3.4, 1.2) || oval(a, 3.3, 179.4, 2.7, 1.5) ||
                          oval(a, 0, 171.2, 3.4, 1.6) || oval(a, .9, 174.2, 1.3, .9));
}
bool brows(const Mesh &m, int face, const double *weights) {
    V a = usual(m, face, weights);
    return a[1] > 4 && oval(a, 3.3, 181.6, 3.4, 1.2);
}

std::array<double, 9> axes(double yaw, double pitch, double roll) {
    double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    double c = std::cos(roll), s = std::sin(roll);
    V ahead{-sy * cp, -cy * cp, sp}, right{cy, -sy, 0};
    V down = cross(ahead, right);
    if (down[2] >= 0)
        down = down * (-1);
    V rx = right * c + down * s, ry = down * c - right * s;
    return {rx[0], rx[1], rx[2], ry[0], ry[1], ry[2], ahead[0], ahead[1], ahead[2]};
}
Camera camera(NSDictionary *cam, int shrink) {
    require([cam isKindOfClass:NSDictionary.class] && shrink > 0, "invalid camera");
    auto size = values<2>(cam[@"size"]), mid = values<2>(cam[@"mid"]);
    double zoom = number(cam[@"zoom"]);
    require(zoom > 0 && size[0] >= shrink && size[1] >= shrink && size[0] <= 32768 && size[1] <= 32768 &&
                size[0] * size[1] <= INT32_MAX / 16,
            "invalid camera bounds");
    for (double &x : mid)
        x = (x + .5) / shrink - .5;
    return {
        int(size[0]) / shrink, int(size[1]) / shrink, zoom / shrink, mid, values<3>(cam[@"at"]),
            axes(number(cam[@"yaw"]) * deg, number(cam[@"pitch"] ?: @0) * deg,
                 number(cam[@"roll"] ?: @0) * deg)
    };
}
void project(const Camera &cam, const D &p, D &xy, D &z) {
    require(p.size() % 3 == 0, "invalid projection input");
    size_t n = p.size() / 3;
    z.resize(n);
    xy.resize(2 * n);
    for (size_t i = 0; i < n; i++) {
        V d = vertex(p, i) - cam.at;
        auto row = [&](int j) {
            return d[0] * cam.axes[j] + d[1] * cam.axes[j + 1] + d[2] * cam.axes[j + 2];
        };
        z[i] = row(6);
        for (int j = 0; j < 2; j++)
            xy[2 * i + j] = cam.mid[j] + cam.zoom * row(j * 3) / z[i];
    }
}

// At most thirty-two shadow maps are live. The query list interleaves
// positions with normals across all sheets sharing one posed blocker mesh.
template <typename T>
static D direct(const StageContext &ctx, const D &p, const Mesh &m, const std::vector<const Scene *> &scenes,
                const std::vector<Lamp> &lamps) {
    auto setup = Clock::now();
    using Buffer = std::vector<T>;
    Buffer points(p.begin(), p.end()), faces(m.faces.begin(), m.faces.end());
    int n = 0;
    for (auto s : scenes) {
        require(s && !s->hits.empty() && s->hits.size() * 3 == s->at.size() && s->at.size() == s->n.size() &&
                    s->hits.size() <= INT32_MAX / 64 - n,
                "bad shadow targets");
        n += int(s->hits.size());
    }
    Buffer spots(n * 6);
    int pos = 0;
    for (auto s : scenes)
        for (size_t i = 0; i < s->at.size(); i += 3) {
            std::copy_n(&s->at[i], 3, &spots[pos]);
            std::copy_n(&s->n[i], 3, &spots[pos + 3]);
            pos += 6;
        }
    int stride = int(lamps.size() + 1);
    D output(size_t(n) * stride);
    Buffer rows, out;
    constexpr int width = 648;
    note(ctx, "lighting.prepare", setup);
    auto batch = [&](int base, int cols) {
        if (rows.empty())
            return;
        int count = int(rows.size() / 22);
        out.resize(size_t(n) * cols);
        Timing timing{};
        if constexpr (std::is_same_v<T, double>) {
            auto t = Clock::now();
            check(ll_visibility(int(p.size() / 3), int(m.kinds.size()), n, width, count, cols, points.data(),
                                faces.data(), spots.data(), rows.data(), out.data()));
            note(ctx, "visibility", t);
        } else {
            Job job{Lighting,
                    n,
                    int(m.kinds.size()),
                    width,
                    cols,
                    count,
                    ctx.library.c_str(),
                    {points.data(), faces.data(), spots.data(), rows.data()},
                    {points.size() * 4, faces.size() * 4, spots.size() * 4, rows.size() * 4},
                    out.data(),
                    out.size() * 4};
            check(ll_dispatch(ctx.device, &job, &timing));
            ctx.record("lighting", timing);
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < cols; j++)
                output[size_t(i) * stride + base + j] += out[i * cols + j];
        rows.clear();
    };
    auto row = [&](V eye, V dir, int panel, double power, int col) {
        V d = eye - middle;
        double far = length(d);
        require(far > 0, "shadow origin at subject centre");
        auto axis = axes(std::atan2(d[0], d[1]), -std::asin(std::clamp(d[2] / far, -.999, .999)), 0);
        V at = middle - V{axis[6], axis[7], axis[8]} * far;
        rows.insert(rows.end(), at.begin(), at.end());
        rows.insert(rows.end(), axis.begin(), axis.end());
        for (double x :
             {9 * far, width * .5 - .5, .08, .04, dir[0], dir[1], dir[2], double(panel), power, double(col)})
            rows.push_back(T(x));
    };
    for (int base = 0; base < stride - 1; base += 8) {
        int cols = std::min(8, stride - 1 - base);
        for (int col = 0; col < cols; col++) {
            const auto &lamp = lamps[base + col];
            auto ahead = unit(lamp.to - lamp.at);
            auto side = std::abs(ahead[2]) < .99 ? unit(cross(ahead, {0, 0, 1})) : V{1, 0, 0};
            auto up = cross(side, ahead);
            auto [w, h] = lamp.size;
            require(w > 0 && h > 0 && w <= 5120 && h <= 5120, "invalid lamp size");
            int nx = int(std::ceil(w / 40)), ny = int(std::ceil(h / 40));
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++) {
                    V eye = lamp.at + side * (w * ((i + .5) / nx - .5)) + up * (h * ((j + .5) / ny - .5));
                    row(eye, ahead, 1, 1 / (nx * ny * pi), col);
                    if (rows.size() == 32 * 22)
                        batch(base, cols);
                }
        }
        batch(base, cols);
    }
    for (int i = 0; i < 160; ++i) {
        double k = i + .5, down = std::acos(1 - 2 * k / 160), turn = pi * (1 + std::sqrt(5.)) * k;
        V dir{std::cos(turn) * std::sin(down), std::sin(turn) * std::sin(down), std::cos(down)};
        row(middle + dir * 2000, dir, 0, 4. / 160, 0);
        if (rows.size() == 32 * 22)
            batch(stride - 1, 1);
    }
    return output;
}

// Keep the same 1.5 cm bounce neighbourhood and reflect-101 boundary as the
// reference. One extra channel carries mask coverage through both blur axes.
static D nearby(const StageContext &ctx, const Scene &s, const D &values, int channels) {
    double sigma = s.near * 1.5;
    require(sigma > 0 && sigma < 1024, "invalid light blur radius");
    int radius = int(std::nearbyint(8 * sigma + 1)) / 2;
    F weights(2 * radius + 1);
    double sum = 0;
    for (int i = -radius; i <= radius; i++)
        sum += std::exp(-i * i / (2 * sigma * sigma));
    for (int i = -radius; i <= radius; i++)
        weights[i + radius] = float(std::exp(-i * i / (2 * sigma * sigma)) / sum);
    int pixels = s.width * s.height;
    D result(values.size());
    for (int base = 0; base < channels; base += 12) {
        int part = std::min(channels - base, 12), stride = part + 1;
        F input(pixels * stride), out(input.size());
        for (size_t i = 0; i < s.hits.size(); ++i) {
            float *spot = &input[s.hits[i] * stride];
            std::copy_n(&values[channels * i + base], part, spot);
            spot[part] = 1;
        }
        Job job{Gaussian,
                pixels,
                s.width,
                s.height,
                stride,
                radius,
                ctx.library.c_str(),
                {input.data(), weights.data(), nullptr, nullptr},
                {input.size() * 4, weights.size() * 4, 0, 0},
                out.data(),
                out.size() * 4};
        Timing timing{};
        check(ll_dispatch(ctx.device, &job, &timing));
        ctx.record("lighting.bounce", timing);
        for (size_t i = 0; i < s.hits.size(); i++) {
            const float *spot = &out[s.hits[i] * stride];
            float den = std::max(.001f, spot[part]);
            for (int j = 0; j < part; j++)
                result[channels * i + base + j] = spot[j] / den;
        }
    }
    return result;
}
D columns(const StageContext &ctx, const Scene &s, const D &p, const Mesh &m,
          const std::vector<Lamp> &lamps) {
    // A single changed shadow texel can alter the robust lamp selection.
    D lit = direct<double>(ctx, p, m, {&s}, lamps);
    int stride = int(lamps.size() + 1);
    auto bounce = nearby(ctx, s, lit, stride);
    for (size_t i = 0; i < s.hits.size(); ++i) {
        double amount = .35 * (1 - lit[i * stride + stride - 1]);
        for (int j = 0; j < stride; ++j)
            lit[i * stride + j] += amount * bounce[i * stride + j];
    }
    return lit;
}
std::vector<D> illuminate(const StageContext &ctx, const D &p, const Mesh &m,
                          const std::vector<const Scene *> &scenes, const std::vector<Lamp> &lamps,
                          double sky, V skin, bool precise) {
    auto lit = precise ? direct<double>(ctx, p, m, scenes, lamps) : direct<float>(ctx, p, m, scenes, lamps);
    std::vector<D> output;
    size_t offset = 0, stride = lamps.size() + 1;
    for (const auto *scene : scenes) {
        // Convolution is linear. Reduce the fitted lamp columns before
        // convolving, so the full-resolution diagnostic uses one blur.
        size_t n = scene->hits.size();
        D straight(n);
        for (size_t i = 0; i < n; i++) {
            auto q = lit.data() + offset + i * stride;
            for (size_t j = 0; j < lamps.size(); ++j)
                straight[i] += q[j] * lamps[j].strength;
            straight[i] += q[lamps.size()] * sky;
        }
        auto bounce = nearby(ctx, *scene, straight, 1);
        D &rgb = output.emplace_back(n * 3);
        for (size_t i = 0; i < n; i++) {
            double indirect = .35 * (1 - lit[offset + i * stride + lamps.size()]) * bounce[i];
            for (int j = 0; j < 3; j++)
                rgb[3 * i + j] = straight[i] + indirect * skin[j];
        }
        offset += n * stride;
    }
    return output;
}
std::vector<D> light(const StageContext &ctx, NSDictionary *found, const D &p, const Mesh &mesh,
                     const std::vector<const Scene *> &scenes) {
    NSDictionary *dict = found[@"lamps"];
    require([dict isKindOfClass:NSDictionary.class] && dict.count <= 64, "invalid lamps");
    std::vector<Lamp> lamps;
    for (NSString *name in [dict.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        NSDictionary *item = dict[name];
        require([item isKindOfClass:NSDictionary.class], "invalid lamp");
        lamps.push_back({name.UTF8String, values<3>(item[@"at"]), values<3>(item[@"to"]),
                         values<2>(item[@"size"]), number(item[@"strength"])});
    }
    const char *flag = std::getenv("LIKENESS_PRECISE_SHADOWS");
    bool precise = flag && std::strcmp(flag, "1") == 0;
    return illuminate(ctx, p, mesh, scenes, lamps, number(found[@"sky"]), values<3>(found[@"skin"]), precise);
}

} // namespace match
