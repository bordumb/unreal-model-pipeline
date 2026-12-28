// Build pose-independent UV layouts and prepare per-view samples.
#include "atlas.hpp"
#include "crop.hpp"
#include "core/transfer.hpp"
#include "photos/matte.hpp"
#include "photos/hair_islands.hpp"

namespace skin {
void check(int error) {
    if (error)
        throw std::runtime_error(ll_error());
}

void record(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing time) {
    time.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    ctx.record("skin." + name, time);
}

double area(const Doubles &p, const int *f) {
    RGB a, b;
    for (int k = 0; k < 3; k++) {
        a[k] = p[f[1] * 3 + k] - p[f[0] * 3 + k];
        b[k] = p[f[2] * 3 + k] - p[f[0] * 3 + k];
    }
    double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    return std::sqrt(x * x + y * y + z * z);
}

Layout::Layout(const StageContext &ctx, const Mesh &mesh, int kind, int width, MetalAtlas *atlas)
    : gpu(atlas), size(width), part(kind) {
    auto start = Clock::now();
    for (size_t i = 0; i < mesh.kinds.size(); i++)
        if (mesh.kinds[i] == part)
            triangles.push_back(int(i));
    int n = int(triangles.size());
    require(n > 0 && mesh.uv.size() == mesh.kinds.size() * 6, "invalid UV layout");
    Doubles xy(n * 6), z(n * 3, 100.);
    Indices order(n), spans(n);
    std::iota(order.begin(), order.end(), 0);
    pixels = 0;
    for (int i = 0; i < n; i++) {
        float v[6];
        for (int j = 0; j < 6; j++) {
            float f = mesh.uv[6 * triangles[i] + j] * size - .5f;
            require(std::isfinite(f) && std::abs(f) < 1e7, "invalid UV");
            xy[i * 6 + j] = v[j] = f;
        }
        pixels += std::abs((v[2] - v[0]) * (v[5] - v[1]) - (v[3] - v[1]) * (v[4] - v[0]));
        for (int k = 0; k < 2; k++) {
            auto [lo, hi] = std::minmax({v[k], v[k + 2], v[k + 4]});
            spans[i] = std::max(spans[i], int(std::ceil(hi) - std::floor(lo)) + 1);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return spans[a] < spans[b]; });
    std::vector<int64_t> faces(size * size);
    weights.resize(3 * size * size);
    Timing t{};
    check(ll_raster(ctx.device, ctx.library.c_str(), n, size, size, 1, xy.data(), z.data(), order.data(),
                    faces.data(), weights.data(), nullptr, &t));
    ctx.record("raster.uv", t);
    hits.reserve(size * size);
    face.reserve(size * size);
    for (int k = 0; k < size * size; k++)
        if (faces[k] >= 0) {
            int i = int(hits.size());
            hits.push_back(k);
            face.push_back(triangles[faces[k]]);
            for (int j = 0; j < 3; j++)
                weights[3 * i + j] = weights[3 * k + j];
        }
    require(!hits.empty(), "uncovered UV map");
    weights.resize(3 * hits.size());
    if (part == Head && size == Size) {
        bare.resize(hits.size());
        each(count(), [&](int i) { bare[i] = match::bare(mesh, face[i], &weights[i * 3]); });
    }
    donor = Distance(size, size, hits, true).closest;
    require(std::find(donor.begin(), donor.end(), -1) == donor.end(), "unreachable UV texel");
    record(ctx, "uv", start);
}

int Layout::count() const { return int(hits.size()); }

double Layout::density(const Mesh &mesh, const Doubles &p) const {
    double total = 0;
    for (int f : triangles)
        total += area(p, &mesh.faces[f * 3]);
    require(total > 0 && std::isfinite(total), "degenerate pose");
    return std::sqrt(pixels / total);
}

Scene Layout::surface(const StageContext &ctx, const Mesh &mesh, const Doubles &p, const Doubles &normal,
                      const Indices *twins) const {
    auto start = Clock::now();
    int n = count();
    Scene out{size, size, density(mesh, p), {}, Doubles(n * 3), Doubles(n * 3)};
    if (size == Coarse)
        out.hits = hits;
    each(n, [&](int k) {
        auto f = &mesh.faces[3 * face[k]];
        auto w = &weights[3 * k];
        int a = 3 * (twins ? (*twins)[f[0]] : f[0]);
        int b = 3 * (twins ? (*twins)[f[1]] : f[1]);
        int c = 3 * (twins ? (*twins)[f[2]] : f[2]);
        double length = 0;
        for (int j = 0; j < 3; j++) {
            out.at[k * 3 + j] = p[a + j] * w[0] + p[b + j] * w[1] + p[c + j] * w[2];
            double d = normal[a + j] * w[0] + normal[b + j] * w[1] + normal[c + j] * w[2];
            out.n[k * 3 + j] = d;
            length += d * d;
        }
        length = std::max(1e-9, std::sqrt(length));
        for (int j = 0; j < 3; j++)
            out.n[k * 3 + j] /= length;
    });
    record(ctx, "surface", start);
    return out;
}

Floats Layout::soft(const StageContext &ctx, const Floats &v, double density, double cm) const {
    double sigma = cm * density;
    int scale = 1;
    while (sigma >= 8 && size % (scale * 2) == 0) {
        sigma /= 2;
        scale *= 2;
    }
    require(sigma > 0 && sigma <= 1024, "invalid soft kernel");
    int radius = int(std::nearbyint(8 * sigma + 1)) / 2;
    double sum = 0;
    Floats kernel(2 * radius + 1), out(v.size());
    for (int i = -radius; i <= radius; i++)
        sum += std::exp(-.5 * (i / sigma) * (i / sigma));
    for (int i = -radius; i <= radius; i++)
        kernel[i + radius] = float(std::exp(-.5 * (i / sigma) * (i / sigma)) / sum);
#ifdef LL_METAL
    // The resident RGB kernel requires three channels. Scalar chin maps use
    // the general Gaussian dispatch below on the same device.
    if (gpu && v.size() == 3 * size_t(count())) {
        gpu->soft(*this, v, kernel, scale, out);
        return out;
    }
#endif
    Timing time{};
    check(ll_soft(ctx.device, ctx.library.c_str(), size, size, int(v.size() / count()), scale, count(),
                  hits.data(), v.data(), radius, kernel.data(), out.data(), &time));
    ctx.record("skin.soft", time);
    return out;
}

Part::Part(const StageContext &ctx, const Mesh &mesh, int kind, int views, const Doubles &p, MetalAtlas *gpu)
    : full(ctx, mesh, kind, Size, gpu), small(ctx, mesh, kind, Coarse, gpu), colour(full.count() * views * 3),
      trust(full.count() * views), mine(trust.size()), theirs(trust.size()), brow(full.count()),
      density(full.density(mesh, p)) {}

Floats Part::daylight(const StageContext &ctx, const Scene &scene, const Doubles &arrives) const {
    auto smooth = small.soft(ctx, Floats(arrives.begin(), arrives.end()), scene.near, .25);
    auto start = Clock::now();
    int w = small.size;
    Floats out(3 * full.count());
    each(full.count(), [&](int i) {
        int k = full.hits[i];
        float x = std::clamp((k % Size + .5f) * w / Size - .5f, 0.f, float(w - 1));
        float y = std::clamp((k / Size + .5f) * w / Size - .5f, 0.f, float(w - 1));
        int u = int(x), v = int(y);
        x -= u;
        y -= v;
        int l = v * w + u, r = l + (u + 1 < w), step = v + 1 < w ? w : 0;
        for (int j = 0; j < 3; j++) {
            auto get = [&](int idx) { return smooth[3 * small.donor[idx] + j]; };
            out[3 * i + j] =
                (get(l) * (1 - x) + get(r) * x) * (1 - y) + (get(l + step) * (1 - x) + get(r + step) * x) * y;
        }
    });
    record(ctx, "daylight.expand", start);
    return out;
}

// Hair infers hidden background. Skin instead uses the original labels and
// head-centre scale to separate fine strands from visible skin.
Photograph photograph(const StageContext &ctx, NSDictionary *item, const Camera &cam) {
    auto start = Clock::now();
    int w = cam.width, h = cam.height;
    require(w >= 3 && h >= 3 && w <= 16384 && h <= 16384 &&
                int64_t(w + 2) * (h + 2) * Photo::channels <= INT_MAX,
            "bad skin camera");
    double scale = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6, cam.at[2] - 172);
    NSDictionary *places = item[@"places"];
    require([places isKindOfClass:NSDictionary.class], "invalid skin landmarks");
    auto rgb = image(input_path(ctx.home, item[@"photo"]), w, h);
    auto mask = image(input_path(ctx.home, item[@"areas"]), w, h, 1);
    photo::resolve_hair_islands(mask, rgb, cam);
    // image() already returns RGB. ll_srgb expects BGR when decoding.
    const auto &lut = srgb::table();
    Doubles linear(rgb.size());
    each(w * h, [&](int i) {
        for (int j = 3 * i; j < 3 * i + 3; ++j)
            linear[j] = lut[rgb[j]];
    });
    record(ctx, "decode", start);
    // Keep the eyelids out of inferred fringe on both the initial map and coat passes.
    auto matte = photo::matte(ctx, linear, mask, w, h, scale, places, true);
    start = Clock::now();
    auto clean = photo::clean(mask, matte.cover, w, h, scale);
    record(ctx, "clean", start);
    Photograph result{std::move(linear), std::move(clean), scale};
    if (std::filesystem::is_regular_file(ctx.home / "recipe.json"))
        expose_cropped_scalp(ctx, places, cam, result);
    return result;
}

Photo::Photo(const StageContext &ctx, const Mesh &mesh, const Doubles &p, NSDictionary *item,
             const Camera &camera, bool front, bool single)
    : Photo(ctx, mesh, p, item, camera, front, single, photograph(ctx, item, camera)) {}

Photo::Photo(const StageContext &ctx, const Mesh &mesh, const Doubles &p, NSDictionary *item,
             const Camera &camera, bool front, bool single, Photograph prepared, bool normalize)
    : cam(camera) {
    auto &[linear, mask, scale] = prepared;
    require(mask.size() == size_t(cam.width) * cam.height && linear.size() == 3 * mask.size(),
            "incorrect photo channels");
    auto start = Clock::now();
    int w = cam.width, h = cam.height, n = w * h;
    auto face = feature_mask(item[@"places"], w, h, scale, false);
    auto ears = feature_mask(item[@"places"], w, h, scale, true);
    if (!front && !single)
        brow = brow_only_mask(item[@"places"], w, h, scale);
    Doubles back;
    Indices hair;
    Bytes bare(n);
    for (int i = 0; i < n; i++) {
        bool brow_or_feature = face[i] > .5f && mask[i] != 0 && mask[i] != 3;
        bare[i] = mask[i] == 1 || brow_or_feature;
        if (mask[i] == 2 && !brow_or_feature)
            hair.push_back(i);
        if (normalize && front && mask[i] == 0)
            for (int j = 0; j < 3; j++)
                back.push_back(linear[3 * i + j]);
    }
    if (normalize && front) {
        wall = percentile(back);
        require(wall > 0, "cannot normalize a black wall");
    }
    record(ctx, "labels", start);
    Doubles far;
    match::raster(ctx, cam, mesh, p, far);
    start = Clock::now();
    depth = erode(Floats(far.begin(), far.end()), w, h, 2);
    std::erase_if(far, [](double a) { return !std::isfinite(a); });
    px = cam.zoom / percentile(far);
    // Distances to a hair use the rendered median depth, not the head-centre scale.
    require(px > 0 && std::isfinite(px), "invalid skin depth");
    auto skin = erode(bare, w, h, 3);
    Distance gap(w, h, hair, false);
    packed.resize((w + 2) * (h + 2) * channels);
    each(n, [&](int i) {
        if (!std::isfinite(depth[i]))
            depth[i] = 0;
        float *a = &packed[((i / w + 1) * (w + 2) + 1 + i % w) * channels];
        for (int j = 0; j < 3; j++)
            a[j] = float(linear[3 * i + j]);
        a[3] = depth[i];
        a[4] = skin[i];
        a[5] = float(gap.value[i]) / 65536.f;
        a[6] = single ? std::max(face[i], ears[i]) : (front ? face[i] : ears[i]);
        a[7] = single ? 0.f : (front ? ears[i] : face[i]);
    });
    record(ctx, "masks", start);
}

float Photo::sample_brow(float padded_x, float padded_y) const {
    if (brow.empty())
        return 0.f;
    int w = cam.width, h = cam.height;
    float fx = std::clamp(padded_x - 1.f, 0.f, float(w - 1));
    float fy = std::clamp(padded_y - 1.f, 0.f, float(h - 1));
    int x = int(fx), y = int(fy), x1 = std::min(x + 1, w - 1), y1 = std::min(y + 1, h - 1);
    float u = fx - x, v = fy - y;
    float top = brow[y * w + x] * (1.f - u) + brow[y * w + x1] * u;
    float bot = brow[y1 * w + x] * (1.f - u) + brow[y1 * w + x1] * u;
    return top * (1.f - v) + bot * v;
}
} // namespace skin
