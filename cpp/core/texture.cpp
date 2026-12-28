// Project, filter and sample surface textures and atlases.
#include "core.h"
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
template <class F> void parallel(int count, F fn) {
#ifdef __APPLE__
    dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &fn,
                     [](void *p, size_t i) { (*static_cast<F *>(p))(int(i)); });
#else
    for (int i = 0; i < count; i++)
        fn(i);
#endif
}
} // namespace

extern "C" int ll_surface(int pixels, int hits, int vertices, int triangles, const int64_t *face,
                          const double *weights, const int32_t *ids, const double *xyz, const double *normals,
                          double *at, double *out) {
    return checked([&] {
        require(pixels > 0 && pixels <= INT32_MAX / 3 && hits >= 0 && hits <= pixels && vertices > 0 &&
                    triangles > 0 && triangles < INT32_MAX / 3 && vertices < INT32_MAX / 3 && face &&
                    weights && ids && xyz && normals && at && out,
                "bad surface");
        for (int k = 0; k < 3 * triangles; k++)
            require(ids[k] >= 0 && ids[k] < vertices, "bad vertex index");
        int blocks = (pixels + 4095) / 4096;
        std::vector<int> first(blocks + 1, 0);
        for (int i = 0; i < pixels; i++) {
            require(face[i] < triangles, "bad face index");
            if (face[i] >= 0)
                ++first[i / 4096 + 1];
        }
        for (int i = 0; i < blocks; i++)
            first[i + 1] += first[i];
        require(first.back() == hits, "mask does not match topology");
        parallel(blocks, [&](int k) {
            int pos = first[k] * 3;
            for (int i = k * 4096; i < std::min(pixels, (k + 1) * 4096); i++) {
                if (face[i] < 0)
                    continue;
                const int *f = ids + 3 * face[i];
                const double *w = weights + i * 3;
                double length = 0;
                for (int j = 0; j < 3; j++) {
                    int a = f[0] * 3 + j, b = f[1] * 3 + j, c = f[2] * 3 + j;
                    at[pos + j] = xyz[a] * w[0] + xyz[b] * w[1] + xyz[c] * w[2];
                    double v = normals[a] * w[0] + normals[b] * w[1] + normals[c] * w[2];
                    length += v * v;
                    out[pos + j] = v;
                }
                double norm = std::max(1e-9, std::sqrt(length));
                for (int j = 0; j < 3; j++)
                    out[pos + j] /= norm;
                pos += 3;
            }
        });
    });
}

// The extra channel carries valid coverage. Downsample, blur and interpolate
// numerator and denominator on the same grid so seams never bleed into skin.
extern "C" int ll_soft(int device, const char *path, int w, int h, int channels, int scale, int n,
                       const int *indices, const float *values, int radius, const float *kernel, float *out,
                       Timing *time) {
    return checked([&] {
        auto start = Clock::now();
        require(time && scale > 0 && w > 0 && h > 0 && w % scale == 0 && h % scale == 0 && channels > 0 &&
                    channels <= 4 && int64_t(w) * h <= INT32_MAX / 5 && n > 0 &&
                    int64_t(n) <= int64_t(w) * h && radius >= 0 && radius <= 4096 && kernel && indices &&
                    values && out,
                "bad soft map");
        *time = {};
        int width = w / scale, height = h / scale, c = channels + 1;
        for (int i = 0; i < n; i++)
            require(indices[i] >= 0 && indices[i] < w * h && (!i || indices[i] > indices[i - 1]),
                    "invalid texture sample");
        std::vector<float> a(size_t(width) * height * c, 0), b(a.size());
        parallel(height, [&](int row) {
            int k = int(std::lower_bound(indices, indices + n, row * w * scale) - indices);
            int end = (row + 1) * w * scale;
            for (; k < n && indices[k] < end; k++) {
                float *sample = a.data() + (row * width + (indices[k] % w) / scale) * c;
                for (int j = 0; j < channels; j++)
                    sample[j] += values[k * channels + j];
                sample[channels] += 1;
            }
        });
        Job job{Gaussian,
                width * height,
                width,
                height,
                c,
                radius,
                path,
                {a.data(), kernel, nullptr, nullptr},
                {a.size() * 4, size_t(2 * radius + 1) * 4, 0, 0},
                b.data(),
                b.size() * 4};
        execute(device, job, *time);
        a.swap(b);
        parallel((n + 4095) / 4096, [&](int block) {
            for (int i = block * 4096; i < std::min(n, (block + 1) * 4096); i++) {
                float x = std::clamp((indices[i] % w + .5f) / scale - .5f, 0.f, float(width - 1));
                float y = std::clamp((indices[i] / w + .5f) / scale - .5f, 0.f, float(height - 1));
                int left = int(x), top = int(y), right = std::min(left + 1, width - 1),
                    bottom = std::min(top + 1, height - 1);
                x -= left;
                y -= top;
                auto mix = [&](int j) {
                    float u =
                        (1 - x) * a[(top * width + left) * c + j] + x * a[(top * width + right) * c + j];
                    float v = (1 - x) * a[(bottom * width + left) * c + j] +
                              x * a[(bottom * width + right) * c + j];
                    return u * (1 - y) + v * y;
                };
                float den = std::max(mix(channels), 0.001f * scale * scale);
                for (int j = 0; j < channels; j++)
                    out[i * channels + j] = mix(j) / den;
            }
        });
        time->elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    });
}

// Work only on occupied texels. Carry confidence with colour through the
// pyramid so the same blur handles both numerator and denominator.
namespace {
using Image = std::vector<float>;
struct Atlas {
    int device;
    const char *path;
    int width, height, n;
    const int *index;
    double density;
    Timing *time;

    template <class F> void each(F fn) const {
        parallel((n + 4095) / 4096, [&](int block) {
            for (int i = block * 4096; i < std::min(n, (block + 1) * 4096); ++i)
                fn(i);
        });
    }
    Image blur(const float *pixels, int channels, double cm) const {
        require(std::isfinite(cm) && cm > 0 && cm * density <= 1e6, "bad filter width");
        double sigma = cm * density;
        int scale = 1;
        while (sigma >= 8 && width % (scale * 2) == 0 && height % (scale * 2) == 0) {
            scale *= 2;
            sigma /= 2;
        }
        require(sigma <= 1024, "non-divisible atlas scale");
        int radius = int(std::nearbyint(sigma * 8 + 1)) / 2;
        Image kernel(2 * radius + 1), result(size_t(n) * channels);
        double sum = 0;
        for (int i = -radius; i <= radius; ++i)
            sum += std::exp(-0.5 * (i / sigma) * (i / sigma));
        for (int i = -radius; i <= radius; ++i)
            kernel[i + radius] = float(std::exp(-0.5 * (i / sigma) * (i / sigma)) / sum);
        Timing t{};
        if (ll_soft(device, path, width, height, channels, scale, n, index, pixels, radius, kernel.data(),
                    result.data(), &t))
            throw std::runtime_error(ll_error());
        time->gpu_ns += t.gpu_ns;
        time->upload_bytes += t.upload_bytes;
        time->download_bytes += t.download_bytes;
        return result;
    }

    Image carry(const float *colour, const float *trust, const float *usual) const {
        Image known(n * 4), out(n * 3), sure(trust, trust + n);
        each([&](int i) {
            known[4 * i + 3] = trust[i];
            for (int j = 0; j < 3; j++)
                out[i * 3 + j] = known[i * 4 + j] = colour[i * 3 + j] * trust[i];
        });
        for (double cm : {0.2, 0.6, 2., 6., 20.}) {
            Image soft = blur(known.data(), 4, cm);
            each([&](int i) {
                float have = soft[i * 4 + 3];
                float add = std::clamp(have / .05f, 0.f, 1.f) * (1 - sure[i]);
                for (int j = 0; j < 3; j++)
                    out[3 * i + j] += soft[4 * i + j] * (add / std::max(have, 1e-6f));
                sure[i] += add;
            });
        }
        each([&](int i) {
            for (int j = 0; j < 3; j++)
                out[3 * i + j] += usual[j] * (1 - sure[i]);
        });
        return out;
    }
    // Keep only the previous level per view. Sum one frequency band
    // at a time rather than retaining every image at full resolution.
    void blend(const float *colours, const float *trust, int views, const double *bands, int levels,
               double neat, float least, float *out) const {
        Image best(n, -1);
        std::vector<int> owner(n);
        std::vector<Image> now, mask;
        for (int k = 0; k < views; ++k) {
            const float *t = trust + size_t(k) * n, *c = colours + size_t(k) * n * 3;
            auto score = blur(t, 1, neat);
            Image base(3 * n), know(n);
            each([&](int i) {
                float merit = t[i] > least ? score[i] : 0;
                if (merit > best[i]) {
                    best[i] = merit;
                    owner[i] = k;
                }
                know[i] = std::clamp((t[i] - least) / least, 0.f, 1.f);
                for (int j = 0; j < 3; ++j)
                    base[3 * i + j] = std::cbrt(std::max(0.f, c[3 * i + j]));
            });
            double sum = 0, weighted[3] = {};
            for (int i = 0; i < n; ++i) {
                double weight = know[i] + 1e-9;
                sum += weight;
                for (int j = 0; j < 3; ++j)
                    weighted[j] += base[3 * i + j] * weight;
            }
            float usual[3];
            for (int j = 0; j < 3; j++)
                usual[j] = float(weighted[j] / sum);
            now.push_back(carry(base.data(), know.data(), usual));
        }
        for (int k = 0; k < views; k++) {
            mask.emplace_back(n);
            each([&](int i) { mask[k][i] = owner[i] == k; });
        }
        std::fill(out, out + 3 * n, 0.f);
        for (int level = 0; level <= levels; level++) {
            Image mix(4 * n);
            for (int k = 0; k < views; k++) {
                // The residual band uses the same weight as the coarsest
                // detail band. Keep that blur in place for one final pass.
                if (level == levels - 1)
                    mask[k] = blur(mask[k].data(), 1, bands[level]);
                auto share = level >= levels - 1 ? Image() : blur(mask[k].data(), 1, bands[level]);
                const auto &weight = share.empty() ? mask[k] : share;
                auto next = level < levels ? blur(now[k].data(), 3, bands[level]) : Image();
                each([&](int i) {
                    for (int j = 0; j < 3; j++) {
                        int at = 3 * i + j;
                        mix[4 * i + j] += (now[k][at] - (next.empty() ? 0 : next[at])) * weight[i];
                    }
                    mix[4 * i + 3] += weight[i];
                });
                now[k].swap(next);
            }
            each([&](int i) {
                for (int j = 0; j < 3; j++)
                    out[3 * i + j] += mix[4 * i + j] / std::max(1e-6f, mix[4 * i + 3]);
            });
        }
        each([&](int i) {
            for (int j = 0; j < 3; j++) {
                float v = std::max(0.f, out[3 * i + j]);
                out[3 * i + j] = v * v * v;
            }
        });
    }
};
} // namespace
extern "C" int ll_atlas(int device, const char *path, int width, int height, int n, const int *index,
                        double density, const float *colours, const float *trust, int views,
                        const double *bands, int levels, double neat, float least, const float *usual,
                        float *out, Timing *time) {
    return checked([&] {
        auto start = Clock::now();
        require(width > 0 && height > 0 && int64_t(width) * height <= INT32_MAX / 5 && n > 0 &&
                    n <= width * height && index && density > 0 && std::isfinite(density) && colours &&
                    trust && views >= 1 && views <= 16 && levels >= 0 && levels <= 32 && out && time,
                "invalid atlas");
        *time = {};
        Atlas atlas{device, path, width, height, n, index, density, time};
        if (levels) {
            require(bands && least > 0, "bad bands");
            atlas.blend(colours, trust, views, bands, levels, neat, least, out);
        } else {
            require(usual && views == 1, "missing background");
            auto result = atlas.carry(colours, trust, usual);
            std::copy(result.begin(), result.end(), out);
        }
        time->elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    });
}

// Visibility determines source ownership. Roundoff in the GPU depth lookup
// can flip an entire seam. Refine only uncertain comparisons in FP64.
extern "C" int ll_clear(int n, int width, int height, const double *xy, const double *far, const float *depth,
                        const float *sample, double bias, unsigned char *clear) {
    return checked([&] {
        require(n > 0 && n <= INT32_MAX / 2 && width >= 3 && height >= 3 &&
                    int64_t(width) * height <= INT32_MAX && xy && far && depth && sample && clear &&
                    std::isfinite(bias),
                "bad depth query");
        parallel((n + 4095) / 4096, [&](int k) {
            for (int i = k * 4096; i < std::min(n, (k + 1) * 4096); ++i) {
                double x = xy[i * 2], y = xy[i * 2 + 1];
                clear[i] = 0;
                if (!(x >= 1 && y >= 1 && x <= width - 2 && y <= height - 2))
                    continue;
                double z = sample[i];
                // Includes the coordinate quantisation error at depth edges.
                double tolerance = std::max(1., std::abs(z)) * std::max(width, height) * 4.8e-7;
                if (std::abs(far[i] - bias - z) <= tolerance) {
                    int u = int(x), v = int(y);
                    const float *p = depth + v * width + u;
                    x -= u;
                    y -= v;
                    z = (1 - y) * ((1 - x) * p[0] + x * p[1]) + y * ((1 - x) * p[width] + x * p[width + 1]);
                }
                clear[i] = far[i] < z + bias;
            }
        });
    });
}
