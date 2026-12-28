// Validate buffers and dispatch portable operations to CPU, Metal or CUDA.
#include "core.h"
#include <cmath>
#include <vector>
static void cpu_lighting(const Job &);
#include <algorithm>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#define READ const
#define WRITE
#define FN static inline
#define ABS std::abs
#define SQRT std::sqrt
#define EXP std::exp
#define FLOOR std::floor
#include "kernels.inc"

thread_local std::string last_error;
int checked(const std::function<void()> &f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception &e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown native failure";
    }
    return -1;
}
void require(bool value, const char *reason) {
    if (!value)
        throw std::invalid_argument(reason);
}

extern "C" const char *ll_error() { return last_error.c_str(); }
static void cpu(const Job &j) {
    auto block = [&](size_t k) {
        int end = std::min<size_t>(j.n, (k + 1) * 2048);
        for (int i = int(k * 2048); i < end; i++)
            element(i, j.op, j.n, j.w, j.h, j.channels, j.radius, (const float *)j.src[0],
                    (const float *)j.src[1], (const float *)j.src[2], (const float *)j.src[3],
                    (float *)j.result);
    };
    size_t count = (j.n + 2047ULL) / 2048;
#ifdef __APPLE__
    dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &block,
                     [](void *f, size_t k) { (*static_cast<decltype(block) *>(f))(k); });
#else
    for (size_t k = 0; k < count; k++)
        block(k);
#endif
}

template <class F> static void parallel_work(int n, F fn) {
#ifdef __APPLE__
    dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &fn, [](void *p, size_t k) { (*static_cast<F *>(p))(int(k)); });
#else
    for (int i = 0; i < n; ++i)
        fn(i);
#endif
}

// Keep tap order for every channel, but accumulate adjacent outputs in
// independent lanes. Reflect once per padded column or input row instead
// of calculating the border inside each multiply.
static void gaussian_cpu(const Job &j, float *middle) {
    const int r = j.radius, c = j.channels, width = j.w * c;
    const int taps = r * 2 + 1, stride = width + 2 * r * c;
    const int groups = std::min(64, j.h);
    const auto weights = static_cast<const float *>(j.src[1]);
    const auto source = static_cast<const float *>(j.src[0]);
    auto reflect = [](int p, int n) {
        if (n == 1)
            return 0;
        int period = 2 * (n - 1);
        int q = std::abs(p) % period;
        return q < n ? q : period - q;
    };
    std::vector<int> x(taps), y(j.h + 2 * r);
    for (int i = 0; i < taps; ++i)
        x[i] = i * c;
    for (int i = 0; i < int(y.size()); ++i)
        y[i] = reflect(i - r, j.h) * width;
    auto filter = [&](const float *src, const int *offset, float *out) {
        int i = 0;
        for (; i + 16 <= width; i += 16) {
            float lane[16]{};
            for (int tap = 0; tap < taps; ++tap) {
                auto in = src + offset[tap] + i;
                for (int t = 0; t < 16; ++t)
                    lane[t] += in[t] * weights[tap];
            }
            std::copy_n(lane, 16, out + i);
        }
        for (; i < width; i++) {
            float sum = 0;
            for (int tap = 0; tap < taps; ++tap)
                sum += src[offset[tap] + i] * weights[tap];
            out[i] = sum;
        }
    };
    std::vector<float> halo(size_t(groups) * stride);
    parallel_work(groups, [&](int group) {
        float *line = halo.data() + group * stride;
        for (int row = group; row < j.h; row += groups) {
            auto in = source + row * width;
            std::copy_n(in, width, line + r * c);
            for (int i = 0; i < r; ++i) {
                std::copy_n(in + reflect(i - r, j.w) * c, c, line + i * c);
                std::copy_n(in + reflect(j.w + i, j.w) * c, c, line + (j.w + r + i) * c);
            }
            filter(line, x.data(), middle + row * width);
        }
    });
    parallel_work(
        j.h, [&](int row) { filter(middle, y.data() + row, static_cast<float *>(j.result) + row * width); });
}

void execute(int dev, const Job &j, Timing &time) {
    if (!dev && j.op == Lighting)
        return cpu_lighting(j);
    if (!dev && j.op == Flow) {
        Job pass = j;
        std::vector<float> temp(j.output / 4);
        for (int k = j.radius; k >= 0; --k) {
            pass.radius = k;
            pass.result = k % 2 ? temp.data() : j.result;
            cpu(pass);
            pass.src[0] = pass.result;
        }
        return;
    }
    if (!dev && j.op == Gaussian) {
        Job pass = j;
        std::vector<float> temp(j.output / 4);
        // Bound per-worker padding for unusually wide images. The generic
        // dispatch also handles kernels larger than the common texture range.
        if (j.w <= 32768 && j.h <= 32768 && j.radius <= 4096 && j.channels <= 5)
            return gaussian_cpu(j, temp.data());
        pass.op = BlurX;
        pass.result = temp.data();
        cpu(pass);
        pass.op = BlurY;
        pass.src[0] = temp.data();
        pass.result = j.result;
        return cpu(pass);
    }
    if (!dev)
        return cpu(j);
    for (auto len : j.bytes)
        time.upload_bytes += len;
    time.download_bytes += j.output;
#ifdef LL_METAL
    if (dev == 1)
        return metal_run(j, time);
#endif
#ifdef LL_CUDA
    if (dev == 2)
        return cuda_run(j, time);
#endif
    throw std::runtime_error("requested backend unavailable in this build");
}

extern "C" int ll_dispatch(int device, const Job *job, Timing *time) {
    return checked([&] {
        require(job && time, "missing job");
        *time = {};
        auto start = Clock::now();
        const Job &j = *job;
        require(j.n > 0 && j.w >= 0 && j.h >= 0 && j.channels > 0 && j.radius >= 0 && j.radius <= 65535 &&
                    j.op > Raster && j.op < Count,
                "invalid kernel shape");
        size_t n = j.n, w = j.w, h = j.h, c = j.channels, out = n;
        auto check = [&](int k, size_t size) {
            require(size <= INT32_MAX && j.src[k] && j.bytes[k] == 4 * size, "invalid input size");
        };
        require(n * c <= INT32_MAX && w * h <= INT32_MAX && c <= 16, "oversized kernel shape");
        switch (j.op) {
        case Flow: {
            require(w && n <= 16777216 && j.radius <= 1024, "invalid flow field");
            check(0, n * 3);
            check(1, n * w);
            check(2, n * 3);
            check(3, n * 4);
            auto ids = static_cast<const float *>(j.src[1]);
            for (size_t i = 0; i < n * w; ++i)
                require(ids[i] >= 0 && ids[i] < n, "invalid flow neighbour");
            out = n * 3;
            break;
        }
        case Iris:
            require(w > 1 && h > 1 && j.radius > 0 && n % j.radius == 0, "bad circle layout");
            check(0, w * h);
            check(1, 2 * w * h);
            check(2, n / j.radius * 4);
            check(3, 2 * j.radius);
            break;
        case Search: {
            check(0, w * h * 6);
            check(3, 4);
            auto info = static_cast<const float *>(j.src[3]);
            for (int i = 0; i < 3; i++)
                require(info[i] >= 1 && info[i] < 16000000, "bad region");
            size_t count = size_t(info[0]) + size_t(info[1]) + size_t(info[2]);
            size_t blocks = (count + 63) / 64;
            require(w && h && n % blocks == 0 && n <= INT32_MAX / 5, "bad search count");
            check(1, count * 5);
            check(2, (n / blocks) * 6);
            out = n * 5;
            break;
        }
        case Lighting: {
            require(j.radius > 0 && j.radius <= 64 && h > 0 && h <= 4096 && h * h * j.radius <= INT32_MAX &&
                        w > 0 && w * j.radius <= INT32_MAX && j.bytes[0] % 12 == 0 &&
                        j.bytes[0] / 12 <= 16777216,
                    "invalid shadow batch");
            size_t points = j.bytes[0] / 12;
            check(0, points * 3);
            check(1, w * 3);
            check(2, n * 6);
            check(3, j.radius * 22);
            out = n * c;
            auto faces = static_cast<const float *>(j.src[1]);
            for (size_t i = 0; i < 3 * w; i++)
                require(faces[i] >= 0 && faces[i] < points, "invalid face");
            auto lights = static_cast<const float *>(j.src[3]);
            for (int i = 0; i < j.radius; i++)
                require(lights[i * 22 + 21] >= 0 && lights[i * 22 + 21] < c, "invalid light index");
            break;
        }
        case Skinning:
            require(w && h, "empty skeleton");
            check(0, n * 3);
            check(1, n * w);
            check(2, n * w);
            check(3, h * 12);
            out = n * 3;
            break;
        case Shade:
            check(0, n * 3);
            check(1, n * 3);
            check(2, n);
            check(3, 6);
            break;
        case Gaussian:
        case BlurX:
        case BlurY:
            require(n == w * h && w < INT32_MAX / 2 && h < INT32_MAX / 2, "incorrect image dimensions");
            check(0, n * c);
            check(1, 2 * j.radius + 1);
            out = n * c;
            break;
        case Ratio:
            check(0, n);
            check(1, n);
            check(2, 3);
            break;
        case Apply:
            require(n % c == 0, "incomplete colour");
            check(0, n);
            check(1, n);
            check(2, 2);
            check(3, n / c);
            break;
        case Move:
            require(w > 0, "no columns");
            check(0, n * w);
            check(1, w);
            break;
        case Sample:
            require(w && h, "empty image");
            check(0, w * h * c);
            check(1, n * 2);
            out = n * c;
            break;
        }
        require(j.result && j.output == 4 * out, "invalid result size");
        for (int k = 0; k < 4; k++)
            require(!j.bytes[k] || j.src[k], "missing input");
        execute(device, j, *time);
        time->elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    });
}

#define CEIL std::ceil
#define MINIMUM std::min
#define MAXIMUM std::max
#define NEAREST std::nearbyint
#define STORE_NEAR(buf, i, v) buf[i] = std::max(buf[i], v)
using ShadowReal = float;
#include "shadows.inc"
static void cpu_lighting(const Job &j) {
    std::vector<float> z(size_t(j.h) * j.h * j.radius);
    auto lights = static_cast<const float *>(j.src[3]);
    // Maps are independent. Preserve the serial triangle order inside
    // each map, then join before reading any visibility query.
    parallel_work(j.radius, [&](int k) {
        for (int i = 0; i < j.w; ++i)
            cast_shadow(k * j.w + i, j.w, j.h, (const float *)j.src[0], (const float *)j.src[1], lights,
                        z.data());
    });
    parallel_work((j.n + 1023) / 1024, [&](int block) {
        for (int i = block * 1024; i < std::min(j.n, (block + 1) * 1024); ++i)
            gather_light(i, j.h, j.radius, j.channels, (const float *)j.src[2], lights, z.data(),
                         (float *)j.result);
    });
}

// FP64 shadow comparisons for the texture pass. A single incorrect
// visibility bit can switch the winning photograph for an entire seam.
namespace precise {
using ShadowReal = double;
static double sat(double x, double low, double high) { return std::clamp(x, low, high); }
#include "shadows.inc"
} // namespace precise
extern "C" int ll_visibility(int vertices, int triangles, int samples, int width, int count, int cols,
                             const double *xyz, const double *faces, const double *spots,
                             const double *lights, double *out) {
    return checked([&] {
        require(vertices > 0 && vertices <= INT32_MAX / 3 && triangles > 0 && triangles <= INT32_MAX / 64 &&
                    samples > 0 && samples <= INT32_MAX / 16 && width > 0 && width <= 4096 && count > 0 &&
                    count <= 64 && cols > 0 && cols <= 16 && xyz && faces && spots && lights && out,
                "invalid visibility pass");
        for (int i = 0; i < triangles * 3; ++i)
            require(faces[i] >= 0 && faces[i] < vertices, "bad shadow index");
        for (int k = 0; k < count; ++k)
            require(lights[22 * k + 21] >= 0 && lights[22 * k + 21] < cols, "bad light column");
        std::vector<double> z(size_t(width) * width * count);
        parallel_work(count, [&](int k) {
            for (int i = 0; i < triangles; ++i)
                precise::cast_shadow(k * triangles + i, triangles, width, xyz, faces, lights, z.data());
        });
        parallel_work((samples + 1023) / 1024, [&](int k) {
            for (int i = k * 1024; i < std::min(samples, (k + 1) * 1024); ++i)
                precise::gather_light(i, width, count, cols, spots, lights, z.data(), out);
        });
    });
}
