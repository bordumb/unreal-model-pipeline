// Arithmetic dispatch ABI and typed operation timing.
#pragma once
#include <cstddef>
#include <functional>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <chrono>

// Contiguous arrays cross this boundary. Ownership stays with the caller.
// A device operation returns only after its result is available to the caller.
struct Timing {
    int64_t elapsed_ns, gpu_ns, upload_bytes, download_bytes;
};
using Clock = std::chrono::steady_clock;
extern thread_local std::string last_error;
int checked(const std::function<void()> &f) noexcept;
void require(bool value, const char *reason);
enum Op {
    Raster = 0,
    Skinning,
    Shade,
    BlurX,
    BlurY,
    Ratio,
    Apply,
    Move,
    Sample,
    Lighting,
    Search,
    Gaussian,
    Iris,
    Flow,
    Count
};
struct Job {
    int op, n, w, h, channels, radius;
    const char *path;
    const void *src[4];
    size_t bytes[4];
    void *result;
    size_t output;
};
void metal_run(const Job &, Timing &);
void cuda_run(const Job &, Timing &);
void execute(int device, const Job &, Timing &);
extern "C" {
const char *ll_error();
int ll_mirror(int n, const double *xyz, int *ids);
int ll_dispatch(int device, const Job *job, Timing *time);
int ll_raster(int device, const char *path, int n, int w, int h, int xy32, const double *xy, const double *z,
              const int32_t *order, int64_t *face, double *weight, double *depth, Timing *time);
int ll_factor(int n, int64_t *columns, int *rows, double *values, void **handle);
int ll_solve(void *handle, int count, const int *indices, float *dest);
void ll_release(void *handle);
}
