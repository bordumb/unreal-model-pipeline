// Dispatch shared kernels on CUDA devices with explicit timing.
#include "core.h"
#include <cuda_runtime.h>
#include <mutex>
#define READ const
#define WRITE
#define FN __device__ __forceinline__
#define ABS abs
#define SQRT sqrtf
#define EXP expf
#define FLOOR floorf
#include "kernels.inc"
#define CEIL ceilf
#define MINIMUM fminf
#define MAXIMUM fmaxf
#define NEAREST rintf
#define STORE_NEAR(buf, i, v) atomicMax(reinterpret_cast<unsigned int *>(buf + i), __float_as_uint(v))
using ShadowReal = float;
#include "shadows.inc"
__global__ void cast_batch(int w, int h, int count, float *p, float *faces, float *lights, float *scratch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * count)
        cast_shadow(i, w, h, p, faces, lights, scratch);
}
__global__ void collect_batch(int n, int h, int count, int cols, float *pos, float *lights, float *scratch,
                              float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        gather_light(i, h, count, cols, pos, lights, scratch, out);
}

namespace {
__global__ void dispatch(int op, int n, int w, int h, int c, int r, float *a, float *b, float *d, float *e,
                         float *out) {
    element(blockIdx.x * blockDim.x + threadIdx.x, op, n, w, h, c, r, a, b, d, e, out);
}
void verify(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
struct Device {
    cudaStream_t stream{};
    cudaEvent_t start{}, end{};
    float *scratch = nullptr;
    size_t scratch_bytes = 0;
    float *buffers[5]{};
    size_t capacity[5]{};
    std::mutex lock;
    Device() {
        verify(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        verify(cudaEventCreate(&start));
        verify(cudaEventCreate(&end));
    }
    ~Device() {
        for (auto p : buffers)
            cudaFree(p);
        cudaFree(scratch);
        cudaEventDestroy(start);
        cudaEventDestroy(end);
        cudaStreamDestroy(stream);
    }
    void run(const Job &j, Timing &time) {
        std::lock_guard<std::mutex> guard(lock);
        for (int k = 0; k < 5; k++) {
            auto size = k == 4 ? j.output : j.bytes[k];
            if (capacity[k] < size) {
                verify(cudaFree(buffers[k]));
                buffers[k] = nullptr;
                capacity[k] = 0;
                verify(cudaMalloc(&buffers[k], size));
                capacity[k] = size;
            }
            if (k < 4 && size)
                verify(cudaMemcpyAsync(buffers[k], j.src[k], size, cudaMemcpyHostToDevice, stream));
        }
        verify(cudaEventRecord(start, stream));
        if (j.op == Flow) {
            for (int k = 0; k <= j.radius; ++k) {
                dispatch<<<(j.n + 255u) / 256, 256, 0, stream>>>(
                    j.op, j.n, j.w, j.h, j.channels, j.radius - k, buffers[k % 2 ? 4 : 0], buffers[1],
                    buffers[2], buffers[3], buffers[k % 2 ? 0 : 4]);
                verify(cudaGetLastError());
            }
        } else if (j.op == Gaussian) {
            dispatch<<<(j.n + 255u) / 256, 256, 0, stream>>>(BlurX, j.n, j.w, j.h, j.channels, j.radius,
                                                             buffers[0], buffers[1], nullptr, nullptr,
                                                             buffers[4]);
            verify(cudaGetLastError());
            dispatch<<<(j.n + 255u) / 256, 256, 0, stream>>>(BlurY, j.n, j.w, j.h, j.channels, j.radius,
                                                             buffers[4], buffers[1], nullptr, nullptr,
                                                             buffers[0]);
        } else if (j.op == Lighting) {
            size_t bytes = size_t(j.h) * j.h * j.radius * 4;
            if (scratch_bytes < bytes) {
                verify(cudaFree(scratch));
                scratch = nullptr;
                scratch_bytes = 0;
                verify(cudaMalloc(&scratch, bytes));
                scratch_bytes = bytes;
            }
            verify(cudaMemsetAsync(scratch, 0, bytes, stream));
            cast_batch<<<(j.w * j.radius + 255u) / 256, 256, 0, stream>>>(j.w, j.h, j.radius, buffers[0],
                                                                          buffers[1], buffers[3], scratch);
            verify(cudaGetLastError());
            collect_batch<<<(j.n + 255u) / 256, 256, 0, stream>>>(j.n, j.h, j.radius, j.channels, buffers[2],
                                                                  buffers[3], scratch, buffers[4]);
        } else
            dispatch<<<(j.n + 255u) / 256, 256, 0, stream>>>(j.op, j.n, j.w, j.h, j.channels, j.radius,
                                                             buffers[0], buffers[1], buffers[2], buffers[3],
                                                             buffers[4]);
        verify(cudaGetLastError());
        verify(cudaEventRecord(end, stream));
        verify(cudaMemcpyAsync(j.result,
                               buffers[(j.op == Gaussian || (j.op == Flow && j.radius % 2)) ? 0 : 4],
                               j.output, cudaMemcpyDeviceToHost, stream));
        verify(cudaStreamSynchronize(stream));
        float ms;
        verify(cudaEventElapsedTime(&ms, start, end));
        time.gpu_ns = static_cast<int64_t>(ms * 1e6);
    }
};
} // namespace
void cuda_run(const Job &j, Timing &time) {
    static Device gpu;
    gpu.run(j, time);
}
