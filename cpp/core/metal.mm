// Compile Metal pipelines and reuse buffers across dispatches.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "core.h"
#include <mutex>
#include <cstring>

namespace {
struct Metal {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLComputePipelineState> light = nil;
    id<MTLBuffer> shadows = nil;
    id<MTLBuffer> slots[5] = {};
    std::mutex lock;
    std::string loaded;
    void run(const Job &j, Timing &t) {
        std::lock_guard guard(lock);
        require(device && queue && j.path, "Metal device or shader path missing");
        if (!pipeline || loaded != j.path) {
            NSError *error = nil;
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:j.path]];
            id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
            if (!lib)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            id<MTLFunction> fn = [lib newFunctionWithName:@"run"];
            require(fn, "no kernel named run");
            pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipeline)
                throw std::runtime_error(error.localizedDescription.UTF8String);
            light = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lighting"]
                                                          error:&error];
            require(light, "missing Metal light pipeline");
            loaded = j.path;
        }
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        require(enc, "cannot start Metal command");
        auto state = j.op == Lighting ? light : pipeline;
        [enc setComputePipelineState:state];
        for (int k = 0; k < 5; k++) {
            size_t bytes = k == 4 ? j.output : j.bytes[k];
            size_t capacity = bytes ? bytes : 4;
            if (slots[k].length < capacity)
                slots[k] = [device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
            require(slots[k], "Metal allocation failed");
            if (k != 4 && bytes)
                memcpy(slots[k].contents, j.src[k], bytes);
            [enc setBuffer:slots[k] offset:0 atIndex:k];
        }
        int args[] = {j.op, j.n, j.w, j.h, j.channels, j.radius};
        NSUInteger threads = MIN(256, state.maxTotalThreadsPerThreadgroup);
        // Reuse the upload slot for the final image. The horizontal
        // intermediate stays on the GPU until the vertical pass reads it.
        if (j.op == Flow) {
            for (int k = 0; k < j.radius; ++k) {
                args[5] = j.radius - k;
                [enc setBytes:args length:sizeof(args) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(j.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setBuffer:slots[k % 2 ? 0 : 4] offset:0 atIndex:0];
                [enc setBuffer:slots[k % 2 ? 4 : 0] offset:0 atIndex:4];
            }
            args[5] = 0;
        }
        if (j.op == Gaussian) {
            args[0] = BlurX;
            [enc setBytes:args length:sizeof(args) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(j.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setBuffer:slots[4] offset:0 atIndex:0];
            [enc setBuffer:slots[0] offset:0 atIndex:4];
            args[0] = BlurY;
        }
        if (j.op == Lighting) {
            size_t bytes = size_t(j.h) * j.h * j.radius * 4;
            if (shadows.length < bytes)
                shadows = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(shadows, "Metal shadow allocation failed");
            memset(shadows.contents, 0, bytes);
            [enc setBuffer:shadows offset:0 atIndex:6];
            [enc setBytes:args length:sizeof(args) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(j.w * j.radius, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            args[0] = 10;
        }
        [enc setBytes:args length:sizeof(args) atIndex:5];

        [enc dispatchThreads:MTLSizeMake(j.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Metal dispatch failed");
        t.gpu_ns = static_cast<int64_t>((cmd.GPUEndTime - cmd.GPUStartTime) * 1e9);
        memcpy(j.result, slots[(j.op == Gaussian || (j.op == Flow && j.radius % 2)) ? 0 : 4].contents,
               j.output);
    }
};
} // namespace
void metal_run(const Job &j, Timing &time) {
    @autoreleasepool {
        static Metal gpu;
        gpu.run(j, time);
    }
}
