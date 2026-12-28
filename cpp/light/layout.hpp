// Build pose-independent UV layouts and prepare per-view samples.
#pragma once
#ifdef LL_METAL
#import <Metal/Metal.h>
#endif
#include "core/scene.hpp"
#include "core/stand.hpp"
#include <future>
#include <numeric>

extern "C" {
int ll_soft(int, const char *, int, int, int, int, int, const int *, const float *, int, const float *,
            float *, Timing *);
int ll_atlas(int, const char *, int, int, int, const int *, double, const float *, const float *, int,
             const double *, int, double, float, const float *, float *, Timing *);
int ll_clear(int, int, int, const double *, const double *, const float *, const float *, double,
             unsigned char *);
int ll_srgb(int, int, const void *, void *);
}

namespace skin {
using match::Camera;
using match::Mesh;
using match::Scene;
constexpr int Head = 0, Body = 10, Size = 2048, Coarse = 512;

void check(int error);
void record(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing time = {});

double area(const Doubles &p, const int *f);

// The UV map is invariant under a pose or reflection. Compact away uncovered
// texels before interpolating the surface and keep each seam donor only once.
class MetalAtlas;
struct Layout {
    MetalAtlas *gpu;
    int size, part;
    Indices triangles, hits, face, donor;
    Doubles weights;
    Bytes bare;
    double pixels;
    Layout(const StageContext &ctx, const Mesh &mesh, int kind, int width, MetalAtlas *gpu);
    int count() const;
    double density(const Mesh &mesh, const Doubles &p) const;
    Scene surface(const StageContext &ctx, const Mesh &mesh, const Doubles &p, const Doubles &normal,
                  const Indices *twins) const;
    Floats soft(const StageContext &ctx, const Floats &v, double density, double cm) const;
};

struct Part {
    Layout full, small;
    Floats colour, trust, mine, theirs, brow;
    double density;
    Part(const StageContext &ctx, const Mesh &mesh, int kind, int views, const Doubles &p, MetalAtlas *gpu);
    Floats daylight(const StageContext &ctx, const Scene &scene, const Doubles &arrives) const;
};

struct Photograph {
    Doubles linear;
    Bytes clean;
    double scale;
};
Photograph photograph(const StageContext &ctx, NSDictionary *item, const Camera &cam);

struct Photo {
    Camera cam;
    Floats packed, depth, brow;
    double px;
    double wall = 0;
    static constexpr int channels = 8;
    Photo(const StageContext &ctx, const Mesh &mesh, const Doubles &p, NSDictionary *item,
          const Camera &camera, bool front, bool single);
    Photo(const StageContext &ctx, const Mesh &mesh, const Doubles &p, NSDictionary *item,
          const Camera &camera, bool front, bool single, Photograph prepared, bool normalize = true);
    float sample_brow(float padded_x, float padded_y) const;
};

// The production stage binds ll_clear. Offline probes can isolate visibility
// while sharing the full sampling, illumination and publication path.
using Visibility = decltype(&ll_clear);
void run(const StageContext &ctx, Visibility visible);

// Projection borrows the GPU query buffer until the next sampling request.
struct Projection {
    Floats padded, storage, front;
    Bytes clear;
    const float *samples;
    // A side camera must see bare skin inside the ear. The front also owns the eyelids.
    float ownership(int slot, int i) const {
        auto s = samples + i * Photo::channels;
        return clear[i] && (slot == 0 || s[4] > .99f) ? s[6] * front[i] : 0.f;
    }
    Projection(const StageContext &ctx, const Layout &layout, const Scene &surf, const Photo &photo,
               Visibility visible, float *unpadded = nullptr);
};

// A correction round supplies the measured background and consumes the still
// linear compact colours before adding flat hair. Initial maps go straight to PNG.
Bytes blend(const StageContext &ctx, Part &part, int views, const RGB &ratio, double level,
            std::array<float, 3> &usual, Floats *correction = nullptr);

struct Normalization {
    RGB light;
    double own;
};
} // namespace skin
