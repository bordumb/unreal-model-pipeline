// Mesh, camera, raster projection and lighting interfaces.
#pragma once
#include "app/stage.h"
#import <Foundation/Foundation.h>
#include <array>
#include <vector>

// Flattened triples in vertex order (meshes) or occupied pixel order (scenes).
namespace match {
NSDictionary *ordered_json(const std::filesystem::path &path, NSMutableArray<NSString *> *keys);
struct Mesh {
    std::vector<int> faces, kinds, twins;
    std::vector<float> uv;
    std::vector<double> mean;
};
struct Presets {
    std::vector<std::vector<float>> points;
    std::vector<int> twins;
};
Mesh heads(const std::filesystem::path &models_heads, bool whole, Presets *basis = nullptr);
std::array<double, 9> axes(double yaw, double pitch, double roll);
std::vector<double> normals(const std::vector<double> &p, const Mesh &m);
std::vector<int> mirror(const std::vector<double> &p);
bool bare(const Mesh &m, int face, const double *w);
bool brows(const Mesh &m, int face, const double *w);

struct Camera {
    int width, height;
    double zoom;
    std::array<double, 2> mid;
    std::array<double, 3> at;
    std::array<double, 9> axes;
};
Camera camera(NSDictionary *cam, int shrink = 1);
void project(const Camera &cam, const std::vector<double> &p, std::vector<double> &xy,
             std::vector<double> &z);
void raster(const StageContext &ctx, const Camera &cam, const Mesh &mesh, const std::vector<double> &p,
            std::vector<double> &depth, std::vector<int64_t> *face = nullptr,
            std::vector<double> *weight = nullptr);
struct Scene {
    int width, height;
    double near;
    std::vector<int> hits;
    std::vector<double> at, n;
};
std::vector<std::vector<double>> light(const StageContext &ctx, NSDictionary *found,
                                       const std::vector<double> &p, const Mesh &m,
                                       const std::vector<const Scene *> &scenes);
using D = std::vector<double>;
using V = std::array<double, 3>;
D read_head(const std::filesystem::path &path, size_t count);
void check(int result);
void note(const StageContext &ctx, const char *tag, Clock::time_point t);
struct Lamp {
    std::string name;
    V at, to;
    std::array<double, 2> size;
    double strength;
};

D columns(const StageContext &ctx, const Scene &s, const D &p, const Mesh &m, const std::vector<Lamp> &lamps);
std::vector<D> illuminate(const StageContext &ctx, const D &p, const Mesh &m,
                          const std::vector<const Scene *> &scenes, const std::vector<Lamp> &lamps,
                          double sky, V skin, bool precise);
} // namespace match
