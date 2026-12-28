// Configure cameras, lighting and skin responses for studio feedback.
#pragma once
#include "capture.hpp"
#include "wall.hpp"

namespace feedback {
skin::Stand load_stand(const Path &file);
V unit(const V &v);
V direction(const skin::Stand &s, const V &v);
bool dark_wall(const B &photo, const B &area);

struct View {
    string name;
    NSString *key;
    NSDictionary *page, *found;
    match::Camera cam;
    int w, h;
    B photo, area;
    bool dark;
    Path wall, mask;
    double shine = .4, most = 1, near = 0;
    V level = {1, 1, 1};
    I bare;
    Pixels target;

    View(const Path &home, NSString *key, NSDictionary *cameras, NSDictionary *pages, NSDictionary *lamps,
         const Path &settings, const Path &look, Engine &engine);
    void prepare(Engine &engine, const match::Mesh &mesh, const D &points, const D &normals,
                 bool finish = false);
    NSDictionary *description(const skin::Stand &stand, int times) const;
};

struct Studio {
    Engine engine;
    const Path home, look, settings, light;
    Capture &capture;
    skin::Stand stand;
    std::vector<View> views;
    I all;
    NSDictionary *eyes = nil;
    Studio(const StageContext &ctx, const Path &look, Capture &capture, const Path &textures = {},
           const Path &initial = {});
    Frames shoot(const I &selected, int times, NSArray *hair = nil, NSDictionary *hairlook = nil);
};
} // namespace feedback
