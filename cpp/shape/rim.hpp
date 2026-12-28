// Project landmarks and trace visible face contours.
#pragma once
#include "heads.hpp"

namespace solve {
double crossing(const skin::Bytes &rgb, int width, Pair at, Pair unit);
bool ear_point(V p);
Params parameters(const D &x, int view);
V row(const Camera &cam, int k);
V local(const Camera &cam, V q);
Pair seen(const Camera &cam, V q);
void refine_jaw(Line &curve, const Line &normals, const I &keep, const Line &marks, NSArray *sure,
                const skin::Bytes &rgb, int width, double px, double yaw, D *verified = nullptr);
struct Sample {
    Spot spot;
    Pair at;
    double off;
    Pair across{};
    int part = -1;
    double jaw = NAN;
};
struct Feature {
    std::vector<Spot> spots;
    std::vector<Line> parts;
    std::pair<Pair, Pair> closest(Pair xy) const;
};
struct View {
    std::string name;
    bool frontal() const { return name == "front"; }
    int width, height;
    double px, much;
    Params initial;
    std::vector<Sample> spots, folds, rim;
    std::vector<Feature> lines;
    Line outline, out;
    D jaw;
    Camera cam(Params v) const;
    View(const fs::path &home, NSString *key, NSDictionary *item, const Places &places, const MarkFile &marks,
         int n);
    void trace(Line curve, const Line &ears, const skin::Bytes &mask, const Line &marks, NSArray *sure,
               const skin::Bytes &rgb);
};

void correct_front_jaw(const StageContext &ctx, D &p, const Mesh &head, const std::vector<View> &views, const D &x);
void adjust_jaw(D &p, const I &skin, const std::vector<View> &views, const D &x);

struct Rim {
    std::vector<Tri> triangles;
    struct Adjacent {
        Edge edge;
        int a, b;
    };
    std::vector<Adjacent> sides;
    Rim(const Basis &basis, bool frontal);

    void match_view(const StageContext &ctx, View &view, const Camera &cam, const D &p, const Mesh &mesh,
                    double reach) const;
};
} // namespace solve
