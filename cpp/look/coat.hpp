// Share per-camera material observations and linear UV corrections across coat rounds.
#pragma once
#include "scene.hpp"
#include "light/atlas.hpp"
#if LL_PHOTO_HAIRLINE
#include "wisps.hpp"
#endif

namespace feedback {
void coat(Studio &studio, int rounds, int times);

namespace paint {
using Base = std::array<float, 3>;
using Edges = std::array<std::array<double, 2>, 4>;

struct Matte {
    F photo, speaks;
    double wet;
};

struct Meter {
    B skin, lamp_skin;
    double own;
    Matte goal;
    void set(Engine &, const View &, const B &clean);
    F error(Engine &, View &, const B &frame, const Path &look, std::array<double, 2> &spread) const;
};

struct Map {
    skin::Part part;
    Path file;
    F xy[3], confidence, bald, hides, held, scale;
    B known;
    I other;
    bool first = true;
#if LL_PHOTO_HAIRLINE
    std::vector<wisps::Samples> samples;
    wisps::Flat flat;
    cv::Mat colours;
    void project_wisps(Engine &, const match::Mesh &, const std::vector<wisps::Camera> &, const F &zone);
#endif
    B encode(const StageContext &, const D &bgr, Clock::time_point start) const;
    Map(const StageContext &, const match::Mesh &, int kind, int views, const D &front, skin::MetalAtlas *,
        const Path &);
    void project(const StageContext &, const skin::Scene &, const skin::Photo &, int slot);
    Base finish(const StageContext &, const F &zone);
    void correct(const StageContext &, int slot, const View &, const F &offsets);
    B mend(const StageContext &, int views, Base usual, V tone, Edges &edges);
    void tame(const StageContext &, F &spread, Edges &edges);
};

struct Exposure {
    V tone;
    Base usual;
    std::vector<Meter> meters;
    Exposure(Studio &, const match::Mesh &, Map &head, Map &body);
    NSDictionary *report;
#if LL_PHOTO_HAIRLINE
    std::vector<wisps::Camera> views;
    void balance(Studio &, Map &head, Map &body);
#endif
};

} // namespace paint
} // namespace feedback
