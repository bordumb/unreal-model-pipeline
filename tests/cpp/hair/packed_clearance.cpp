// Standalone packed strand clearance regressions. Define LIKENESS_REAL_PACK to also check the native writer.
#include "hair/packed_clearance.hpp"
#include <iostream>
#ifdef LIKENESS_REAL_PACK
extern "C" int ll_strands(int, int, int, int, const double *, const double *, const double *, const double *,
                          float *, float *, float *, float *, uint32_t *);
#endif

using namespace hair::packed;
using U = std::uint32_t;
using Faces = std::vector<Triangle>;
struct Packed {
    std::vector<float> xyz;
    std::vector<U> indices, starts{0};
    void add(std::initializer_list<double> heights) {
        for (double z : heights) {
            U j = xyz.size() / 3;
            for (auto p : {Point{.32, .25, z}, Point{.215, .305, z}, Point{.215, .195, z}})
                xyz.insert(xyz.end(), {float(p.x * .01), float(p.z * .01), float(p.y * .01)});
            if (j == starts.back() * 3)
                continue;
            for (U k = 0; k < 3; ++k) {
                U a = j - 3 + k, b = j - 3 + (k + 1) % 3;
                indices.insert(indices.end(), {b, a + 3, a, b + 3, a + 3, b});
            }
        }
        starts.push_back(xyz.size() / 9);
    }
    Report inspect(const Faces &faces) const { return Verifier(faces).inspect(xyz, indices, starts); }
};
void expect(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void invalid(F test) {
    try {
        test();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid data accepted");
}

int main() {
    Triangle wall{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, scalp = wall;
    scalp.surface = Surface::Scalp;
    Packed root;
    root.add({-1, 1, 2});
    auto result = root.inspect({wall});
    expect(result.rejected == 1 && result.flags[0] == (Tube | Center), "default obstacle root");
    bool failed = false;
    try {
        Verifier(Faces{wall}).verify(root.xyz, root.indices, root.starts);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    expect(failed, "verify must reject crossing");
    Verifier(Faces{scalp}).verify(root.xyz, root.indices, root.starts);
    expect(root.inspect({scalp}).flags[0] == RootExit, "explicit outward root");
    expect(!root.inspect({scalp, wall}).ok(), "coincident obstacle");
    auto reversed = scalp;
    reversed.way = -1;
    expect(!root.inspect({reversed}).ok(), "inward root");
    std::swap(reversed.a, reversed.b);
    expect(root.inspect({reversed}).ok(), "reversed orientation");
    Packed paths;
    paths.add({-2, -1, 1});
    paths.add({1, 2, 3});
    paths.add({-1, 0, 1});
    paths.add({1, -1, -2});
    auto flags = paths.inspect({scalp});
    expect(flags.rejected == 3 && flags.flags[1] == 0 && flags.flags[0] & Tube && flags.flags[2] & Center &&
               flags.flags[3] & Center,
           "late exit, tangent, reentry");
    Packed thin;
    thin.add({0, .4, 1});
    Triangle blade{{.30, .20, .5}, {.31, .20, .5}, {.30, .30, .5}};
    expect(thin.inspect({blade}).flags[0] == Tube, "sidewall only");
    Triangle tiny{{.24, .24, .5}, {.26, .24, .5}, {.25, .26, .5}};
    expect(thin.inspect({tiny}).flags[0] == Center, "center only");
    Triangle side{{double(thin.xyz[3]) * 100, .18, 0},
                  {double(thin.xyz[3]) * 100, .33, 0},
                  {double(thin.xyz[3]) * 100, .2, 2}};
    expect(thin.inspect({side}).flags[0] == Tube, "coplanar sidewall");
    for (auto p : {&side.a, &side.b, &side.c})
        p->x -= .00001;
    expect(thin.inspect({side}).ok(), "parallel disjoint");
    Point a{-1, -1, -1}, b{4, -1, -1}, c{-1, 4, -1}, d{-1, -1, 4};
    expect(thin.inspect({{a, c, b}, {a, b, d}, {a, d, c}, {b, c, d}}).flags[0] == Inside,
           "closed containment");
    invalid([&] { root.inspect({}); });
    for (Triangle t :
         Faces{{a, a, a}, {{NAN, 0, 0}, c, d}, {a, b, c, Surface::Scalp, 0}, {a, b, c, Surface(15), 1}})
        invalid([&] { root.inspect({t}); });
    auto malformed = [&](auto mutate) {
        auto p = paths;
        mutate(p);
        invalid([&] { p.inspect({wall}); });
    };
    malformed([](auto &p) { p.starts = {}; });
    malformed([](auto &p) { p.xyz = {}; });
    malformed([](auto &p) { p.xyz[1] = NAN; });
    malformed([](auto &p) { p.xyz[3] = INFINITY; });
    malformed([](auto &p) { p.xyz[3] = 1.e30f; });
    malformed([](auto &p) { p.starts[1] = UINT32_MAX; });
    malformed([](auto &p) { p.starts[1]++; });
    malformed([](auto &p) { p.indices.back() = UINT32_MAX; });
    malformed([](auto &p) { std::swap(p.indices[1], p.indices[2]); });
    malformed([](auto &p) { p.indices.pop_back(); });
    malformed([](auto &p) { std::fill_n(p.xyz.begin(), 9, 1.f); });
#ifdef LIKENESS_REAL_PACK
    double p[]{10, 20, 30, 10, 20, 31, 10, 20, 32}, width = .1, shade[]{1, 1, 1}, random = .4;
    float normal[27], uv[18], colour[36];
    expect(!ll_strands(1, 3, 0, 0, p, &width, shade, &random, root.xyz.data(), normal, uv, colour,
                       root.indices.data()),
           "native pack");
    expect(root.inspect({{{9, 19, 30.5}, {12, 19, 30.5}, {9, 22, 30.5}}}).flags[0] == (Tube | Center),
           "native XYZ cm to XZY m, winding");
#endif
    std::cout << "packed clearance passed\n";
}
