// Exercise analytical contact, finite-radius repair and one-primitive handoff before publishing.
#include "hair/clearance.hpp"
#include "hair/packed_clearance.hpp"
#include <iostream>
using namespace hair;
namespace {
template <class F> void rejected(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected an obstacle to reject the geometry");
}
Solid plane(bool scalp = false) {
    const Solid::Triangle triangle{{-3, -3, 0}, {3, -3, 0}, {0, 3, 0}, 1, false, scalp};
    return Solid({&triangle, 1});
}
void contacts() {
    auto skin = plane(), scalp = plane(true);
    Points through{{0, 0, -.01}, {0, 0, .02}}, inward{{0, 0, .01}, {0, 0, -.02}};
    Points outside{{-1, 0, .002}, {1, 0, .002}}, touching{{-1, 0, 0}, {1, 0, 0}};
    require(skin.first(through) == 0 && scalp.first(through) == 2, "unlabelled outward root");
    require(scalp.first(inward) == 0, "inward exit");
    require(skin.first(outside) == 2 && skin.first(touching) == 0, "parallel or coplanar segment");
    require(skin.envelope(outside, .01) && !skin.envelope(outside, .001), "width ignored");
    require(!scalp.envelope(through, .01) && scalp.envelope(through, .05), "buried second ring");
    Clearance multi;
    multi.solids = {scalp, skin};
    std::vector<Bundles> poses(2);
    Bundle rest(2, 1);
    rest.p = through;
    rest.width[0] = .01;
    rejected([&] { multi.verify({rest}, poses); });
}
Checks obstacles(double z) {
    packed::Triangle t{{-5, -5, z}, {5, -5, z}, {0, 5, z}};
    return {std::make_shared<packed::Verifier>(std::span(&t, 1))};
}
void writer(const Path &folder) {
    StageContext ctx{"hair_safety", folder, 0, "", [](auto &, auto &) {}};
    NSArray *zero = @[ @0, @0, @0 ];
    Stand stand(@{
        @"scale" : @1,
        @"start" : zero,
        @"end" : zero,
        @"turn" : @[ @[ @1, @0, @0 ], @[ @0, @1, @0 ], @[ @0, @0, @1 ] ]
    });
    auto path = folder / "Hair.glb";
    auto group = [](int n, int steps) {
        Bundle b(steps, n);
        for (int i = 0; i < n; ++i) {
            b.width[i] = .01;
            b.tint[i] = {.1, .2, .3};
            for (int j = 0; j < steps; j++)
                b.p[i * steps + j] = {.1 * (i % 3), .1 * (i % 5), .1 * j + .1};
        }
        return b;
    };
    auto sample = group(1, 5);
    rejected([&] { write(ctx, path, {sample}, stand, true, {}); });
    auto both = obstacles(-1);
    both.push_back(obstacles(.31).front());
    rejected([&] { write(ctx, path, {sample}, stand, true, both); });
    require(!std::filesystem::exists(path), "published invalid hair");
    // Exactly 1,500,000 triangles, then a partial second slice with mixed lengths.
    Bundles b{group(12501, 21), group(3, 4)};
    auto triangles = write(ctx, path, b, stand, true, obstacles(-1));
    require(triangles == 1500174, "lost a partial strand batch");
    auto legacy = folder / "old";
    std::filesystem::create_directory(legacy);
    write(ctx, legacy / "Hair.glb", b, stand);
    std::ifstream x(path, std::ios::binary), y(legacy / "Hair.glb", std::ios::binary);
    for (std::array<char, 65536> one, two; x.good();) {
        x.read(one.data(), one.size());
        y.read(two.data(), two.size());
        require(x.gcount() == y.gcount() && std::equal(one.begin(), one.begin() + x.gcount(), two.begin()),
                "altered strand payload");
    }
    require(x.eof() && y.eof(), "incomplete strand comparison");
}
} // namespace
int main() {
    @autoreleasepool {
        char pattern[] = "safety-XXXXXX";
        if (!mkdtemp(pattern))
            return 2;
        try {
            contacts();
            writer(pattern);
            std::filesystem::remove_all(pattern);
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            std::filesystem::remove_all(pattern);
            return 1;
        }
    }
}
