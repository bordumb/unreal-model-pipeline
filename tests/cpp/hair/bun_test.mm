// Verify that the twist stays fitted, tucks both ends and preserves strand materials.
#include "hair/bun.hpp"
#include <iostream>
using namespace hair;
namespace {
void test(Knot knot) {
    Bundle outer(26, 1024), core(20, 128), fly(12, 32);
    for (Bundle *b : {&outer, &core, &fly})
        for (int i = 0; i < b->count(); i++) {
            b->tint[i] = {.2, .3, .4 + .0001 * i};
            b->width[i] = .009 + .000001 * i;
        }
    for (size_t i = 0; i < outer.p.size(); i++) {
        double angle = 2 * hair::pi * i / outer.p.size();
        V r{0, knot.wide * std::cos(angle), knot.high * std::sin(angle)};
        outer.p[i] = knot.mid + r * knot.swollen(r);
    }
    auto original = Bundles{outer, core, fly};
    refine_bun(outer, core, fly, knot);
    int layer = 0;
    for (Bundle *b : {&outer, &core, &fly}) {
        const auto &a = original[layer++];
        require(b->p.size() == a.p.size() && b->steps == a.steps && b->tint == a.tint && b->width == a.width,
                "changed strand budget or material");
        for (int i = 0; i < b->count(); i++) {
            const auto *path = b->p.data() + i * b->steps;
            require(knot.deep(path[0]) < .8 && knot.deep(path[b->steps - 1]) < .85, "untucked ends");
            double deepest = 0;
            for (int j = 1; j < b->steps; j++) {
                double radius = knot.deep(path[j]);
                require(radius > 0 && radius < 1.15, "point outside the fitted knot");
                deepest = std::max(deepest, radius);
                require(length(path[j] - path[j - 1]) > 1e-6, "collapsed segment");
            }
            require(deepest > (b == &core ? .65 : .8), "missing wrap");
        }
    }
    refine_bun(original[0], original[1], original[2], knot);
    require(outer.p == original[0].p && core.p == original[1].p && fly.p == original[2].p,
            "nondeterministic twist");
}
} // namespace

int main() try {
    @autoreleasepool {
        for (int steps : {12, 20, 34}) {
            Points line;
            for (int j = 0; j < steps; ++j)
                line.push_back({double(j), 0, 0});
            require(supported_tip(line, [](V p) { return p[0] > 4.25 && p[0] < 5; }) == 4.25,
                    "missed a wall crossing between successive knots");
            require(supported_tip(line, [](V) { return false; }) == steps - 1, "shortened supported fibres");
            require(supported_tip(line, [](V) { return true; }) < 0, "accepted unsupported root");
        }
        Knot k{{.5, -7, 130}, unit({0, -1, .4}), 3., 3.6};
        test(k);
        k.plane = {{0, 1, 0}, {0, 0, -1}};
        for (int i = 0; i < 72; i++)
            k.swell.push_back(1 + .25 * std::cos(i * hair::pi / 36));
        test(k);
    }
    std::cout << "Twist geometry and attributes OK\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
