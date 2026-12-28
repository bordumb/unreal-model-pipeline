// Check the standalone CPU and GPU kernels against small known answers.
#include "core.h"
#include <cmath>
#include <vector>
#include <iostream>
#include <cstdlib>
static void check(bool ok) {
    if (!ok) {
        std::cerr << "Test failure " << ll_error() << "\n";
        std::exit(1);
    }
}
extern "C" int ll_pose_neck(int n, const double *rig, double *posed, const double *xy,
                            int edges, const double *edge, double px);
extern "C" int ll_sewn_pullover(int, int, const double *, int, const int *, double, int, double *, int *);
static void crew_neck() {
    // Equal height at the throat and two clavicles. Leave the throat open,
    // but keep both shoulder patches even when the clavicles rise 1 cm.
    double p[] = {0, 0, 164, 1, 0, 164, 0, 1, 164,
                  9, 0, 164, 10, 0, 164, 9, 1, 164,
                  -10, 0, 164, -9, 0, 164, -10, 1, 164};
    int f[] = {0, 1, 2, 3, 4, 5, 6, 7, 8}, count = 0;
    double shell[9 * 7];
    check(!ll_sewn_pullover(0, 9, p, 3, f, 160, 9, shell, &count));
    check(count == 6);
    for (int i = 0; i < count; ++i)
        check(std::abs(shell[7 * i]) >= 9 && shell[7 * i + 2] > 164);
}
static void profile_neck() {
    // Two adjacent parts have a step in the fitted displacement. Smooth the
    // interior without moving the outline, changing anatomy or separating seams.
    double rig[] = {-4, 3, 167, -4, 3.2, 167, -4, 3.4, 167, -4, 3.2, 167, -4, 3.3, 172};
    double posed[] = {-4, 3.4, 167, -4, 3.2, 167, -4, 3, 167, -4, 3.2, 167, -4, 3.3, 172};
    double xy[] = {0, 0, 60, 0, 64, 0, 60, 0, 50, 0}, edge[] = {0, 0};
    check(!ll_pose_neck(5, rig, posed, xy, 1, edge, 20));
    check(posed[1] == 3.4 && posed[13] == 3.3 && posed[4] == posed[10]);
    check(posed[7] > 3.1 && posed[7] <= 3.3);
    check(ll_pose_neck(5, rig, posed, xy, 0, edge, 20) != 0);
}
int main(int argc, char **argv) {
    int dev = argc > 1 ? std::atoi(argv[1]) : 0;
    const char *path = argc > 2 ? argv[2] : "";
    profile_neck();
    crew_neck();
    Timing time{};
    double xy[] = {0, 0, 6, 0, 0, 6, 0, 0, 6, 0, 0, 6, 2, 2, 2, 2, 2, 2};
    double z[] = {4, 4, 4, 2, 2, 2, 3, 3, 3};
    int32_t order[] = {0, 1, 2};
    int64_t ids[81];
    double w[243], d[81];
    check(ll_raster(dev, path, 3, 9, 9, 0, xy, z, order, ids, w, d, &time) == 0);
    check(ids[10] == 1 && ids[8] == -1 && std::isinf(d[8]) && d[10] == 2);
    check(std::abs(w[30] - 2. / 3) < 1e-12);
    auto test = [&](int op, int n, int width, int height, int channels, int radius, std::vector<float> a,
                    std::vector<float> b, std::vector<float> c, std::vector<float> e,
                    std::vector<float> expected) {
        std::vector<float> out(expected.size());
        Job job{op,
                n,
                width,
                height,
                channels,
                radius,
                path,
                {a.data(), b.data(), c.data(), e.data()},
                {a.size() * 4, b.size() * 4, c.size() * 4, e.size() * 4},
                out.data(),
                out.size() * 4};
        check(ll_dispatch(dev, &job, &time) == 0);
        for (size_t i = 0; i < out.size(); i++)
            check(std::abs(out[i] - expected[i]) < 1e-5);
        if (dev)
            check(time.gpu_ns > 0 && time.download_bytes == job.output);
        job.output = 1;
        check(ll_dispatch(dev, &job, &time) != 0);
    };
    test(Skinning, 1, 1, 1, 1, 0, {1, 2, 3}, {0}, {1}, {1, 0, 0, 5, 0, 1, 0, 2, 0, 0, 1, 0}, {6, 4, 3});
    test(Shade, 1, 1, 1, 1, 0, {0, 0, 0}, {0, 1, 0}, {1}, {0, 100, 0, 0, -1, 0}, {1});
    test(BlurX, 3, 3, 1, 1, 1, {1, 2, 5}, {.25, .5, .25}, {}, {}, {1.5, 2.5, 3.5});
    test(BlurY, 3, 1, 3, 1, 1, {1, 2, 5}, {.25, .5, .25}, {}, {}, {1.5, 2.5, 3.5});
    for (int rounds : {1, 2, 25})
        test(Flow, 2, 1, 1, 1, rounds, {1, 0, 0, 0, 1, 0}, {1, 0}, {0, 0, 1, 0, 0, 1},
             {0, 0, 0, 0, 0, 0, 0, 0},
             rounds % 2 ? std::vector<float>{0, 1, 0, 1, 0, 0} : std::vector<float>{1, 0, 0, 0, 1, 0});
    test(Gaussian, 4, 2, 2, 1, 1, {1, 2, 3, 4}, {.25, .5, .25}, {}, {}, {2.5, 2.5, 2.5, 2.5});
    // A triangle at z=2 hides the second spot. The first is on its surface.
    test(Lighting, 2, 1, 5, 1, 1, {-2, -2, 2, 2, -2, 2, 0, 2, 2}, {0, 1, 2},
         {0, 0, 2, 0, 0, -1, 0, 0, 3, 0, 0, -1},
         {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 0, .04, 0, 0, -1, 0, 1, 0}, {1, 0});
    // At a head height of 175 cm an overhead orthographic sky sample
    // has depth -75. A perspective light must still reject such a point.
    for (float type : {-1.f, 0.f}) {
        float lit = type < 0 ? 1.f : 0.f;
        test(Lighting, 1, 1, 5, 9, 1, {-2, -2, 175, 2, -2, 175, 0, 2, 175}, {0, 1, 2},
             {0, 0, 175, 0, 0, 1},
             {0, 0, -100, 1, 0, 0, 0, 1, 0, 0, 0, -1, 1, 2, 0, .03, 0, 0, 1, type, 1, 0},
             {lit, 0, 0, lit, 0, 0, 2 * lit, 0, 0});
    }
    test(Ratio, 2, 1, 1, 1, 0, {1, 3}, {3, 1}, {1, .2, 1.5}, {}, {.5, 1.5});
    test(Apply, 1, 1, 1, 1, 0, {.5}, {0}, {1, 1}, {1}, {.5});
    test(Move, 2, 2, 1, 1, 0, {1, 2, 3, 4}, {2, 3}, {}, {}, {11, 16});
    test(Sample, 1, 2, 2, 1, 0, {1, 2, 3, 4}, {.5, .5}, {}, {}, {2.5});
#ifdef __APPLE__
    int64_t col[] = {0, 2, 3};
    int rows[] = {0, 1, 1}, points[] = {0, 1};
    double vals[] = {2, 1, 2};
    float result[4];
    void *f = nullptr;
    check(!ll_factor(2, col, rows, vals, &f));
    check(!ll_solve(f, 2, points, result));
    check(std::abs(result[0] - 2. / 3) < 1e-6 && std::abs(result[1] + 1. / 3) < 1e-6);
    ll_release(f);
#endif
    std::cout << "passed backend " << dev << "\n";
}
