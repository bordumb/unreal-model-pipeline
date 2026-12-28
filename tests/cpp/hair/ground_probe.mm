// Compare every measured scalp, mask and bun against the independent Python control.
#include "hair/ground.hpp"
#include <iostream>
using namespace hair;
static std::string folder;
template <class T> void save(std::string name, const T *ptr, size_t n) {
    std::ofstream out(folder + "/" + name, std::ios::binary);
    out.write(reinterpret_cast<const char *>(ptr), sizeof(T) * n);
    out.close();
    require(bool(out), "ground probe write failed");
}
template <class T> void save(std::string name, const std::vector<T> &data) {
    save(name, data.data(), data.size());
}
void save(std::string name, const cv::Mat &m) { save(name, m.data, m.total() * m.elemSize()); }
int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc == 3, "usage: ground_tests OUTPUT DEVICE");
        folder = argv[1];
        require(std::filesystem::create_directory(folder), "output must be a fresh folder");
        auto library = std::filesystem::canonical(argv[0]).parent_path() / "kernels.metallib";
        StageContext ctx{"hana_7ymjw7", "characters/hana_7ymjw7", std::stoi(argv[2]), library.string(),
                         [](const std::string &name, const Timing &t) {
                             std::cout << name << " " << t.elapsed_ns * 1.e-9 << std::endl;
                         }};
        auto start = Clock::now();
        Ground g(ctx, LL_PHOTO_HAIRLINE);
        event(ctx, "ground", start);
        save("p", g.p);
        save("n", g.n);
        save("edge", g.edge);
        save("cover", g.cover);
        save("tone", g.tone.data(), 3);
        save("area", &g.area, 1);
        save("coat", g.coat);
        double first = g.chance.unit();
        save("rng", &first, 1);
        for (size_t i = 0; i < g.views.size(); i++) {
            auto &v = g.views[i];
            std::string a = v.name + "_";
            save(a + "p", g.held[i].first);
            save(a + "n", g.held[i].second);
            save(a + "far", v.far);
            save(a + "cover", v.cover);
            save(a + "area", v.area);
            save(a + "grain", v.grain);
            save(a + "empty", v.empty);
            save(a + "clear", v.clear);
            save(a + "near", &v.near, 1);
            save(a + "hair", v.hair);
        }
        if (g.knot) {
            auto &k = *g.knot;
            save("knot_mid", k.mid.data(), 3);
            save("knot_axis", k.axis.data(), 3);
            save("knot_high", &k.high, 1);
            save("knot_wide", &k.wide, 1);
            save("knot_shown", k.shown);
            save("knot_near", k.near);
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
