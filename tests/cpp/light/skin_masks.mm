// Check the exact post-matte area labels on the production skin projection path.
#include "light/layout.hpp"
#include <fstream>
#include <iostream>

// OpenCV 5.1 remap on float images casts the coordinate before each
// horizontal interpolation, then interpolates the two float rows. Keep
// this compatibility calculation entirely outside the native CLI.
static int float_visibility(int count, int w, int h, const double *xy, const double *far, const float *depth,
                            const float *, double bias, unsigned char *out) {
    skin::each(count, [&](int i) {
        double x = xy[i * 2], y = xy[i * 2 + 1];
        out[i] = 0;
        if (!(x >= 1 && y >= 1 && x <= w - 2 && y <= h - 2))
            return;
        int u = int(float(x)), v = int(float(y));
        float dx = float(x) - u, dy = float(y) - v;
        auto row = [&](int index) {
            auto a = depth + index * w + u;
            return std::fma(dx, a[1] - a[0], a[0]);
        };
        float top = row(v), bottom = row(v + 1);
        float z = std::fma(dy, bottom - top, top);
        out[i] = far[i] < z + float(bias);
    });
    return 0;
}

int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc == 3, "usage: skin_masks DEVICE REFERENCE");
        auto library = std::filesystem::canonical(argv[0]).parent_path() / "kernels.metallib";
        StageContext ctx{"hana_7ymjw7", "characters/hana_7ymjw7", std::stoi(argv[1]), library.string(),
                         [](const std::string &, const Timing &) {}};
        auto cameras = skin::json(ctx.home / "shape/cameras.json");
        auto page = skin::photos(ctx.home);
        require(cameras[@"front"], "expected front camera");
        for (NSString *key in cameras) {
            auto result = skin::photograph(ctx, page[key], match::camera(cameras[key]));
            auto file = skin::Path(argv[2]) / ("clean_" + std::string(key.UTF8String) + ".bin");
            std::ifstream input(file, std::ios::binary);
            skin::Bytes expected(result.clean.size());
            require(input.read((char *)expected.data(), expected.size()) && input.peek() == EOF,
                    "missing or wrong-size skin reference");
            require(result.clean == expected, "cleaned area labels differ");
            std::cout << key.UTF8String << " matched " << expected.size() << " labels\n";
        }
        skin::run(ctx, float_visibility);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 2;
}
