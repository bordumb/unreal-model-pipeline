#include "light/chin.hpp"
#include "light/atlas.hpp"
#include <cstdio>
#include <cstdlib>
#include <optional>

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4 && argc != 5) {
                std::fprintf(stderr, "Usage: chin CHARACTER SKIN_PNG NEW_OUTPUT_DIR [PATCH.json]\n");
                return 2;
            }
            skin::Path folder(argv[3]);
            require(!std::filesystem::exists(folder), "use a fresh report folder");
            StageContext ctx{std::filesystem::path(argv[1]).filename().string(),
                             argv[1],
                             0,
                             "",
                             [](const std::string &, const Timing &) {},
                             {},
                             {},
                             {},
                             {}};
            skin::MetalAtlas *gpu = nullptr;
#ifdef LL_METAL
            std::optional<skin::MetalAtlas> workspace;
            const char *backend = std::getenv("LIKENESS_BACKEND");
            if (backend && std::string_view(backend) == "metal") {
                ctx.device = 1;
                ctx.library = (skin::Path(argv[0]).parent_path() / "kernels.metallib").string();
                gpu = &workspace.emplace(ctx);
            }
#endif
            std::printf("chin projection: %s\n", gpu ? "metal" : "cpu");
            auto mesh = match::heads("models/heads", true);
            skin::Layout layout(ctx, mesh, skin::Head, skin::Size, gpu);
            skin::Stand stand(skin::json(ctx.home / "shape/stands.json"));
            auto cameras = skin::json(ctx.home / "shape/cameras.json");
            auto page = skin::photos(ctx.home);
            auto cam = match::camera(cameras[@"front"]);
            auto points = stand.person(ctx.home, "front", mesh);
            auto rgb = skin::image(argv[2], skin::Size, skin::Size);
            require(std::filesystem::create_directories(folder), "cannot create report folder");
            skin::repair_chin(ctx, mesh, layout, cam, points, page[@"front"], rgb, folder,
                              argc == 5 ? skin::json(argv[4]) : nil);
            if (argc == 4 && cameras[@"side"]) {
                auto twins = match::mirror(skin::Doubles(points.begin() + mesh.mean.size(), points.end()));
                for (int i : twins)
                    mesh.twins.push_back(i + int(mesh.mean.size() / 3));
                auto side = folder / "profile";
                require(std::filesystem::create_directory(side), "cannot create profile report");
                skin::repair_chin(ctx, mesh, layout, match::camera(cameras[@"side"]),
                                  stand.person(ctx.home, "side", mesh), page[@"side"], rgb, side, nil, true);
            }
            skin::save(folder / "skin.png", skin::Size, skin::Size, rgb.data());
            return 0;
        } catch (const std::exception &error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 2;
        }
    }
}
