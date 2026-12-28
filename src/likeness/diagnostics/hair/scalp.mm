#include "light/crop.hpp"
#include <cstdio>

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            require(argc == 5, "scalp CHARACTER CORRECTED_SCALP_ATLAS BASE_FACE_ATLAS NEW_OUTPUT");
            skin::Path out(argv[4]);
            require(!std::filesystem::exists(out), "use a fresh output folder");
            StageContext ctx{std::filesystem::path(argv[1]).filename().string(),
                             argv[1],
                             0,
                             "",
                             [](const std::string &, const Timing &) {},
                             {},
                             {},
                             {},
                             {}};
            auto mesh = match::heads("models/heads", true);
            skin::Layout layout(ctx, mesh, skin::Head, skin::Size, nullptr);
            skin::Stand stand(skin::json(ctx.home / "shape/stands.json"));
            auto source = skin::image(argv[2], skin::Size, skin::Size);
            auto target = skin::image(argv[3], skin::Size, skin::Size);
            require(std::filesystem::create_directories(out), "cannot create scalp report folder");
            auto count =
                skin::retain_cropped_skin(ctx, mesh, layout, stand, source, target, out / "scalp-mask.png");
            skin::save(out / "skin.png", skin::Size, skin::Size, target.data());
            std::printf("Cropped scalp and rear ear coverage: %d fitted atlas samples\n", count);
            return 0;
        } catch (const std::exception &error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 2;
        }
    }
}
