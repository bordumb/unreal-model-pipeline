// Cache background images using validated input digests.
#include "wall.hpp"

namespace feedback {
std::string digest(const void *data, size_t length) {
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    require(length <= UINT32_MAX, "feedback image is too large");
    CC_SHA256(data, CC_LONG(length), bytes);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (size_t i = 0; i < sizeof(bytes); i++)
        std::snprintf(hex + 2 * i, 3, "%02x", bytes[i]);
    return hex;
}

void wall_image(Engine &engine, const Path &wall, const B &photo, const B &area, int w, int h) {
    const auto &ctx = engine.ctx;
    auto start = Clock::now();
    auto key = "wall-v1-" + std::to_string(ctx.device) + "-" + std::to_string(w) + "x" + std::to_string(h) +
               "-" + digest(photo.data(), photo.size()) + "-" + digest(area.data(), area.size());
    auto dir = ctx.home / "replay" / "walls";
    require(!std::filesystem::is_symlink(dir), "invalid wall cache directory");
    std::filesystem::create_directories(dir);
    auto png = dir / (key + ".png"), signature = dir / (key + ".sha256");
    require(!std::filesystem::is_symlink(png) && !std::filesystem::is_symlink(signature),
            "invalid wall cache");
    NSData *cached = [NSData dataWithContentsOfFile:@(png.c_str())];
    NSString *checksum = [NSString stringWithContentsOfFile:@(signature.c_str())
                                                   encoding:NSUTF8StringEncoding
                                                      error:nullptr];
    bool hit = cached.length && [checksum isEqualToString:@(digest(cached.bytes, cached.length).c_str())];
    ctx.record_cache(
        "studio.wall.cache",
        {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(), 0, 0, 0},
        int(hit), int(!hit));
    if (!hit) {
        auto pixels = engine.wall(photo, area, w, h);
        start = Clock::now();
        cached = skin::encode_png(w, h, pixels.data());
        checksum = @(digest(cached.bytes, cached.length).c_str());
        require([cached writeToFile:@(png.c_str()) atomically:YES] &&
                    [checksum writeToFile:@(signature.c_str())
                               atomically:YES
                                 encoding:NSUTF8StringEncoding
                                    error:nullptr],
                "cannot save studio wall cache");
    } else
        start = Clock::now();
    require([cached writeToFile:@(wall.c_str()) atomically:YES], "cannot save studio wall");
    record(ctx, "studio.wall.save", start);
}
} // namespace feedback
