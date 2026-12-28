// Save the completed per-view photo measurements.
#include "page.hpp"

namespace reader {
void publish(const StageContext &ctx, const vector<Photo> &views, NSData *previous) {
    auto t = Clock::now();
    auto values = [NSMutableDictionary dictionary];
    for (auto &photo : views)
        values[@(photo.name.c_str())] = photo.result();
    if (previous) {
        auto old = dict([NSJSONSerialization JSONObjectWithData:previous options:0 error:nullptr]);
        for (NSString *name in old) {
            auto prior = dict(old[name]);
            if (!prior[@"places"])
                continue;
            auto places = dict(prior[@"places"]);
            for (NSString *tag in places) {
                auto one = dict(places[tag]);
                if (![one[@"by"] isEqual:@"hand"])
                    continue;
                if ([values[name][@"sha1"] isEqual:prior[@"sha1"]]) {
                    NSMutableDictionary *result = values[name][@"places"];
                    result[tag] = one;
                } else {
                    printf("  corrected by hand on a photo that is gone, please look again: %s: %s\n",
                           name.UTF8String, tag.UTF8String);
                }
            }
        }
    }
    auto page = [NSJSONSerialization dataWithJSONObject:values options:NSJSONWritingSortedKeys error:nullptr];
    require(page, "cannot encode measurements");
    require(!fs::is_symlink(ctx.home) && !fs::is_symlink(ctx.home / "measured"),
            "symlinked measurement directory");
    fs::create_directories(ctx.home / "measured");
    auto folder = ctx.home / (".read-" + string([NSUUID UUID].UUIDString.UTF8String));
    require(fs::create_directory(folder), "unable to create measurement staging directory");
    vector<fs::path> staged;
    int installed = 0;
    try {
        for (auto &v : views) {
            auto file = v.name + "_areas.png";
            require(cv::imwrite((folder / file).string(), v.areas), "cannot save measurement mask");
            staged.push_back(fs::path("measured") / file);
            auto bytes = skin::read_data(ctx.home / v.file);
            require(bytes.length <= INT_MAX && photo_hash(bytes) == v.digest,
                    "photo changed during measurement");
        }
        require([page writeToFile:@((folder / "measured.json").c_str()) atomically:YES],
                "cannot save measurements");
        staged.emplace_back("measured.json");
        auto current = [NSData dataWithContentsOfFile:@((ctx.home / "measured.json").c_str())];
        require((!current && !previous) || [previous isEqualToData:current],
                "manual measurements changed during read");
        for (auto &file : staged) {
            auto target = ctx.home / file;
            require(!fs::is_symlink(target) && (!fs::exists(target) || fs::is_regular_file(target)),
                    "invalid measurement target");
            if (fs::exists(target))
                fs::create_hard_link(target, folder / (file.filename().string() + ".old"));
        }
        for (auto &file : staged) {
            fs::rename(folder / file.filename(), ctx.home / file);
            ++installed;
        }
    } catch (...) {
        while (installed) {
            auto file = staged[--installed], backup = folder / (file.filename().string() + ".old");
            if (fs::exists(backup))
                fs::rename(backup, ctx.home / file);
            else
                fs::remove(ctx.home / file);
        }
        fs::remove_all(folder);
        throw;
    }
    fs::remove_all(folder);
    match::note(ctx, "read.publish", t);
    size_t n = 0;
    for (auto &view : views)
        for (NSString *key in view.places) {
            NSDictionary *one = view.places[key];
            n += [one[@"at"] count];
            if ([one[@"by"] isEqual:@"program"]) {
                bool sure = false;
                for (NSNumber *s in one[@"sure"])
                    sure |= s.doubleValue > 0;
                if (!sure)
                    printf("  UNSURE, look yourself: %s: %s\n", view.name.c_str(), key.UTF8String);
            }
        }
    printf("%s: %zu places in front, side\n", ctx.id.c_str(), n);
}
} // namespace reader
