// Measure all photos and publish their annotated pages.
// Replay digest-matched plain and mirrored tracker data without an editor.
#include "shape/rough.hpp"
#include <iostream>
#include "lids.hpp"
#include "ears.hpp"
#include "page.hpp"
#ifdef LL_READ_PRECISE
#include "reader_torch.hpp"
#endif
namespace reader {
photo::Finder detector(const StageContext &ctx) {
    photo::init_ort();
    auto models = getenv("LIKENESS_ANTELOPE");
    require(models || getenv("HOME"), "missing model path");
    return photo::Finder(
        ctx, models ? fs::path(models) : fs::path(getenv("HOME")) / ".insightface/models/antelopev2", false);
}

void run(const StageContext &ctx) {
    auto page = ctx.home / "measured.json";
    require(!fs::is_symlink(page), "symlinked measurement page");
    NSData *previous = fs::exists(page) ? skin::read_data(page) : nil;
    cv::setNumThreads(1);
    vector<Photo> views;
    views.reserve(2);
    views.emplace_back("front");
    views.emplace_back("side");
    auto t = Clock::now();
#ifdef LL_READ_PRECISE
    load_fit(fs::path(ctx.library).parent_path());
    match::note(ctx, "read.aten_load", t);
    t = Clock::now();
#endif
    auto finder = detector(ctx);
    match::note(ctx, "read.model_load", t);
    auto scan = async(launch::async, [&] {
        @autoreleasepool {
            views[0].decode(ctx, finder);
        }
    });
    views[1].decode(ctx, finder);
    scan.get();
    t = Clock::now();
#ifdef LL_READ_PRECISE
    Basis basis("models/heads", true);
#else
    std::cerr
        << "APPROXIMATE photo search build. Use LIKENESS_READ_PRECISION=ON for the precision gate.\n";
    Basis basis("models/heads");
#endif
    match::note(ctx, "read.basis", t);
    auto head = rough(ctx, views, basis);
    for (auto &photo : views) {
        features(ctx, photo);
        areas(ctx, photo);
    }
    vector<future<void>> jobs;
    for (auto &photo : views) {
        for (string name : {"ear_l", "ear_r", "nose"}) {
            if (!photo.front() && name != "nose" && name != (photo.q[0] > 0 ? "ear_l" : "ear_r"))
                continue;
            jobs.push_back(async(launch::async, [&, name] {
                @autoreleasepool {
                    auto value = part(ctx, photo, basis, head, name);
                    @synchronized(photo.places) {
                        photo.places[@(name.c_str())] = value;
                    }
                }
            }));
        }
    }
    for (auto &job : jobs)
        job.get();
    publish(ctx, views, previous);
}
} // namespace reader
void stage_read(const StageContext &ctx) { reader::run(ctx); }

// Run only after fitting. Never publish a third measurement to the reconstruction.
void stage_holdout(const StageContext &ctx) {
    using namespace reader;
    cv::setNumThreads(1);
    auto finder = detector(ctx);
    vector<Photo> views;
    auto &view = views.emplace_back("three_quarter");
    view.file = "reference/three_quarter.jpg";
    view.decode(ctx, finder);
    NSDictionary *training = skin::photos(ctx.home);
    for (NSString *key in training)
        require(![training[key][@"sha1"] isEqualToString:@(view.digest.c_str())],
                "held-out photo already used for fitting");
    holdout(ctx, views);
    auto path = ctx.home / "look/holdout.json";
    fs::create_directories(path.parent_path());
    auto data = [NSJSONSerialization dataWithJSONObject:view.result()[@"camera"]
                                               options:NSJSONWritingSortedKeys error:nil];
    require([data writeToFile:@(path.c_str()) atomically:YES], "cannot write held-out camera");
}
