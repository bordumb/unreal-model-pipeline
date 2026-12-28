// Reconstruct a pose from recorded editor geometry.
// Offline replay starts from existing body geometry and bones. It never
// exports a rig, sends an editor request or changes any engine asset.
#include "outline.hpp"

namespace pose {
struct Output {
    std::string name;
    Result fitted;
    std::array<F, 4> buffers;
};
// Round the fold where the shoulders meet the nape before fitting a profile.
// A spatial neighbourhood keeps duplicate vertices on the same surface.
static void nape(D &p, V neck, V top) {
    double unit = length(top - neck);
    if (unit < 1e-6)
        return;
    std::vector<V> near;
    I inside;
    D share;
    for (int i = 0; i < int(p.size() / 3); ++i) {
        V q = vertex(p.data(), i);
        auto [x, y, z] = (q - neck) * (1. / unit);
        if (std::abs(z) < 2 && y < 1 && std::abs(x) < 3.5)
            near.push_back(q);
        double w = std::clamp((1 - std::abs(z)) / .65, 0., 1.) * std::clamp(-y / .6, 0., 1.) *
                   std::clamp(2.5 - std::abs(x), 0., 1.);
        if (w > 0) {
            inside.push_back(i);
            share.push_back(w * w * (3 - 2 * w));
        }
    }
    double radius = .375 * unit, limit = unit / 8;
    skin::each(int(inside.size()), [&](int k) {
        int i = inside[k];
        V q = vertex(p.data(), i), sum{};
        double total = 0;
        for (V r : near) {
            V delta = r - q;
            double d = dot(delta, delta) / (radius * radius);
            if (d > 2.5 * 2.5)
                continue;
            double w = std::exp(-.5 * d);
            sum = sum + r * w;
            total += w;
        }
        V shift = sum * (1. / total) - q;
        V result = q + shift * (share[k] * limit / std::max(limit, length(shift)));
        std::copy_n(result.data(), 3, p.data() + 3 * i);
    }, 32);
}

static Output process(const StageContext &ctx, const Rig &rig, NSString *view, NSDictionary *camera,
                      NSDictionary *item) {
    auto t = Clock::now();
    auto c = match::camera(camera);
    require(c.width >= 16 && c.height >= 16, "pose photo too small");
    auto areas = skin::image(skin::input_path(ctx.home, item[@"areas"]), c.width, c.height, 1);
    cv::Mat area(c.height, c.width, CV_8U, areas.data());
    note(ctx, "pose.decode", t);
    Output result;
    result.name = view.UTF8String;
    result.fitted = Trials(rig, ctx, camera, area).fit();
    D p = rig.posed(result.fitted.x);
    if (result.name == "side") {
        auto turns = rig.turns(result.fitted.x);
        auto joint = [&](int i) {
            return back(rig.stand, apply3(turns[i].r, rig.joints[i]) + turns[i].shift);
        };
        nape(p, joint(2), joint(1));
    }
    follow(ctx, p, rig.whole, c, area);
    auto start = Clock::now();
    int offset = 0;
    for (int part = 0; part < 2; part++) {
        const Part &mesh = part ? rig.body : rig.head;
        D world(3 * mesh.n);
        for (int i = 0; i < mesh.n; i++) {
            auto v = rig.stand.there(vertex(p.data(), i + offset));
            std::copy_n(v.data(), 3, world.data() + 3 * i);
        }
        auto normal = match::normals(world, mesh.topology);
        result.buffers[2 * part].assign(world.begin(), world.end());
        result.buffers[2 * part + 1].assign(normal.begin(), normal.end());
        offset += mesh.n;
    }
    note(ctx, "pose.normals", start);
    auto &f = result.fitted;
    std::printf("%s %s: outline below the jaw %.1f px off in the usual stance, now %.1f", ctx.id.c_str(),
                view.UTF8String, f.before, f.after);
    for (int j = 0; j < 14; j++)
        if (std::abs(f.x[j]) >= 1)
            std::printf(", %s %.0f", tags[j], f.x[j]);
    std::puts("");
    note(ctx, "pose.view", t);
    return result;
}
static void publish(const StageContext &ctx, const fs::path &shape, const std::vector<Output> &outputs) {
    auto t = Clock::now();
    auto angles = [NSMutableData data], errors = [NSMutableData data];
    [angles appendBytes:"{" length:1];
    [errors appendBytes:"{" length:1];
    auto add = [](NSMutableData *out, NSString *name, NSDictionary *doc) {
        require([NSJSONSerialization isValidJSONObject:doc], "nonfinite pose estimate");
        NSData *key = [NSJSONSerialization dataWithJSONObject:name
                                                      options:NSJSONWritingFragmentsAllowed
                                                        error:nullptr];
        NSData *value =
            [NSJSONSerialization dataWithJSONObject:doc
                                            options:NSJSONWritingSortedKeys | NSJSONWritingPrettyPrinted
                                              error:nullptr];
        require(key && value, "invalid pose JSON");
        if (out.length > 1)
            [out appendBytes:"," length:1];
        [out appendData:key];
        [out appendBytes:":" length:1];
        [out appendData:value];
    };
    for (auto &output : outputs) {
        NSString *name = @(output.name.c_str());
        auto object = [NSMutableDictionary dictionary];
        auto values = [NSMutableArray array];
        auto &f = output.fitted;
        for (int j = 0; j < 14; j++) {
            object[@(tags[j])] = @(std::nearbyint(f.x[j] * 100) / 100);
            [values addObject:@(f.x[j])];
        }
        add(angles, name, object);
        add(
            errors, name,
            @{@"before" : @(f.before),
              @"after" : @(f.after),
              @"x" : values});
    }
    [angles appendBytes:"}\n" length:2];
    [errors appendBytes:"}\n" length:2];
    const char *trace = std::getenv("LIKENESS_TRACE");
    require(trace, "missing pose trace");
    auto file = fs::path(trace) / "pose_errors.json";
    require([errors writeToFile:@(file.c_str()) atomically:YES], "cannot publish pose diagnostics");
    constexpr std::array<const char *, 4> suffix = {"head", "head_normals", "body", "body_normals"};
    for (const auto &output : outputs)
        for (int i = 0; i < 4; i++) {
            auto &buffer = output.buffers[i];
            auto path = shape / ("posed_" + output.name + "_" + suffix[i] + ".bin");
            NSData *data = [NSData dataWithBytes:buffer.data() length:buffer.size() * sizeof(float)];
            require([data writeToFile:@(path.c_str()) atomically:YES], "cannot save posed geometry");
        }
    require([angles writeToFile:@((shape / "pose.json").c_str()) atomically:YES],
            "cannot publish pose angles");
    note(ctx, "pose.publish", t);
}
static void run(const StageContext &ctx) {
    auto t = Clock::now();
    require(std::getenv("LIKENESS_STEP") && std::string_view(std::getenv("LIKENESS_STEP")) == "pose-replay",
            "offline pose replay only");
    fs::path shape = ctx.home / "shape", models = ctx.home.parent_path().parent_path() / "models/heads";
    NSDictionary *page = skin::photos(ctx.home);
    auto views = [NSMutableArray array];
    NSDictionary *cameras = match::ordered_json(shape / "cameras.json", views);
    require(views.count > 0 && views.count <= 16 && cameras[@"front"], "invalid pose cameras");
    Rig rig(shape, models, skin::json(shape / "bones.json"));
    note(ctx, "pose.rig", t);
    std::vector<Output> results;
    for (NSString *view in views)
        @autoreleasepool {
            std::string name = view.UTF8String;
            require(!name.empty() && name.size() == [view lengthOfBytesUsingEncoding:NSUTF8StringEncoding] &&
                        name.find_first_not_of(
                            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") ==
                            std::string::npos,
                    "invalid pose view name");
            results.push_back(process(ctx, rig, view, dict(cameras[view]), dict(page[view])));
        }
    publish(ctx, shape, results);
}
} // namespace pose
void stage_pose_replay(const StageContext &ctx) { pose::run(ctx); }
