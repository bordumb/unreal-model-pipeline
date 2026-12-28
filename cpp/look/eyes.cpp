// Fit eye adjustments from queued or recorded studio frames.
#include "finish.hpp"
#include <numbers>

namespace feedback {
struct Spots {
    I iris, white, rays;
    struct Circle {
        double x, y, r;
    };
    explicit Spots(const View &v) {
        auto places = object(v.page[@"places"]);
        auto w = v.w, h = v.h;
        B mask(w * h);
        for (int k = 0; k < w * h; k++)
            mask[k] = v.area[k] == 3;
        mask = skin::erode(mask, w, h, 1);
        constexpr double radians = std::numbers::pi / 180.;
        std::array<Circle, 2> circles{};
        int n = 0;
        for (NSString *name in @[ @"iris_l", @"iris_r" ]) {
            auto item = object(places[name]);
            auto point = list(list(item[@"at"], 1)[0], 2);
            double x = number(point[0]), y = number(point[1]), r = number(item[@"r"]);
            require(x >= 0 && x < w && y >= 0 && y < h && r > 0 && r < std::max(w, h),
                    "invalid iris measurement");
            circles[n++] = {x, y, r};
            for (int k = 0; k < 33; k++)
                for (int angle = 35; angle <= 145; angle += 5) {
                    double turn = angle * radians;
                    rays.push_back(int(std::nearbyint(float(x + r * (k * .025 * std::cos(turn))) * 32.f)));
                    rays.push_back(int(std::nearbyint(float(y + r * (k * .025 * std::sin(turn))) * 32.f)));
                }
        }
        for (int k = 0; k < w * h; k++)
            if (mask[k]) {
                bool a = false, b = false;
                for (auto [x, y, r] : circles) {
                    double dx = k % w - x, dy = k / w - y, far = std::hypot(dx, dy) / r;
                    double turn = std::atan2(dy, dx) / radians;
                    a |= far > .45 && far < .8 && turn > 20 && turn < 160;
                    b |= far > 1.25 && far < 2.2 && dy > -.2 * r;
                }
                if (a)
                    iris.push_back(k);
                if (b)
                    white.push_back(k);
            }
    }
};
static void adjust(Studio &studio, const Options &options) {
    const auto &ctx = studio.engine.ctx;
    auto &capture = studio.capture;
    auto begin = Clock::now();
    auto &engine = studio.engine;
    int front = 0;
    while (studio.views.at(front).name != "front")
        ++front;
    auto &v = studio.views[front];
    Spots spots(v);
    record(ctx, "eyes.regions", begin);
    capture.report[@"iris_samples"] = @(spots.iris.size());
    capture.report[@"white_samples"] = @(spots.white.size());
    if (std::min(spots.iris.size(), spots.white.size()) < 40) {
        std::fprintf(stderr, "%s: the front photo shows too little of the eyes\n", ctx.id.c_str());
        throw StageRejected{};
    }
    NSString *iris = @"Iris Color Multiply", *white = @"Sclera Color Multiply", *dilation = @"Pupil Dilation";
    auto defaults =
        @{iris : @[ @1, @1, @1 ],
          white : @[ @1, @1, @1 ],
          dilation : @1,
          @"Iris Global Saturation" : @1};
    NSMutableDictionary *now = [(studio.eyes ?: defaults) mutableCopy];
    // Match look/eyes.py on both new and resumed fits. Only the studio lights reflect.
    now[@"Fake Reflection Intensity"] = @0.0;
    now[@"Cornea Roughness"] = @0.28;
    vec(now[iris]);
    vec(now[white]);
    number(now[dilation]);
    double target = engine.pupil(v.photo, v.w, v.h, spots.rays);
    V iris_goal = engine.region(v.photo, spots.iris), white_goal = engine.region(v.photo, spots.white);
    auto shoot = [&](const I &views, int scale) {
        save(studio.look / "eyes.json", now);
        studio.eyes = [now copy];
        return studio.shoot(views, scale);
    };
    for (int turn = 1; turn <= options.rounds; turn++)
        @autoreleasepool {
            auto frames = shoot({front}, 1);
            auto &im = frames.at(0);
            auto update = [&](NSString *key, const V &goal, const I &indices) {
                auto ours = engine.region(im, indices);
                V ratio, values = vec(now[key]);
                for (int j = 0; j < 3; j++) {
                    ratio[j] = goal[j] / std::max(ours[j], 1.e-3);
                    double x = values[j] * std::clamp(ratio[j], .3, 3.);
                    values[j] = std::nearbyint(std::clamp(x, .02, 8.) * 1.e4) / 1.e4;
                }
                now[key] = array(values);
                return ratio;
            };
            auto ir = update(iris, iris_goal, spots.iris), wh = update(white, white_goal, spots.white);
            double measured = engine.pupil(im, v.w, v.h, spots.rays);
            double wide = number(now[dilation]) * std::clamp(target / std::max(measured, .05), .8, 1.25);
            now[dilation] = @(std::nearbyint(std::clamp(wide, .6, 1.6) * 1000) / 1000.);
            [capture.updates addObject:@{
                @"round" : @(turn),
                @"iris_ratio" : array(ir),
                @"sclera_ratio" : array(wh),
                @"target_pupil" : @(target),
                @"measured_pupil" : @(measured),
                @"eyes" : [now copy]
            }];
            std::printf("%s round %d: photo to picture, red green blue: iris %.2f %.2f %.2f; sclera %.2f "
                        "%.2f %.2f; pupil %.2f and %.2f of the iris\n",
                        ctx.id.c_str(), turn, ir[0], ir[1], ir[2], wh[0], wh[1], wh[2], target, measured);
            std::fflush(stdout);
        }
    shoot(studio.all, options.times);
}
} // namespace feedback

void stage_eyes_replay(const StageContext &ctx) {
    @autoreleasepool {
        feedback::Replay replay(ctx, true);
        replay.execute(true, [&] {
            feedback::Studio studio(ctx, replay.look, replay);
            feedback::adjust(studio, replay.options);
        });
    }
}

#ifdef LL_EDITOR_CAPTURE
void stage_eyes_live(const StageContext &ctx) { feedback::capture_live(ctx, "eyes", feedback::adjust); }
#endif
