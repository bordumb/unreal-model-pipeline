// Exercise paired hair opacity, skin feedback and the protected eye and ear regions.
#include "photos/lower.hpp"
#include "look/wisps.hpp"
#include "photos/fringe.hpp"
#include "photos/guard.hpp"
#include "photos/matte.hpp"
#include <iostream>
using namespace feedback;
namespace {
void lower_test(const StageContext &ctx) {
    require(photo::lower_supported(22, 10) && !photo::lower_supported(21, 10) &&
                photo::lower_supported(88, 20) && !photo::lower_supported(87, 20),
            "taper support must scale with photographed area");
    StageContext cpu = ctx;
    cpu.device = 0;
    cv::Mat signal(257,257,CV_64F), cover(257,257,CV_32F);
    for(int y=0;y<257;++y)
        for(int x=0;x<257;++x) {
            signal.at<double>(y,x) = double(y)/256;
            cover.at<float>(y,x) = float(x)/256;
        }
    auto backing = photo::lower_backing(ctx, signal, cover);
    auto &share = backing.skin;
    auto baseline = photo::lower_backing(cpu, signal, cover);
    require(cv::norm(backing.guard,baseline.guard,cv::NORM_INF)==0 && cv::norm(share,baseline.skin,cv::NORM_INF)==0, "scalp backing differs between devices");
    require(cv::countNonZero(backing.guard.col(0))==0 && cv::countNonZero(backing.guard.row(0))==0 &&
        backing.guard.at<float>(128,192)==1.f, "invalid strand feedback protection");
    require(cv::countNonZero(share.row(0))==0, "no evidence must preserve pigment");
    require(share.at<double>(100,0)<share.at<double>(100,180), "sparse nape lost backing");
    require(share.at<double>(256,0)<.5 && share.at<double>(256,256)<1., "backing erased");
    for(int y=1;y<257;++y)
        for(int x=1;x<257;++x)
            require(share.at<double>(y,x)>=std::max(share.at<double>(y-1,x),share.at<double>(y,x-1)),
                    "backing response reversed");
    cv::Mat field(57, 127, CV_8U, cv::Scalar(0));
    field.colRange(0, 4).setTo(255);
    field.at<uchar>(12, 104) = 240;
    field(cv::Rect(24, 4, 19, 24)).setTo(75);
    field(cv::Rect(48, 4, 19, 24)).setTo(148);
    for (int y = 32; y < field.rows; ++y)
        for (int x = 4; x < 83; ++x)
            field.at<uchar>(y,x) = (7*x + 29*y) % 256;
    for (int r : {2, 5, 12, 20}) {
        auto filtered = photo::lower_filter(ctx, field, r);
        auto reference = photo::lower_filter(cpu, field, r);
        require(cv::norm(filtered, reference, cv::NORM_INF) == 0, "taper device mismatch");
        require(cv::countNonZero(filtered.colRange(0,4)) == 0, "unseen scalp affected");
        require(filtered.at<uchar>(12,104) == 0, "isolated highlight changed hair");
        require(filtered.at<uchar>(14,32) < filtered.at<uchar>(14,56), "reversed scalp transition");
    }
}
void eyes(const StageContext &ctx) {
    constexpr int w = 80, h = 64, n = w * h;
    B area(n, 1);
    D colours(3 * n, .48);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int k = y * w + x;
            if (y < 16)
                area[k] = 2;
            if (y == 20 && x == 40)
                area[k] = 3;
            if (y < 16 || y == 22)
                std::fill_n(colours.data() + 3 * k, 3, .015);
        }
    auto regular = photo::matte(ctx, colours, area, w, h, 8., nil, false);
    auto guarded = photo::matte(ctx, colours, area, w, h, 8., nil, true);
    require(regular.bare == guarded.bare, "eye guard altered bare estimates");
    int cleared = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            auto k = y * w + x;
            double r = std::hypot(x - 40, y - 20);
            if (y < 16 || r > 12)
                require(guarded.cover[k] == regular.cover[k], "dense hair or distant cover was changed");
            if (r <= 7 && y >= 16) {
                require(guarded.cover[k] == 0, "eye label was painted");
                cleared += regular.cover[k] > 0;
            }
        }
    require(cleared > 0, "eye fixture had no false-positive coverage");
    auto points = [NSMutableArray array];
    for (int i = 0; i < 106; i++)
        [points addObject:@[ @(12 + (i % 2) * 6 + 35 * (i >= 87)), @(30 + ((i / 2) % 2) * 6) ]];
    NSDictionary *places = @{@"marks" : @{@"at" : points}};
    auto dist = photo::margins(w, h, places, false, cv::Mat::zeros(h, w, CV_8U));
    require(!dist.empty() && dist.at<float>(33, 14) == 0 && dist.at<float>(33, 49) == 0 &&
                dist.at<float>(33, 32) > 0,
            "lid landmarks not isolated");
}
void layers(Engine &engine) {
    constexpr int w = 96, h = 48, n = w * h;
    cv::Mat photo(h, w, CV_64FC3, cv::Scalar(.17, .15, .12)), bare(h, w, CV_32FC3, cv::Scalar(.52, .41, .33));
    cv::Mat raw(h, w, CV_64F), clear(h, w, CV_8U, cv::Scalar(1));
    for (int k = 0; k < n; k++)
        raw.ptr<double>()[k] = double(k % w) / (w - 1);
    auto layers = photo::split(engine.ctx, photo, bare, raw, clear, 10., {.01, .01, .01});
    int together = 0;
    for (int i = 0; i < n; i++) {
        double a = layers.strands.ptr<double>()[i], b = layers.paint.ptr<double>()[i];
        double opacity = a * a / .97;
        require(a >= 0 && a < .971 && b >= 0 && b <= 1.000001, "invalid strand density or residual paint");
        require(std::abs(opacity + b * (1. - opacity) - layers.cover.ptr<float>()[i]) < 2e-6,
                "two optical layers lost coverage");
        together += a > .1 && b > .1;
    }
    require(together > 0, "split fixture failed to exercise simultaneous layers");
    auto paint = wisps::footprint(engine.ctx, layers.paint, 10.);
    require(paint.at<float>(15, 0) == 0, "filter leaked onto bare skin");
    cv::Mat island = cv::Mat::zeros(h, w, CV_8U);
    island(cv::Rect(12, 12, 10, 22)) = 1;
    island(cv::Rect(21, 20, 14, 4)) = 1;
    island(cv::Rect(70, 15, 5, 15)) = 1;
    auto free = wisps::ear_distance(island, 20.);
    require(free.at<float>(19, 24) == 0 && free.at<float>(19, 72) == 0, "ear fold not protected");
    require(free.at<float>(22, 49) == 1 && free.at<float>(14, 10) > 0 && free.at<float>(14, 10) < 1,
            "UV islands improperly joined or abrupt falloff");
    wisps::Camera camera;
    camera.paint = cv::Mat(h, w, CV_32F, cv::Scalar(.5));
    camera.photo = photo;
    camera.render = cv::Mat(h, w, CV_64FC3, cv::Scalar(.1, .1, .08));
    auto first = wisps::score(engine, {camera}, INFINITY);
    require(first.updated && first.score > 0, "no translucent correction");
    require(!wisps::score(engine, {camera}, first.score).updated, "same score did not stop");
    require(!wisps::score(engine, {camera}, first.score * 1.10).updated, "accepted insufficient improvement");
    require(wisps::score(engine, {camera}, first.score * 1.12).updated, "discarded adequate improvement");
    camera.paint.setTo(.16f);
    require(!wisps::score(engine, {camera}, INFINITY).updated, "no-support case did not stop");
    camera.paint.setTo(.5f);
    camera.room = cv::Mat(h, w, CV_32F, cv::Scalar(1));
    camera.reserved = cv::Mat::zeros(h, w, CV_32F);
    camera.reserved(cv::Rect(10, 10, 9, 9)) = 1;
    wisps::Samples sample{0, false, cv::Mat(1, 2, CV_32FC2), cv::Mat(1, 2, CV_32F, cv::Scalar(1))};
    sample.xy.at<cv::Vec2f>(0, 0) = {14.f, 14.f};
    sample.xy.at<cv::Vec2f>(0, 1) = {26.f, 14.f};
    auto flat = wisps::flat(engine, {camera}, {sample}, {});
    cv::Mat colour(1, 2, CV_64FC3, cv::Scalar(.1, .1, .08));
    auto original = colour.clone();
    wisps::balance(engine, {sample}, flat, first, colour);
    require(cv::norm(colour.col(0), original.col(0)) == 0 && cv::norm(colour.col(1), original.col(1)) > 0,
            "protected surface changed or clear surface missed");
}

} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc == 2, "usage: optical_check device");
        auto path = std::filesystem::canonical(argv[0]).parent_path();
        int spans = 0;
        StageContext ctx{"test",
                         {},
                         std::stoi(argv[1]),
                         (path / "kernels.metallib").string(),
                         [&](const std::string &, const Timing &t) {
                             require(t.elapsed_ns >= 0, "invalid span");
                             ++spans;
                         }};
        Engine engine(ctx);
        eyes(ctx);
        lower_test(ctx);
        layers(engine);
        require(spans > 0, "missing optical telemetry");
        std::cout << "optical checks passed, " << spans << " spans\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
