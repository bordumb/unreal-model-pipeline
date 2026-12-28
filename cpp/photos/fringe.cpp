// Separate hair density from the opacity left on photographed skin.
#include "fringe.hpp"
#include "hair/partings.hpp"
#include "look/feedback.hpp"
#include <opencv2/imgproc.hpp>

namespace photo {

namespace {
using cv::Mat;
using std::clamp;
using std::max;
using std::min;
using std::pow;
#include "fringe.inc"
} // namespace

Split split(const StageContext &ctx, const hair::Photo &v, hair::V tone) {
    // The arrays arrive on the host. Keep the seeded hair population reproducible
    // and skip the 60 MB round trip. The explicit matrix API benchmarks either path.
    StageContext host = ctx;
    host.device = 0;
    Split result = split(host, v.colour, v.bare, v.cover, v.clear, v.near, tone);
    auto start = Clock::now();
    require(v.grain.type() == CV_64FC2 && v.grain.isContinuous() && v.colour.isContinuous(),
            "inconsistent photo grain");
    Mat valid = (v.far < 1e4) & v.clear & v.hair & (v.cover > .88);
    Mat opening(v.cover.size(), CV_32F);
    match::check(ll_partings(v.w, v.h, v.near, v.colour.ptr<double>(), v.bare.ptr<float>(),
                            v.grain.ptr<double>(), valid.data, opening.ptr<float>()));
    opening.convertTo(result.openings, CV_64F);
    for (int i = 0; i < int(v.cover.total()); ++i) {
        float detail = 1.f - opening.ptr<float>()[i];
        if (detail < result.cover.ptr<float>()[i]) {
            result.cover.ptr<float>()[i] = detail;
            float weight = std::min(float(result.strands.ptr<double>()[i]), dense(detail, 1, 1));
            result.strands.ptr<double>()[i] = weight;
            result.paint.ptr<double>()[i] = remaining(detail, weight);
        }
        result.paint.ptr<double>()[i] *= 1 - .8 * hair::step(opening.ptr<float>()[i], .012, .055);
    }
    feedback::record(ctx, "hair.partings", start);
    if (v.name == "front") {
        start = Clock::now();
        // Stabilize the near-opaque front transition. The usual inverse
        // coverage estimate has gain 33 at the strand saturation threshold.
        Mat band;
        v.cover.convertTo(band, CV_32F);
        cv::GaussianBlur(band, band, {}, .42*v.near);
        for (int y = 0; y < v.h; ++y) {
            for (int x = 0; x < v.w; ++x) {
                float local = band.at<float>(y,x), coverage = result.cover.at<float>(y,x);
                if (local >= .995f || coverage <= .78f || !v.clear.at<unsigned char>(y,x) ||
                    v.far.at<double>(y,x) >= 1e4)
                    continue;
                auto bare = v.bare.at<cv::Vec3f>(y,x);
                auto colour = v.colour.at<cv::Vec3d>(y,x);
                if (tone[0]+tone[1]+tone[2] >= .16*(bare[0]+bare[1]+bare[2]))
                    continue;
                double change=0, contrast=0;
                for (int c = 0; c < 3; ++c) {
                    double delta = bare[c] - tone[c];
                    change += (colour[c] - tone[c]) * delta;
                    contrast += delta * delta;
                }
                double skin = std::clamp(change / std::max(1e-4, contrast), 0., 1.-coverage+.012);
                double trust = hair::step(coverage, .78, .966) * hair::step(local, .995, .965) *
                    hair::step(opening.at<float>(y,x), .02, .005);
                double &paint = result.paint.at<double>(y,x);
                paint += .92 * trust * (1 - skin - paint);
            }
        }
        feedback::record(ctx, "hair.boundary", start);
    }
    return result;
}

Split split(const StageContext &ctx, const Mat &colour, const Mat &bare, const Mat &raw, const Mat &clear,
            double near, hair::V tone) {
    auto start = Clock::now();
    auto dims = colour.size();
    require(colour.type() == CV_64FC3 && bare.type() == CV_32FC3 && raw.type() == CV_64F &&
                clear.type() == CV_8U && !colour.empty() && colour.total() <= INT_MAX &&
                dims == bare.size() && dims == raw.size() && dims == clear.size() && near > 0 &&
                std::isfinite(near) && near <= min(dims.width, dims.height) && bare.isContinuous(),
            "invalid fringe source");
    int count = int(colour.total());
    Mat photo, soft, cover, top, bottom;
    colour.convertTo(photo, CV_32FC3);
    raw.convertTo(cover, CV_32F);
    cv::GaussianBlur(photo, soft, {}, .6);
    clear.convertTo(bottom, CV_32F);
    top = cover.mul(bottom);
    cv::GaussianBlur(top, top, {}, .12 * near);
    cv::GaussianBlur(bottom, bottom, {}, .12 * near);
    feedback::record(ctx, "hair.thick", start);
    start = Clock::now();
    Mat strands(dims, CV_32F), paint(dims, CV_32F), restored(dims, CV_32F);
    float hair[3] = {float(tone[0]), float(tone[1]), float(tone[2])};
    Timing cost{};
    if (ctx.device == 0) {
        skin::each(count, [&](int i) {
            float a = 0, b = 0;
            for (int c = 0; c < 3; c++) {
                int j = 3 * i + c;
                float way = hair[c] - bare.ptr<float>()[j];
                a += (photo.ptr<float>()[j] - soft.ptr<float>()[j]) * way;
                b += way * way;
            }
            float detail = detail_cover(cover.ptr<float>()[i], a, b);
            float weight = dense(detail, top.ptr<float>()[i], bottom.ptr<float>()[i]);
            restored.ptr<float>()[i] = detail;
            strands.ptr<float>()[i] = weight;
            paint.ptr<float>()[i] = remaining(detail, weight);
        });
    } else {
#ifdef LL_METAL
        feedback::Engine engine(ctx);
        feedback::Engine::Batch batch(engine);
        auto send = [&](const Mat &m) {
            size_t size = m.total() * m.elemSize();
            auto b = batch.buffer(size, true);
            memcpy(b.contents, m.data, size);
            batch.timing.upload_bytes += size;
            return b;
        };
        size_t size = count * sizeof(float);
        auto detail = batch.buffer(size, true), weight = batch.buffer(size, true),
             residual = batch.buffer(size, true);
        batch.bind(hair, 3, 9);
        batch.run(@"fb_fringe", count,
                  {send(photo), send(soft), send(bare), send(cover), send(top), send(bottom), detail, weight,
                   residual});
        cost = batch.finish(size * 3);
        memcpy(restored.data, detail.contents, size);
        memcpy(strands.data, weight.contents, size);
        memcpy(paint.data, residual.contents, size);
#else
        throw std::runtime_error("fringe Metal unavailable");
#endif
    }
    feedback::record(ctx, "hair.fringe", start, cost);
    start = Clock::now();
    Split result;
    result.cover = std::move(restored);
    strands.convertTo(result.strands, CV_64F);
    paint.convertTo(result.paint, CV_64F);
    feedback::record(ctx, "hair.split.outputs", start);
    return result;
}
} // namespace photo
