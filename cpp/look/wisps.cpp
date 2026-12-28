// Reserve translucent skin edits for samples unprotected by every visible brow.
#include "wisps.hpp"
#include <opencv2/imgproc.hpp>
namespace feedback::wisps {
using cv::Mat;
namespace {
using std::fma;
#define WISP_DATA
#include "wisps.inc"
#undef WISP_DATA
double smooth(double x, double low, double high) {
    double t = std::clamp((x - low) / (high - low), 0., 1.);
    return t * t * (3. - 2. * t);
}
double gate(double w) {
    return std::clamp((w - 1e-6) / (1e-4 - 1e-6), 0., 1.);
}
double sixth(double x) {
    double a = x * x * x;
    return a * a;
}
void dimensions(const Mat &m, cv::Size size, int type) {
    require(m.size() == size && m.type() == type && m.isContinuous() && !m.empty() && m.total() <= INT_MAX,
            "invalid hairline extent");
}
double scalar(const Mat &a, int i) {
    return a.type() == CV_64F ? a.ptr<double>()[i] : double(a.ptr<float>()[i]);
}
Mat read(Engine &engine, const Samples &s, const Mat &a, const Mat &b = {}, const Mat &c = {}) {
    auto t = Clock::now();
    bool error = b.empty();
    auto &xy = s.xy;
    dimensions(xy, xy.size(), CV_32FC2);
    dimensions(s.sees, xy.size(), s.sees.type() == CV_64F ? CV_64F : CV_32F);
    dimensions(a, a.size(), error ? CV_32FC3 : CV_32F);
    if (!error) {
        dimensions(b, a.size(), CV_32F);
        dimensions(c, a.size(), CV_32F);
    }
    int n = int(xy.total()), w = a.cols, h = a.rows;
    Mat out(xy.size(), CV_32FC3);
    Timing cost{};
    if (!engine.ctx.device) {
        each(n, [&](int i) {
            auto p = xy.ptr<cv::Vec2f>()[i];
            int x = int(std::floor(std::clamp(p[0], -1e6f, 1e6f))),
                y = int(std::floor(std::clamp(p[1], -1e6f, 1e6f)));
            float dx = p[0] - x, dy = p[1] - y;
            auto &v = out.ptr<cv::Vec3f>()[i];
            if (error)
                for (int k = 0; k < 3; k++)
                    v[k] = wisp_linear(a.ptr<float>() + k, w, h, 3, x, y, dx, dy);
            else
                v = {wisp_cubic(a.ptr<float>(), w, h, x, y, dx, dy),
                     wisp_linear(b.ptr<float>(), w, h, 1, x, y, dx, dy),
                     wisp_linear(c.ptr<float>(), w, h, 1, x, y, dx, dy)};
        });
    } else {
#ifdef LL_METAL
        Engine::Batch batch(engine);
        auto send = [&](const Mat &m) {
            size_t bytes = m.total() * m.elemSize();
            auto buf = batch.buffer(bytes, true);
            memcpy(buf.contents, m.data, bytes);
            batch.timing.upload_bytes += bytes;
            return buf;
        };
        int dims[] = {w, h, error, 0};
        auto first = send(a), result = batch.buffer(size_t(n) * 12, true);
        batch.bind(dims, 4, 5);
        batch.run(@"fb_wisps", n,
                  {send(xy), first, error ? first : send(b), error ? first : send(c), result});
        cost = batch.finish(size_t(n) * 12);
        memcpy(out.data, result.contents, size_t(n) * 12);
#else
        throw std::runtime_error("Metal unavailable");
#endif
    }
    record(engine.ctx, error ? "coat.wisp_feedback" : "coat.wisp_project", t, cost);
    return out;
}
} // namespace

cv::Mat footprint(const StageContext &ctx, const Mat &paint, double near) {
    auto begin = Clock::now();
    require(std::isfinite(near) && near > 0, "invalid scalp projection scale");
    Mat a, density, soft;
    paint.convertTo(a, CV_32F);
    dimensions(a, paint.size(), CV_32F);
    cv::GaussianBlur(a, density, {}, std::max(.6, .12 * near));
    cv::GaussianBlur(a, soft, {}, .7);
    each(int(a.total()), [&](int i) {
        auto &v = a.ptr<float>()[i];
        auto step = [](float x, float low, float high) {
            float t = std::clamp((x - low) / (high - low), 0.f, 1.f);
            return t * t * (3.f - 2.f * t);
        };
        float mix = step(density.ptr<float>()[i], .45f, .12f) * step(v, .8f, .4f);
        v = v > 0 ? v + mix * (soft.ptr<float>()[i] - v) : 0;
    });
    record(ctx, "coat.wisp_filter", begin);
    return a;
}

cv::Mat ear_distance(const Mat &inside, double near) {
    dimensions(inside, inside.size(), CV_8U);
    require(std::isfinite(near) && near > 0 && cv::countNonZero(inside) > 0, "invalid UV ear patch");
    Mat filled = inside.clone(), distance;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(inside, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> hull;
    for (const auto &loop : contours) {
        cv::convexHull(loop, hull);
        cv::fillConvexPoly(filled, hull, cv::Scalar(1));
    }
    cv::distanceTransform(filled == 0, distance, cv::DIST_L2, 5);
    each(int(distance.total()), [&](int i) {
        auto &d = distance.ptr<float>()[i];
        d = float(smooth(d / near, 0, .24));
    });
    return distance;
}

Flat flat(Engine &engine, const std::vector<Camera> &views, const std::vector<Samples> &samples,
          const Mat &scalp) {
    require(!views.empty() && views.size() <= 2 && !samples.empty(), "invalid wisp projections");
    auto size = samples.front().xy.size();
    if (!scalp.empty())
        dimensions(scalp, size, scalp.type() == CV_64F ? CV_64F : CV_32F);
    Flat result{Mat::zeros(size, CV_64F), Mat::zeros(size, CV_64F)};
    auto *hides = result.hides.ptr<double>(), *guard = result.reserved.ptr<double>();
    int n = int(result.hides.total());
    D known(n, 1e-9);
    for (auto &s : samples) {
        dimensions(s.xy, size, CV_32FC2);
        auto &v = views.at(s.camera);
        auto packed = read(engine, s, v.paint, v.room, v.reserved);
        auto start = Clock::now();
        each(n, [&](int i) {
            const auto &a = packed.ptr<cv::Vec3f>()[i];
            double sees = scalar(s.sees, i);
            double w = sixth(sees * (s.mirrored ? .4 : 1.) * a[1]);
            hides[i] += w * a[0];
            known[i] += w;
            guard[i] = std::max(guard[i], a[2] * smooth(sees, 0., .2));
        });
        record(engine.ctx, "coat.wisp_visibility", start);
    }
    auto start = Clock::now();
    each(n, [&](int i) {
        double seen = gate(known[i]), zone = scalp.empty() ? 0 : scalar(scalp, i);
        hides[i] = std::clamp(hides[i] / known[i], 0., 1.) * seen + zone * (1. - seen);
    });
    record(engine.ctx, "coat.flat", start);
    return result;
}

Correction score(Engine &engine, const std::vector<Camera> &views, double previous) {
    auto start = Clock::now();
    require(!views.empty() && previous >= 0, "invalid feedback request");
    Correction out{{}, 0., false};
    int votes = 0;
    for (auto &v : views) {
        auto d = v.paint.size();
        dimensions(v.paint, d, CV_32F);
        for (const Mat *m : {&v.photo, &v.render})
            dimensions(*m, d, CV_64FC3);
        auto &error = out.errors.emplace_back(d, CV_32FC3);
        const auto *src = v.photo.ptr<double>(), *dst = v.render.ptr<double>();
        each(int(d.area()), [&](int i) {
            for (int j = 3 * i; j < 3 * i + 3; j++)
                error.ptr<float>()[j] = float(std::log((src[j] + .004) / (dst[j] + .004)));
        });
        // Evaluate the stopping criterion in double precision, before float map sampling.
        double sum = 0;
        int count = 0;
        for (int i = 0; i < int(v.paint.total()); i++) {
            float alpha = v.paint.ptr<float>()[i];
            if (alpha > .16f && alpha < .75f)
                for (int j = 3 * i; j < 3 * i + 3; j++) {
                    sum += std::abs(std::log((src[j] + .004) / (dst[j] + .004)));
                    count++;
                }
        }
        require(std::isfinite(sum) && cv::checkRange(error), "invalid wisp light");
        if (count) {
            out.score += sum / count;
            votes++;
        }
    }
    out.updated = votes && (out.score /= votes) < .9 * previous;
    record(engine.ctx, out.updated ? "coat.wisp_score" : "coat.balance_stop", start);
    return out;
}

void balance(Engine &engine, const std::vector<Samples> &samples, const Flat &flat, const Correction &change,
             Mat &paint) {
    auto size = paint.size();
    dimensions(paint, size, CV_64FC3);
    for (auto *field : {&flat.hides, &flat.reserved})
        dimensions(*field, size, CV_64F);
    if (!change.updated)
        return;
    int n = int(paint.total());
    D weight(n);
    Mat total = Mat::zeros(size, CV_64FC3);
    for (auto &s : samples) {
        dimensions(s.xy, size, CV_32FC2);
        auto rgb = read(engine, s, change.errors.at(s.camera));
        auto start = Clock::now();
        each(n, [&](int i) {
            double w = sixth(scalar(s.sees, i) * (s.mirrored ? .4 : 1.));
            weight[i] += w;
            for (int j = 3 * i; j < 3 * i + 3; j++)
                total.ptr<double>()[j] += w * rgb.ptr<float>()[j];
        });
        record(engine.ctx, "coat.wisp_merge", start);
    }
    auto start = Clock::now();
    double limit = std::log(1.8);
    each(n, [&](int i) {
        double a = flat.hides.ptr<double>()[i], guard = flat.reserved.ptr<double>()[i];
        double share = smooth(a, .02, .16) * smooth(a, .94, .75) * gate(weight[i]);
        for (int c = 3 * i; c < 3 * i + 3; c++) {
            double delta = (1. - guard) * total.ptr<double>()[c] / std::max(weight[i], 1e-6);
            double value = paint.ptr<double>()[c] * std::exp(share * std::clamp(delta, -limit, limit));
            paint.ptr<double>()[c] = std::clamp(value, .002, 1.);
        }
    });
    record(engine.ctx, "coat.balance", start);
}
} // namespace feedback::wisps
