// Fit the projected ear to local image gradients.
#include "ear_registration.hpp"
#ifdef LL_READ_PRECISE
#include "reader_torch.hpp"
#endif

namespace reader {
Mat blur_plane(const Mat &t, double sigma) {
    int width = 2 * (int(3 * sigma) + 1) + 1;
    Mat a;
    cv::GaussianBlur(t, a, {width, width}, sigma, sigma, cv::BORDER_REPLICATE);
    return a;
}

Mat slopes(const Mat &t) {
    Mat result = Mat::zeros(t.size(), CV_32FC2);
    int w = t.cols, h = t.rows;
    const float *p = t.ptr<float>();
    for (int y = 0, i = 0; y < h; y++)
        for (int x = 0; x < w; x++, i++) {
            auto &q = result.at<cv::Vec2f>(i);
            if (x && x + 1 < w)
                q[0] = .5f * (p[i + 1] - p[i - 1]);
            if (y && y + 1 < h)
                q[1] = .5f * (p[i + w] - p[i - w]);
        }
    return result;
}

Mat edges(const Mat &t, double width) {
    Mat a = blur_plane(t, width);
    cv::log(a + .01f, a);
    return slopes(a);
}

Fields::Fields(const Mat &im) {
    Mat r;
    cv::extractChannel(im, bright, 1);
    cv::extractChannel(im, r, 2);
    red = Mat(im.size(), CV_32F);
    for (size_t i = 0; i < im.total(); i++)
        red.ptr<float>()[i] = std::log((r.ptr<float>()[i] + .01f) / (bright.ptr<float>()[i] + .01f));
    bare = wall(im);
    tint = slopes(blur_plane(red, 3));
}

Mat Fields::at(double sigma) {
    if (auto it = cache.find(sigma); it != cache.end())
        return it->second;
    double width = max(1., sigma / 2);
    Mat planes[]{blur_plane(bright, sigma), edges(bright, width), tint, blur_plane(bare, width)};
    Mat out;
    cv::merge(planes, 4, out);
    return cache[sigma] = out;
}

Fit pull(const StageContext &ctx, Fields &fields, const Reach &reach, const Mat &on, const Curve &rim,
         const Curve &near, P corner, Nine lamp) {
    auto t = Clock::now();
    Mat inner, close;
    cv::dilate(on, close, Mat::ones(31, 31, CV_8U));
    cv::erode(on, inner, Mat::ones(3, 3, CV_8U));
    int a = cv::countNonZero(inner), b = int(rim.size()), c = cv::countNonZero(close);
    require(a && b && c, "region has no visible points");
    int w = on.cols, h = on.rows, n = a + b + c;
    Mat drawn(on.size(), CV_32F);
    P mid;
    for (int i = 0; i < w * h; i++) {
        if (inner.data[i])
            mid += P(i % w, i / w) + corner;
        drawn.at<float>(i) = float(reach.features.at<Nine>(i).dot(lamp));
    }
    mid = {float(mid.x / a), float(mid.y / a)};
    F points(5 * n);
    auto spot = [&](int j, P x, float z, P dir = P{}) {
        points[j * 5] = float(x.x + corner.x - mid.x);
        points[j * 5 + 1] = float(x.y + corner.y - mid.y);
        points[j * 5 + 2] = z;
        points[j * 5 + 3] = dir.x;
        points[j * 5 + 4] = dir.y;
    };
    for (int i = 0, j = 0, k = a + b; i < w * h; i++) {
        P x(i % w, i / w);
        if (inner.data[i])
            spot(j++, x, 0);
        if (close.data[i])
            spot(k++, x, float(reach.faces[i] < 0));
    }
    for (int j = 0; j < b; j++)
        spot(a + j, rim[j], 0, near[j]);
    F info{float(a),
           float(b),
           float(c),
           .05f,
           .6f,
           3,
           float(mid.x),
           float(mid.y),
           float(mid.x - corner.x),
           float(mid.y - corner.y),
           7.f / (w - 1),
           7.f / (h - 1)};
    D limits{10, 18, .08f, .12f, .08f, .06f};
    Mat image;
    auto prepare = [&](double s) {
        Mat target = blur_plane(drawn, s);
        double mean = cv::mean(target, inner)[0];
        for (int i = 0, j = 0; i < w * h; i++)
            if (inner.data[i])
                points[5 * (j++) + 2] = float(target.at<float>(i) - mean);
        image = fields.at(s);
    };
    prepare(6);
    vector<std::array<float, 6>> tries;
    F matrices;
    for (int x = -40; x <= 40; x += 8)
        for (int y = -40; y <= 40; y += 8)
            for (float ang : {-.14f, -.07f, 0.f, .07f, .14f})
                for (float sx : {-.15f, 0.f, .15f})
                    for (float sy : {-.1f, 0.f, .1f}) {
                        std::array<float, 6> v{float(x), float(y), ang, sx, sy, 0};
                        for (int i = 0; i < 6; i++)
                            v[i] /= float(limits[i]);
                        tries.push_back(v);
                        double theta = v[2] * limits[2], co = cos(theta), si = sin(theta),
                               u = exp(v[3] * limits[3]), z = exp(v[4] * limits[4]);
                        matrices.insert(matrices.end(),
                                        {float(co * u), float(-si * z), float(v[0] * limits[0] + mid.x),
                                         float(si * u), float(co * z), float(v[1] * limits[1] + mid.y)});
                    }
    int blocks = (n + 63) / 64;
    D costs;
    F sums(size_t(512) * blocks * 5);
    double squares = 0;
    for (int i = 0; i < a; i++)
        squares += points[5 * i + 2] * points[5 * i + 2];
    for (int first = 0; first < int(tries.size()); first += 512) {
        int count = min(512, int(tries.size()) - first);
        Job job{Search,
                count * blocks,
                image.cols,
                image.rows,
                1,
                0,
                ctx.library.c_str(),
                {image.data, points.data(), matrices.data() + 6 * first, info.data()},
                {image.total() * 24, points.size() * 4, size_t(count) * 24, 16},
                sums.data(),
                size_t(count) * blocks * 20};
        Timing tm{};
        match::check(ll_dispatch(ctx.device, &job, &tm));
        ctx.record("read.search", tm);
        for (int i = 0; i < count; i++) {
            double agg[5]{};
            for (int j = 0; j < blocks; j++)
                for (int k = 0; k < 5; k++)
                    agg[k] += sums[(i * blocks + j) * 5 + k];
            double shade = 1 - agg[2] / sqrt(max(0., agg[1] - agg[0] * agg[0] / a) * squares + 1e-12);
            double cost = shade + .6 * (1 - agg[3] / b) + 3 * agg[4] / c;
            for (float v : tries[first + i])
                cost += .005 * v * v;
            costs.push_back(cost);
        }
    }
    I index(costs.size());
    iota(index.begin(), index.end(), 0);
    partial_sort(index.begin(), index.begin() + 12, index.end(),
                 [&](int i, int j) { return costs[i] < costs[j]; });
#ifdef LL_READ_PRECISE
    F initial, contour, direction, behind(w * h);
    for (int i = 0; i < 12; i++)
        initial.insert(initial.end(), tries[index[i]].begin(), tries[index[i]].end());
    for (int i = 0; i < w * h; i++)
        behind[i] = float(reach.faces[i] < 0);
    for (int i = 0; i < b; i++) {
        contour.insert(contour.end(),
                       {float(rim[i].x / (w - 1) * 2 - 1), float(rim[i].y / (h - 1) * 2 - 1)});
        direction.insert(direction.end(), {float(near[i].x), float(near[i].y)});
    }
    RegionInput inputs{w,
                       h,
                       image.cols,
                       image.rows,
                       b,
                       float(corner.x),
                       float(corner.y),
                       fields.bright.ptr<float>(),
                       fields.red.ptr<float>(),
                       fields.bare.ptr<float>(),
                       drawn.ptr<float>(),
                       inner.data,
                       close.data,
                       behind.data(),
                       contour.data(),
                       direction.data(),
                       initial.data()};
    Mat move(h, w, CV_32FC2);
    auto fitting = Clock::now();
    auto output = refine_aten(inputs, move.ptr<float>());
    match::note(ctx, "read.aten", fitting);
    match::note(ctx, "read.feature_fit", t);
    return {output.cost, output.shade, move};
#else
    D params(12 * 134), states(12 * 268), result(24);
    for (int j = 0; j < 12; j++)
        copy_n(tries[index[j]].begin(), 6, params.begin() + 134 * j);
    auto optimise = [&](int count, int rounds, int start, double stiff) {
        match::check(ll_fit(image.cols, image.rows, image.ptr<float>(), points.data(), info.data(),
                            limits.data(), count, rounds, start, stiff, params.data(), states.data(),
                            result.data()));
        for (int i = 0; i < count * 134; i++)
            require(isfinite(params[i]), "nonfinite region fit");
    };
    optimise(12, 80, 0, 0);
    prepare(3);
    optimise(12, 80, 80, 0);
    int best = 0;
    for (int i = 1; i < 12; i++)
        if (result[i * 2] < result[best * 2])
            best = i;
    if (best)
        copy_n(params.begin() + best * 134, 134, params.begin());
    fill(states.begin(), states.end(), 0);
    optimise(1, 150, 0, .004);
    prepare(2);
    optimise(1, 150, 150, .003);
    prepare(1.2);
    optimise(1, 150, 300, .002);
    F v(params.begin(), params.end());
    for (int i = 0; i < 6; i++)
        v[i] *= float(limits[i]);
    float co = cos(v[2]), si = sin(v[2]);
    Mat move(h, w, CV_32FC2);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float dx = float(x + corner.x - mid.x), dy = float(y + corner.y - mid.y),
                  u = dx * exp(v[3]) + v[5] * dy, z = dy * exp(v[4]);
            cv::Vec2f offset{};
            float gx = x * info[10], gy = y * info[11];
            for (int j = int(gy) - 1; j <= int(gy) + 2; j++)
                for (int k = int(gx) - 1; k <= int(gx) + 2; k++) {
                    int l = 6 + 8 * clamp(j, 0, 7) + clamp(k, 0, 7);
                    offset += cv::Vec2f(v[l], v[l + 64]) * (cubic(gx - k) * cubic(gy - j));
                }
            move.at<cv::Vec2f>(y, x) =
                cv::Vec2f(co * u - si * z + float(mid.x) + v[0], si * u + co * z + float(mid.y) + v[1]) +
                offset;
        }
    match::note(ctx, "read.feature_fit", t);
    return {result[0], result[1], move};
#endif
}
} // namespace reader
