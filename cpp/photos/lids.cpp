// Trace eyelids and folds and locate visible irises.
#include "lids.hpp"

namespace reader {
D smooth_fold(const I &k, const D &value) {
    int n = int(k.size());
    Mat q = Mat::zeros(n, n - 2, CV_64F), r = Mat::zeros(n - 2, n - 2, CV_64F), y(n, 1, CV_64F);
    for (int i = 0; i < n; i++)
        y.at<double>(i) = value[k[i]];
    for (int i = 1; i < n - 1; i++) {
        double a = k[i] - k[i - 1], b = k[i + 1] - k[i];
        q.at<double>(i - 1, i - 1) = 1 / a;
        q.at<double>(i, i - 1) = -1 / a - 1 / b;
        q.at<double>(i + 1, i - 1) = 1 / b;
        r.at<double>(i - 1, i - 1) = (a + b) / 3;
        if (i > 1)
            r.at<double>(i - 1, i - 2) = r.at<double>(i - 2, i - 1) = a / 6;
    }
    Mat second = Mat::zeros(n, 1, CV_64F), inner = second.rowRange(1, n - 1);
    require(cv::solve(r + 60 * q.t() * q, q.t() * y, inner, cv::DECOMP_CHOLESKY), "singular fold spline");
    Mat fitted = y - 60 * q * inner;
    D out(value.size());
    for (int i = 1; i < n; i++)
        for (int x = k[i - 1]; x <= k[i]; x++) {
            double h = k[i] - k[i - 1], a = (k[i] - x) / h, b = 1 - a;
            out[x] =
                a * fitted.at<double>(i - 1) + b * fitted.at<double>(i) +
                h * h / 6 *
                    ((a * a * a - a) * second.at<double>(i - 1) + (b * b * b - b) * second.at<double>(i));
        }
    return out;
}

void fold(Photo &v, const Mat &grey, string side) {
    auto lid = even(v.tracks.at("crv_eyelid_upper_" + side).at, 121);
    if (lid.front().x > lid.back().x)
        reverse(lid.begin(), lid.end());
    double wide = cv::norm(lid.back() - lid.front());
    require(wide > 1, "invalid eyelid width");
    P along = (lid.back() - lid.front()) / wide, up(along.y, -along.x);
    constexpr int n = 77, m = 169;
    constexpr double step = .00625, low = -.14, floor = .045;
    auto height = [](int i) { return low + i * step; };
    Curve raw(m), base(m);
    for (int j = 0; j < m; j++)
        raw[j] = j < 24     ? lid.front() + along * (wide * (j - 24) / 120)
                 : j >= 145 ? lid.back() + along * (wide * (j - 144) / 120)
                            : lid[j - 24];
    auto weights = cv::getGaussianKernel(31, 6);
    for (int j = 0; j < m; j++)
        for (int k = -15; k <= 15; k++)
            base[j] += raw[clamp(j + k, 0, m - 1)] * weights.at<double>(k + 15);
    Mat uv(n, m, CV_32FC2), soft;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++)
            uv.at<cv::Point2f>(i, j) = base[j] + up * (wide * height(i));
    cv::remap(grey, soft, uv, Mat(), cv::INTER_CUBIC);
    cv::GaussianBlur(soft, soft, {}, 3., 2.);
    auto intensity = [&](int i, int j) { return soft.at<float>(clamp(i, 0, n - 1), j); };
    auto skin = [&](int from, int to) {
        D values;
        for (int i = 0; i < n; i++)
            if (height(i) > floor)
                for (int j = max(from, 0); j < min(to, m); j++)
                    values.push_back(intensity(i, j));
        return quantile(std::move(values), .9);
    };
    double minimum = .8 * skin(0, m);
    Curve brow;
    int first = side == "r" ? 43 : 97;
    for (int i = first; i < first + 9; i++)
        brow.push_back(v.marks[i]);
    D line(n * m), cost(n * m), confidence(n * m);
    for (int j = 0; j < m; j++) {
        double ceiling = INFINITY, brightness = max(1.e-12, max(minimum, skin(j - 20, j + 21)));
        // The minimum over all chords equals the lower convex envelope.
        for (auto a : brow)
            for (auto b : brow) {
                double u = (a - base[j]).dot(along), w = (b - base[j]).dot(along);
                if (u < 0 && w > 0)
                    ceiling = min(ceiling, ((a - base[j]).dot(up) - u * (b - a).dot(up) / (w - u)) / wide);
            }
        for (int i = 0; i < n; i++) {
            int k = i * m + j;
            float middle = intensity(i, j), above = 0;
            for (int s = 2; s < 10; s++)
                above = max(above, intensity(i + s, j));
            if (i >= 4 && i < n - 4)
                line[k] = min(intensity(i - 4, j) - middle, intensity(i + 4, j) - middle);
            double edge = i < n - 4 ? max(0.f, intensity(i + 4, j) - middle) : 0;
            double strength = max(0., line[k]) + (line[k] > -.02 ? .35 * edge : 0);
            confidence[k] = height(i) > ceiling ? 0
                                                : strength / (strength + .012) *
                                                      clamp((above / brightness - .72) / .12, 0., 1.);
            cost[k] = (height(i) > ceiling || (height(i) < floor && j >= 24 && j < m - 24))
                          ? 9
                          : 1 - confidence[k] + 1.9 * max(height(i), 0.);
        }
    }
    I way(m);
    check(ll_fold(n, m, cost.data(), way.data()));
    D high(m), sure(m);
    for (int j = 0; j < m; j++) {
        int k = clamp(way[j], 1, n - 2) * m + j;
        double bow = min(2 * (line[k - m] - 2 * line[k] + line[k + m]), -1e-9);
        double part = line[k] > .004 ? clamp((line[k - m] - line[k + m]) / bow, -1., 1.) : 0;
        high[j] = low + (way[j] + part) * step;
        sure[j] = confidence[way[j] * m + j];
    }
    if (side == "l") {
        reverse(high.begin(), high.end());
        reverse(sure.begin(), sure.end());
        reverse(base.begin(), base.end());
    }
    I seen(m), k;
    for (int j = 4; j < m - 26; j++)
        seen[j] = sure[j] > .4 && abs(high[j + 1] - high[j - 1]) < 3.6 * step;
    for (int j = 4; j < m - 26; j++)
        if (seen[j] && accumulate(seen.begin() + max(0, j - 6), seen.begin() + j + 7, 0) >= 9)
            k.push_back(j);
    if (k.size() < 10)
        return;
    auto smooth = smooth_fold(k, high);
    Curve at;
    D trusted;
    for (int j = k.front(); j <= k.back(); j++) {
        auto hi = lower_bound(k.begin(), k.end(), j), lo = upper_bound(k.begin(), k.end(), j) - 1;
        if (*hi - *lo <= 40) {
            at.push_back(base[j] + up * (smooth[j] * wide));
            trusted.push_back(*hi == j ? sure[j] : 0);
        }
    }
    v.places[@(("fold_" + side).c_str())] = place(at, trusted);
}

void irises(const StageContext &ctx, Photo &v) {
    auto &im = v.im;
    int n = int(im.total());
    Mat grey(im.size(), CV_32F);
    for (int i = 0; i < n; i++) {
        auto rgb = im.at<U3>(i);
        grey.at<float>(i) = sqrtf((rgb[0] + rgb[1] + rgb[2]) / 3.f / 255.f);
    }
    double far = cv::norm(v.marks[38] - v.marks[88]);
    cv::GaussianBlur(grey, grey, {}, max(.6, far * .004));
    F open(2 * n);
    double at[4], answer[8];
    for (int i = 0; i < 2; i++) {
        string s = i ? "l" : "r";
        Mat mask = between(im.size(), v.tracks.at("crv_eyelid_upper_" + s).at,
                           v.tracks.at("crv_eyelid_lower_" + s).at, far * .008);
        copy_n(mask.ptr<float>(), n, open.data() + i * n);
        auto q = v.marks[i ? 88 : 38];
        at[i * 2] = q.x;
        at[i * 2 + 1] = q.y;
    }
    auto fit = [&](string kind, double lo, double hi, double reach, double width) {
        Timing timing{};
        check(ll_circles(ctx.device, ctx.library.c_str(), im.cols, im.rows, grey.ptr<float>(), open.data(),
                         at, lo, hi, reach, width, answer, &timing));
        ctx.record("read." + kind, timing);
        for (int i = 0; i < 2; i++) {
            auto r = answer + i * 4;
            at[i * 2] = r[0];
            at[i * 2 + 1] = r[1];
            auto item = place(Curve{P(r[0], r[1])}, double(r[3] > .02));
            item[@"r"] = @(rounded(r[2]));
            v.places[@((kind + (i ? "_l" : "_r")).c_str())] = item;
        }
    };
    fit("iris", .062 * far, .105 * far, .045 * far, .008 * far);
    double r = answer[2];
    fit("pupil", .22 * r, .62 * r, .12 * r, .006 * far);
}

void features(const StageContext &ctx, Photo &v) {
    auto start = Clock::now();
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
    for (auto &[_, stroke] : v.tracks)
        for (auto p : stroke.at) {
            xmin = min(xmin, p.x);
            ymin = min(ymin, p.y);
            xmax = max(xmax, p.x);
            ymax = max(ymax, p.y);
        }
    double lid_limit = max(xmax - xmin, ymax - ymin) / 500;
    Mat gray;
    if (v.front()) {
        cv::cvtColor(v.im, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(gray, CV_32F, 1. / 255);
        cv::sqrt(gray, gray);
    }
    const pair<string, string> keys[] = {{"lip_up", "lip_upper_outer"},    {"lip_low", "lip_lower_outer"},
                                         {"lip_up_in", "lip_upper_inner"}, {"lip_low_in", "lip_lower_inner"},
                                         {"lip_dip", "lip_philtrum"},      {"cheek_fold", "nasolabial"},
                                         {"lid_up", "eyelid_upper"},       {"lid_low", "eyelid_lower"}};
    for (string s : {"l", "r"}) {
        for (auto [key, orig] : keys) {
            auto &line = v.tracks.at("crv_" + orig + "_" + s);
            double limit = key.starts_with("lid") ? lid_limit : v.high / 500;
            v.places[@((key + "_" + s).c_str())] = place(line.at, double(line.off <= limit));
        }
        if (v.front())
            fold(v, gray, s);
    }
    match::note(ctx, "read.lines", start);
    if (v.front())
        irises(ctx, v);
}
} // namespace reader
