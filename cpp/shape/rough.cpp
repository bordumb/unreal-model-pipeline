// Estimate initial cameras and head coefficients from photo marks.
#include "rough.hpp"
#include "read_trust.hpp"

namespace reader {
Pair calibrated(const MarkFile &marks, double angle) {
    int side = angle > 0 ? -1 : 1;
    D turns{0, 45, 60, 75, 90}, read{0};
    for (int i = 1; i < 5; i++) {
        auto &bytes = marks.files.at("read_" + to_string(side * int(turns[i])) + ".npy");
        require(bytes.size() >= 26, "invalid yaw calibration");
        size_t head = 10 + bytes[8] + 256 * bytes[9];
        require(bytes.size() == head + 16, "invalid yaw calibration size");
        double a;
        memcpy(&a, bytes.data() + head, 8);
        require(isfinite(a), "bad detector calibration");
        read.push_back(max(read.back(), abs(a) + 1e-6 * i));
    }
    auto angle_at = [&](double q) {
        if (q <= 0)
            return 0.;
        for (int i = 1; i < 5; i++)
            if (q <= read[i])
                return turns[i - 1] +
                       (q - read[i - 1]) * (turns[i] - turns[i - 1]) / (read[i] - read[i - 1]);
        return 90.;
    };
    return {side * angle_at(abs(angle)),
            max(1.5, .75 * (angle_at(abs(angle) + 1) - angle_at(abs(angle) - 1)))};
}

Camera Guess::camera(const Params &v) const {
    double far = exp(v[5]), px = exp(v[6]);
    Camera cam{im.im.cols, im.im.rows,
               far * px,   {(im.im.cols - 1) * .5, (im.im.rows - 1) * .5},
               {},         match::axes(v[0] * deg, v[1] * deg, v[2] * deg)};
    cam.at = pivot - row(cam, 2) * far - row(cam, 0) * ((v[3] - cam.mid[0]) / px) -
             row(cam, 1) * ((v[4] - cam.mid[1]) / px);
    return cam;
}

Guess::Guess(Photo &im, const MarkFile &marks, const D &mean, const D &ways) : im(im) {
    auto cal = calibrated(marks, im.yaw);
    yaw = cal[0];
    sure = cal[1];
    int turn = 0;
    for (int a : {45, 60, 75, 90, -45, -60, -75, -90})
        if (abs(yaw - a) < abs(yaw - turn))
            turn = a;
    auto ids = marks.read<int>("ids", turn, 3);
    auto weights = marks.read<double>("share", turn, 3);
    spread = marks.read<double>("spread", turn, 1);
    if (!ways.empty())
        move.resize(size_t(modes) * 106 * 3);
    auto axes = match::axes(yaw * deg, 0, 0);
    P got{}, center{};
    Curve flat;
    for (int i = 0; i < 106; i++) {
        if ((i >= 43 && i < 52) || i >= 97)
            spread[i] = hypot(spread[i], .6);
        auto blend = [&](const double *p) {
            V r{};
            for (int j = 3 * i; j < 3 * i + 3; j++) {
                require(ids[j] >= 0 && ids[j] < int(mean.size() / 3), "invalid marker index");
                r = r + vertex(p, ids[j]) * weights[j];
            }
            return r;
        };
        base[i] = blend(mean.data());
        for (int j = 0; !ways.empty() && j < modes; j++) {
            auto v = blend(ways.data() + size_t(j) * mean.size());
            std::copy(v.begin(), v.end(), move.begin() + 3 * (106 * j + i));
        }
        V z = base[i] - pivot;
        auto xy = [&](int k) {
            V v = vertex(axes.data(), k);
            return std::fma(z[2], v[2], std::fma(z[1], v[1], z[0] * v[0]));
        };
        flat.emplace_back(xy(0), xy(1));
        got += im.marks[i];
        center += flat[i];
    }
    got.x /= 106;
    got.y /= 106;
    center.x /= 106;
    center.y /= 106;
    D a, b;
    for (int i = 0; i < 106; i++) {
        auto x = im.marks[i] - got, y = flat[i] - center;
        a.push_back(x.x * x.x);
        a.push_back(x.y * x.y);
        b.push_back(y.x * y.x);
        b.push_back(y.y * y.y);
    }
    scale = sqrt(grouped(a.data(), a.size()) / grouped(b.data(), b.size()));
    require(isfinite(scale) && scale > 0, "invalid rough camera");
    auto origin = got - center * scale;
    im.q = {yaw, 0, 0, origin.x, origin.y, log(130.), log(scale)};
}

// A held-out view has seven camera parameters and no shape coefficients.
static D fit(vector<Photo> &views, const D &mean, const D &ways) {
    const int active = ways.empty() ? 0 : modes;
    auto lens = [active](const D &x, int view) {
        Params q;
        copy_n(x.begin() + active + 7 * view, 7, q.begin());
        return q;
    };
    MarkFile marks("models/heads/marks_106.npz");
    vector<Guess> guess;
    guess.reserve(views.size());
    D x(active), scales(active, 1);
    for (auto &v : views) {
        guess.emplace_back(v, marks, mean, ways);
        x.insert(x.end(), v.q.begin(), v.q.end());
        scales.insert(scales.end(), {1, 1, 1, 3, 3, .05, .02});
    }
    auto residual = [&](const D &input) {
        D r(input.begin(), input.begin() + active);
        for (int i = 0; i < int(guess.size()); i++) {
            auto &g = guess[i];
            auto q = lens(input, i);
            auto c = g.camera(q);
            const int count = 106;
            std::array<double, 3 * count> part{}, xyz;
            if (!g.move.empty())
                cblas_dgemv(CblasRowMajor, CblasTrans, modes, 3 * count, 1, g.move.data(), 3 * count,
                            input.data(), 1, 0, part.data(), 1);
            for (int j = 0; j < count; j++)
                for (int k = 0; k < 3; k++)
                    part[3 * j + k] = (g.base[j][k] + part[3 * j + k]) - c.at[k];
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, 3, 3, 1, part.data(), 3,
                        c.axes.data(), 3, 0, xyz.data(), 3);
            for (int j = 0; j < count; j++) {
                for (int k = 0; k < 2; k++) {
                    double value = c.mid[k] + (c.zoom * xyz[j * 3 + k]) / xyz[j * 3 + 2];
                    double measurement = k ? g.im.marks[j].y : g.im.marks[j].x;
                    r.push_back((value - measurement) / (std::max(.1, g.spread[j]) * g.scale));
                }
            }
            r.insert(r.end(), {(q[0] - g.yaw) / g.sure, q[1] / 6, q[2] / 6, (q[5] - log(130.)) / .25});
        }
        return r;
    };
    refine_cameras(x, scales, residual);
    for (int i = 0; i < int(views.size()); i++) {
        views[i].q = lens(x, i);
        views[i].camera = guess[i].camera(views[i].q);
    }
    return x;
}

D rough(const StageContext &ctx, vector<Photo> &views, const Basis &basis) {
    auto t = Clock::now();
    auto p = basis.whole(fit(views, basis.mesh.mean, basis.ways), {});
    match::note(ctx, "read.rough", t);
    return p;
}

void holdout(const StageContext &ctx, vector<Photo> &views) {
    auto mesh = match::heads("models/heads", false);
    auto head = match::read_head(ctx.home / "shape/worn.npy", mesh.mean.size());
    auto t = Clock::now();
    fit(views, head, {});
    match::note(ctx, "read.rough", t);
}
} // namespace reader
