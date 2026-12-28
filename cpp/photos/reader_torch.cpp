// Refine 12 candidate affines and a bicubic warp with FP32 ATen and Adam.
#include "reader_torch.hpp"
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIndexing.h>
#include <ATen/core/grad_mode.h>
#include <cmath>
#include <mutex>

namespace reader {
namespace {
using at::Tensor;
using namespace at::indexing;

Tensor plane(const float *p, int h, int w) {
    return at::from_blob(const_cast<float *>(p), {1, 1, h, w}, at::kFloat);
}
Tensor mask(const unsigned char *p, int h, int w) {
    return at::from_blob(const_cast<unsigned char *>(p), {h, w}, at::kByte).to(at::kBool);
}
Tensor blur(const Tensor &x, double s) {
    int r = int(3 * s) + 1;
    auto k = (-at::arange(-r, r + 1, at::kFloat).square() / 2 / s / s).exp();
    k /= k.sum();
    auto row = at::conv2d(at::replication_pad2d(x, {r, r, 0, 0}), k.view({1, 1, 1, -1}));
    return at::conv2d(at::replication_pad2d(row, {0, 0, r, r}), k.view({1, 1, -1, 1}));
}
Tensor slopes(const Tensor &x) {
    auto out = at::zeros({1, 2, x.size(2), x.size(3)}, x.options());
    out.select(1, 0).slice(2, 1, -1).copy_((x.select(1, 0).slice(2, 2) - x.select(1, 0).slice(2, 0, -2)) /
                                           2);
    out.select(1, 1).slice(1, 1, -1).copy_((x.select(1, 0).slice(1, 2) - x.select(1, 0).slice(1, 0, -2)) /
                                           2);
    return out;
}
struct Adam {
    Tensor x, first, second;
    double rate;
    int step = 0;
    Adam(Tensor in, double lr)
        : x(in.detach().clone().set_requires_grad(true)), first(at::zeros_like(x)),
          second(at::zeros_like(x)), rate(lr) {}
    void advance() {
        at::NoGradGuard guard;
        auto g = x.grad();
        ++step;
        first.lerp_(g, 1. - .9);
        second.mul_(.999).addcmul_(g, g, 1. - .999);
        auto denom = (second.sqrt() / std::sqrt(1. - std::pow(.999, step))).add_(1e-8);
        x.addcdiv_(first, denom, -rate / (1. - std::pow(.9, step)));
        x.mutable_grad() = Tensor();
    }
};
struct Layers {
    Tensor image, target, gradient, tint, plain;
};
struct Region {
    Tensor green, red, wall, drawn, inner, close, behind, mid, base, line, dir, limits, tint;
    int cols, rows, w, h;
    Tensor shade_ids, wall_ids;
    explicit Region(const RegionInput &in) {
        cols = in.cols;
        rows = in.rows;
        w = in.width;
        h = in.height;
        green = plane(in.bright, rows, cols);
        red = plane(in.red, rows, cols);
        wall = plane(in.wall, rows, cols);
        drawn = plane(in.target, h, w);
        inner = mask(in.inner, h, w);
        close = mask(in.close, h, w);
        shade_ids = at::nonzero(inner.flatten()).view({-1});
        wall_ids = at::nonzero(close.flatten()).view({-1});
        behind = plane(in.behind, h, w).view({h, w}).index({close});
        auto grid = at::meshgrid({at::arange(h, at::kFloat), at::arange(w, at::kFloat)}, "ij");
        auto here = at::stack({grid[1], grid[0]}, -1) + at::tensor({in.x, in.y}, at::kFloat);
        mid = here.index({inner}).mean(0);
        base = here - mid;
        line = plane(in.rim, in.lines, 2);
        dir = plane(in.direction, in.lines, 2).view({in.lines, 2});
        limits = at::tensor({10.f, 18.f, .08f, .12f, .08f, .06f}, at::kFloat);
        tint = slopes(blur(red, 3.));
    }
    Layers render(double scale) const {
        double size = std::max(1., scale / 2);
        auto b = blur(drawn, scale).view({h, w}).index({inner});
        return {blur(green, scale), b - b.mean(), slopes((blur(green, size) + .01).log()), tint,
                blur(wall, size)};
    }
    Tensor placed(const Tensor &a) const {
        auto t = a * limits;
        auto c = t.select(1, 2).cos().view({-1, 1, 1});
        auto s = t.select(1, 2).sin().view({-1, 1, 1});
        auto x = base.select(2, 0).unsqueeze(0);
        auto y = base.select(2, 1).unsqueeze(0);
        auto u = x * t.select(1, 3).exp().view({-1, 1, 1}) + t.select(1, 5).view({-1, 1, 1}) * y;
        auto v = y * t.select(1, 4).exp().view({-1, 1, 1});
        return at::stack({c * u - s * v, s * u + c * v}, -1) + mid + t.slice(1, 0, 2).view({-1, 1, 1, 2});
    }
    Tensor unit(const Tensor &q) const {
        return at::stack({2 * q.select(-1, 0) / (cols - 1) - 1, 2 * q.select(-1, 1) / (rows - 1) - 1}, -1);
    }
    static Tensor sample(const Tensor &im, const Tensor &coords) {
        return at::grid_sampler_2d(im, coords, 0, 0, true);
    }
    std::pair<Tensor, Tensor> unlike(const Tensor &q, const Layers &v) const {
        auto expand = [&](const Tensor &a) { return a.expand({q.size(0), -1, -1, -1}); };
        // Sampling is pointwise. Gather before grid_sample and retain the
        // original raster order so gradient reductions on the dense affine
        // and bicubic parameters keep their original FP32 order.
        auto pick = [&](const Tensor &field, const Tensor &ids) {
            auto region = q.flatten(1, 2).index_select(1, ids).unsqueeze(1);
            return sample(expand(field), unit(region)).view({q.size(0), -1});
        };
        auto y = pick(v.image, shade_ids);
        y = y - y.mean(1, true);
        auto shade =
            1 - at::matmul(y, v.target) / (y.square().sum(1) * v.target.square().sum() + 1e-12).sqrt();
        auto xy = sample(q.permute({0, 3, 1, 2}), expand(line)).select(2, 0).permute({0, 2, 1});
        auto across = [&](const Tensor &g) {
            return (sample(expand(g), unit(xy).unsqueeze(1)).select(2, 0).permute({0, 2, 1}) * dir).sum(-1);
        };
        auto step = across(v.gradient) + 2 * across(v.tint).abs();
        auto there = pick(v.plain, wall_ids);
        return {shade + .6 * (1 - (step / (step.abs() + .05)).mean(1)) + 3 * (there - behind).abs().mean(1),
                shade};
    }
};
Tensor bend(const Tensor &g) {
    return (g.slice(-1, 2) - 2 * g.slice(-1, 1, -1) + g.slice(-1, 0, -2)).square().mean();
}
} // namespace
static RegionFit optimize_region(const RegionInput &in, float *move) {
    static std::once_flag init;
    std::call_once(init, [] { at::set_num_threads(2); });
    at::init_num_threads();
    Region model(in);
    Adam candidates(plane(in.candidates, 12, 6).view({12, 6}), .05);
    Tensor loss;
    for (double scale : {6., 3.}) {
        auto layers = model.render(scale);
        for (int i = 0; i < 80; i++) {
            loss = model.unlike(model.placed(candidates.x), layers).first +
                   .03 * candidates.x.square().mean(1);
            loss.sum().backward();
            candidates.advance();
        }
    }
    int winner = loss.argmin().item<int>();
    Adam a(candidates.x.select(0, winner).unsqueeze(0), .01);
    Adam warp(at::zeros({1, 2, 8, 8}, at::kFloat), .15);
    auto bent = [&] {
        auto grid = at::upsample_bicubic2d(warp.x, {in.height, in.width}, true);
        return model.placed(a.x) + grid.permute({0, 2, 3, 1});
    };
    Tensor shade;
    for (auto [scale, stiff] : {std::pair{3., .004}, std::pair{2., .003}, std::pair{1.2, .002}}) {
        auto layers = model.render(scale);
        for (int i = 0; i < 150; i++) {
            std::tie(loss, shade) = model.unlike(bent(), layers);
            auto transposed = warp.x.transpose(2, 3);
            auto penalty = bend(warp.x) + bend(transposed);
            auto objective =
                loss[0] + stiff * penalty + .0003 * warp.x.square().mean() + .03 * a.x.square().mean();
            objective.backward();
            a.advance();
            warp.advance();
        }
    }
    at::NoGradGuard guard;
    auto output = bent().contiguous();
    TORCH_CHECK(output.isfinite().all().item<bool>(), "non-finite local deformation");
    std::memcpy(move, output.data_ptr<float>(), output.nbytes());
    return {loss.item<double>(), shade.item<double>()};
}
} // namespace reader

// Only plain pointers cross the module boundary. The exported name carries the ABI revision.
extern "C" const char *ll_fit_identity_v1() { return LL_READER_ABI; }
extern "C" void ll_fit_region_v1(const reader::RegionInput *input, float *move, reader::RegionFit *result) {
    *result = reader::optimize_region(*input, move);
}
