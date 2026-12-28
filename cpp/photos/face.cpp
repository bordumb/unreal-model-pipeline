// Detect faces and estimate landmarks, identity and head rotation.
#include "face.hpp"

namespace photo {
Pose::Pose() {
    auto data = skin::read_data(LL_MEANSHAPE);
    require(data.length == 974, "unrecognised mean shape");
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, CC_LONG(data.length), digest);
    char hex[65];
    for (int i = 0; i < 32; i++)
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    require(std::strcmp(hex, "39ffecf84ba73f0d0d7e49380833ba88713c9fcdec51df4f7ac45a48b8f4cc51") == 0,
            "unrecognised calibration");
    std::array<float, 204> coords;
    std::memcpy(coords.data(), static_cast<const uint8_t *>(data.bytes) + 151, sizeof(coords));
    simd_double4x4 gram{};
    for (int i = 0; i < 68; i++) {
        auto v = simd_make_double4(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2], 1);
        basis[i] = v;
        for (int j = 0; j < 4; j++)
            gram.columns[j] += v * v[j];
    }
    auto inverse = simd_inverse(gram);
    for (auto &v : basis)
        v = simd_mul(inverse, v);
}

Point Pose::angles(const float *pred, Warp crop) const {
    simd_double4 rx{}, ry{};
    // Replay landmark transform rounding before normalising the fitted
    // rows. Small pose differences move points across occlusion boundaries.
    for (int i = 0; i < 68; i++) {
        rx += basis[i] * double(float((pred[3 * i] + 1) * 96 * crop.a + crop.tx));
        ry += basis[i] * double(float((pred[3 * i + 1] + 1) * 96 * crop.a + crop.ty));
    }
    auto a = simd_normalize(rx.xyz), b = simd_normalize(ry.xyz);
    auto sy = std::hypot(a.x, b.x);
    double deg = 180.0 / std::numbers::pi;
    auto yaw = std::atan2(-simd_cross(a, b).x, sy) * deg;
    auto roll = sy < 1e-6 ? 0 : std::atan2(b.x, a.x) * deg;
    require(std::isfinite(yaw) && std::isfinite(roll), "invalid pose");
    return {float(yaw), float(roll)};
}

float Detection::area(float extra) const { return (right - x + extra) * (bottom - y + extra); }

bool Detection::overlaps(const Detection &b) const {
    float w = std::max(0.f, std::min(right, b.right) - std::max(x, b.x) + 1);
    float h = std::max(0.f, std::min(bottom, b.bottom) - std::max(y, b.y) + 1);
    return w * h > .4f * (area(1) + b.area(1) - w * h);
}

Warp Detection::align() const {
    // Least-squares similarity fit to the five ArcFace control points.
    constexpr Point target[] = {{38.2946f, 51.6963f},
                                {73.5318f, 51.5014f},
                                {56.0252f, 71.7366f},
                                {41.5493f, 92.3655f},
                                {70.7299f, 92.2041f}};
    Point src{}, dst{};
    for (int i = 0; i < 5; i++) {
        src = src + kps[i] * .2;
        dst = dst + target[i] * .2;
    }
    double a = 0, b = 0, r = 0;
    for (int i = 0; i < 5; i++) {
        auto p = kps[i] - src, q = target[i] - dst;
        a += p.x * q.x + p.y * q.y;
        b += p.x * q.y - p.y * q.x;
        r += p.x * p.x + p.y * p.y;
    }
    require(a * a + b * b > 1e-10 && r > 0, "invalid face alignment");
    double factor = r / (a * a + b * b);
    a *= factor;
    b *= -factor;
    return {a, b, src.x - a * dst.x + b * dst.y, src.y - b * dst.x - a * dst.y};
}

Finder::Finder(const StageContext &ctx, const Path &dir, bool load_identity, bool load_pose)
    : ctx(ctx), sample(ctx), detector(env, dir, "scrfd_10g_bnkps.onnx", 640, 9, 0),
      landmarks(env, dir, "2d106det.onnx", 192, 1, 0) {
    if (load_pose) {
        pose.emplace();
        pose_net.emplace(env, dir, "1k3d68.onnx", 192, 1, 0);
    }
    if (load_identity)
        identity.emplace(env, dir, "glintr100.onnx", 112, 1, 2);
}

std::optional<Detection> Finder::detect(const Sheet &sheet, const Panel &p) {
    int h = p.h + 2 * p.py, w = p.w + 2 * p.px;
    double ratio = double(h) / w;
    int oh = h > w ? 640 : int(640 * ratio), ow = h > w ? int(640 / ratio) : 640;
    float scale = float(double(oh) / h);
    auto data = sample.tensor(sheet, p, 0, 640, ow, oh);
    auto t = Clock::now();
    auto out = detector.run(data);
    tick(ctx, "cpu.scrfd", t);
    std::vector<Detection> candidates, kept;
    for (int i = 0; i < 3; i++) {
        int stride = 8 << i, edge = 640 / stride, n = edge * edge * 2;
        auto s = Network::values(out[i], n), bb = Network::values(out[i + 3], 4 * n),
             pts = Network::values(out[i + 6], 10 * n);
        for (int j = 0; j < n; j++)
            if (s[j] >= .5f) {
                float x = ((j / 2) % edge) * stride, y = (j / 2 / edge) * stride;
                const float *d = bb + 4 * j;
                Detection v{s[j], (x - d[0] * stride) / scale - p.px, (y - d[1] * stride) / scale - p.py,
                            (x + d[2] * stride) / scale - p.px, (y + d[3] * stride) / scale - p.py};
                for (int k = 0; k < 5; k++)
                    v.kps[k] = {(x + pts[10 * j + 2 * k] * stride) / scale - p.px,
                                (y + pts[10 * j + 2 * k + 1] * stride) / scale - p.py};
                candidates.push_back(v);
            }
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](auto &a, auto &b) { return a.score > b.score; });
    for (auto &v : candidates)
        if (std::none_of(kept.begin(), kept.end(), [&](auto &b) { return v.overlaps(b); }))
            kept.push_back(v);
    if (kept.empty())
        return std::nullopt;
    return *std::max_element(kept.begin(), kept.end(), [](auto &a, auto &b) { return a.area() < b.area(); });
}

std::optional<Face> Finder::face(const Sheet &sheet, Panel view, bool need_id, bool need_marks) {
    auto hit = detect(sheet, view);
    if (!hit) {
        view.px = int(view.w * .35);
        view.py = int(view.h * .35);
        hit = detect(sheet, view);
        if (!hit)
            return std::nullopt;
    }
    auto &box = *hit;
    Face f;
    f.height = box.bottom - box.y;
    float zoom = 192.f / (std::max(box.right - box.x, box.bottom - box.y) * 1.5f);
    double scale = 1. / zoom;
    Warp crop{scale, 0, (((box.x + box.right) / 2) * zoom - 96.) * scale,
              (((box.y + box.bottom) / 2) * zoom - 96.) * scale};
    auto data = sample.tensor(sheet, view, 1, 192, 192, 192, crop);
    auto t = Clock::now();
    if (pose_net) {
        auto pred = pose_net->run(data);
        f.angles = pose->angles(Network::values(pred[0], 3309) + (3309 - 68 * 3), crop);
        tick(ctx, "cpu.pose", t);
    }
    if (need_marks) {
        t = Clock::now();
        auto pts = landmarks.run(data);
        auto values = Network::values(pts[0], 212);
        for (int i = 0; i < 106; i++)
            f.marks[i] = {float((values[2 * i] + 1) * 96 * scale + crop.tx),
                          float((values[2 * i + 1] + 1) * 96 * scale + crop.ty)};
        tick(ctx, "cpu.landmarks", t);
    }
    if (need_id) {
        auto aligned = sample.tensor(sheet, view, 2, 112, 112, 112, box.align());
        t = Clock::now();
        require(identity.has_value(), "identity network was not requested");
        auto embedding = identity->run(aligned);
        auto values = Network::values(embedding[0], 512);
        double norm = 0;
        for (int i = 0; i < 512; i++)
            norm += double(values[i]) * values[i];
        require(norm > 0, "invalid embedding");
        for (int i = 0; i < 512; i++)
            f.embedding[i] = float(values[i] / std::sqrt(norm));
        tick(ctx, "cpu.embedding", t);
    }
    return f;
}
} // namespace photo
