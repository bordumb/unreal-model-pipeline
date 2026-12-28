// Load body and head joints and evaluate posed meshes.
#include "rig.hpp"

namespace pose {
V apply3(const Mat &m, V v) { return {dot(m[0], v), dot(m[1], v), dot(m[2], v)}; }

Mat multiply(const Mat &a, const Mat &b) {
    Mat result{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                result[i][j] += a[i][k] * b[k][j];
    return result;
}

Mat rotate(V v) {
    double angle = length(v);
    if (angle < 1e-16)
        return identity;
    auto [x, y, z] = v * (1 / angle);
    double c = std::cos(angle), s = std::sin(angle), d = 1 - c;
    return {{{c + d * x * x, d * x * y - s * z, d * x * z + s * y},
             {d * y * x + s * z, c + d * y * y, d * y * z - s * x},
             {d * z * x - s * y, d * z * y + s * x, c + d * z * z}}};
}

Mat align(V from, V to) {
    V v = cross(from, to);
    double n = length(v), c = dot(from, to);
    if (n < 1e-12) {
        if (c >= 0)
            return identity;
        return rotate(solve::normal(cross(from, std::abs(from[0]) < .8 ? V{1, 0, 0} : V{0, 1, 0})) *
                      std::numbers::pi);
    }
    return rotate(v * (std::atan2(n, c) / n));
}

V back(const Stand &s, V v) {
    V out;
    for (int j = 0; j < 3; ++j)
        out[j] = dot(s.turn[j], v - s.end) / s.scale + s.start[j];
    return out;
}

Stand read_stand(const fs::path &home) {
    auto doc = skin::json(home / "stands.json");
    vec<3>(doc[@"start"]);
    vec<3>(doc[@"end"]);
    for (NSArray *r in array(doc[@"turn"], 3))
        vec<3>(r);
    num(doc[@"scale"]);
    return Stand(doc);
}

template <class T> std::vector<T> binary(const fs::path &path) {
    NSData *data = skin::read_data(path);
    require(data.length % sizeof(T) == 0 && data.length <= INT_MAX / 2, "invalid rig buffer length");
    std::vector<T> result(data.length / sizeof(T));
    std::memcpy(result.data(), data.bytes, data.length);
    return result;
}

Part::Part(const fs::path &shape, const fs::path &models, NSArray *bones, bool head) {
    auto part = std::string(head ? "head" : "body");
    auto data = binary<float>(shape / (head ? "worn.bin" : "body.bin"));
    require(!data.empty() && data.size() % 3 == 0, "invalid bind mesh");
    n = int(data.size() / 3);
    points.assign(data.begin(), data.end());
    for (double x : points)
        require(std::isfinite(x) && std::abs(x) < 1e5, "invalid bind point");
    topology.faces = binary<int>(models / (part + "_faces.bin"));
    require(!topology.faces.empty() && topology.faces.size() % 3 == 0, "invalid pose topology");
    topology.kinds.resize(topology.faces.size() / 3);
    for (int i : topology.faces)
        require(i >= 0 && i < n, "bind topology outside mesh");
    auto raw = binary<float>(models / ("weights_" + part + ".bin"));
    require(raw.size() % (2 * n) == 0 && raw.size() >= 2 * n && raw.size() <= size_t(n) * 256,
            "invalid skinning weights");
    int count = int(raw.size()) / (2 * n);
    I inherited;
    for (NSDictionary *bone in bones) {
        dict(bone);
        NSString *name = bone[@"name"];
        require([name isKindOfClass:NSString.class], "missing joint name");
        auto it = std::find(names.begin(), names.end(), name.UTF8String);
        double parent = num(bone[@"parent"]);
        require(parent >= -1 && parent < int(inherited.size()) && parent == std::floor(parent),
                "invalid parent bone");
        inherited.push_back(it != names.end() ? int(it - names.begin())
                            : parent < 0      ? 3
                                              : inherited[int(parent)]);
    }
    // The assignment of inherited bones is constant across all camera trials.
    std::vector<std::array<double, 8>> sums(n);
    I bare, held;
    for (int i = 0; i < n; i++) {
        double total = 0;
        for (int k = 0; k < count; k++) {
            auto j = 2 * (i * count + k);
            double id = raw[j], weight = raw[j + 1];
            require(std::isfinite(weight) && weight >= 0, "negative skin weight");
            if (weight == 0)
                continue;
            require(id >= 0 && id < inherited.size() && id == std::floor(id), "skin weight outside skeleton");
            sums[i][inherited[int(id)]] += weight;
            total += weight;
        }
        if (total <= 0)
            bare.push_back(i);
        else {
            held.push_back(i);
            for (double &v : sums[i])
                v /= total;
        }
    }
    require(!held.empty(), "all skin weights missing");
    if (!bare.empty()) {
        require(held.size() >= 6, "too few bound vertices");
        D src, q;
        for (int i : held)
            src.insert(src.end(), points.begin() + 3 * i, points.begin() + 3 * i + 3);
        for (int i : bare)
            q.insert(q.end(), points.begin() + 3 * i, points.begin() + 3 * i + 3);
        I ids(6 * bare.size());
        check(ll_near6(int(held.size()), src.data(), int(bare.size()), q.data(), ids.data()));
        for (size_t i = 0; i < bare.size(); ++i)
            sums[bare[i]] = sums[held[ids[6 * i]]];
    }
    weights.resize(n);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 8; j++) {
            for (int k = 0; k < 3; k++)
                weights[i][4 * j + k] = points[3 * i + k] * sums[i][j];
            weights[i][4 * j + 3] = sums[i][j];
        }
}

Rig::Rig(const fs::path &shape, const fs::path &models, NSDictionary *bones)
    : stand(read_stand(shape)), head(shape, models, array(bones[@"Head"]), true),
      body(shape, models, array(bones[@"Body"]), false), whole(match::heads(models, true)) {
    require(head.points.size() == whole.mean.size(), "head vertex count mismatch");
    std::map<std::string, V> positions;
    for (NSDictionary *b in bones[@"Body"]) {
        NSString *name = b[@"name"];
        require(positions.emplace(name.UTF8String, vec<3>(b[@"at"])).second, "duplicate body joint");
    }
    for (int i = 0; i < 8; i++)
        joints[i] = positions.at(names[i]);
    elbows[0] = positions.at("lowerarm_l");
    elbows[1] = positions.at("lowerarm_r");
    for (int i = 0; i < 2; ++i)
        require(length(elbows[i] - joints[5 + 2 * i]) > 1e-5, "zero arm length");
    join();
    basis = std::move(head.weights);
    basis.insert(basis.end(), body.weights.begin(), body.weights.end());
    body.weights.clear();
    auto neutral = posed(usual);
    I kept;
    for (size_t i = 0; i < whole.faces.size(); i += 3) {
        bool visible = true;
        for (int j = 0; j < 3; j++) {
            int id = whole.faces[i + j];
            require(id >= 0 && size_t(id) < basis.size(), "unknown body vertex");
            visible &= neutral[3 * id + 2] > 125;
        }
        if (visible)
            kept.insert(kept.end(), whole.faces.begin() + i, whole.faces.begin() + i + 3);
    }
    require(!kept.empty(), "no upper body mesh");
    active = unique(kept);
    I index(basis.size(), -1);
    for (int i = 0; i < int(active.size()); ++i)
        index[active[i]] = i;
    for (int v : kept)
        tri.push_back(index[v]);
}

void Rig::join() {
    std::map<Tri, int> positions;
    I group(head.n);
    for (int i = 0; i < head.n; i++) {
        Tri k{};
        for (int j = 0; j < 3; ++j)
            k[j] = int(std::nearbyint(head.points[3 * i + j] * 1e4));
        group[i] = positions.try_emplace(k, int(positions.size())).first->second;
    }
    struct Count {
        Edge link;
        int count = 0;
    };
    std::map<Edge, Count> counts;
    for (int j = 0; j < 3; j++)
        for (size_t i = 0; i < whole.kinds.size(); i++)
            if (whole.kinds[i] == 0) {
                int a = whole.faces[i * 3 + j], b = whole.faces[i * 3 + (j + 1) % 3];
                auto [lo, hi] = std::minmax(group[a], group[b]);
                auto &e = counts[Edge{lo, hi}];
                e.link = {a, b};
                ++e.count;
            }
    I border;
    for (auto &[key, e] : counts)
        if (e.count == 1)
            border.insert(border.end(), e.link.begin(), e.link.end());
    border = unique(std::move(border));
    I hem, twin;
    for (int id : border) {
        V p = vertex(head.points.data(), id);
        double dist = .05 * .05;
        int best = -1;
        for (int i = 0; i < body.n; i++) {
            auto gap = p - vertex(body.points.data(), i);
            double d = dot(gap, gap);
            if (d < dist) {
                dist = d;
                best = i;
            }
        }
        if (best >= 0) {
            hem.push_back(id);
            twin.push_back(best);
        }
    }
    require(hem.size() >= 50, "head and body do not meet");
    std::vector<Block> gaps(hem.size());
    for (size_t i = 0; i < hem.size(); ++i)
        gaps[i] = body.weights[twin[i]] - head.weights[hem[i]];
    // Each seam correction is a linear combination of the moving
    // joints. Fold it into the bind basis before evaluating any trials.
    parallel((head.n + 255) / 256, [&](int block) {
        for (int i = block * 256; i < std::min(head.n, (block + 1) * 256); i++) {
            std::array<std::pair<double, int>, 8> nearest;
            nearest.fill({INFINITY, INT_MAX});
            for (int v = 0; v < int(hem.size()); ++v) {
                V gap = vertex(head.points.data(), i) - vertex(head.points.data(), hem[v]);
                double d = dot(gap, gap);
                if (d >= nearest[7].first)
                    continue;
                int k = 7;
                while (k > 0 && d < nearest[k - 1].first) {
                    nearest[k] = nearest[k - 1];
                    --k;
                }
                nearest[k] = {d, v};
            }
            double sum = 0;
            for (auto &pair : nearest) {
                double d = std::sqrt(pair.first) + .05;
                sum += 1 / (d * d);
            }
            double scale = std::exp(-nearest[0].first / 16) / sum;
            for (auto [d, k] : nearest) {
                double x = std::sqrt(d) + .05;
                head.weights[i] = head.weights[i] + gaps[k] * (scale / (x * x));
            }
        }
    });
}

Transforms Rig::turns(const Angles &x) const {
    V body_angles = vertex(x.data(), 0) * deg, neck = vertex(x.data(), 1) * deg;
    Mat torso = rotate(body_angles), low = rotate(body_angles * .6 + neck),
        high = rotate(body_angles * .25 + neck * .5);
    V j2 = joints[0] - apply3(high, joints[0] - joints[1]);
    V j1 = j2 - apply3(low, joints[1] - joints[2]);
    V j0 = j1 - apply3(torso, joints[2] - joints[3]);
    Transforms t{};
    t[0] = {identity, joints[0]};
    t[1] = {high, j2};
    t[2] = {low, j1};
    t[3] = {torso, j0};
    for (int side = 0; side < 2; side++) {
        int i = 4 + 2 * side;
        Mat own = multiply(rotate(V{0, x[6 + 2 * side] * deg, x[7 + 2 * side] * deg}), torso);
        V clav = j0 + apply3(torso, joints[i] - joints[3]);
        double a = x[10 + side] * deg, b = x[12 + side] * deg;
        V hangs{(side ? -1 : 1) * std::sin(a), std::cos(a) * std::sin(b), -std::cos(a) * std::cos(b)};
        t[i] = {own, clav};
        t[i + 1] = {align(solve::normal(elbows[side] - joints[i + 1]), hangs),
                    clav + apply3(own, joints[i + 1] - joints[i])};
    }
    for (int i = 0; i < 8; i++)
        t[i].shift = t[i].shift - apply3(t[i].r, joints[i]);
    return t;
}

D Rig::posed(const Angles &x) const {
    auto t = turns(x);
    D p(3 * basis.size());
    parallel((int(basis.size()) + 511) / 512, [&](int block) {
        for (int i = block * 512; i < std::min(int(basis.size()), (block + 1) * 512); ++i) {
            V q{};
            for (int j = 0; j < 8; j++) {
                auto v = basis[i].data() + 4 * j;
                q = q + apply3(t[j].r, vertex(v, 0)) + t[j].shift * v[3];
            }
            auto r = back(stand, q);
            std::copy_n(r.data(), 3, p.data() + 3 * i);
        }
    });
    return p;
}
template std::vector<float> binary(const fs::path &);
template std::vector<int> binary(const fs::path &);
} // namespace pose
