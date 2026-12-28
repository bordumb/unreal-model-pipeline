// Sample deterministic hair and lash bundles and export strand attributes.
#include "pieces.hpp"
#include "packed.hpp"
#include <climits>

namespace hair {
V unit(V v, double lo) { return v / std::max(length(v), lo); }

V lay(V v, V n) { return unit(v - n * dot(v, n)); }

double square(double v) { return v * v; }

double step(double v, double a, double b) {
    double t = skin::ramp(v, a, b);
    return t * t * (3 - 2 * t);
}

V flip(V v) { return {-v[0], v[1], v[2]}; }

V at(const D &p, int i) { return {p[i * 3], p[i * 3 + 1], p[i * 3 + 2]}; }

V axis(const Camera &c, int j) { return {c.axes[j * 3], c.axes[j * 3 + 1], c.axes[j * 3 + 2]}; }

V seen(const Camera &c, V p) {
    V d = p - c.at;
    double z = dot(d, axis(c, 2));
    return {c.mid[0] + c.zoom * dot(d, axis(c, 0)) / z, c.mid[1] + c.zoom * dot(d, axis(c, 1)) / z, z};
}

void event(const StageContext &ctx, const std::string &name, Clock::time_point start, Timing t) {
    t.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    ctx.record(name, t);
}

constexpr Random::U Random::join(uint64_t hi, uint64_t lo) { return U(hi) << 64 | lo; }

uint64_t Random::next() {
    state = state * join(0x2360ed051fc65da4, 0x4385df649fccf645) + increment;
    return std::rotr(uint64_t(state >> 64) ^ uint64_t(state), int(state >> 122));
}

uint32_t Random::small() {
    if (pending) {
        pending = false;
        return saved;
    }
    uint64_t x = next();
    pending = true;
    saved = uint32_t(x >> 32);
    return uint32_t(x);
}

Random::Random(int seed) {
    switch (seed) {
    case 1:
        state = join(0x9c5b484bfedb756c, 0x2a6e7d6f320fbc7e);
        increment = join(0x922af2da2645f895, 0xa19857b95740937b);
        break;
    case 3:
        state = join(0xf38b68fdd16b0f8d, 0xa7f7267aef605897);
        increment = join(0xa7043c160277735a, 0x2ed88b8bc66abe1f);
        break;
    case 5:
        state = join(0xe500c1d129ce9183, 0xd973b921e554efee);
        increment = join(0xaf6f7b8c936ab4a4, 0x4f020b7b2d10234d);
        break;
    case 6:
        state = join(0xf9e9d9de00cec02c, 0x0221da5fecc3221c);
        increment = join(0x2422da21591a8d02, 0xc94be043bd69356b);
        break;
    case 7:
        state = join(0x9d0aecc4e7b18891, 0x9ae2415a6b292038);
        increment = join(0xc4751896ce8acebf, 0x66887f5ac070d959);
        break;
    case 11:
        state = join(0x6b00d0fb170ad4f8, 0xa9bbfcf88690096e);
        increment = join(0x5f8ac07ffe071c3, 0xb00016928186734b);
        break;
    case 23:
        state = join(0xeaa62a9bc6ee4cf4, 0xa61e92284ad7b490);
        increment = join(0x0ddf242bc1619242, 0x5df10a68c6d2ed93);
        break;
    case 29:
        state = join(0xd0a383f7ad75649a, 0x21e03628e3b07db2);
        increment = join(0xf42f9d08cd5f3fbf, 0x1763ff50afe0bd79);
        break;
    case 37:
        state = join(0xdf7ed97cb0c87987, 0x94c4c0a5807a902e);
        increment = join(0x354038fbfa41f26c, 0x6b2d5181a821e379);
        break;
    case 73:
        state = join(0xd9d9ef771f11fa6b, 0xca3b7660d28f7285);
        increment = join(0x8299a4e311c1523a, 0x5b804cf48f2e1865);
        break;
    case 89:
        state = join(0xeba7a7e53ff8f979, 0x8af89c058313dafc);
        increment = join(0x23046129489e56a3, 0x4e353a4001cd2865);
        break;
    case 97:
        state = join(0x993cd3f62b35d33e, 0x2f7d20a5e3e70892);
        increment = join(0x8693e9ef57489e8e, 0x410f3f3f0074883f);
        break;
    case 137:
        state = join(0xca01b6d64202802c, 0x87bafcbd70f709ec);
        increment = join(0xf85d43ee50fb7394, 0x42e51462947ab4c1);
        break;
    default:
        throw std::runtime_error("unsupported strand seed");
    }
    auto raw = [](void *p) { return static_cast<Random *>(p)->next(); };
    api = {this, raw, [](void *p) { return static_cast<Random *>(p)->small(); },
           [](void *p) { return static_cast<Random *>(p)->unit(); }, raw};
}

double Random::unit() { return (next() >> 11) * 0x1.0p-53; }

double Random::normal() { return random_standard_normal(&api); }

double Random::exponential() { return random_standard_exponential(&api); }

double Random::gamma(double scale) { return random_gamma(&api, 2., scale); }

int Random::integer(int lo, int hi) { return int(random_bounded_uint64(&api, lo, hi - lo - 1, 0, false)); }

D Random::uniform(int n, double lo, double hi) {
    D a(n);
    for (auto &x : a)
        x = lo + unit() * (hi - lo);
    return a;
}

D Random::normal(int n) {
    D a(n);
    for (auto &x : a)
        x = normal();
    return a;
}

Points Random::normals(int n) {
    Points a(n);
    for (auto &v : a)
        for (auto &x : v)
            x = normal();
    return a;
}

I Random::choice(int n, int count) {
    require(n >= count && count > 0, "invalid sample size");
    if (n > 10000 && count > n / 50) {
        I all(n);
        std::iota(all.begin(), all.end(), 0);
        for (int i = n - 1; i >= std::max(1, n - count); i--)
            std::swap(all[i], all[integer(0, i + 1)]);
        return I(all.end() - count, all.end());
    }
    std::unordered_set<int> used;
    I out;
    for (int i = n - count; i < n; i++) {
        int j = integer(0, i + 1);
        if (used.count(j))
            j = i;
        used.insert(j);
        out.push_back(j);
    }
    for (int i = count - 1; i > 0; i--)
        std::swap(out[i], out[integer(0, i + 1)]);
    return out;
}

I Random::sample(const D &weights, int count) {
    D cumulative(weights.size());
    std::partial_sum(weights.begin(), weights.end(), cumulative.begin());
    require(!cumulative.empty() && cumulative.back() > 0, "no visible hair roots");
    for (auto &x : cumulative)
        x /= cumulative.back();
    I out(count);
    for (auto &v : out)
        v = int(std::upper_bound(cumulative.begin(), cumulative.end(), unit()) - cumulative.begin());
    return out;
}

Stand fitted_stand(const Path &shape) {
    NSDictionary *transforms = skin::json(shape / "stands.json");
    auto numeric = [](id number) {
        return [number isKindOfClass:NSNumber.class] && std::isfinite([number doubleValue]);
    };
    auto triple = [&](id values) {
        require([values isKindOfClass:NSArray.class] && [values count] == 3, "invalid stand vector");
        for (id x in values)
            require(numeric(x), "invalid stand component");
    };
    triple(transforms[@"start"]);
    triple(transforms[@"end"]);
    NSArray *rows = transforms[@"turn"];
    require([rows isKindOfClass:NSArray.class] && rows.count == 3 && numeric(transforms[@"scale"]),
            "invalid stand transform");
    for (id row in rows)
        triple(row);
    Stand stand(transforms);
    require(std::abs(dot(cross(stand.turn[0], stand.turn[1]), stand.turn[2]) - 1) < 1e-4,
            "invalid stand rotation");
    return stand;
}

int Bundle::count() const { return int(p.size()) / steps; }

Bundle::Bundle(int k, int n) : steps(k), p(size_t(n) * k), width(n), tint(n) {}

void Bundle::join(const Bundle &other) {
    auto complete = [](const Bundle &b) {
        return b.width.size() == b.tint.size() && b.p.size() == b.width.size() * b.steps &&
               (b.roughness.empty() || b.roughness.size() == b.width.size());
    };
    require(&other != this && steps >= 2 && steps == other.steps && complete(*this) && complete(other),
            "invalid bundle join");
    if (!other.roughness.empty()) {
        roughness.resize(width.size());
        roughness.insert(roughness.end(), other.roughness.begin(), other.roughness.end());
    } else if (!roughness.empty())
        roughness.resize(width.size() + other.width.size());
    p.insert(p.end(), other.p.begin(), other.p.end());
    width.insert(width.end(), other.width.begin(), other.width.end());
    tint.insert(tint.end(), other.tint.begin(), other.tint.end());
}

void Bundle::append(const Bundle &src, int hair, const V *begin) {
    if (!src.roughness.empty()) {
        roughness.resize(width.size());
        roughness.push_back(src.roughness.at(hair));
    } else if (!roughness.empty())
        roughness.push_back(0);
    p.insert(p.end(), begin, begin + steps);
    width.push_back(src.width[hair]);
    tint.push_back(src.tint[hair]);
}

static int write_mesh(const StageContext &ctx, const Path &path, const Bundles &bundles, const Stand &stand,
                      bool guarded, const Checks &checks, const D *lash_obstacles) {
    auto start = Clock::now();
    int vertices = 0, indices = 0;
    static_assert(sizeof(V) == 24);
    for (auto &b : bundles) {
        require(b.steps >= 2 && b.width.size() == size_t(b.count()) && b.tint.size() == b.width.size() &&
                    (b.roughness.empty() || b.roughness.size() == b.width.size()),
                "invalid strand bundle");
        vertices += 3 * b.count() * b.steps;
        indices += 18 * b.count() * (b.steps - 1);
    }
    require(vertices > 0 && vertices < 30000000, "empty or oversized strand output");
    uint32_t counts[] = {uint32_t(vertices * 3), uint32_t(vertices * 3), uint32_t(vertices * 2),
                         uint32_t(vertices * 4), uint32_t(indices)};
    size_t words = std::accumulate(counts, counts + 5, size_t(0));
    auto raw = std::make_unique_for_overwrite<float[]>(words);
    float *xyz = raw.get(), *normal = xyz + counts[0], *uv = normal + counts[1], *colour = uv + counts[2];
    auto index = reinterpret_cast<uint32_t *>(colour + counts[3]);
    int base = 0, offset = 0;
    for (auto &b : bundles)
        if (b.count()) {
            D widths(b.count()), random = Random(1).uniform(b.count());
            D p(b.p.size() * 3);
            each(int(b.p.size()), [&](int i) {
                auto q = stand.there(b.p[i]);
                for (int j = 0; j < 3; j++)
                    p[3 * i + j] = q[j];
            });
            for (int i = 0; i < b.count(); i++)
                widths[i] = b.width[i] * stand.scale;
            check(ll_strands(b.count(), b.steps, 0, base, p.data(), widths.data(), b.tint.front().data(),
                             random.data(), xyz + 3 * base, normal + 3 * base, uv + 2 * base,
                             colour + 4 * base, index + offset));
            for (int i = 0; i < int(b.roughness.size()); ++i) {
                double floor = b.roughness[i];
                require(floor >= 0 && floor <= 1, "invalid minimum fibre roughness");
                for (int j = 0; j < b.steps * 3; ++j)
                    colour[4 * (base + i * b.steps * 3 + j) + 3] = float(1 - floor);
            }
            base += b.count() * 3 * b.steps;
            offset += b.count() * 18 * (b.steps - 1);
        }
    if (guarded) {
#ifdef LL_PACKED_HAIR
        event(ctx, "strands.pack." + path.stem().string(), start);
        inspect_pieces(ctx, path, bundles, vertices, indices, xyz, normal, uv, colour, index, checks);
        start = Clock::now();
#else
        throw std::runtime_error("packed inspection is unavailable in this build");
#endif
    }
    std::array<float, 3> low{INFINITY, INFINITY, INFINITY}, high{-INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < vertices; i++)
        for (int j = 0; j < 3; j++) {
            float v = xyz[i * 3 + j];
            require(std::isfinite(v), "invalid strand geometry");
            low[j] = std::min(low[j], v);
            high[j] = std::max(high[j], v);
        }
    std::string name = path.stem().string();
    name = name.substr(0, name.find("."));
    event(ctx, (guarded ? "strands.bounds." : "strands.pack.") + name, start);
    start = Clock::now();
    // Lash roots may never pierce a surface. Enforce the strict obstacle check
    // even in a lashes-only build without the optional scalp path.
    require((name == "Lashes") == bool(lash_obstacles), "wrong strand clearance mode");
    if (lash_obstacles) {
        const auto &obstacles = *lash_obstacles;
        require(!obstacles.empty() && obstacles.size() % 9 == 0 && obstacles.size() / 9 <= INT_MAX,
                "invalid strand obstacles");
        int hit = 0;
        check(ll_packed_clearance(vertices, xyz, indices / 3, index, int(obstacles.size() / 9),
                                  obstacles.data(), &hit));
        event(ctx, "strands.clear." + name, start);
        require(!hit, "a packed strand intersects a solid triangle");
        start = Clock::now();
    }
    const std::string piece = lash_obstacles ? name + "_0" : name;
    std::ostringstream json;
    json << R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0,"name":")"
         << piece << R"("}],"materials":[{"name":"hair"}],"buffers":[{"byteLength":)" << words * 4
         << R"(}],"bufferViews":[)";
    uint32_t cursor = 0;
    for (int k = 0; k < 5; k++) {
        json << (k ? "," : "") << R"({"buffer":0,"byteOffset":)" << cursor << R"(,"byteLength":)"
             << counts[k] * 4 << R"(,"target":)" << (k == 4 ? 34963 : 34962) << "}";
        cursor += counts[k] * 4;
    }
    json << R"(],"accessors":[)";
    const char *types[] = {"VEC3", "VEC3", "VEC2", "VEC4", "SCALAR"};
    for (int k = 0; k < 5; k++) {
        json << (k ? "," : "") << R"({"bufferView":)" << k << R"(,"componentType":)" << (k == 4 ? 5125 : 5126)
             << R"(,"count":)" << (k == 4 ? indices : vertices) << R"(,"type":")" << types[k] << "\"";
        if (!k)
            json << std::setprecision(17) << R"(,"min":[)" << low[0] << "," << low[1] << "," << low[2]
                 << R"(],"max":[)" << high[0] << "," << high[1] << "," << high[2] << "]";
        json << "}";
    }
    json << "]";
    if (lash_obstacles) {
        require(bundles.size() == 4, "expected two upper and two lower lash rows");
        json << R"(,"extras":{"lashCounts":[)" << bundles[0].count() << ',' << bundles[1].count() << ','
             << bundles[2].count() << ',' << bundles[3].count() << "]}";
    }
    json
        << R"(,"meshes":[{"name":")" << piece
        << R"(","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":3},"indices":4,"material":0}]}]})";
    std::string text = json.str();
    while (text.size() % 4)
        text += ' ';
    uint32_t header[] = {0x46546C67, 2, uint32_t(28 + text.size() + words * 4), uint32_t(text.size()),
                         0x4E4F534A};
    uint32_t body[] = {uint32_t(words * 4), 0x004E4942};
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(reinterpret_cast<char *>(header), sizeof header);
    file.write(text.data(), text.size());
    file.write(reinterpret_cast<char *>(body), sizeof body);
    file.write(reinterpret_cast<char *>(raw.get()), words * 4);
    file.close();
    event(ctx, "strands.write." + name, start);
    return indices / 3;
}

int write(const StageContext &ctx, const Path &path, const Bundles &bundles, const Stand &stand, bool guarded,
          const Checks &checks) {
    return write_mesh(ctx, path, bundles, stand, guarded, checks, nullptr);
}

int write(const StageContext &ctx, const Path &path, const Bundles &bundles, const Stand &stand,
          const D &obstacles) {
    return write_mesh(ctx, path, bundles, stand, false, {}, &obstacles);
}
} // namespace hair
