// Fit a regularized deformation with cached landmark responses.
#include "bend.hpp"

namespace solve {
void coalesce(Rows &rows) {
    for (auto &row : rows) {
        std::sort(row.begin(), row.end(), [](auto a, auto b) { return a.first < b.first; });
        size_t n = 0;
        for (auto [id, w] : row) {
            if (n && row[n - 1].first == id)
                row[n - 1].second += w;
            else
                row[n++] = {id, w};
        }
        row.resize(n);
    }
}

Rows costs(const Basis &basis) {
    int n = basis.n;
    auto p = basis.mesh.mean.data();
    const auto &faces = basis.skin.faces;
    Rows lap(n), result(n);
    D area(n);
    for (int a = 0; a < 3; ++a)
        for (size_t t = 0; t < faces.size(); t += 3) {
            int i = faces[t + a], j = faces[t + (a + 1) % 3], k = faces[t + (a + 2) % 3];
            auto u = vertex(p, i) - vertex(p, k), v = vertex(p, j) - vertex(p, k);
            double value = .5 * std::clamp(dot(u, v) / std::max(1e-9, length(cross(u, v))), .05, 5.);
            lap[i].push_back({j, -value});
            lap[j].push_back({i, -value});
            if (!a) {
                double v6 = length(cross(vertex(p, j) - vertex(p, i), vertex(p, k) - vertex(p, i))) / 6;
                for (int id : {i, j, k})
                    area[id] += v6;
            }
        }
    coalesce(lap);
    for (int i = 0; i < n; i++) {
        auto &line = lap[i];
        double diag = 0;
        for (auto [id, w] : line)
            diag -= w;
        double f = std::clamp((159 - p[3 * i + 2]) / 3, 0., 1.);
        result[i].push_back({i, line.empty() ? 1. : 2e-4 + 30 * f * f});
        line.push_back({i, diag});
        for (auto [u, left] : line) {
            if (u >= i)
                result[i].push_back({u, left * .004 / 1.5});
            for (auto [v, right] : line)
                if (v >= u)
                    result[u].push_back({v, left / std::max(area[i], 1e-6) * right * .012 / 1.5});
        }
    }
    coalesce(result);
    return result;
}

Responses::~Responses() {
    if (handle)
        ll_release(handle);
}

void Responses::factor(const StageContext &ctx, Rows cost, const I &twins, int sign) {
    auto t = Clock::now();
    n = int(cost.size());
    for (int i = 0; i < n; ++i) {
        int j = twins[i];
        cost[i].push_back({i, .002});
        cost[j].push_back({j, .002});
        cost[std::min(i, j)].push_back({std::max(i, j), .002 * sign * (i == j ? 2 : 1)});
    }
    coalesce(cost);
    for (auto &line : cost) {
        columns.push_back(rows.size());
        for (auto [id, w] : line) {
            rows.push_back(id);
            values.push_back(w);
        }
    }
    columns.push_back(rows.size());
    const char *folder = std::getenv("LIKENESS_CACHE");
    if (folder && *folder) {
        fs::create_directories(folder);
        CC_SHA256_CTX sha;
        CC_SHA256_Init(&sha);
        // The cache is distinct from the Python adapter and from the old
        // multi-team solve. Include Accelerate's OS build and worker policy.
        constexpr char version[] = "solve-native-cholesky-f32-v2-block32";
        const char *threads = std::getenv("VECLIB_MAXIMUM_THREADS");
        require(threads && std::strcmp(threads, "1") == 0, "unexpected sparse worker policy");
        const char *platform = NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String;
        CC_SHA256_Update(&sha, platform, CC_LONG(std::strlen(platform) + 1));
        CC_SHA256_Update(&sha, threads, CC_LONG(std::strlen(threads) + 1));
        CC_SHA256_Update(&sha, version, sizeof(version));
        auto add = [&](const auto &v) {
            size_t bytes = sizeof(v[0]) * v.size();
            require(bytes <= UINT32_MAX, "excessive matrix size");
            CC_SHA256_Update(&sha, v.data(), CC_LONG(bytes));
        };
        add(columns);
        add(rows);
        add(values);
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest, &sha);
        std::ostringstream key;
        for (unsigned char c : digest)
            key << std::hex << std::setfill('0') << std::setw(2) << int(c);
        cache = fs::path(folder) / (key.str() + ".sqlite");
    }
    check(ll_factor(n, columns.data(), rows.data(), values.data(), &handle));
    note(ctx, "cholesky.factor", t);
}

void Responses::know(const StageContext &ctx, const I &ids) {
    if (ids.empty())
        return;
    auto t = Clock::now();
    size_t base = table.size(), need = base + ids.size() * n;
    if (!base)
        table.reserve(need + size_t(n) * std::min<size_t>(256, ids.size() / 3));
    table.resize(need);
    int hits = 0;
    if (cache.empty())
        check(ll_solve(handle, int(ids.size()), ids.data(), table.data() + base));
    else
        check(ll_cached(handle, cache.c_str(), n, int(ids.size()), ids.data(), table.data() + base, &hits));
    for (size_t i = base; i < need; ++i)
        require(std::isfinite(table[i]), "nonfinite response");
    ctx.record_cache(
        "cholesky.solve",
        {std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count(), 0, 0, 0}, hits,
        int(ids.size()) - hits);
}

Elastic::Elastic(const StageContext &ctx, const Basis &basis) : n(basis.n), place(n, -1) {
    auto t = Clock::now();
    auto cost = costs(basis);
    auto twin = match::mirror(D(basis.mesh.mean.begin(), basis.mesh.mean.begin() + n * 3));
    note(ctx, "solve.elastic", t);
    response[0].factor(ctx, cost, twin, 1);
    response[1].factor(ctx, std::move(cost), twin, -1);
}

void Elastic::know(const StageContext &ctx, const Pulls &pulls) {
    I ids;
    for (auto &pull : pulls)
        for (int id : pull.spot.ids) {
            require(id >= 0 && id < n, "deformation outside skin");
            if (place[id] < 0)
                ids.push_back(id);
        }
    ids = unique(std::move(ids));
    for (auto &r : response)
        r.know(ctx, ids);
    for (int i : ids)
        place[i] = count++;
}

D Elastic::common(const Pulls &pulls) const {
    int k = int(pulls.size());
    D gram(size_t(k) * k);
    I active;
    active.reserve(3 * k);
    for (const auto &p : pulls)
        for (int j = 0; j < 3; ++j)
            if (p.spot.weights[j] != 0)
                active.push_back(p.spot.ids[j]);
    active = unique(std::move(active));
    int width = int(active.size());
    I col(n, -1);
    for (int j = 0; j < width; j++)
        col[active[j]] = j;
    std::vector<Tri> idx(k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < 3; ++j)
            idx[i][j] = std::max(0, col[pulls[i].spot.ids[j]]);
    parallel((k + 7) / 8, [&](int block) {
        D buffer(2 * width);
        for (int i = block * 8; i < std::min(k, (block + 1) * 8); ++i) {
            const auto &a = pulls[i];
            for (int axis = 0; axis < 2; axis++) {
                auto source = response[axis].table.data();
                auto dest = buffer.data() + axis * width;
                std::fill_n(dest, width, 0);
                for (int u = 0; u < 3; ++u) {
                    double weight = a.spot.weights[u];
                    if (weight == 0)
                        continue;
                    auto values = source + size_t(place[a.spot.ids[u]]) * n;
                    for (int v = 0; v < width; ++v)
                        dest[v] += weight * values[active[v]];
                }
            }
            for (int j = i; j < k; ++j) {
                auto &b = pulls[j];
                auto weighted = [&](int offset) {
                    double v = 0;
                    for (int l = 0; l < 3; ++l)
                        v += b.spot.weights[l] * buffer[offset + idx[j][l]];
                    return v;
                };
                double v = weighted(0) * a.way[0] * b.way[0] +
                           weighted(width) * (a.way[1] * b.way[1] + a.way[2] * b.way[2]);
                if (a.part >= 0 && a.part == b.part)
                    v += dot(a.piece, b.piece);
                if (i == j) {
                    double w = std::max(a.weight, 1e-4);
                    v += 1 / (w * w);
                }
                gram[size_t(i) * k + j] = v;
            }
        }
    });
    return gram;
}

D Elastic::move(const Pulls &pulls, const D &force) const {
    D moved(3 * n);
    for (int axis = 0; axis < 3; ++axis) {
        D load(count);
        for (size_t i = 0; i < pulls.size(); i++) {
            auto &a = pulls[i];
            for (int j = 0; j < 3; j++)
                load[place[a.spot.ids[j]]] += a.spot.weights[j] * a.way[axis] * force[i];
        }
        F input(load.begin(), load.end()), result(n);
        cblas_sgemv(CblasColMajor, CblasNoTrans, n, count, 1, response[axis > 0].table.data(), n,
                    input.data(), 1, 0, result.data(), 1);
        for (int j = 0; j < n; j++)
            moved[3 * j + axis] = result[j];
    }
    return moved;
}
} // namespace solve
