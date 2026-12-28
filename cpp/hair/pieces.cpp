// Audit the unmodified glTF payload in bounded, whole-strand slices before writing any mesh.
#include "comb_audit.hpp"
#include "pieces.hpp"
#include "packed_clearance.hpp"

namespace hair {
namespace {
constexpr int Limit = 1500000;
struct Piece {
    int start, offset;
    int verts = 0, elements = 0;
};
// Preserve the residual triangle budget across bundles of different lengths.
std::vector<Piece> pieces(const Bundles &bundles, int vertices, int elements) {
    int base = 0, offset = 0, room = 0;
    std::vector<Piece> out;
    for (const auto &b : bundles) {
        require(b.steps >= 2 && b.steps <= Limit / 6 + 1, "strand cannot fit in a single mesh");
        int left = b.count(), per = 6 * (b.steps - 1);
        while (left > 0) {
            if (room < per) {
                out.push_back({base, offset});
                room = Limit;
            }
            auto &piece = out.back();
            int n = std::min(room / per, left);
            auto coords = n * b.steps * 3, triangles = n * per;
            require(coords <= vertices - base && 3 * triangles <= elements - offset,
                    "split span beyond packed arrays");
            base += coords;
            piece.verts += coords;
            offset += 3 * triangles;
            piece.elements += 3 * triangles;
            room -= triangles;
            left -= n;
        }
    }
    require(!out.empty() && base == vertices && offset == elements, "incomplete strand split");
    return out;
}
} // namespace
void inspect_pieces(const StageContext &ctx, const Path &path, const Bundles &bundles, int vertices,
                    int elements, const float *xyz, const float *normal, const float *uv, const float *color,
                    const uint32_t *indices, const Checks &checks) {
    auto t = Clock::now();
    auto groups = pieces(bundles, vertices, elements);
    auto stem = path.stem().string();
    Audit::payload(stem, bundles, vertices, elements, xyz, normal, uv, color, indices);
    event(ctx, "strands.partition." + stem, t);
    // Inspect the actual split primitives, after index rebasing. A failed check
    // leaves the staged transaction uncommitted for this and all previous files.
    t = Clock::now();
    auto name = "strands.sat." + stem;
    try {
        require(!checks.empty(), "packed hair missing pose checks");
        struct Query {
            std::span<const float> xyz;
            std::vector<uint32_t> index;
            std::vector<uint32_t> starts;
        };
        std::vector<Query> queries;
        for (const auto &p : groups) {
            require(p.verts % 3 == 0, "partial strand ring");
            // Rebase only the temporary verifier slice. The original global
            // indices, colours, glints and positions are written as one primitive.
            Query q{{xyz + 3 * p.start, size_t(3 * p.verts)}, {}, {}};
            q.index.reserve(p.elements);
            for (int j = 0; j < p.elements; j++) {
                uint32_t id = indices[p.offset + j];
                require(id >= p.start && id < p.start + p.verts, "strand crosses verifier slice");
                q.index.push_back(id - p.start);
            }
            for (int j = 0; j < p.verts / 3; j++)
                if (uv[2 * (p.start + 3 * j)] == 0)
                    q.starts.push_back(j);
            q.starts.push_back(p.verts / 3);
            queries.push_back(std::move(q));
        }
        for (const auto &check : checks)
            require(bool(check), "missing packed surface");
        std::vector<std::string> errors(queries.size() * checks.size());
        each(
            errors.size(),
            [&](int i) {
                const auto &q = queries[i % queries.size()];
                try {
                    checks[i / queries.size()]->verify(q.xyz, q.index, q.starts);
                } catch (const std::exception &e) {
                    errors[i] = e.what();
                }
            },
            1);
        for (size_t i = 0; i < errors.size(); i++)
            if (!errors[i].empty())
                throw std::runtime_error(stem + " pose " + std::to_string(i / queries.size()) + " mesh " +
                                         std::to_string(i % queries.size()) + ": " + errors[i]);
    } catch (...) {
        event(ctx, name, t);
        throw;
    }
    event(ctx, name, t);
}
} // namespace hair
