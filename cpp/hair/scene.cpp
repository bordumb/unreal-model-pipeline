#include "clearance.hpp"
#include "packed_clearance.hpp"
namespace hair {
Solid scene(const Mesh &mesh, const D &positions, const B &ears, const B &scalp, const Stand &stand,
            Checks &checks) {
    std::vector<Solid::Triangle> faces;
    faces.reserve(mesh.kinds.size());
    for (int part : {0, 3, 4, 10}) {
        auto begin = faces.size();
        for (int i = 0; i < int(mesh.kinds.size()); i++) {
            if (mesh.kinds[i] != part)
                continue;
            const int *f = mesh.faces.data() + i * 3;
            for (int j = 0; j < 3; j++)
                require(size_t(f[j]) < positions.size() / 3, "missing surface point");
            faces.push_back({at(positions, f[0]), at(positions, f[1]), at(positions, f[2]), 1, ears[i] != 0,
                             scalp[i] != 0});
        }
        auto group = std::span(faces).subspan(begin);
        auto sign = Solid::facing(group);
        for (auto &face : group)
            face.way = sign;
    }
    std::vector<packed::Triangle> triangles;
    triangles.reserve(faces.size());
    auto world = [&](V p) {
        auto v = stand.there(p);
        return packed::Point{v[0], v[1], v[2]};
    };
    for (const auto &f : faces) {
        triangles.push_back({world(f.a), world(f.b), world(f.c),
                             f.scalp ? packed::Surface::Scalp : packed::Surface::Obstacle, int(f.way)});
    }
    checks.push_back(std::make_shared<packed::Verifier>(triangles));
    return Solid(faces);
}
} // namespace hair
