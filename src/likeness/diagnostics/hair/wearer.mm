// Audit stored tubes against the exact neutral and posed wearer bytes.
#include "hair/projected.hpp"
#include "hair/clearance.hpp"
#include "hair/packed_clearance.hpp"
#include <future>
#include <iostream>
using namespace hair;

static void inspect(const packed::Verifier &guard, const Path &file) {
    projection::primitives(file, [&](const F &xyz, const I &faces) {
        require(!xyz.empty() && xyz.size() % 9 == 0 && !faces.empty() && faces.size() % 18 == 0,
                "incomplete tube");
        std::vector<uint32_t> indices(faces.begin(), faces.end()), starts{0};
        for (size_t i = 18; i < indices.size(); i += 18) {
            uint32_t ring = indices[i + 2] / 3;
            if (ring != indices[i - 16] / 3 + 1)
                starts.push_back(ring);
        }
        starts.push_back(xyz.size() / 9);
        guard.verify(xyz, indices, starts);
    });
}

static void pose(const Path &home, const Mesh &mesh, const Stand &stand, const B &ears, const B &scalp,
                 std::string view, bool groom, bool beard) {
    std::string prefix = view.empty() ? "" : "posed_" + view + "_";
    D points;
    for (std::string part : {"head", "body"}) {
        Path file = home / "shape" / (view.empty() && part == "head" ? "worn.bin" : prefix + part + ".bin");
        NSData *data = skin::read_data(file);
        require(data.length && data.length % 12 == 0, "invalid wearer mesh");
        const auto *p = static_cast<const float *>(data.bytes);
        if (part == "head")
            require(data.length / 4 == mesh.mean.size(), "invalid wearer head");
        for (size_t i = 0; i < data.length / 4; i += 3) {
            V delta = V{p[i], p[i + 1], p[i + 2]} - stand.end;
            for (int j = 0; j < 3; ++j) {
                auto x = dot(delta, stand.turn[j]) / stand.scale + stand.start[j];
                require(std::isfinite(x), "invalid wearer position");
                points.push_back(x);
            }
        }
    }
    Checks checks;
    const auto path = home / "hair";
    if (groom) {
        scene(mesh, points, ears, scalp, stand, checks);
        inspect(*checks.back(), path / "Hair.glb");
        inspect(*checks.back(), path / (view.empty() ? "Nape.glb" : "Nape_" + view + ".glb"));
    }
    scene(mesh, points, ears, B(ears.size()), stand, checks);
    inspect(*checks.back(), path / "Lashes.glb");
    if (beard)
        inspect(*checks.back(), path / "Beard.glb");
}

int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc >= 4, "usage: wearer_check HOME groom|preset beard|bare [front side]");
        Path home = argv[1];
        const bool groom = std::string_view(argv[2]) == "groom", beard = std::string_view(argv[3]) == "beard";
        require((groom || std::string_view(argv[2]) == "preset") &&
                    (beard || std::string_view(argv[3]) == "bare"),
                "unknown groom type");
        auto mesh = match::heads("models/heads", true);
        auto stand = fitted_stand(home / "shape");
        B ears(mesh.kinds.size()), scalp(ears.size());
        for (size_t i = 0; i < ears.size(); ++i)
            if (mesh.kinds[i] == 0) {
                ears[i] = ear_patch(mesh.uv.data() + 6 * i);
                scalp[i] = scalp_patch(mesh, i);
            }
        std::vector<std::future<void>> jobs;
        for (int i = 3; i < argc; ++i) {
            std::string view = i == 3 ? "" : argv[i];
            require(i == 3 || view == "front" || view == "side", "invalid wearer view");
            jobs.emplace_back(std::async(std::launch::async, [&, view] {
                @autoreleasepool {
                    try {
                        pose(home, mesh, stand, ears, scalp, view, groom, beard);
                    } catch (const std::exception &e) {
                        throw std::runtime_error((view.empty() ? "neutral" : view) + ": " + e.what());
                    }
                }
            }));
        }
        for (auto &job : jobs)
            job.get();
        std::cout << "Packed wearer clear in " << jobs.size() << " poses\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
