// Serialize diagnostic arrays independently of the published hair meshes.
#include "comb_audit.hpp"
#include <cstdlib>
#include <CommonCrypto/CommonDigest.h>
namespace hair {
namespace fs = std::filesystem;
// Keep optional comparison data with the supervised run, never alongside
// exported meshes. These are pre-trim centreline lengths in centimetres.
Path Audit::trace() {
    const char *flag = std::getenv("LIKENESS_HAIR_AUDIT");
    const char *trace = std::getenv("LIKENESS_TRACE");
    if (flag && std::string_view(flag) == "1" && trace && *trace)
        return Path(trace);
    return {};
}
Audit::Audit() {
    if (auto directory = trace(); !directory.empty()) {
        root = directory / "comb";
        require(fs::create_directory(root), "hair audit already exists");
    }
}
void Audit::raw(std::string name, const void *data, size_t bytes) {
    if (root.empty())
        return;
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(root / name, std::ios::binary);
    out.write(static_cast<const char *>(data), bytes);
}
void Audit::write(int turn, const Ground &g, const Bundles &bundles, const std::vector<cv::Mat> &masks,
                  const I &roots) {
    if (root.empty())
        return;
    std::string p = std::to_string(turn) + "-";
    raw(p + "root", roots.data(), roots.size() * sizeof(int));
    for (size_t i = 0; i < g.views.size(); i++) {
        auto a = masks[i].isContinuous() ? masks[i] : masks[i].clone();
        raw(p + g.views[i].name, a.data, a.total());
    }
    D lengths;
    for (auto &b : bundles)
        for (int i = 0; i < b.count(); i++) {
            auto points = b.p.data() + i * b.steps;
            double sum = 0;
            for (int j = 1; j < b.steps; j++)
                sum += length(points[j] - points[j - 1]);
            lengths.push_back(sum);
        }
    raw(p + "lengths", lengths.data(), lengths.size() * sizeof(double));
}

void Audit::selected(const Ground::Fit &state) {
    if (root.empty())
        return;
    raw("selected-high", state.high.data(), state.high.size() * sizeof(double));
    raw("selected-coat", state.coat.data(), state.coat.size() * sizeof(double));
    if (auto &k = state.knot) {
        if (!k->plane.empty())
            raw("selected-plane", k->plane.data(), k->plane.size() * sizeof(V));
        raw("selected-swell", k->swell.data(), k->swell.size() * sizeof(double));
    }
}

void Audit::capture(std::string name, const void *data, size_t bytes) {
    auto folder = trace();
    if (folder.empty())
        return;
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(folder / name, std::ios::binary);
    if (bytes)
        out.write(static_cast<const char *>(data), bytes);
    out.close();
}
void Audit::masks(const Photo &view, const cv::Mat &paint, const cv::Mat &cover, V tone) {
    if (trace().empty())
        return;
    for (auto [name, mask] : {std::pair{"paint-", paint}, std::pair{"fringe-", cover}}) {
        require(mask.isContinuous(), "non-contiguous paired mask");
        capture(name + view.name, mask.data, mask.total() * mask.elemSize());
    }
    capture("tone-" + view.name, tone.data(), sizeof(V));
}
void Audit::payload(const std::string &stem, const Bundles &bundles, int vertices, int elements,
                    const float *xyz, const float *normal, const float *uv, const float *color,
                    const uint32_t *indices) {
    if (auto root = trace(); !root.empty()) {
        std::ofstream f;
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.open(root / "comb" / (stem + "-pack"));
        auto digest = [&](const void *data, size_t words) {
            unsigned char sha[32];
            CC_SHA256(data, 4 * words, sha);
            for (auto c : sha)
                f << std::setfill('0') << std::setw(2) << std::hex << int(c);
            f << std::dec << "\n";
        };
        digest(xyz, 3 * vertices);
        digest(normal, 3 * vertices);
        digest(uv, 2 * vertices);
        digest(color, 4 * vertices);
        digest(indices, elements);
        for (auto &b : bundles)
            f << b.count() << " " << b.steps << "\n";
        f.close();
    }
}
void Audit::points(const Bundles &best) {
    for (int i = 0; i < best.size(); i++) {
        const auto &b = best[i];
        raw("points-" + std::to_string(i), b.p.data(), b.p.size() * sizeof(V));
        raw("tint-" + std::to_string(i), b.tint.data(), b.tint.size() * sizeof(V));
        raw("width-" + std::to_string(i), b.width.data(), b.width.size() * sizeof(double));
    }
}
} // namespace hair
