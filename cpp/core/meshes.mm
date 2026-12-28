// Read ordered metadata and immutable head presets and project source topology.
#include "scene.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>
#include <unordered_map>
namespace match {
namespace fs = std::filesystem;
using F = std::vector<float>;
using I = std::vector<int>;
// Foundation validates and decodes the document. Recover only top-level
// member order from its UTF-8 bytes for ordered camera diagnostic rows.
NSDictionary *ordered_json(const fs::path &path, NSMutableArray<NSString *> *keys) {
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    require(data.length > 0 && !keys.count, "missing ordered JSON");
    id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
    require([object isKindOfClass:NSDictionary.class], "invalid ordered JSON");
    NSDictionary *doc = object;
    auto bytes = static_cast<const char *>(data.bytes);
    size_t n = data.length;
    int depth = 0;
    for (size_t i = 0; i < n; i++) {
        char c = bytes[i];
        if (c == '{' || c == '[')
            ++depth;
        else if (c == '}' || c == ']')
            --depth;
        else if (c == '"') {
            size_t begin = i;
            while (++i < n && bytes[i] != '"')
                if (bytes[i] == '\\')
                    ++i;
            require(i < n, "unfinished JSON string");
            if (depth != 1)
                continue;
            size_t j = i + 1;
            while (j < n && std::isspace(static_cast<unsigned char>(bytes[j])))
                ++j;
            if (j < n && bytes[j] == ':') {
                NSData *token = [NSData dataWithBytes:bytes + begin length:i + 1 - begin];
                NSString *key = [NSJSONSerialization JSONObjectWithData:token
                                                                options:NSJSONReadingFragmentsAllowed
                                                                  error:nullptr];
                require(key && doc[key], "invalid document key");
                [keys addObject:key];
            }
        }
    }
    require(keys.count == doc.count, "duplicate keys or unsupported JSON encoding");
    return doc;
}

D read_head(const fs::path &path, size_t count) {
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    auto bytes = static_cast<const unsigned char *>(data.bytes);
    require(data.length >= 12 && !std::memcmp(bytes, "\x93NUMPY", 6) && bytes[6] >= 1 && bytes[6] <= 3 &&
                bytes[7] == 0,
            "expected a NumPy head mesh");
    size_t offset = bytes[6] == 1 ? 10 : 12;
    size_t length = 0;
    for (size_t i = 8; i < offset; ++i)
        length |= size_t(bytes[i]) << (8 * (i - 8));
    require(length <= 65536 && offset + length <= data.length, "truncated head header");
    std::string header(reinterpret_cast<const char *>(bytes + offset), length);
    std::erase(header, ' ');
    bool fp64 = header.find("'descr':'<f8'") != std::string::npos;
    require((fp64 || header.find("'descr':'<f4'") != std::string::npos) &&
                header.find("'fortran_order':False") != std::string::npos &&
                header.find("'shape':(" + std::to_string(count / 3) + ",3)") != std::string::npos &&
                data.length == offset + length + count * (fp64 ? 8 : 4),
            "wrong head format or vertex count");
    D p(count);
    const unsigned char *start = bytes + offset + length;
    if (fp64)
        std::memcpy(p.data(), start, count * 8);
    else
        for (size_t i = 0; i < count; ++i) {
            float f;
            std::memcpy(&f, start + 4 * i, 4);
            p[i] = f;
        }
    return p;
}
template <class T> static std::vector<T> binary(const fs::path &file) {
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    auto bytes = stream.tellg();
    require(bytes > 0 && bytes <= 512 * 1024 * 1024 && size_t(bytes) % sizeof(T) == 0,
            "missing or malformed geometry");
    std::vector<T> out(size_t(bytes) / sizeof(T));
    require(bool(stream.seekg(0).read(reinterpret_cast<char *>(out.data()), bytes)), "truncated geometry");
    return out;
}
I mirror(const D &p) {
    require(p.size() % 3 == 0 && p.size() <= INT32_MAX, "bad mirror input");
    I ids(p.size() / 3);
    if (!ids.empty())
        check(ll_mirror(int(ids.size()), p.data(), ids.data()));
    return ids;
}

Mesh heads(const fs::path &path, bool whole, Presets *basis) {
    // Preserve full topology and source positions only for shape fitting.
    Mesh m;
    std::vector<fs::path> presets;
    for (const auto &f : fs::directory_iterator(path)) {
        const auto name = f.path().filename().string();
        if (name.front() >= 'A' && name.front() <= 'Z' && f.path().extension() == ".bin")
            presets.push_back(f.path());
    }
    std::sort(presets.begin(), presets.end());
    require(!presets.empty(), "no head presets");
    D raw;
    for (auto &file : presets) {
        auto p = binary<float>(file);
        if (raw.empty())
            raw.resize(p.size());
        require(p.size() == raw.size() && p.size() % 3 == 0, "inconsistent head preset");
        for (size_t i = 0; i < p.size(); ++i)
            raw[i] += p[i];
        if (basis)
            basis->points.push_back(std::move(p));
    }
    for (double &x : raw)
        x /= presets.size();
    auto ids = mirror(raw);
    m.mean.resize(raw.size());
    for (size_t i = 0; i < ids.size(); ++i)
        for (int j = 0; j < 3; ++j)
            m.mean[3 * i + j] = .5 * (raw[3 * i + j] + (j ? 1 : -1) * raw[3 * ids[i] + j]);
    if (basis)
        basis->twins = std::move(ids);
    if (whole)
        m.twins = mirror(m.mean);
    auto append = [&](const std::string &part, bool body) {
        auto faces = binary<int>(path / (part + "_faces.bin"));
        auto kinds = binary<int>(path / (part + "_kinds.bin"));
        auto uv = binary<float>(path / (part + "_uv.bin"));
        require(faces.size() == 3 * kinds.size() && uv.size() == 2 * faces.size(),
                "inconsistent triangle count");
        for (size_t i = 0; i < kinds.size(); i++) {
            int k = kinds[i];
            if (!basis && !body && k != 0 && k != 3 && k != 4)
                continue;
            m.kinds.push_back(body ? 10 : k);
            for (int j = 0; j < 3; j++) {
                auto a = 3 * i + j;
                require(faces[a] >= 0 &&
                            (body ? faces[a] < INT32_MAX / 3 : int(m.mean.size() / 3) > faces[a]),
                        "invalid mesh index");
                m.faces.push_back(faces[a] + (body ? int(m.mean.size() / 3) : 0));
                require(std::isfinite(uv[2 * a]) && std::isfinite(uv[2 * a + 1]), "invalid UV");
                m.uv.push_back(uv[2 * a] - (body ? 1.f : 0.f));
                m.uv.push_back(uv[2 * a + 1]);
            }
        }
    };
    append("head", false);
    if (whole)
        append("body", true);
    return m;
}
void raster(const StageContext &ctx, const Camera &cam, const Mesh &mesh, const D &p, D &depth,
            std::vector<int64_t> *face, D *weight) {
    auto t = Clock::now();
    D xy, z;
    project(cam, p, xy, z);
    D triangles(mesh.faces.size() * 2), d(mesh.faces.size());
    for (size_t i = 0; i < mesh.faces.size(); ++i) {
        auto v = mesh.faces[i];
        require(size_t(v) < z.size(), "projection index outside mesh");
        triangles[2 * i] = xy[2 * v];
        triangles[2 * i + 1] = xy[2 * v + 1];
        d[i] = z[v];
    }
    I order(mesh.faces.size() / 3);
    std::iota(order.begin(), order.end(), 0);
    int size = cam.width * cam.height;
    depth.resize(size);
    if (face)
        face->resize(size);
    if (weight)
        weight->resize(size * 3);
    note(ctx, "project", t);
    Timing timing{};
    check(ll_raster(ctx.device, ctx.library.c_str(), int(order.size()), cam.width, cam.height, 0,
                    triangles.data(), d.data(), order.data(), face ? face->data() : nullptr,
                    weight ? weight->data() : nullptr, depth.data(), &timing));
    ctx.record("raster", timing);
}
} // namespace match
