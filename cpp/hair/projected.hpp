#pragma once
#include "hair/ground.hpp"
#include <fstream>
namespace hair::projection {
using namespace cv;
namespace fs = std::filesystem;
constexpr int samples = 4;
struct Geometry {
    Mesh mesh;
    D points;
};

// Only the tightly packed triangle primitives written by the groom exporters.
template <class Visit> inline NSDictionary *primitives(const Path &file, Visit visit) {
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t header[5]{};
    in.read(reinterpret_cast<char *>(header), sizeof header);
    require(header[0] == 0x46546c67 && header[1] == 2 && header[2] == fs::file_size(file) &&
                header[3] < 1 << 24 && header[4] == 0x4e4f534a,
            "expected glTF 2.0 mesh");
    std::string json(header[3], ' ');
    in.read(json.data(), json.size());
    auto data = [NSData dataWithBytes:json.data() length:json.size()];
    NSDictionary *doc = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    uint32_t bin[2]{};
    in.read(reinterpret_cast<char *>(bin), sizeof bin);
    auto base = in.tellg();
    require(doc && bin[1] == 0x004e4942 && size_t(base) + bin[0] == header[2], "invalid glTF buffer");
    auto fetch = [&](NSNumber *number, int type, int size, auto &values) {
        NSArray *accessors = doc[@"accessors"], *views = doc[@"bufferViews"];
        require(number && number.unsignedIntegerValue < accessors.count, "missing accessor");
        NSDictionary *a = accessors[number.unsignedIntegerValue];
        size_t index = [a[@"bufferView"] unsignedIntegerValue];
        require(index < views.count && [a[@"componentType"] intValue] == type, "wrong attribute type");
        NSDictionary *v = views[index];
        size_t start = [v[@"byteOffset"] unsignedIntegerValue],
               bytes = [v[@"byteLength"] unsignedIntegerValue];
        require(start <= bin[0] && bytes <= bin[0] - start && bytes > 0 && bytes % (4 * size) == 0 &&
                    bytes / (4 * size) == [a[@"count"] unsignedIntegerValue] &&
                    ![a[@"byteOffset"] intValue] && ![v[@"byteStride"] intValue] && ![v[@"buffer"] intValue],
                "unexpected strand layout");
        values.resize(bytes / 4);
        in.seekg(base + std::streamoff(start));
        in.read(reinterpret_cast<char *>(values.data()), bytes);
    };
    int count = 0;
    for (NSDictionary *mesh in doc[@"meshes"])
        for (NSDictionary *prim in mesh[@"primitives"]) {
            F xyz;
            I faces;
            fetch(prim[@"attributes"][@"POSITION"], 5126, 3, xyz);
            fetch(prim[@"indices"], 5125, 1, faces);
            visit(xyz, faces);
            ++count;
        }
    require(count > 0, "no strand geometry");
    return doc;
}

inline NSDictionary *add(Geometry &g, const Stand &stand, const Path &file) {
    return primitives(file, [&](const F &xyz, const I &faces) {
        int offset = int(g.points.size() / 3);
        require(faces.size() % 3 == 0 && xyz.size() / 3 < INT_MAX - offset, "invalid strand primitive");
        for (int id : faces) {
            require(size_t(id) < xyz.size() / 3, "invalid hair vertex");
            g.mesh.faces.push_back(offset + id);
        }
        for (size_t i = 0; i < xyz.size(); i += 3) {
            V world{100. * xyz[i], 100. * xyz[i + 2], 100. * xyz[i + 1]};
            for (int j = 0; j < 3; ++j)
                g.points.push_back(dot(world - stand.end, stand.turn[j]) / stand.scale + stand.start[j]);
        }
    });
}
struct Maps {
    Mat cover, depth;
};
inline Maps project_mesh(const StageContext &ctx, const Photo &v, const Stand &stand, const Path &root,
                         const std::string &span = "diagnostics.locks.") {
    auto start = Clock::now();
    Geometry g;
    add(g, stand, root / "Hair.glb");
    add(g, stand, root / ("Nape_" + v.name + ".glb"));
    require(!g.mesh.faces.empty(), "no packed geometry");
    auto camera = v.cam;
    require(int64_t(v.w) * v.h * samples * samples <= 96000000, "oversized review grid");
    camera.width *= samples;
    camera.height *= samples;
    camera.zoom *= samples;
    for (auto &a : camera.mid)
        a = (a + .5) * samples - .5;
    D z;
    match::raster(ctx, camera, g.mesh, g.points, z);
    Mat coverage = Mat::zeros(v.h, v.w, CV_32F), depth = coverage.clone();
    for (int y = 0; y < v.h; ++y)
        for (int x = 0; x < v.w; ++x) {
            double sum = 0;
            int count = 0;
            for (int j = 0; j < samples; ++j)
                for (int i = 0; i < samples; ++i) {
                    double d = z[(samples * y + j) * camera.width + samples * x + i];
                    if (d < v.far.at<double>(y, x) && d < 1e4) {
                        sum += d;
                        ++count;
                    }
                }
            coverage.at<float>(y, x) = float(count) / (samples * samples);
            if (count)
                depth.at<float>(y, x) = sum / count;
        }
    event(ctx, span + v.name, start);
    return {coverage, depth};
}
} // namespace hair::projection
