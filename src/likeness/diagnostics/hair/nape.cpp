// Compare the actual packed tubes with the posed pullovers. Never edit the input groom.
#include "hair/packed_clearance.hpp"
#import <Foundation/Foundation.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
namespace {
using namespace hair::packed;
namespace fs = std::filesystem;
using U = uint32_t;
using Words = std::vector<U>;
void need(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

struct Mesh {
    NSMutableDictionary *doc;
    std::array<Words, 5> streams;
    static constexpr int lanes[] = {3, 3, 2, 4, 1};

    explicit Mesh(fs::path file) {
        std::ifstream in(file, std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        U h[5], bin[2];
        in.read((char *)h, sizeof h);
        need(h[0] == 0x46546c67 && h[1] == 2 && h[2] == fs::file_size(file) && h[3] < (1 << 24) &&
                 h[4] == 0x4e4f534a,
             "bad GLB");
        std::string s(h[3], ' ');
        in.read(s.data(), s.size());
        doc = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:s.data() length:s.size()]
                                              options:NSJSONReadingMutableContainers
                                                error:nullptr];
        in.read((char *)bin, sizeof bin);
        NSArray *a = doc[@"accessors"], *views = doc[@"bufferViews"], *meshes = doc[@"meshes"];
        need(bin[1] == 0x004e4942 && size_t(bin[0]) + 28 + s.size() == h[2] && a.count == 5 &&
                 views.count == 5 && meshes.count == 1 && [meshes[0][@"primitives"] count] == 1,
             "expected one pipeline primitive");
        NSDictionary *prim = meshes[0][@"primitives"][0];
        NSArray *names = @[ @"POSITION", @"NORMAL", @"TEXCOORD_0", @"COLOR_0" ];
        size_t pos = 0;
        for (int j = 0; j < 5; ++j) {
            NSDictionary *v = views[j], *attr = a[j];
            NSNumber *key = j < 4 ? prim[@"attributes"][names[j]] : prim[@"indices"];
            size_t bytes = [v[@"byteLength"] unsignedIntegerValue];
            need(key && key.intValue == j && [attr[@"bufferView"] intValue] == j &&
                     ![attr[@"byteOffset"] intValue] && ![v[@"byteStride"] intValue] &&
                     ![v[@"buffer"] intValue] &&
                     [attr[@"componentType"] intValue] == (j == 4 ? 5125 : 5126) &&
                     [v[@"byteOffset"] unsignedIntegerValue] == pos && bytes && bytes <= bin[0] - pos &&
                     bytes == 4 * lanes[j] * [attr[@"count"] unsignedIntegerValue] &&
                     (j == 4 || [attr[@"count"] isEqual:a[0][@"count"]]),
                 "unsupported GLB stream");
            streams[j].resize(bytes / 4);
            in.read((char *)streams[j].data(), bytes);
            pos += bytes;
        }
        need(pos == bin[0], "unexpected stream tail");
    }
    std::vector<float> xyz() const {
        std::vector<float> p(streams[0].size());
        memcpy(p.data(), streams[0].data(), p.size() * 4);
        return p;
    }
    std::vector<Triangle> garment() const {
        std::vector<Triangle> out;
        auto p = xyz();
        auto point = [&](size_t i) {
            i *= 3;
            return hair::packed::Point{100. * p.at(i), 100. * p.at(i + 2), 100. * p.at(i + 1)};
        };
        auto &f = streams[4];
        for (size_t i = 0; i < f.size(); i += 3)
            out.push_back({point(f.at(i + 2)), point(f.at(i + 1)), point(f[i])});
        return out;
    }
    Words starts() const {
        Words start{0};
        U next = 0;
        for (size_t i = 0; i < streams[4].size(); i += 18) {
            U r = streams[4].at(i + 2) / 3;
            if (r != next)
                start.push_back(r);
            next = r + 1;
        }
        start.push_back(streams[0].size() / 9);
        return start;
    }
    void filter(const Words &start, const std::vector<bool> &drop) {
        std::array<Words, 5> kept;
        for (size_t i = 0; i < drop.size(); ++i)
            if (!drop[i]) {
                U offset = 3 * start[i] - kept[0].size() / 3;
                for (int j = 0; j < 4; j++) {
                    auto b = streams[j].begin();
                    kept[j].insert(kept[j].end(), b + 3 * lanes[j] * start[i],
                                   b + 3 * lanes[j] * start[i + 1]);
                }
                for (size_t j = 18 * (start[i] - i); j < 18 * (start[i + 1] - i - 1); ++j)
                    kept[4].push_back(streams[4][j] - offset);
            }
        streams.swap(kept);
    }
    void save(fs::path file) {
        NSArray *a = doc[@"accessors"], *views = doc[@"bufferViews"];
        U bytes = 0;
        for (int j = 0; j < 5; j++) {
            NSMutableDictionary *v = views[j], *attr = a[j];
            attr[@"count"] = @(streams[j].size() / lanes[j]);
            v[@"byteOffset"] = @(bytes);
            v[@"byteLength"] = @(streams[j].size() * 4);
            bytes += streams[j].size() * 4;
        }
        NSMutableDictionary *pos = a[0], *buf = doc[@"buffers"][0];
        buf[@"byteLength"] = @(bytes);
        auto p = xyz();
        NSMutableArray *lo = [NSMutableArray array], *hi = [NSMutableArray array];
        for (int c = 0; c < 3; c++) {
            double l = INFINITY, h = -INFINITY;
            for (size_t i = c; i < p.size(); i += 3) {
                l = std::min(l, double(p[i]));
                h = std::max(h, double(p[i]));
            }
            [lo addObject:@(l)];
            [hi addObject:@(h)];
        }
        pos[@"min"] = lo;
        pos[@"max"] = hi;
        NSData *json =
            [NSJSONSerialization dataWithJSONObject:doc options:NSJSONWritingSortedKeys error:nullptr];
        need(json != nil, "invalid header");
        std::string s((const char *)json.bytes, json.length);
        while (s.size() % 4)
            s += ' ';
        U h[] = {0x46546c67, 2, U(28 + s.size() + bytes), U(s.size()), 0x4e4f534a},
          bin[] = {bytes, 0x004e4942};
        std::ofstream out(file, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write((char *)h, sizeof h).write(s.data(), s.size()).write((char *)bin, sizeof bin);
        for (auto &b : streams)
            out.write((char *)b.data(), b.size() * 4);
        out.close();
    }
};
} // namespace
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            need(argc == 3 || argc == 4, "usage: nape_check HAIR PULLOVERS [NEW_OUTPUT]");
            auto begin = std::chrono::steady_clock::now();
            std::vector<Mesh> hair;
            std::vector<Verifier> checks;
            Words start;
            std::vector<bool> drop;
            std::vector<std::string> suffixes{"", "_front", "_side"};
            for (auto &s : suffixes) {
                auto &m = hair.emplace_back(fs::path(argv[1]) / ("Nape" + s + ".glb"));
                if (start.empty()) {
                    start = m.starts();
                    drop.resize(start.size() - 1);
                }
                need(m.starts() == start && m.streams[4] == hair.front().streams[4] &&
                         m.streams[2] == hair.front().streams[2] && m.streams[3] == hair.front().streams[3],
                     "pose identity mismatch");
                auto barrier = Mesh(fs::path(argv[2]) / ("Pullover" + s + ".glb")).garment();
                auto &check = checks.emplace_back(barrier);
                auto r = check.inspect(m.xyz(), m.streams[4], start);
                std::cout << "Nape" << s << " contacts " << r.rejected << " of " << drop.size() << "\n";
                for (size_t i = 0; i < drop.size(); i++)
                    if (r.flags[i]) {
                        std::cout << "  strand " << i << " flags " << int(r.flags[i]) << "\n";
                        drop[i] = true;
                    }
            }
            auto hits = std::count(drop.begin(), drop.end(), true);
            std::cout << "union " << hits << " across three poses\n";
            if (argc == 4 && hits) {
                need(hits < drop.size(), "no strands left");
                for (size_t i = 0; i < hair.size(); i++) {
                    auto &m = hair[i];
                    m.filter(start, drop);
                    checks[i].verify(m.xyz(), m.streams[4], m.starts());
                }
                need(fs::create_directory(argv[3]), "use a new output folder");
                for (size_t i = 0; i < hair.size(); i++)
                    hair[i].save(fs::path(argv[3]) / ("Nape" + suffixes[i] + ".glb"));
            }
            std::cout << "nape.clearance "
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
                      << " s\n";
            return hits && argc == 3 ? 2 : 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
}
