// Verify joined coil and core counts, attributes and GLB winding across partial groups.
#include "hair/distribution.hpp"
#include <iostream>
using namespace hair;
namespace {
Bundle strands(int n, double shade) {
    Bundle b(7, n);
    for (int i = 0; i < n; i++) {
        b.width[i] = .009;
        b.tint[i] = {shade, shade, shade};
        for (int j = 0; j < b.steps; j++)
            b.p[i * b.steps + j] = {double(i), shade, j * .2};
    }
    return b;
}

void check_glb(const Path &file, int count, int steps, const D &roughness) {
    std::ifstream input(file, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t header[5];
    input.read(reinterpret_cast<char *>(header), sizeof header);
    require(header[0] == 0x46546C67 && header[2] == std::filesystem::file_size(file), "invalid GLB size");
    std::vector<char> text(header[3]);
    input.read(text.data(), text.size());
    auto data = [NSData dataWithBytes:text.data() length:text.size()];
    NSDictionary *doc = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    NSArray *access = doc[@"accessors"];
    int vertices = count * steps * 3, length = count * (steps - 1) * 18;
    for (int i = 0; i < 5; i++)
        require([access[i][@"count"] intValue] == (i == 4 ? length : vertices), "invalid GLB accessor");
    std::vector<uint32_t> indices(length);
    F colours(4 * vertices);
    input.seekg(-std::streamoff(length * sizeof(uint32_t) + colours.size() * sizeof(float)), std::ios::end);
    input.read(reinterpret_cast<char *>(colours.data()), colours.size() * sizeof(float));
    for (int i = 0; i < vertices; ++i) {
        double floor = roughness.empty() ? 0 : roughness.at(i / (3 * steps));
        require(colours[4 * i + 3] == float(1 - floor), "wrong GLB fibre roughness");
    }
    input.read(reinterpret_cast<char *>(indices.data()), length * sizeof(uint32_t));
    size_t index = 0;
    for (int i = 0; i < count; i++)
        for (int j = 0; j < steps - 1; j++)
            for (int side = 0; side < 3; side++) {
                uint32_t base = 3 * (i * steps + j), a = base + side, b = base + (side + 1) % 3;
                for (auto k : {b, a + 3, a, b + 3, a + 3, b})
                    require(indices.at(index++) == k && k < vertices, "bad winding");
            }
}

void test(const Path &file) {
    StageContext ctx{"join", file.parent_path(), 0, "", [](const std::string &, const Timing &) {}};
    NSArray *zero = @[ @0, @0, @0 ];
    Stand stand(@{
        @"scale" : @1,
        @"start" : zero,
        @"end" : zero,
        @"turn" : @[ @[ @1, @0, @0 ], @[ @0, @1, @0 ], @[ @0, @0, @1 ] ]
    });
    for (auto [a, b] : {std::pair{0, 0}, {0, 127}, {127, 0}, {2, 3}, {64, 65}, {95, 162}, {4500, 8500}}) {
        Bundle joined = strands(a, .25);
        auto other = strands(b, .5);
        other.roughness.assign(b, .62);
        joined.join(other);
        require(joined.count() == a + b && joined.width.size() == a + b && joined.tint.size() == a + b,
                "missing joined attributes");
        for (int i = 0; i < joined.count(); i++) {
            require(joined.tint.at(i)[0] == (i < a ? .25 : .5), "wrong tint order");
            if (b)
                require(joined.roughness.at(i) == (i < a ? 0 : .62), "wrong roughness order");
            joined.width[i] *= 1.2;
            joined.tint[i][1] *= .75;
        }
        if (a + b) {
            int triangles = hair::write(ctx, file, {joined}, stand);
            require(triangles == 6 * (a + b) * (joined.steps - 1), "incorrect triangle count");
            check_glb(file, a + b, joined.steps, joined.roughness);
        }
    }
    auto malformed = strands(1, .4);
    malformed.tint.clear();
    for (auto &other : {malformed, Bundle(10, 1)}) {
        bool rejected = false;
        try {
            strands(3, .25).join(other);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "incompatible bundle accepted");
    }
}
}
int main() try {
    @autoreleasepool {
        auto base = std::filesystem::temp_directory_path() / [[NSUUID UUID] UUIDString].UTF8String;
        require(std::filesystem::create_directory(base), "cannot create scratch folder");
        try {
            test(base / "Joined.glb");
        } catch (...) {
            std::filesystem::remove_all(base);
            throw;
        }
        std::filesystem::remove_all(base);
    }
    std::cout << "strand joins, GLB attributes and winding OK\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
