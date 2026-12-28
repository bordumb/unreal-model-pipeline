// Feed raw linear pixels to the production matte and export full-precision test results.
#include "photos/matte.hpp"
#include <fstream>
#include <iostream>
#include <map>

using namespace std;

int main(int argc, char **argv) try {
    @autoreleasepool {
        require(argc == 3, "usage: matte_tests DEVICE REPEATS");
        auto data = [NSData dataWithContentsOfFile:@"input.json"];
        NSDictionary *job = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
        require(job, "missing input metadata");
        int w = [job[@"w"] intValue], h = [job[@"h"] intValue], repeats = stoi(argv[2]);
        require(w > 0 && w <= 16384 && h > 0 && h <= 16384 && repeats > 0, "invalid probe dimensions");
        double near = [job[@"near"] doubleValue];
        vector<double> rgb(3 * w * h);
        vector<unsigned char> area(w * h);
        require(bool(ifstream("rgb", ios::binary).read((char *)rgb.data(), sizeof(double) * rgb.size())),
                "missing pixels");
        require(bool(ifstream("area", ios::binary).read((char *)area.data(), area.size())), "missing labels");
        auto library = filesystem::canonical(argv[0]).parent_path() / "kernels.metallib";
        for (int trial = 0; trial < repeats; trial++) {
            map<string, int64_t> costs;
            StageContext ctx{"fixture", ".", stoi(argv[1]), library.string(),
                             [&](const string &name, const Timing &time) {
                                 costs[name] += time.elapsed_ns;
                                 costs["gpu"] += time.gpu_ns;
                             }};
            auto start = Clock::now();
            // Older pinned harnesses omit this field and exercise the legacy groom.
            auto result = photo::matte(ctx, rgb, area, w, h, near, job[@"places"],
                                       [job[@"protect_eyes"] boolValue]);
            auto clean = photo::clean(area, result.cover, w, h, near);
            costs["wall"] = chrono::duration_cast<chrono::nanoseconds>(Clock::now() - start).count();
            for (auto &[name, value] : costs)
                cout << name << "=" << value << " ";
            cout << "\n";
            if (trial + 1 == repeats) {
                ofstream out("result", ios::binary);
                out.write((const char *)result.cover.data(), sizeof(float) * result.cover.size());
                out.write((const char *)result.bare.data(), sizeof(float) * result.bare.size());
                out.write((const char *)clean.data(), clean.size());
                out.close();
                require(bool(out), "failed to save result");
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 2;
}
