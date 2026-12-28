// Compare unlit rear scalp with projected neutral hair and nape at the same camera.
#include "hair/projected.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
using namespace hair;
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 5)
            return 2;
        Path home = argv[1], out = argv[2], review = argv[3];
        require(std::filesystem::create_directories(out), "choose a fresh rear diagnostic folder");
        StageContext ctx{home.filename().string(), home, 0, "", [](auto &, const Timing &) {}};
        auto mesh = match::heads("models/heads", false);
        auto stand = fitted_stand(home / "shape");
        auto data = skin::read_data(home / "shape/worn.bin");
        auto p = (const float *)data.bytes;
        require(data.length == mesh.mean.size() * 4, "bad head");
        D points;
        for (size_t i = 0; i < mesh.mean.size(); i += 3) {
            V d = V{p[i], p[i + 1], p[i + 2]} - stand.end;
            for (int j = 0; j < 3; ++j)
                points.push_back(dot(d, stand.turn[j]) / stand.scale + stand.start[j]);
        }
        auto cam = match::camera(@{
            @"size" : @[ @1200, @1440 ],
            @"mid" : @[ @599.5, @719.5 ],
            @"zoom" : @9100,
            @"at" : @[ @0, @(-210), @(178) ],
            @"yaw" : @180
        });
        D depth, w;
        std::vector<int64_t> face;
        match::raster(ctx, cam, mesh, points, depth, &face, &w);
        cv::Mat uv(cam.height, cam.width, CV_32FC2, cv::Scalar(-1, -1));
        for (size_t i = 0; i < face.size(); i++)
            if (face[i] >= 0) {
                auto &q = uv.ptr<cv::Vec2f>()[i];
                q = {0, 0};
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 2; ++k)
                        q[k] += mesh.uv[6 * face[i] + 2 * j + k] * w[i * 3 + j];
            }
        std::vector<cv::Mat> frames;
        std::vector<Path> textures{home / "light/skin.png"};
        Path packaged = review / "Unreal/Textures/00_skin.png";
        if (std::filesystem::exists(packaged))
            textures.push_back(packaged);
        else
            puts("No packaged texture. Showing working skin and geometry only.");
        for (const Path &file : textures) {
            auto tex = cv::imread(file.string());
            require(!tex.empty(), "missing texture");
            cv::Mat view;
            cv::remap(tex, view, uv * tex.rows - cv::Scalar(.5, .5), cv::Mat(), cv::INTER_LINEAR,
                      cv::BORDER_CONSTANT, {112, 112, 112});
            frames.push_back(view);
        }
        cv::Mat mask(cam.height, cam.width, CV_8UC3, cv::Scalar(112, 112, 112));
        for (size_t i = 0; i < face.size(); i++)
            if (face[i] >= 0)
                mask.ptr<cv::Vec3b>()[i] = {50, 150, 245};
        for (std::string name : {"Hair.glb", "Nape.glb"}) {
            projection::Geometry g;
            projection::add(g, stand, home / "hair" / name);
            D z;
            match::raster(ctx, cam, g.mesh, g.points, z);
            for (size_t i = 0; i < z.size(); i++)
                if (z[i] < depth[i] && z[i] < 1e4) {
                    mask.ptr<cv::Vec3b>()[i] =
                        name == "Hair.glb" ? cv::Vec3b(50, 32, 17) : cv::Vec3b(195, 155, 35);
                    depth[i] = z[i];
                }
        }
        Ground ground(ctx, true);
        double sum = 0, count = 0, seen = 0, eligible = 0;
        for (size_t i = 0; i < ground.p.size(); ++i) {
            auto root = ground.p[i];
            if (std::abs(root[0]) > 1.5 || root[1] > 0 || root[2] < 181 || root[2] > 186)
                continue;
            sum += ground.cover[i];
            count++;
            eligible += ground.cover[i] > .97;
            for (int j = 0; j < ground.views.size(); ++j)
                seen += ground.views[j].sees(ground.held[j].first[i], ground.held[j].second[i]) > .05;
        }
        require(count > 0, "no samples at the rear crown");
        printf("rear sites %.0f mean %.5f above_0.97 %.0f direct observations %.0f\n", count, sum / count,
               eligible, seen);
        frames.push_back(mask);
        cv::Mat page, small;
        cv::hconcat(frames, page);
        cv::resize(page, small, {}, 1. / 3, 1. / 3, cv::INTER_AREA);
        return !cv::imwrite((out / "rear.png").string(), small);
    }
}
