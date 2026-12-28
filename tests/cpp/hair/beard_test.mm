// Synthetic fitted chin with known projection, pigment, jaw motion and occlusion.
#include "hair/beard.hpp"
#include "hair/traits.hpp"
#include "core/transfer.hpp"
#include <iostream>

namespace {
using namespace hair;
void exercise() {
    // Parallel front and rear faces give the orientation routine a known outside.
    Mesh mesh;
    mesh.mean = {-2, 10, 168, 0, 10, 172, 2, 10, 168, -2, 8, 168, 0, 8, 172, 2, 8, 168};
    mesh.faces = {0, 1, 2, 3, 5, 4};
    mesh.kinds = {0, 0};
    mesh.twins = {2, 1, 0, 5, 4, 3};
    mesh.uv = {.5f, .5f, .5f, .5f, .5f, .5f, .1f, .1f, .1f, .1f, .1f, .1f};
    Camera camera{160, 160, 4000, {80, 80}, {0, 210, 170}, {1, 0, 0, 0, 0, -1, 0, -1, 0}};
    cv::Mat room(160, 160, CV_64F, cv::Scalar(4)), depth(160, 160, CV_64F, cv::Scalar(200));
    cv::Mat image(160, 160, CV_64FC3, cv::Scalar(.1, .1, .1));
    D posed = mesh.mean;
    beard::View front{camera, posed, image, depth};
    require(beard::profile_reach(front).empty(), "front mistaken for profile");
    {
        Camera profile{160, 160, 4000, {80, 80}, {200, 6, 172}, {0,-1,0, 0,0,-1, -1,0,0}};
        cv::Mat z(160, 160, CV_64F, cv::Scalar(1e5));
        z.colRange(80, 160).setTo(200.);
        cv::Mat wall(160, 160, CV_64FC3, cv::Scalar::all(.3));
        wall(cv::Rect(70, 40, 10, 10)).setTo(cv::Scalar::all(.03));
        wall(cv::Rect(70, 60, 8, 10)).setTo(cv::Scalar::all(.03));
        auto reach = beard::profile_reach({profile, posed, wall, z});
        require(reach[45] == .5 && !reach[65] && !reach[80], "incorrect contiguous profile reach");
        I edge;
        beard::View side{profile, posed, wall, z};
        auto spans = beard::profile_reach(side, &edge);
        auto adjust = [&](V p) { return beard::tip_adjustment(side, edge, spans, p, 1., .5); };
        require(std::abs(adjust({74,45,200}) - .20) < 1e-9, "recessed tip did not reach the silhouette");
        require(std::abs(adjust({68,45,200}) + .10) < 1e-9, "projecting tip did not retreat");
        require(!adjust({74,65,200}) && !adjust({74,1,200}) && !adjust({112,45,200}),
                "unsupported tip changed depth");
        profile.axes[1] = 1;
        cv::flip(z, z, 1);
        cv::flip(wall, wall, 1);
        require(beard::profile_reach({profile, posed, wall, z}) == reach, "mirrored reach changed");
        spans = beard::profile_reach(side, &edge);
        require(std::abs(adjust({85,45,200}) - .20) < 1e-9, "mirrored tip moved differently");
    }
    FibreTraits traits;
    traits.enabled = true;
    traits.pattern = "coily";
    traits.thickness = "coarse";
    traits.curl_class = 7;
    traits.diameter_um = 105;
    auto grow = [&](double scale = 1.) {
        return beard::grow(mesh, mesh.mean, {&front, 1}, room, traits, scale);
    };
    require(!grow().count(), "smooth skin became a beard");
    auto ridges = [&](bool neutral) {
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x) {
                double c = srgb::linear(x % 4 < 2 ? 190 : 24);
                image.at<cv::Vec3d>(y, x) = {c, c, neutral ? c : srgb::linear(8)};
            }
    };
    ridges(true);
    auto silver = [](const Bundle &b) {
        return std::count_if(b.tint.begin(), b.tint.end(), [](V c) { return c[0] > .3; });
    };
    const auto first = grow(), repeat = grow();
    require(first.p == repeat.p && first.width == repeat.width && first.tint == repeat.tint,
            "unstable facial growth");
    require(first.count() == 8 * 145 && silver(first) > first.count() / 2 && silver(first) < first.count(),
            "silver ridges did not provide measured density and mixed pigment");
    auto scaled = grow(.5);
    require(scaled.count() == first.count(), "scale changed the measured follicle count");
    for (int i = 0; i < first.count(); ++i) {
        double microns = first.width[i] * 10000 * 3 * std::sin(hair::pi / 3) / hair::pi;
        require(microns >= 105 * .77 && microns <= 105 * 1.23, "incorrect triangular tube width");
        require(first.width[i] * 2 == scaled.width[i], "measured diameter changed with head scale");
        for (int j = 0; j < first.steps; ++j)
            require(first.p[i * first.steps + j][1] > 10 + first.width[i] * .5,
                    "coil pierced its follicle plane");
    }
    traits.pattern = "straight";
    auto straight = grow();
    require(first.p != straight.p && straight.count() == first.count(), "curl pattern ignored");
    traits.adaptive_length = true;
    auto stubble = grow();
    require(stubble.count() == straight.count(), "adaptive length changed follicle density");
    for (int i = 0; i < straight.count(); ++i) {
        auto span = [&](const Bundle &b) {
            return length(b.p[(i+1)*b.steps-1] - b.p[i*b.steps]);
        };
        require(span(stubble) < .30*span(straight), "dot texture grew long beard fibres");
    }
    traits.adaptive_length = false;
    ridges(false);
    auto warm = grow();
    require(warm.count() > 0 && warm.count() < first.count() / 2 && !silver(warm),
            "warm skin ridges read as silver");
    traits.gray_ratio = 1.;
    traits.gray_distribution = "uniform";
    auto white = grow();
    require(white.p == warm.p && silver(white) == warm.count(), "pigment override changed the curls");
    traits.gray_ratio = 0.;
    ridges(true);
    room.colRange(75, 86).setTo(0.);
    auto guarded = grow();
    require(guarded.count() > 0 && guarded.count() < first.count(), "feature guard was ignored");
    for (auto p : guarded.p)
        require(Photo::read(room, seen(camera, p)) > .02, "strand entered a protected feature");
    room.setTo(4.);
    depth.setTo(199.);
    require(!grow().count(), "occluded beard measured");
    cv::Mat lateral(160, 160, CV_64F, cv::Scalar(200));
    // The profile sees only one cheek. Its measured counterpart supports the other.
    lateral.colRange(82, 160).setTo(199.);
    D side = posed;
    std::array<beard::View, 2> views{front, beard::View{camera, side, image, lateral}};
    require(beard::grow(mesh, mesh.mean, views, room, traits, 1).count() == first.count(),
            "profile evidence lost");
    for (size_t i = 0; i < side.size(); i += 3)
        side[i] += .031;
    require(!beard::grow(mesh, mesh.mean, views, room, traits, 1).count(),
            "moving jaw retained static fibres");
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            exercise();
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
}
