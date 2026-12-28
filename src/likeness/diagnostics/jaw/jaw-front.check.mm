// Compare the frontal mandibular border inside the neck silhouette as well as
// against the wall.
#include "../shared/review.hpp"
#include "shape/front_jaw.hpp"
#include <array>

namespace {
using namespace studio_review;
using namespace front_jaw;
void self_test() {
    check(persistent_gap(false, 80, 200, 11, 15, 12) && !persistent_gap(true, 80, 200, 11, 15, 12) &&
              !persistent_gap(false, 80, 200, 3, 15, 12) && !persistent_gap(false, 20, 200, 11, 15, 12),
          "inconsistent jaw gap classification");
    std::array<std::vector<double>, 2> outer;
    outer[0].assign(60, 7.);
    check(!beard_wide(outer, 200.), "one-sided gap moved the jaw");
    outer[1].assign(60, 6.);
    check(beard_wide(outer, 200.), "missed excessive beard width");
    Mat plain(100, 200, CV_32F, Scalar(125));
    check(!std::isfinite(wall_edge(plain, 40, -1, 53, 100)), "invented a beard outline");
    plain.colRange(50, 151).setTo(65);
    check(wall_edge(plain, 40, -1, 53, 100) == 50 && wall_edge(plain, 40, 1, 147, 100) == 150,
          "wrong outer beard edges");
    Arc beard;
    beard.marks[33] = {50, 20};
    beard.marks[87] = {150, 20};
    for (int j = 0; j <= 4; ++j) {
        int id = j < 4 ? j + 13 : 2;
        beard.marks[id] = {53., 30. + 10. * j};
        beard.marks[id + 16] = {147., 30. + 10. * j};
    }
    Mat z(plain.size(), CV_64F, Scalar(INFINITY));
    z.colRange(47, 154).setTo(190.);
    auto contour = beard_rows(beard, plain, z);
    check(contour.size() == 80, "missing bilateral outline rows");
    for (auto r : contour)
        check(r.sign * (r.skin - r.photo) == 3, "wrong sign for projected skin");
    plain.rowRange(30, 50).colRange(10, 190).setTo(65);
    check(beard_rows(beard, plain, z).size() == 40, "ears admitted as beard outline");
    Trial trial;
    trial.before.assign(60, 15.);
    trial.after.assign(60, 14.);
    for (auto &band : trial.bands)
        band.assign(20, 12.);
    trial.anchors.resize(60);
    check(trial.supported(200.) && trial.improves(), "missed supported jaw fit");
    trial.peakTilt = 6;
    check(!trial.improves(), "accepted a chin crease");
    trial.peakTilt = 0;
    trial.sideChanged = 1;
    check(!trial.improves(), "changed the profile silhouette");
    trial.sideChanged = 0;
    trial.after.assign(60, 14.6);
    check(!trial.improves(), "accepted a subthreshold improvement");
    trial.bands[0].resize(14);
    check(!trial.supported(200.), "accepted missing left taper support");
    Mat image(64, 64, CV_32F, Scalar(160)), depth(64, 64, CV_64F, Scalar(100));
    Probe p{{31, 30}, {0, 1}, 12};
    check(!std::isfinite(p.visible(image).offset) && !std::isfinite(p.boundary(depth)), "invented edge");
    image.rowRange(33, 64).setTo(100);
    GaussianBlur(image, image, {}, 1.2);
    depth.rowRange(37, 64).setTo(104);
    check(std::abs(p.visible(image).offset - 2.5) < 1 && p.boundary(depth) == 6.5, "missed face over neck");
    depth.rowRange(27, 64).setTo(INFINITY);
    check(p.boundary(depth) == -3.5, "wrong inward sign");
}
struct Band {
    std::vector<double> solved, worn, posed, studio, sourceDrop, studioDrop;
    void report(FileStorage &out, string name) {
        out << name << "{";
        for (auto [key, v] : {std::pair{"solved", &solved},
                              {"worn", &worn},
                              {"posed", &posed},
                              {"studio", &studio},
                              {"source_drop", &sourceDrop},
                              {"studio_drop", &studioDrop}}) {
            out << string(key) + "_count" << int(v->size());
            if (v->size() >= 5)
                out << key << skin::percentile(*v);
        }
        out << "}";
    }
};
bool run(Review &review, const fs::path &folder) {
    auto pair = review.read("front");
    for (auto path : {"shape/head.npy", "shape/worn.npy", "shape/body.bin", "shape/posed_front_head.bin",
                      "shape/posed_front_body.bin", "shape/stands.json", "shape/cameras.json"})
        verify(review.home / path, review.manifest["inputs"][path]);
    auto marks = pair.row["places"]["marks"]["at"];
    check(marks.size() == 106, "missing front landmarks");
    auto mark = [&](int k) { return Point2d(marks[k][0].real(), marks[k][1].real()); };
    Arc probe;
    for (int i = 0; i < 106; i++)
        probe.marks[i] = mark(i);
    const double ipd = probe.ipd();
    check(ipd >= 60 && ipd < pair.source.cols * .7, "bad eye scale");
    StageContext ctx{review.home.filename().string(),
                     review.home,
                     0,
                     "",
                     [](const std::string &, const Timing &) {},
                     {},
                     {},
                     {},
                     {}};
    auto head = match::heads("models/heads", false), mesh = match::heads("models/heads", true);
    skin::Stand stand(skin::json(ctx.home / "shape/stands.json"));
    auto camera = match::camera(skin::json(ctx.home / "shape/cameras.json")[@"front"]);
    check(camera.width == pair.source.cols && camera.height == pair.source.rows, "camera size mismatch");
    auto depth = [&](const match::Mesh &model, const std::vector<double> &points) {
        std::vector<double> z;
        match::raster(ctx, camera, model, points, z);
        return Mat(pair.source.size(), CV_64F, z.data()).clone();
    };
    auto fitted = match::read_head(ctx.home / "shape/head.npy", head.mean.size());
    auto solved = depth(head, fitted);
    auto worn = depth(mesh, stand.person(ctx.home, "", mesh));
    auto posed = depth(mesh, stand.person(ctx.home, "front", mesh));
    Mat a = probe.gray(pair.source, COLOR_BGR2GRAY), b = probe.gray(pair.studio, COLOR_BGR2GRAY);
    Mat photo = pair.source.clone(), render = pair.studio.clone(), overlay = pair.studio * .55;
    std::array<Band, 5> bands;
    bool beard = !review.manifest["inputs"]["hair/Beard.glb"].empty();
    Trial trial;
    Mat candidate = pair.source * .55;
    if (!beard)
        trial.fit(ctx, head, fitted, camera,
                  match::camera(skin::json(ctx.home / "shape/cameras.json")[@"side"]), probe, a, solved);
    std::ofstream log(folder / "samples.csv");
    log << "arc,x,y,normal_x,normal_y,source_px,solved_px,worn_px,posed_px,"
           "studio_px,source_drop,studio_drop\n";
    for (int j = 0; j <= 160; j++) {
        double u = .1 * j;
        auto p = probe(j);
        auto orig = p.visible(a), now = p.visible(b);
        auto first = p.boundary(solved), neutral = p.boundary(worn), final = p.boundary(posed);
        log << u << ',' << p.at.x << ',' << p.at.y << ',' << p.normal.x << ',' << p.normal.y << ','
            << orig.offset << ',' << first << ',' << neutral << ',' << final << ',' << now.offset << ','
            << orig.contrast << ',' << now.contrast << '\n';
        auto dot = [&](Mat &im, double k, Scalar color) {
            if (std::isfinite(k))
                circle(im, p.point(k), 1, color, -1, LINE_AA);
        };
        dot(photo, orig.offset, {115, 255, 65});
        dot(render, now.offset, {10, 180, 255});
        dot(overlay, orig.offset, {115, 255, 65});
        dot(overlay, final, {255, 200, 35});
        if (!trial.depth.empty()) {
            double proposed = p.boundary(trial.depth);
            dot(candidate, orig.offset, {115, 255, 65});
            dot(candidate, proposed, {255, 200, 35});
        }
        if (!std::isfinite(orig.offset))
            continue;
        auto &band = bands[u < 3 ? 0 : u < 6 ? 1 : u <= 10 ? 2 : u <= 13 ? 3 : 4];
        if (std::isfinite(first))
            band.solved.push_back(first - orig.offset);
        if (std::isfinite(neutral))
            band.worn.push_back(neutral - orig.offset);
        if (std::isfinite(final))
            band.posed.push_back(final - orig.offset);
        if (std::isfinite(now.offset)) {
            band.studio.push_back(now.offset - orig.offset);
            band.sourceDrop.push_back(orig.contrast);
            band.studioDrop.push_back(now.contrast);
        }
    }
    auto median = [&](int i) {
        return bands[i].posed.size() >= 15 ? skin::percentile(bands[i].posed) : -INFINITY;
    };
    bool gap = persistent_gap(beard, int(trial.anchors.size()), ipd, median(1), median(2), median(3));
    FileStorage out((folder / "jaw.json").string(), FileStorage::WRITE);
    check(out.isOpened() && log.good(), "report write failed");
    bool enough = false;
    if (beard) {
        std::array<std::vector<double>, 2> outer, inner;
        Mat panel = pair.studio.clone();
        std::ofstream rows(folder / "beard.csv");
        rows << "y,side,reference_x,skin_x,studio_x,studio_outward_px,skin_outward_px\n";
        for (auto r : beard_rows(probe, a, posed)) {
            double x = wall_edge(b, r.y, r.sign, r.landmark, ipd);
            if (!std::isfinite(x))
                continue;
            int i = r.sign > 0;
            double actual = r.sign * (x - r.photo), skin = r.sign * (r.skin - r.photo);
            outer[i].push_back(actual);
            inner[i].push_back(skin);
            rows << r.y << ',' << i << ',' << r.photo << ',' << r.skin << ',' << x << ',' << actual
                 << ',' << skin << '\n';
            for (auto [edge, c] : {std::pair{x, Scalar(20, 149, 248)}, {r.skin, Scalar(255, 225, 60)},
                                  {r.photo, Scalar(110, 255, 60)}})
                circle(panel, {cvRound(edge), r.y}, 1, c, -1, LINE_AA);
        }
        check(rows.good() && imwrite((folder / "beard.png").string(), panel), "cannot save beard report");
        gap = beard_wide(outer, ipd);
        enough = true;
        for (int i : {0, 1}) {
            out << (i ? "beard_right" : "beard_left") << "{" << "count" << int(outer[i].size());
            if (outer[i].size() >= std::max(12., .12 * ipd)) {
                out << "studio_outward_px" << skin::percentile(outer[i]) << "posed_skin_outward_px"
                    << skin::percentile(inner[i]);
                std::cout << (i ? "Right" : "Left") << " outer jaw: " << skin::percentile(outer[i])
                          << " px, skin: " << skin::percentile(inner[i]) << " px\n";
            } else
                enough = false;
            out << "}";
        }
    }
    out << "status" << (beard ? (gap ? "beard_width" : enough ? "beard_review" : "beard_occlusion")
                              : gap ? "front_gap" : "review");
    out << "eye_spacing_px" << ipd << "normal_radius_px" << cvRound(.11 * ipd);
    out << "beard_occlusion" << int(beard) << "trial_anchors" << int(trial.anchors.size());
    if (trial.before.size() >= 25)
        out << "trial_matched_samples" << int(trial.before.size()) << "original_mae_px"
            << cv::mean(trial.before)[0] << "trial_mae_px" << cv::mean(trial.after)[0]
            << "profile_changed_pixels" << trial.sideChanged << "peak_surface_tilt_deg" << trial.peakTilt;
    const string names[] = {"left_corner", "left_taper", "chin", "right_taper", "right_corner"};
    for (int i = 0; i < 5; i++)
        bands[i].report(out, names[i]);
    cv::Rect roi(cvRound(mark(0).x - 1.17 * ipd), cvRound(mark(0).y - ipd), cvRound(2.34 * ipd),
                 cvRound(1.35 * ipd));
    roi &= cv::Rect({}, photo.size());
    check(roi.area() > 0, "jaw outside photo");
    Mat sheet;
    hconcat(std::vector<Mat>{photo(roi), render(roi), overlay(roi)}, sheet);
    copyMakeBorder(sheet, sheet, 32, 0, 0, 0, BORDER_CONSTANT, Scalar::all(28));
    const char *labels[] = {"Original edge", "Studio edge", "Green: source / cyan: posed mesh"};
    for (int i = 0; i < 3; i++)
        putText(sheet, labels[i], {i * roi.width + 5, 21}, FONT_HERSHEY_SIMPLEX,
                std::min(.51, roi.width / 620.), Scalar::all(240), 1, LINE_AA);
    if (!trial.depth.empty()) {
        Mat trialSheet;
        hconcat(overlay(roi), candidate(roi), trialSheet);
        copyMakeBorder(trialSheet, trialSheet, 32, 0, 0, 0, BORDER_CONSTANT, Scalar::all(28));
        putText(trialSheet, "Posed mesh / Studio", {6, 21}, FONT_HERSHEY_SIMPLEX, .5, Scalar::all(240), 1,
                LINE_AA);
        putText(trialSheet, "Trial mesh / original", {roi.width + 6, 21}, FONT_HERSHEY_SIMPLEX, .5,
                Scalar::all(240), 1, LINE_AA);
        check(imwrite((folder / "trial.png").string(), trialSheet), "cannot save trial");
    }
    check(imwrite((folder / "jaw.png").string(), sheet), "cannot save jaw overlay");
    if (beard && gap)
        std::cout << "FAIL beard silhouette wider on both sides than the reference\n";
    else if (gap)
        std::cout << "FAIL projected jaw extends beyond the photographed transition on both sides and chin\n";
    if (beard && !enough)
        std::cout << "Insufficient visible beard boundary.\n";
    return gap;
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        cv::setNumThreads(1);
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        studio_review::check(argc == 5, "expected character, output, review and previous");
        studio_review::Review review(argv[1], argv[3]);
        auto out = std::filesystem::weakly_canonical(std::filesystem::absolute(argv[2]));
        auto rel = out.lexically_relative(std::filesystem::canonical("out"));
        studio_review::check(!rel.empty() && *rel.begin() != ".." && std::filesystem::create_directories(out),
                             "choose fresh output under out/");
        const bool gap = run(review, out);
        std::cout << "See jaw.json for outward offsets in source pixels and "
                     "jaw.png for measured edges.\n";
        return gap ? 1 : 0;
    }
} catch (const std::exception &e) {
    std::cerr << "jaw-front: " << e.what() << "\n";
    return 1;
}
