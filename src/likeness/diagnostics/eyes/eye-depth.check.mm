// Measure the visible profile aperture relative to the brow and nasal bridge.
#include "../shared/review.hpp"

namespace {
using namespace studio_review;
using Values = std::vector<double>;
double median(Values v) {
    check(!v.empty(), "empty sample");
    std::sort(v.begin(), v.end());
    return .5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

struct EyeSample {
    double eye, bridge, brow, y;
    int support;
    double depth() const { return bridge - eye; }
};

// Work in a common nose-right frame. A shift of the entire face cancels
// when we subtract the iris position from the contour on the same frame.
EyeSample estimate(const Mat &image, Point2d centre, double px, double ratio) {
    Mat sm;
    GaussianBlur(image, sm, {}, std::max(.65, .043 * px));
    int x0 = cvRound(centre.x), y0 = cvRound(centre.y);
    auto red = [&](int x, int y) {
        Vec3b c = sm.at<Vec3b>(y, x);
        return double(c[2]) - c[0];
    };
    Values cheek;
    for (int y = y0; y <= y0 + .65 * px; ++y)
        for (int x = x0 - cvRound(1.8 * px); x < x0 - 1.2 * px; ++x)
            cheek.push_back(red(x, y));
    double warm = median(cheek);
    check(warm > 9, "skin and aperture have too little colour separation");
    auto outline = [&](int y) {
        for (int x = sm.cols - 3; x > x0; --x)
            if (red(x, y) > .39 * warm && red(x - 1, y) > .39 * warm && red(x - 2, y) > .39 * warm)
                return x;
        return -1;
    };
    Values bridge, brow;
    for (int y = y0 - cvRound(1.95 * px); y <= y0 + .3 * px; ++y) {
        int edge = outline(y);
        if (edge <= x0 + .85 * px || edge >= x0 + 4.5 * px)
            continue;
        if (y >= y0 - .38 * px)
            bridge.push_back(edge);
        if (y < y0 - 1.15 * px)
            brow.push_back(edge);
    }
    check(bridge.size() > .38 * px && brow.size() > .4 * px, "uncertain bridge or brow silhouette");
    double nose = median(bridge);
    Values edge, rows;
    double cut = warm * ratio;
    for (int y = y0 - cvRound(.28 * px); y <= y0 + .56 * px; ++y) {
        // Follow a sustained run of cooler iris or sclera into warm skin.
        // Reject the thin dark tip of a lash and isolated specular pixels.
        int begin = x0 - cvRound(.86 * px), end = std::min(cvRound(nose - .40 * px), x0 + cvRound(1.55 * px));
        int run = 0;
        double best = -1;
        for (int x = begin; x < end; ++x) {
            if (red(x, y) < cut) {
                ++run;
                continue;
            }
            if (run > .46 * px && red(x + 1, y) >= cut && red(x + 2, y) >= cut) {
                double prev = red(x - 1, y);
                best = x - 1 + (cut - prev) / (red(x, y) - prev);
            }
            run = 0;
        }
        if (best > x0 - .15 * px) {
            rows.push_back(y);
            edge.push_back(best);
        }
    }
    check(edge.size() >= std::max(4., .23 * px), "not enough visible eye rows");
    return {median(edge), nose, median(brow), median(rows), int(edge.size())};
}

void self_test() {
    for (int shift : {0, 8}) {
        Mat m(136, 256, CV_8UC3, Scalar::all(120));
        rectangle(m, cv::Rect(0, 0, 153 + shift, 136), Scalar(100, 123, 157), FILLED);
        rectangle(m, cv::Rect(80 + shift, 68, 38, 15), Scalar(100, 104, 105), FILLED);
        auto a = estimate(m, {99. + shift, 75}, 24, .5);
        check(std::abs(a.depth() - 35) < 1.5, "eye depth moved with head");
        rectangle(m, cv::Rect(118 + shift, 68, 6, 15), Scalar(100, 104, 105), FILLED);
        auto b = estimate(m, {99. + shift, 75}, 24, .5);
        check(std::abs(a.depth() - b.depth() - 6) < .25, "missed forward displacement");
    }
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc == 2 && string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        check(argc == 5, "eye-depth_check HOME OUT REVIEW PREVIOUS");
        fs::path out = argv[2];
        Review file(argv[1], argv[3]);
        auto pair = file.read("profile");
        check(fs::create_directories(out), "choose a new output");
        auto camera = pair.camera, at = camera["at"];
        double yaw = camera["yaw"].real();
        double px = camera["zoom"].real() / std::hypot(at[0].real(), at[1].real() - 6, at[2].real() - 172);
        check(std::abs(yaw) >= 65 && std::abs(yaw) <= 110 && px >= 10, "requires a measured lateral view");
        bool left = yaw > 0;
        std::vector<Point2f> nodes;
        for (string lid : {"lid_up_", "lid_low_"})
            for (auto p : pair.row["places"][lid + (left ? "l" : "r")]["at"])
                nodes.emplace_back(left ? pair.source.cols - 1 - p[0].real() : p[0].real(), p[1].real());
        check(nodes.size() >= 6, "missing near eyelid");
        auto box = boundingRect(nodes);
        Point2d centre = (Point2d(box.tl()) + Point2d(box.br())) * .5;
        check(box.width > .6 * px && box.width < 2.7 * px && centre.x > 2.2 * px &&
                  centre.x + 2. * px < pair.source.cols && centre.y > 2.1 * px &&
                  centre.y + px < pair.source.rows,
              "insufficient eye or surrounding skin");
        FileStorage report((out / "depth.json").string(), FileStorage::WRITE);
        check(report.isOpened(), "cannot save report");
        Mat panels[2];
        Values differences;
        std::array<EyeSample, 2> mid;
        for (int i = 0; i < 2; ++i) {
            Mat image = i ? pair.studio : pair.source;
            if (left)
                flip(image, image, 1);
            for (int j = 0; j < 3; ++j) {
                auto e = estimate(image, centre, px, .4 + .1 * j);
                if (!i)
                    differences.push_back(e.depth());
                else
                    differences[j] -= e.depth();
                if (j == 1)
                    mid[i] = e;
            }
            EyeSample a = mid[i];
            report << (i ? "studio" : "photo") << "{"
                   << "eye_x" << (left ? image.cols - 1 - a.eye : a.eye) << "eye_y" << a.y << "bridge_gap_px"
                   << a.depth() << "brow_gap_px" << a.brow - a.eye << "rows" << a.support << "}";
            cv::Rect crop(cvRound(centre.x - 2.35 * px), cvRound(centre.y - 2.05 * px), cvRound(5.85 * px),
                          cvRound(3.6 * px));
            crop &= cv::Rect({}, image.size());
            Mat view = image(crop);
            if (left)
                flip(view, view, 1);
            resize(view, panels[i], cv::Size(520, 320), 0, 0, INTER_CUBIC);
            auto coord = [&](double x, double y) {
                x -= crop.x;
                return cv::Point(cvRound(((left ? crop.width - 1 - x : x) + .5) * 520. / crop.width),
                                 cvRound((y - crop.y + .5) * 320. / crop.height));
            };
            line(panels[i], coord(a.eye, a.y), coord(a.bridge, a.y), Scalar(80, 240, 240), 1, LINE_AA);
            for (double x : {a.eye, a.bridge})
                line(panels[i], coord(x, a.y - .41 * px), coord(x, a.y + .41 * px), Scalar(255, 220, 35), 2,
                     LINE_AA);
            putText(panels[i], format("%s   %.1f px", i ? "Studio" : "Original", a.depth()), {12, 28},
                    FONT_HERSHEY_SIMPLEX, .69, Scalar::all(20), 3, LINE_AA);
            putText(panels[i], format("%s   %.1f px", i ? "Studio" : "Original", a.depth()), {12, 28},
                    FONT_HERSHEY_SIMPLEX, .69, Scalar::all(255), 1, LINE_AA);
        }
        auto range = std::minmax_element(differences.begin(), differences.end());
        double forward = median(differences), spread = *range.second - *range.first;
        double brow = mid[0].brow - mid[0].eye - mid[1].brow + mid[1].eye;
        bool stable = spread < .14 * px && std::abs(forward - brow) < .22 * px;
        report << "forward_px" << forward << "brow_forward_px" << brow << "threshold_range_px" << spread
               << "px_per_cm" << px << "stable" << int(stable);
        Mat sheet;
        hconcat(panels, 2, sheet);
        check(imwrite((out / "depth.png").string(), sheet), "cannot write profile");
        std::cout << "Profile eye forward " << forward << " px vs bridge, " << brow
                  << " px vs brow, threshold range " << spread << " px. "
                  << (stable ? "Stable" : "Check landmarks manually") << "\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
