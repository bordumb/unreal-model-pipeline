// A groove is allowed to group fibres without opening any scalp.
#include "hair/layers.hpp"
#include "photos/fringe.hpp"
#include <iostream>

using namespace hair;
int main() try {
    @autoreleasepool {
        cv::Vec3d wall{.18, .18, .18};
        for (auto ink : {cv::Vec3d{.01, .01, .01}, cv::Vec3d{.19, .10, .04}, cv::Vec3d{.35, .33, .31}}) {
            require(photo::nape_transmission(wall, ink, wall, wall, .002) > .99 &&
                        photo::nape_transmission(ink, ink, wall, wall, .002) == 0 &&
                        std::abs(photo::nape_transmission(.5 * (ink + wall), ink, wall, wall, .002) - .5) <
                            1.e-6,
                    "incorrect bun gap with dark, highlighted or light hair");
        }
        require(photo::nape_transmission(wall, wall, wall, wall, .002) == 0 &&
                    photo::nape_transmission({.03, .56, .37}, {.15, .09, .04}, wall, wall, .002) == 0,
                "ambiguous or unrelated nape colour was treated as a gap");
        require(temple_deficit(.95, .04, 0) > .9, "missing temple not detected");
        require(temple_deficit(.95, .96, 0) == 0 && temple_deficit(.95, .01, .3) == 0 &&
                    temple_deficit(.18, .01, 0) == 0,
                "temple growth in a covered region, opening or bare patch");
        require(temple_weight(0, 1) == 0 && temple_weight(.8, -.2) > 0 &&
                    temple_weight(.8, -.2) < temple_weight(.8, 0) &&
                    temple_weight(.8, 0) < temple_weight(.8, .38),
                "short tips must taper off without filling every matte pixel");
        require(backing_demand(.98, .62, .5) > backing_demand(.98, .85, .5) &&
                    backing_demand(.98, .85, .5) > 0 && backing_demand(.65, .3, .5) == 0 &&
                    backing_demand(.97, .98, .5) == 0 && backing_demand(.99, .25, -.2) == 0 &&
                    backing_demand(.99, .25, 1.7) == 0,
                "backing escaped the visible rim or ignored sparse hair");
        for (double depth : {.02, .10, .18}) {
            double previous = -10;
            for (int j = -160; j <= 200; ++j) {
                double d = j * .01, constrained = d + crown_compression(d, depth);
                require(constrained > previous, "crown strands swapped depth order");
                require(std::abs(constrained - depth) <= std::abs(d - depth) + 1e-8, "widened a fuzzy rim");
                previous = constrained;
            }
            require(crown_compression(-.25, depth) > 0 && crown_compression(.42, depth) < 0 &&
                        crown_compression(1.9, depth) == 0,
                    "incorrect crown envelope");
        }
        for (int px : {18, 36}) {
            int w = 8 * px, h = 6 * px;
            cv::Mat image(h, w, CV_64FC3, cv::Scalar::all(.042));
            cv::Mat mask(h, w, CV_8U, cv::Scalar(1)), grain(h, w, CV_64FC2, cv::Scalar(1, 0));
            cv::Mat seed = mask.clone(), clear = mask.clone();
            seed.rowRange(px, h).setTo(0);
            cv::Mat cover(h, w, CV_64F, cv::Scalar(.93)), gaps = cv::Mat::zeros(h, w, CV_64F);
            cover(cv::Rect(0, px, w / 2, px / 2)).setTo(0);
            cover.col(w / 2).setTo(0);
            clear.at<uchar>(px + 1, w - 1) = 0;
            gaps.at<double>(px + 1, w - 2) = .45;
            // Use the same strands on differently lit skin. A smooth highlight
            // and a detached patch of bright texture are both negative controls.
            for (double base : {.046, .48}) {
                cv::Mat photo(h, w, CV_64FC3, cv::Scalar(base * 1.35, base, base * .63));
                for (int x = 0; x < 3 * px; ++x) {
                    double light = x % 3 ? .38 : .88;
                    photo.col(x).rowRange(0, 2 * px).setTo(cv::Scalar::all(light));
                    photo.col(x).rowRange(3 * px, 4 * px).setTo(cv::Scalar::all(light));
                }
                photo(cv::Rect(5 * px, 0, px, 2 * px)).setTo(cv::Scalar::all(.86));
                cv::Mat relative;
                auto evidence = silver_support(photo, seed, clear, gaps, px, &relative);
                require(evidence.at<double>(px + 3, px) > .7 &&
                        evidence.at<double>(3 * px + 3, px) == 0 &&
                        evidence.at<double>(px + 3, 5 * px + px / 2) == 0 &&
                        evidence.at<double>(px + 3, 4 * px) == 0,
                        "silver support missed strands or crossed a blank region");
                require(relative.at<double>(px, px) > relative.at<double>(px, 4 * px),
                        "local skin contrast failed");
            }
            auto support = temple_support(seed, clear, cover, gaps, px);
            require(support.at<double>(2 * px, 0) == 0 && support.at<double>(px + 1, w - 1) == 0 &&
                        support.at<double>(px + 1, w - 2) == 0,
                    "crossed a bare gap, ear or part");
            require(support.at<double>(2 * px, w - 4) > .85 && support.at<double>(3 * px, w - 4) > .01 &&
                        support.at<double>(3 * px, w - 4) < .3 && support.at<double>(4 * px, w - 4) == 0,
                    "sideburn did not taper past segmentation");
            auto empty = measure_layers(image, grain, mask, px);
            require(empty.major.empty() && !cv::countNonZero(empty.id), "invented a part in flat hair");
            image.rowRange(h / 2, h).setTo(cv::Scalar::all(.012));
            require(measure_layers(image, grain, mask, px).major.empty(),
                    "a single light step became a lock");
            for (int y = 0; y < h; ++y) {
                double r = std::remainder(y / double(px), 1.);
                image.row(y).setTo(cv::Scalar::all(.045 - .031 * std::exp(-90 * r * r)));
            }
            auto first = measure_layers(image, grain, mask, px);
            auto again = measure_layers(image, grain, mask, px);
            require(first.major.size() == 5 && cv::countNonZero(first.id) > w * h * .4,
                    "missed physical width");
            require(cv::norm(first.shift, again.shift, cv::NORM_INF) == 0 &&
                        cv::countNonZero(first.id != again.id) == 0,
                    "nondeterministic guide field");
            require(first.shift.at<cv::Vec3f>(2 * px + px / 4, w / 2)[1] > 0 &&
                        first.shift.at<cv::Vec3f>(3 * px - px / 4, w / 2)[1] < 0,
                    "adjacent flanks should meet");
            require(cv::countNonZero(mask) == w * h, "changed density");
            cv::Mat vertical, rotated;
            cv::transpose(image, vertical);
            cv::transpose(mask, rotated);
            cv::Mat down(w, h, CV_64FC2, cv::Scalar(-1, 0));
            auto turned = measure_layers(vertical, down, rotated, px);
            require(turned.major.size() == first.major.size() &&
                        turned.shift.at<cv::Vec3f>(w / 2, 2 * px + px / 4)[0] > 0 &&
                        turned.shift.at<cv::Vec3f>(w / 2, 3 * px - px / 4)[0] < 0,
                    "guide orientation depends on the camera axes");
            for (int y = 0; y < turned.shift.rows; ++y)
                for (int x = 0; x < turned.shift.cols; ++x) {
                    auto d = turned.shift.at<cv::Vec3f>(y, x);
                    require(std::hypot(d[0], d[1]) <= .10001 && d[2] >= 0 && d[2] <= .14001,
                            "section relief exceeded physical bounds");
                }
            mask.colRange(w / 2 - px / 4, w / 2 + px / 4).setTo(0);
            auto parted = measure_layers(image, grain, mask, px);
            require(cv::countNonZero(parted.id.col(w / 2)) == 0, "guided fibres through a bare part");
            grain.setTo(cv::Scalar(0, 0));
            require(measure_layers(image, grain, mask, px).major.empty(), "unreliable flow affected growth");
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
