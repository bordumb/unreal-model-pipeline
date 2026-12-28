// No character files needed. Exercise colour, lighting, handedness and occlusion.
#include "light/shoulder.hpp"
#include "photos/sweep.hpp"
#include <opencv2/imgproc.hpp>
int main() {
    @autoreleasepool {
        for (int level : {75, 182}) {
            cv::Mat photo(180, 190, CV_8UC3, cv::Scalar::all(level));
            cv::Mat valid(photo.size(), CV_8U, cv::Scalar(255));
            // Torso skin continues onto a separate material below the clavicle.
            cv::Mat material(photo.size(), CV_8U, cv::Scalar(skin::Body));
            material.rowRange(0, 60).setTo(skin::Head);
            auto eligible = valid.clone();
            eligible.at<uchar>(73, 15) = 0;
            material.at<uchar>(68, 15) = 1;
            auto domain = skin::shoulder_domain(eligible, material, 20);
            require(domain.at<uchar>(95, 80) && !domain.at<uchar>(73, 15) && !domain.at<uchar>(68, 15) &&
                        !domain.at<uchar>(155, 80),
                    "wrong shoulder material boundary");
            auto torso = photo.clone();
            cv::line(torso, {35, 115}, {155, 80}, cv::Scalar(level - 12, level - 24, level - 20), 8);
            auto patch = skin::shoulder_error(photo, torso, torso, domain, 20);
            require(patch.stripe > 4 && patch.delta.at<cv::Vec3f>(97, 95)[1] > 8,
                    "missed stripe on torso material");
            material.setTo(skin::Body);
            require(cv::countNonZero(skin::shoulder_domain(valid, material, 20)) == 0,
                    "inferred a shoulder without a head boundary");
            auto marked = photo.clone();
            cv::line(marked, {32, 154}, {155, 31}, cv::Scalar(level - 11, level - 23, level - 25), 7);
            auto fit = skin::shoulder_error(photo, marked, marked, valid, 20);
            require(fit.stripe > 4 && fit.delta.at<cv::Vec3f>(94, 93)[1] > 9, "missed baked shoulder line");
            if (level == 182) {
                auto strong = photo.clone();
                cv::line(strong, {32, 154}, {155, 31}, cv::Scalar(166, 150, 134), 9);
                auto d = skin::shoulder_error(photo, strong, strong, valid, 20).delta.at<cv::Vec3f>(94, 93);
                require(d[2] > 1.40 * d[1] && cv::norm(d) <= 46.001,
                        "colour cast from independent channel clipping");
            }
            auto lighting = skin::shoulder_error(photo, marked, photo, valid, 20);
            require(lighting.stripe < 4 && cv::norm(lighting.delta) == 0,
                    "baked a lamp shadow into the skin");
            require(cv::norm(skin::shoulder_error(marked, marked, marked, valid, 20).delta) == 0,
                    "removed matching crease");
            valid.setTo(0);
            require(cv::norm(skin::shoulder_error(photo, marked, marked, valid, 20).delta) == 0,
                    "edited invisible surface");
        }
        std::vector<cv::Point> ear{{130, 120}, {170, 120}, {170, 220}, {130, 220}};
        for (int forward : {-1, 1}) {
            cv::Mat source(310, 300, CV_8UC3, cv::Scalar(204, 158, 134));
            require(photo::ear_sweep(source, ear, forward).alpha.empty(), "inferred hair from uniform skin");
            source.rowRange(0, 155).setTo(cv::Scalar(73, 52, 36));
            auto shot = source.clone();
            int x = 150 + forward * 31;
            cv::circle(shot, {x, 133}, 11, cv::Scalar(204, 158, 134), -1);
            auto a = photo::ear_sweep(source, ear, forward), b = photo::ear_sweep(shot, ear, forward);
            require(a.band.at<uchar>(133, 150) == 0, "classified ear as missing hair");
            require(a.band.at<uchar>(133, x) == 2 &&
                        a.alpha.at<double>(133, x) - b.alpha.at<double>(133, x) > .9,
                    "missed temple deficit");
            require(a.band.at<uchar>(133, 300 - x) == 1, "posterior strip reversed");
        }
    }
}
