#include "light/chin.hpp"
#include <cmath>

int main() {
    @autoreleasepool {
        for (double base : {62., 156.}) {
            const double px = 24;
            cv::Mat photo(130, 190, CV_32F), baked(photo.size(), CV_32F), stubble(photo.size(), CV_32F),
                valid(photo.size(), CV_8U, cv::Scalar(255));
            std::vector<cv::Point2d> jaw;
            for (int x = 20; x <= 170; x += 15)
                jaw.emplace_back(x, 73. - .003 * (x - 95) * (x - 95));
            for (int x = 0; x < photo.cols; ++x) {
                for (int y = 0; y < photo.rows; ++y) {
                    double natural = base + .10 * y;
                    double line = (y - (73. - .003 * (x - 95) * (x - 95) + .28 * px)) / 1.45;
                    double grain = ((x + y) % 3 == 0 ? -10 : 0);
                    photo.at<float>(y, x) = natural + grain;
                    baked.at<float>(y, x) = natural + grain - 18 * std::exp(-line * line * .5);
                    stubble.at<float>(y, x) = natural + 2 * grain;
                }
            }
            auto band = skin::chin_band(baked, photo, valid, jaw, px);
            require(std::abs(band.offset_cm - .28) < .09 && band.strength > 5 &&
                        band.lift.at<float>(80, 95) > 6 && band.lift.at<float>(45, 95) == 0,
                    "did not isolate the extra chin line");
            require(skin::chin_band(baked, baked, valid, jaw, px).strength == 0,
                    "lifted a fold present in the reference");
            require(skin::chin_band(stubble, photo, valid, jaw, px).strength == 0,
                    "treated stubble as a continuous trough");
            // A profile ridge can be bright even when the front shadow test is clean.
            for (int facing : {-1, 1}) {
                cv::Point2d tip(facing > 0 ? 157 : 33, 107);
                for (int y = 0; y < photo.rows; ++y)
                    for (int x = 0; x < photo.cols; ++x) {
                        double d = y - (88. + facing * .41 * (x - 95));
                        double grain = (x + y) % 3 == 0 ? -9 : 0;
                        photo.at<float>(y, x) = base - .55 * (y - 80) + grain;
                        baked.at<float>(y, x) = base + grain + 15 * std::exp(-std::pow((d - 7) / 7, 2)) -
                                                11 * std::exp(-std::pow((d + 7) / 7, 2));
                        stubble.at<float>(y, x) = base + grain;
                    }
                auto ridge = skin::profile_band(baked, photo, valid, tip, facing, px);
                require(ridge.support > .8 && ridge.lift.at<float>(95, 95) < -6 &&
                            ridge.lift.at<float>(81, 95) > 4 && ridge.lift.at<float>(39, 95) == 0,
                        "profile missed a second contour or reached beyond the chin");
                require(!skin::profile_band(baked, baked, valid, tip, facing, px).strength,
                        "profile flattened a real fold");
                require(!skin::profile_band(stubble, photo, valid, tip, facing, px).strength,
                        "profile mistook stubble for a ridge");
                auto hidden = valid.clone();
                hidden.colRange(40, 155).setTo(0);
                require(!skin::profile_band(baked, photo, hidden, tip, facing, px).strength,
                        "profile used hidden skin");
                require(!skin::profile_band(baked, photo, valid, tip, 0, px).strength,
                        "profile ran without a direction");
            }
            valid.colRange(40, 155).setTo(0);
            require(skin::chin_band(baked, photo, valid, jaw, px).strength == 0,
                    "treated missing skin as evidence");
        }
    }
}
