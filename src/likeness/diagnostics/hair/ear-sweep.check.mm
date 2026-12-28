// Report lost and excess hair separately on either side of the upper ear.
#include "../shared/review.hpp"
#include "photos/sweep.hpp"
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            using namespace studio_review;
            check(argc == 5, "expected character, output, review and previous");
            Review review(argv[1], argv[3]);
            auto frame = review.read("profile");
            int forward = frame.camera["at"][0].real() < 0 ? 1 : -1;
            auto places = frame.row["places"][forward > 0 ? "ear_r" : "ear_l"]["at"];
            std::vector<cv::Point> ear;
            for (auto p : places) {
                check(p.size() == 2 && std::isfinite(p[0].real()) && std::isfinite(p[1].real()),
                      "bad ear landmark");
                ear.emplace_back(cvRound(p[0].real()), cvRound(p[1].real()));
            }
            auto ref = photo::ear_sweep(frame.source, ear, forward);
            auto shot = photo::ear_sweep(frame.studio, ear, forward);
            fs::path out(argv[2]);
            check(fs::create_directories(out), "need fresh output");
            FileStorage log((out / "metrics.json").string(), FileStorage::WRITE);
            check(log.isOpened(), "cannot write ear report");
            if (ref.alpha.empty() || shot.alpha.empty()) {
                log << "status"
                    << "insufficient ear or colour evidence";
                std::cout << "No reliable ear or hair contrast. Inspect profile manually.\n";
                return 0;
            }
            Mat delta = ref.alpha - shot.alpha;
            Mat map = frame.studio.clone();
            for (int k : {1, 2}) {
                auto name = k == 1 ? "behind" : "temple";
                Mat mask = ref.band == k;
                check(countNonZero(mask) > 0, "empty upper ear region");
                auto lost = mean(max(delta, 0.), mask)[0], extra = mean(max(-delta, 0.), mask)[0];
                log << name << "{"
                    << "missing" << lost << "excess" << extra << "reference" << mean(ref.alpha, mask)[0]
                    << "studio" << mean(shot.alpha, mask)[0] << "}";
                std::cout << name << " missing " << lost << " excess " << extra << std::endl;
                map.setTo(Scalar(20, 30, 240), mask & (delta > .23));
                map.setTo(Scalar(245, 160, 10), mask & (delta < -.23));
            }
            Mat sheet;
            hconcat(std::vector<Mat>{frame.source(ref.crop), frame.studio(ref.crop), map(ref.crop)}, sheet);
            resize(sheet, sheet, {}, 2, 2, INTER_CUBIC);
            copyMakeBorder(sheet, sheet, 32, 0, 0, 0, BORDER_CONSTANT, Scalar::all(24));
            int n = 0;
            for (auto title : {"Original", "Studio", "Red missing / blue excess"})
                putText(sheet, title, {n++ * ref.crop.width * 2 + 5, 22}, FONT_HERSHEY_SIMPLEX, .52,
                        Scalar::all(245));
            check(imwrite((out / "ear-sweep.png").string(), sheet), "cannot write ear comparison");
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << std::endl;
            return 2;
        }
    }
}
