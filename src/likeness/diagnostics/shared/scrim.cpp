// Control the contrast of an existing Studio light function, in linear light.
#include <cmath>
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <stdexcept>

namespace fs = std::filesystem;
// Estimate how much of the existing correction to retain, using two real
// captures. Smooth response correlations at studio-light scale. No fine
// detail from the reference is carried into the lighting.
static cv::Mat keep(const fs::path &home, const fs::path &review,
                    const fs::path &calibrated, const fs::path &flat,
                    const std::string &view, cv::Size grid) {
  std::string folder = view == "front" ? "front" : "profile";
  auto load = [&](const fs::path &run, std::string file) {
    auto image = cv::imread((run / "images" / folder / file).string(),
                            cv::IMREAD_GRAYSCALE);
    if (image.size() != grid)
      throw std::runtime_error("matched images required");
    cv::Mat light;
    image.convertTo(light, CV_32F);
    return light;
  };
  auto target = load(review, "original.png"),
       fitted = load(calibrated, "studio.png"),
       control = load(flat, "studio.png");
  auto labels = cv::imread((home / "measured" / (view + "_areas.png")).string(),
                           cv::IMREAD_GRAYSCALE);
  if (labels.size() != grid)
    throw std::runtime_error("wrong measured area grid");
  cv::FileStorage cam((home / "shape/cameras.json").string(),
                      cv::FileStorage::READ);
  auto c = cam[view];
  double scale =
      double(c["zoom"]) / std::hypot(double(c["at"][0]), double(c["at"][1]) - 8,
                                     double(c["at"][2]) - 175);
  if (!(scale > 1 && scale < grid.width / 4.))
    throw std::runtime_error("invalid camera scale");
  cv::Mat valid;
  cv::erode(labels == 1, valid,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
  cv::Mat moments(grid, CV_32FC3, cv::Scalar());
  for (int y = 0; y < grid.height; ++y)
    for (int x = 0; x < grid.width; ++x) {
      if (!valid.at<uchar>(y, x))
        continue;
      float d = fitted.at<float>(y, x) - control.at<float>(y, x);
      float r = target.at<float>(y, x) - fitted.at<float>(y, x);
      float w = std::min(1.f, 18.f / std::max(1.f, std::abs(r)));
      moments.at<cv::Vec3f>(y, x) = {w * d * r, w * d * d, w};
    }
  cv::GaussianBlur(moments, moments, {}, .70 * scale);
  cv::Mat result(grid, CV_32F);
  for (int i = 0; i < grid.area(); ++i) {
    auto m = moments.ptr<cv::Vec3f>()[i];
    result.ptr<float>()[i] =
        1.f + std::clamp(m[0] / (m[1] + 9.f * m[2] + .25f), -1.f, 0.f);
  }
  double minimum;
  cv::minMaxLoc(result, &minimum);
  std::cout << view << " minimum retention " << minimum << " mean "
            << cv::mean(result)[0] << '\n';
  return result;
}

static double decode(double x) {
  return x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4);
}

static double encode(double x) {
  return x <= .0031308 ? x * 12.92 : 1.055 * std::pow(x, 1. / 2.4) - .055;
}

int main(int argc, char **argv) try {
  const bool fit = argc == 7;
  if (!fit && argc != 5)
    throw std::runtime_error(
        "usage: scrim LOOK NEW_DIRECTORY FRONT_FRACTION SIDE_FRACTION or scrim "
        "LOOK NEW_DIRECTORY HOME REVIEW FITTED FLAT");
  const fs::path look(argv[1]), output(argv[2]);
  cv::FileStorage boosts((look / "mask.json").string(), cv::FileStorage::READ);
  if (!boosts.isOpened() || !fs::create_directories(output))
    throw std::runtime_error("need fitted mask.json and an unused destination");
  for (int i = 0; i < 2; ++i) {
    std::string view = i ? "side" : "front";
    const double fraction = fit ? 1. : std::stod(argv[3 + i]),
                 peak = boosts[view];
    if (!(fraction >= 0 && fraction <= 1 && peak >= 1 && peak <= 2.201))
      throw std::runtime_error(
          "expected fractions in [0,1] and lamp multiplier in [1,2.2]");
    auto file = "mask_" + view + ".png";
    cv::Mat mask = cv::imread((look / file).string());
    if (mask.empty())
      throw std::runtime_error("missing lamp mask");
    cv::Mat lut(1, 256, CV_8U);
    for (int v = 0; v < 256; ++v) {
      const double gain = std::lerp(1., peak * decode(v / 255.), fraction);
      lut.at<uchar>(0, v) = cv::saturate_cast<uchar>(255 * encode(gain / peak));
    }
    if (fit) {
      auto retention =
          keep(argv[3], argv[4], argv[5], argv[6], view, mask.size());
      for (int k = 0; k < mask.size().area(); ++k) {
        auto &pixel = mask.ptr<cv::Vec3b>()[k];
        double gain = std::lerp(1., peak * decode(pixel[0] / 255.),
                                double(retention.ptr<float>()[k]));
        pixel =
            cv::Vec3b::all(cv::saturate_cast<uchar>(255 * encode(gain / peak)));
      }
    } else
      cv::LUT(mask, lut, mask);
    if (!cv::imwrite((output / file).string(), mask))
      throw std::runtime_error("cannot write lamp mask");
    std::cout << view << " mean input "
              << (fit ? "estimated" : std::to_string(fraction)) << " mean code "
              << cv::mean(mask)[0] << '\n';
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
