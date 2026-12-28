// Verify paired review frames and their original photo grid for regional diagnostics.
#pragma once
#include "core/images.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace studio_review {
namespace fs = std::filesystem;
using namespace cv;
using std::string;

inline void check(bool ok, const string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

inline void verify(const fs::path &path, const FileNode &expected) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    auto size = stream.tellg();
    check(size > 0 && size < INT_MAX, "missing or oversized " + path.string());
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    check(bool(stream.seekg(0).read(reinterpret_cast<char *>(bytes.data()), size)), "short file");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes.data(), CC_LONG(size), digest);
    string hex;
    for (auto b : digest)
        hex += format("%02x", int(b));
    check(hex == expected.string(), "review hash mismatch for " + path.string());
}

struct Pair {
    Mat source, studio;
    FileNode row, camera;
};
struct Review {
    fs::path home, review;
    FileStorage manifest, measured, cameras;
    Review(fs::path character, fs::path folder)
        : home(fs::canonical(character)), review(fs::canonical(folder)) {
        manifest.open((review / "manifest.json").string(), cv::FileStorage::READ);
        check(manifest["character"].string() == home.filename().string(),
              "review belongs to another character");
        verify(home / "measured.json", manifest["inputs"]["measured.json"]);
        auto measurements =
            skin::photos(home); // Confirm the measurements still describe the two source files.
        verify(review / "cameras.json", manifest["files"]["cameras.json"]);
        // OpenCV 4.5 rejects valid JSON paths with escaped slashes. Keep the
        // hash on the original file, then normalize only the in-memory copy.

        auto bytes = [NSJSONSerialization dataWithJSONObject:measurements
                                                     options:NSJSONWritingWithoutEscapingSlashes
                                                       error:nullptr];
        check(bytes != nil, "invalid photo measurements");
        measured.open(string(static_cast<const char *>(bytes.bytes), bytes.length),
                      cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
        cameras.open((review / "cameras.json").string(), cv::FileStorage::READ);
    }
    Pair read(string view) const {
        auto row = measured[view == "front" ? "front" : "side"], camera = cameras[view];
        cv::Size size{int(row["size"][0]), int(row["size"][1])};
        for (auto c : {row["camera"], camera})
            check(c["size"][0].real() == size.width && c["size"][1].real() == size.height,
                  "camera grid mismatch in " + view);
        auto path = fs::canonical(home / row["photo"].string());
        check(*path.lexically_relative(home).begin() != "..", "invalid source photo path");
        verify(path, manifest["sources"][view]);
        auto frame = [&](string key) {
            string name = "images/" + view + "/" + key + ".png";
            verify(review / name, manifest["files"][name]);
            Mat image = imread((review / name).string(), IMREAD_UNCHANGED);
            check(image.size() == size && image.type() == CV_8UC3, "invalid review image " + name);
            return image;
        };
        Mat source = frame("original"), studio = frame("studio");
        auto rgb = skin::image(path, size.width, size.height);
        Mat measured;
        cvtColor(Mat(size, CV_8UC3, rgb.data()), measured, COLOR_RGB2BGR);
        check(measured.size() == size && norm(measured, source, NORM_INF) == 0,
              "original mismatch in " + view);

        return {source, studio, row, camera};
    }
};
} // namespace studio_review
