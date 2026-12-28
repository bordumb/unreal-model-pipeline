// Decode photos, measurements and tracked landmarks.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include "face.hpp"
#include "shape/rim.hpp"
#include <deque>
#include <unordered_set>

namespace reader {
using namespace solve;
using namespace std;
using P = cv::Point2d;
using Curve = vector<P>;
using cv::Mat;
using F3 = cv::Vec3f;
using U3 = cv::Vec3b;
double rounded(double a, double scale = 100);
double quantile(D v, double q = .5);
NSArray *xy(const Curve &curve, double scale = 100);
NSMutableDictionary *place(const Curve &curve, const D &sure);
NSMutableDictionary *place(const Curve &curve, double confidence = 1);
Curve even(const Curve &input, int n = 60);
double separation(const Curve &a, const Curve &b);
struct Stroke {
    Curve at;
    double off;
};
using Tracks = map<string, Stroke>;
Tracks tracker(const StageContext &ctx, const string &digest, int w, bool profile);
string photo_hash(NSData *data);
struct Photo {
    string name, file, digest;
    Mat im, areas;
    Tracks tracks;
    Curve marks;
    double high = 0, yaw = 0;
    Params q{};
    Camera camera{};
    NSMutableDictionary *places = [NSMutableDictionary dictionary];
    bool front() const;
    explicit Photo(string tag);
    void decode(const StageContext &ctx, photo::Finder &app);
    NSDictionary *result() const;
};
} // namespace reader
