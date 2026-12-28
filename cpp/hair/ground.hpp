// Fit the scalp, hair coverage, height and knot to measured views.
#pragma once
#include "hair/nearest.hpp"
#include <opencv2/core.hpp>
#include <optional>
namespace hair {
bool ear_patch(const float *);
bool scalp_patch(const Mesh &mesh, size_t face);
constexpr double FINE = .25, SOME = .08;
struct Photo {
    std::string name;
    Camera cam;
    int w, h;
    double near;
    D points;
    cv::Mat colour, far, area, hair, cover, bare, empty, grain, clear;
    Photo(const StageContext &, const Mesh &, const Stand &, NSString *, NSDictionary *, const Camera &,
          bool protect_eyes = false, bool silver_matte = false);
    V at(V p) const;
    static double read(const cv::Mat &sheet, V xyz, double off = 0);
    double sees(V p, V n, double room = .4) const;
    double front(V p, V n) const;
    std::pair<V, double> along(V p, V n, V plan) const;
};
I closest(const cv::Mat &seeds);
cv::Mat smooth(const cv::Mat &src, double sigma);
cv::Mat round_(double cm, double near);
cv::Mat outline(const Photo &);
cv::Mat beyond(const cv::Mat &person, double near);
struct Knot {
    V mid, axis;
    double high, wide;
    cv::Mat shown, near;
    D swell;
    Points plane;
    double swollen(V) const;
    double deep(V) const;
    void mend(const Photo &, const cv::Mat &, const cv::Mat &);
};
std::optional<Knot> find_knot(const Photo &);
struct Ground {
    const StageContext &ctx;
    const bool photo_hairline, current_fit;
    std::array<Points, 2> ears;
    std::vector<Photo> views;
    Random chance;
    Points p, n;
    D coat, edge, cover;
    V tone;
    double area;
    std::optional<Knot> knot;
    std::vector<std::pair<Points, Points>> held;
    Tree tree;
    explicit Ground(const StageContext &, bool photographic = false, bool silver_matte = false);
    ~Ground();
    std::pair<Points, Points> twin(int view_index) const;
    std::tuple<V, V, int> near(V xyz) const;
    struct Fit {
        std::optional<Knot> knot;
        D high, coat;
    };
    Fit snapshot() const;
    void restore(Fit state);
    void mend(const std::vector<cv::Mat> &);

  private:
    struct Thickness;
    std::shared_ptr<Thickness> thickness;
    void fit_height();
    D coverage(const D &sure, D said);
    void covered();
    void shade();
};
} // namespace hair
