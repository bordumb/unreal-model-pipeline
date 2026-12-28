// Geometry, local coverage, backing and per-fibre material on a flat synthetic
// scalp.
#include "hair/coils.hpp"
#include <iostream>

using namespace hair;
namespace {
void mask() {
    cv::Mat hair = cv::Mat::zeros(50, 70, CV_8U);
    hair(cv::Rect(10, 4, 45, 41)).setTo(1);
    hair(cv::Rect(28, 16, 2, 25)).setTo(0);
    cv::Mat target(50, 70, CV_64F, cv::Scalar(.03));
    target.at<double>(6, 10) = .94;
    coil_density(hair, 40, target);
    auto row = target.ptr<double>(25);
    require(row[28] == .03 && row[9] == .03 && row[42] > .96, "lost parting or silver core");
    require(row[27] < row[24] && row[24] < row[18] && target.at<double>(6, 10) == .94,
            "bad fringe transition");
}
void backing_test() {
    cv::Mat coverage = cv::Mat::zeros(80, 100, CV_32F);
    coverage.colRange(0, 45).setTo(1.);
    cv::Mat paint(coverage.size(), CV_64F, cv::Scalar(.85));
    paint.at<double>(20, 8) = 0.;
    coil_backing(paint, coverage, 20, 50);
    require(paint.at<double>(20, 91) == 0. && paint.at<double>(20, 14) == .85,
            "false hair on forehead or lost dense backing");
    require(paint.at<double>(20, 8) == 0. && paint.at<double>(72, 91) == .85,
            "painted over a parting or changed the beard");
    require(paint.at<double>(20, 44) > paint.at<double>(20, 48) && paint.at<double>(20, 48) > 0.,
            "abrupt backing edge");
}
void transition_test() {
    // Same curl pattern and temple edge under different exposures and
    // complexions. The smooth streak in the centre is an actual part.
    for (V skin : {V{.095, .043, .023}, V{.32, .17, .11}, V{.74, .55, .43}}) {
        cv::Mat rgb(100, 160, CV_64FC3), hair = cv::Mat::zeros(rgb.size(), CV_8U);
        for (int y = 0; y < rgb.rows; ++y)
            for (int x = 0; x < rgb.cols; ++x) {
                double value = ((x + y) % 4 < 2) ? .012 : .12;
                rgb.at<V>(y, x) = (x < 110 && (x < 32 || x > 52)) ? V{value, value, value} : skin;
                hair.at<uchar>(y, x) = x < 84;
            }
        cv::Mat openings(rgb.size(), CV_64F, cv::Scalar(.15));
        auto support = coil_transition(rgb, hair, hair == 0, 20, openings);
        require(!support.empty() && support.at<double>(50, 96) > .8 &&
                    support.at<double>(50, 145) == 0, "lost mixed temple curls or spread onto skin");
        require(openings.at<double>(50, 16) == 0 && openings.at<double>(50, 42) == .15,
                "parting evidence confused with a textured curl");
        cv::Mat unchanged = openings.clone();
        cv::Mat grey(rgb.size(), CV_64FC3, cv::Scalar::all(.2));
        require(coil_transition(grey, hair, hair == 0, 20, openings).empty()
                && cv::norm(openings, unchanged, cv::NORM_INF) == 0, "ambiguous colour changed the part");
        require(coil_transition(rgb, hair, cv::Mat::zeros(rgb.size(), CV_8U), 20, openings).empty()
                && cv::norm(openings, unchanged, cv::NORM_INF) == 0, "missing donors changed the part");
    }
}

void anchors() {
    Coils coils{{}, .01};
    Points p{{0, 0, 0}, {.18, 0, 0}, {.3, 0, 0}, {2, 0, 0}};
    D strength{1, .6, 0, .65};
    coils.sample(p, D{1, .1, 0, 0}, strength, 20);
    auto first = coils.roots;
    require(std::count(first.begin(), first.end(), 1) > 0 &&
                *std::max_element(first.begin(), first.end()) == 1,
            "ignored partial cover or grew on a distant mark");
    coils.sample(p, D{1, .1, 0, 0}, strength, 20);
    require(first == coils.roots, "root draw changed");
    try {
        coils.sample(p, D(4), D(4, .4), 20);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("accepted unsupported coils");
}
void geometry_test() {
    Coils coils{{}, .01};
    std::vector<Coils::Site> sites;
    for (int y = 0; y < 20; ++y)
        for (int x = 0; x < 25; ++x) {
            sites.push_back(
                {{double(x), double(y), 0}, {0, 0, 1}, {1, 0, 0}, x < 14 ? 1. : 0., x < 14 ? 1.2 : .25});
            coils.strength.push_back(1.);
        }
    V tone{.08, .08, .08};
    Random a(89), b(89);
    Bundle top = coils.springs(sites, tone, a), again = coils.springs(sites, tone, b);
    require(top.p == again.p && top.width == again.width && top.tint == again.tint,
            "coil generation changed across repeats");
    D turns;
    double arc[2]{}, widths[2]{}, count[2]{};
    B keep(top.count());
    for (int i = 0; i < top.count(); ++i) {
        int core = sites[i].edge > .5;
        auto line = top.p.data() + i * top.steps;
        require(line[0][2] == -.04, "floating coil");
        keep[i] = line[0][0] <= 10;
        double angle = 0, winding = 0;
        for (int j = 1; j < top.steps; ++j) {
            V d = line[j] - line[j - 1], q = line[j] - line[0];
            require(line[j][2] > 0 && std::hypot(q[0], q[1]) < 1.3, "coil escaped its root patch");
            double next = std::atan2(d[1], d[0]);
            if (j > 1)
                winding += std::remainder(next - angle, 2 * hair::pi);
            angle = next;
            arc[core] += length(d);
        }
        if (core)
            turns.push_back(std::abs(winding) / (2 * hair::pi));
        widths[core] += top.width[i];
        count[core]++;
    }
    require(percentile(turns) > 1.8, "insufficient helical winding");
    require(arc[0] / count[0] < .65 * arc[1] / count[1] && widths[0] / count[0] < .7 * widths[1] / count[1],
            "fringe is too long or too wide");
    auto layers = coils.layers(top, sites, keep, tone);
    require(layers[0].steps == 19 && layers[1].steps == 8 && layers[1].count() == 220,
            "wrong backing extent");
    const auto &under = layers[1];
    require(under.p == coils.layers(top, sites, keep, tone)[1].p, "backing changed across repeats");
    for (int i = 0; i < under.count(); ++i) {
        auto line = under.p.data() + i * under.steps;
        int source = int(line[0][1]) * 25 + int(line[0][0]);
        require(keep.at(source) && line[0] == top.p[source * top.steps], "backing detached from root");
        require(!std::equal(line, line + under.steps, top.p.data() + source * top.steps),
                "backing duplicated an outer tuft");
        for (int j = 1; j < under.steps; ++j)
            require(line[j][2] > 0 && line[j][2] <= .26 && length(line[j] - line[0]) < .45,
                    "backing escaped its supported patch");
    }
    for (auto &layer : layers)
        for (int i = 0; i < layer.count(); ++i)
            require(layer.p[i * layer.steps][0] <= 10, "vetoed strand survived");
}
void silver_test() {
    cv::Mat rgb(96, 200, CV_64FC3, cv::Scalar::all(.015));
    cv::Mat hair(rgb.size(), CV_8U, cv::Scalar(1));
    rgb.colRange(21, 23).setTo(cv::Scalar::all(.35));
    rgb.colRange(45, 47).setTo(cv::Scalar(.42, .12, .05));
    rgb.colRange(70, 102).setTo(cv::Scalar::all(.26));
    auto score = silver_detail(rgb, hair, 20);
    require(score.at<double>(45, 22) > .1 && score.at<double>(45, 46) < .01 &&
                score.at<double>(45, 86) < .01, "silver confused with skin or broad light");
    require(cv::norm(score, silver_detail(rgb, hair, 20), cv::NORM_INF) == 0 &&
                !cv::countNonZero(silver_detail(rgb, cv::Mat::zeros(rgb.size(), CV_8U), 20)),
            "unstable or unsupported silver detail");
}
void materials() {
    Coils coils{{}, .01};
    coils.traits.diameter_um = 100;
    coils.traits.gray_ratio = .1;
    coils.traits.ellipticity = 2;
    coils.traits.white_roughness = .62;
    std::array<Points, 2> ears;
    for (auto &ear : ears)
        ear = {{0, -.45, -1.15}, {0, -.45, -.15}};
    for (auto mode : {"temples", "uniform", "salt_and_pepper"}) {
        coils.traits.gray_distribution = mode;
        Bundles layers{Bundle(19, 2000), Bundle(8, 1)};
        auto &top = layers[0];
        for (int i = 0; i < 2000; ++i) {
            top.p[i * 19] = {i / 1000., 0, 0};
            top.width[i] = .01;
        }
        layers[1].width[0] = .05;
        auto repeat = layers;
        coils.finish_geometry(layers);
        coils.finish_geometry(repeat);
        require(top.roughness.empty(), "silver assigned before photographic fitting");
        finish_fibre_colour(top, coils.traits, ears);
        finish_fibre_colour(repeat[0], coils.traits, ears);
        require(top.tint == repeat[0].tint && top.roughness == repeat[0].roughness,
                "silver selection changed across repeats");
        require(std::count(top.roughness.begin(), top.roughness.end(), .62) == 200 &&
                    std::abs(*std::min_element(top.roughness.begin(), top.roughness.end()) - .36) < 1e-9,
                "wrong silver count or minimum roughness");
        require(std::abs(top.width[0] * 3 * std::sin(hair::pi / 3) / hair::pi - .01) < 1e-9 &&
                    layers[1].width[0] == .05 && layers[1].roughness == D{.55},
                "incorrect width or backing");
        int near = std::count(top.roughness.begin(), top.roughness.begin() + 1000, .62);
        if (coils.traits.gray_distribution == "temples")
            require(near > 100 && near < 200, "silver temple bias missing or too strong");
        if (coils.traits.gray_distribution == "uniform")
            require(near == 100, "nonuniform silver distribution");
        Bundle subset(19);
        for (int i : {127, 183, 390})
            subset.append(top, i, top.p.data() + i * 19);
        require(subset.roughness == D{top.roughness[127], top.roughness[183], top.roughness[390]},
                "material lost across pose split");
    }
}
} // namespace
int main() try {
    @autoreleasepool {
        mask();
        transition_test();
        backing_test();
        anchors();
        geometry_test();
        silver_test();
        materials();
    }
    std::cout << "Coil geometry, density and silver distribution OK\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
