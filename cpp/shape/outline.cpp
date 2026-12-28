// Warp a projected boundary to the observed silhouette.
#include "outline.hpp"
#include "pose_neck.hpp"

namespace pose {
int OutlineTree::build(int lo, int hi) {
    int here = int(nodes.size());
    nodes.push_back({lo, hi});
    if (hi - lo <= 16)
        return here;
    Pair low = points[ids[lo]], high = low;
    for (int i = lo + 1; i < hi; i++)
        for (int j = 0; j < 2; j++) {
            low[j] = std::min(low[j], points[ids[i]][j]);
            high[j] = std::max(high[j], points[ids[i]][j]);
        }
    int axis = (high[1] - low[1]) > (high[0] - low[0]);
    if (high[axis] == low[axis])
        return here;
    int mid = (lo + hi) / 2;
    std::nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi,
                     [&](int a, int b) { return points[a][axis] < points[b][axis]; });
    double split = points[ids[mid]][axis];
    auto cut =
        std::partition(ids.begin() + lo, ids.begin() + mid, [&](int i) { return points[i][axis] < split; });
    int index = int(cut - ids.begin());
    if (index == lo) {
        split = std::nextafter(low[axis], INFINITY);
        index = int(std::partition(ids.begin() + lo, ids.begin() + hi,
                                   [&](int i) { return points[i][axis] < split; }) -
                    ids.begin());
    }
    if (index == lo || index == hi)
        return here;
    int left = build(lo, index), right = build(index, hi);
    nodes[here] = {lo, hi, left, right, axis, split};
    return here;
}

OutlineTree::OutlineTree(const Line &data) : points(data), ids(points.size()) {
    require(!points.empty(), "missing contour samples");
    std::iota(ids.begin(), ids.end(), 0);
    build(0, int(ids.size()));
}

OutlineTree::Best OutlineTree::nearest(Pair q) const {
    Best best;
    struct Cell {
        int node;
        Pair lower;
        double bound;
        bool operator<(const Cell &other) const { return bound > other.bound; }
    };
    std::priority_queue<Cell> queue;
    Cell current{0, {}, 0};
    while (true) {
        const auto &a = nodes[current.node];
        if (a.left >= 0) {
            double delta = q[a.axis] - a.split;
            auto other = current;
            current.node = delta < 0 ? a.left : a.right;
            other.node = delta < 0 ? a.right : a.left;
            other.lower[a.axis] = delta * delta;
            other.bound = other.lower[0] + other.lower[1];
            if (other.bound <= best.d)
                queue.push(other);
            continue;
        }
        for (int i = a.lo; i < a.hi; i++) {
            auto delta = points[ids[i]] - q;
            double d = dot(delta, delta);
            if (d < best.d)
                best = {ids[i], d};
        }
        if (queue.empty() || queue.top().bound > best.d)
            break;
        current = queue.top();
        queue.pop();
    }
    return best;
}

Boundary::Boundary(const cv::Mat &mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    require(!contours.empty(), "empty pose silhouette");
    auto &edge = *std::max_element(contours.begin(), contours.end(),
                                   [](auto &a, auto &b) { return a.size() < b.size(); });
    cv::Mat blurred, dx, dy;
    mask.convertTo(blurred, CV_32F);
    cv::GaussianBlur(blurred, blurred, {}, 3);
    cv::Sobel(blurred, dx, CV_32F, 1, 0);
    cv::Sobel(blurred, dy, CV_32F, 0, 1);
    for (auto p : edge) {
        if (p.x <= 2 || p.x >= mask.cols - 3 || p.y >= mask.rows - 3)
            continue;
        float x = -dx.at<float>(p), y = -dy.at<float>(p), n = std::max(1e-9f, std::sqrt(x * x + y * y));
        at.push_back({double(p.x), double(p.y)});
        way.push_back({x / n, y / n});
    }
    require(!at.empty(), "silhouette has no interior edge");
}

Warp::Warp(const Line &positions, const Line &shifts) : at(positions), go(shifts) {
    require(at.size() == go.size() && !at.empty(), "invalid contour interpolation");
}

Line Warp::sample(const Line &query) const {
    int n = std::min(60, int(at.size()));
    std::vector<Key> keys(query.size());
    parallel((int(query.size()) + 127) / 128, [&](int block) {
        std::vector<std::pair<double, int>> distances(at.size());
        for (int i = block * 128; i < std::min(int(query.size()), (block + 1) * 128); ++i) {
            for (size_t j = 0; j < at.size(); ++j) {
                auto d = at[j] - query[i];
                distances[j] = {dot(d, d), int(j)};
            }
            if (at.size() > size_t(n))
                std::nth_element(distances.begin(), distances.begin() + n, distances.end());
            for (int j = 0; j < n; j++)
                keys[i][j] = distances[j].second;
            std::sort(keys[i].begin(), keys[i].begin() + n);
        }
    });
    std::map<Key, int> index;
    std::vector<Work> groups;
    for (int i = 0; i < int(keys.size()); ++i) {
        auto [it, added] = index.try_emplace(keys[i], int(groups.size()));
        if (added)
            groups.push_back({keys[i], {}});
        groups[it->second].vertices.push_back(i);
    }
    Line result(query.size());
    std::vector<int> status(groups.size());
    parallel(int(groups.size()), [&](int k) {
        auto &task = groups[k];
        int side = n + 1;
        double matrix[61 * 61], rhs[2 * 61];
        int piv[61], nrhs = 2;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                double d = -length(at[task.ids[i]] - at[task.ids[j]]);
                matrix[i * side + j] = matrix[j * side + i] = d;
            }
            matrix[i * side + i] = 20;
            matrix[i * side + n] = matrix[n * side + i] = 1;
            rhs[i] = go[task.ids[i]][0];
            rhs[side + i] = go[task.ids[i]][1];
        }
        matrix[n * side + n] = 0;
        rhs[n] = rhs[side + n] = 0;
        dgesv_(&side, &nrhs, matrix, &side, piv, rhs, &side, &status[k]);
        if (status[k])
            return;
        for (int i : task.vertices) {
            Pair value{rhs[n], rhs[side + n]};
            for (int j = 0; j < n; ++j) {
                double d = length(at[task.ids[j]] - query[i]);
                value[0] -= d * rhs[j];
                value[1] -= d * rhs[side + j];
            }
            result[i] = value;
        }
    });
    for (int code : status)
        require(!code, "singular outline warp");
    return result;
}

void follow(const StageContext &ctx, D &p, const Mesh &mesh, const Camera &cam, const cv::Mat &area) {
    auto start = Clock::now();
    int w = cam.width, h = cam.height;
    auto a = seen(cam, {0, 6, 166}), b = seen(cam, {0, -5, 173});
    double px = cam.zoom / length(cam.at - V{0, 6, 172});
    require(px > 0 && px < 2048, "invalid pose magnification");
    const bool profile = std::abs(b[0] - a[0]) > 4 * px;
    const D rig = profile ? p : D{};
    auto cut = [&](double x) {
        return profile
                   ? a[1] + (b[1] - a[1]) * std::clamp((x - a[0]) / (b[0] - a[0]), 0., 1.)
                   : a[1];
    };
    int size = 2 * int(.25 * px) + 1;
    cv::Mat person, skinmask, nohair;
    cv::morphologyEx((area != 0) / 255, person, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    cv::dilate(area == 1, skinmask, cv::Mat::ones(5, 5, CV_8U));
    cv::erode(area != 2, nohair, cv::Mat::ones(15, 15, CV_8U));
    Boundary observed(person);
    OutlineTree tree(observed.at);
    note(ctx, "pose.outline", start);
    constexpr int rounds = 8;
    for (int round = 0; round < rounds; round++) {
        auto turn = Clock::now();
        D depth;
        match::raster(ctx, cam, mesh, p, depth);
        cv::Mat mask(h, w, CV_8U);
        auto ptr = mask.ptr<unsigned char>();
        for (int i = 0; i < w * h; i++)
            ptr[i] = std::isfinite(depth[i]);
        Boundary current(mask);
        std::map<Pair, Pair> unique;
        for (size_t i = 0; i < current.at.size(); i += 6) {
            Pair q = current.at[i], dir = current.way[i];
            if (q[1] <= cut(q[0])) {
                unique.emplace(q, Pair{});
                continue;
            }
            auto hit = tree.nearest(q);
            Pair target = observed.at[hit.id];
            int x = int(target[0]), y = int(target[1]);
            bool skin = skinmask.at<unsigned char>(y, x) && nohair.at<unsigned char>(y, x);
            bool beyond = !person.at<unsigned char>(int(q[1]), int(q[0]));
            double far = std::sqrt(hit.d);
            auto gap = target - q, across = dir * dot(gap, dir);
            if (far < 4 * px && dot(dir, observed.way[hit.id]) > .5 && (skin || beyond) &&
                length(gap - across) < .3 * far + 3)
                unique.emplace(q, across);
        }
        Line at, go, query;
        for (auto &[point, delta] : unique) {
            at.push_back(point);
            go.push_back(delta);
        }
        D xy, z;
        match::project(cam, p, xy, z);
        I ids;
        for (int i = 0; i < int(z.size()); i++) {
            double x = xy[2 * i], y = xy[2 * i + 1];
            if (y > cut(x) && x > -.3 * w && x < 1.3 * w && y < 1.3 * h) {
                query.push_back({std::clamp(x, 0., double(w)), std::clamp(y, 0., double(h))});
                ids.push_back(i);
            }
        }
        auto t = Clock::now();
        auto warp = Warp(at, go).sample(query);
        note(ctx, "pose.rbf", t);
        for (size_t i = 0; i < ids.size(); i++) {
            int v = ids[i];
            double amount = std::clamp((xy[2 * v + 1] - cut(xy[2 * v])) / px, 0., 1.);
            V delta = (row(cam, 0) * (warp[i][0] * amount) + row(cam, 1) * (warp[i][1] * amount)) *
                      (z[v] / cam.zoom);
            for (int j = 0; j < 3; j++)
                p[3 * v + j] += delta[j];
        }
        note(ctx, "pose.follow", turn);
        if (profile && round + 1 == rounds) {
            auto begin = Clock::now();
            D edge;
            for (const auto &q : current.at)
                edge.insert(edge.end(), q.begin(), q.end());
            pose_neck::smooth(int(z.size()), rig.data(), p.data(), xy.data(), int(current.at.size()),
                              edge.data(), px);
            note(ctx, "pose.profile_neck", begin);
        }
    }
}
} // namespace pose
