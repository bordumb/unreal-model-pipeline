// Slide projected outlines to nearby image edges.
#include "edge_warp.hpp"
#include "core/ordered_neighbors.hpp"

namespace reader {
double dist2(P p) { return p.dot(p); }

P unit(P p) { return p * (1 / (cv::norm(p) + 1e-9)); }

I nearest(const Curve &points, P p, int count) {
    count = min(count, int(points.size()));
    vector<pair<double, int>> distance;
    for (int i = 0; i < int(points.size()); i++)
        distance.emplace_back(dist2(points[i] - p), i);
    partial_sort(distance.begin(), distance.begin() + count, distance.end());
    I ids;
    for (int i = 0; i < count; i++)
        ids.push_back(distance[i].second);
    return ids;
}

cv::Vec2f sample2(const Mat &field, P p) {
    float x = clamp(float(p.x), 0.f, float(field.cols - 1)),
          y = clamp(float(p.y), 0.f, float(field.rows - 1));
    int a = int(x), b = int(y), u = min(a + 1, field.cols - 1), v = min(b + 1, field.rows - 1);
    x -= a;
    y -= b;
    auto mix = [](cv::Vec2f a, cv::Vec2f b, float t) {
        return cv::Vec2f(std::fma(t, b[0] - a[0], a[0]), std::fma(t, b[1] - a[1], a[1]));
    };
    auto row = [&](int i) { return mix(field.at<cv::Vec2f>(i, a), field.at<cv::Vec2f>(i, u), x); };
    return mix(row(b), row(v), y);
}

P coord(const Mat &field, P p) {
    auto v = sample2(field, p);
    return {v[0], v[1]};
}

double radial(P v) {
    double x = dist2(v);
    return x > 0 ? .5 * x * log(x) : 0;
}

void subsample(I &v) {
    using U = unsigned __int128;
    U state = (U(0x1aa1b5345996452d) << 64) | 0x09585eb7a69561e3;
    constexpr U inc = (U(0x418ddadb3af71a82) << 64) | 0x588133bc447873a9;
    constexpr U mul = (U(0x2360ed051fc65da4) << 64) | 0x4385df649fccf645;
    uint64_t word = 0;
    bool high = false;
    for (uint32_t i = v.size() - 1; i > 0; i--) {
        uint32_t j;
        do {
            if (!high) {
                state = state * mul + inc;
                word = std::rotr(uint64_t(state >> 64) ^ uint64_t(state), int(state >> 122));
            }
            j = uint32_t(word >> (high ? 32 : 0)) & (std::bit_ceil(i + 1) - 1);
            high = !high;
        } while (j > i);
        swap(v[i], v[j]);
    }
    if (v.size() > 400)
        v.resize(400);
}

static P warp_field(const geometry::OrderedNeighbors &tree, const Curve &sites, const Curve &offsets, P q) {
    I ids(std::min(80, int(sites.size())));
    tree.query(V{q.x, q.y, 0.}, ids);
    std::sort(ids.begin(), ids.end());
    int n = int(ids.size());
    Mat a = Mat::zeros(n + 3, n + 3, CV_64F), b = Mat::zeros(n + 3, 2, CV_64F), x;
    for (int i = 0; i < n; i++) {
        auto p = sites[ids[i]];
        for (int j = 0; j < i; j++)
            a.at<double>(i, j) = a.at<double>(j, i) = radial(p - sites[ids[j]]);
        a.at<double>(i, i) = 20;
        a.at<double>(i, n) = a.at<double>(n, i) = 1;
        a.at<double>(i, n + 1) = a.at<double>(n + 1, i) = p.x;
        a.at<double>(i, n + 2) = a.at<double>(n + 2, i) = p.y;
        b.at<double>(i, 0) = offsets[ids[i]].x;
        b.at<double>(i, 1) = offsets[ids[i]].y;
    }
    require(cv::solve(a, b, x), "singular local edge displacement");
    auto pair_at = [&](int i) { return P(x.at<double>(i, 0), x.at<double>(i, 1)); };
    P result = pair_at(n) + pair_at(n + 1) * q.x + pair_at(n + 2) * q.y;
    for (int i = 0; i < n; i++)
        result += pair_at(i) * radial(q - sites[ids[i]]);
    return result;
}

Edges::Edges(const Mat &on, const D &far) {
    Curve behind;
    int w = on.cols, h = on.rows;
    for (auto d : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)})
        for (int i = 0; i < w * h; i++)
            if (on.data[i]) {
                int x = i % w, y = i / w;
                if (far[((y + d.y + h) % h) * w + (x + d.x + w) % w] - far[i] > .12) {
                    rim.push_back(P(x, y) + P(d) * .5);
                    behind.push_back(d);
                }
            }
    require(!rim.empty(), "no visible rim");
    for (P q : rim) {
        I ids;
        P sum{}, out{};
        double xx = 0, xy = 0, yy = 0;
        int count = 0;
        for (int i = 0; i < int(rim.size()); i++) {
            P v = rim[i] - q;
            double d = dist2(v);
            if (d <= 36)
                ids.push_back(i);
            if (d <= 16)
                out += behind[i];
            if (d <= 25) {
                sum += v;
                xx += v.x * v.x;
                xy += v.x * v.y;
                yy += v.y * v.y;
                count++;
            }
        }
        beside.push_back(std::move(ids));
        if (count <= 2) {
            near.emplace_back();
            continue;
        }
        double turn =
            .5 * atan2(2 * (xy - sum.x * sum.y / count), xx - yy - (sum.x * sum.x - sum.y * sum.y) / count);
        P n(-sin(turn), cos(turn));
        if (std::abs(n.y) < 1e-15)
            n.y = 0;
        near.push_back(n.dot(out) + 1e-9 > 0 ? -n : n);
    }
}

P Edges::across(const Mat &move, int i) const {
    P d = coord(move, rim[i] + near[i] * 2) - coord(move, rim[i]);
    float x = d.x, y = d.y, s = std::sqrt(x * x + y * y) + 1e-9f;
    return P(float(x / s), float(y / s));
}

D Edges::edge_strength(const Mat &move, Fields &fields, double sigma, double reach, I &found,
                       Curve &dirs) const {
    Mat bright = edges(fields.bright, sigma), tint = slopes(blur_plane(fields.red, sigma));
    int n = int(rim.size()), m = int(reach * 4 + 1);
    D strength(n * m), cost(n * m), result(n);
    for (int i = 0; i < n; i++) {
        P here = coord(move, rim[i]), dir = across(move, i);
        dirs.push_back(dir);
        for (int j = 0; j < m; j++) {
            double way = .5 * j - reach;
            P q = here + dir * way;
            double a = dir.dot(coord(bright, q)) + 2 * abs(dir.dot(coord(tint, q)));
            strength[i * m + j] = a;
            cost[i * m + j] = .25 * pow(way / reach, 2) - a / (abs(a) + .05);
        }
    }
    if (reach == 1.5) {
        for (int i = 0; i < n; i++) {
            double s = *max_element(strength.begin() + i * m, strength.begin() + (i + 1) * m);
            result[i] = max(s, 0.) / (abs(s) + .05);
        }
    } else {
        D shared = cost, tmp(n * m);
        for (int pass = 0; pass < 6; pass++) {
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++) {
                    double sum = 0;
                    for (int k : beside[i])
                        sum += shared[k * m + j];
                    tmp[i * m + j] = cost[i * m + j] + .8 * sum / beside[i].size();
                }
            shared.swap(tmp);
        }
        for (int i = 0; i < n; i++) {
            auto start = shared.begin() + i * m;
            int j = int(min_element(start, start + m) - start);
            if (j > 0 && j < m - 1 && strength[i * m + j] > .01)
                found.push_back(i);
            result[i] = j * .5 - reach;
        }
    }
    D filtered;
    for (auto &neighbors : beside) {
        D v;
        for (int j : neighbors)
            v.push_back(result[j]);
        filtered.push_back(quantile(std::move(v)));
    }
    return filtered;
}

void Edges::slide(Mat &move, Fields &fields, double reach, double sigma) const {
    I found;
    Curve dirs;
    auto go = edge_strength(move, fields, sigma, reach, found, dirs);
    if (found.size() < 20)
        return;
    subsample(found);
    Curve sites, offsets;
    for (int i : found) {
        sites.push_back(rim[i]);
        offsets.push_back(dirs[i] * go[i]);
    }
    int w = move.cols, h = move.rows;
    for (int y = 0; y < 6; y++)
        for (int x = 0; x < 6; x++) {
            P p((w - 1) / 5. * x, (h - 1) / 5. * y);
            if (x == 5)
                p.x = w - 1;
            if (y == 5)
                p.y = h - 1;
            if (dist2(rim[nearest(rim, p, 1)[0]] - p) > 625) {
                sites.push_back(p);
                offsets.emplace_back();
            }
        }
    vector<V> pool;
    for (auto v : sites)
        pool.push_back(V{v.x, v.y, 0.});
    geometry::OrderedNeighbors tree(pool, 10);
    Mat coarse((h + 5) / 6, (w + 5) / 6, CV_32FC2);
    for (int y = 0; y < coarse.rows; y++)
        for (int x = 0; x < coarse.cols; x++) {
            auto p = warp_field(tree, sites, offsets, P(x * 6, y * 6));
            coarse.at<cv::Vec2f>(y, x) = {float(p.x), float(p.y)};
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            move.at<cv::Vec2f>(y, x) += sample2(coarse, P(x / 6., y / 6.));
}
} // namespace reader
