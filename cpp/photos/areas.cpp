// Build photo masks from tracked landmarks and face contours.
#include "areas.hpp"
#include "reader_resample.hpp"

namespace reader {
Mat border(const Mat &mask, int connectivity) {
    Mat labels;
    int n = cv::connectedComponents(mask, labels, connectivity, CV_32S, cv::CCL_WU);
    vector<uchar> touched(n);
    for (int x = 0; x < labels.cols; x++)
        touched[labels.at<int>(0, x)] = 255;
    for (int y = 0; y < labels.rows; y++) {
        touched[labels.at<int>(y, 0)] = 255;
        touched[labels.at<int>(y, labels.cols - 1)] = 255;
    }
    touched[0] = 0;
    Mat result(mask.size(), CV_8U);
    for (int i = 0; i < int(mask.total()); i++)
        result.data[i] = touched[labels.at<int>(i)];
    return result;
}

F3 median_color(const Mat &image, const Mat &mask) {
    F3 result;
    for (int c = 0; c < 3; c++) {
        D sample;
        for (int i = 0; i < int(image.total()); i++)
            if (mask.data[i])
                sample.push_back(image.depth() == CV_32F ? image.at<F3>(i)[c] : image.at<U3>(i)[c]);
        result[c] = float(quantile(std::move(sample)));
    }
    return result;
}

Mat wall(const Mat &im) {
    int w = 160, h = max(1, cvRound(160. * im.rows / im.cols)), n = w * h;
    Mat small = shrink(im, w, h);
    cv::min(small, 1, small);
    cv::max(small, 0, small);
    cv::sqrt(small, small);
    Mat known = Mat::zeros(h, w, CV_8U), basis(n, 15, CV_64F);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            known.at<uchar>(y, x) = y < 8 || (y < h / 3 && (x < 8 || x >= w - 8)) ? 255 : 0;
            double u = 2. * x / (w - 1) - 1, v = 2. * y / max(1, h - 1) - 1;
            auto row = basis.ptr<double>(y * w + x);
            double a = 1;
            for (int i = 0; i < 5; i++, a *= u) {
                double b = a;
                for (int j = 0; j < 5 - i; j++, b *= v)
                    *row++ = b;
            }
        }
    auto color = median_color(small, known);
    Mat shade(n, 3, CV_64F);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < 3; k++)
            shade.at<double>(i, k) = color[k];
    for (int round = 0; round < 40; round++) {
        Mat like(h, w, CV_8U);
        for (int i = 0; i < n; i++) {
            bool valid = true;
            for (int k = 0; k < 3; k++)
                valid &= abs(small.at<F3>(i)[k] - shade.at<double>(i, k)) < .024;
            like.data[i] = valid;
        }
        Mat region = border(like, 4);
        if (round > 3 && cv::countNonZero(region != known) == 0)
            break;
        known = region;
        int count = cv::countNonZero(known), m = round < 2 ? 1 : 15;
        if (count < 60)
            break;
        Mat a(count, m, CV_64F), values(count, 3, CV_64F);
        int j = 0;
        for (int i = 0; i < n; i++)
            if (known.data[i]) {
                copy_n(basis.ptr<double>(i), m, a.ptr<double>(j));
                for (int k = 0; k < 3; k++)
                    values.at<double>(j, k) = small.at<F3>(i)[k];
                j++;
            }
        Mat gram = a.t() * a, rhs = a.t() * values, fit;
        for (int i = 1; i < m; i++)
            gram.at<double>(i, i) += .001 * count;
        require(cv::solve(gram, rhs, fit, cv::DECOMP_CHOLESKY), "wall fit failed");
        shade = basis.colRange(0, m) * fit;
    }
    Mat expanded, prob(im.size(), CV_32F);
    shade.reshape(3, h).convertTo(expanded, CV_32F);
    expanded = enlarge(expanded, im.cols, im.rows);
    for (int i = 0; i < int(im.total()); i++) {
        float q = 0;
        for (int k = 0; k < 3; k++) {
            float d = (sqrt(im.at<F3>(i)[k]) - expanded.at<F3>(i)[k]) / .04f;
            q += d * d;
        }
        prob.at<float>(i) = expf(-q);
    }
    return prob;
}

Curve outline(const Mat &probability) {
    Mat s;
    cv::GaussianBlur(probability, s, {}, 1.);
    int w = s.cols, h = s.rows;
    unordered_map<int, P> pos;
    unordered_map<int, vector<int>> graph;
    for (int y = 0; y < h - 1; y++)
        for (int x = 0; x < w - 1; x++) {
            float p[] = {s.at<float>(y, x), s.at<float>(y, x + 1), s.at<float>(y + 1, x + 1),
                         s.at<float>(y + 1, x)};
            int mask = 0;
            for (int k = 0; k < 4; k++)
                mask |= int(p[k] > .5f) << k;
            if (mask == 0 || mask == 15)
                continue;
            int base = (y * w + x) * 2;
            int keys[] = {base, base + 3, base + 2 * w, base + 1};
            P corner[] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            int edge[4], n = 0;
            for (int i = 0; i < 4; i++) {
                int j = (i + 1) & 3;
                if ((p[i] > .5f) == (p[j] > .5f))
                    continue;
                double f = (.5 - double(p[i])) / (double(p[j]) - p[i]);
                pos[keys[i]] = P(x, y) + corner[i] + (corner[j] - corner[i]) * f;
                edge[n++] = keys[i];
            }
            if (n == 4 && mask == 5)
                swap(edge[1], edge[3]);
            for (int i = 0; i < n; i += 2) {
                graph[edge[i]].push_back(edge[i + 1]);
                graph[edge[i + 1]].push_back(edge[i]);
            }
        }
    Curve best;
    unordered_set<int> used;
    for (int open : {1, 2})
        for (auto &[first, next] : graph) {
            if (int(next.size()) != open || used.contains(first))
                continue;
            int node = first, previous = -1;
            Curve segment;
            do {
                used.insert(node);
                segment.push_back(pos.at(node));
                auto &out = graph.at(node);
                int q = out[0] == previous ? (out.size() == 1 ? -1 : out[1]) : out[0];
                previous = node;
                node = q;
            } while (node >= 0 && !used.contains(node));
            if (node == first)
                segment.push_back(segment.front());
            if (segment.size() > best.size())
                best.swap(segment);
        }
    require(best.size() > 1, "missing outline");
    if (best.front().x < best.back().x)
        reverse(best.begin(), best.end());
    double length = 0;
    for (size_t i = 1; i < best.size(); i++)
        length += cv::norm(best[i] - best[i - 1]);
    return even(best, max(2, int(length / 3.)));
}

Mat between(cv::Size size, const Curve &up, const Curve &low, double less) {
    Mat room = Mat::zeros(size * 4, CV_8U);
    vector<cv::Point> ring;
    auto put = [&](P q) { ring.emplace_back(cvRound((q.x + .5) * 4 - .5), cvRound((q.y + .5) * 4 - .5)); };
    for (auto p : up)
        put(p);
    if (cv::norm(up.back() - low.back()) < cv::norm(up.back() - low.front()))
        for (auto p = low.rbegin(); p != low.rend(); p++)
            put(*p);
    else
        for (auto p : low)
            put(p);
    cv::fillPoly(room, vector<vector<cv::Point>>{ring}, cv::Scalar(1));
    int n = int(8 * less) | 1;
    if (n > 1)
        cv::erode(room, room, cv::getStructuringElement(cv::MORPH_ELLIPSE, {n, n}));
    Mat out(size, CV_32F);
    for (int y = 0; y < size.height; y++)
        for (int x = 0; x < size.width; x++) {
            int sum = 0;
            for (int j = 0; j < 4; j++) {
                auto *row = room.ptr<uchar>(4 * y + j) + 4 * x;
                sum += row[0] + row[1] + row[2] + row[3];
            }
            out.at<float>(y, x) = sum / 16.f;
        }
    return out;
}

void face_patch(Mat &mask, const Curve &marks, initializer_list<Pair> ranges) {
    vector<cv::Point2f> points, hull;
    vector<cv::Point> poly;
    for (auto range : ranges)
        for (int i = int(range[0]); i < int(range[1]); i++)
            points.emplace_back(marks[i]);
    cv::convexHull(points, hull);
    for (auto q : hull)
        poly.emplace_back(cvRound(q.x), cvRound(q.y));
    cv::fillConvexPoly(mask, poly, cv::Scalar(255));
}

// A detached chin edge can otherwise seed the scalp matte over the whole beard.
// Match photos.areas.chin_fibres and spare tall hanging locks and connected hair.
static void chin_fibres(Mat &field, const Curve &marks, double high) {
    const P chin = marks[0];
    double low = marks[52].y;
    for (int k = 53; k < 72; ++k)
        low = max(low, marks[k].y);
    Mat labels, stats, centres;
    int n = cv::connectedComponentsWithStats(field == 2, labels, stats, centres);
    for (int i = 1; i < n; ++i) {
        const int *s = stats.ptr<int>(i);
        cv::Rect box(s[cv::CC_STAT_LEFT], s[cv::CC_STAT_TOP], s[cv::CC_STAT_WIDTH], s[cv::CC_STAT_HEIGHT]);
        if (box.y <= low || box.width < box.height || box.width >= .8 * high ||
            box.br().y >= chin.y + .55 * high || s[cv::CC_STAT_AREA] <= .002 * high * high)
            continue;
        Mat part = labels(box) == i;
        for (int y = 0; y < box.height; ++y) {
            bool hit = false;
            for (int x = 0; x < box.width; ++x) {
                P delta = P(x + box.x, y + box.y) - chin;
                if (part.at<uchar>(y, x) && delta.dot(delta) < (.12 * high) * (.12 * high)) {
                    hit = true;
                    break;
                }
            }
            if (hit) {
                field(box).setTo(1, part);
                break;
            }
        }
    }
}

void areas(const StageContext &ctx, Photo &v) {
    auto t = Clock::now();
    auto &im = v.im;
    int w = im.cols, h = im.rows;
    Mat linear(im.size(), CV_32FC3);
    float lut[256];
    for (int i = 0; i < 256; i++)
        lut[i] = pow(i / 255., 2.2);
    for (int i = 0; i < w * h * 3; i++)
        linear.ptr<float>()[i] = lut[im.data[i]];
    auto prob = wall(linear);
    auto edge = outline(prob);
    match::note(ctx, "read.wall", t);
    t = Clock::now();
    auto eyes = (v.marks[38] + v.marks[88]) * .5;
    double high = cv::norm(v.marks[0] - eyes);
    Mat person = ~border(prob > .5, 8), inside;
    cv::distanceTransform(person, inside, cv::DIST_L2, 5);
    Mat face = Mat::zeros(h, w, CV_8U), reject = Mat::zeros(h, w, CV_8U), skin;
    face_patch(face, v.marks, {{0, 33}, {43, 52}, {97, 106}});
    for (auto range : {Pair{43, 52}, Pair{97, 106}, Pair{33, 43}, Pair{87, 97}, Pair{52, 72}})
        face_patch(reject, v.marks, {range});
    cv::dilate(reject, reject, Mat::ones(9, 9, CV_8U));
    cv::erode(face, skin, Mat::ones(15, 15, CV_8U));
    Mat hair = person & (inside > .02 * high) & (inside < .10 * high);
    for (int i = 0; i < w * h; i++) {
        int y = i / w;
        if (reject.data[i] || y <= eyes.y || y >= v.marks[86].y + .10 * high)
            skin.data[i] = 0;
        if (y >= eyes.y - .55 * high)
            hair.data[i] = 0;
    }
    Mat lab;
    cv::GaussianBlur(im, lab, {}, .01 * high);
    cv::cvtColor(lab, lab, cv::COLOR_BGR2Lab);
    auto a = median_color(lab, hair), b = median_color(lab, skin);
    Mat asked(im.size(), CV_8U);
    for (int i = 0; i < w * h; i++) {
        F3 q = lab.at<U3>(i);
        auto distance = [&](F3 d) {
            d[0] *= .5;
            return d.dot(d);
        };
        bool closer = distance(q - a) < distance(q - b);
        asked.data[i] = person.data[i] ? ((closer && i / w < v.marks[0].y) ? cv::GC_PR_BGD : cv::GC_PR_FGD)
                                       : cv::GC_BGD;
        if (!closer)
            hair.data[i] = 0;
        if (hair.data[i])
            asked.data[i] = cv::GC_BGD;
        if (skin.data[i])
            asked.data[i] = cv::GC_FGD;
    }
    Mat painted = im.clone();
    auto color = median_color(im, hair);
    painted.setTo(cv::Scalar(int(color[0]), int(color[1]), int(color[2])), ~person);
    cv::cvtColor(painted, painted, cv::COLOR_BGR2Lab);
    Mat bg, fg;
    match::note(ctx, "read.seed", t);
    t = Clock::now();
    cv::grabCut(painted, asked, {}, bg, fg, 6, cv::GC_INIT_WITH_MASK);
    match::note(ctx, "read.grabcut", t);
    t = Clock::now();
    auto &field = v.areas;
    field.create(im.size(), CV_8U);
    for (int i = 0; i < w * h; i++)
        field.data[i] = person.data[i] ? ((asked.data[i] & 1) ? 1 : 2) : 0;
    Mat labels;
    int n = cv::connectedComponents(field == 2, labels);
    vector<bool> on(n);
    for (int i = 0; i < w * h; i++)
        if (hair.data[i] && field.data[i] == 2)
            on[labels.at<int>(i)] = true;
    for (int i = 0; i < w * h; i++)
        if (field.data[i] == 2 && face.data[i] && !on[labels.at<int>(i)])
            field.data[i] = 1;
    chin_fibres(field, v.marks, high);
    n = cv::connectedComponents(field == 1, labels);
    I count(n);
    for (int i = 0; i < w * h; i++)
        count[labels.at<int>(i)]++;
    for (int i = 0; i < w * h; i++)
        if (field.data[i] == 1 && count[labels.at<int>(i)] < .002 * high * high && i / w < eyes.y)
            field.data[i] = 2;
    if (v.front()) {
        Curve line;
        P start = eyes - P(0, .18 * high);
        for (int angle = -88; angle <= 88; angle += 2) {
            P dir(sin(angle * deg), -cos(angle * deg));
            int first = -1;
            for (int i = 0; i * .5 < 1.6 * high; i++) {
                P q = start + dir * (i * .5);
                int x = cvRound(q.x), y = cvRound(q.y);
                if (x < 0 || y < 0 || x >= w || y >= h)
                    break;
                if (field.at<uchar>(y, x) == 1)
                    first = -1;
                else if (first < 0 && i > .2 * high)
                    first = i;
                if (first >= 0 && i - first >= int(.06 * high))
                    break;
            }
            if (first >= 0) {
                P q = start + dir * (first * .5);
                if (field.at<uchar>(cvRound(q.y), cvRound(q.x)) == 2)
                    line.push_back(q);
            }
        }
        if (line.size() > 10)
            v.places[@"hairline"] = place(line, .8);
        for (string side : {"l", "r"}) {
            auto room = between(im.size(), v.tracks.at("crv_eyelid_upper_" + side).at,
                                v.tracks.at("crv_eyelid_lower_" + side).at, 0);
            field.setTo(3, room > .5);
        }
    }
    Curve skin_edge, hair_edge;
    for (auto p : edge) {
        int counts[4]{};
        for (int dx : {-4, 0, 4})
            for (int dy : {-4, 0, 4}) {
                int x = clamp(cvRound(p.x) + dx, 0, w - 1), y = clamp(cvRound(p.y) + dy, 0, h - 1);
                counts[field.at<uchar>(y, x)]++;
            }
        int k = int(max_element(counts + 1, counts + 4) - counts);
        if (counts[k] && k != 3)
            (k == 1 ? skin_edge : hair_edge).push_back(p);
    }
    v.places[@"outline_skin"] = place(skin_edge);
    v.places[@"outline_hair"] = place(hair_edge);
    match::note(ctx, "read.contours", t);
}
} // namespace reader
