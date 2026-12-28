// Refine ear placement from projected edges.
#include "ears.hpp"
#include "reader_resample.hpp"
#include "core/transfer.hpp"

namespace reader {
NSDictionary *part(const StageContext &ctx, const Photo &photo, const Basis &basis, D head, string name) {
    auto t = Clock::now();
    auto &m = basis.mesh;
    Camera cam = photo.camera;
    bool left = name != "ear_r", nose = name == "nose";
    Mat picture = photo.im;
    if (!left) {
        for (size_t i = 0; i < head.size(); i += 3)
            head[i] = -head[i];
        cam.at[0] *= -1;
        cam.mid[0] = cam.width - 1 - cam.mid[0];
        cam.axes = match::axes(-photo.q[0] * deg, photo.q[1] * deg, -photo.q[2] * deg);
        picture = Mat();
        cv::flip(photo.im, picture, 1);
    }
    I points;
    D depths;
    vector<bool> includes(head.size() / 3);
    for (int i : basis.verts) {
        auto [x, y, z] = vertex(m.mean.data(), i);
        if (!left)
            x = -x;
        if (nose ? (abs(x) < 2.4 && y > 10.9 && z > 173.6 && z < 177.5)
                 : (x > 7.5 && z > 173.3 && z < 180.5 && y > -2.6 && y < 1.5)) {
            points.push_back(i);
            includes[i] = true;
            depths.push_back(local(cam, vertex(head.data(), i))[2]);
        }
    }
    double scale = 27 / (cam.zoom / quantile(depths));
    require(scale > 0 && scale * picture.cols < 8192 && scale * picture.rows < 8192,
            "invalid local crop scale");
    Mat table(1, 256, CV_32F), linear, im;
    for (int i = 0; i < 256; i++) {
        float v = i / 255.f;
        table.at<float>(i) = srgb::decode(v);
    }
    cv::LUT(picture, table, linear);
    int cols = cvRound(scale * linear.cols), rows = cvRound(scale * linear.rows);
    im = scale < 1 ? shrink(linear, cols, rows, scale) : enlarge(linear, cols, rows, scale);
    cv::min(im, 1, im);
    cv::max(im, 0, im);
    cam = resized(cam, im.size(), scale);
    Curve spots;
    P corner(INFINITY, INFINITY), end(-INFINITY, -INFINITY);
    for (int i : points) {
        auto [x, y] = seen(cam, vertex(head.data(), i));
        spots.emplace_back(x, y);
        corner.x = min(corner.x, x - 50);
        corner.y = min(corner.y, y - 50);
        end.x = max(end.x, x + 50);
        end.y = max(end.y, y + 50);
    }
    corner = {trunc(corner.x), trunc(corner.y)};
    int w = int(end.x - corner.x), h = int(end.y - corner.y);
    require(w > 1 && w < 2000 && h > 1 && h < 2000, "invalid projected crop");
    Fields fields(im);
    auto lights = lamps(ctx, m, head, cam, fields.bright);
    cam.mid[0] -= corner.x;
    cam.mid[1] -= corner.y;
    cam.width = w;
    cam.height = h;
    Reach reach(ctx, m, head, cam, 120);
    Mat on = Mat::zeros(h, w, CV_8U);
    for (int i = 0; i < w * h; i++)
        if (reach.faces[i] >= 0) {
            auto f = m.faces.data() + 3 * reach.faces[i];
            on.data[i] = includes[f[0]] && includes[f[1]] && includes[f[2]];
        }
    Edges lines(on, reach.depth);
    auto best = pull(ctx, fields, reach, on, lines.rim, lines.near, corner, lights[0]);
    auto other = pull(ctx, fields, reach, on, lines.rim, lines.near, corner, lights[1]);
    if (other.shade < best.shade)
        best = other;
    auto &move = best.move;
    lines.slide(move, fields, 9, 2);
    lines.slide(move, fields, 5, 1.2);
    auto back = [&](P p) {
        p = (p + P(.5, .5)) * (1 / scale) - P(.5, .5);
        if (!left)
            p.x = picture.cols - 1 - p.x;
        return p;
    };
    I found;
    Curve dirs;
    D held = lines.edge_strength(move, fields, 1.2, 1.5, found, dirs);
    auto &rim = lines.rim;
    if (!nose) {
        Mat mask = photo.areas == 1, one, skin;
        mask.convertTo(one, CV_32F, 1. / 255);
        cv::merge(vector<Mat>{one, one}, skin);
        Curve wrong;
        for (int i = 0; i < int(rim.size()); i++) {
            auto p = rim[i] - lines.near[i] * 3;
            if (isfinite(reach.depth[clamp(cvRound(p.y), 0, h - 1) * w + clamp(cvRound(p.x), 0, w - 1)]))
                continue;
            auto here = coord(move, rim[i]);
            double sum = 0;
            for (int k : {4, 6, 8, 10})
                sum += coord(skin, back(here - dirs[i] * k)).x;
            if (sum > 2.4)
                wrong.push_back(rim[i]);
        }
        if (!wrong.empty())
            for (int i = 0; i < int(rim.size()); i++)
                for (auto p : wrong)
                    if (dist2(p - rim[i]) < 16.2 * 16.2) {
                        held[i] = 0;
                        break;
                    }
    }
    Curve spot, line;
    D sure;
    auto ids = [NSMutableArray array];
    for (int i = 0; i < int(points.size()); i++) {
        P q = spots[i] - corner;
        int x = cvRound(q.x), y = cvRound(q.y);
        require(x >= 0 && x < w && y >= 0 && y < h, "projected point outside crop");
        if (!(abs(reach.depth[y * w + x] - depths[i]) < .1))
            continue;
        I closest = nearest(rim, q, 12);
        int first = closest.front();
        if (dist2(q - rim[first]) >= 9)
            continue;
        int count = 0;
        double trust = 0;
        for (int j : closest)
            if (dist2(q - rim[j]) < 64) {
                count++;
                trust += held[j];
            }
        spot.push_back(back(coord(move, q)));
        sure.push_back(best.cost < 1 ? .7 * min(1., 2 * trust / count) : 0.);
        auto direction = dirs[first];
        if (!left)
            direction.x *= -1;
        line.push_back(direction);
        [ids addObject:@(points[i])];
    }
    auto out = place(spot, sure);
    out[@"points"] = ids;
    out[@"across"] = xy(line, 1000);
    out[@"misfit"] = @(rounded(best.cost));
    match::note(ctx, ("read." + photo.name + "." + name).c_str(), t);
    return out;
}
} // namespace reader
