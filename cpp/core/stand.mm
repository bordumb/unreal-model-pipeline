// Map posed geometry to studio coordinates and measure sample percentiles.
#include "stand.hpp"
namespace skin {
template <class T> double percentile(std::vector<T> &v, double f) {
    require(!v.empty(), "no well-observed samples for skin statistics");
    double x = f * (v.size() - 1);
    size_t a = size_t(x);
    std::nth_element(v.begin(), v.begin() + a, v.end());
    double low = v[a];
    if (x == a)
        return low;
    return low + (double(*std::min_element(v.begin() + a + 1, v.end())) - low) * (x - a);
}

Stand::Stand(NSDictionary *doc) {
    scale = [doc[@"scale"] doubleValue];
    require(std::isfinite(scale) && scale > 0, "bad stand scale");
    for (int i = 0; i < 3; i++) {
        start[i] = [doc[@"start"][i] doubleValue];
        end[i] = [doc[@"end"][i] doubleValue];
        for (int j = 0; j < 3; j++)
            turn[i][j] = [doc[@"turn"][i][j] doubleValue];
    }
}

RGB Stand::there(const RGB &v) const {
    RGB out;
    for (int j = 0; j < 3; j++)
        out[j] = ((v[0] - start[0]) * turn[0][j] + (v[1] - start[1]) * turn[1][j] +
                  (v[2] - start[2]) * turn[2][j]) *
                     scale +
                 end[j];
    return out;
}

Doubles Stand::person(const Path &home, const std::string &view, const match::Mesh &mesh) const {
    Doubles out;
    for (auto part : {"head", "body"}) {
        if (view.empty() && std::string_view(part) == "head") {
            out = match::read_head(home / "shape/worn.npy", mesh.mean.size());
            continue;
        }
        auto file = home / "shape" / (view.empty() ? "body.bin" : "posed_" + view + "_" + part + ".bin");
        NSData *data = read_data(file);
        require(data.length % 12 == 0 && data.length <= INT_MAX, "bad posed mesh");
        if (out.empty())
            require(data.length / 4 == mesh.mean.size(), "posed head size mismatch");
        auto p = static_cast<const float *>(data.bytes);
        for (size_t i = 0; i < data.length / 4; i += 3) {
            auto a = p[i] - end[0], b = p[i + 1] - end[1], c = p[i + 2] - end[2];
            for (int j = 0; j < 3; j++) {
                double v = (turn[j][0] * a + turn[j][1] * b + turn[j][2] * c) / scale + start[j];
                require(std::isfinite(v), "invalid vertex");
                out.push_back(v);
            }
        }
    }
    for (int i : mesh.faces)
        require(i >= 0 && size_t(i) < out.size() / 3, "out-of-range face");
    return out;
}

template double percentile(Doubles &, double);
template double percentile(Floats &, double);
template double percentile(Bytes &, double);
} // namespace skin
