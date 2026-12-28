// Read the head basis, skin topology and tracked landmark attachments.
#include "heads.hpp"
#include "read_trust.hpp"

namespace solve {
V vertex(const double *p, int i) { return {p[3 * i], p[3 * i + 1], p[3 * i + 2]}; }

double num(id value) {
    require([value isKindOfClass:NSNumber.class] && std::isfinite([value doubleValue]),
            "invalid measurement");
    return [value doubleValue];
}

int index(id value, int count) {
    double x = num(value);
    require(x >= 0 && x < count && x == std::floor(x), "point outside skin");
    return int(x);
}

NSArray *array(id value, size_t size) {
    require([value isKindOfClass:NSArray.class] && (size == SIZE_MAX || [value count] == size),
            "wrong measurement count");
    return value;
}

NSDictionary *dict(id value) {
    require([value isKindOfClass:NSDictionary.class], "malformed observation");
    return value;
}

template <size_t N> Vec<N> vec(NSArray *a) {
    array(a, N);
    Vec<N> result;
    for (size_t i = 0; i < N; ++i)
        result[i] = num(a[i]);
    return result;
}

Line line(NSArray *a) {
    Line result;
    for (NSArray *v in array(a))
        result.push_back(vec<2>(v));
    return result;
}

I unique(I ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

I thin(const I &ids, int n) {
    if (int(ids.size()) <= n)
        return ids;
    I result(n);
    double step = (ids.size() - 1.) / (n - 1);
    for (int i = 0; i < n; ++i)
        result[i] = ids[size_t(std::nearbyint(i * step))];
    return result;
}

V Spot::get(const double *p) const {
    V result{};
    for (int k = 0; k < 3; k++)
        result = result + vertex(p, ids[k]) * weights[k];
    return result;
}

Places read_places(const fs::path &path, int n) {
    Places out;
    NSDictionary *doc = skin::json(path);
    for (NSString *name in doc) {
        NSArray *row = array(doc[name], 2), *ids = array(row[0]), *w = array(row[1], ids.count);
        auto &spots = out[name.UTF8String];
        for (size_t i = 0; i < ids.count; ++i) {
            NSArray *tri = array(ids[i], 3);
            spots.push_back({{index(tri[0], n), index(tri[1], n), index(tri[2], n)}, vec<3>(w[i])});
        }
        require(!spots.empty(), "empty place");
    }
    return out;
}

MarkFile::MarkFile(const fs::path &file) {
    NSData *data = skin::read_data(file);
    auto p = static_cast<const unsigned char *>(data.bytes);
    size_t size = data.length;
    auto read = [&](size_t i, size_t bytes) {
        require(i <= size && bytes <= size - i, "truncated marks file");
        uint64_t v = 0;
        for (size_t j = 0; j < bytes; j++)
            v |= uint64_t(p[i + j]) << (8 * j);
        return v;
    };
    size_t offset = 0;
    while (read(offset, 4) == 0x04034b50) {
        uint64_t length = read(offset + 18, 4), raw = read(offset + 22, 4);
        size_t name = read(offset + 26, 2), extra = read(offset + 28, 2);
        size_t header = offset + 30 + name, body = header + extra;
        require(read(offset + 6, 4) == 0 && body <= size, "unsupported marks archive");
        if (length == 0xffffffff && raw == 0xffffffff) {
            require(extra >= 20 && read(header, 2) == 1, "malformed ZIP64 record");
            raw = read(header + 4, 8);
            length = read(header + 12, 8);
        }
        require(raw == length && length <= size - body && length <= 1 << 20, "invalid marks entry");
        require(read(offset + 14, 4) == crc32(0, p + body, unsigned(length)), "damaged marks entry");
        std::string key(reinterpret_cast<const char *>(p + offset + 30), name);
        require(files.try_emplace(key, p + body, p + body + length).second, "duplicate marks entry");
        offset = body + length;
    }
    require(read(offset, 4) == 0x02014b50, "incomplete marks archive");
}

template <class T> std::vector<T> MarkFile::read(const std::string &prefix, int yaw, int cols) const {
    const auto &bytes = files.at(prefix + "_" + std::to_string(yaw) + ".npy");
    require(bytes.size() >= 10 && !std::memcmp(bytes.data(), "\x93NUMPY\1\0", 8), "invalid marks tensor");
    size_t header = bytes[8] + 256 * bytes[9];
    size_t count = 106 * cols;
    require(bytes.size() == 10 + header + count * sizeof(T), "incorrect marks size");
    std::string text(reinterpret_cast<const char *>(bytes.data() + 10), header);
    std::erase(text, ' ');
    std::string shape = cols == 1 ? "(106,)" : "(106,3)";
    require(text.find("'shape':" + shape) != std::string::npos &&
                text.find(sizeof(T) == 4 ? "'descr':'<i4'" : "'descr':'<f8'") != std::string::npos &&
                text.find("'fortran_order':False") != std::string::npos,
            "wrong marks tensor layout");
    std::vector<T> out(count);
    std::memcpy(out.data(), bytes.data() + 10 + header, count * sizeof(T));
    return out;
}

Basis::Basis(const fs::path &path, bool direct_svd) {
    match::Presets presets;
    mesh = match::heads(path, false, &presets);
    dim = int(mesh.mean.size());
    for (size_t i = 0; i < mesh.kinds.size(); ++i)
        if (!mesh.kinds[i]) {
            skin.faces.insert(skin.faces.end(), mesh.faces.begin() + 3 * i, mesh.faces.begin() + 3 * i + 3);
            skin.kinds.push_back(0);
        }
    verts = unique(skin.faces);
    require(!verts.empty(), "empty skin");
    n = verts.back() + 1;
    int count = int(presets.points.size());
    require(count >= 24 && count <= 512, "insufficient or excessive PCA samples");
    ways.resize(size_t(modes) * dim);
    for (int parity : {1, -1}) {
        int take = parity == 1 ? 24 : 4;
        D group(size_t(count) * dim);
        for (int i = 0; i < count; i++)
            for (int k = 0; k < dim; k++) {
                int j = k % 3;
                double a = presets.points[i][k],
                       b = presets.points[i][3 * presets.twins[k / 3] + j] * (j ? 1 : -1);
                group[size_t(i) * dim + k] = .5 * (a + parity * b) - (parity == 1 ? mesh.mean[k] : 0.);
            }
        int cols = int(verts.size()) * 3;
        if (direct_svd) {
            // A forward-difference camera solve magnifies rounding and arbitrary
            // eigenvector sign changes in the faster Gram decomposition.
            require(cols >= count, "PCA needs more coordinates than samples");
            D subset(size_t(count) * cols);
            for (int i = 0; i < count; ++i)
                for (size_t k = 0; k < verts.size(); k++)
                    for (int j = 0; j < 3; j++)
                        subset[(k * 3 + j) * count + i] = group[size_t(i) * dim + 3 * verts[k] + j];
            ThinSvd decomposition(subset, count, cols);
            auto dst = ways.data() + (parity == 1 ? 0 : size_t(24) * dim);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, take, dim, count, 1,
                        decomposition.u.data(), count, group.data(), dim, 0, dst, dim);
            for (int i = 0; i < take * dim; i++)
                dst[i] /= std::sqrt(double(count));
            continue;
        }
        D gram(count * count), eigen(count), work(count * 128);
        D subset;
        const double *matrix = group.data();
        int stride = dim;
        if (int(verts.size()) != n) {
            subset.resize(size_t(count) * cols);
            for (int i = 0; i < count; i++)
                for (size_t j = 0; j < verts.size(); ++j)
                    std::copy_n(group.data() + size_t(i) * dim + 3 * verts[j], 3,
                                subset.data() + size_t(i) * cols + 3 * j);
            matrix = subset.data();
            stride = cols;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, count, cols, 1, matrix, stride, matrix,
                    stride, 0, gram.data(), count);
        int len = int(work.size()), info = 0;
        dsyev_("V", "L", &count, gram.data(), &count, eigen.data(), work.data(), &len, &info);
        require(info == 0, "PCA eigensolve failed");
        D basis(take * count);
        for (int i = 0; i < take; i++)
            std::copy_n(gram.data() + count * (count - 1 - i), count, basis.data() + i * count);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, take, dim, count,
                    1 / std::sqrt(double(count)), basis.data(), count, group.data(), dim, 0,
                    ways.data() + (parity == 1 ? 0 : size_t(24) * dim), dim);
    }
}

D Basis::whole(const D &x, const D &moved) const {
    D p = mesh.mean;
    cblas_dgemv(CblasRowMajor, CblasTrans, modes, dim, 1, ways.data(), dim, x.data(), 1, 1, p.data(), 1);
    for (size_t i = 0; i < moved.size(); ++i)
        p[i] += moved[i];
    return p;
}
template Vec<2> vec(NSArray *);
template Vec<3> vec(NSArray *);
template I MarkFile::read(const std::string &, int, int) const;
template D MarkFile::read(const std::string &, int, int) const;
} // namespace solve
