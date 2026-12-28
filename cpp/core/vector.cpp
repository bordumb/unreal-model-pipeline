// Share fixed-size vector operations across camera, mesh and strand fitting.
#include "vector.hpp"
#include <algorithm>
#include <cmath>

namespace geometry {
template <size_t N> Vec<N> operator+(Vec<N> a, Vec<N> b) {
    for (size_t j = 0; j < N; j++)
        a[j] += b[j];
    return a;
}

template <size_t N> Vec<N> operator-(Vec<N> a, Vec<N> b) {
    for (size_t j = 0; j < N; j++)
        a[j] -= b[j];
    return a;
}

template <size_t N> Vec<N> operator*(Vec<N> a, double b) {
    for (auto &v : a)
        v *= b;
    return a;
}

template <size_t N> double dot(const Vec<N> &a, const Vec<N> &b) {
    double x = a[0] * b[0];
    for (size_t j = 1; j < N; j++)
        x += a[j] * b[j];
    return x;
}

template <size_t N> double length(const Vec<N> &v) { return std::sqrt(dot(v, v)); }

template <size_t N> Vec<N> normal(Vec<N> v) { return v * (1 / std::max(1e-9, length(v))); }

Vec<3> cross(Vec<3> a, Vec<3> b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec<3> operator/(Vec<3> a, double b) { return {a[0] / b, a[1] / b, a[2] / b}; }

// Image points, spatial coordinates, pose angles and joint-weight blocks.
template Vec<2> operator+(Vec<2> a, Vec<2> b);
template Vec<2> operator-(Vec<2> a, Vec<2> b);
template Vec<2> operator*(Vec<2> a, double b);
template double dot(const Vec<2> &a, const Vec<2> &b);
template double length(const Vec<2> &v);
template Vec<2> normal(Vec<2> v);
template Vec<3> operator+(Vec<3> a, Vec<3> b);
template Vec<3> operator-(Vec<3> a, Vec<3> b);
template Vec<3> operator*(Vec<3> a, double b);
template double dot(const Vec<3> &a, const Vec<3> &b);
template double length(const Vec<3> &v);
template Vec<3> normal(Vec<3> v);
template Vec<14> operator+(Vec<14> a, Vec<14> b);
template Vec<14> operator*(Vec<14> a, double b);
template Vec<32> operator+(Vec<32> a, Vec<32> b);
template Vec<32> operator-(Vec<32> a, Vec<32> b);
template Vec<32> operator*(Vec<32> a, double b);
} // namespace geometry
