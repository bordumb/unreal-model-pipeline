// Share fixed-size vector operations across camera, mesh and strand fitting.
#pragma once
#include <array>
#include <cstddef>

namespace geometry {
using std::size_t;
template <size_t N> using Vec = std::array<double, N>;
template <size_t N> Vec<N> operator+(Vec<N> a, Vec<N> b);
template <size_t N> Vec<N> operator-(Vec<N> a, Vec<N> b);
template <size_t N> Vec<N> operator*(Vec<N> a, double b);
template <size_t N> double dot(const Vec<N> &a, const Vec<N> &b);
template <size_t N> double length(const Vec<N> &v);
template <size_t N> Vec<N> normal(Vec<N> v);
Vec<3> cross(Vec<3> a, Vec<3> b);
Vec<3> operator/(Vec<3> a, double b);
} // namespace geometry
