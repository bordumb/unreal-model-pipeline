// Project points with calibrated camera derivatives.
#include "core.h"
#include <cmath>
#include <numbers>

// Derivative of the projection of world-space points about the camera pivot.
// Parameters are yaw, pitch, roll in degrees, image x/y, log range and log scale.
extern "C" int ll_camera(int count, const double *points, const double *pivot, const double *p, double mx,
                         double my, double *jac) {
    return checked([&] {
        require(count >= 0 && points && pivot && p && jac, "invalid camera");
        constexpr double rad = std::numbers::pi / 180;
        double sy = sin(p[0] * rad), cy = cos(p[0] * rad), sp = sin(p[1] * rad), cp = cos(p[1] * rad);
        double sr = sin(p[2] * rad), cr = cos(p[2] * rad), far = exp(p[5]), px = exp(p[6]);
        double sign = cp >= 0 ? 1 : -1;
        for (int i = 0; i < count; i++, points += 3, jac += 14) {
            double x = points[0] - pivot[0], y = points[1] - pivot[1], z = points[2] - pivot[2];
            double side = cy * x - sy * y, forward = sy * x + cy * y;
            double down = sign * (-sp * forward - cp * z), depth = sp * z - cp * forward;
            double rx = cr * side + sr * down, ry = cr * down - sr * side;
            double distance = far + depth, ratio = far / distance;
            require(distance > 0 && std::isfinite(ratio), "point behind fitted camera");
            double u = px * rx + p[3] - mx, v = px * ry + p[4] - my;
            auto rotate = [&](int k, double ds, double dd, double dz) {
                jac[k] = rad * ratio * (px * (cr * ds + sr * dd) - u * dz / distance);
                jac[k + 7] = rad * ratio * (px * (cr * dd - sr * ds) - v * dz / distance);
            };
            rotate(0, -forward, -sign * sp * side, -cp * side);
            rotate(1, 0, sign * depth, -sign * down);
            jac[2] = rad * ratio * px * ry;
            jac[9] = -rad * ratio * px * rx;
            jac[3] = jac[11] = ratio;
            jac[4] = jac[10] = 0;
            jac[5] = ratio * u * depth / distance;
            jac[12] = ratio * v * depth / distance;
            jac[6] = ratio * px * rx;
            jac[13] = ratio * px * ry;
        }
    });
}
