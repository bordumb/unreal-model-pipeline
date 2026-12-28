// All inputs are contiguous and in photo order. Grain is the complex double angle.
#pragma once
extern "C" int ll_partings(int width, int height, double pixels_per_cm, const double *rgb, const float *bare,
                           const double *grain, const unsigned char *valid, float *exposure);
