#pragma once
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Retain the former HDF5 regression statistics, including all ghost cells.
template <class Field>
void check_field(Field field, int width, int height, double sum, double absolute, double low, double high) {
    if (field.extent_int(0) != width || field.extent_int(1) != height)
        throw std::runtime_error("Unexpected field shape");
    double total = 0., magnitude = 0., minimum = field(0, 0), maximum = minimum;
    for (int i = 0; i < field.extent_int(0); ++i)
        for (int j = 0; j < field.extent_int(1); ++j) {
            double v = field(i, j);
            if (!std::isfinite(v))
                throw std::runtime_error("Nonfinite field");
            total += v;
            magnitude += std::abs(v);
            minimum = std::min(minimum, v);
            maximum = std::max(maximum, v);
        }
    double peak = std::max(std::abs(low), std::abs(high));
    if (std::abs(total - sum) > 1e-8 * absolute || std::abs(magnitude - absolute) > 1e-8 * absolute ||
        std::abs(minimum - low) > 1e-8 * peak || std::abs(maximum - high) > 1e-8 * peak) {
        std::fprintf(stderr, "sum %.16g abs %.16g min %.16g max %.16g (expected sum %.16g)\n", total, magnitude, minimum, maximum, sum);
        throw std::runtime_error("Field checksum mismatch");
    }
}
