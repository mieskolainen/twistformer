// Floating-point protection constants for IEEE-754 float64 jet kernels
//
// mikael.mieskolainen@cern.ch (2026)

#pragma once

#include <limits>

namespace geometry {

// Unified zero-division, norm and log-argument floor (~4.5e3 * DBL_EPSILON)
constexpr double kEps = 1.e-12;

// Smallest positive normal float64 for internal underflow protection
constexpr double kTiny = std::numeric_limits<double>::min();

// Exact ratio guard for bounded non-negative products (returns 0 when denominator is 0)
inline double safe_ratio(double numerator, double denominator) {
    return denominator > 0. ? numerator / denominator : 0.;
}

} // namespace geometry
