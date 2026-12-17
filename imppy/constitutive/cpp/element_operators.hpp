// Element-block reductions for constitutive projection and damage.
// Counts/offsets are validated by the boundary; each block is nonempty.
// Fixed block order: entry zero is added after the trailing sequential sum.
// Small blocks match the corresponding sequential NumPy reduction; larger
// blocks need not match NumPy's vectorized/pairwise association bitwise.
#pragma once
#include <cstdint>
#include <cstddef>
#include <array>
#include <cmath>
#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace elem {
struct Blocks {
    size_t n_el, n_pt;
    const std::int64_t* off;
    const std::int64_t* cnt;
};
// Ordered block reduction: sum entries 1..N-1 sequentially, then add entry 0.
template <size_t N, class Values>
inline std::array<double, N> reduce_block_values(std::int64_t lo, std::int64_t hi, Values values) {
    auto first = values(lo);
    if (hi - lo == 1) return first;
    auto rest = values(lo + 1);
    for (std::int64_t k = lo + 2; k < hi; ++k) {
        const auto row = values(k);
        for (size_t j = 0; j < N; ++j) rest[j] = rest[j] + row[j];
    }
    for (size_t j = 0; j < N; ++j) first[j] = first[j] + rest[j];
    return first;
}
inline double reduce_block(const double* a, std::int64_t lo, std::int64_t hi) {
    return reduce_block_values<1>(lo, hi, [&](std::int64_t k) { return std::array<double,1>{a[k]}; })[0];
}
inline double reduce_block_prod(const double* w, const double* v, std::int64_t lo, std::int64_t hi) {
    return reduce_block_values<1>(lo, hi, [&](std::int64_t k) { return std::array<double,1>{w[k] * v[k]}; })[0];
}

inline bool mean(const double* pv,const double* pw,std::int64_t lo,std::int64_t hi,double* po) {
    double num = reduce_block_prod(pw, pv, lo, hi);
    double den = reduce_block(pw, lo, hi);
    double m = num / den;
    for (std::int64_t k = lo; k < hi; k++) po[k] = m;
    return den <= 0.0;
}
inline bool mean_J(const double* pj,const double* pw,std::int64_t lo,std::int64_t hi,double j_min,double* po) {
    bool any_bad = false;
    const auto sums = reduce_block_values<2>(lo, hi, [&](std::int64_t k) {
        const bool ok = std::isfinite(pj[k]) && (pj[k] > j_min);
        any_bad = any_bad || !ok;
        return std::array<double,2>{pw[k] * (ok ? pj[k] : 0.0), pw[k]};
    });
    const double num = sums[0], den = sums[1];
    double d = den;
    double jbar = num / d;
    // A point's geometric validity is not an averaged material quantity.
    // Tiny or zero weights must never erase an invalid original point.
    double m = any_bad ? std::nan("") : jbar;
    for (std::int64_t k = lo; k < hi; k++) po[k] = m;
    return den <= 0.0;
}
} // namespace elem
