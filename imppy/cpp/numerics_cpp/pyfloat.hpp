// Explicit scalar floating-point operations shared by contact, constitutive and regncontrol kernels.
// sq evaluates libm pow through a volatile pointer to preserve the requested
// expression. Ordered min/max helpers retain each operation's NaN and tie
// behavior; callers select the matching scalar or array reduction variant.
// These helpers define operation order rather than universal agreement with
// every external math-library implementation.
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pyfloat {

// x ** 2 on a Python float: libm pow, sign handled as float_pow does, and the
// overflow of a finite operand raises OverflowError through pybind11.
inline double sq(double x) {
    static double (*volatile pow_fn)(double, double) = &std::pow;
    if (x == 0.0) return 0.0;              // float_pow: iv == 0 -> 0 (even exponent)
    if (std::isnan(x)) return x;
    if (std::isinf(x)) return std::fabs(x);
    double ax = std::fabs(x);
    if (ax == 1.0) return 1.0;
    double r = pow_fn(ax, 2.0);
    if (std::isinf(r)) throw std::overflow_error("(34, 'Numerical result out of range')");
    return r;
}

// CPython 3.10 Modules/mathmodule.c::vector_norm, verbatim in structure.
inline double vector_norm(int n, const double* vec, double max, bool found_nan) {
    const double T27 = 134217729.0;     /* ldexp(1.0, 27) + 1.0) */
    double x, scale, oldcsum, csum = 1.0, frac1 = 0.0, frac2 = 0.0, frac3 = 0.0;
    double t, hi, lo, h;
    int max_e;
    if (std::isinf(max)) return max;
    if (found_nan) return std::nan("");
    if (max == 0.0 || n <= 1) return max;
    std::frexp(max, &max_e);
    if (max_e >= -1023) {
        scale = std::ldexp(1.0, -max_e);
        for (int i = 0; i < n; i++) {
            x = vec[i];
            x *= scale;
            t = x * T27;
            hi = t - (t - x);
            lo = x - hi;
            x = hi * hi;
            oldcsum = csum;
            csum += x;
            frac1 += (oldcsum - csum) + x;
            x = 2.0 * hi * lo;
            oldcsum = csum;
            csum += x;
            frac2 += (oldcsum - csum) + x;
            frac3 += lo * lo;
        }
        h = std::sqrt(csum - 1.0 + (frac1 + frac2 + frac3));
        x = h;
        t = x * T27;
        hi = t - (t - x);
        lo = x - hi;
        x = -hi * hi;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
        x = -2.0 * hi * lo;
        oldcsum = csum;
        csum += x;
        frac2 += (oldcsum - csum) + x;
        x = -lo * lo;
        oldcsum = csum;
        csum += x;
        frac3 += (oldcsum - csum) + x;
        x = csum - 1.0 + (frac1 + frac2 + frac3);
        return (h + x / (2.0 * h)) / scale;
    }
    for (int i = 0; i < n; i++) {
        x = vec[i];
        x /= max;
        x = x * x;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
    }
    return max * std::sqrt(csum - 1.0 + frac1);
}

// math.hypot(a, b)
inline double hypot2(double a, double b) {
    double coords[2] = {std::fabs(a), std::fabs(b)};
    double max = 0.0;
    bool found_nan = false;
    for (int i = 0; i < 2; i++) {
        found_nan |= std::isnan(coords[i]);
        if (coords[i] > max) max = coords[i];
    }
    return vector_norm(2, coords, max, found_nan);
}

// Python builtins: max(a, b) is b only when b > a; min(a, b) is b only when b < a.
inline double pymax(double a, double b) { return (b > a) ? b : a; }
inline double pymin(double a, double b) { return (b < a) ? b : a; }

// numpy.maximum / numpy.minimum: a NaN on either side propagates; on a tie
// the SECOND operand is returned (so maximum(-0.0, 0.0) is +0.0 and
// maximum(0.0, -0.0) is -0.0).
inline double npmax(double a, double b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return (a > b) ? a : b;
}
inline double npmin(double a, double b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return (a < b) ? a : b;
}

// numpy.clip(x, lo, hi) = minimum(maximum(x, lo), hi) with the rules above:
// NaN stays NaN, and a +-0 tie with a bound returns the bound.
inline double npclip(double x, double lo, double hi) {
    return npmin(npmax(x, lo), hi);
}

// numpy.sign on a double: -1, 0, 1, or NaN.
inline double npsign(double x) {
    if (std::isnan(x)) return x;
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

}  // namespace pyfloat
