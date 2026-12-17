// Ordered small-array arithmetic used by the native numerical kernels.
// The 3x3 determinant uses pivoted LU with fixed elimination order and
// sign*exp(sum(log(abs(pivot)))), rather than a direct pivot product.
// Entries below each pivot are multiplied by its reciprocal. Floating-point
// contraction remains disabled for these evaluated bounds.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>

namespace numerics {
// NumPy's contiguous pairwise sum, including the 8-lane hex reduction.
// Its outer +0.0 accumulator makes a zero result positive, even when every
// input is -0.0. Preserve all nonzero and NaN reduction arithmetic.
inline double nsum(const double* p, size_t n) {
    if (n < 8) { double s = 0.0; for (size_t i=0;i<n;++i) s += p[i]; return s; }
    if (n <= 128) {
        double r[8]; std::copy(p,p+8,r); size_t i=8;
        for (; i+8<=n; i+=8) for (size_t j=0;j<8;++j) r[j]+=p[i+j];
        double s=((r[0]+r[1])+(r[2]+r[3]))+((r[4]+r[5])+(r[6]+r[7]));
        for (;i<n;++i) s+=p[i];
        return s == 0.0 ? 0.0 : s;
    }
    size_t k=(n/2)&~size_t(7); return nsum(p,k)+nsum(p+k,n-k);
}


// numpy.linalg.det of ONE 3x3 (row-major a[i][j]), as computed on this machine
inline double det3_numpy(const double A[3][3]) {
    double a[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a[i][j] = A[i][j];
    const int m = 3, n = 3;
    int ipiv[3] = {0, 0, 0};
    int info = 0;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < std::min(j, m); i++) {                 // apply the earlier interchanges to column j
            int jp = ipiv[i];
            if (jp != i) { double t = a[i][j]; a[i][j] = a[jp][j]; a[jp][j] = t; }
        }
        for (int i = 1; i < std::min(j, m); i++) {                 // b[i] -= dot(a[i,:i], b[:i])
            double t = 0.0;
            for (int k = 0; k < i; k++) t = t + a[i][k] * a[k][j];
            a[i][j] -= t;
        }
        if (j > 0) {                                           // gemv tail: temp from +0.0, y += -temp
            for (int r = j; r < m; r++) {
                double t = 0.0;
                for (int k = 0; k < j; k++) t = t + a[r][k] * a[k][j];
                a[r][j] = a[r][j] + (-1.0) * t;
            }
        }
        int jp = j;
        double best = std::fabs(a[j][j]);
        for (int r = j + 1; r < m; r++) if (std::fabs(a[r][j]) > best) { best = std::fabs(a[r][j]); jp = r; }
        ipiv[j] = jp;
        double piv = a[jp][j];
        if (piv != 0.0) {
            if (jp != j) for (int c = 0; c <= j; c++) { double t = a[j][c]; a[j][c] = a[jp][c]; a[jp][c] = t; }
            if (std::fabs(piv) >= std::numeric_limits<double>::min()) {
                double t1 = 1.0 / piv;
                for (int r = j + 1; r < m; r++) a[r][j] = a[r][j] * t1;
            } else {
                for (int r = j + 1; r < m; r++) a[r][j] = a[r][j] / piv;
            }
        } else if (!info) info = j + 1;
    }
    if (info) return 0.0 * std::exp(-std::numeric_limits<double>::infinity());
    double sign = 1.0;
    for (int i = 0; i < 3; i++) if (ipiv[i] != i) sign = -sign;
    double acc = 0.0;
    for (int i = 0; i < 3; i++) {
        double d = a[i][i];
        if (d < 0.0) { sign = -sign; d = -d; }
        acc += std::log(d);
    }
    return sign * std::exp(acc);
}

} // namespace numerics
