// Native whole-cell and face validity certificates.
// Hexahedra use det3_cofactor; wedges and tetrahedra use ordered pivoted LU
// (det3_numpy) with a cofactor witness. Cell-local coefficients, roundoff
// reserves and subdivision bounds distinguish proved-positive, compressed,
// folded and unresolved geometry without silently accepting uncertainty.
#pragma once
#include <cstdint>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "kernels.hpp"
#include "../../cpp/numerics_cpp/array_math.hpp"

namespace ck {

static constexpr double EPS_J = 1e-3;                  // CONTACT_JACOBIAN_RATIO_MIN
using numerics::det3_numpy;

// numpy min over a small array: NaN wins, else the first minimum
inline double np_min(const double* v, int n) {
    double r = v[0];
    for (int i = 1; i < n; i++) r = pyfloat::npmin(r, v[i]);
    return r;
}

// The rounding reserve tau of a certificate's computed coefficients:
// imppy/fem/validity.py's ROUNDING RESERVE note above _sample_reserve gives the
// term-by-term bound, with the same operations and maximum reduction order.
// Maximum reductions propagate NaN. Verdict 2 (det J > 0 proved) needs bmin > tau.
static constexpr double EPS_D = std::numeric_limits<double>::epsilon();
inline double max_abs(const double* v, int n) {
    double r = std::fabs(v[0]);
    for (int i = 1; i < n; i++) r = pyfloat::npmax(r, std::fabs(v[i]));
    return r;
}
// validity.py _underflow_guard: the largest row-norm product (s0 s1) s2 of one sample (reduced by npmax)
inline double row_sum(const double r[3]) noexcept {
    return (std::fabs(r[0]) + std::fabs(r[1])) + std::fabs(r[2]);
}
// validity.py _underflow_guard: the largest row-norm product (s0 s1) s2 of one sample (reduced by npmax);
// s: the sample's three row sums
inline double sums_product(const double s[3]) noexcept {
    return (s[0] * s[1]) * s[2];
}
inline double row_product(const double J[3][3]) noexcept {
    double s[3];
    for (int k = 0; k < 3; k++) s[k] = row_sum(J[k]);
    return sums_product(s);
}

// tau = +inf where the rounding model's no-underflow premise fails (the ROUNDING RESERVE note above _sample_reserve in validity.py)
inline double underflow_guard(double tau, double product, double scale) noexcept {
    const double tiny = std::numeric_limits<double>::min();
    return (product >= tiny / (EPS_D * EPS_D) && std::fabs(scale) >= tiny / EPS_D) ? tau
           : std::numeric_limits<double>::infinity();
}
inline double positive_reserve(double tau) noexcept {
    return std::isfinite(tau)&&tau>=std::numeric_limits<double>::min()
           ? tau : std::numeric_limits<double>::infinity();
}
// Outward nonnegative proof bounds. Shared by whole-cell margins and
// certificate reuse; zero is exact and exceptional range never proves reuse.
inline double cell_reserve_add(double a,double b) noexcept {
    return a==0. && b==0. ? 0. : std::nextafter(a+b,std::numeric_limits<double>::infinity());
}
inline double cell_reserve_mul(double a,double b) noexcept {
    return a==0. || b==0. ? 0. : std::nextafter(a*b,std::numeric_limits<double>::infinity());
}
inline double cell_reserve_div(double a,double b) noexcept {
    return a==0. ? 0. : std::nextafter(a/b,std::numeric_limits<double>::infinity());
}
inline double positive_reuse_margin(double value,double reserve) noexcept {
    if(!std::isfinite(value)||!std::isfinite(reserve)||reserve<0.) return 0.;
    const double threshold=std::max(EPS_J,reserve);
    return value>threshold ? std::max(0.,std::nextafter(value-threshold,
                                       -std::numeric_limits<double>::infinity())) : 0.;
}
// Downward proof arithmetic retains the current standard-library rounding primitive.
inline double cell_carry_down(double value) noexcept {
    return std::nextafter(value,-std::numeric_limits<double>::infinity());
}
// Whole-cell geometric reuse, up to a common translation; no history/mass cache.
template<class Current>
inline bool cell_certificate_within(const double (*at)[3],int count,double radius,Current&& current,
                               double* scale=nullptr) noexcept {
    if(count<=0 || count>8 || !(radius>0.) || !std::isfinite(radius)) return false;
    double d[8][3], mean[3]={0.,0.,0.}, coordinate_scale=0.;
    for(int a=0;a<count;++a) {
        const double* x=current(a);
        for(int k=0;k<3;++k) {
            d[a][k]=x[k]-at[a][k];
            if(!std::isfinite(d[a][k])) return false;
            coordinate_scale=std::max({coordinate_scale,std::abs(x[k]),std::abs(at[a][k])});
            mean[k]+=d[a][k];
            if(!std::isfinite(mean[k])) return false;
        }
    }
    for(int k=0;k<3;++k) mean[k]/=double(count);
    double deviation=0.;
    for(int a=0;a<count;++a) {
        const double e0=d[a][0]-mean[0],e1=d[a][1]-mean[1],e2=d[a][2]-mean[2];
        // An outward L1 upper bounds the required Euclidean motion and
        // avoids assigning proof authority to libm hypot rounding.
        const double length=cell_reserve_add(cell_reserve_add(std::fabs(e0),std::fabs(e1)),std::fabs(e2));
        if(!std::isfinite(length)) return false;
        deviation=std::max(deviation,length);
    }
    if(scale) *scale=coordinate_scale;
    if(!(coordinate_scale>=std::numeric_limits<double>::min()/EPS)) return false;
    // Large translations can erase shape differences in x-at and in the
    // displacement mean. Charge their arithmetic scale, not just motion.
    static const double root3=std::nextafter(std::sqrt(3.),std::numeric_limits<double>::infinity());
    const double allowance=cell_reserve_mul(cell_reserve_mul(64.*EPS,root3),coordinate_scale);
    return cell_reserve_mul(cell_reserve_add(deviation,allowance),(1.+1e-9))<radius;
}
// Delta_1 + Delta_2 of one sample (validity.py _sample_reserve): e3 = 3e, the entries' rounding bound times three;
// s: the sample's three row sums
inline double sums_reserve(const double s[3], double e3) noexcept {
    const double ee = e3 * e3;
    return ((e3 * ((s[0] * s[1] + s[0] * s[2]) + s[1] * s[2]) + ee * ((s[0] + s[1]) + s[2])) + ee * e3)
           + (6.0 * EPS_D) * ((s[0] * s[1]) * s[2]);
}
inline double sample_reserve(const double J[3][3], double e3) noexcept {
    double s[3];
    for (int k = 0; k < 3; k++) s[k] = row_sum(J[k]);
    return sums_reserve(s, e3);
}

// ------------------------------------------------------------ hexahedra ---
using Hex27 = std::array<double, 27>;         // (i, j, k) -> i*9 + j*3 + k

// _HEX_G27: gradients of the eight trilinear shape functions at the 27 tensor
// points, computed as _hex_grad_N does (exact for the {-1, 0, 1} grid)
inline const double (*hex_g27())[8][3] {
    struct Gradients { double values[27][8][3]; };
    // C++ static initialization is synchronized, including a first call from
    // an OpenMP lane or a GIL-released adapter. Publish only the complete table.
    static const Gradients table=[] {
        Gradients result{};
        auto& G=result.values;
        static const double S[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                                       {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
        static const double g3[3] = {-1.0, 0.0, 1.0};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) {
            double xi = g3[i], eta = g3[j], zeta = g3[k];
            int p = i * 9 + j * 3 + k;
            for (int a = 0; a < 8; a++) {
                G[p][a][0] = ((S[a][0] * (1.0 + S[a][1] * eta)) * (1.0 + S[a][2] * zeta)) / 8.0;
                G[p][a][1] = (((1.0 + S[a][0] * xi) * S[a][1]) * (1.0 + S[a][2] * zeta)) / 8.0;
                G[p][a][2] = (((1.0 + S[a][0] * xi) * (1.0 + S[a][1] * eta)) * S[a][2]) / 8.0;
            }
        }
        return result;
    }();
    return table.values;
}

// det of a 3x3 by cofactor expansion along the first row, parenthesized as its Python
// reference (imppy/fem/validity.py det3_cofactor): the hex certificates' samples. Six products and five
// subtractions, no pivoting; with -ffp-contract=off the same bits as the numpy expression. Its rounding error is
// at most ~30 eps times the product of the row norms, inside hex_certificate_one's eta allowance (1728 eps).
inline double det3_cofactor(const double J[3][3]) noexcept {
    return J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
         - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
         + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
}

// The 27 Jacobians of a trilinear hex on the {-1,0,1}^3 grid, from 27 row
// accumulations instead of 81. Row k of J is sum_a dN_a/dxi_k x_a, and hex_g27 spells dN_a/dxi_k
// with an expression that never reads xi_k: its column k is the same bits at the three points that
// differ only in grid index k. Each row is accumulated once per pair of the other two indices, by the
// very loop the per-point form runs (vertex order, zero terms, no FMA), so every J entry is
// bit-identical to it. X is the (8, 3) vertex block.
inline void hex_rows27(const double* X, double rows[3][9][3]) noexcept {
    const double (*G)[8][3] = hex_g27();
    for (int k = 0; k < 3; ++k) for (int m = 0; m < 9; ++m) {
        const int u = m / 3, w = m % 3;                           // the two other indices, outer first
        const int p = k == 0 ? 3 * u + w : (k == 1 ? 9 * u + w : 9 * u + 3 * w);   // index k at 0
        for (int d = 0; d < 3; ++d) {
            double acc = 0.0;
            for (int a = 0; a < 8; ++a) acc = acc + G[p][a][k] * X[3 * a + d];
            rows[k][m][d] = acc;
        }
    }
}

// All 27 Jacobians, J27[9 i + 3 j + l]: row 0 is shared along i, row 1 along j, row 2 along l. Written in
// full before the caller's determinants read them: a determinant that reads a matrix stored just before
// it (vector stores, scalar loads, det3_numpy not inlined in the large binding units) stalls on store
// forwarding, measured at +40 % on the whole-cell kernel when the rows were read point by point. The certificates
// take det3_cofactor, which inlines; the layout stays, for any determinant a caller passes it to.
inline void hex_jacobians27(const double* X, double J27[27][3][3], double (*sums)[9]=nullptr) noexcept {
    double rows[3][9][3];
    hex_rows27(X, rows);
    if (sums) for (int k = 0; k < 3; ++k) for (int m = 0; m < 9; ++m) sums[k][m] = row_sum(rows[k][m]);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int l = 0; l < 3; ++l) {
        const double* r[3] = {rows[0][3 * j + l], rows[1][3 * i + l], rows[2][3 * i + j]};
        for (int k = 0; k < 3; ++k) for (int d = 0; d < 3; ++d) J27[9 * i + 3 * j + l][k][d] = r[k][d];
    }
}

// The three row sums of sample p = 9 i + 3 j + l, read from the sums of hex_jacobians27 by the index map of its loop:
// rows (0, 3 j + l), (1, 3 i + l), (2, 3 i + j). Each is the double row_sum forms from the row J27[p] holds a copy of.
inline void hex_sample_sums(const double sums[3][9], int p, double s[3]) noexcept {
    const int i = p / 9, j = p / 3 % 3, l = p % 3;
    s[0] = sums[0][3 * j + l];
    s[1] = sums[1][3 * i + l];
    s[2] = sums[2][3 * i + j];
}

// Both axis operations visit nine disjoint triples. In each block of 3 * stride
// coefficients, the three entries at a common offset form one quadratic.
// _quad_to_bernstein_axis along one axis of a 3x3x3 block (in place)
inline void hex_bernstein_axis(Hex27& v, int axis) {
    const int stride = axis == 0 ? 9 : axis == 1 ? 3 : 1;
    for (int block = 0; block < 27; block += 3 * stride) for (int offset = 0; offset < stride; ++offset) {
        const int base = block + offset;
        double v0 = v[base], v1 = v[base + stride], v2 = v[base + 2 * stride];
        v[base + stride] = 2.0 * v1 - 0.5 * (v0 + v2);
    }
}

// _bernstein_split_axis along one axis, half 0 or 1
inline Hex27 hex_split_axis(const Hex27& b, int axis, int half) {
    Hex27 out;  // Every one of the 27 coefficients is assigned below.
    const int stride = axis == 0 ? 9 : axis == 1 ? 3 : 1;
    for (int block = 0; block < 27; block += 3 * stride) for (int offset = 0; offset < stride; ++offset) {
        const int base = block + offset;
        double b0 = b[base], b1 = b[base + stride], b2 = b[base + 2 * stride];
        double m01 = 0.5 * (b0 + b1);
        double m12 = 0.5 * (b1 + b2);
        double mm = 0.5 * (m01 + m12);
        if (half == 0) { out[base] = b0; out[base + stride] = m01; out[base + 2 * stride] = mm; }
        else { out[base] = mm; out[base + stride] = m12; out[base + 2 * stride] = b2; }
    }
    return out;
}

inline void hex_corners(const Hex27& b, double c[8]) {
    int q = 0;
    for (int i = 0; i < 3; i += 2) for (int j = 0; j < 3; j += 2) for (int k = 0; k < 3; k += 2) c[q++] = b[i * 9 + j * 3 + k];
}

// _certify_positive on one element; reserve is the coefficients' rounding reserve tau.
inline std::int64_t hex_certify_positive(const Hex27& b, int max_depth, double min_ratio=EPS_J, double reserve=0.0,
                                 bool strict_positive=false) {
    double c[8];
    hex_corners(b, c);
    double cmin = np_min(c, 8);
    double bmin = np_min(b.data(), 27);
    bool finite_positive=true;
    for(double v:b) finite_positive=finite_positive&&std::isfinite(v);
    std::int64_t out = 0;
    if (cmin <= 0.0) out = -1;
    else if (cmin <= min_ratio) { if (finite_positive && bmin > reserve) out = 2; }
    else if (finite_positive && bmin > (strict_positive ? reserve : pyfloat::npmax(min_ratio,reserve))) out = 1;
    if (out != 0 || max_depth <= 0) return out;
    if(!finite_positive) return 0;
    if(bmin>0. && cmin<=reserve) return 0;
    bool inverted = false, any_deg = false, all_ok = true;
    for (int hx = 0; hx < 2; hx++) {
        Hex27 bx = hex_split_axis(b, 0, hx);
        for (int hy = 0; hy < 2; hy++) {
            Hex27 bxy = hex_split_axis(bx, 1, hy);
            for (int hz = 0; hz < 2; hz++) {
                Hex27 child = hex_split_axis(bxy, 2, hz);
                std::int64_t r = hex_certify_positive(child, max_depth - 1, min_ratio, reserve, strict_positive);
                if (r == -1) inverted = true;
                any_deg = any_deg || (r == 2);
                all_ok = all_ok && (r == 1 || r == 2);
            }
        }
    }
    if (inverted) return -1;
    return all_ok ? (any_deg ? 2 : 1) : 0;
}

// The margin of a verdict decided by subdivision: hex_certify_positive's recursion
// mirrored, returning the largest amount by which every Bernstein coefficient of
// the tree may move without the recursion reaching a different verdict. A child's
// coefficients are convex combinations of its parent's (hex_split_axis), so a bound
// on the top-level coefficients holds at every depth. An inverted verdict needs one
// inverted leaf to stay inverted; a valid verdict needs every leaf to stay valid; a
// degenerate verdict needs every leaf to keep its own verdict; a verdict 2 is
// NEVER reused (its reserve tau grows with the coordinates' magnitude, which the
// cache's translation-invariant reuse cannot bound), so the
// mirrored 2-branch (bmin > tau, as hex_certify_positive) only keeps the mirror exact.
// With every child's verdict held (moves below the children's margins), the node's own
// top-level test can only AGREE. It holds in floating point by the fp convex hull:
// hex_split_axis copies endpoints exactly and a midpoint 0.5 * (a + b) lies in
// [min(a, b), max(a, b)] under monotone rounding, so every DESCENDANT coefficient lies in
// [min, max] of the node's computed coefficients and every node corner is a corner of a
// descendant leaf. A child at -1 has a leaf coefficient <= 0, so a node coefficient
// <= 0 (no top-level 1 / 2); a child at 2 has a leaf corner <= EPS_J, so bmin <= EPS_J
// (no top-level 1); all children 1 put every node corner (a leaf's, each > EPS_J)
// above EPS_J (no top-level 2); a top-level -1 needs a node corner <= 0, a leaf's,
// already -1. The corner guard cmin - EPS_J is therefore redundant when all
// child verdicts are preserved. Verdict 2 additionally requires bmin > reserve.
// The corner guard is kept for
// cmin > EPS_J (it only shrinks reuse) and dropped for 0 < cmin <= EPS_J (where it
// would be negative). -1 when no margin certifies the verdict.
inline double hex_verdict_margin(const Hex27& b, int max_depth, std::int64_t& verdict, double reserve=0.0) {
    double c[8];
    hex_corners(b, c);
    const double cmin = np_min(c, 8);
    const double bmin = np_min(b.data(), 27);
    if (cmin <= 0.0) { verdict = -1; return -cmin; }
    if (cmin <= EPS_J && bmin > reserve) { verdict = 2; return std::min(bmin - reserve, EPS_J - cmin); }
    if (cmin > EPS_J && bmin > pyfloat::npmax(EPS_J,reserve)) {
        verdict = 1; return positive_reuse_margin(bmin,reserve);
    }
    if (max_depth <= 0) { verdict = 0; return -1.0; }
    bool inverted = false, any_deg = false, all_ok = true;
    double keep_inverted = -1.0, keep_all = std::numeric_limits<double>::infinity();
    for (int hx = 0; hx < 2; hx++) {
        Hex27 bx = hex_split_axis(b, 0, hx);
        for (int hy = 0; hy < 2; hy++) {
            Hex27 bxy = hex_split_axis(bx, 1, hy);
            for (int hz = 0; hz < 2; hz++) {
                Hex27 child = hex_split_axis(bxy, 2, hz);
                std::int64_t r;
                const double m = hex_verdict_margin(child, max_depth - 1, r, reserve);
                if (r == -1) { inverted = true; keep_inverted = std::max(keep_inverted, m); }
                any_deg = any_deg || (r == 2);
                all_ok = all_ok && (r == 1 || r == 2);
                keep_all = std::min(keep_all, m);
            }
        }
    }
    const double guard = cmin > EPS_J ? positive_reuse_margin(cmin,reserve)
                                       : std::numeric_limits<double>::infinity();
    if (inverted) { verdict = -1; return std::min(guard, keep_inverted); }
    if (!all_ok) { verdict = 0; return -1.0; }
    verdict = any_deg ? 2 : 1;
    return any_deg ? keep_all : std::min(guard, keep_all);
}

// The hex reserve (validity.py hex_certificate): J27 the computed Jacobians, samples the 27 determinants before the
// Bernstein transforms, b the scaled coefficients
inline double hex_reserve(const double X[8][3], const double J27[27][3][3], const Hex27& samples, const Hex27& b,
                          double scale, int max_depth) noexcept {
    const double e3 = 3.0 * ((7.0 * EPS_D) * max_abs(&X[0][0], 24));
    double delta = sample_reserve(J27[0], e3), product = row_product(J27[0]);
    for (int p = 1; p < 27; p++) { delta = pyfloat::npmax(delta, sample_reserve(J27[p], e3)); product = pyfloat::npmax(product, row_product(J27[p])); }
    return underflow_guard(2.0 * ((27.0 * (delta + (6.0 * EPS_D) * max_abs(samples.data(), 27))) / std::fabs(scale)
                                  + ((1.0 + 6.0 * double(max_depth)) * EPS_D) * max_abs(b.data(), 27)), product, scale);
}

// hex_validity on ONE element: X (8,3), signed reference scale ref; tau: its rounding reserve, if requested
inline void hex_validity_one(const double X[8][3], double ref, int max_depth, std::int64_t& verdict, double& min_corner, double min_ratio=EPS_J,
                             double* tau=nullptr, double* bmin=nullptr) noexcept {
    if(!std::isfinite(ref) || ref==0.) {
        verdict=0; min_corner=std::numeric_limits<double>::quiet_NaN();
        if(tau)*tau=std::numeric_limits<double>::infinity();
        if(bmin)*bmin=std::numeric_limits<double>::quiet_NaN();
        return;
    }
    Hex27 v;
    double J27[27][3][3];
    hex_jacobians27(&X[0][0], J27);
    for (int p = 0; p < 27; p++) {
        const double (&J)[3][3] = J27[p];
        v[p] = det3_cofactor(J);
    }
    const Hex27 samples = v;
    hex_bernstein_axis(v, 0);
    hex_bernstein_axis(v, 1);
    hex_bernstein_axis(v, 2);
    double scale = ref;
    for (int p = 0; p < 27; p++) v[p] = v[p] / scale;
    const double reserve = positive_reserve(hex_reserve(X, J27, samples, v, scale, max_depth));
    if (tau) *tau = reserve;
    if (bmin) *bmin = np_min(v.data(), 27);
    verdict = hex_certify_positive(v, max_depth, min_ratio, reserve);
    double c[8];
    hex_corners(v, c);
    min_corner = np_min(c, 8);
}

// Reuse data of one hex verdict (CertificateCache in search.hpp). The same
// determinant samples and Bernstein coefficients as hex_validity_one, plus:
// whether the verdict was decided at the top level, its margin to the deciding
// threshold in scaled units, and the coefficients of a rigorous motion bound.
// With every vertex displaced by at most r from a common translation (the
// shape gradients sum to zero, so the rows see only relative motion), each
// sampled determinant changes by at most (a1+r)(a2+r)(a3+r) - a1 a2 a3 =
// r^3 + s1 r^2 + s2 r, a_k being the norms of the Jacobian rows: the
// determinant is multilinear in the rows, Hadamard bounds every term, and the
// absolute shape-gradient sums are one on the {-1,0,1}^3 grid, so a row moves
// by at most r. Each Bernstein coefficient
// then changes by at most 27 times the largest sample change (the three axis
// transforms have row sums one or three). Reuse uses outward L1 row bounds,
// a reserved snapshot coefficient margin, and the original-coordinate motion
// allowance in CertificateCache::within. The eta value remains an additional
// conservative radius allowance; future tau is not assumed invariant.
struct HexReuse { bool reusable=false; double margin=0., s1=0., s2=0., scale=1., eta=0.; };

// Verdict and motion bounds from one set of samples: the certification loop
// pays the 27 Jacobians once, including subdivision for undecided top-level cells.
inline HexReuse hex_certificate_one(const double X[8][3], double ref, int max_depth, bool bounds,
                                    std::int64_t& verdict, double& min_corner, double* tau=nullptr, double* bmin_out=nullptr) noexcept {
    if(!std::isfinite(ref) || ref==0.) {
        verdict=0; min_corner=std::numeric_limits<double>::quiet_NaN();
        if(tau)*tau=std::numeric_limits<double>::infinity();
        if(bmin_out)*bmin_out=std::numeric_limits<double>::quiet_NaN();
        return {};
    }
    Hex27 v; HexReuse out;
    double s1 = 0., s2 = 0., product = 0.;
    double J27[27][3][3];
    hex_jacobians27(&X[0][0], J27);
    for (int p = 0; p < 27; p++) {
        const double (&J)[3][3] = J27[p];
        v[p] = det3_cofactor(J);
        if (bounds) {
            double a[3];
            for (int k = 0; k < 3; k++)
                a[k] = cell_reserve_add(cell_reserve_add(std::fabs(J[k][0]),std::fabs(J[k][1])),std::fabs(J[k][2]));
            s1 = std::max(s1,cell_reserve_add(cell_reserve_add(a[0],a[1]),a[2]));
            s2 = std::max(s2,cell_reserve_add(cell_reserve_add(cell_reserve_mul(a[0],a[1]),
                 cell_reserve_mul(a[0],a[2])),cell_reserve_mul(a[1],a[2])));
            product = std::max(product,cell_reserve_mul(cell_reserve_mul(a[0],a[1]),a[2]));
        }
    }
    const Hex27 samples = v;
    hex_bernstein_axis(v, 0);
    hex_bernstein_axis(v, 1);
    hex_bernstein_axis(v, 2);
    const double scale = ref;
    double level = 0.;
    for (int p = 0; p < 27; p++) { v[p] = v[p] / scale; level = std::max(level, std::fabs(v[p])); }
    const double reserve = positive_reserve(hex_reserve(X, J27, samples, v, scale, max_depth));
    if (tau) *tau = reserve;
    if (bmin_out) *bmin_out = np_min(v.data(), 27);
    verdict = hex_certify_positive(v, max_depth, EPS_J, reserve);
    double c[8];
    hex_corners(v, c);
    min_corner = np_min(c, 8);
    if (!bounds) return out;
    const double cmin = min_corner, bmin = np_min(v.data(), 27);
    out.scale = std::fabs(scale); out.s1 = s1; out.s2 = s2;
    out.eta = 1728.0 * std::numeric_limits<double>::epsilon() * (product / out.scale + level);
    // A verdict 2, top-level or subdivided, is never reused.
    if (verdict == 2) return out;
    if (cmin <= 0.0 && verdict == -1) { out.reusable = true; out.margin = -cmin; }
    else if (bmin > pyfloat::npmax(EPS_J,reserve) && verdict == 1) {
        out.reusable = true; out.margin = positive_reuse_margin(bmin,reserve);
    }
    else if (verdict != 0) {
        // Decided by subdivision: the margin of the whole tree, with twice the
        // floating-point allowance for the subdivided coefficients.
        std::int64_t mirrored;
        const double margin = hex_verdict_margin(v, max_depth, mirrored, reserve);
        if (mirrored == verdict && margin > 0.0) { out.reusable = true; out.margin = margin; out.eta *= 2.0; }
    }
    if (!(out.margin > 0.0) || !std::isfinite(out.margin) || !std::isfinite(out.eta) || !std::isfinite(s1 + s2)) out.reusable = false;
    return out;
}

// Largest r with bound(r) + eta < margin for an increasing polynomial bound; zero when none.
template<class Bound> inline double reuse_radius(Bound bound, double margin, double eta) noexcept {
    if (!(margin > eta) || !std::isfinite(margin) || !std::isfinite(eta)) return 0.0;
    double hi = 1.0;
    for (int i = 0; i < 64 && cell_reserve_add(bound(hi),eta) < margin; ++i) hi *= 2.0;
    double lo = 0.0;
    for (int i = 0; i < 60; ++i) { const double mid = 0.5 * (lo + hi); if (cell_reserve_add(bound(mid),eta) < margin) lo = mid; else hi = mid; }
    return lo;
}
inline double hex_reuse_radius(const HexReuse& b) noexcept {
    if (!b.reusable) return 0.0;
    return reuse_radius([&](double r) {
        const double rr=cell_reserve_mul(r,r);
        const double value=cell_reserve_add(cell_reserve_add(cell_reserve_mul(rr,r),
            cell_reserve_mul(b.s1,rr)),cell_reserve_mul(b.s2,r));
        return cell_reserve_div(cell_reserve_mul(27.,value),b.scale);
    }, b.margin, b.eta);
}

// A bilinear patch has the affine normal image a + b*xi + c*eta.
// A unit separator with all four corner projections above eps*H^2 proves
// regularity everywhere, not just at the corners or in the mean hemisphere.
struct QuadCertificate {
    std::int64_t verdict=0;
    double scale=0., margin=0., reserve=0., tangent=0., edge=0.;
};
inline QuadCertificate quad_certificate(const double P[4][3], double eps) noexcept {
    QuadCertificate out;
    if(!std::isfinite(eps) || eps<0.) return out;
    P4 q;
    for(int i=0;i<4;++i) for(int d=0;d<3;++d) {
        if(!std::isfinite(P[i][d])) return out;
        q[i][d]=P[i][d]-P[0][d];
        if(!std::isfinite(q[i][d])) return out;
        out.scale=std::max(out.scale,std::abs(q[i][d]));
    }
    if(!(out.scale>0.)) return out;
    for(auto& p:q) p=divs(p,out.scale);
    const auto B=scl(.25,add(q[1],sub(q[2],q[3])));
    const auto C=scl(.25,add(q[3],sub(q[2],q[1])));
    const auto D=scl(.25,sub(sub(q[2],q[1]),q[3]));
    static constexpr double uv[4][2]={{-1.,-1.},{1.,-1.},{1.,1.},{-1.,1.}};
    P4 normals;
    double h2=0., product=0.;
    for(int i=0;i<4;++i) {
        const auto edge=sub(q[(i+1)%4],q[i]); h2=std::max(h2,dot3_red(edge,edge));
        const auto j1=add(B,scl(uv[i][1],D)),j2=add(C,scl(uv[i][0],D));
        normals[i]=cross(j1,j2);
        const auto t1=norm3_red(j1),t2=norm3_red(j2);
        out.tangent=std::max(out.tangent,t1+t2);
        product=std::max(product,t1*t2);
    }
    out.edge=std::sqrt(h2);
    const double threshold=eps*h2;
    if(!std::isfinite(threshold)) return out;
    // Charge both coordinate/tangent formation and cross/dot arithmetic.
    // Tiny cancelling tangents alone do not bound normalization error.
    out.reserve=1024.*EPS*(h2+product+threshold);
    const auto a=cross(B,C),b=cross(B,D),c=cross(D,C);
    if(norm3_red(a)<=threshold) return out;
    for(const auto& n:normals) if(norm3_red(n)<=threshold) return out;
    auto separate=[&](const V3& candidate) {
        const double length=norm3_red(candidate);
        if(!(length>threshold)) return false;
        const auto unit=divs(candidate,length);
        double lower=INF;
        for(const auto& n:normals) lower=std::min(lower,dot3_red(n,unit));
        const double margin=lower-threshold;
        if(!(margin>out.reserve)) return false;
        out.margin=margin;  // Published only for an accepted separator.
        return true;
    };
    if(separate(a)) { out.verdict=1; return out; }
    // Closest point of the normal parallelogram to zero: interior candidate
    // and all four edge minima, including corners/rank-deficient images.
    // Approximate minimization NEVER establishes acceptance: separate() does.
    auto best=a; double best2=dot3_red(a,a);
    auto consider=[&](const V3& n) { const auto d2=dot3_red(n,n); if(d2<best2) { best=n; best2=d2; } };
    const auto crossbc=cross(b,c); const double den=dot3_red(crossbc,crossbc);
    if(den>0. && std::isfinite(den)) {
        const double u=dot3_red(cross(c,a),crossbc)/den,v=dot3_red(cross(a,b),crossbc)/den;
        if(std::abs(u)<=1. && std::abs(v)<=1.) consider(add(add(a,scl(u,b)),scl(v,c)));
    }
    for(int i=0;i<4;++i) {
        const auto edge=sub(normals[(i+1)%4],normals[i]); const double e2=dot3_red(edge,edge);
        const double t=e2>0. ? std::clamp(-dot3_red(normals[i],edge)/e2,0.,1.) : 0.;
        consider(add(normals[i],scl(t,edge)));
    }
    out.verdict=separate(best) ? 1 : -1;
    return out;
}

// Fix the certified unit separator. Vertex changes <=r move corner tangents
// <=r, normals <=T*r+r^2, and eps*H^2 <=eps*(4H*r+4r^2).
// Work in normalized lengths; reject/uncertain verdicts are never reused.
inline double quad_reuse_radius(const QuadCertificate& b, double eps) noexcept {
    if(b.verdict!=1) return 0.;
    const double r=reuse_radius([&](double r) { return (b.tangent+4.*eps*b.edge)*r+(1.+4.*eps)*r*r; },
                                 b.margin,2.*b.reserve)*b.scale;
    return std::isfinite(r) ? r : 0.;
}
inline double quad_reuse_radius(const double P[4][3], double eps, std::int64_t verdict) noexcept {
    return verdict==1 ? quad_reuse_radius(quad_certificate(P,eps),eps) : 0.;
}

// --------------------------------------------------------------- wedges ---
using Poly3 = std::array<std::array<double, 3>, 3>;   // [vertex][coefficient]

// The lanes subdivide along zeta ONLY (one split per level). reserve: the rounding reserve tau.
inline std::int64_t wedge_certify_lanes(const Poly3& b, int max_depth, double min_ratio=EPS_J, double reserve=0.0,
                                 bool strict_positive=false) {
    double ends[6] = {b[0][0], b[0][2], b[1][0], b[1][2], b[2][0], b[2][2]};
    double emin = np_min(ends, 6);
    double all9[9];
    for (int i = 0; i < 3; i++) for (int c = 0; c < 3; c++) all9[3 * i + c] = b[i][c];
    const bool finite_positive=std::all_of(all9,all9+9,[](double v){return std::isfinite(v);});
    std::int64_t out = 0;
    if (emin <= 0.0) out = -1;
    else if (emin <= min_ratio) {
        if (finite_positive && np_min(all9,9)>reserve) out=2;
    }
    else if (finite_positive
             && np_min(all9, 9) > (strict_positive ? reserve : pyfloat::npmax(min_ratio,reserve))) out = 1;
    if (out != 0 || max_depth <= 0) return out;
    if(!finite_positive) return 0;
    if(np_min(all9,9)>0. && emin<=reserve) return 0;
    Poly3 left, right;
    for (int i = 0; i < 3; i++) {
        double b0 = b[i][0], b1 = b[i][1], b2 = b[i][2];
        double m01 = 0.5 * (b0 + b1);
        double m12 = 0.5 * (b1 + b2);
        double mm = 0.5 * (m01 + m12);
        left[i] = {b0, m01, mm};
        right[i] = {mm, m12, b2};
    }
    std::int64_t rl = wedge_certify_lanes(left, max_depth - 1, min_ratio, reserve, strict_positive);
    std::int64_t rr = wedge_certify_lanes(right, max_depth - 1, min_ratio, reserve, strict_positive);
    bool inv = (rl == -1) || (rr == -1);
    bool und = (!inv) && ((rl == 0) || (rr == 0));
    bool deg = (!inv) && (!und) && ((rl == 2) || (rr == 2));
    if (inv) return -1;
    if (und) return 0;
    if (deg) return 2;
    return 1;
}

// _wedge_grads(xi, eta, zeta): (6,3)
inline void wedge_grads(double xi, double eta, double zeta, double g[6][3]) {
    double L[3] = {(1.0 - xi) - eta, xi, eta};
    static const double dL[3][2] = {{-1.0, -1.0}, {1.0, 0.0}, {0.0, 1.0}};
    for (int a = 0; a < 3; a++) {
        g[a][0] = (dL[a][0] * 0.5) * (1.0 - zeta);
        g[a][1] = (dL[a][1] * 0.5) * (1.0 - zeta);
        g[a][2] = -0.5 * L[a];
        g[a + 3][0] = (dL[a][0] * 0.5) * (1.0 + zeta);
        g[a + 3][1] = (dL[a][1] * 0.5) * (1.0 + zeta);
        g[a + 3][2] = 0.5 * L[a];
    }
}

// tau: the rounding reserve (validity.py wedge_certificate: the LU samples witnessed by the cofactor), if requested
inline void wedge_validity_one(const double X[6][3], double ref, int max_depth, std::int64_t& verdict, double& min_end, double min_ratio=EPS_J,
                               double* tau=nullptr, double* bmin=nullptr,double* bmax=nullptr) noexcept {
    if(!std::isfinite(ref) || ref==0.) {
        verdict=0; min_end=std::numeric_limits<double>::quiet_NaN();
        if(tau)*tau=std::numeric_limits<double>::infinity();
        if(bmin)*bmin=std::numeric_limits<double>::quiet_NaN();
        if(bmax)*bmax=std::numeric_limits<double>::quiet_NaN();
        return;
    }
    static const double pts[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
    static const double g3[3] = {-1.0, 0.0, 1.0};
    double vals[3][3];
    const double e3 = 3.0 * ((10.0 * EPS_D) * max_abs(&X[0][0], 18));
    double delta = 0.0, product = -1.0;
    for (int i = 0; i < 3; i++) for (int jz = 0; jz < 3; jz++) {
        double g[6][3];
        wedge_grads(pts[i][0], pts[i][1], g3[jz], g);
        double J[3][3];
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) {
            double acc = 0.0;
            for (int a = 0; a < 6; a++) acc = acc + g[a][k] * X[a][d];
            J[k][d] = acc;
        }
        vals[i][jz] = det3_numpy(J);
        const double witness = std::fabs(vals[i][jz] - det3_cofactor(J)) * (1.0 + EPS_D);
        delta = pyfloat::npmax(delta, sample_reserve(J, e3) + witness);
        product = (i == 0 && jz == 0) ? row_product(J) : pyfloat::npmax(product, row_product(J));
    }
    double scale = ref;
    for (int i = 0; i < 3; i++) for (int jz = 0; jz < 3; jz++) vals[i][jz] /= scale;
    Poly3 b;
    for (int i = 0; i < 3; i++) b[i] = {vals[i][0], 2.0 * vals[i][1] - 0.5 * (vals[i][0] + vals[i][2]), vals[i][2]};
    double flat[9], coeffs[9];
    for (int i = 0; i < 3; i++) for (int c = 0; c < 3; c++) { flat[3 * i + c] = vals[i][c]; coeffs[3 * i + c] = b[i][c]; }
    const double reserve = positive_reserve(underflow_guard(2.0 * (((3.0 * delta) / std::fabs(scale) + (9.0 * EPS_D) * max_abs(flat, 9))
                                                  + ((2.0 * double(max_depth)) * EPS_D) * max_abs(coeffs, 9)), product, scale));
    if (tau) *tau = reserve;
    if (bmin) *bmin = np_min(coeffs, 9);
    if (bmax) *bmax = max_abs(coeffs,9);
    verdict = wedge_certify_lanes(b, max_depth, min_ratio, reserve);
    double ends[6] = {vals[0][0], vals[0][2], vals[1][0], vals[1][2], vals[2][0], vals[2][2]};
    min_end = np_min(ends, 6);
}

// ----------------------------------------------------------- tetrahedra ---
// tau: the rounding reserve (validity.py tet_certificate), if requested; a NaN d is 0 (fail closed)
inline void tet_validity_one(const double X[4][3], double ref, std::int64_t& verdict, double& d_out, double min_ratio=EPS_J,
                             double* tau=nullptr) noexcept {
    double M[3][3];
    for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) M[r][d] = X[r + 1][d] - X[0][d];
    double scale = ref;
    const double raw = det3_numpy(M);
    double s[3];
    for (int k = 0; k < 3; k++) s[k] = (std::fabs(M[k][0]) + std::fabs(M[k][1])) + std::fabs(M[k][2]);
    const double delta = (10.0 * EPS_D) * ((s[0] * s[1]) * s[2]) + std::fabs(raw - det3_cofactor(M)) * (1.0 + EPS_D);
    double d = raw / scale;
    const double reserve = positive_reserve(underflow_guard(2.0 * (delta / std::fabs(scale) + EPS_D * std::fabs(d)), row_product(M), scale));
    if (tau) *tau = reserve;
    verdict = (d <= 0.0) ? -1 : ((d > min_ratio && d > reserve) ? 1
                                : ((d <= min_ratio && d > reserve) ? 2 : 0));
    d_out = d;
}

// Whole-cell margin against cached, signed reference coefficients. No change
// to contact's centre-normalized certificates or their reuse radii.
struct CellInterval { double lo,hi; };
inline CellInterval cell_interval_whole() noexcept {
    return {-std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()};
}
inline CellInterval cell_interval_add(CellInterval a,CellInterval b) noexcept {
    const double lo=a.lo+b.lo,hi=a.hi+b.hi;
    if(std::isnan(lo)||std::isnan(hi)) return cell_interval_whole();
    return {std::nextafter(lo,-std::numeric_limits<double>::infinity()),
            std::nextafter(hi,std::numeric_limits<double>::infinity())};
}
inline CellInterval cell_interval_sub(CellInterval a,CellInterval b) noexcept {
    return cell_interval_add(a,{-b.hi,-b.lo});
}
inline CellInterval cell_interval_mul(CellInterval a,CellInterval b) noexcept {
    if((a.lo==0.&&a.hi==0.)||(b.lo==0.&&b.hi==0.)) return {0.,0.};
    const double p[4]={a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    double lo=p[0],hi=p[0];
    for(double v:p) {
        if(std::isnan(v)) return cell_interval_whole();
        lo=std::min(lo,v); hi=std::max(hi,v);
    }
    return {std::nextafter(lo,-std::numeric_limits<double>::infinity()),
            std::nextafter(hi,std::numeric_limits<double>::infinity())};
}
inline double quadratic_lower(double b0,double b1,double b2) noexcept {
    if(!std::isfinite(b0)||!std::isfinite(b1)||!std::isfinite(b2))
        return -std::numeric_limits<double>::infinity();
    const CellInterval p0{b0,b0},p1{b1,b1},p2{b2,b2};
    const auto curvature=cell_interval_add(cell_interval_sub(p0,cell_interval_mul({2.,2.},p1)),p2);
    if(curvature.hi<=0.) return std::min(b0,b2);
    if(!(curvature.lo>0.)) return std::min({b0,b1,b2});
    const auto numerator=cell_interval_sub(p0,p1);
    const CellInterval inverse{std::nextafter(1./curvature.hi,-std::numeric_limits<double>::infinity()),
                               std::nextafter(1./curvature.lo,std::numeric_limits<double>::infinity())};
    auto t=cell_interval_mul(numerator,inverse);
    t={std::clamp(t.lo,0.,1.),std::clamp(t.hi,0.,1.)};
    const auto s=cell_interval_sub({1.,1.},t);
    const auto left=cell_interval_add(cell_interval_mul(s,p0),cell_interval_mul(t,p1));
    const auto right=cell_interval_add(cell_interval_mul(s,p1),cell_interval_mul(t,p2));
    const auto value=cell_interval_add(cell_interval_mul(s,left),cell_interval_mul(t,right));
    return std::min({b0,b2,value.lo});
}

inline std::pair<double,double> quadratic_minimum(double b0,double b1,double b2) noexcept {
    double value=b0<=b2 ? b0 : b2, t=b0<=b2 ? 0. : 1.;
    const double curvature=(b0-2.*b1)+b2, numerator=b0-b1;
    if(curvature>0. && numerator>0. && numerator<curvature) {
        const double s=numerator/curvature;
        const double candidate=(1.-s)*((1.-s)*b0+s*b1)+s*((1.-s)*b1+s*b2);
        if(candidate<value) { value=candidate; t=s; }
    }
    return {value,t};
}

// Each axis expresses p as a convex combination of nine quadratics. Their
// smallest exact minimum is a lower bound; negative bounds never reject.
// Actual subcell edge minima may supply rejection witnesses. Used only after
// the ordinary coefficient/subdivision certificate returns unresolved.
inline std::int64_t hex_refine_margin(const Hex27& b,int depth,const std::array<double,3>& lo,
                              const std::array<double,3>& hi,double* point=nullptr,double reserve=0.) noexcept {
    const bool finite=std::all_of(b.begin(),b.end(),[](double v){return std::isfinite(v);});
    if(finite && np_min(b.data(),27)>reserve) return 1;
    double corners[8]; hex_corners(b,corners);
    if(np_min(b.data(),27)>0. && np_min(corners,8)<=reserve) return 0;
    double scale=0.;
    for(double value:b) scale=std::max(scale,std::abs(value));
    const double guard=64.*std::numeric_limits<double>::epsilon()*scale;
    double bound=-std::numeric_limits<double>::infinity();
    for(int axis=0;axis<3;++axis) {
        int other[2],q=0;
        for(int a=0;a<3;++a) if(a!=axis) other[q++]=a;
        double axis_bound=std::numeric_limits<double>::infinity();
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            int index[3]={0,0,0}; index[other[0]]=i; index[other[1]]=j;
            double values[3];
            for(int k=0;k<3;++k) { index[axis]=k; values[k]=b[9*index[0]+3*index[1]+index[2]]; }
            const auto [minimum,t]=quadratic_minimum(values[0],values[1],values[2]);
            axis_bound=std::min(axis_bound,quadratic_lower(values[0],values[1],values[2]));
            if(i!=1 && j!=1 && minimum < -guard) {
                if(point) {
                    point[axis]=(1.-t)*lo[axis]+t*hi[axis];
                    point[other[0]]=i ? hi[other[0]] : lo[other[0]];
                    point[other[1]]=j ? hi[other[1]] : lo[other[1]];
                }
                return -1;
            }
        }
        bound=std::max(bound,axis_bound);
    }
    if(bound>reserve) return 1;
    if(depth==0) return 0;
    std::array<double,3> mid;
    for(int a=0;a<3;++a) mid[a]=.5*(lo[a]+hi[a]);
    bool all_positive=true;
    for(int i=0;i<2;++i) for(int j=0;j<2;++j) for(int k=0;k<2;++k) {
        const int halves[3]={i,j,k}; std::array<double,3> lower,upper;
        Hex27 child=b;
        for(int axis=0;axis<3;++axis) {
            child=hex_split_axis(child,axis,halves[axis]);
            lower[axis]=halves[axis] ? mid[axis] : lo[axis];
            upper[axis]=halves[axis] ? hi[axis] : mid[axis];
        }
        const std::int64_t verdict=hex_refine_margin(child,depth-1,lower,upper,point,reserve);
        if(verdict==-1) return -1;
        all_positive=all_positive && verdict==1;
    }
    return all_positive ? 1 : 0;
}

// What one whole-cell evaluation of a HEXAHEDRON leaves for a carried verdict (cell_validity_carried_batch). Filled
// only by the carrying instantiation of cell_validity_one, which exists for 8-node cells. A tetrahedron takes its
// sample from det3_numpy, whose rounding the reserve covers by an after-the-fact witness that no bound can anticipate:
// it cannot be carried. Wedges and tetrahedra retain their current determinant/witness arithmetic and are evaluated at every call.
// top:      the verdict is 1 by the top-level test (every coefficient finite and above the reserve) with a finite
// corner minimum. A verdict reached by subdivision is not carried.
// margin:   min coefficient - reserve, rounded down: a lower bound of every EXACT Bernstein coefficient of the
// exact margin polynomial of the given coordinates (the reserve bounds the distance between each computed
// coefficient and the exact one, the reference uncertainty included).
// c1, c2:   with every vertex within r (1-norm) of a common translation, each Jacobian row moves by at most r in
// 1-norm (the absolute shape gradients sum to one on the grid), so a sampled determinant moves by at most
// (a0 + r)(a1 + r)(a2 + r) - a0 a1 a2 = r^3 + c2 r^2 + c1 r; c2 = max(a0 + a1 + a2) and
// c1 = max(a0 a1 + a0 a2 + a1 a2) over the 27 samples, a_k outward bounds of the exact rows' 1-norms.
// a_max, l_min: per row, the largest outward and the smallest inward bound of the exact 1-norm over the samples.
// The rest are the operands of the routine's reserve that do not depend on the current coordinates.
struct CellCarry {
    bool top=false;
    double margin=0., reserve=0., c1=0., c2=0., scale=1., magnitude=0., product_ref=0., reference_term=0.,
           corner_ref_min=0.;
    double a_max[3]={0.,0.,0.};
    double l_min[3]={std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity()};
    int count=0;
};

// One sample's rows, accumulated in round-to-nearest (27 samples per cell): per row the largest and the smallest
// computed 1-norm, and the largest sums and pair products of the three computed 1-norms. carry_bounds turns them
// into the outward and inward bounds once per evaluation. s: the sample's three row sums (hex_sample_sums).
inline void carry_rows(const double s[3], CellCarry& out) noexcept {
    for (int k = 0; k < 3; k++) {
        out.a_max[k]=std::max(out.a_max[k],s[k]);
        out.l_min[k]=std::min(out.l_min[k],s[k]);
    }
    out.c1=std::max(out.c1,(s[0]*s[1]+s[0]*s[2])+s[1]*s[2]);
    out.c2=std::max(out.c2,(s[0]+s[1])+s[2]);
}
// The bounds of the exact rows from the accumulated computed 1-norms. The exact row is not the computed one: every
// Jacobian entry is seven rounded additions of exact products, off by at most 3.5 EPS max|X|, and e3 (the routine's
// own bound, three times 7 EPS max|X|) covers the three entries of a row with room; a computed 1-norm (two rounded
// additions) is within a factor 1 +- EPS of the sum of its entries' magnitudes. So, with a_k the exact 1-norms:
// a_k <= s_k (1 + 2 EPS) + e3,   a_k >= s_k (1 - 2 EPS) - e3,
// a_0 + a_1 + a_2 <= c2 (1 + 4 EPS) + 3 e3,
// a_0 a_1 + a_0 a_2 + a_1 a_2 <= c1 (1 + 8 EPS) + 2 e3 (c2 (1 + 4 EPS)) + 3 e3^2,
// each maximum over the samples bounding every sample (the maxima of c1 and c2 may come from different samples).
inline void carry_bounds(double e3, CellCarry& out) noexcept {
    for(int k=0;k<3;++k) {
        out.a_max[k]=cell_reserve_add(cell_reserve_mul(out.a_max[k],1.+2.*EPS_D),e3);
        out.l_min[k]=cell_carry_down(cell_carry_down(out.l_min[k]*(1.-2.*EPS_D))-e3);
    }
    const double sum=cell_reserve_mul(out.c2,1.+4.*EPS_D);
    out.c1=cell_reserve_add(cell_reserve_add(cell_reserve_mul(out.c1,1.+8.*EPS_D),
                                             cell_reserve_mul(cell_reserve_mul(2.,e3),sum)),
                            cell_reserve_mul(3.,cell_reserve_mul(e3,e3)));
    out.c2=cell_reserve_add(sum,cell_reserve_mul(3.,e3));
}

// The whole-cell certificate of one cell. Carry selects the instantiation that also leaves what a carried verdict
// needs: it takes one more argument, the CellCarry it fills, and exists for hexahedra. The instantiation without it
// has no such argument and no statement that reads or writes one.
template <int NV, bool Carry=false, class... Carried>
inline void cell_validity_one(const double* X, const double* reference,
                              double scale, int depth, double threshold,
                              std::int64_t& verdict, double& corner_min, Hex27* margin=nullptr,
                              double reference_reserve=0., Carried&... carry) noexcept {
    static_assert(NV == 8 || NV == 6 || NV == 4, "unsupported cell topology");
    static_assert(Carry ? NV == 8 && sizeof...(Carried) == 1 : sizeof...(Carried) == 0,
                  "one CellCarry for the carrying instantiation (hexahedra), none otherwise");
    Hex27 b{};
    constexpr int nc = NV == 8 ? 27 : NV == 6 ? 9 : 1;
    verdict = 0;
    corner_min = std::numeric_limits<double>::quiet_NaN();
    if(!std::isfinite(scale) || scale==0. || depth<0 || depth>8
            || !std::isfinite(threshold) || threshold<0. || threshold>1.
            || std::isnan(reference_reserve) || reference_reserve<0.) return;
    for(int p=0;p<nc;++p) {
        const bool corner=NV==4 || (NV==6 ? p%3!=1 : (p/9!=1 && p/3%3!=1 && p%3!=1));
        if(!std::isfinite(reference[p]) || (corner && reference[p]<=0.)) return;
    }
    for (int a = 0; a < 3*NV; ++a) if (!std::isfinite(X[a])) return;
    double delta=0.,product=-1.;
    const double e3=NV==4 ? 0. : 3.*(((NV==8 ? 7. : 10.)*EPS_D)*max_abs(X,3*NV));
    // Resolve the topology once, not at every scalar gradient contribution.
    // Retain the vertex accumulation order, including zero terms and no FMA.
    if constexpr (NV == 8) {
        // The 27 row sums once (three samples share each row); the reductions keep the sample order p = 0 to 26.
        double J27[27][3][3], sums[3][9];
        hex_jacobians27(X, J27, sums);
        for (int p = 0; p < 27; ++p) {
            double s[3];
            hex_sample_sums(sums, p, s);
            b[p] = det3_cofactor(J27[p]);
            delta=pyfloat::npmax(delta,sums_reserve(s,e3));
            product=p==0 ? sums_product(s) : pyfloat::npmax(product,sums_product(s));
            if constexpr (Carry) carry_rows(s,carry...);
        }
    } else for (int p = 0; p < nc; ++p) {
        double J[3][3]{};
        if constexpr (NV == 4) {
            for (int k=0;k<3;++k) for (int d=0;d<3;++d) J[k][d]=X[3*(k+1)+d]-X[d];
        } else {
            double wedge[6][3];
            wedge_grads(p/3 == 1 ? 1. : 0., p/3 == 2 ? 1. : 0., p%3-1., wedge);
            for (int k=0;k<3;++k) for (int d=0;d<3;++d) {
                double acc = 0.;
                for (int a=0;a<NV;++a) acc += wedge[a][k] * X[3*a+d];
                J[k][d] = acc;
            }
        }
        b[p] = det3_numpy(J);
        const double witness=std::fabs(b[p]-det3_cofactor(J))*(1.+EPS_D);
        if constexpr(NV==4) delta=(10.*EPS_D)*row_product(J)+witness;
        else delta=pyfloat::npmax(delta,sample_reserve(J,e3)+witness);
        product=p==0 ? row_product(J) : pyfloat::npmax(product,row_product(J));
    }
    const double sample_max=max_abs(b.data(),nc);
    if constexpr (NV == 8) for (int axis=0;axis<3;++axis) hex_bernstein_axis(b,axis);
    if constexpr (NV == 6) for (int i=0;i<9;i+=3) b[i+1]=2.*b[i+1]-.5*(b[i]+b[i+2]);
    corner_min = std::numeric_limits<double>::infinity();
    double current_max=0.,product_max=0.;
    for (int p=0;p<nc;++p) {
        const double current=b[p]/scale;
        const bool corner=NV==4 || (NV==6 ? p%3!=1 : (p/9!=1 && p/3%3!=1 && p%3!=1));
        if (corner) corner_min=std::min(corner_min,current/reference[p]);
        const double reference_product=threshold*reference[p];
        current_max=pyfloat::npmax(current_max,std::fabs(current));
        product_max=pyfloat::npmax(product_max,std::fabs(reference_product));
        b[p]=current-reference_product;
        if (!std::isfinite(b[p])) { corner_min=std::numeric_limits<double>::quiet_NaN(); return; }
    }
    double tau;
    if constexpr(NV==4) tau=underflow_guard(2.*(delta/std::fabs(scale)+EPS_D*current_max),product,scale);
    else tau=underflow_guard(2.*(((NV==8 ? 27. : 3.)*(delta+(6.*EPS_D)*sample_max))/std::fabs(scale)
                                    +EPS_D*current_max),product,scale);
    // Do not use the relative reserve model in exceptional normalized range.
    tau=positive_reserve(tau);
    const double B=max_abs(b.data(),nc),tiny=std::numeric_limits<double>::denorm_min();
    double reserve=cell_reserve_add(tau,cell_reserve_mul(threshold,reference_reserve));
    const double error=cell_reserve_add(cell_reserve_mul(EPS_D,product_max),cell_reserve_mul(EPS_D,B));
    reserve=cell_reserve_add(reserve,cell_reserve_add(error,2.*tiny));
    const int count=2*(NV==8 ? 3 : NV==6 ? 1 : 0)*depth;
    reserve=cell_reserve_add(reserve,cell_reserve_add(cell_reserve_mul(double(count)*EPS_D,B),double(count)*tiny));
    if (margin) *margin=b;
    if constexpr (NV==8) {
        verdict=hex_certify_positive(b,depth,0.,reserve,true);
        if(verdict==0) verdict=hex_refine_margin(b,depth,{-1.,-1.,-1.},{1.,1.,1.},nullptr,reserve);
    }
    else if constexpr (NV==6) {
        Poly3 w;
        for (int i=0;i<3;++i) for (int j=0;j<3;++j) w[i][j]=b[3*i+j];
        verdict=wedge_certify_lanes(w,depth,0.,reserve,true);
    } else verdict=b[0]<=0. ? -1 : b[0]>reserve ? 1 : 0;
    if constexpr (Carry) {
        CellCarry& out=(carry, ...);                      // the one CellCarry of the carrying instantiation
        carry_bounds(e3,out);
        out.reserve=reserve; out.scale=std::fabs(scale); out.magnitude=max_abs(X,3*NV);
        out.product_ref=product_max; out.reference_term=cell_reserve_mul(threshold,reference_reserve);
        out.count=count;
        double corner=std::numeric_limits<double>::infinity();
        bool finite=std::isfinite(reserve) && std::isfinite(corner_min);
        for(int p=0;p<nc;++p) {
            finite=finite && std::isfinite(b[p]);
            if(p/9!=1 && p/3%3!=1 && p%3!=1) corner=std::min(corner,reference[p]);
        }
        out.corner_ref_min=corner;
        const double bmin=np_min(b.data(),nc);
        if(verdict==1 && finite && bmin>reserve) {
            out.margin=std::max(0.,cell_carry_down(bmin-reserve));
            out.top=out.margin>0.;
        }
    }
}

// The record a hexahedron's top-level verdict 1 may leave: a radius and a cap on the coordinate magnitude such that,
// for every configuration whose vertices are within `radius` (1-norm, up to a common translation) of the certified
// one and whose coordinates do not exceed `cap` in magnitude, cell_validity_one returns 1 AT THE TOP LEVEL with a
// finite corner minimum. With primes for the later evaluation: its computed coefficients satisfy b' >= beta' - reserve'
// (the reserve's own contract), the exact ones beta' >= margin - 27 (r^3 + c2 r^2 + c1 r)/|scale| (motion bound;
// the three axis transforms from the 27 samples to the coefficients have absolute row sums up to 27), so the
// top-level test min b' > reserve' holds whenever 27 (r^3 + c2 r^2 + c1 r)/|scale| + 2 res_ub < margin, res_ub an
// upper bound of reserve'. res_ub is the routine's own reserve expression evaluated, every operation outward, on
// upper bounds of its operands at the later coordinates:
// rows:      s'_k <= (a_max_k + r_max + 21 EPS cap)(1 + 2 EPS)   (exact row, its motion, the entries' rounding
// at the later magnitude, the two additions of the 1-norm), radius <= r_max;
// e3':       <= 21 EPS cap (1 + 2 EPS);   delta': sample_reserve of those;   samples: <= s'_0 s'_1 s'_2 (1 + 6 EPS);
// coefficients / |scale|: <= 27 samples (1 + 5 EPS)/|scale|;   margin coefficients: plus max |theta rho|;
// theta rho, theta x reference reserve and the subdivision count are those of the record (same tables).
// Each floating operation of the routine is monotone in its non-negative operands, so the outward evaluation on the
// upper operands dominates the later one. No record (radius 0) unless, at the later coordinates, the routine's
// guards cannot trip (a lower bound of the row-norm product stays above DBL_MIN/EPS^2, 324 EPS times it over
// |scale| above DBL_MIN), the coefficients are finite and the corner minimum is finite.
// cap_factor: the cap is cap_factor x max|X| (2: a translation costs a logarithmic number of evaluations).
struct CellRecord { double radius=0., cap=0., res_ub=0., r_max=0.; };
inline CellRecord cell_carry_record(const CellCarry& c, double cap_factor=2.) noexcept {
    CellRecord out;
    const double dmin=std::numeric_limits<double>::min(), tiny=std::numeric_limits<double>::denorm_min();
    if(!c.top || !(c.margin>0.) || !std::isfinite(c.margin) || !(c.scale>0.) || !std::isfinite(c.scale)
            || !(c.magnitude>0.) || !std::isfinite(c.magnitude) || !(cap_factor>=1.) || !(c.c1>0.)
            || !std::isfinite(c.c1) || !std::isfinite(c.c2) || !(c.corner_ref_min>0.)) return out;
    const double cap=cell_reserve_mul(cap_factor,c.magnitude);
    const double lmin=std::min({c.l_min[0],c.l_min[1],c.l_min[2]});
    if(!std::isfinite(cap) || !(lmin>0.) || !std::isfinite(lmin)) return out;
    const double r_max=.5*lmin;
    const double e21=cell_reserve_mul(21.*EPS_D,cap);
    const double e3=cell_reserve_mul(e21,1.+2.*EPS_D);
    double S[3],L[3];
    for(int k=0;k<3;++k) {
        S[k]=cell_reserve_mul(cell_reserve_add(cell_reserve_add(c.a_max[k],r_max),e21),1.+2.*EPS_D);
        L[k]=cell_carry_down(cell_carry_down(c.l_min[k]-r_max)-e3);
        if(!(L[k]>0.) || !std::isfinite(S[k])) return out;
    }
    // sample_reserve, the samples and the coefficients at the upper operands
    const double ee=cell_reserve_mul(e3,e3);
    const double pairs=cell_reserve_add(cell_reserve_add(cell_reserve_mul(S[0],S[1]),cell_reserve_mul(S[0],S[2])),
                                        cell_reserve_mul(S[1],S[2]));
    const double sum=cell_reserve_add(cell_reserve_add(S[0],S[1]),S[2]);
    const double product=cell_reserve_mul(cell_reserve_mul(S[0],S[1]),S[2]);
    const double delta=cell_reserve_add(cell_reserve_add(cell_reserve_add(cell_reserve_mul(e3,pairs),
                           cell_reserve_mul(ee,sum)),cell_reserve_mul(ee,e3)),cell_reserve_mul(6.*EPS_D,product));
    const double samples=cell_reserve_mul(product,1.+6.*EPS_D);
    const double current=cell_reserve_div(cell_reserve_mul(cell_reserve_mul(27.,samples),1.+5.*EPS_D),c.scale);
    const double B=cell_reserve_mul(cell_reserve_add(current,c.product_ref),1.+EPS_D);
    // the routine's reserve, in its own order
    const double tau=2.*cell_reserve_add(cell_reserve_div(cell_reserve_mul(27.,cell_reserve_add(delta,
                           cell_reserve_mul(6.*EPS_D,samples))),c.scale),cell_reserve_mul(EPS_D,current));
    double res=cell_reserve_add(tau,c.reference_term);
    const double error=cell_reserve_add(cell_reserve_mul(EPS_D,c.product_ref),cell_reserve_mul(EPS_D,B));
    res=cell_reserve_add(res,cell_reserve_add(error,2.*tiny));
    res=cell_reserve_add(res,cell_reserve_add(cell_reserve_mul(double(c.count)*EPS_D,B),double(c.count)*tiny));
    // the later evaluation's guards and its finiteness
    const double product_low=cell_carry_down(cell_carry_down(cell_carry_down(L[0]*L[1])*L[2])*(1.-4.*EPS_D));
    if(!std::isfinite(res) || !std::isfinite(B) || !std::isfinite(cell_reserve_div(current,c.corner_ref_min))
            || !(product_low>=2.*(dmin/(EPS_D*EPS_D))) || !(cell_carry_down(cell_carry_down(324.*EPS_D*product_low)/c.scale)>=2.*dmin)
            || !(c.scale>=2.*(dmin/EPS_D))) return out;
    const double budget=cell_carry_down(c.margin-2.*res);
    if(!(budget>0.)) return out;
    // Closed form: with m = budget |scale| / 27 and rho = m / c1, R = m / (c1 + c2 rho + rho^2) is at most rho, so
    // R^3 + c2 R^2 + c1 R <= R (rho^2 + c2 rho + c1) = m. Verified outward below, halved if the check fails.
    const double m=cell_carry_down(cell_carry_down(budget*c.scale)/27.);
    if(!(m>0.)) return out;
    const double rho=cell_reserve_div(m,c.c1);
    double R=cell_carry_down(m/cell_reserve_add(cell_reserve_add(c.c1,cell_reserve_mul(c.c2,rho)),cell_reserve_mul(rho,rho)));
    const auto bound=[&](double r) {
        const double rr=cell_reserve_mul(r,r);
        const double value=cell_reserve_add(cell_reserve_add(cell_reserve_mul(rr,r),cell_reserve_mul(c.c2,rr)),
                                            cell_reserve_mul(c.c1,r));
        return cell_reserve_div(cell_reserve_mul(27.,value),c.scale);
    };
    for(int i=0;i<8 && R>0. && !(bound(R)<budget);++i) R*=.5;
    if(!(R>0.) || !std::isfinite(R) || !(bound(R)<budget)) return out;
    out.radius=std::min(R,r_max); out.cap=cap; out.res_ub=res; out.r_max=r_max;
    return out;
}

// A bound is not a witness. Only subcell corner values identify physical
// reference points; unresolved leaves return false without manufacturing one.
inline bool hex_failure_point(const Hex27& b, const std::array<double,3>& lo,
                              const std::array<double,3>& hi, int depth, double* point) noexcept {
    for(int i=0;i<3;i+=2) for(int j=0;j<3;j+=2) for(int k=0;k<3;k+=2)
        if(b[9*i+3*j+k]<=0.) {
            point[0]=i ? hi[0] : lo[0]; point[1]=j ? hi[1] : lo[1]; point[2]=k ? hi[2] : lo[2];
            return true;
        }
    if(np_min(b.data(),27)>0. || depth==0) return false;
    std::array<double,3> mid;
    for(int i=0;i<3;++i) mid[i]=.5*(lo[i]+hi[i]);
    for(int i=0;i<2;++i) for(int j=0;j<2;++j) for(int k=0;k<2;++k) {
        const int halves[3]={i,j,k}; std::array<double,3> lower,upper;
        Hex27 child=b;
        for(int axis=0;axis<3;++axis) {
            child=hex_split_axis(child,axis,halves[axis]);
            lower[axis]=halves[axis] ? mid[axis] : lo[axis];
            upper[axis]=halves[axis] ? hi[axis] : mid[axis];
        }
        if(hex_failure_point(child,lower,upper,depth-1,point)) return true;
    }
    return false;
}

inline bool wedge_failure_point(const Poly3& b,double lo,double hi,int depth,double* point) noexcept {
    double lowest=std::numeric_limits<double>::infinity();
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        lowest=std::min(lowest,b[i][j]);
        if(j!=1 && b[i][j]<=0.) {
            point[0]=i==1 ? 1. : 0.; point[1]=i==2 ? 1. : 0.; point[2]=j==0 ? lo : hi;
            return true;
        }
    }
    if(lowest>0. || depth==0) return false;
    Poly3 left,right;
    for(int i=0;i<3;++i) {
        double a=.5*(b[i][0]+b[i][1]), c=.5*(b[i][1]+b[i][2]), m=.5*(a+c);
        left[i]={b[i][0],a,m}; right[i]={m,c,b[i][2]};
    }
    double mid=.5*(lo+hi);
    return wedge_failure_point(left,lo,mid,depth-1,point) || wedge_failure_point(right,mid,hi,depth-1,point);
}

template<int NV>
inline void cell_witness_batch(const double* X,const double* reference,const double* scale,
                               std::size_t n,int depth,double threshold,int threads,std::int64_t parallel_min,
                               std::int64_t* verdict,double* minimum,double* point,const double* reference_reserve=nullptr) noexcept {
    constexpr int nc=NV==8 ? 27 : NV==6 ? 9 : 1;
    #pragma omp parallel for schedule(static) num_threads(threads) if (std::int64_t(n)>=parallel_min)
    for(std::size_t i=0;i<n;++i) {
        Hex27 b{};
        for(int c=0;c<3;++c) point[3*i+c]=std::numeric_limits<double>::quiet_NaN();
        cell_validity_one<NV>(X+i*NV*3,reference+i*nc,scale[i],depth,threshold,verdict[i],minimum[i],&b,
                              reference_reserve ? reference_reserve[i] : 0.);
        if(verdict[i]!=-1) continue;
        if constexpr(NV==8) {
            if(!hex_failure_point(b,{-1.,-1.,-1.},{1.,1.,1.},depth,point+3*i))
                hex_refine_margin(b,depth,{-1.,-1.,-1.},{1.,1.,1.},point+3*i);
        }
        else if constexpr(NV==6) {
            Poly3 w;
            for(int j=0;j<3;++j) for(int k=0;k<3;++k) w[j][k]=b[3*j+k];
            wedge_failure_point(w,-1.,1.,depth,point+3*i);
        } else for(int c=0;c<3;++c) point[3*i+c]=0.;
    }
}

template <int NV>
inline void cell_validity_batch(const double* X, const double* reference, const double* scale,
                                std::size_t n, int depth, double threshold, int threads,
                                std::int64_t parallel_min, std::int64_t* verdict, double* minimum,const double* reference_reserve=nullptr) noexcept {
    constexpr int nc = NV == 8 ? 27 : NV == 6 ? 9 : 1;
    #pragma omp parallel for schedule(static) num_threads(threads) if (std::int64_t(n) >= parallel_min)
    for (std::size_t i=0; i<n; ++i)
        cell_validity_one<NV>(X+i*NV*3, reference+i*nc, scale[i], depth, threshold,
                              verdict[i], minimum[i],nullptr,reference_reserve ? reference_reserve[i] : 0.);
}

// Original group rows name immutable reference/scale/reserve/depth authority.
// Only top-level positive HEX proofs carry. Every cache miss computes the
// current verdict, while witness batches remain the uncached instantiation.
inline void cell_validity_carried_batch(const double* X,const double* reference,const double* scale,
        std::size_t n,int depth,double threshold,int threads,std::int64_t parallel_min,
        std::int64_t* verdict,double* minimum,const double* reference_reserve,const int64_t* rows,
        double* at,double* radius,double* record_threshold,double* record_minimum,double* cap) noexcept {
    #pragma omp parallel for schedule(static) num_threads(threads) if(std::int64_t(n)>=parallel_min)
    for(std::size_t i=0;i<n;++i) {
        const std::size_t r=std::size_t(rows[i]);
        const double* x=X+i*24;
        double* a=at+r*24;
        double magnitude=0.;
        if(radius[r]>0. && record_threshold[r]==threshold &&
           cell_certificate_within(reinterpret_cast<const double(*)[3]>(a),8,radius[r],
                                   [&](int v){return x+3*v;},&magnitude) && magnitude<=cap[r]) {
            verdict[i]=1;minimum[i]=record_minimum[r];continue;
        }
        CellCarry carry;
        cell_validity_one<8,true>(x,reference+i*27,scale[i],depth,threshold,verdict[i],minimum[i],nullptr,
                                 reference_reserve ? reference_reserve[i] : 0.,carry);
        const CellRecord record=carry.top ? cell_carry_record(carry) : CellRecord{};
        radius[r]=record.radius;
        if(record.radius>0.) {
            for(int k=0;k<24;++k)a[k]=x[k];
            record_threshold[r]=threshold;record_minimum[r]=minimum[i];cap[r]=record.cap;
        }
    }
}


// Reuse radius of one wedge verdict (wedge_validity_one). The nine sampled determinants
// sit at the triangle corners and zeta in {-1,0,1}; per corner the zeta-quadratic's
// Bernstein middle has row sum three, the ends one. Shape-gradient row sums on that
// grid are two (xi, eta) and one (zeta), so a Jacobian row moves by at most 2r, 2r, r.
inline double wedge_reuse_radius(const double X[6][3], double ref, std::int64_t verdict,
                                  double reserve,double bmin,double emin,double level) noexcept {
    if(!std::isfinite(ref) || ref==0.) return 0.;
    static const double pts[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
    static const double g3[3] = {-1.0, 0.0, 1.0};
    double s1 = 0., s2 = 0., s3 = 0., product = 0.;
    for (int i = 0; i < 3; i++) for (int jz = 0; jz < 3; jz++) {
        double g[6][3];
        wedge_grads(pts[i][0], pts[i][1], g3[jz], g);
        double J[3][3];
        for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) {
            double acc = 0.0;
            for (int a = 0; a < 6; a++) acc = acc + g[a][k] * X[a][d];
            J[k][d] = acc;
        }
        double a[3];
        for (int k = 0; k < 3; k++)
            a[k] = cell_reserve_add(cell_reserve_add(std::fabs(J[k][0]),std::fabs(J[k][1])),std::fabs(J[k][2]));
        // (a1+g1 r)(a2+g2 r)(a3+g3 r) - a1 a2 a3 = s3 r^3 + s2 r^2 + s1 r, with the largest coefficients over samples
        s3 = 4.;
        s2 = std::max(s2,cell_reserve_add(cell_reserve_add(cell_reserve_mul(a[0],2.),
             cell_reserve_mul(a[1],2.)),cell_reserve_mul(a[2],4.)));
        s1 = std::max(s1,cell_reserve_add(cell_reserve_add(cell_reserve_mul(a[0],a[1]),
             cell_reserve_mul(cell_reserve_mul(a[0],a[2]),2.)),
             cell_reserve_mul(cell_reserve_mul(a[1],a[2]),2.)));
        product = std::max(product,cell_reserve_mul(cell_reserve_mul(a[0],a[1]),a[2]));
    }
    const double scale = ref;
    double margin = 0.;   // a verdict 2 is never reused (its reserve grows with |X|)
    if (emin <= 0.0 && verdict == -1) margin = -emin;
    else if (bmin > pyfloat::npmax(EPS_J,reserve) && verdict == 1) margin = positive_reuse_margin(bmin,reserve);
    else return 0.0;
    const double eta = 192.0 * std::numeric_limits<double>::epsilon() * (product / std::fabs(scale) + level);
    return reuse_radius([&](double r) {
        const double rr=cell_reserve_mul(r,r);
        const double value=cell_reserve_add(cell_reserve_add(cell_reserve_mul(s3,cell_reserve_mul(rr,r)),
             cell_reserve_mul(s2,rr)),cell_reserve_mul(s1,r));
        return cell_reserve_div(cell_reserve_mul(3.,value),std::fabs(scale));
    }, margin, eta);
}

// Reuse radius of one tet verdict (tet_validity_one): a constant Jacobian whose rows are
// edge vectors from vertex 0, each moving by at most 2r; no Bernstein factor.
inline double tet_reuse_radius(const double X[4][3], double ref, std::int64_t verdict,
                                double reserve,double d) noexcept {
    double M[3][3], a[3];
    for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) M[r][d] = X[r + 1][d] - X[0][d];
    for (int k = 0; k < 3; k++)
        a[k] = cell_reserve_add(cell_reserve_add(std::fabs(M[k][0]),std::fabs(M[k][1])),std::fabs(M[k][2]));
    const double scale = ref;
    double margin = 0.;
    if (d <= 0.0 && verdict == -1) margin = -d;   // a verdict 2 is never reused (its reserve grows with |X|)
    else if (d > pyfloat::npmax(EPS_J,reserve) && verdict == 1) margin = positive_reuse_margin(d,reserve);
    else return 0.0;
    const double eta = 64.0 * std::numeric_limits<double>::epsilon() * (a[0] * a[1] * a[2] / std::fabs(scale) + std::fabs(d));
    const double s1=cell_reserve_mul(2.,cell_reserve_add(cell_reserve_add(cell_reserve_mul(a[0],a[1]),
         cell_reserve_mul(a[0],a[2])),cell_reserve_mul(a[1],a[2])));
    const double s2=cell_reserve_mul(4.,cell_reserve_add(cell_reserve_add(a[0],a[1]),a[2]));
    return reuse_radius([&](double r) {
        const double rr=cell_reserve_mul(r,r);
        const double value=cell_reserve_add(cell_reserve_add(cell_reserve_mul(8.,cell_reserve_mul(rr,r)),
             cell_reserve_mul(s2,rr)),cell_reserve_mul(s1,r));
        return cell_reserve_div(value,std::fabs(scale));
    }, margin, eta);
}

// ----------------------------------------------------------- quad faces ---
inline std::int64_t quad_face_validity_one(const double P[4][3], double eps) noexcept {
    return quad_certificate(P,eps).verdict;
}

// ------------------------------------------------------- triangle faces ---
// imppy/fem/validity.py triangle_face_validity, bit for bit: the quads' degeneracy inequality
// for triangles -- twice the area of the triangle (translated by its first corner, scaled by its largest |coordinate|)
// must exceed 4 eps maxedge^2 (eps = contact.quad_degeneracy_eps; a quad corner's normal |e01 x e03| / 4 > eps
// maxedge^2) by the rounding reserve 64 EPS maxedge^2; 1 regular, 0 degenerate / non-finite (fail closed).
inline std::int64_t triangle_face_validity_one(const double P[3][3], double eps) noexcept {
    if (!std::isfinite(eps) || eps < 0.0) return 0;
    for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) if (!std::isfinite(P[a][d])) return 0;
    double q[3][3], scale = 0.0;
    for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) { q[a][d] = P[a][d] - P[0][d]; scale = std::max(scale, std::fabs(q[a][d])); }
    if (!std::isfinite(scale) || !(scale > 0.0)) return 0;
    for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) q[a][d] = q[a][d] / scale;
    const double* u = q[1]; const double* v = q[2];
    const double w[3] = {q[2][0] - q[1][0], q[2][1] - q[1][1], q[2][2] - q[1][2]};
    const double n0 = u[1] * v[2] - u[2] * v[1];
    const double n1 = u[2] * v[0] - u[0] * v[2];
    const double n2 = u[0] * v[1] - u[1] * v[0];
    const double area2 = std::sqrt(n0 * n0 + n1 * n1 + n2 * n2);
    // the quads' inequality (2A > 4 eps maxedge^2) with its rounding reserve; numpy's maximum, NaN-propagating
    const double h2 = pyfloat::npmax(pyfloat::npmax(u[0] * u[0] + u[1] * u[1] + u[2] * u[2],
                                                    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]),
                                     w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const double threshold = (4.0 * eps) * h2;
    const double reserve = (64.0 * EPS_D) * h2;
    return (std::isfinite(area2) && std::isfinite(threshold) && h2 > 0.0 && area2 - threshold > reserve) ? 1 : 0;
}

}  // namespace ck
