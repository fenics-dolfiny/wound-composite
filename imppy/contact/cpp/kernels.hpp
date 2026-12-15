// Native contact projections and closest-point certificates.
// Shared scalar primitives use explicit association, NaN/tie rules and
// contraction settings. Dot/reduction variants name their evaluation order;
// call sites select the variant for their array layout. The original-input
// hull certificate is an additional sufficient distance proof and need not
// select the same incumbent as subdivision within a permitted distance tier.
// Build without fast-math or reassociation and with FP contraction disabled.
#pragma once
#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cfenv>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace ck {

using V3 = std::array<double, 3>;
using V2 = std::array<double, 2>;
using P4 = std::array<V3, 4>;
static constexpr double INF = std::numeric_limits<double>::infinity();
static constexpr double EPS = 2.220446049250313e-16;          // np.finfo(float).eps
static constexpr double CP_FP_ALLOWANCE = 128.0 * EPS;        // _CP_FP_ALLOWANCE (K = 128; see contact/geometry.py)
static constexpr double GN_SINGULAR_REL = 1e-12;              // _GN_SINGULAR_REL: sin^2 of the tangents' angle
static constexpr double GUARD_EPS = 32.0 * EPS;               // _GUARD_EPS: arithmetic floor of the substitution guards, times the natural scale
static constexpr double CP_CERT_RTOL = 1e-7;                  // _CP_CERT_RTOL
static constexpr double CP_CERT_FLOOR_REL = 1e-5;             // _CP_CERT_FLOOR_REL
static constexpr int CP_CERT_MAX_BOXES = 4096;                // _CP_CERT_MAX_BOXES
static constexpr int GN_MAX_IT_EXT = 40;                      // _GN_MAX_IT_EXT (imppy/contact/search.py)

// ---------------------------------------------------------------- vectors ---
// EVERY numpy accumulation (BLAS dot, matmul, einsum, add.reduce) starts from
// +0.0, so an all-zero sum is +0.0 whatever the signs of its terms; the
// leading `0.0 +` below is that accumulator, exact for every other value.
// An ELEMENTWISE expression (a*b + c*d + e*f on arrays) has no accumulator:
// sum3_seq. The two kinds print differently through the sign of zero.
inline double dot3_fresh(const V3& a, const V3& b) { return ((0.0 + a[0] * b[0]) + a[2] * b[2]) + a[1] * b[1]; }
inline double dot3_off8(const V3& a, const V3& b) { return ((0.0 + a[0] * b[0]) + a[1] * b[1]) + a[2] * b[2]; }
inline double sum3_seq(double a, double b, double c) { return (a + b) + c; }                 // elementwise a + b + c
inline double red3(double a, double b, double c) { return ((0.0 + a) + b) + c; }             // .sum() over 3
inline double red4(double a, double b, double c, double d) { return (((0.0 + a) + b) + c) + d; }   // .sum() over 4
inline double dot3_red(const V3& a, const V3& b) { return red3(a[0] * b[0], a[1] * b[1], a[2] * b[2]); }   // (u*v).sum(axis=1)
inline double dot2_red(const V2& a, const V2& b) { return (0.0 + a[0] * b[0]) + a[1] * b[1]; }            // np.dot on 2-vectors
inline double norm3_fresh(const V3& a) { return std::sqrt(dot3_fresh(a, a)); }
inline double norm3_red(const V3& a) { return std::sqrt(dot3_red(a, a)); }                  // np.linalg.norm(axis=1)
inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 scl(double s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline V3 divs(const V3& a, double s) { return {a[0] / s, a[1] / s, a[2] / s}; }
inline V3 neg(const V3& a) { return {-a[0], -a[1], -a[2]}; }
inline V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline bool finite3(const V3& a) { return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]); }

// numpy argmin / argmax over a small array: first extremum (a +-0 tie keeps
// the first index); a NaN, if any, wins from its first position.
inline int np_argmin(const double* v, int n) {
    for (int i = 0; i < n; i++) if (std::isnan(v[i])) return i;
    int k = 0;
    for (int i = 1; i < n; i++) if (v[i] < v[k]) k = i;
    return k;
}
inline int np_argmax(const double* v, int n) {
    for (int i = 0; i < n; i++) if (std::isnan(v[i])) return i;
    int k = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[k]) k = i;
    return k;
}

// numpy pairwise summation of a contiguous run (add.reduce): sequential below
// 8 elements, 8 partial sums combined as a tree up to the block size of 128,
// and above that numpy's recursive halving (n2 = n/2 rounded down to a
// multiple of 8).
inline double np_pairwise_sum(const double* a, int n) {
    if (n < 8) {
        double res = 0.0;
        for (int i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        int i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return np_pairwise_sum(a, n2) + np_pairwise_sum(a + n2, n - n2);
}

// NumPy's outer iterator chunks a contiguous reduction at its runtime buffer
// size. The provider returns each chunk in order, possibly from bounded scratch.
template<class Chunk> inline double contact_buffered_sum(size_t size,int block,Chunk&& chunk) {
    if(block<1) throw std::invalid_argument("invalid contact reduction block");
    double sum=0.;
    for(size_t start=0;start<size;start+=size_t(block)) {
        const auto count=std::min(size_t(block),size-start);
        sum+=np_pairwise_sum(chunk(start,count),int(count));
    }
    return sum;
}
inline double contact_array_sum(const std::vector<double>& terms,int block) {
    return contact_buffered_sum(terms.size(),block,[&](size_t start,size_t) { return terms.data()+start; });
}

// ------------------------------------------------------- bilinear patch ---
struct Shape { double N[4], dxi[4], deta[4]; };

// 0.25 * np.array([(1 - xi) * (1 - eta), ...]) and the two derivative rows
inline Shape shape(double xi, double eta) {
    Shape s;
    s.N[0] = 0.25 * ((1.0 - xi) * (1.0 - eta));
    s.N[1] = 0.25 * ((1.0 + xi) * (1.0 - eta));
    s.N[2] = 0.25 * ((1.0 + xi) * (1.0 + eta));
    s.N[3] = 0.25 * ((1.0 - xi) * (1.0 + eta));
    s.dxi[0] = 0.25 * (-(1.0 - eta));
    s.dxi[1] = 0.25 * (1.0 - eta);
    s.dxi[2] = 0.25 * (1.0 + eta);
    s.dxi[3] = 0.25 * (-(1.0 + eta));
    s.deta[0] = 0.25 * (-(1.0 - xi));
    s.deta[1] = 0.25 * (-(1.0 + xi));
    s.deta[2] = 0.25 * (1.0 + xi);
    s.deta[3] = 0.25 * (1.0 - xi);
    return s;
}

// N @ P for N (4,) and P (4,3), the einsums and (N[:, None] * P).sum(axis=0):
// sequential over the vertices from the +0.0 accumulator
inline V3 matvec(const double N[4], const P4& P) {
    V3 r;
    for (int d = 0; d < 3; d++)
        r[d] = red4(N[0] * P[0][d], N[1] * P[1][d], N[2] * P[2][d], N[3] * P[3][d]);
    return r;
}

// the four bilinear coefficient vectors A + B xi + C eta + D xi eta, as
// 0.25 * (+-Q0 +- Q1 +- Q2 +- Q3) evaluated left to right
struct ABCD { V3 A, B, C, D; };
inline ABCD abcd(const P4& Q) {
    ABCD c;
    for (int d = 0; d < 3; d++) {
        c.A[d] = 0.25 * (((Q[0][d] + Q[1][d]) + Q[2][d]) + Q[3][d]);
        c.B[d] = 0.25 * (((-Q[0][d] + Q[1][d]) + Q[2][d]) - Q[3][d]);
        c.C[d] = 0.25 * (((-Q[0][d] - Q[1][d]) + Q[2][d]) + Q[3][d]);
        c.D[d] = 0.25 * (((Q[0][d] - Q[1][d]) + Q[2][d]) - Q[3][d]);
    }
    return c;
}

// ------------------------------------------------------------ statistics ---
// One evaluation's increments of the run counters _CP_STATS (the Python dict
// stays the authority; the binding merges these into it after every call).
struct CpStats {
    std::int64_t evals = 0, convex = 0, nonconvex = 0, pruned = 0, local_probe = 0, fd_basin_switch = 0,
         stuck = 0, kkt_fixed = 0, robust = 0, certified = 0, unverified = 0, reroute = 0,
         selected_uncertified = 0, cert_fail = 0;
    // max-type keys: Python does dict[k] = max(dict[k], value) at each site;
    // the running maximum over one call merges the same way (max(a, v) is v
    // only when v > a, so a NaN never replaces anything, as in Python).
    std::int64_t cert_boxes_max = -1;       // -1: no certificate ran in this call
    double gain_max = -INF;         // -inf: no gain was recorded in this call
};
// Additive counters in publication order. Each consumer owns its update
// policy; the two maxima deliberately stay outside this inventory.
template<class Visitor> inline void visit_cp_counters(Visitor&& visit) {
#define COUNTER(name) visit(#name,&CpStats::name)
    COUNTER(evals); COUNTER(convex); COUNTER(nonconvex); COUNTER(pruned); COUNTER(local_probe);
    COUNTER(fd_basin_switch); COUNTER(stuck); COUNTER(kkt_fixed); COUNTER(robust); COUNTER(certified);
    COUNTER(unverified); COUNTER(reroute); COUNTER(selected_uncertified); COUNTER(cert_fail);
#undef COUNTER
}
inline void merge_cp_statistics(CpStats& target,const CpStats& source) {
    visit_cp_counters([&](const char*,auto member) {
        target.*member+=source.*member;
    });
    target.cert_boxes_max=std::max(target.cert_boxes_max,source.cert_boxes_max);
    target.gain_max=std::max(target.gain_max,source.gain_max);
}

// ----------------------------------------------------- Bernstein bounds ---
// _cp_biquadratic_bernstein_min on ONE patch ALREADY TRANSLATED by the query
// point (x = None on the Python side), R the translated parent's coordinate
// scale: (lower, corner_min).
inline void bernstein_min_t(const P4& Q4t, double R, double& lower, double& corner_min) {
    static const double T[3][3] = {{1.0, -1.0, 1.0}, {1.0, 0.0, -1.0}, {1.0, 1.0, 1.0}};   // _CP_BERN_T
    ABCD q = abcd(Q4t);
    V3 r0 = q.A;
    double c[3][3];
    c[0][0] = dot3_red(r0, r0);
    c[1][0] = 2.0 * dot3_red(r0, q.B);
    c[0][1] = 2.0 * dot3_red(r0, q.C);
    c[1][1] = 2.0 * (dot3_red(r0, q.D) + dot3_red(q.B, q.C));
    c[2][0] = dot3_red(q.B, q.B);
    c[0][2] = dot3_red(q.C, q.C);
    c[2][1] = 2.0 * dot3_red(q.B, q.D);
    c[1][2] = 2.0 * dot3_red(q.C, q.D);
    c[2][2] = dot3_red(q.D, q.D);
    double bern[3][3];
    for (int i = 0; i < 3; i++) {
        double tc[3][3];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) tc[a][b] = T[i][a] * c[a][b];
        for (int j = 0; j < 3; j++) {
            double acc = 0.0;                       // einsum 'ia,nab,jb->nij': a outer, b inner
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    acc = acc + tc[a][b] * T[j][b];
            bern[i][j] = acc;
        }
    }
    double bmin = bern[0][0];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) bmin = pyfloat::npmin(bmin, bern[i][j]);
    double absc[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) absc[3 * i + j] = std::fabs(c[i][j]);
    // K eps ((sum|c| + R sqrt(c00)) + (eps R) R), the association numpy evaluates
    lower = bmin - CP_FP_ALLOWANCE * (((0.0 + np_pairwise_sum(absc, 9)) + R * std::sqrt(c[0][0])) + (EPS * R) * R);
    corner_min = pyfloat::npmin(pyfloat::npmin(bern[0][0], bern[0][2]), pyfloat::npmin(bern[2][0], bern[2][2]));
}

// np.abs(Q4).max(axis=(1, 2)) of one patch: numpy's max, NaN propagates
inline double patch_scale(const P4& Q4t) {
    double R = std::fabs(Q4t[0][0]);
    for (int k = 0; k < 4; k++)
        for (int d = 0; d < 3; d++) {
            if (k == 0 && d == 0) continue;
            double v = std::fabs(Q4t[k][d]);
            if (std::isnan(R)) return R;
            if (std::isnan(v) || v > R) R = v;
        }
    return R;
}

// the (Q4, x) entry: translate, own scale. Reached only through the binding (the solver's callers pass translated sub-patches with the parent's scale)
inline void bernstein_min(const P4& Q4, const V3& x, double& lower, double& corner_min) noexcept {
    P4 Qt = {sub(Q4[0], x), sub(Q4[1], x), sub(Q4[2], x), sub(Q4[3], x)};
    bernstein_min_t(Qt, patch_scale(Qt), lower, corner_min);
}

namespace quad_support {
inline bool supported_arithmetic();
inline bool convexity(const P4& P,const V3& x);
}

// The ordinary arithmetic is an opportunity screen. Positive authority also
// requires an original-input error filter or the outward Sylvester proof.
inline bool convex_on_patch(const P4& Q4, const V3& X) noexcept {
    if(!quad_support::supported_arithmetic()) return false;
    P4 Qt = {sub(Q4[0], X), sub(Q4[1], X), sub(Q4[2], X), sub(Q4[3], X)};   // translated at entry
    ABCD q = abcd(Qt);
    V3 r0 = q.A;
    double BB = dot3_red(q.B, q.B), CC = dot3_red(q.C, q.C), DD = dot3_red(q.D, q.D);
    double BD = dot3_red(q.B, q.D), CD = dot3_red(q.C, q.D), BC = dot3_red(q.B, q.C), r0D = dot3_red(r0, q.D);
    auto qmin = [](double a0, double a1, double a2) {
        double t = (a2 > 0.0) ? pyfloat::npclip(-a1 / a2, -1.0, 1.0) : -pyfloat::npsign(a1);
        return (a0 + (2.0 * a1) * t) + (a2 * t) * t;
    };
    double h11 = qmin(BB, BD, DD);
    double h22 = qmin(CC, CD, DD);
    double g0 = BC + r0D;
    double gmax = 0.0;
    const double sgn[2] = {-1.0, 1.0};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            double sx = sgn[i], se = sgn[j];
            gmax = pyfloat::npmax(gmax, std::fabs(((g0 + (2.0 * sx) * BD) + (2.0 * se) * CD) + ((2.0 * sx) * se) * DD));
        }
    double base = ((BB + CC) + DD) + dot3_red(r0, r0);
    double scale = base * base;
    if(!((h11 > 0.0) && (h22 > 0.0) &&
         (h11 * h22 > gmax * gmax + CP_FP_ALLOWANCE * scale))) return false;
    const double radius=patch_scale(Qt);
    if(radius>=0x1p-200 && radius<=0x1p200) {
        // R <= 2^exponent. These thresholds are EXACT normal powers of two,
        // exceeding the proved 384u R^2 and 65536u R^4 error bounds.
        int exponent;
        std::frexp(radius,&exponent);
        const double diagonal_error=std::ldexp(0x1p-44,2*exponent);
        const double determinant_error=std::ldexp(0x1p-36,4*exponent);
        const double determinant=h11*h22-gmax*gmax;
        if(h11>diagonal_error && h22>diagonal_error &&
           determinant>determinant_error) return true;
    }
    return quad_support::convexity(Q4,X);
}

// np.linspace(-1.0, 1.0, num) as numpy computes it
inline std::vector<double> np_linspace_m1_1(int num) {
    std::vector<double> g(num);
    double delta = 1.0 - (-1.0);
    double step = delta / double(num - 1);
    for (int i = 0; i < num; i++) g[i] = double(i) * step + (-1.0);
    g[num - 1] = 1.0;
    return g;
}

// cp_patch_lower_bound on ONE patch, ONE point
inline double patch_lower_bound(const P4& Q4, const V3& X, int levels = 2) {
    if (levels < 0 || levels > 20) throw std::invalid_argument("levels must be in [0, 20]");
    P4 Qt = {sub(Q4[0], X), sub(Q4[1], X), sub(Q4[2], X), sub(Q4[3], X)};   // translated at entry
    double Rp = patch_scale(Qt);                                             // the parent's scale for every sub-patch
    int npts = (1 << levels) + 1;
    std::vector<double> g = np_linspace_m1_1(npts);
    double h = g[1] - g[0];
    int nseg = npts - 1;
    double best = INF;
    bool first = true;
    for (int i = 0; i < nseg; i++)              // xi outer (meshgrid 'ij' then ravel)
        for (int j = 0; j < nseg; j++) {
            double xa = g[i], ea = g[j];
            double xb = xa + h, eb = ea + h;
            const double cx[4] = {xa, xb, xb, xa};
            const double ce[4] = {ea, ea, eb, eb};
            P4 sub4;
            for (int k = 0; k < 4; k++) {
                Shape s = shape(cx[k], ce[k]);
                sub4[k] = matvec(s.N, Qt);
            }
            double lo, cm;
            bernstein_min_t(sub4, Rp, lo, cm);
            best = first ? lo : pyfloat::npmin(best, lo);
            first = false;
        }
    return best;
}

// Query-local interpolation avoids discarding sub-ULP tangential residuals.
// Tangents use a face-local origin so a distant query cannot erase face size.
inline P4 relative_quad(const P4& P,const V3& origin) {
    return {sub(P[0],origin),sub(P[1],origin),sub(P[2],origin),sub(P[3],origin)};
}
template<class Points,class Weights>
inline V3 material_residual(const Points& P,const Weights& w,const V3& query) {
    size_t first=0,second=0,count=0;
    for(size_t i=0;i<P.size();++i) if(w[i]!=0.) {
        if(count==0) first=i; else if(count==1) second=i;
        ++count;
    }
    if(count==1) return scl(w[first],sub(P[first],query));
    if(count==2) {
        if(P[second]<P[first]) std::swap(first,second);
        return add(scl(w[first],sub(P[first],query)),scl(w[second],sub(P[second],query)));
    }
    V3 r{};
    for(size_t i=0;i<P.size();++i) for(int d=0;d<3;++d) r[d]+=w[i]*(P[i][d]-query[d]);
    return r;
}

// ------------------------------------------------- local certificates ---
struct Hess { double lam; V2 v; double tr; };

// cp_free_hessian_min
inline Hess free_hessian_min(const P4& P, const V3& x, double xi, double eta, bool fix_xi, bool fix_eta) {
    const auto Pt=relative_quad(P,x), Pa=relative_quad(P,P[0]);
    Shape s = shape(xi, eta);
    V3 r = matvec(s.N, Pt);
    V3 J1 = matvec(s.dxi, Pa);
    V3 J2 = matvec(s.deta, Pa);
    V3 c;
    for (int d = 0; d < 3; d++) c[d] = 0.25 * (((Pa[0][d] - Pa[1][d]) + Pa[2][d]) - Pa[3][d]);
    double h11 = 2.0 * dot3_fresh(J1, J1);
    double h22 = 2.0 * dot3_fresh(J2, J2);
    double h12 = 2.0 * (dot3_fresh(J1, J2) + dot3_fresh(r, c));
    if (fix_xi && fix_eta) return {0.0, {0.0, 0.0}, h11 + h22};
    if (fix_xi) return {h22, {0.0, 1.0}, h11 + h22};
    if (fix_eta) return {h11, {1.0, 0.0}, h11 + h22};
    double tr = h11 + h22;
    double det = h11 * h22 - h12 * h12;
    double disc = std::sqrt(pyfloat::pymax(tr * tr - 4.0 * det, 0.0));
    double lam = 0.5 * (tr - disc);
    V2 v = (std::fabs(h12) + std::fabs(lam - h11) > 0.0) ? V2{h12, lam - h11} : V2{1.0, 0.0};
    double nv = std::sqrt(dot2_red(v, v));
    if (nv > 0.0) v = {v[0] / nv, v[1] / nv}; else v = {1.0, 0.0};
    return {lam, v, tr};
}

// cp_projected_kkt
inline bool projected_kkt(const P4& P, const V3& x, double xi, double eta, double tol_rel = 1e-6) {
    const auto Pt=relative_quad(P,x), Pa=relative_quad(P,P[0]);
    Shape s = shape(xi, eta);
    V3 r = matvec(s.N, Pt);
    V3 J1 = matvec(s.dxi, Pa);
    V3 J2 = matvec(s.deta, Pa);
    double g1 = 2.0 * dot3_fresh(J1, r), g2 = 2.0 * dot3_fresh(J2, r);
    double Jn = pyfloat::pymax(norm3_fresh(J1), norm3_fresh(J2));
    double tol = ((tol_rel * 2.0) * Jn) * pyfloat::pymax(std::sqrt(pyfloat::pymax(dot3_fresh(r, r), 0.0)), Jn) + 1e-300;
    auto ok = [tol](double u, double g) {
        if (u >= 1.0 - 1e-12) return g <= tol;
        if (u <= -1.0 + 1e-12) return g >= -tol;
        return std::fabs(g) <= tol;
    };
    return ok(xi, g1) && ok(eta, g2);
}

// Exceptional range only. Positive independent tangent scales preserve the
// oriented normal and its existing relative-sine guard. No dimensional area
// squares survive in this recovery, so regular large/small charts stay regular.
inline V3 quad_normal_recover(const V3& tangent1,const V3& tangent2) noexcept {
    if(!finite3(tangent1)||!finite3(tangent2)) {
        const double invalid=std::numeric_limits<double>::quiet_NaN();
        return {invalid,invalid,invalid};
    }
    const double sa=std::max({std::abs(tangent1[0]),std::abs(tangent1[1]),std::abs(tangent1[2])});
    const double sb=std::max({std::abs(tangent2[0]),std::abs(tangent2[1]),std::abs(tangent2[2])});
    if(sa==0.||sb==0.)return {0.,0.,1.}; // Existing degenerate-iterate placeholder; not a certificate.
    const auto a=divs(tangent1,sa),b=divs(tangent2,sb),normal=cross(a,b);
    const double length=norm3_fresh(normal);
    const double guard=GUARD_EPS*std::sqrt(dot3_fresh(a,a)*dot3_fresh(b,b));
    return length<=guard ? V3{0.,0.,1.} : divs(normal,length);
}
inline bool quad_normal_range_lost(double length,double scale) noexcept {
    // sqrt(binary64 min-normal) is exact and needs no per-call libm operation.
    return !std::isfinite(length)||!std::isfinite(scale)||scale==0.||length<0x1p-511;
}

// cp_surface_point
inline void surface_point(const P4& P, double xi, double eta, V3& xq, V3& n) {
    const auto Pa=relative_quad(P,P[0]);
    Shape s = shape(xi, eta);
    xq = add(P[0],matvec(s.N, Pa));
    V3 J1 = matvec(s.dxi, Pa);
    V3 J2 = matvec(s.deta, Pa);
    V3 nq = cross(J1, J2);
    double nn = norm3_fresh(nq);
    double sc = GUARD_EPS * std::sqrt(dot3_fresh(J1, J1) * dot3_fresh(J2, J2));   // (GUARDS) |J1||J2| scale
    n = quad_normal_range_lost(nn,sc) ? quad_normal_recover(J1,J2) :
        (nn<=sc ? V3{0.,0.,1.} : divs(nq,nn));
}

static const double CP_CORNER_PARAM[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};

// cp_edge_param
inline V2 edge_param(const double w[4]) {
    int k = np_argmax(w, 4);
    int nxt = (k + 1) % 4;
    int prv = (k + 3) % 4;
    double t;
    const double *a, *b;
    if (w[nxt] >= w[prv]) { t = w[nxt]; a = CP_CORNER_PARAM[k]; b = CP_CORNER_PARAM[nxt]; }
    else { t = w[k]; a = CP_CORNER_PARAM[prv]; b = CP_CORNER_PARAM[k]; }
    return {(1.0 - t) * a[0] + t * b[0], (1.0 - t) * a[1] + t * b[1]};
}

struct SegmentProjection { V3 point; double first,second; };

// Coordinate ordering determines arithmetic only, never physical identity.
// Swap canonical weights directly: complementing the reversed parameter a
// second time would reintroduce orientation-dependent rounding.
inline SegmentProjection canonical_segment_projection(const V3& first,const V3& second,const V3& x) {
    if(!finite3(first) || !finite3(second) || !finite3(x))
        throw std::invalid_argument("segment projection requires finite 3-vectors");
    const bool reverse=second<first;
    const V3& a=reverse ? second : first;
    const V3& b=reverse ? first : second;
    const V3 ab=sub(b,a);
    const double denom=dot3_fresh(ab,ab);
    if(!std::isfinite(denom)) throw std::invalid_argument("nonfinite segment projection denominator");
    double t=0.; V3 q=a;
    if(denom>0.) {
        const double numerator=dot3_fresh(sub(x,a),ab);
        if(!std::isfinite(numerator)) throw std::invalid_argument("nonfinite segment projection numerator");
        t=pyfloat::npclip(numerator/denom,0.,1.);
        q=t==0. ? a : t==1. ? b : V3{a[0]+t*ab[0],a[1]+t*ab[1],a[2]+t*ab[2]};
    }
    const double wa=1.-t,wb=t;
    return {q,reverse ? wb : wa,reverse ? wa : wb};
}

// Only exact positive-weight support may change representation. A local FD
// solution with a positive third weight is never snapped back onto an edge.
inline bool canonical_boundary_projection(const std::vector<V3>& points,const V3& x,
        V3& point,std::vector<double>& weights) {
    std::vector<size_t> active;
    for(size_t i=0;i<weights.size();++i) if(weights[i]>0.) active.push_back(i);
    if(active.size()==1) {
        point=points[active[0]];
        weights.assign(weights.size(),0.); weights[active[0]]=1.; return true;
    }
    if(active.size()!=2 || !((active[0]+1)%weights.size()==active[1] ||
                             (active[1]+1)%weights.size()==active[0])) return false;
    const auto i=active[0],j=active[1];
    const auto result=canonical_segment_projection(points[i],points[j],x);
    point=result.point; weights.assign(weights.size(),0.);
    weights[i]=result.first; weights[j]=result.second; return true;
}

// _contact_closest_on_edges_3d on a polygon of m vertices
inline void closest_on_edges(const std::vector<V3>& P, const V3& x, V3& q_best, std::vector<double>& w) {
    if (P.empty()) throw std::invalid_argument("closest_on_edges: no points");   // P[0] and % 0 otherwise
    int m = int(P.size());
    double best_d2 = INF;
    int best_i = 0;
    double best_first = 1.0,best_second = 0.0;
    q_best = P[0];
    for (int i = 0; i < m; i++) {
        int j = (i + 1) % m;
        const auto projection=canonical_segment_projection(P[i],P[j],x);
        const V3& q=projection.point;
        V3 qx = add(scl(projection.first,sub(P[i],x)),scl(projection.second,sub(P[j],x)));
        double d2 = dot3_fresh(qx, qx);
        if (d2 < best_d2) { best_d2 = d2; best_i = i;
            best_first=projection.first; best_second=projection.second; q_best = q; }
    }
    w.assign(m, 0.0);
    w[best_i] = best_first;
    w[(best_i + 1) % m] = best_second;
}

// ------------------------------------------------- global certificate ---
struct Box { double xa, xb, ea, eb; };
struct CertResult { bool ok; double U, xi, eta; std::int64_t n_boxes; };
struct FeasibleValue { double lo,hi; bool valid; };
inline FeasibleValue quad_feasible_value(const P4& P,const V3& x,double u,double v,double value);


// _cp_certify_global
inline CertResult certify_global(const P4& P, const V3& x, double U, double xi_u, double eta_u,
                                 double rtol, double atol, std::int64_t max_boxes, int max_levels,
                                 const std::vector<Box>* boxes0) {
    std::vector<Box> boxes = boxes0 ? *boxes0 : std::vector<Box>{{-1.0, 1.0, -1.0, 1.0}};
    if(boxes.empty()) return {false,U,xi_u,eta_u,0};
    for(const auto& B:boxes) if(!std::isfinite(B.xa)||!std::isfinite(B.xb)||!std::isfinite(B.ea)||!std::isfinite(B.eb)||
        B.xa < -1.||B.xb > 1.||B.ea < -1.||B.eb > 1.||B.xa>B.xb||B.ea>B.eb)
        return {false,U,xi_u,eta_u,0};
    std::int64_t n_boxes = 0;
    const P4 Pt = {sub(P[0], x), sub(P[1], x), sub(P[2], x), sub(P[3], x)};   // the query point is the origin
    const double Rp = patch_scale(Pt);
    auto map = [&Pt](double xi_, double eta_) { Shape s = shape(xi_, eta_); return matvec(s.N, Pt); };
    auto enclosure=quad_feasible_value(P,x,xi_u,eta_u,U);
    if(!enclosure.valid || !std::isfinite(rtol) || !std::isfinite(atol) || rtol<0. || atol<0.)
        return {false,U,xi_u,eta_u,0};
    double discarded_lower=INF;
    std::vector<double> lower;
    for (int level = 0; level < max_levels; level++) {
        if (boxes.empty()) return {true, U, xi_u, eta_u, n_boxes};
        n_boxes += std::int64_t(boxes.size());
        if (n_boxes > max_boxes) return {false, U, xi_u, eta_u, n_boxes};
        size_t nb = boxes.size();
        lower.assign(nb, 0.0);
        double upper_min = 0.0;
        size_t k = 0;
        for (size_t b = 0; b < nb; b++) {
            const Box& B = boxes[b];
            double xc = 0.5 * (B.xa + B.xb), ec = 0.5 * (B.ea + B.eb);
            P4 Q4 = {map(B.xa, B.ea), map(B.xb, B.ea), map(B.xb, B.eb), map(B.xa, B.eb)};
            double lo, cm;
            bernstein_min_t(Q4, Rp, lo, cm);
            V3 rc = map(xc, ec);
            double d2c = dot3_red(rc, rc);
            if(!std::isfinite(lo)) return {false,U,xi_u,eta_u,n_boxes};
            lower[b] = lo;
            const double upper = pyfloat::npmin(cm, d2c);
            // np_argmin chooses the first NaN, otherwise the first strict
            // minimum (including signed-zero and infinity ties).
            if (b == 0 || (!std::isnan(upper_min) && (std::isnan(upper) || upper < upper_min))) {
                upper_min = upper;
                k = b;
            }
        }
        if (upper_min < U * (1.0 - 1e-15)) {
            const Box& B = boxes[k];
            double xc = 0.5 * (B.xa + B.xb), ec = 0.5 * (B.ea + B.eb);
            const double cx[5] = {xc, B.xa, B.xb, B.xb, B.xa};
            const double ce[5] = {ec, B.ea, B.ea, B.eb, B.eb};
            for (int c = 0; c < 5; c++) {
                V3 rr = map(cx[c], ce[c]);
                double d2k = dot3_fresh(rr, rr);
                if (d2k < U * (1.0 - 1e-15)) {
                    const auto candidate=quad_feasible_value(P,x,cx[c],ce[c],d2k);
                    if(candidate.valid) { U=d2k; xi_u=cx[c]; eta_u=ce[c]; enclosure=candidate; }
                }
            }
        }
        // The returned RN value and an original-input feasible upper are
        // distinct. Every discarded box must satisfy the retained tier for both.
        const double relative=std::max(0.,std::nextafter(rtol*std::max(0.,std::min(U,enclosure.lo)),-INF));
        const double tol=std::max(0.,std::nextafter(relative+atol,-INF));
        const double value_error=std::max(std::nextafter(enclosure.hi-U,INF),std::nextafter(U-enclosure.lo,INF));
        if(!(value_error<=tol)) return {false,U,xi_u,eta_u,n_boxes};
        const double threshold=std::nextafter(std::max(U,enclosure.hi)-tol,INF);
        if(threshold>discarded_lower) return {false,U,xi_u,eta_u,n_boxes};
        size_t kept = 0;
        for (size_t b = 0; b < nb; b++) {
            bool alive = lower[b] < threshold;          // the monotone-safe discard rule alone
            if (alive) boxes[kept++] = boxes[b];
            else discarded_lower=std::min(discarded_lower,lower[b]);
        }
        if (kept == 0) return {true, U, xi_u, eta_u, n_boxes};
        boxes.resize(4 * kept);
        // Parents occupy the first kept rows. Fill later groups first and
        // copy each parent before group 0 overwrites its original row.
        for (int grp = 3; grp >= 0; grp--)
            for (size_t b = kept; b-- > 0;) {
                const Box B = boxes[b];
                double xm = 0.5 * (B.xa + B.xb), em = 0.5 * (B.ea + B.eb);
                switch (grp) {
                    case 0: boxes[b] = {B.xa, xm, B.ea, em}; break;
                    case 1: boxes[kept + b] = {xm, B.xb, B.ea, em}; break;
                    case 2: boxes[2 * kept + b] = {B.xa, xm, em, B.eb}; break;
                    default: boxes[3 * kept + b] = {xm, B.xb, em, B.eb}; break;
                }
            }
    }
    return {false, U, xi_u, eta_u, n_boxes};
}

// ------------------------------------------------------- robust solve ---
struct RobustResult { double xi, eta, d2; bool verified; };

// The caller supplies a whole-patch strict-convexity proof and retains the
// original distance certificate. Improve stationarity even when d2 has rounded
// to a constant; never move boundary support or select another root.
inline void quad_stationarity_polish(const P4& Pt,const P4& Pa,double& u,double& v) noexcept {
    if(!std::isfinite(u)||!std::isfinite(v)||!(std::abs(u)<1.)||!(std::abs(v)<1.))return;
    const auto center=abcd(Pt),c=abcd(Pa);
    const auto dot=[](const V3& a,const V3& b) { return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2]; };
    struct State { V3 r,j1,j2;double g1,g2; };
    const auto state=[&](double a,double b) {
        State s;
        for(int j=0;j<3;++j) {
            s.r[j]=((center.A[j]+c.B[j]*a)+c.C[j]*b)+(c.D[j]*a)*b;
            s.j1[j]=c.B[j]+c.D[j]*b;s.j2[j]=c.C[j]+c.D[j]*a;
        }
        s.g1=dot(s.j1,s.r);s.g2=dot(s.j2,s.r);
        return s;
    };
    for(int step=0;step<4;++step) {
        const auto s=state(u,v);
        const double h11=dot(s.j1,s.j1),h22=dot(s.j2,s.j2);
        const double h12=dot(s.j1,s.j2)+dot(s.r,c.D);
        const double det=h11*h22-h12*h12;
        if(!std::isfinite(det)||!std::isfinite(s.g1)||!std::isfinite(s.g2)||!(h11>0.)||!(h22>0.)||!(det>0.))break;
        const double un=u-(h22*s.g1-h12*s.g2)/det,vn=v-(h11*s.g2-h12*s.g1)/det;
        if(!std::isfinite(un)||!std::isfinite(vn)||!(std::abs(un)<1.)||!(std::abs(vn)<1.)||(un==u&&vn==v))break;
        const auto sn=state(un,vn);
        if(!std::isfinite(sn.g1)||!std::isfinite(sn.g2))break;
        if(!(std::max(std::abs(sn.g1),std::abs(sn.g2))<std::max(std::abs(s.g1),std::abs(s.g2))))break;
        u=un;v=vn;
    }
}

struct Robust {
    const P4& P;
    const V3& x;
    P4 Pt,Pa;
    int max_it;
    V3 c_mix;
    Robust(const P4& P_, const V3& x_, int max_it_) : P(P_), x(x_), Pt(relative_quad(P_,x_)), Pa(relative_quad(P_,P_[0])), max_it(max_it_) {
        for (int d = 0; d < 3; d++) c_mix[d] = 0.25 * (((Pa[0][d] - Pa[1][d]) + Pa[2][d]) - Pa[3][d]);
    }
    struct Grad { V3 J1, J2; double b1, b2, g1, g2, d2, scale; };
    Grad grad(double xi_, double eta_) const {
        Shape s = shape(xi_, eta_);
        V3 r_ = matvec(s.N, Pt);
        Grad g;
        g.J1 = matvec(s.dxi, Pa);
        g.J2 = matvec(s.deta, Pa);
        g.b1 = dot3_fresh(g.J1, r_);
        g.b2 = dot3_fresh(g.J2, r_);
        g.g1 = 2.0 * g.b1;
        g.g2 = 2.0 * g.b2;
        if ((xi_ >= 1.0 && g.g1 < 0.0) || (xi_ <= -1.0 && g.g1 > 0.0)) g.g1 = 0.0;
        if ((eta_ >= 1.0 && g.g2 < 0.0) || (eta_ <= -1.0 && g.g2 > 0.0)) g.g2 = 0.0;
        g.d2 = dot3_fresh(r_, r_);
        double Jn = pyfloat::pymax(norm3_fresh(g.J1), norm3_fresh(g.J2));
        g.scale = (2.0 * Jn) * pyfloat::pymax(std::sqrt(pyfloat::pymax(g.d2, 0.0)), Jn);
        return g;
    }
    static void fixed(double xi_, double eta_, double b1_, double b2_, bool& fx, bool& fe) {
        fx = (xi_ >= 1.0 && b1_ < 0.0) || (xi_ <= -1.0 && b1_ > 0.0);
        fe = (eta_ >= 1.0 && b2_ < 0.0) || (eta_ <= -1.0 && b2_ > 0.0);
    }
    double d2_at(double xi_, double eta_) const {
        Shape s = shape(xi_, eta_);
        V3 rr = matvec(s.N, Pt);
        return dot3_fresh(rr, rr);
    }
    bool escape(double& xi_, double& eta_, double& best_, const V2& v_) const {
        const double sgns[2] = {1.0, -1.0};
        for (int si = 0; si < 2; si++) {
            double sgn = sgns[si];
            double step = 0.25;
            for (int h = 0; h < 20; h++) {
                double xin = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, xi_ + (sgn * step) * v_[0]));
                double etan = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, eta_ + (sgn * step) * v_[1]));
                double d2n = d2_at(xin, etan);
                if (d2n < best_) { xi_ = xin; eta_ = etan; best_ = d2n; return true; }
                step *= 0.5;
            }
        }
        return false;
    }
    void lm(double& xi, double& eta, double& best) const {
        double mu = 0.0;
        for (int it = 0; it < max_it; it++) {
            Grad g = grad(xi, eta);
            best = g.d2;
            bool fx, fe;
            fixed(xi, eta, g.b1, g.b2, fx, fe);
            if (pyfloat::hypot2(g.g1, g.g2) <= 1e-9 * g.scale || (fx && fe)) {
                Hess h = free_hessian_min(P, x, xi, eta, fx, fe);
                if (h.lam >= -1e-10 * h.tr) break;
                if (!escape(xi, eta, best, h.v)) break;
                continue;
            }
            double a11 = dot3_fresh(g.J1, g.J1), a22 = dot3_fresh(g.J2, g.J2);
            Shape s = shape(xi, eta);
            double a12 = dot3_fresh(g.J1, g.J2) + dot3_fresh(matvec(s.N, Pt), c_mix);
            bool accepted = false;
            for (int t = 0; t < 40; t++) {
                double dxi, deta;
                if (fx) { dxi = 0.0; deta = g.b2 / ((a22 + mu * a22) + 1e-300); }
                else if (fe) { dxi = g.b1 / ((a11 + mu * a11) + 1e-300); deta = 0.0; }
                else {
                    double m11 = a11 * (1.0 + mu), m22 = a22 * (1.0 + mu);
                    double det = m11 * m22 - a12 * a12;
                    if (!std::isfinite(det) || det <= 0.0) { mu = pyfloat::pymax(10.0 * mu, 1e-3); continue; }
                    dxi = (m22 * g.b1 - a12 * g.b2) / det;
                    deta = ((-a12) * g.b1 + m11 * g.b2) / det;
                }
                double xin = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, xi - dxi));
                double etan = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, eta - deta));
                double d2n = d2_at(xin, etan);
                if (d2n < best) {
                    xi = xin; eta = etan; best = d2n; accepted = true;
                    mu = (mu > 1e-12) ? mu / 10.0 : 0.0;
                    break;
                }
                mu = pyfloat::pymax(10.0 * mu, 1e-3);
            }
            if (!accepted) {
                Hess h = free_hessian_min(P, x, xi, eta, fx, fe);
                if (h.lam >= -1e-10 * h.tr) break;
                if (!escape(xi, eta, best, h.v)) break;
            }
        }
    }
};

// Constant-work triangle distance certificate (geometry.py _tri_i* / _triangle_closest_certified).
struct TriInterval { double lo,hi; };
inline bool tri_zero(TriInterval a) { return a.lo==0. && a.hi==0.; }
inline TriInterval tri_iadd(TriInterval a,TriInterval b) {
    if(tri_zero(a)) return b;
    if(tri_zero(b)) return a;
    return {std::nextafter(a.lo+b.lo,-INF),std::nextafter(a.hi+b.hi,INF)};
}
inline TriInterval tri_isub(TriInterval a,TriInterval b) {
    if(tri_zero(b)) return a;
    if(tri_zero(a)) return {-b.hi,-b.lo};
    return {std::nextafter(a.lo-b.hi,-INF),std::nextafter(a.hi-b.lo,INF)};
}
inline TriInterval tri_imul(TriInterval a,TriInterval b) {
    if(tri_zero(a)||tri_zero(b)) return {0.,0.};
    const std::array<double,4> p{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    return {std::nextafter(*std::min_element(p.begin(),p.end()),-INF),
            std::nextafter(*std::max_element(p.begin(),p.end()),INF)};
}
inline TriInterval tri_idiv(TriInterval a,TriInterval b) {
    if(b.lo<=0.) throw std::invalid_argument("triangle interval divisor must be positive");
    if(tri_zero(a)) return {0.,0.};
    const std::array<double,4> p{a.lo/b.lo,a.lo/b.hi,a.hi/b.lo,a.hi/b.hi};
    return {std::nextafter(*std::min_element(p.begin(),p.end()),-INF),
            std::nextafter(*std::max_element(p.begin(),p.end()),INF)};
}
inline TriInterval tri_isquare(TriInterval a) {
    if(tri_zero(a)) return {0.,0.};
    const double low=a.lo<=0. && a.hi>=0. ? 0. : std::min(a.lo*a.lo,a.hi*a.hi);
    return {std::max(0.,std::nextafter(low,-INF)),std::nextafter(std::max(a.lo*a.lo,a.hi*a.hi),INF)};
}
inline TriInterval tri_inorm2(const std::array<TriInterval,3>& v) {
    auto r=tri_iadd(tri_iadd(tri_isquare(v[0]),tri_isquare(v[1])),tri_isquare(v[2]));
    r.lo=std::max(r.lo,0.); return r;
}
// quad_closest_robust
// Outward convex-support certificate for a finished robust interior iterate.
// The ordinary convex gate and unsuccessful subdivision fallback are unchanged.
namespace quad_support {
static constexpr double T[3][3]={{1.,-1.,1.},{1.,0.,-1.},{1.,1.,1.}};
// Opportunity screen only: every survivor still needs the outward proof.
inline bool opportunity(const P4& P,const V3& x) {
    V3 A,B,C,D;
    for(int j=0;j<3;++j) {
        const double z0=P[0][j]-x[j],z1=P[1][j]-x[j],z2=P[2][j]-x[j],z3=P[3][j]-x[j];
        A[j]=.25*(((z0+z1)+z2)+z3);
        B[j]=.25*(((-z0+z1)+z2)-z3);
        C[j]=.25*(((-z0-z1)+z2)+z3);
        D[j]=.25*(((z0-z1)+z2)-z3);
    }
    const auto dot=[](const V3& a,const V3& b) { return ((0.+a[0]*b[0])+a[1]*b[1])+a[2]*b[2]; };
    const double a=dot(B,B),b=dot(C,C),d=dot(D,D),p=dot(B,D),q=dot(C,D),g=dot(B,C)+dot(A,D);
    const double c[3][3]={{a*b-g*g,2.*b*p-4.*g*q,b*d-4.*q*q},
                        {2.*a*q-4.*g*p,-4.*(p*q+g*d),-6.*q*d},
                        {a*d-4.*p*p,-6.*p*d,-3.*d*d}};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        double z=0.;
        for(int k=0;k<3;++k) for(int l=0;l<3;++l) z+=T[i][k]*c[k][l]*T[j][l];
        if(!std::isfinite(z)||!(z>0.)) return false;
    }
    return true;
}
struct Interval : TriInterval {
    Interval(double p=0.) : TriInterval{p,p} {}
    Interval(double a,double b) : TriInterval{a,b} {}
    Interval(TriInterval a) : TriInterval(a) {}
};
inline bool valid(Interval a) { return std::isfinite(a.lo)&&std::isfinite(a.hi)&&a.lo<=a.hi; }
inline Interval bad() { return {NAN,NAN}; }
inline Interval operator+(Interval a,Interval b) {
    return valid(a)&&valid(b) ? Interval(tri_iadd(a,b)) : bad();
}
inline Interval operator-(Interval a) { return {-a.hi,-a.lo}; }
inline Interval operator-(Interval a,Interval b) {
    return valid(a)&&valid(b) ? Interval(tri_isub(a,b)) : bad();
}
inline Interval operator*(Interval a,Interval b) {
    return valid(a)&&valid(b) ? Interval(tri_imul(a,b)) : bad();
}
inline Interval square(Interval a) { return valid(a) ? Interval(tri_isquare(a)) : bad(); }
using Vector=std::array<Interval,3>;
inline Interval dot(const Vector& a,const Vector& b) {
    Interval r;
    for(int j=0;j<3;++j) r=r+a[j]*b[j];
    return r;
}
inline Interval norm2(const Vector& a) {
    Interval r;
    for(auto z:a) r=r+square(z);
    return r;
}
inline bool supported_arithmetic() {
#if defined(__SSE__)
    if(std::fegetround()!=FE_TONEAREST) return false;
    return (_mm_getcsr()&((1u<<15)|(1u<<6)|(3u<<13)))==0; // Nearest, no FTZ/DAZ.
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    // FPCR controls both scalar and vector arithmetic. Require round-to-nearest
    // and gradual underflow, including on CPUs with alternate handling (AH/FIZ).
    std::uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    constexpr unsigned nonstandard=(3u<<22)|(1u<<24)|(1u<<1)|1u; // RMode, FZ, AH, FIZ.
    return (fpcr&nonstandard)==0;
#else
    return false;
#endif
}
// A sufficient whole-box Sylvester proof, including boundary minima. This
// slow path is only reached for a positive but inconclusive scalar screen.
inline bool convexity(const P4& P,const V3& x) {
    if(!supported_arithmetic()||!finite3(x)) return false;
    for(const auto& p:P) if(!finite3(p)) return false;
    Vector A,B,C,D;
    for(int j=0;j<3;++j) {
        Interval z[4];
        for(int k=0;k<4;++k) z[k]=Interval(P[k][j])-Interval(x[j]);
        A[j]=Interval(.25)*(((z[0]+z[1])+z[2])+z[3]);
        B[j]=Interval(.25)*(((-z[0]+z[1])+z[2])-z[3]);
        C[j]=Interval(.25)*(((-z[0]-z[1])+z[2])+z[3]);
        D[j]=Interval(.25)*(((z[0]-z[1])+z[2])-z[3]);
    }
    Interval a=norm2(B),b=norm2(C),d=norm2(D);
    const Interval p=dot(B,D),q=dot(C,D),f=dot(B,C)+dot(A,D);
    for(const auto z:{a,b,d,p,q,f}) if(!valid(z)) return false;
    // Squared norms are nonnegative even when an outward sum crosses zero.
    a.lo=std::max(0.,a.lo);b.lo=std::max(0.,b.lo);d.lo=std::max(0.,d.lo);
    const auto diagonal=[](Interval aa,Interval pp,Interval dd) {
        const double magnitude=std::max(std::abs(pp.lo),std::abs(pp.hi));
        Interval result;
        if(dd.lo>0. && magnitude<=dd.lo) {
            // P*(P/d) avoids needless P^2 overflow/underflow.
            result=Interval(aa.lo)-Interval(magnitude)*
                Interval(tri_idiv({magnitude,magnitude},{dd.lo,dd.lo}));
        } else result=(Interval(aa.lo)-Interval(2.)*Interval(magnitude))+Interval(dd.lo);
        return valid(result) ? result.lo : -INF;
    };
    const double m1=diagonal(a,p,d),m2=diagonal(b,q,d);
    if(!(m1>0.)||!(m2>0.)) return false;
    double mixed=0.;
    for(double u:{-1.,1.}) for(double v:{-1.,1.}) {
        const Interval value=((f+Interval(2.*u)*p)+Interval(2.*v)*q)+Interval(2.*u*v)*d;
        if(!valid(value)) return false;
        mixed=std::max({mixed,std::abs(value.lo),std::abs(value.hi)});
    }
    const Interval product=Interval(m1)*Interval(m2),squared=square(Interval(mixed));
    return valid(product)&&valid(squared)&&product.lo>squared.hi;
}
inline Interval support(Interval g,double t) {
    if(!valid(g)) return bad();
    const Interval positive=Interval(std::max(0.,g.hi))*(Interval(t)+Interval(1.));
    const Interval negative=Interval(std::max(0.,-g.lo))*(Interval(1.)-Interval(t));
    if(!valid(positive)||!valid(negative)) return bad();
    return {0.,std::max(positive.hi,negative.hi)};
}
inline bool certified(const P4& P,const V3& x,double u,double v,double reported,double raw_atol) {
    if(!supported_arithmetic()||!finite3(x)||!std::isfinite(u)||!std::isfinite(v)
       ||!(std::fabs(u)<1.)||!(std::fabs(v)<1.)||!std::isfinite(reported)||reported<0.
       ||!std::isfinite(raw_atol)||raw_atol<0.) return false;
    for(auto p:P) if(!finite3(p)) return false;
    const Shape shape_at_point=shape(u,v);
    for(double weight:shape_at_point.N) if(!(weight>0.)) return false;
    if(red4(shape_at_point.N[0],shape_at_point.N[1],shape_at_point.N[2],shape_at_point.N[3])!=1.) return false;
    if(!opportunity(P,x)) return false;
    if(!projected_kkt(P,x,u,v)) return false;
    // Every subtraction is enclosed from original binary corners/query.
    Vector A,B,C,D;
    for(int j=0;j<3;++j) {
        Interval z[4];
        for(int k=0;k<4;++k) z[k]=Interval(P[k][j])-Interval(x[j]);
        A[j]=Interval(.25)*(((z[0]+z[1])+z[2])+z[3]);
        B[j]=Interval(.25)*(((-z[0]+z[1])+z[2])-z[3]);
        C[j]=Interval(.25)*(((-z[0]-z[1])+z[2])+z[3]);
        D[j]=Interval(.25)*(((z[0]-z[1])+z[2])-z[3]);
    }
    const Interval a=norm2(B),b=norm2(C),d=norm2(D),p=dot(B,D),q=dot(C,D),g=dot(B,C)+dot(A,D);
    Interval c[3][3];
    c[0][0]=a*b-square(g); c[1][0]=Interval(2.)*a*q-Interval(4.)*g*p; c[0][1]=Interval(2.)*b*p-Interval(4.)*g*q;
    c[2][0]=a*d-Interval(4.)*square(p); c[0][2]=b*d-Interval(4.)*square(q);
    c[1][1]=-Interval(4.)*(p*q+g*d); c[2][1]=-Interval(6.)*p*d; c[1][2]=-Interval(6.)*q*d; c[2][2]=-Interval(3.)*square(d);
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        Interval z;
        for(int k=0;k<3;++k) for(int l=0;l<3;++l) z=z+Interval(T[i][k])*c[k][l]*Interval(T[j][l]);
        if(!valid(z)||!(z.lo>0.)) return false;
    }
    // Positive det of this Gram-diagonal Hessian proves strict convexity.
    // F(z)-grad(F)(z).z-|grad_u(F)(z)|-|grad_v(F)(z)| bounds its minimum.
    Vector r,J1,J2;
    for(int j=0;j<3;++j) {
        r[j]=((A[j]+B[j]*Interval(u))+C[j]*Interval(v))+(D[j]*Interval(u))*Interval(v);
        J1[j]=B[j]+D[j]*Interval(v); J2[j]=C[j]+D[j]*Interval(u);
    }
    const Interval f=norm2(r),gu=Interval(2.)*dot(J1,r),gv=Interval(2.)*dot(J2,r);
    if(!valid(f)||!valid(gu)||!valid(gv)) return false;
    const Interval gap=support(gu,u)+support(gv,v);
    const Interval j2(std::max(a.lo,b.lo),std::max(a.hi,b.hi));
    const Interval floor=square(Interval(CP_CERT_FLOOR_REL))*j2;
    if(!valid(gap)||!valid(floor)) return false;
    const Interval tolerance=Interval(CP_CERT_RTOL)*Interval(std::min(f.lo,reported))+Interval(std::min(floor.lo,raw_atol));
    if(!valid(tolerance)||tolerance.lo<0.) return false;
    const double lower=std::nextafter(f.lo-gap.hi,-INF);
    const double error=std::max({std::nextafter(f.hi-lower,INF),std::nextafter(reported-lower,INF),std::nextafter(f.hi-reported,INF)});
    return std::isfinite(error)&&error>=0.&&error<=tolerance.lo;
}
} // namespace quad_support

// Enclose the ORIGINAL binary-input Q1 objective, not a rounded world point.
// Normal-range mapping bound: delta <=5 eps R+16 eta per component;
// norm error <=8 eps S²+30 eps R S+75 eps² R² plus gradual-underflow terms.
// Coefficient margins in this RN schedule enclose those terms.
inline FeasibleValue quad_feasible_value(const P4& P,const V3& x,double u,double v,double value) {
    using namespace quad_support;
    if(!supported_arithmetic()||!std::isfinite(u)||!std::isfinite(v)||std::fabs(u)>1.||std::fabs(v)>1.||
       !std::isfinite(value)||value<0.) return {0.,0.,false};
    if(!finite3(x)) return {0.,0.,false};
    for(const auto& point:P) if(!finite3(point)) return {0.,0.,false};
    const auto Pt=relative_quad(P,x); const auto r=matvec(shape(u,v).N,Pt);
    const double R=patch_scale(Pt),S=std::max({std::fabs(r[0]),std::fabs(r[1]),std::fabs(r[2])});
    if(std::isfinite(R)&&std::isfinite(S)&&R>=0x1p-450&&R<=0x1p450&&S<=2.*R) {
        const double eps=std::numeric_limits<double>::epsilon();
        const double error=eps*(((16.*S)*S+(64.*R)*S)+((128.*eps)*R)*R);
        const double computed=dot3_fresh(r,r);
        const double lo=std::max(0.,std::nextafter(computed-error,-INF)),hi=std::nextafter(computed+error,INF);
        if(std::isfinite(error)&&std::isfinite(hi)&&error>0.) return {lo,hi,true};
    }
    const Interval one(1.),quarter(.25),iu(u),iv(v);
    const std::array<Interval,4> w{quarter*(one-iu)*(one-iv),quarter*(one+iu)*(one-iv),
        quarter*(one+iu)*(one+iv),quarter*(one-iu)*(one+iv)};
    Vector residual{};
    for(int j=0;j<3;++j) for(int i=0;i<4;++i) residual[j]=residual[j]+w[i]*(Interval(P[i][j])-Interval(x[j]));
    const auto bound=norm2(residual);
    return {std::max(0.,bound.lo),bound.hi,valid(bound)};
}
// For Q1 weights N_i >= 0 with sum N_i = 1 and ANY represented vector z,
// |sum N_i(P_i-x)|^2 >= min_i 2 z.(P_i-x) - |z|^2.  Enclose ORIGINAL
// input subtraction before products: a rounded relative patch is not a
// lower-bound authority.  Unsupported/nonfinite arithmetic keeps fallback.
inline bool hull_support_lower(const P4& P,const V3& x,const V3& z,double& lower) {
    using namespace quad_support;
    if(!supported_arithmetic()||!finite3(x)||!finite3(z))return false;
    for(const auto& p:P)if(!finite3(p))return false;
    Vector Z{Interval(z[0]),Interval(z[1]),Interval(z[2])};
    const auto norm=norm2(Z);
    if(!valid(norm))return false;
    double minimum=INF;
    for(const auto& p:P) {
        Vector A;
        for(int j=0;j<3;++j) {
            A[j]=Interval(p[j])-Interval(x[j]);
            if(!valid(A[j]))return false;
        }
        const auto value=dot(Z,A);
        if(!valid(value))return false;
        minimum=std::min(minimum,value.lo);
    }
    const auto raw=Interval(2.)*Interval(minimum)-Interval(norm.hi);
    if(!valid(raw))return false;
    lower=std::max(0.,raw.lo);
    return std::isfinite(lower);
}
inline bool hull_value_certified(const P4& P,const V3& x,double u,double v,
        double U,double rtol,double atol) {
    if(!std::isfinite(u)||!std::isfinite(v)||std::abs(u)>1.||std::abs(v)>1.
       ||!std::isfinite(U)||U<0.||!std::isfinite(rtol)||rtol<0.
       ||!std::isfinite(atol)||atol<0.)return false;
    // z need not be feasible.  Only the original-input Q1 enclosure below
    // may certify U; retain the global certificate's exact tier/grouping.
    const auto z=matvec(shape(u,v).N,relative_quad(P,x));
    double lower;
    if(!hull_support_lower(P,x,z,lower))return false;
    const auto enclosure=quad_feasible_value(P,x,u,v,U);
    if(!enclosure.valid)return false;
    const double relative=std::max(0.,std::nextafter(rtol*std::max(0.,std::min(U,enclosure.lo)),-INF));
    const double tolerance=std::max(0.,std::nextafter(relative+atol,-INF));
    const double error=std::max(std::nextafter(enclosure.hi-U,INF),std::nextafter(U-enclosure.lo,INF));
    const double threshold=std::nextafter(std::max(U,enclosure.hi)-tolerance,INF);
    return std::isfinite(relative)&&std::isfinite(tolerance)&&std::isfinite(error)
        &&std::isfinite(threshold)&&error<=tolerance&&lower>=threshold;
}
inline bool hull_boundary_certified(const P4& P,const V3& x,double u,double v,
        double U,double rtol,double atol) {
    return (std::abs(u)==1.||std::abs(v)==1.) && hull_value_certified(P,x,u,v,U,rtol,atol);
}
// Proof only: failed finite-iterate authority retains the existing reroute.
inline bool distance_tier_certified(const P4& P,const V3& x,double u,double v,double U,double atol) {
    return quad_support::certified(P,x,u,v,U,atol) || hull_value_certified(P,x,u,v,U,CP_CERT_RTOL,atol);
}
inline RobustResult quad_closest_robust(const P4& P, const V3& x, CpStats& st, int grid = 17, int max_it = 80,
                                        bool certify = true, std::optional<std::int64_t> cert_max_boxes = std::nullopt,
                                        std::optional<V2> start = std::nullopt,
                                        std::optional<bool> convex_proven = std::nullopt) {
    // The sample grid needs at least two entries in each direction and
    // a bounded allocation; invalid sizes refuse before any sample access.
    if (grid < 2 || grid > 4096) throw std::invalid_argument("grid must be in [2, 4096]");
    Robust R(P, x, max_it);
    // Newton's determinant and the curvature discriminant scale as length^4.
    // Change units only for refinement and only if all inputs round-trip.
    // The global certificate and final gradient always use R in input units.
    P4 scaled_points;
    V3 scaled_query;
    std::optional<Robust> scaled;
    const double radius = patch_scale(R.Pt);
    if ((0. < radius && radius < 0x1p-200) || (radius > 0x1p200 && std::isfinite(radius))) {
        int exponent;
        std::frexp(radius,&exponent);
        bool exact = true;
        const auto rescale = [&](double value) {
            const double result = std::ldexp(value,-exponent);
            if (!std::isfinite(result) || std::ldexp(result,exponent) != value) exact = false;
            return result;
        };
        for (int d=0; d<3; ++d) {
            scaled_query[d] = rescale(x[d]);
            for (int i=0; i<4; ++i) scaled_points[i][d] = rescale(P[i][d]);
        }
        if (exact) scaled.emplace(scaled_points,scaled_query,max_it);
    }
    const Robust& solver = scaled ? *scaled : R;
    const bool strict_convex=convex_proven ? *convex_proven : convex_on_patch(P,x);
    const auto refine=[&](double& u,double& v,double& value) {
        solver.lm(u,v,value);
        if(strict_convex) quad_stationarity_polish(solver.Pt,solver.Pa,u,v);
        if(scaled || strict_convex) value=R.d2_at(u,v);
    };
    double xi, eta, best;
    std::vector<Box> cells;
    std::vector<double> seed_grid;
    bool have_cells = false;
    if (start) {
        double xi0 = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, (*start)[0]));
        double eta0 = pyfloat::pymin(1.0, pyfloat::pymax(-1.0, (*start)[1]));
        xi = xi0; eta = eta0; best = R.d2_at(xi0, eta0);
        refine(xi,eta,best);
    } else {
        seed_grid = np_linspace_m1_1(grid);
        const auto& g = seed_grid;
        std::vector<double> D(size_t(grid) * grid);
        for (int i = 0; i < grid; i++)
            for (int j = 0; j < grid; j++) {
                Shape s = shape(g[i], g[j]);
                V3 r = matvec(s.N, R.Pt);
                D[size_t(i) * grid + j] = red3(r[0] * r[0], r[1] * r[1], r[2] * r[2]);
            }
        int k = np_argmin(D.data(), grid * grid);
        int ki = k / grid, kj = k % grid;
        xi = g[ki]; eta = g[kj]; best = D[k];
        refine(xi,eta,best);
    }
    V3 Bv, Cv;
    for (int d = 0; d < 3; d++) {
        Bv[d] = 0.25 * (((-R.Pa[0][d] + R.Pa[1][d]) + R.Pa[2][d]) - R.Pa[3][d]);
        Cv[d] = 0.25 * (((-R.Pa[0][d] - R.Pa[1][d]) + R.Pa[2][d]) + R.Pa[3][d]);
    }
    double Jn = pyfloat::pymax(norm3_fresh(Bv), norm3_fresh(Cv));
    bool ok = false;
    std::int64_t n_total = 0;
    std::int64_t mb = cert_max_boxes ? *cert_max_boxes : CP_CERT_MAX_BOXES;
    if (!certify) ok = true;
    else {
        for (int round = 0; round < 4; round++) {
            Robust::Grad g = R.grad(xi, eta);
            best = g.d2;
            // one certificate tier: rtol 1e-7, floor (1e-5 |J|)^2 (nonzero: it terminates the loop at U = 0)
            const double atol=pyfloat::sq(CP_CERT_FLOOR_REL * Jn);
            const bool support_ok=pyfloat::hypot2(g.g1,g.g2)<=1e-6*g.scale+1e-300
                &&(hull_boundary_certified(P,x,xi,eta,best,CP_CERT_RTOL,atol)
                   ||quad_support::certified(P,x,xi,eta,best,atol));
            CertResult c;
            if(support_ok)c={true,best,xi,eta,0};
            else {
                if(!start&&!have_cells) {
                    const auto& seed=seed_grid;
                    for(int i=0;i<grid-1;++i)for(int j=0;j<grid-1;++j)
                        cells.push_back({seed[i],seed[i+1],seed[j],seed[j+1]});
                    have_cells=true;
                }
                c=certify_global(P, x, best, xi, eta, CP_CERT_RTOL, atol, mb, 40, have_cells ? &cells : nullptr);
            }
            ok = c.ok;
            n_total += c.n_boxes;
            if (c.xi != xi || c.eta != eta) {
                xi = c.xi; eta = c.eta; best = c.U;
                refine(xi,eta,best);
                ok=false; // A changed/polished incumbent needs its own next certificate.
                continue;
            }
            break;
        }
    }
    if (n_total > st.cert_boxes_max) st.cert_boxes_max = n_total;
    if (!ok) st.cert_fail += 1;
    Robust::Grad g = R.grad(xi, eta);
    best = g.d2;
    bool verified = ok && std::isfinite(best) && (pyfloat::hypot2(g.g1, g.g2) <= 1e-6 * g.scale + 1e-300);
    return {xi, eta, best, verified};
}

// cp_convex_exterior_repair
inline void convex_exterior_repair(const P4& P, const V3& x, double xi_e, double eta_e, CpStats& st,
                                   double& xi, double& eta, bool& ok, int max_it = 80) {
    RobustResult r = quad_closest_robust(P, x, st, 17, max_it, true, std::nullopt, V2{xi_e, eta_e});
    ok = r.verified && projected_kkt(P, x, r.xi, r.eta);
    xi = r.xi; eta = r.eta;
}

// --------------------------------------------- Gauss-Newton evaluator ---
enum class Outcome { convex, certified, pruned, unverified, local, basin_switch };
inline const char* outcome_name(Outcome o) {
    switch (o) {
        case Outcome::convex: return "convex";
        case Outcome::certified: return "certified";
        case Outcome::pruned: return "pruned";
        case Outcome::unverified: return "unverified";
        case Outcome::local: return "local";
        default: return "basin_switch";
    }
}
struct QuadEval { double xi, eta; V3 xq, n; bool converged; Outcome outcome; };

inline V3 unit_or_z(const V3& n, const V3& t1, const V3& t2) {
    double nn = norm3_fresh(n);
    double sc = GUARD_EPS * std::sqrt(dot3_fresh(t1, t1) * dot3_fresh(t2, t2));   // (GUARDS) |J1||J2| scale
    return quad_normal_range_lost(nn,sc) ? quad_normal_recover(t1,t2) :
        (nn<=sc ? V3{0.,0.,1.} : divs(n,nn));
}
inline double fold_param(double v) { return (std::fabs(v) >= 1.0) ? 1.5 * std::copysign(1.0, v) : v; }

// bilinear_quad_eval_3d
inline QuadEval bilinear_quad_eval_3d(const P4& X, const V3& x, double xi0, double eta0, CpStats& st,
                                      int max_it = 10, std::optional<double> d2_hint = std::nullopt,
                                      bool local_only = false) {
    const auto Pt=relative_quad(X,x), Pa=relative_quad(X,X[0]);
    auto local_eval=[&](double u,double v,V3& r,V3& a,V3& b) {
        const auto z=shape(u,v); r=matvec(z.N,Pt); a=matvec(z.dxi,Pa); b=matvec(z.deta,Pa);
    };
    double xi = xi0, eta = eta0;
    bool converged = false, singular = false;
    double last_move2 = INF;
    V3 xq, dx_dxi, dx_deta;
    for (int it = 0; it < max_it; it++) {
        local_eval(xi, eta, xq, dx_dxi, dx_deta);
        V3 r = xq;
        double a11 = dot3_fresh(dx_dxi, dx_dxi);
        double a12 = dot3_fresh(dx_dxi, dx_deta);
        double a22 = dot3_fresh(dx_deta, dx_deta);
        double b1 = dot3_fresh(dx_dxi, r);
        double b2 = dot3_fresh(dx_deta, r);
        double detA = a11 * a22 - a12 * a12;
        if (!std::isfinite(detA) || detA <= GN_SINGULAR_REL * (a11 * a22)) { singular = true; break; }   // (GUARDS)
        double dxi = (a22 * b1 - a12 * b2) / detA;
        double deta = ((-a12) * b1 + a11 * b2) / detA;
        double xi_prev = xi, eta_prev = eta;
        xi -= dxi;
        eta -= deta;
        xi = pyfloat::npclip(xi, -1.5, 1.5);
        eta = pyfloat::npclip(eta, -1.5, 1.5);
        last_move2 = pyfloat::sq(xi - xi_prev) + pyfloat::sq(eta - eta_prev);
        if ((dxi * dxi + deta * deta) < 1e-20) { converged = true; break; }
        if (last_move2 < 1e-20) break;
    }
    local_eval(xi, eta, xq, dx_dxi, dx_deta);
    st.evals += 1;
    Outcome outcome = Outcome::convex;
    if (local_only) {
        st.local_probe += 1;
        if (!converged) {
            RobustResult r = quad_closest_robust(X, x, st, 17, 80, false, std::nullopt, V2{xi0, eta0}, false);
            xi = fold_param(r.xi);
            eta = fold_param(r.eta);
            converged = r.verified;
        }
        if (std::fabs(xi - xi0) > 0.5 || std::fabs(eta - eta0) > 0.5) { st.fd_basin_switch += 1; outcome = Outcome::basin_switch; }
        else outcome = Outcome::local;
        local_eval(xi, eta, xq, dx_dxi, dx_deta);
        V3 n = unit_or_z(cross(dx_dxi, dx_deta), dx_dxi, dx_deta);
        return {xi, eta, add(x,xq), n, converged, outcome};
    }
    bool convex = convex_on_patch(X, x);
    if (convex) {
        st.convex += 1;
        if (!converged && !singular && last_move2 < 1e-20) { st.stuck += 1; converged = true; }
        else if (!converged) {
            st.robust += 1;
            RobustResult r = quad_closest_robust(X, x, st, 17, 80, false, std::nullopt, std::nullopt, false);
            xi = fold_param(r.xi);
            eta = fold_param(r.eta);
            converged = r.verified;
        }
    } else {
        st.nonconvex += 1;
        V3 r0 = xq;
        double d2_gn = dot3_fresh(r0, r0);
        bool pruned = false;
        if (d2_hint && std::isfinite(*d2_hint) && d2_gn > *d2_hint) {
            double lo = patch_lower_bound(X, x);
            if (lo >= (*d2_hint) * (1.0 - CP_CERT_RTOL)) pruned = true;
        }
        if (pruned) { st.pruned += 1; outcome = Outcome::pruned; }
        else {
            st.robust += 1;
            RobustResult r = quad_closest_robust(X, x, st, 17, 80, true, std::nullopt, std::nullopt, false);
            if (r.d2 > 0.0 && d2_gn > r.d2) {
                double gain = (d2_gn - r.d2) / r.d2;
                if (gain > st.gain_max) st.gain_max = gain;
            }
            if (r.verified) { st.certified += 1; outcome = Outcome::certified; }
            else { st.unverified += 1; outcome = Outcome::unverified; }
            xi = fold_param(r.xi);
            eta = fold_param(r.eta);
            converged = r.verified;
        }
    }
    if(convex && converged) {
        quad_stationarity_polish(Pt,Pa,xi,eta);
        // Uniqueness alone does not bound a finite Newton iterate's error.
        double u=xi,v=eta; V3 residual;
        if(std::abs(xi)<=1. && std::abs(eta)<=1.) residual=matvec(shape(u,v).N,Pt);
        else {
            const std::vector<V3> points(X.begin(),X.end());
            V3 unused; std::vector<double> weights;
            closest_on_edges(points,x,unused,weights);
            const auto parameter=edge_param(weights.data());u=parameter[0];v=parameter[1];
            residual=material_residual(X,weights,x);
        }
        const double value=dot3_fresh(residual,residual);
        const auto coefficients=abcd(Pa);
        const double Jn=std::max(norm3_fresh(coefficients.B),norm3_fresh(coefficients.C));
        const double atol=pyfloat::sq(CP_CERT_FLOOR_REL*Jn);
        if(!distance_tier_certified(X,x,u,v,value,atol)) {
            ++st.robust;
            const auto result=quad_closest_robust(X,x,st,17,80,true,std::nullopt,std::nullopt,true);
            xi=fold_param(result.xi);eta=fold_param(result.eta);converged=result.verified;
            if(converged) { ++st.certified;outcome=Outcome::certified; }
        }
    }
    if (!converged && convex) { st.unverified += 1; outcome = Outcome::unverified; }
    local_eval(xi, eta, xq, dx_dxi, dx_deta);
    V3 n = unit_or_z(cross(dx_dxi, dx_deta), dx_dxi, dx_deta);
    return {xi, eta, add(x,xq), n, converged, outcome};
}

// ---------------------------------------------------- triangle helpers ---
inline void tangent_basis_from_normal(const V3& nvec, V3& t1, V3& t2) {
    double nn = norm3_fresh(nvec);
    V3 n = (!std::isfinite(nn) || nn < 1e-20) ? V3{0.0, 0.0, 1.0} : divs(nvec, nn);
    V3 a = {1.0, 0.0, 0.0};
    if (std::fabs(dot3_fresh(a, n)) > 0.9) a = {0.0, 1.0, 0.0};
    t1 = cross(n, a);
    double t1n = norm3_fresh(t1);
    if (t1n < 1e-20) { t1 = {0.0, 1.0, 0.0}; t1n = norm3_fresh(t1); }
    t1 = divs(t1, t1n);
    t2 = cross(n, t1);
    t2 = divs(t2, pyfloat::pymax(norm3_fresh(t2), 1e-20));
}

// p @ t for one row of (m,3) @ (3,): the gemv order measured for this build
inline double gemv_row(const V3& p, const V3& t) { return ((0.0 + p[0] * t[0]) + p[2] * t[2]) + p[1] * t[1]; }

inline std::vector<V2> project_uv(const std::vector<V3>& pts, const V3& origin, const V3& t1, const V3& t2) {
    std::vector<V2> uv(pts.size());
    for (size_t i = 0; i < pts.size(); i++) {
        V3 p = sub(pts[i], origin);
        uv[i] = {gemv_row(p, t1), gemv_row(p, t2)};
    }
    return uv;
}

inline double tri_dot(const V3& a,const V3& b) { return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2]; }
template<class Points,class Weights> inline V3 triangle_material_point(const Points& p,const Weights& w) {
    std::array<int,3> active{}; size_t count=0;
    for(int i=0;i<3;++i) if(w[i]!=0.) active[count++]=i;
    const double total=(w[0]+w[1])+w[2];
    if(!std::isfinite(total)||total<=0.) throw std::invalid_argument("triangle interpolation needs a positive finite weight sum");
    if(count==1) return p[active[0]];
    V3 out;
    if(count==2) {
        int a=active[0],b=active[1]; if(p[b]<p[a]) std::swap(a,b);
        const double fraction=w[b]/total;
        for(int d=0;d<3;++d) out[d]=p[a][d]+fraction*(p[b][d]-p[a][d]);
    } else for(int d=0;d<3;++d) out[d]=p[0][d]+(w[1]*(p[1][d]-p[0][d])+w[2]*(p[2][d]-p[0][d]))/total;
    return out;
}
inline std::array<double,3> triangle_partition(const std::array<double,3>& w) {
    int largest=0; for(int i=1;i<3;++i) if(w[i]>w[largest]) largest=i;
    constexpr double grid=4503599627370496.,unit=1./grid;
    std::array<double,3> integers{};
    for(int i=0;i<3;++i) if(i!=largest) integers[i]=std::ceil(w[i]*grid);
    integers[largest]=grid-((integers[0]+integers[1])+integers[2]);
    return {integers[0]*unit,integers[1]*unit,integers[2]*unit};
}
struct TriangleResult { std::array<double,3> weights; V3 point; double d2; };
inline TriangleResult triangle_closest_certified(const std::vector<V3>& pts,const V3& x,CpStats& st) {
    std::array<V3,3> shifted,Y; double radius=0.;
    for(int i=0;i<3;++i) {
        if(!finite3(pts[i])||!finite3(x)) throw std::invalid_argument("triangle closest point requires finite corners and query");
        shifted[i]=sub(pts[i],x);
        if(!finite3(shifted[i])) throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle coordinate range");
        for(double v:shifted[i]) radius=std::max(radius,std::abs(v));
    }
    if(radius==0.) return {{1.,0.,0.},pts[0],0.};
    int exponent; std::frexp(radius,&exponent); const double scale=std::ldexp(1.,exponent-1);
    const TriInterval si{scale,scale};
    std::array<std::array<TriInterval,3>,3> Yi;
    for(int i=0;i<3;++i) for(int d=0;d<3;++d) {
        Y[i][d]=shifted[i][d]/scale;
        const double v=shifted[i][d];
        Yi[i][d]=tri_idiv(v==0. ? TriInterval{0.,0.} : TriInterval{std::nextafter(v,-INF),std::nextafter(v,INF)},si);
        if(!std::isfinite(Yi[i][d].lo)||!std::isfinite(Yi[i][d].hi))
            throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle interval range");
    }
    std::array<TriInterval,3> ja,jb;
    for(int d=0;d<3;++d) {
        ja[d]=tri_imul({.25,.25},tri_isub(Yi[1][d],Yi[0][d]));
        jb[d]=tri_imul({.25,.25},tri_isub(tri_isub(tri_imul({2.,2.},Yi[2][d]),Yi[0][d]),Yi[1][d]));
    }
    const double j2=std::max(tri_inorm2(ja).lo,tri_inorm2(jb).lo);
    const auto floor=tri_imul(tri_imul({CP_CERT_FLOOR_REL,CP_CERT_FLOOR_REL},{CP_CERT_FLOOR_REL,CP_CERT_FLOOR_REL}),{j2,j2});
    std::vector<std::array<double,3>> candidates; candidates.reserve(4);
    for(int i=0;i<3;++i) {
        const int j=(i+1)%3; const auto edge=canonical_segment_projection(Y[i],Y[j],V3{});
        std::array<double,3> w{}; w[i]=edge.first; w[j]=edge.second; candidates.push_back(w);
    }
    const V3 e0=sub(Y[1],Y[0]),e1=sub(Y[2],Y[0]); V3 normal=cross(e0,e1);
    const double length=std::sqrt(tri_dot(normal,normal));
    if(std::isfinite(length)&&length>0.) {
        normal=divs(normal,length); const V3 foot=scl(tri_dot(Y[0],normal),normal),t=sub(foot,Y[0]);
        int drop=0; for(int d=1;d<3;++d) if(std::abs(normal[d])>std::abs(normal[drop])) drop=d;
        const int axes[3][2]={{1,2},{0,2},{0,1}}; const int i=axes[drop][0],j=axes[drop][1];
        const double det=e0[i]*e1[j]-e0[j]*e1[i];
        if(std::isfinite(det)&&det!=0.) {
            const double u=(t[i]*e1[j]-t[j]*e1[i])/det,v=(e0[i]*t[j]-e0[j]*t[i])/det;
            std::array<double,3> w{(1.-u)-v,u,v};
            if(std::all_of(w.begin(),w.end(),[](double z) { return std::isfinite(z)&&z>=0.; })) {
                const double sum=(w[0]+w[1])+w[2]; for(auto& z:w) z/=sum; candidates.push_back(w);
            }
        }
    }
    struct Evaluated { double d2; std::array<double,3> w; V3 q,world,residual; bool interior; };
    std::vector<Evaluated> evaluated; evaluated.reserve(4);
    for(const auto& raw:candidates) {
        std::vector<double> weights(raw.begin(),raw.end()); V3 world;
        std::array<size_t,3> support{};size_t count=0;
        for(size_t i=0;i<3;++i) if(raw[i]>0.) support[count++]=i;
        bool original_supported=count==1;
        if(count==2) {
            auto ia=support[0],ib=support[1];if(pts[ib]<pts[ia])std::swap(ia,ib);
            const auto edge=sub(pts[ib],pts[ia]),offset=sub(x,pts[ia]);
            const double den=dot3_fresh(edge,edge),num=dot3_fresh(offset,edge);
            original_supported=finite3(edge)&&finite3(offset)&&std::isfinite(den)&&std::isfinite(num)&&
                (den>0.||edge==V3{});
        }
        const bool boundary=original_supported&&canonical_boundary_projection(pts,x,world,weights);
        auto w=boundary ? std::array<double,3>{weights[0],weights[1],weights[2]} : triangle_partition(raw);
        if(!boundary) world=triangle_material_point(pts,w);
        const auto residual=material_residual(pts,w,x),q=divs(residual,scale);
        evaluated.push_back({dot3_fresh(residual,residual),w,q,world,residual,
            std::all_of(w.begin(),w.end(),[](double z){return z>0.;})});
    }
    std::stable_sort(evaluated.begin(),evaluated.end(),[](const auto& a,const auto& b) {
        return a.d2!=b.d2 ? a.d2<b.d2 : a.interior&&!b.interior;
    });
    for(const auto& candidate:evaluated) {
        const auto& w=candidate.w; const auto& q=candidate.q;
        const auto world=candidate.world,diff=neg(candidate.residual);
        const double d2=candidate.d2;
        int active=0; for(double z:w) active+=z>0. ? 1 : 0;
        if(!finite3(world)||!std::isfinite(d2)) continue;
        std::array<TriInterval,3> qi; for(int d=0;d<3;++d) qi[d]={q[d],q[d]};
        double support=INF;
        for(const auto& vertex:Yi) { TriInterval dot{0.,0.};
            for(int d=0;d<3;++d) dot=tri_iadd(dot,tri_imul(qi[d],tri_isub(vertex[d],qi[d])));
            support=std::min(support,dot.lo); }
        const double lower=std::max(0.,tri_iadd(tri_inorm2(qi),tri_imul({2.,2.},{support,support})).lo);
        std::array<TriInterval,3> wi,feasible,out;
        for(int i=0;i<3;++i) wi[i]={w[i],w[i]};
        const auto sum=tri_iadd(tri_iadd(wi[0],wi[1]),wi[2]);
        for(int d=0;d<3;++d) {
            feasible[d]=tri_iadd(Yi[0][d],tri_idiv(tri_iadd(tri_imul(wi[1],tri_isub(Yi[1][d],Yi[0][d])),
                tri_imul(wi[2],tri_isub(Yi[2][d],Yi[0][d]))),sum));
            out[d]=tri_idiv(diff[d]==0. ? TriInterval{0.,0.} : TriInterval{std::nextafter(diff[d],-INF),std::nextafter(diff[d],INF)},si);
        }
        const double upper=tri_inorm2(feasible).hi;
        auto output=tri_inorm2(out); const auto stored=d2!=0. ? tri_idiv(tri_idiv({d2,d2},si),si) : TriInterval{0.,0.};
        output={std::min(output.lo,stored.lo),std::max(output.hi,stored.hi)};
        const double tolerance=tri_iadd(tri_imul({CP_CERT_RTOL,CP_CERT_RTOL},{output.lo,output.lo}),floor).lo;
        const double over=tri_isub({output.hi,output.hi},{lower,lower}).hi;
        const double under=tri_isub({upper,upper},{output.lo,output.lo}).hi;
        const double gap=tri_isub({upper,upper},{lower,lower}).hi;
        std::array<TriInterval,3> error;
        for(int d=0;d<3;++d) error[d]=tri_isub({-out[d].hi,-out[d].lo},feasible[d]);
        const double map_error=active==1 ? 0. : tri_inorm2(error).hi;
        if(over<=tolerance && under<=tolerance && gap<=tolerance && map_error<=floor.lo) return {w,world,d2};
    }
    ++st.unverified;
    throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle closest-point certificate");
}

// pts.mean(axis=0): sequential row sum, true-divided by the count
inline V3 mean_rows(const std::vector<V3>& pts) {
    V3 s = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < pts.size(); i++) s = add(s, pts[i]);
    double m = double(pts.size());
    return {s[0] / m, s[1] / m, s[2] / m};
}

// ------------------------------------------------ face closest point ---
struct FaceResult {
    std::vector<double> w;      // (nv,) weights
    V3 n_use;
    V3 x_closest;
    bool has_x_closest;         // False for a pruned candidate (x_closest = None)
    double gap_signed, dip, dist2;
    bool has_xieta;
    V2 xieta;
};

// face_closest_eval, after the (optional) vertex-ordering prelude,
// which stays in Python (it is the PCA, whose SVD is not mirrored).
inline bool quad_orientation_flip(const P4& p,const V3& normal) noexcept {
    const auto a=scl(.25,add(sub(p[1],p[0]),sub(p[2],p[3])));
    const auto b=scl(.25,add(sub(p[3],p[0]),sub(p[2],p[1])));
    const auto n=cross(a,b);
    return (n[0]*normal[0]+n[1]*normal[1])+n[2]*normal[2]<0.;
}

inline FaceResult face_closest_eval(const std::vector<V3>& pts, const V3& normal,
                                    const V3& x, std::optional<V2> xi_eta0, std::optional<double> d2_hint,
                                    bool local_only, CpStats& st) {
    FaceResult R;
    int nv = int(pts.size());
    if (nv < 3) {
        R.w.assign(nv, 1.0 / double(std::max(nv, 1)));
        R.n_use = {0.0, 0.0, 1.0};
        R.x_closest = x; R.has_x_closest = true;
        R.gap_signed = 0.0; R.dip = 0.0; R.dist2 = 0.0; R.has_xieta = false;
        return R;
    }
    double nn = norm3_fresh(normal);           // the Python line copies the normal first: an aligned array
    V3 n = (!std::isfinite(nn) || nn < 1e-20) ? V3{0.0, 0.0, 1.0} : divs(normal, nn);

    if (nv == 3) {
        const auto triangle=triangle_closest_certified(pts,x,st);
        const V3 x_closest=triangle.point;
        R.w={triangle.weights[0],triangle.weights[1],triangle.weights[2]};
        V3 diff = neg(material_residual(pts,R.w,x));
        double dist2 = triangle.d2;
        double gap = dot3_fresh(diff, n);
        double dip2 = pyfloat::pymax(dist2 - gap * gap, 0.0);
        R.n_use = n; R.x_closest = x_closest; R.has_x_closest = true;
        R.gap_signed = gap; R.dip = std::sqrt(dip2); R.dist2 = dist2; R.has_xieta = false;
        return R;
    }

    if (nv == 4) {
        P4 P = {pts[0], pts[1], pts[2], pts[3]};
        double xi0 = xi_eta0 ? (*xi_eta0)[0] : 0.0;
        double eta0 = xi_eta0 ? (*xi_eta0)[1] : 0.0;
        QuadEval q = bilinear_quad_eval_3d(P, x, xi0, eta0, st, 10, d2_hint, local_only);
        double xi = q.xi, eta = q.eta;
        V3 xq = q.xq, n_q = q.n;
        if (q.outcome == Outcome::pruned) {
            R.w.assign(4, 0.0);
            R.n_use = n; R.has_x_closest = false; R.x_closest = {0.0, 0.0, 0.0};
            R.gap_signed = 0.0; R.dip = 0.0; R.dist2 = INF; R.has_xieta = true; R.xieta = {xi, eta};
            return R;
        }
        if(!finite3(n_q))throw std::invalid_argument("quad normal cannot be certified in finite coordinate range");
        const bool flip=quad_orientation_flip(P,n);
        if (flip) n_q = neg(n_q);
        bool inside = (-1.0 <= xi && xi <= 1.0) && (-1.0 <= eta && eta <= 1.0);
        if (!inside && q.outcome == Outcome::convex) {
            V3 x_e;
            std::vector<double> w_e;
            closest_on_edges(pts, x, x_e, w_e);
            V2 pe = edge_param(w_e.data());
            if (projected_kkt(P, x, pe[0], pe[1])) { xi = pe[0]; eta = pe[1]; }
            else {
                st.kkt_fixed += 1;
                bool ok;
                convex_exterior_repair(P, x, pe[0], pe[1], st, xi, eta, ok);
                if (!ok) st.unverified += 1;
                surface_point(P, xi, eta, xq, n_q);
                if (flip) n_q = neg(n_q);
                inside = (-1.0 <= xi && xi <= 1.0) && (-1.0 <= eta && eta <= 1.0);
            }
        }
        if (inside) {
            Shape s = shape(xi, eta);
            double N[4];
            for (int k = 0; k < 4; k++) N[k] = pyfloat::npmax(s.N[k], 0.0);
            double ssum = red4(N[0], N[1], N[2], N[3]);
            if (ssum > 1e-30) { for (int k = 0; k < 4; k++) N[k] /= ssum; }
            else { for (int k = 0; k < 4; k++) N[k] = 0.25; }
            R.w = {N[0], N[1], N[2], N[3]};
            const bool boundary=canonical_boundary_projection(pts,x,xq,R.w);
            if(boundary) {
                const auto pe=edge_param(R.w.data()); xi=pe[0]; eta=pe[1];
                V3 unused; surface_point(P,xi,eta,unused,n_q);
                if(flip) n_q=neg(n_q);
            }
            V3 diff = neg(material_residual(P,R.w,x));
            if(!boundary) xq=add(x,neg(diff));
            double dist2 = dot3_fresh(diff, diff);
            if(!finite3(n_q))throw std::invalid_argument("quad normal cannot be certified in finite coordinate range");
            double gap = dot3_fresh(diff, n_q);
            double dip2 = pyfloat::pymax(dist2 - gap * gap, 0.0);
            R.n_use = n_q; R.x_closest = xq; R.has_x_closest = true;
            R.gap_signed = gap; R.dip = std::sqrt(dip2); R.dist2 = dist2; R.has_xieta = true; R.xieta = {xi, eta};
            return R;
        }
        V3 x_edge;
        std::vector<double> w_edge;
        closest_on_edges(pts, x, x_edge, w_edge);
        V3 diff = neg(material_residual(P,w_edge,x));
        double dist2 = dot3_fresh(diff, diff);
        V2 pe = edge_param(w_edge.data());
        V3 unused,n_edge; surface_point(P,pe[0],pe[1],unused,n_edge);
        if(flip) n_edge=neg(n_edge);
        if(!finite3(n_edge))throw std::invalid_argument("quad normal cannot be certified in finite coordinate range");
        double gap = dot3_fresh(diff, n_edge);
        double dip2 = pyfloat::pymax(dist2 - gap * gap, 0.0);
        R.w = w_edge;
        R.n_use = n_edge; R.x_closest = x_edge; R.has_x_closest = true;
        R.gap_signed = gap; R.dip = std::sqrt(dip2); R.dist2 = dist2; R.has_xieta = true; R.xieta = pe;
        return R;
    }

    V3 x_edge;
    closest_on_edges(pts, x, x_edge, R.w);
    V3 diff = sub(x, x_edge);
    double dist2 = dot3_fresh(diff, diff);
    double gap = dot3_fresh(diff, n);
    double dip2 = pyfloat::pymax(dist2 - gap * gap, 0.0);
    R.n_use = n; R.x_closest = x_edge; R.has_x_closest = true;
    R.gap_signed = gap; R.dip = std::sqrt(dip2); R.dist2 = dist2; R.has_xieta = false;
    return R;
}

// ---------------------------------------- batched quad kernel, per lane ---
// fast_quad_closest_eval of imppy/contact/search.py, ONE lane. The batched
// numpy code is elementwise per lane, so a per-lane loop reproduces it, but
// its arithmetic differs from the scalar evaluator's (sums are sequential,
// squares are x*x, maxima are numpy's): mirrored separately, on purpose.
struct LaneResult {
    double W[4], gap, dip, dist2, xi, eta;
    bool inside;
    V3 n_out;
    bool nonconv;
};

inline LaneResult quad_closest_lane(const P4& Q, const V3& N3, const V3& X, double xi, double eta, int max_it = 10) noexcept {
    LaneResult L;
    const auto Qt=relative_quad(Q,X), Qa=relative_quad(Q,Q[0]);
    double nn = std::sqrt(sum3_seq(N3[0] * N3[0], N3[1] * N3[1], N3[2] * N3[2]));
    bool bad = !std::isfinite(nn) || nn < 1e-20;
    V3 nrm = bad ? V3{0.0, 0.0, 1.0} : divs(N3, nn);
    bool active = true, singular = false;
    double last_move2 = INF;
    int n_it = std::max(max_it, GN_MAX_IT_EXT);
    for (int it = 0; it < n_it && active; it++) {
        Shape s = shape(xi, eta);
        V3 r = matvec(s.N, Qt);
        V3 dxdxi = matvec(s.dxi, Qa);
        V3 dxdeta = matvec(s.deta, Qa);
        double a11 = sum3_seq(dxdxi[0] * dxdxi[0], dxdxi[1] * dxdxi[1], dxdxi[2] * dxdxi[2]);
        double a12 = sum3_seq(dxdxi[0] * dxdeta[0], dxdxi[1] * dxdeta[1], dxdxi[2] * dxdeta[2]);
        double a22 = sum3_seq(dxdeta[0] * dxdeta[0], dxdeta[1] * dxdeta[1], dxdeta[2] * dxdeta[2]);
        double b1 = sum3_seq(dxdxi[0] * r[0], dxdxi[1] * r[1], dxdxi[2] * r[2]);
        double b2 = sum3_seq(dxdeta[0] * r[0], dxdeta[1] * r[1], dxdeta[2] * r[2]);
        double detA = a11 * a22 - a12 * a12;
        bool ok = std::isfinite(detA) && (detA > GN_SINGULAR_REL * (a11 * a22));   // (GUARDS) sin^2 theta > 1e-12
        if (!ok) { active = false; singular = true; break; }
        double dxi = (a22 * b1 - a12 * b2) / detA;
        double deta = ((-a12) * b1 + a11 * b2) / detA;
        double xi_old = xi, eta_old = eta;
        xi = pyfloat::npclip(xi - dxi, -1.5, 1.5);
        eta = pyfloat::npclip(eta - deta, -1.5, 1.5);
        last_move2 = (xi - xi_old) * (xi - xi_old) + (eta - eta_old) * (eta - eta_old);
        bool conv = (dxi * dxi + deta * deta) < 1e-20;
        if (conv) active = false;
        bool stuck = (!conv) && (last_move2 < 1e-20);
        if (stuck) active = false;
    }
    const bool convex=convex_on_patch(Q,X);
    if(convex)quad_stationarity_polish(Qt,Qa,xi,eta);
    Shape s = shape(xi, eta);
    V3 dxdxi = matvec(s.dxi, Qa);
    V3 dxdeta = matvec(s.deta, Qa);
    V3 nq = cross(dxdxi, dxdeta);
    double nqn = std::sqrt(sum3_seq(nq[0] * nq[0], nq[1] * nq[1], nq[2] * nq[2]));
    double a11f = sum3_seq(dxdxi[0] * dxdxi[0], dxdxi[1] * dxdxi[1], dxdxi[2] * dxdxi[2]);
    double a22f = sum3_seq(dxdeta[0] * dxdeta[0], dxdeta[1] * dxdeta[1], dxdeta[2] * dxdeta[2]);
    const double normal_scale=GUARD_EPS*std::sqrt(a11f*a22f);
    nq = quad_normal_range_lost(nqn,normal_scale) ? quad_normal_recover(dxdxi,dxdeta) :
        (nqn<=normal_scale ? V3{0.,0.,1.} : divs(nq,nqn));
    const bool flip=quad_orientation_flip(Q,nrm);
    if (flip) nq = neg(nq);
    bool inside = (xi >= -1.0) && (xi <= 1.0) && (eta >= -1.0) && (eta <= 1.0);
    L.n_out = inside ? nq : nrm;
    bool kkt_fail = false;
    for (int k = 0; k < 4; k++) L.W[k] = 0.0;
    if (inside) {
        double Ns[4];
        for (int k = 0; k < 4; k++) Ns[k] = pyfloat::npmax(s.N[k], 0.0);
        double ssum = red4(Ns[0], Ns[1], Ns[2], Ns[3]);
        bool oks = ssum > 1e-30;
        for (int k = 0; k < 4; k++) L.W[k] = oks ? Ns[k] / ssum : 0.25;
        V3 diff=neg(material_residual(Q,L.W,X));
        double d2=sum3_seq(diff[0]*diff[0],diff[1]*diff[1],diff[2]*diff[2]);
        double g=sum3_seq(diff[0]*nq[0],diff[1]*nq[1],diff[2]*nq[2]);
        L.gap = g; L.dist2 = d2; L.dip = std::sqrt(pyfloat::npmax(d2 - g * g, 0.0));
    } else {
        double t[4], d2e[4], den[4], tnum[4];
        V3 ABk[4];
        for (int k = 0; k < 4; k++) {
            const V3& A = Q[k];
            const V3& B = Q[(k + 1) % 4];
            ABk[k] = sub(B, A);
            den[k] = sum3_seq(ABk[k][0] * ABk[k][0], ABk[k][1] * ABk[k][1], ABk[k][2] * ABk[k][2]);
            V3 XA = sub(X, A);
            tnum[k] = sum3_seq(XA[0] * ABk[k][0], XA[1] * ABk[k][1], XA[2] * ABk[k][2]);
        }
        for (int k = 0; k < 4; k++) {
            bool good = std::isfinite(den[k]) && (den[k] > 0.0);     // (GUARDS) an exactly collapsed edge
            t[k] = good ? pyfloat::npclip(tnum[k] / den[k], 0.0, 1.0) : 0.0;
            V3 dq = add(scl(1.-t[k],Qt[k]),scl(t[k],Qt[(k+1)%4]));
            d2e[k] = sum3_seq(dq[0] * dq[0], dq[1] * dq[1], dq[2] * dq[2]);
        }
        int ib = np_argmin(d2e, 4);
        double tb = t[ib];
        const double* pa = CP_CORNER_PARAM[ib];
        const double* pb = CP_CORNER_PARAM[(ib + 1) % 4];
        double xe_par0 = (1.0 - tb) * pa[0] + tb * pb[0];
        double xe_par1 = (1.0 - tb) * pa[1] + tb * pb[1];
        Shape se = shape(xe_par0, xe_par1);
        V3 re = matvec(se.N, Qt);
        V3 J1 = matvec(se.dxi, Qa);
        V3 J2 = matvec(se.deta, Qa);
        double g1 = 2.0 * dot3_red(J1, re);
        double g2 = 2.0 * dot3_red(J2, re);
        double Jn = pyfloat::npmax(norm3_red(J1), norm3_red(J2));
        double rr = dot3_red(re, re);
        double tol = ((1e-6 * 2.0) * Jn) * pyfloat::npmax(std::sqrt(pyfloat::npmax(rr, 0.0)), Jn) + 1e-300;
        auto ok = [tol](double u, double g) {
            if (u >= 1.0 - 1e-12) return g <= tol;
            if (u <= -1.0 + 1e-12) return g >= -tol;
            return std::fabs(g) <= tol;
        };
        bool kkt_ok = ok(xe_par0, g1) && ok(xe_par1, g2);
        kkt_fail = !kkt_ok;
        xi = xe_par0; eta = xe_par1;
        L.W[ib] = 1.0 - tb;
        L.W[(ib + 1) % 4] = tb;
        V3 diff = neg(material_residual(Q,L.W,X));
        double d2 = sum3_seq(diff[0] * diff[0], diff[1] * diff[1], diff[2] * diff[2]);
        auto edge_normal=cross(J1,J2);
        const double edge_length=norm3_red(edge_normal);
        const double edge_scale=GUARD_EPS*std::sqrt(dot3_red(J1,J1)*dot3_red(J2,J2));
        edge_normal=quad_normal_range_lost(edge_length,edge_scale) ? quad_normal_recover(J1,J2) :
            (edge_length<=edge_scale ? V3{0.,0.,1.} : divs(edge_normal,edge_length));
        if(flip) edge_normal=neg(edge_normal);
        L.n_out=edge_normal;
        double g = sum3_seq(diff[0] * edge_normal[0], diff[1] * edge_normal[1], diff[2] * edge_normal[2]);
        L.gap = g; L.dist2 = d2; L.dip = std::sqrt(pyfloat::npmax(d2 - g * g, 0.0));
    }
    // Canonicalize exact boundary support before publication in either lane.
    // Interior positive weights are never snapped or reclassified.
    int active_support[2]{},support_count=0;
    for(int k=0;k<4;++k) if(L.W[k]!=0.) {
        if(support_count<2) active_support[support_count]=k;
        ++support_count;
    }
    bool unsupported_boundary=false;
    if(support_count==1||support_count==2) {
        const int a=active_support[0],b=support_count==2 ? active_support[1] : a;
        if(support_count==1||(a+1)%4==b||(b+1)%4==a) {
            if(support_count==2) {
                const int ia=Q[b]<Q[a] ? b : a,ib=ia==a ? b : a;
                const auto edge=sub(Q[ib],Q[ia]),offset=sub(X,Q[ia]);
                const double den=dot3_fresh(edge,edge),num=dot3_fresh(offset,edge);
                unsupported_boundary=!finite3(Q[a])||!finite3(Q[b])||!finite3(X)||!finite3(edge)||!finite3(offset)||
                    !std::isfinite(den)||!std::isfinite(num)||!(den>0.||edge==V3{});
                if(!unsupported_boundary) {
                    const auto projection=canonical_segment_projection(Q[a],Q[b],X);
                    std::fill_n(L.W,4,0.);L.W[a]=projection.first;L.W[b]=projection.second;
                }
            }
            if(unsupported_boundary) kkt_fail=true;
            else {
                const auto pe=edge_param(L.W);xi=pe[0];eta=pe[1];
                V3 unused;surface_point(Q,xi,eta,unused,L.n_out);
                if(flip)L.n_out=neg(L.n_out);
                kkt_fail=kkt_fail||!projected_kkt(Q,X,xi,eta);
            }
        }
    }
    if(!unsupported_boundary&&(support_count==1||support_count==2)) {
        const auto diff=neg(material_residual(Q,L.W,X));
        L.dist2=dot3_fresh(diff,diff);L.gap=dot3_fresh(diff,L.n_out);
        L.dip=std::sqrt(pyfloat::npmax(L.dist2-L.gap*L.gap,0.));
    }
    L.nonconv = (!convex) || (active && (last_move2 >= 1e-20)) || singular || (convex && kkt_fail) || !finite3(L.n_out);
    if(!L.nonconv) {
        const auto coefficients=abcd(Qa);
        const double Jn=std::max(norm3_fresh(coefficients.B),norm3_fresh(coefficients.C));
        L.nonconv=!distance_tier_certified(Q,X,xi,eta,L.dist2,pyfloat::sq(CP_CERT_FLOOR_REL*Jn));
    }
    L.xi = xi; L.eta = eta; L.inside = inside;
    return L;
}

}  // namespace ck
