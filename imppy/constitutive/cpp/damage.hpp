// imppy/constitutive/damage.py's material-point kernel on ONE lane, operation for operation: the committed
// state's defect classes (state_defects), the increment's input classes, the failure strain (the clipped
// triaxiality, the rate factor under the card's declared law), the exact crossing split of the initiation
// index (initiation_split), the effective post-initiation work per reference volume through the strength
// law's integral (jc::plast_work), the fracture-energy evolution of D through expm1 and the
// completion policy (evolve). A lane's evidence is returned as bits; the Python wrapper (imppy/constitutive/kernels.py)
// formats the reference's messages from them and from the per-lane values returned beside. Nothing is
// reduced across lanes: the bits do not depend on the thread count or the partition.
#pragma once
#include <cstdint>
#include <cmath>
#include <limits>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "jc.hpp"
#include "element_operators.hpp"

namespace dmg {
using pyfloat::npclip;
using pyfloat::npmax;
using pyfloat::npmin;

constexpr double D_COMPLETE = 0.99;     // imppy/constitutive/damage.D_COMPLETE
constexpr double ETA_CLIP = 50.0;       // imppy/constitutive/damage.ETA_CLIP
constexpr double EXP_CLIP = 700.0;      // imppy/constitutive/damage.EXP_CLIP
enum : std::int64_t { RATE_LOG = 0, RATE_RAW = 1, RATE_POWER = 2 };
// the evidence bits of a lane, in the order the reference appends its reasons
enum : std::int64_t { ST_NONFINITE = 1, ST_OMEGA = 2, ST_D = 4, ST_BEFORE_INIT = 8, ST_UNREACHABLE = 16,
              IN_BAD = 32, EPSF_BAD = 64, WORK_BAD = 128 };

// state_defects on one lane: every class that holds (a lane may hold several; the non-finite one excludes the rest)
inline std::int64_t state_bits(double omega, double D, bool deletion) noexcept {
    const bool finite = std::isfinite(omega) && std::isfinite(D);
    std::int64_t b = 0;
    if (!finite) b |= ST_NONFINITE;
    if (finite && (omega < 0.0 || omega > 1.0)) b |= ST_OMEGA;
    if (finite && (D < 0.0 || D > 1.0)) b |= ST_D;
    if (finite && D > 0.0 && omega < 1.0) b |= ST_BEFORE_INIT;
    if (finite && (deletion ? (D >= D_COMPLETE && D < 1.0) : (D > D_COMPLETE))) b |= ST_UNREACHABLE;
    return b;
}

// rate_factor(rate_ratio, D4, law): the clamped logarithm (RATE_LOG), the raw one (RATE_RAW: -inf at a vanishing
// rate, which the failure-strain test turns into a failed-closed lane), or Borvik's power (RATE_POWER).
// D4 == 0 is exactly rate independent under every declared law.
inline double rate_factor(double r, double D4, std::int64_t law) noexcept {
    if (D4 == 0.0) return 1.0;
    if (law == RATE_POWER) return std::pow(1.0 + npmax(r, 0.0), D4);
    if (law == RATE_RAW) return 1.0 + D4 * std::log(npmax(r, 0.0));
    return 1.0 + D4 * std::log(npmax(r, 1.0));
}

// Signed logarithm of the actual increment rate on exceptional ratios.
// Keep ordinary normal arithmetic unchanged, including the unclamped RAW law.
inline double increment_rate_factor(double dep, double dt, double reference,
                                    double D4, std::int64_t law) noexcept {
    if (D4 == 0.0) return 1.0;
    const double product = dt * reference, ratio = dep / product;
    const double tiny = std::numeric_limits<double>::min();
    if (!(dep > 0.0) || (std::isfinite(product) && product >= tiny
                        && std::isfinite(ratio) && ratio >= tiny))
        return rate_factor(ratio, D4, law);
    int eg, ed, er;
    const double mg = std::frexp(dep, &eg), md = std::frexp(dt, &ed), mr = std::frexp(reference, &er);
    const double log = std::log(mg / (md * mr)) + (eg - ed - er) * std::log(2.0);
    if (law == RATE_POWER)
        return std::exp(D4 * (npmax(log, 0.0) + std::log1p(std::exp(-std::fabs(log)))));
    return 1.0 + D4 * (law == RATE_RAW ? log : npmax(log, 0.0));
}

// The same strain formula, accepting an already evaluated finite-range rate factor.
inline double failure_strain_from_factor(double eta, double factor, double D1,
                                         double D2, double D3, double D5, double theta) noexcept {
    const double eta_c = npclip(eta, -ETA_CLIP, ETA_CLIP);
    const double ex = npmin(D3 * eta_c, EXP_CLIP);
    return (D1 + D2 * std::exp(ex)) * factor * (1.0 + D5 * theta);
}

inline double fracture_exponent(double h, double g_f, double J, double work,
                                double reference) noexcept {
    if (work == 0.0) return 0.0;
    const double ratio = h / g_f, exponent = ratio * reference;
    const double tiny = std::numeric_limits<double>::min();
    if (!(work > 0.0) || !std::isfinite(work)
        || (std::isfinite(ratio) && ratio >= tiny
            && std::isfinite(reference) && reference >= tiny
            && std::isfinite(exponent) && exponent >= tiny))
        return exponent;
    int eh, eg, ej, ew;
    const double mh = std::frexp(h, &eh), mg = std::frexp(g_f, &eg);
    const double mj = std::frexp(J, &ej), mw = std::frexp(work, &ew);
    return std::ldexp(((mh * mj) * mw) / mg, eh + ej + ew - eg);
}

struct LaneOut {
    double omega, D, dD, trunc;     // the trial state of the lane (the old one when it is not advanced), dD, the truncation
    double eps_f, eta, w_post, dA;  // the increment's values the reference keeps as evidence (NaN where not formed)
    std::int64_t code;                      // IN_BAD | EPSF_BAD | WORK_BAD
};

// damage_step on one flowing-set lane j whose state lane is (omega, D) with state_bad = state_bits != 0
inline void lane(double omega, double D, bool state_bad, double dep, double ep_old, double q, double p, double J,
                 bool has_ln, double ln, double dt, bool deletion,
                 double D1, double D2, double D3, double D4, double D5, double eps0, std::int64_t law, double g_f, double h_e,
                 double A, double B, double n, double C, double cap,
                 bool has_theta, double theta, double m, LaneOut& o) noexcept {
    // ---- the increment's inputs
    bool in_bad = !std::isfinite(dep) || dep < 0.0 || !std::isfinite(ep_old) || ep_old < 0.0
                  || !std::isfinite(q) || !std::isfinite(p) || !std::isfinite(J) || J <= 0.0;
    const bool flowing = dep > 0.0;
    if (flowing && q <= 0.0) in_bad = true;
    if (has_ln && !std::isfinite(ln)) in_bad = true;
    const bool ok_in = !in_bad;
    // A valid fully failed point retains compression but cannot evolve its
    // fracture law. Common increment and committed-state checks still apply.
    const bool complete = D == 1.0 && !state_bad;
    double eta = NAN, eps_f = NAN;
    if (!complete) {
        const double factor = increment_rate_factor(ok_in && flowing ? dep : 0.0, dt, eps0, D4, law);
        eta = (ok_in && flowing) ? p / (q > 0.0 ? q : 1.0) : 0.0;
        eps_f = failure_strain_from_factor(eta, factor, D1, D2, D3, D5,
                                          has_theta ? theta : 0.0);
    }
    const bool f_bad = !complete && flowing && ok_in && (!std::isfinite(eps_f) || eps_f <= 0.0);
    std::int64_t code = (in_bad ? static_cast<std::int64_t>(IN_BAD) : std::int64_t(0))
              | (f_bad ? static_cast<std::int64_t>(EPSF_BAD) : std::int64_t(0));
    o.omega = omega; o.D = D; o.dD = 0.0; o.trunc = 0.0; o.eps_f = eps_f; o.eta = eta;
    o.w_post = NAN; o.dA = NAN;
    // ---- the update, on the valid flowing lanes only
    const bool live = flowing && !complete && !(state_bad || in_bad || f_bad);
    if (live) {
        const double trial = omega + dep / eps_f;                        // initiation_split
        const bool after = omega >= 1.0;
        const bool crosses = (!after) && (trial >= 1.0);
        const double pre = after ? 0.0 : (crosses ? (1.0 - omega) * eps_f : dep);
        const double post = after ? dep : (crosses ? npmax(dep - pre, 0.0) : 0.0);
        const double om_new = (after || crosses) ? 1.0 : trial;
        // the SAME thermal factor the corrector priced the increment with
        const double w_cur = jc::plast_work(ep_old + pre, post, has_ln, ln, has_theta, theta,
                                              A, B, n, C, m, cap);
        const double w_post = J * w_cur;
        const double dA = fracture_exponent(h_e, g_f, J, w_cur, w_post);
        o.w_post = w_post; o.dA = dA;
        if (!std::isfinite(w_post) || w_post < 0.0 || !std::isfinite(dA)) {
            code |= WORK_BAD;                                            // the lane is not advanced
        } else {
            const bool failed = D >= 1.0;                                // evolve
            const double trialD = D - (1.0 - D) * std::expm1(-dA);
            double D_new, unspent;
            if (deletion) {
                const bool fail_now = (trialD >= D_COMPLETE) && !failed;
                D_new = fail_now ? 1.0 : trialD;
                unspent = fail_now ? 1.0 - trialD : 0.0;
            } else {
                D_new = npmin(trialD, D_COMPLETE);
                unspent = 0.0;
            }
            D_new = failed ? D : D_new;
            unspent = failed ? 0.0 : unspent;
            o.omega = om_new; o.D = D_new; o.dD = D_new - D; o.trunc = unspent * g_f / h_e;
        }
    }
    o.code = code;
}

// Compression-preserving damage energy and element-level failure policy.
// Return zero-weight evidence; the boundary/owner formats the error.
inline bool block_mean(const double* pv,const double* pw,std::int64_t lo,std::int64_t hi,double* po) {
    return elem::mean(pv, pw, lo, hi, po);
}
inline bool element_failure(const bool* pf,std::int64_t lo,std::int64_t hi,std::int64_t minimum) {
    std::int64_t nf=0;
    for (std::int64_t k=lo;k<hi;++k) nf += pf[k] ? 1 : 0;
    return nf>=minimum;
}
inline bool damaged_energy(const double* pa,const double* pbp,const double* pbm,
                           const double* pD,const double* pw,std::int64_t lo,std::int64_t hi,
                           double* ppsi,double* pY) {
    // Fused channels use the native fixed order of the other block means.
    const auto sums = elem::reduce_block_values<3>(lo, hi, [&](std::int64_t k) {
        return std::array<double,3>{pw[k], pw[k] * (1.0 - pD[k]), pw[k] * pbp[k]};
    });
    const double den = sums[0], num_d = sums[1], num_b = sums[2];
    const bool zero_weight = den <= 0.0;
    const double d_bar = num_d / den, b_bar = num_b / den;
    for (std::int64_t k = lo; k < hi; k++) {
        const double d = 1.0 - pD[k];
        ppsi[k] = pw[k] * (d * pa[k] + d_bar * pbp[k] + pbm[k]);
        pY[k] = pa[k] + b_bar;
    }
    return zero_weight;
}
// Per-point w Y dD; the owner retains the reference final sum.
inline double dissipation(double w,double Y,double dD) {
    const double partial = w * Y, result = partial * dD;
    if (!std::isfinite(result) && (w == 0.0 || Y == 0.0 || dD == 0.0)
        && std::isfinite(w) && std::isfinite(Y) && std::isfinite(dD)) return 0.0;
    const double tiny = std::numeric_limits<double>::min();
    if (!(w > 0.0 && Y > 0.0 && dD > 0.0)
        || !(std::isfinite(w) && std::isfinite(Y) && std::isfinite(dD))
        || (std::isfinite(partial) && partial >= tiny
            && std::isfinite(result) && result >= tiny))
        return result;
    int ew, ey, ed;
    const double mw = std::frexp(w, &ew), my = std::frexp(Y, &ey), md = std::frexp(dD, &ed);
    return std::ldexp((mw * my) * md, ew + ey + ed);
}
}  // namespace dmg
