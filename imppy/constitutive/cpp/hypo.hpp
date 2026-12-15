// Lane-local hypoelastic J2 return: consistency solve, stress correction,
// equivalent plastic increment and work density. Damage is evaluated after
// this corrector by the constitutive owner. lane_finish sanitizes and returns
// the deviatoric state with its local validity evidence.
#pragma once
#include <cstdint>
#include <cmath>
#include <limits>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "../../cpp/numerics_cpp/positive_mean.hpp"
#include "j2solve.hpp"
#include "element_operators.hpp"
#include "jc.hpp"

namespace hypo {
using pyfloat::npclip;
using pyfloat::npmax;
using pyfloat::npmin;

// `theta` is null on an athermal run, and then every thermal factor is one --
// the athermal path is not a special case, it is theta ABSENT. `m` is the
// card's exponent, live only when theta is present.
struct Card { const double *A, *B, *n, *C, *cap, *epsdot0, *m, *theta; };
struct Out {
    double *seq, *eqp, *scale, *scale_pre, *dep, *work, *yield_el, *s_new;
    bool* mask;
    std::int64_t* ev;        // per lane: ev[2 i] = 1 on a non-finite ep_new; ev[2 i + 1] = bits 1 scale, 2 eqp non-finite on an active lane
};

inline void lane_return(size_t i, const double* seq, const double* eqp,
                        const double* mu, const bool* allow, const Card& c, double dt, bool use_rate,
                        Out& o, bool& failed, double& dep_i) noexcept {
    double v_seq = npmax(seq[i], 0.0);
    double v_eqp = npmax(eqp[i], 0.0);
    double v_scale = 1.0;
    const double denom_const = 3.0 * mu[i];
    const bool has_th = c.theta != nullptr;
    const double th_i = has_th ? c.theta[i] : 0.0;
    const double m_i = (c.m != nullptr) ? c.m[i] : 0.0;
    const double yield_el = jc::sigma(v_eqp, false, 0.0, has_th, th_i,
                                      c.A[i], c.B[i], c.n[i], c.C[i], m_i, c.cap[i]);
    const bool invalid_yield=!std::isfinite(yield_el) || yield_el<0.;
    const bool valid_history=std::isfinite(eqp[i]) && eqp[i]>=0.;
    // The existing active-lane evidence survives even when NaN yield makes
    // the elastic/plastic comparison false; forensic fallback stays below.
    if(invalid_yield && valid_history) v_scale=std::numeric_limits<double>::quiet_NaN();
    const bool mask = !invalid_yield && (v_seq > yield_el * (1.0 + 1e-10)) && std::isfinite(v_seq) && std::isfinite(v_eqp) && allow[i];
    o.ev[2 * i] = 0; o.ev[2 * i + 1] = valid_history ? 0 : 2;
    o.dep[i] = 0.0; o.work[i] = 0.0; o.yield_el[i] = yield_el;
    failed = false; dep_i = 0.0;
    if (mask) {
        const double seq_pl = v_seq;  // the plastic mask proves positive finite stress
        const double ep_pl = v_eqp;
        const double y_pl = yield_el;
        const double denom_pl = denom_const;
        const double C_pl = use_rate ? c.C[i] : 0.0;
        const double cap_pl = c.cap[i];
        const double e0 = c.epsdot0[i];
        const double gmax = seq_pl / denom_pl;
        j2::Lane L{seq_pl, denom_pl, gmax, ep_pl, y_pl, dt, c.A[i], c.B[i], c.n[i], C_pl, cap_pl, e0,
                   use_rate, false, 0.0, has_th, th_i, m_i};
        j2::Result r = j2::solve_linear(L);
        failed = r.failed;
        double g = r.g;
        double ep_new = ep_pl + g;
        if (!std::isfinite(ep_new)) o.ev[2 * i] = 1;
        // One solved increment controls stress, history, rate and work.
        double sig_new = npmax(seq_pl - denom_pl * g, 0.0);
        const double scale_pl = npclip(sig_new / seq_pl, 0.0, 1.0);
        v_scale = scale_pl;
        const double dep = g;
        v_eqp = npmax(ep_new, 0.0);
        dep_i = dep; o.dep[i] = dep;
        double ln_pd = use_rate ? jc::ln_rate(dep, dt, e0) : 0.0;
        o.work[i] = jc::plast_work(ep_pl, dep, use_rate, ln_pd, has_th, th_i,
                                     c.A[i], c.B[i], c.n[i], C_pl, m_i, cap_pl);
    }
    o.seq[i] = v_seq; o.eqp[i] = v_eqp; o.scale[i] = v_scale; o.scale_pre[i] = v_scale; o.mask[i] = mask;
}

inline void lane_finish(size_t i, size_t n, const double* s_trial, const bool* active, Out& o) noexcept {
    double sc = o.scale[i], eq = o.eqp[i];
    std::int64_t bits = active[i] ? o.ev[2 * i + 1] : 0;
    if (active[i]) {
        if (!std::isfinite(sc)) bits |= 1;
        if (!std::isfinite(eq)) bits |= 2;
    }
    o.ev[2 * i + 1] = bits;
    if (std::isnan(sc) || std::isinf(sc)) sc = 1.0;
    sc = npclip(sc, 0.0, 1.0);
    if (std::isnan(eq)) eq = 0.0;
    if (std::isinf(eq)) eq = eq>0. ? 1e3 : 0.;
    eq = npmax(eq, 0.0);
    o.scale[i] = sc; o.eqp[i] = eq;
    double sn[6];
    for (int k = 0; k < 6; k++) sn[k] = s_trial[size_t(k) * n + i] * sc;
    const double tr_s = (sn[0] + sn[1] + sn[2]) / 3.0;
    sn[0] -= tr_s; sn[1] -= tr_s; sn[2] -= tr_s;
    for (int k = 0; k < 6; k++) o.s_new[size_t(k) * n + i] = sn[k];
}
// B-bar projection: preserve the reference trD * w operand order.
inline double volumetric_mean(const double* pt,const double* pw,std::int64_t lo,std::int64_t hi,const double* pdv=nullptr) {
    auto value=[&](size_t k) { return pdv ? pt[lo+k]-pdv[lo+k] : pt[lo+k]; };
    auto weight=[&](size_t k) { return pw[lo+k]; };
    auto reduce=[&](auto term) {
        return elem::reduce_block_values<1>(lo,hi,[&](std::int64_t k) {
            return std::array<double,1>{term(size_t(k-lo))};
        })[0];
    };
    return numerics::positive_mean(size_t(hi-lo),value,weight,reduce);
}
inline bool volumetric_lane(size_t i,const double* pk,const double* pp,const double* pb,
                            const double* ptb,
                            double* pK,double* pi,double* pn) {
    double K = pk[i];
    pK[i] = K;
    pi[i] = K * ptb[i];
    double pnew = pp[i] + pi[i];
    const bool clamped=pnew < pb[i];
    pn[i] = pyfloat::npmax(pnew, pb[i]);
    return clamped;
}
}  // namespace hypo
