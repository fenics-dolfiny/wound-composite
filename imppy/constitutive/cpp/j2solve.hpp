// Lane-local Johnson-Cook consistency solve for linear or nonlinear q(g).
// Uses a rate-consistent initial guess, safeguarded Newton, backtracking and
// a bracketed fallback. Each lane targets a 1e-10 relative residual, with a
// final 1e-6 contract check. A small proposed increment alone cannot certify
// convergence. The caller supplies q(g) and its derivative.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "jc.hpp"

namespace j2 {
using pyfloat::npclip;
using pyfloat::npmax;
using pyfloat::npmin;

struct Lane {
    double q0, k0, gmax, ep, y0, dt, A, B, n, C, cap, epsdot0;
    bool use_rate, has_offset;
    double g_offset;
    // theta* is FROZEN at T_n for the whole step (staggered-explicit), so
    // term3 is a CONSTANT factor of the residual here and d(term3)/dg is
    // exactly zero. There is deliberately no d_term3 below: that would be the
    // coupled tangent, which is negative past the adiabatic flow-curve maximum
    // and is not taken.
    bool has_theta = false;
    double theta = 0.0, m = 0.0;
};

struct Result { double g; bool failed; double sigma = 0.0; bool has_sigma = false; };   // sigma: jc::sigma at the returned g

template <class Q, class DQ>
inline Result solve(const Lane& L, Q q_fn, DQ dq_fn) noexcept {
    const double sref = npmax(L.q0, L.y0);
    if (!std::isfinite(sref) || sref <= 0.0) return {0.0, true};
    const double seed_thermal = jc::term3_of(L.has_theta, L.theta, L.m);
    const double H0 = seed_thermal == 0.0 ? 0.0 : jc::dsigma(L.ep, L.B, L.n, L.cap) * seed_thermal;
    const double den0 = L.k0 + npmax(H0, 0.0);
    double g = npclip((L.q0 - L.y0) / den0, 0.0, L.gmax);
    // invert the unfloored virgin hardening law rather than taking a
    // Newton step from its singular derivative. This bounds the root when
    // g_H<=cap; otherwise only the caller's gmax is an upper bound.
    if (L.ep == 0.0 && L.B > 0.0 && L.n < 1.0 && seed_thermal > 0.0) {
        double log_h = (std::log(L.q0 / seed_thermal - L.A) - std::log(L.B)) / L.n;
        g = log_h > std::log(L.cap) ? L.gmax : std::exp(npmin(log_h, std::log(L.gmax)));
    }
    if (L.use_rate && L.C > 0.0 && L.y0 > 0.0 && seed_thermal > 0.0) {
        double offset = L.has_offset ? L.g_offset : 0.0;
        double log_rate_bound = jc::log_rate_scale(L.dt, L.epsdot0)
                                + (L.q0 / L.y0 - 1.0) / L.C;
        double rate_bound = std::exp(npmin(log_rate_bound, std::log(L.gmax + offset)));
        g = npmin(g, npmax(rate_bound - offset, 0.0));
    }
    auto tot = [&](double gv) { return L.has_offset ? gv + L.g_offset : gv; };
    double ln_work = 0.0, term1_work = 0.0, power_work = 0.0;
    auto sig_of = [&](double gv) {
        if (L.use_rate) {
            ln_work = jc::ln_rate(tot(gv), L.dt, L.epsdot0);
            return jc::sigma(L.ep + gv, true, ln_work, L.has_theta, L.theta,
                             L.A, L.B, L.n, L.C, L.m, L.cap, term1_work, power_work, &seed_thermal);
        }
        return jc::sigma(L.ep + gv, false, 0.0, L.has_theta, L.theta,
                         L.A, L.B, L.n, L.C, L.m, L.cap, term1_work, power_work, &seed_thermal);
    };
    // The residual f(g) = q(g) - sig_of(g) of the last evaluation, with its ln_work.
    // q and sig_of are pure in g (the multiplicative ray's q captures copies), so an evaluation at the same
    // g -- the same bits -- returns what the call would: the Newton top re-evaluated the line search's
    // accepted trial, and the two final checks re-evaluated the last iterate.
    struct Last { bool valid = false; double g = 0.0, f = 0.0, ln = 0.0, term1 = 0.0, power = 0.0, sig = 0.0; } last;
    auto same_bits = [](double a, double b) {
        std::uint64_t x, y; std::memcpy(&x, &a, sizeof x); std::memcpy(&y, &b, sizeof y); return x == y;
    };
    auto f_eval = [&](double gv) {
        if (last.valid && same_bits(last.g, gv)) { ln_work = last.ln; term1_work = last.term1; power_work = last.power; return last.f; }
        const double sv = sig_of(gv);
        const double fv = q_fn(gv) - sv;
        last.valid = true; last.g = gv; last.f = fv; last.ln = ln_work; last.term1 = term1_work; last.power = power_work; last.sig = sv;
        return fv;
    };
    const double tol_lane = 1e-10, tol_contract = 1e-6;
    for (int it = 0; it < 25; it++) {
        double ep_new = L.ep + g;
        double f = f_eval(g);
        double res = std::fabs(f) / sref;
        if (res <= tol_lane) break;
        // term1 = A + B min(max(ep_new, 0), cap)^n: jc::sigma formed it at this g in f_eval, the same bits;
        // and the power in it, from which the slope is formed (jc::dsigma's own bits, without its pow)
        double term1 = term1_work;
        double d_term1 = jc::dsigma_from_power(ep_new, L.B, L.n, L.cap, power_work);
        double term2;
        if (L.use_rate) {
            term2 = 1.0 + L.C * ln_work;
            term2 = npmax(term2, 1.0);
        } else { term2 = 1.0; }
        // constant in g: see Lane::has_theta -- no d_term3 term exists
        const double term3 = seed_thermal;
        double H_total = term3 == 0.0 ? 0.0 : (d_term1 * term2 * term3)
                        + (L.use_rate ? jc::rate_tangent(term1, L.C, tot(g), ln_work > 0.0, term3) : 0.0);
        double df = dq_fn(g) - H_total;
        double delta = (std::isfinite(df) && df != 0.0) ? f / df : 0.0;
        // no increment exit: the lane stops on its residual alone (above), or at the iteration cap
        double g_old = g, res0 = res, ls = 1.0;
        bool accepted = false;
        for (int k = 0; k < 3; k++) {
            double g_trial = npclip(g_old - ls * delta, 0.0, L.gmax);
            double f_try = f_eval(g_trial);
            double res1 = std::fabs(f_try) / sref;
            if (std::isfinite(res1) && res1 <= res0) { g = g_trial; accepted = true; break; }
            ls *= 0.5;
        }
        if (!accepted) {
            double g_clip = npclip(g_old - delta, 0.0, L.gmax);
            double g_mid = 0.5 * (g_old + g_clip);
            double f_mid = f_eval(g_mid);
            double resm = std::fabs(f_mid) / sref;
            if (std::isfinite(resm) && resm < res0) g = g_mid;
        }
    }
    double f_fin = f_eval(g);
    bool nc = !std::isfinite(f_fin) || (std::fabs(f_fin) / sref > tol_lane);   // the target, as the loop judges it
    if (nc) {
        double lo = 0.0, hi = L.gmax;
        double f_lo = f_eval(lo), f_hi = f_eval(hi);
        bool ok = std::isfinite(f_lo) && (f_lo > 0.0) && std::isfinite(f_hi) && (f_hi <= 0.0);
        for (int b = 0; b < 2000; b++) {
            double mid = 0.5 * (lo + hi);
            if (mid == lo || mid == hi) break;     // the bracket stalled: adjacent floats
            double fm = f_eval(mid);
            ok = ok && std::isfinite(fm);
            // Both the stress residual and the plastic increment are resolved.
            // Relative width uses hi, not gmax: a small root in a large
            // bracket still needs relative strain accuracy. Division avoids
            // underflow in tol_lane*hi. Retain adjacent-float fallback when
            // rounding prevents the residual target from being reached.
            if (ok && std::fabs(fm) / sref <= tol_lane
                   && (hi - lo) / hi <= tol_lane) {
                lo = hi = mid;
                break;
            }
            bool pos = fm > 0.0;
            if (pos) lo = mid; else hi = mid;
        }
        if (ok) g = 0.5 * (lo + hi);
    }
    double f_chk = f_eval(g);
    Result r;
    r.g = g;
    r.failed = !std::isfinite(f_chk) || (std::fabs(f_chk) / sref > tol_contract);
    r.sigma = last.sig; r.has_sigma = last.valid && same_bits(last.g, g);   // f_chk was the evaluation at g
    return r;
}
// Linear trial stress q(g)=q0-k0*g, used by the hypoelastic return.
inline Result solve_linear(const Lane& L) noexcept {
    return solve(L, [&](double gv) { return L.q0 - L.k0 * gv; },
                    [&](double) { return -L.k0; });
}

inline std::string failure_message(std::int64_t count) {
    return "J2 consistency solve failed on " + std::to_string(count) +
           " lane(s) after bisection. The final residual is nonfinite or exceeds tolerance.";
}
}  // namespace j2
