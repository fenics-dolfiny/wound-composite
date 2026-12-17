// The erosion and deletion path's per-step lane numerics on ONE lane, operation for operation:
// the collapse policy's point
// test (imppy/fem/gauss_points.collapsed_points), the hypo path's energy density with its degradation
// (imppy/constitutive/energy.strain_energy_points) and the hyper path's (imppy/constitutive/energy.hyper_energy_points). The reductions the
// activity contract's evidence needs (collapse minima, field maxima, counts, element-average
// det F minimum) are formed here with numpy's NaN rules. The transaction itself --
// the deletion's bookkeeping, the mass rebuild, the eroding contact surface -- stays in Python by design.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <initializer_list>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "../../cpp/numerics_cpp/stress_norm.hpp"

namespace ero {
using pyfloat::npclip;
using pyfloat::npmax;
using pyfloat::npmin;


// collapsed_points on one point: the abort's own criterion, fail closed on a non-finite value
inline bool collapsed(double sigma3, double J, double j_abort, double sigma_abort) noexcept {
    return (!std::isfinite(sigma3)) || (sigma3 < sigma_abort) || (!std::isfinite(J)) || (J < j_abort);
}

// strain_energy_points on one point: W_vol = p^2 / (2K), W_dev = s:s / (4 mu); with the degradation d and its
// element mean dbar the damaged density d W_dev + dbar W_vol+ + W_vol-; times the reference weight and J
struct ScaledEnergy { double mantissa; int exponent; };
inline ScaledEnergy scaled_square_energy(double stress, double modulus, double coefficient,
                                   double w, double mgp, double J, double degradation) noexcept {
    int es, em;
    double s = std::frexp(stress, &es), m = std::frexp(modulus, &em);
    double value = coefficient*s*s/m;
    int exponent = 2*es-em;
    const double factors[] = {w,mgp,J,degradation};
    for (double factor : factors) {
        int ef;
        value *= std::frexp(factor,&ef);
        exponent += ef;
    }
    int power;
    value=std::frexp(value,&power);
    return {value,exponent+power};
}

// Keep the exponent arithmetic out of the packed ordinary-state loop. It is
// reached only after a genuine intermediate floating-point range loss.
[[gnu::noinline,gnu::cold]] inline double hypo_energy_scaled(
        double w, double p, double s11, double s22, double s33, double s12, double s23, double s13,
        double kappa, double mu, double mgp, double Jw, bool has_d, double d, double dbar) noexcept {
    const double db = has_d && p > 0.0 ? dbar : 1.0, dd = has_d ? d : 1.0;
    const ScaledEnergy terms[] = {scaled_square_energy(p,kappa,.5,w,mgp,Jw,db),
        scaled_square_energy(s11,mu,.25,w,mgp,Jw,dd),scaled_square_energy(s22,mu,.25,w,mgp,Jw,dd),
        scaled_square_energy(s33,mu,.25,w,mgp,Jw,dd),scaled_square_energy(s12,mu,.5,w,mgp,Jw,dd),
        scaled_square_energy(s23,mu,.5,w,mgp,Jw,dd),scaled_square_energy(s13,mu,.5,w,mgp,Jw,dd)};
    int largest = std::numeric_limits<int>::min();
    for (auto term : terms) if (term.mantissa != 0.0) largest = std::max(largest,term.exponent);
    if (largest == std::numeric_limits<int>::min()) return 0.0;
    double total=0.0;
    for (auto term : terms) if (term.mantissa != 0.0) total+=std::ldexp(term.mantissa,term.exponent-largest);
    return std::ldexp(total,largest);
}

struct OrdinaryEnergy { double value; bool exceptional; };
inline OrdinaryEnergy hypo_energy_ordinary(double w, double p, double s11, double s22, double s33, double s12, double s23, double s13,
                          double kappa, double mu, double mgp, bool has_J, double J, bool has_d, double d, double dbar) noexcept {
    const double p2=p*p, a=s11*s11, b=s22*s22, c=s33*s33,
        e=s12*s12, f=s23*s23, g=s13*s13;
    const double W_vol = 0.5*p2/kappa;
    const double ss = a+b+c+2.0*(e+f+g);
    const double four_mu=4.0*mu, W_dev=ss/four_mu;
    const double W_vol_plus = p > 0.0 ? W_vol : 0.0;
    const double density=has_d ? d*W_dev+dbar*W_vol_plus+(W_vol-W_vol_plus) : W_vol+W_dev;
    const double W_total=w*density;
    const double Jw=has_J?J:1.0, partial=W_total*mgp, result=partial*Jw;
    const double tiny=std::numeric_limits<double>::min();
    // Bitwise boolean operations evaluate this fixed-size range screen without
    // short-circuit branches or recalculating all seven stress squares.
    const bool small_square = ((p != 0.0) & (p2 < tiny)) | ((s11 != 0.0) & (a < tiny))
        | ((s22 != 0.0) & (b < tiny)) | ((s33 != 0.0) & (c < tiny))
        | ((s12 != 0.0) & (e < tiny)) | ((s23 != 0.0) & (f < tiny)) | ((s13 != 0.0) & (g < tiny));
    const bool loaded=(p != 0.0) | (s11 != 0.0) | (s22 != 0.0) | (s33 != 0.0)
        | (s12 != 0.0) | (s23 != 0.0) | (s13 != 0.0);
    const bool exceptional = !std::isfinite(result) | !std::isfinite(four_mu) | small_square
        | ((density > 0.0) & (density < tiny))
        | ((W_total > 0.0) & (W_total < tiny)) | ((partial > 0.0) & (partial < tiny))
        | ((result == 0.0) & loaded);
    return {w == 0.0 ? 0.0 : result, static_cast<bool>((w != 0.0) & exceptional)};
}

// hyper_energy_points on one point: the Lagrangian density of the last multiplicative update against the
// reference weight, damaged as d W_dev + dbar U+ + U- when the degradation is given
inline ScaledEnergy scaled_linear_energy(double density, double w, double mgp,
                                         double degradation=1.) noexcept {
    int exponent;
    double value=std::frexp(density,&exponent);
    for (double factor : {w,mgp,degradation}) {
        int power;
        value*=std::frexp(factor,&power);
        exponent+=power;
    }
    int power;
    value=std::frexp(value,&power);
    return {value,exponent+power};
}

inline ScaledEnergy add_scaled_energy(ScaledEnergy a, ScaledEnergy b) noexcept {
    if (a.mantissa==0.) return b;
    if (b.mantissa==0.) return a;
    const int common=std::max(a.exponent,b.exponent);
    int power;
    const double value=std::frexp(std::ldexp(a.mantissa,a.exponent-common)
                                 +std::ldexp(b.mantissa,b.exponent-common),&power);
    return {value,common+power};
}

[[gnu::noinline,gnu::cold]] inline double hyper_energy_scaled(
        double w, double mgp, double w_ref, double w_dev, double u_plus, double u_minus,
        bool has_d, double d, double dbar) noexcept {
    auto total=has_d ? scaled_linear_energy(w_dev,w,mgp,d) : scaled_linear_energy(w_ref,w,mgp);
    if (has_d) {
        total=add_scaled_energy(total,scaled_linear_energy(u_plus,w,mgp,dbar));
        total=add_scaled_energy(total,scaled_linear_energy(u_minus,w,mgp));
    }
    return std::ldexp(total.mantissa,total.exponent);
}

inline double hyper_energy(double w, double mgp, double w_ref, double w_dev, double u_plus, double u_minus,
                           bool has_d, double d, double dbar) noexcept {
    if (w==0.) return 0.;
    const double dev=has_d ? d*w_dev : 0.,plus=has_d ? dbar*u_plus : 0.;
    const double dens=has_d ? dev+plus+u_minus : w_ref;
    const double partial=w*dens,result=partial*mgp,tiny=std::numeric_limits<double>::min();
    const bool recover=(has_d && ((d!=0. && w_dev!=0. && std::abs(dev)<tiny)
                                  || (dbar!=0. && u_plus!=0. && std::abs(plus)<tiny)))
        || !std::isfinite(dens) || !std::isfinite(partial) || !std::isfinite(result)
        || (dens!=0. && std::abs(partial)<tiny)
        || (partial!=0. && mgp!=0. && std::abs(result)<tiny);
    return recover ? hyper_energy_scaled(w,mgp,w_ref,w_dev,u_plus,u_minus,has_d,d,dbar) : result;
}

// Rank-local evidence only. The distributed owner reduces these records globally.
// Built-in OpenMP extrema initialize private copies with finite limits. These
// reductions preserve NumPy's +/- infinity identity, including empty selections.
// An extremum carries its first lane index: the combiner prefers the lower index on an exact tie (+0.0 == -0.0
// included), so the result is the serial loop's first extremum in lane order for any team size, chunking and
// combine order. The in-thread updates stay strict (the first occurrence inside a chunk). The index EroArg::past
// lies beyond every lane, so the initializer never wins a tie against a lane.
struct EroArg { double v; size_t i; static constexpr size_t past = SIZE_MAX; };
#pragma omp declare reduction(ero_min : EroArg : omp_out = (omp_in.v < omp_out.v || (omp_in.v == omp_out.v && omp_in.i < omp_out.i)) ? omp_in : omp_out) initializer(omp_priv = EroArg{INFINITY, SIZE_MAX})
#pragma omp declare reduction(ero_max : EroArg : omp_out = (omp_in.v > omp_out.v || (omp_in.v == omp_out.v && omp_in.i < omp_out.i)) ? omp_in : omp_out) initializer(omp_priv = EroArg{-INFINITY, SIZE_MAX})
struct JMinimum { double minimum; std::int64_t count; };
inline JMinimum element_J_min_parts(const double* pa,const double* pv,const double* pj,
                                    size_t n,int threads,std::int64_t omp_min) {
    size_t lo=0,hi=n;
    EroArg mn{INFINITY, EroArg::past}; std::int64_t cnt = 0; bool invalid = false;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(ero_min:mn) reduction(+:cnt) reduction(|:invalid) if (std::int64_t(hi - lo) >= omp_min)
    for (size_t i = lo; i < hi; i++) {
        if (!std::isfinite(pa[i])) { invalid = true; continue; }
        if (pa[i] > 0.0) {
            cnt += 1;
            if (!(std::isfinite(pv[i]) && pv[i] > 0.0 && std::isfinite(pj[i]))) {
                invalid = true; continue;
            }
            const double q = pj[i] / pv[i];
            if (!std::isfinite(q)) invalid = true; else if (q < mn.v) mn = EroArg{q, i};
        }
    }
    // Carry worker failure through the owner's existing MIN collective.
    return {invalid ? -INFINITY : mn.v, cnt};
}
struct CollapseEvidence { double sigma_min, J_min; std::int64_t count; };
inline CollapseEvidence collapse_evidence(const double* ps,const double* pJ,const bool* pex,
                                          bool has_ex,size_t n,int threads,std::int64_t omp_min) {
    size_t lo=0,hi=n;
    EroArg smin{INFINITY, EroArg::past}, jmin{INFINITY, EroArg::past}; bool s_bad = false, j_bad = false; std::int64_t cnt = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(ero_min:smin,jmin) reduction(|:s_bad,j_bad) reduction(+:cnt) if (std::int64_t(hi - lo) >= omp_min)
    for (size_t i = lo; i < hi; i++) {
        if (has_ex && !pex[i]) continue;
        cnt += 1;
        if (!std::isfinite(ps[i])) s_bad = true; else if (ps[i] < smin.v) smin = EroArg{ps[i], i};
        if (!std::isfinite(pJ[i])) j_bad = true; else if (pJ[i] < jmin.v) jmin = EroArg{pJ[i], i};
    }
    return {s_bad ? 0.0 : smin.v, j_bad ? -INFINITY : jmin.v, cnt};
}
struct ExistingFieldStats { double vm_max, eqp_max; std::int64_t count; };
inline ExistingFieldStats existing_field_stats(const bool* pex,const double* p11,const double* p22,
                                               const double* p33,const double* p12,const double* p23,
                                               const double* p13,const double* pe,size_t n,
                                               int threads,std::int64_t omp_min) {
    size_t lo=0,hi=n;
    EroArg ssmax{-INFINITY, EroArg::past}, emax{-INFINITY, EroArg::past}, recovered{0., EroArg::past};
    bool ss_nan = false, e_nan = false; std::int64_t cnt = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(ero_max:ssmax,emax,recovered) reduction(|:ss_nan,e_nan) reduction(+:cnt) if (std::int64_t(hi - lo) >= omp_min)
    for (size_t i = lo; i < hi; i++) {
        if (!pex[i]) continue;
        cnt += 1;
        const double ss = (p11[i] * p11[i] + p22[i] * p22[i] + p33[i] * p33[i] + 2.0 * (p12[i] * p12[i] + p23[i] * p23[i] + p13[i] * p13[i]));
        const double tensor[9]={p11[i],p12[i],p13[i],p12[i],p22[i],p23[i],p13[i],p23[i],p33[i]};
        bool finite=true;for(double value:tensor)finite=finite&&std::isfinite(value);
        const double square=1.5*ss;
        if(finite&&(square<std::numeric_limits<double>::min()||!std::isfinite(square))) {
            const double r = numerics::von_mises_from_square(tensor,square);
            if (r > recovered.v) recovered = EroArg{r, i};     // == std::max(recovered, r): the old value on a tie or a NaN
        } else if (std::isnan(ss)) ss_nan = true; else if (ss > ssmax.v) ssmax = EroArg{ss, i};
        if (std::isnan(pe[i])) e_nan = true; else if (pe[i] > emax.v) emax = EroArg{pe[i], i};
    }
    const double vm = ss_nan ? NAN : cnt ? std::max(recovered.v,ssmax.v>=0.?std::sqrt(1.5*ssmax.v):0.) : 0.;
    const double em = cnt ? (e_nan ? NAN : emax.v) : 0.0;
    return {vm, em, cnt};
}
struct ValidityCounts { std::int64_t beyond, existing; };
inline ValidityCounts beyond_validity_parts(const bool* pex,const double* pJ,double j_min,
                                            size_t n,int threads,std::int64_t omp_min) {
    size_t lo=0,hi=n;
    std::int64_t nb = 0, ne = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:nb,ne) if (std::int64_t(hi - lo) >= omp_min)
    for (size_t i = lo; i < hi; i++) { if (pex[i]) { ne += 1; if (pJ[i] < j_min) nb += 1; } }
    return {nb, ne};
}
inline void elements_with_points(const bool* pm,const std::int64_t* pe,size_t n,std::int64_t n_el,bool* po) {
    for (std::int64_t e=0;e<n_el;++e) po[e]=false;
    for (size_t i=0;i<n;++i) if (pm[i]) po[pe[i]]=true;
}
}  // namespace ero
