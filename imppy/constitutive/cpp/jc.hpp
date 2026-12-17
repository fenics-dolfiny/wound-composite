// Lane-local Johnson-Cook strength, rate and thermal factors.
// Scalar expressions implement the same material equations as
// imppy/constitutive/johnson_cook.py and plastic_return.py. The array bindings
// dispatch these functions over independent material points.
#pragma once
#include <cmath>
#include <limits>
#include <initializer_list>
#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace jc {
using pyfloat::npclip;
using pyfloat::npmax;
using pyfloat::npmin;

// Exceptional prod(factors)*x^exponent on admitted positive finite inputs.
// Match the reference's mantissa/exponent grouping and log2(x) evaluation.
inline double positive_power_product(double x,double exponent,
                                     std::initializer_list<double> factors) noexcept {
    double mantissa=.5; int shift=1;
    for(double factor:factors) {
        int power,renormalize;
        mantissa*=std::frexp(factor,&power);
        mantissa=std::frexp(mantissa,&renormalize);
        shift+=power+renormalize;
    }
    const double power=exponent*std::log2(x),total=power+shift;
    if(total>1025.) return std::numeric_limits<double>::infinity();
    if(total< -1076.) return 0.;
    const double integral=std::floor(power);
    return std::scalbn(mantissa*std::exp2(power-integral),shift+int(integral));
}

// The thermal factor of jc_sigma_vec / jc_plastic_work_vec on one lane:
// term3 = 1                       when theta is absent (an athermal run)
// term3 = 1                       on an m == 0 lane, per material
// term3 = 1 - clip(theta,0,1)^m   otherwise
// The m == 0 branch is NOT cosmetic and mirrors the reference exactly: without
// it 1 - theta^0 = 0 would give a card declared athermal by construction
// zero strength even at the reference temperature, including mixed-body
// runs whose other material is thermally active.
inline double term3_of(bool has_theta, double theta, double m) {
    if (!has_theta) return 1.0;
    if (m == 0.0) return 1.0;
    const double tc=npclip(theta, 0.0, 1.0),power=std::pow(tc,m);
    // The complement amplifies the rounded power by power/(1-power).
    if(power>=0.5 && std::isfinite(m) && m>0.0 && tc>0.0 && tc<1.0)
        return -std::expm1(m*std::log(tc));
    return 1.0-power;
}

inline bool compound_valid(double ep,double A,double B,double n,double C,double cap,
                           double ln_rate,bool has_theta,double theta,double m,double thermal) noexcept {
    return std::isfinite(ep)&&ep>=0.&&std::isfinite(A)&&A>=0.&&std::isfinite(B)&&B>=0.
        &&std::isfinite(n)&&n>0.&&std::isfinite(C)&&C>=0.&&cap>0.&&!std::isnan(cap)
        &&std::isfinite(ln_rate)&&std::isfinite(thermal)&&thermal>=0.&&thermal<=1.
        &&(!has_theta||(std::isfinite(theta)&&theta>=0.&&theta<=1.&&std::isfinite(m)&&m>=0.));
}
inline bool thermal_underflow(bool has_theta,double theta,double m,double thermal) noexcept {
    return has_theta&&std::isfinite(theta)&&theta>0.&&theta<1.&&std::isfinite(m)&&m>0.
        &&thermal<std::numeric_limits<double>::min();
}
inline double compound_sigma(double ep,double A,double B,double n,double C,double cap,double ln_rate,
                             bool has_theta,double theta,double m,double thermal,double power) noexcept;

// jc_sigma_vec(ep, ln_eps=None|array, theta=None|array, A, B, n, C, m, cap) on one lane; term1 (the strain
// hardening factor A + B ep_eff^n) and the power ep_eff^n itself are returned through the last arguments for a
// caller that needs them too (the power feeds dsigma_from_power).
inline double sigma(double ep, bool has_ln, double ln_eps, bool has_theta, double theta,
                    double A, double B, double n, double C, double m, double cap, double& term1_out, double& power_out,
                    const double* frozen_thermal = nullptr) {
    double ep_eff = npmin(npmax(ep, 0.0), cap);
    const double power = B==0. && std::isfinite(ep_eff) && std::isfinite(n) && n>0.
        ? 1. : std::pow(ep_eff, n);
    double hardening=B*power;
    const double tiny=std::numeric_limits<double>::min();
    if(std::isfinite(ep_eff) && ep_eff>0. && std::isfinite(B) && B>0.
       && std::isfinite(n) && n>0.
       && (power<tiny || !std::isfinite(power) || hardening<tiny || !std::isfinite(hardening)))
        hardening=positive_power_product(ep_eff,n,{B});
    double term1 = A + hardening;
    term1_out = term1; power_out = power;
    double term2 = 1.0;
    if (has_ln) {
        term2 = 1.0 + C * ln_eps;
        term2 = npmax(term2, 1.0);
    }
    // A consistency solve can supply its already evaluated, frozen factor.
    // Keep theta,m available to the exceptional-range reconstruction below.
    double term3 = frozen_thermal ? *frozen_thermal : term3_of(has_theta, theta, m);
    const double result=term1*term2*term3;
    if((!std::isfinite(result)||!std::isfinite(term1)||!std::isfinite(term2)
          ||(term1<tiny&&(A>0.||(B>0.&&ep>0.)))||(std::fabs(result)<tiny&&term1>0.)
          ||thermal_underflow(has_theta,theta,m,term3))
        &&compound_valid(ep,A,B,n,C,cap,has_ln?ln_eps:0.,has_theta,theta,m,term3))
        return compound_sigma(ep,A,B,n,C,cap,has_ln?ln_eps:0.,has_theta,theta,m,term3,power);
    return result;
}
inline double sigma(double ep, bool has_ln, double ln_eps, bool has_theta, double theta,
                    double A, double B, double n, double C, double m, double cap, double& term1_out) {
    double power;
    return sigma(ep, has_ln, ln_eps, has_theta, theta, A, B, n, C, m, cap, term1_out, power);
}
inline double sigma(double ep, bool has_ln, double ln_eps, bool has_theta, double theta,
                    double A, double B, double n, double C, double m, double cap) {
    double term1;
    return sigma(ep, has_ln, ln_eps, has_theta, theta, A, B, n, C, m, cap, term1);
}

// Right derivative at virgin strain, including its true singularity for
// 0<n<1 and B>0. B=0 is exactly zero, never 0*infinity.
inline double dsigma_from_power(double ep, double B, double n, double cap, double power) {
    double ep_eff = npmax(ep, 0.0);
    if (ep < 0.0 || ep_eff >= cap || B == 0.0) return 0.0;
    if (ep_eff == 0.0)
        return n < 1.0 ? std::numeric_limits<double>::infinity() : n == 1.0 ? B : 0.0;
    const double x=npmin(ep_eff,cap),quotient=power/x,coefficient=B*n;
    double dsig = coefficient * quotient;
    const double tiny=std::numeric_limits<double>::min();
    if(std::isfinite(x) && x>0. && std::isfinite(B) && B>0. && std::isfinite(n) && n>0.
       && (power<tiny || !std::isfinite(power) || quotient<tiny || !std::isfinite(quotient)
           || coefficient<tiny || !std::isfinite(coefficient) || dsig<tiny || !std::isfinite(dsig)))
        dsig=positive_power_product(x,n-1.,{B,n});
    return dsig;
}
inline double dsigma(double ep, double B, double n, double cap) {
    return dsigma_from_power(ep, B, n, cap, std::pow(npmin(npmax(ep, 0.0), cap), n));
}

struct WorkScale { double mantissa; int exponent; };
inline WorkScale work_product(std::initializer_list<double> factors) noexcept {
    double value=.5; int exponent=1;
    for(double factor:factors) {
        if(factor==0.) return {0.,0};
        if(!std::isfinite(factor)) return {factor,0};
        int power; value*=std::frexp(factor,&power); exponent+=power;
        value=std::frexp(value,&power); exponent+=power;
    }
    return {value,exponent};
}
inline WorkScale work_add(WorkScale a,WorkScale b) noexcept {
    if(a.mantissa==0.) return b;
    if(b.mantissa==0.) return a;
    if(!std::isfinite(a.mantissa)||!std::isfinite(b.mantissa)) return {std::numeric_limits<double>::infinity(),0};
    if(a.exponent<b.exponent) {const auto old=a;a=b;b=old;}
    const int difference=b.exponent-a.exponent;
    const double small=difference<std::numeric_limits<double>::min_exponent-std::numeric_limits<double>::digits-1
        ?0.:std::ldexp(b.mantissa,difference);
    int power;const double value=std::frexp(a.mantissa+small,&power);
    return {value,a.exponent+power};
}
inline WorkScale thermal_scale(double thermal,bool has_theta,double theta,double m) noexcept {
    // The expm1 correction relative to m*|log(theta)| is below the normal
    // underflow scale here, hence far below binary64 relative precision.
    return thermal_underflow(has_theta,theta,m,thermal)
        ?work_product({m,-std::log(theta)}):work_product({thermal});
}
inline WorkScale common_scale(double C,double ln_rate,WorkScale thermal) noexcept {
    const auto rate=C>0.&&ln_rate>0.?work_add(work_product({C,ln_rate}),work_product({1.})):work_product({1.});
    auto common=work_product({rate.mantissa,thermal.mantissa});
    common.exponent+=rate.exponent+thermal.exponent;
    return common;
}
inline double work_log_integral(double ep,double length,double n) noexcept {
    const double p=n+1.;
    if(ep==0.) return p*std::log(length)-std::log(p);
    const double ratio=length/ep;
    const double delta=std::isfinite(ratio)?std::log1p(ratio):std::log(length)-std::log(ep)+std::log1p(ep/length);
    const double z=p*delta;
    if(z<=.5) {
        const double quotient=z!=0.?std::expm1(z)/z:1.,correction=ratio!=0.?delta/ratio:1.;
        return std::log(length)+n*std::log(ep)+std::log(quotient)+std::log(correction);
    }
    const double end_log=std::log(npmax(ep,length))+std::log1p(npmin(ep,length)/npmax(ep,length));
    return p*end_log+std::log(-std::expm1(-z))-std::log(p);
}
inline WorkScale work_log_product(double log_value,WorkScale prefactor) noexcept {
    if(prefactor.mantissa==0.) return prefactor;
    const double log2=std::log(2.),combined=log_value+std::log(prefactor.mantissa);
    const double full=combined+prefactor.exponent*log2;
    if(std::isnan(combined)||std::isnan(full)) return {std::numeric_limits<double>::quiet_NaN(),0};
    if(full>std::log(std::numeric_limits<double>::max())+log2) return {std::numeric_limits<double>::infinity(),0};
    if(full<(std::numeric_limits<double>::min_exponent-2*std::numeric_limits<double>::digits-3)*log2) return {0.,0};
    const int exponent=int(std::floor(combined/log2));
    int power;const double mantissa=std::frexp(std::exp(combined-exponent*log2),&power);
    return {mantissa,prefactor.exponent+exponent+power};
}
inline double compound_sigma(double ep,double A,double B,double n,double C,double cap,double ln_rate,
                             bool has_theta,double theta,double m,double thermal,double power) noexcept {
    const auto common=common_scale(C,ln_rate,thermal_scale(thermal,has_theta,theta,m));
    if(common.mantissa==0.) return 0.;
    auto total=work_product({A,common.mantissa});total.exponent+=common.exponent;
    const double x=npmin(ep,cap);
    if(B>0.&&x>0.) {
        auto pref=work_product({B,common.mantissa});pref.exponent+=common.exponent;
        WorkScale hard;
        if(std::isfinite(power)&&power>=std::numeric_limits<double>::min()) {
            hard=work_product({pref.mantissa,power});hard.exponent+=pref.exponent;
        } else hard=work_log_product(n*std::log(x),pref);
        total=work_add(total,hard);
    }
    return std::ldexp(total.mantissa,total.exponent);
}
inline double work_scaled(double ep,double dep,double A,double B,double n,double C,double cap,double ln_rate,
                          WorkScale thermal) noexcept {
    if(dep==0.) return 0.;
    auto common=common_scale(C,ln_rate,thermal);
    if(common.mantissa==0.) return 0.;
    auto total=work_product({A,dep,common.mantissa});total.exponent+=common.exponent;
    if(B>0.) {
        auto pref=work_product({B,common.mantissa});pref.exponent+=common.exponent;
        const double length=npmin(dep,npmax(cap-ep,0.)),tail=dep-length;
        if(length>0.) total=work_add(total,work_log_product(work_log_integral(ep,length,n),pref));
        if(tail>0.) total=work_add(total,work_log_product(std::log(tail)+n*std::log(cap),pref));
    }
    return std::ldexp(total.mantissa,total.exponent);
}

// jc_plastic_work_vec(ep_old, dep, ln_eps=None|array, theta=None, A, B, n, C, m, cap) on one lane.
inline double plast_work(double ep_old, double dep_in, bool has_ln, double ln_eps,
                           bool has_theta, double theta,
                           double A, double B, double n, double C, double m, double cap) {
    double ep0 = npmax(ep_old, 0.0);
    double dep = npmax(dep_in, 0.0);
    double mid_len = npmin(dep, npmax(cap - ep0, 0.0));
    double p = n + 1.0;
    // Stable divided difference, mirrored by the array reference.
    double base = (mid_len > 0.0 && ep0 > 0.0) ? ep0 : 1.0;
    double ratio = mid_len / base;
    double denominator = p * ratio;
    double exponent = p * std::log1p(ratio);
    double quotient = std::expm1(exponent) / ((denominator > 0.0) ? denominator : 1.0);
    quotient = (denominator > 0.0) ? quotient : 1.0;
    double hard_mid = mid_len * std::pow(base, n) * quotient;
    if (exponent > .5)
        hard_mid = (std::pow(base + mid_len, p) - std::pow(base, p)) / p;
    if (ep0 == 0.0) hard_mid = mid_len * std::pow(mid_len > 0.0 ? mid_len : 1.0, n) / p;
    double cap_len = dep - mid_len;
    double cap_term = (cap_len > 0.0) ? cap_len * std::pow((cap_len > 0.0) ? cap : 1.0, n) : 0.0;
    double hard_int = hard_mid + cap_term;
    double rate_fac = has_ln ? npmax(1.0 + C * ln_eps, 1.0) : 1.0;
    double thermal_fac = term3_of(has_theta, theta, m);
    const bool lost_thermal=thermal_underflow(has_theta,theta,m,thermal_fac);
    if(dep==0.||(thermal_fac==0.&&!lost_thermal)||(A==0.&&B==0.)) return 0.;
    const double a_work=A*dep,b_work=B*hard_int;
    const double result=(a_work+b_work)*rate_fac*thermal_fac,tiny=std::numeric_limits<double>::min();
    // NaN strain is evidence, not an empty hardening interval. Preserve the
    // ordinary NaN result instead of reconstructing only A*dep in work_scaled.
    if(std::isnan(ep0)||std::isnan(dep)) return result;
    const bool exceptional=dep>0.&&(!std::isfinite(result)||std::fabs(result)<tiny||lost_thermal
        ||(A>0.&&(a_work<tiny||!std::isfinite(a_work)))
        ||(B>0.&&(hard_int<tiny||!std::isfinite(hard_int)||b_work<tiny||!std::isfinite(b_work))));
    if(!exceptional) return result;
    const auto thermal=compound_valid(ep0,A,B,n,C,cap,has_ln?ln_eps:0.,has_theta,theta,m,thermal_fac)
        ?thermal_scale(thermal_fac,has_theta,theta,m):work_product({thermal_fac});
    return work_scaled(ep0,dep,A,B,n,C,cap,has_ln?ln_eps:0.,thermal);
}

// Honor every positive reference rate. Preserve ordinary normal-product
// arithmetic; binary scaling handles exceptional products and ratios.
inline double log_rate_scale(double dt, double epsdot0) noexcept {
    const double product = dt * epsdot0;
    if (std::isfinite(product) && product >= std::numeric_limits<double>::min()) return std::log(product);
    int ed, ee;
    const double md = std::frexp(dt, &ed), me = std::frexp(epsdot0, &ee);
    return std::log(md * me) + (ed + ee) * std::log(2.0);
}

inline double ln_rate(double g, double dt, double epsdot0) {
    if (!(g > 0.0)) return 0.0;
    const double product = dt * epsdot0;
    if (std::isfinite(product) && product >= std::numeric_limits<double>::min()) {
        const double ratio = g / product;
        if (std::isfinite(ratio)) return std::log(npmax(ratio, 1.0));
    }
    int eg, ed, ee;
    const double mg = std::frexp(g, &eg), md = std::frexp(dt, &ed), me = std::frexp(epsdot0, &ee);
    return npmax(std::log(mg / (md * me)) + (eg - ed - ee) * std::log(2.0), 0.0);
}

inline double rate_tangent(double strength, double C, double g, bool active, double thermal=1.0) noexcept {
    if (!active || !(g > 0.0) || strength == 0.0 || C == 0.0 || thermal == 0.0) return 0.0;
    const double rate = C / g, first = strength * rate, out = first * thermal;
    const double tiny = std::numeric_limits<double>::min();
    if (std::isfinite(rate) && rate >= tiny && std::isfinite(first) && first >= tiny
        && std::isfinite(out) && out >= tiny) return out;
    int es, ec, eg, et;
    const double ms = std::frexp(strength, &es), mc = std::frexp(C, &ec),
                 mg = std::frexp(g, &eg), mt = std::frexp(thermal, &et);
    return std::ldexp(((ms * mc) / mg) * mt, es + ec - eg + et);
}

}  // namespace jc
