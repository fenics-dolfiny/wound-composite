// Lane helpers for imppy/constitutive/multiplicative.py (the `hyper` path).
// Three-term sums use (a0 + a1) + a2; their mean divides by 3. The shared
// matrix sandwich accumulates from zero with j outer and k inner on the
// products (A B) A^T. Eigenbasis contractions accumulate from zero over the
// principal directions. NumPy comparisons require compatible
// contraction and libm dispatch, which depend on its build and host CPU.
// maximum/minimum are pyfloat's.
#pragma once
#include <cmath>
#include <algorithm>
#include <limits>
#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace mult {
using pyfloat::npmax;
using pyfloat::npmin;

inline double sum3(double a, double b, double c) { return (a + b) + c; }

inline double range_product(double coefficient,double a,double b,double c=1.,double denominator=1.) noexcept {
    int ea,eb,ec,ed,ev;
    const double ma=std::frexp(a,&ea),mb=std::frexp(b,&eb),mc=std::frexp(c,&ec),md=std::frexp(denominator,&ed);
    double value=coefficient*ma*mb*mc/md;
    value=std::frexp(value,&ev);
    return std::scalbn(value,ea+eb+ec-ed+ev);
}

inline double energy_product(double result,double modulus,double strain_factor,double coefficient) noexcept {
    if(std::isfinite(modulus)&&std::isfinite(strain_factor)
       &&(!std::isfinite(result)||(std::abs(result)<std::numeric_limits<double>::min()
                                  &&modulus!=0.&&strain_factor!=0.)))
        return range_product(coefficient,modulus,strain_factor);
    return result;
}

inline double sum3_compensated(const double a[3]) {
    const double first=a[0]+a[1], back_first=first-a[0];
    double error=(a[0]-(first-back_first))+(a[1]-back_first);
    const double total=first+a[2], back_total=total-first;
    error+=(first-(total-back_total))+(a[2]-back_total);
    return total+error;
}

// Repair only rounding trace drift in an already mean-free principal state.
// The final extreme subtraction is exact by Sterbenz; the state is isochoric
// before its stress, metric and energy are evaluated (no energy clipping).
inline void isochoric_log_strain(double e[3]) {
    const double trace=sum3_compensated(e);
    if(trace==0. || !std::isfinite(trace)) return;
    const double mean=trace/3.;
    for(int k=0;k<3;++k) e[k]-=mean;
    int lo=0,hi=0;
    for(int k=1;k<3;++k) {
        if(e[k]<e[lo]) lo=k;
        if(e[k]>e[hi]) hi=k;
    }
    if(lo==hi) { e[0]=e[1]=e[2]=0.; return; }
    const int mid=3-lo-hi;
    const int opposite=e[mid]>=0. ? lo : hi, same=e[mid]>=0. ? hi : lo;
    e[opposite]=-(e[same]+e[mid]);
    e[mid]=-(e[lo]+e[hi]);
}

// Same exponential remainder and branch as the Python reference. The small
// polynomial retains the second-order energy; its relative truncation error
// is below 6e-27 at |x|<1e-3.
inline double exp_remainder(double x) {
    if(std::abs(x)<1e-3)
        return x*x*(.5+x*(1./6.+x*(1./24.+x*(1./120.
            +x*(1./720.+x*(1./5040.+x/40320.))))));
    return (std::exp(x)-1.)-x;
}

inline bool small_elastic_state(const double e[3]) {
    return std::max({std::abs(e[0]),std::abs(e[1]),std::abs(e[2])})<1e-4;
}

inline double elastic_energy(const double e[3],double mu,double ibar) {
    if(!small_elastic_state(e)) return energy_product(1.5*mu*(ibar-1.),mu,ibar-1.,1.5);
    double remainder[3];
    for(int k=0;k<3;++k) remainder[k]=exp_remainder(2.*e[k]);
    const double density=2.*sum3_compensated(e)+sum3(remainder[0],remainder[1],remainder[2]);
    return energy_product((.5*mu)*density,mu,density,.5);
}

inline double elastic_release(const double old[3],const double now[3],double mu,
                              double ibar_old,double ibar_new,const double lam2_new[3]) {
    const double difference=ibar_old-ibar_new;
    const bool cancelled=std::abs(difference)<=std::sqrt(std::numeric_limits<double>::epsilon())
        *std::max(std::abs(ibar_old),std::abs(ibar_new));
    if(!small_elastic_state(old)&&!small_elastic_state(now)&&!cancelled)
        return energy_product(1.5*mu*difference,mu,difference,1.5);
    double cross[3];
    for(int k=0;k<3;++k) {
        const double x=2.*now[k], delta=2.*(old[k]-now[k]);
        const double expm1=std::abs(x)<1e-3?x+exp_remainder(x):lam2_new[k]-1.;
        cross[k]=delta*expm1+lam2_new[k]*exp_remainder(delta);
    }
    const double trace=2.*(sum3_compensated(old)-sum3_compensated(now));
    // Actual signed potential difference: no invented passivity/clipping.
    const double density=trace+sum3_compensated(cross);
    return energy_product((.5*mu)*density,mu,density,.5);
}

// principal_stress(e, mu): lam2 = exp(2 e), ibar = mean(lam2), s = mu (lam2 - ibar), q = sqrt(1.5 sum s^2)
inline void principal_stress(const double e[3], double mu, double lam2[3], double& ibar, double s[3], double& q) {
    for (int k = 0; k < 3; k++) lam2[k] = std::exp(2.0 * e[k]);
    ibar = sum3(lam2[0], lam2[1], lam2[2]) / 3.0;
    for (int k = 0; k < 3; k++) s[k] = mu * (lam2[k] - ibar);
    const double square=1.5*sum3(s[0]*s[0],s[1]*s[1],s[2]*s[2]);
    q=std::sqrt(square);
    const double largest=std::max({std::fabs(s[0]),std::fabs(s[1]),std::fabs(s[2])});
    if(std::isfinite(s[0])&&std::isfinite(s[1])&&std::isfinite(s[2])&&largest>0.
       &&(square<std::numeric_limits<double>::min()||!std::isfinite(square))) {
        const double a=s[0]/largest,b=s[1]/largest,c=s[2]/largest;
        q=largest*std::sqrt(1.5*sum3(a*a,b*b,c*c));
    }
}

inline void flow_normal(const double s[3],double q,double N[3]) {
    bool finite=true,exceptional=false,nonzero=false;
    for(int k=0;k<3;++k) {
        const double numerator=1.5*s[k];N[k]=numerator/(q==0.?1.:q);
        finite=finite&&std::isfinite(s[k]);nonzero=nonzero||s[k]!=0.;
        exceptional=exceptional||!std::isfinite(numerator)||(s[k]!=0.&&std::fabs(numerator)<std::numeric_limits<double>::min());
    }
    if(std::isfinite(q)&&q>0.&&finite&&exceptional)
        for(int k=0;k<3;++k) N[k]=(s[k]/q)*1.5;
    if(q==0.&&nonzero) for(int k=0;k<3;++k) N[k]=std::numeric_limits<double>::quiet_NaN();
}

// ray_equivalent_stress(h, e, N, mu, J): the Cauchy von Mises stress after removing h along N
inline double q_of(double h, const double e[3], const double N[3], double mu, double J) {
    double eh[3], lam2[3], s[3], ibar, qt;
    for (int k = 0; k < 3; k++) eh[k] = e[k] - h * N[k];
    principal_stress(eh, mu, lam2, ibar, s, qt);
    return qt / J;
}

// ray_stress_derivative(h, e, N, mu, J): its derivative in h
inline double dq_of(double h, const double e[3], const double N[3], double mu, double J) {
    double eh[3], lam2[3], s[3], ibar, qt;
    for (int k = 0; k < 3; k++) eh[k] = e[k] - h * N[k];
    principal_stress(eh, mu, lam2, ibar, s, qt);
    double dl2[3], ds[3];
    for (int k = 0; k < 3; k++) dl2[k] = -2.0 * N[k] * lam2[k];
    double mdl = sum3(dl2[0], dl2[1], dl2[2]) / 3.0;
    for (int k = 0; k < 3; k++) ds[k] = mu * (dl2[k] - mdl);
    const double prefactor=1.5/(qt==0.?1.:qt);
    double products[3];bool finite=true,lost=false,nonzero=false;
    for(int k=0;k<3;++k) {
        products[k]=s[k]*ds[k];finite=finite&&std::isfinite(s[k])&&std::isfinite(ds[k]);
        lost=lost||!std::isfinite(products[k])||(s[k]!=0.&&ds[k]!=0.&&std::fabs(products[k])<std::numeric_limits<double>::min());
        nonzero=nonzero||s[k]!=0.;
    }
    const double result=prefactor*sum3(products[0],products[1],products[2])/J;
    if(std::isfinite(qt)&&qt>0.&&std::isfinite(J)&&J>0.&&finite
       &&(lost||!std::isfinite(prefactor)||!std::isfinite(result))) {
        const double largest=std::max({std::fabs(ds[0]),std::fabs(ds[1]),std::fabs(ds[2])});
        if(largest==0.) return 0.;
        const double dot=sum3((s[0]/qt)*(ds[0]/largest),(s[1]/qt)*(ds[1]/largest),(s[2]/qt)*(ds[2]/largest));
        int ed,ej;const double md=std::frexp(largest,&ed),mj=std::frexp(J,&ej);
        return std::scalbn((1.5*dot)*(md/mj),ed-ej);
    }
    return qt==0.&&nonzero?std::numeric_limits<double>::quiet_NaN():result;
}

// Bounded ordinary range for a sign-only minimum search. These limits keep
// both this numerator and the original scaled derivative in normal range.
inline bool ray_sign_domain(const double e[3],const double N[3],double mu,double J) noexcept {
    if(!(mu>=0x1p-64 && mu<=0x1p64 && J>=0x1p-32 && J<=0x1p32)) return false;
    for(int k=0;k<3;++k)
        if(!(std::abs(e[k])<=16.) || !(std::abs(N[k])<=2.)
           || (N[k]!=0. && std::abs(N[k])<0x1p-64)) return false;
    return true;
}

// For positive mu,J the derivative's sign is that of
// D=sum_(i<j) (a_i-a_j)(d_i-d_j), a=exp(2(e-hN)), d=-2Na.
// For the same rounded a,d, the pair sum and original deviatoric product
// differ from their exact polynomial by <(2 gamma_5+6 gamma_15)*T,
// T=sum(a)*sum(abs(d)). 512 EPS*T leaves room for computing T itself.
// Cancellation and exceptional arguments retain dq_of's existing authority.
inline double ray_minimum_slope(double h,const double e[3],const double N[3],double mu,double J) noexcept {
    double a[3],d[3];
    for(int k=0;k<3;++k) {
        const double offset=h*N[k],x=e[k]-offset;
        if(!(std::abs(offset)<=16.) || !(std::abs(x)<=16.)) return dq_of(h,e,N,mu,J);
        a[k]=std::exp(2.*x);d[k]=(-2.*N[k])*a[k];
    }
    const double terms[3]={(a[0]-a[1])*(d[0]-d[1]),
                           (a[0]-a[2])*(d[0]-d[2]),
                           (a[1]-a[2])*(d[1]-d[2])};
    const double numerator=sum3(terms[0],terms[1],terms[2]);
    const double scale=sum3(a[0],a[1],a[2])*sum3(std::abs(d[0]),std::abs(d[1]),std::abs(d[2]));
    if(std::abs(numerator)>(512.*std::numeric_limits<double>::epsilon())*scale)
        return numerator<0. ? -1. : 1.;
    return dq_of(h,e,N,mu,J);
}

// Endpoint extrema of each exponential term bound the derivative and
// curvature of q^2*J^2/mu^2. Common positive scaling avoids overflow. This
// mirrors _ray_interval_signs, including its cancellation reserve.
struct RaySigns { bool negative,convex; };
inline RaySigns ray_interval_signs(const double e[3],const double N[3],double lo,double up) {
    double a[3],b[3],lower[3],upper[3],slope[3],scale[3],curve[3],cscale[3];
    double shift=-std::numeric_limits<double>::infinity(),argument_scale=0.;
    for(int k=0;k<3;++k) {
        a[k]=2.*(e[k]-lo*N[k]); b[k]=2.*(e[k]-up*N[k]);
        shift=std::max(shift,std::max(a[k],b[k]));
        argument_scale=std::max(argument_scale,std::abs(e[k])+std::max(std::abs(lo),std::abs(up))*std::abs(N[k]));
    }
    for(int k=0;k<3;++k) {
        a[k]=std::exp(a[k]-shift); b[k]=std::exp(b[k]-shift);
        lower[k]=std::min(a[k]*a[k],b[k]*b[k]); upper[k]=std::max(a[k]*a[k],b[k]*b[k]);
        const double coefficient=-4.*N[k];
        slope[k]=coefficient>0. ? coefficient*upper[k] : coefficient*lower[k];
        scale[k]=std::abs(coefficient)*upper[k];
        curve[k]=16.*(N[k]*N[k])*lower[k]; cscale[k]=16.*(N[k]*N[k])*upper[k];
    }
    double slope_upper=sum3(slope[0],slope[1],slope[2]),slope_scale=sum3(scale[0],scale[1],scale[2]);
    double curvature_lower=sum3(curve[0],curve[1],curve[2]),curvature_scale=sum3(cscale[0],cscale[1],cscale[2]);
    for(int i=0;i<3;++i) for(int j=i+1;j<3;++j) {
        const double pair_lower=std::min(a[i]*a[j],b[i]*b[j]),pair_upper=std::max(a[i]*a[j],b[i]*b[j]);
        const double coefficient=2.*(N[i]+N[j]),curvature=coefficient*coefficient;
        slope_upper+=coefficient>0. ? coefficient*pair_upper : coefficient*pair_lower;
        slope_scale+=std::abs(coefficient)*pair_upper;
        curvature_lower-=curvature*pair_upper; curvature_scale+=curvature*pair_upper;
    }
    const double reserve=(128.*std::numeric_limits<double>::epsilon())*(1.+2.*argument_scale);
    return {slope_upper < -reserve*slope_scale,curvature_lower > reserve*curvature_scale};
}
inline bool first_ray_bracket(const double e[3],const double N[3],double mu,double J,double far,double& lo,double& up) {
    struct Interval { double lo,up; int depth; };
    constexpr int max_depth=48;
    Interval stack[max_depth+1]{{0.,far,0}}; int size=1;
    for(int work=0;work<4096 && size;++work) {
        const auto interval=stack[--size];
        const auto signs=ray_interval_signs(e,N,interval.lo,interval.up);
        if(signs.negative) continue;
        if(signs.convex) {
            const double right=dq_of(interval.up,e,N,mu,J);
            if(!std::isfinite(right)) return false;
            if(right<0.) continue;
            const double left=dq_of(interval.lo,e,N,mu,J);
            if(!std::isfinite(left) || left>0.) return false;
            lo=interval.lo; up=left==0. ? lo : interval.up; return true;
        }
        const double middle=0.5*(interval.lo+interval.up);
        if(interval.depth==max_depth || !(interval.lo<middle && middle<interval.up)) return false;
        stack[size++]={middle,interval.up,interval.depth+1};
        stack[size++]={interval.lo,middle,interval.depth+1};
    }
    return false;
}

// First minimum to floating bracket resolution. Earlier intervals must be
// proved decreasing; unresolved bounded work refuses the lane. Invalid lanes
// never enter growth/bisection, and ordinary convex rays need no scan.
inline void ray_minimiser(const double e[3], const double N[3], double mu, double J, double g_ray, double& h_out, bool& valid) {
    h_out=0.; valid=false;
    if(!std::isfinite(mu) || mu<=0. || !std::isfinite(J) || J<=0. || !std::isfinite(g_ray) || g_ray<=0.) return;
    for(int k=0;k<3;++k) if(!std::isfinite(e[k]) || !std::isfinite(N[k])) return;
    double slope=dq_of(0.,e,N,mu,J);
    if(!std::isfinite(slope) || slope>=0.) return;
    double lo=0.,up=2.*g_ray,far_slope=dq_of(up,e,N,mu,J);
    for(int it=0;it<2 && std::isfinite(far_slope) && far_slope<=0.;++it) {
        up*=2.; far_slope=dq_of(up,e,N,mu,J);
    }
    if(!std::isfinite(up) || !std::isfinite(far_slope)) return;
    if(ray_interval_signs(e,N,lo,up).convex) {
        if(far_slope<0.) return;
    } else if(!first_ray_bracket(e,N,mu,J,up,lo,up)) return;
    const bool sign_only=ray_sign_domain(e,N,mu,J);
    for(int it=0;it<45 && lo<up;++it) {
        const double middle=0.5*(lo+up);
        slope=sign_only ? ray_minimum_slope(middle,e,N,mu,J) : dq_of(middle,e,N,mu,J);
        if(!std::isfinite(slope)) return;
        if(slope<0.) lo=middle; else up=middle;
    }
    h_out=0.5*(lo+up); valid=true;
}

// volumetric_law(kappa, Jv, j_c): p, U and the continuation flag
inline void volumetric(double kappa, double Jv, double j_c, double& p, double& U, bool& below) {
    double Jc = npmax(Jv, j_c);
    double lnJ = std::log(Jc);
    const double numerator=kappa*lnJ;
    p = numerator / Jc;
    if(std::isfinite(kappa)&&std::isfinite(lnJ)&&std::isfinite(Jc)&&Jc>0.
       &&(!std::isfinite(numerator)||!std::isfinite(p)
          ||(std::abs(numerator)<std::numeric_limits<double>::min()&&kappa!=0.&&lnJ!=0.)))
        p=range_product(1.,kappa,lnJ,1.,Jc);
    const double base=energy_product(0.5*kappa*lnJ*lnJ,kappa,lnJ*lnJ,.5);
    U = base + p * npmin(Jv - j_c, 0.0);
    below = Jv < j_c;
}

// A B A^T in explicit contraction order, with disjoint output storage.
inline void sandwich(const double A[9], const double B[9], double out[9]) {
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) {
        double acc = 0.0;
        for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) acc = acc + (A[3 * i + j] * B[3 * j + k]) * A[3 * l + k];
        out[3 * i + l] = acc;
    }
}

// Symmetrized trial metric, scaled by J_kin^(-2/3).
inline void trial_metric(const double F[9], const double C[9], double J_kin, double bbar[9]) {
    double b[9];
    sandwich(F,C,b);
    double sym[9];
    for (int i = 0; i < 3; i++) for (int l = 0; l < 3; l++) sym[3 * i + l] = 0.5 * (b[3 * i + l] + b[3 * l + i]);
    double sc = std::pow(J_kin, -2.0 / 3.0);
    for (int k = 0; k < 9; k++) bbar[k] = sym[k] * sc;
}

// the Cauchy stress assembly: Sc = Q diag(s / J) Q^T in einsum's order
inline void assemble_stress(const double Q[9], const double s[3], double J, double Sc[9]) {
    double sJ[3];
    for (int j = 0; j < 3; j++) sJ[j] = s[j] / J;
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) {
        double acc = 0.0;
        for (int j = 0; j < 3; j++) acc = acc + (Q[3 * i + j] * sJ[j]) * Q[3 * k + j];
        Sc[3 * i + k] = acc;
    }
}
}  // namespace mult

// ---------------------------------------------------------------------------
// multiplicative_update on one lane. Production uses sym3's eigensolver.
// Optional supplied eigenpairs/inverse support reference-decomposition
// comparisons; the shipped runtime does not use those optional inputs.
// ---------------------------------------------------------------------------
#include "j2solve.hpp"
#include "jc.hpp"
#include "sym3.hpp"
#include "eigh_batch.hpp"

namespace mult {
static const double STRETCH_FLOOR = 1e-12;
static const int RAYS_MAX = 4;
static const double DET_TOL = 1e-6;
static const double SYM_TOL = 1e-8;

inline double det3_closed_m(const double* A) {
    return (A[0] * (A[4] * A[8] - A[5] * A[7])
            - A[1] * (A[3] * A[8] - A[5] * A[6])
            + A[2] * (A[3] * A[7] - A[4] * A[6]));
}
// Q diag(d) Q^T in einsum('gij,gj,gkj->gik')'s order (no division)
inline void assemble_QdQ(const double Q[9], const double d[3], double out[9]) {
    for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) {
        double acc = 0.0;
        for (int j = 0; j < 3; j++) acc = acc + (Q[3 * i + j] * d[j]) * Q[3 * k + j];
        out[3 * i + k] = acc;
    }
}
// Partial-pivot LU with three right-hand sides, matching the reference's
// inversion strategy. Power-of-two column scaling keeps the small solve in
// range without rounding ordinary normal entries before elimination.
inline bool inv3_pivoted(const double A[9],double out[9]) noexcept {
    double lu[9],rhs[9]={1.,0.,0.,0.,1.,0.,0.,0.,1.}; int exponent[3];
    for(int j=0;j<3;++j) {
        double scale=0.;
        for(int i=0;i<3;++i) {
            if(!std::isfinite(A[3*i+j])) return false;
            scale=std::max(scale,std::abs(A[3*i+j]));
        }
        if(scale==0.) return false;
        std::frexp(scale,&exponent[j]);
        for(int i=0;i<3;++i) lu[3*i+j]=std::scalbn(A[3*i+j],-exponent[j]);
    }
    for(int k=0;k<3;++k) {
        int pivot=k;
        for(int i=k+1;i<3;++i) if(std::abs(lu[3*i+k])>std::abs(lu[3*pivot+k])) pivot=i;
        if(lu[3*pivot+k]==0. || !std::isfinite(lu[3*pivot+k])) return false;
        if(pivot!=k) for(int j=0;j<3;++j) {
            std::swap(lu[3*k+j],lu[3*pivot+j]); std::swap(rhs[3*k+j],rhs[3*pivot+j]);
        }
        for(int i=k+1;i<3;++i) {
            lu[3*i+k]/=lu[3*k+k];
            for(int j=k+1;j<3;++j) lu[3*i+j]-=lu[3*i+k]*lu[3*k+j];
        }
    }
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        for(int k=0;k<i;++k) rhs[3*i+j]-=lu[3*i+k]*rhs[3*k+j];
    for(int i=2;i>=0;--i) for(int j=0;j<3;++j) {
        for(int k=i+1;k<3;++k) rhs[3*i+j]-=lu[3*i+k]*rhs[3*k+j];
        rhs[3*i+j]/=lu[3*i+i];
    }
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        out[3*i+j]=std::scalbn(rhs[3*i+j],-exponent[i]);
        if(!std::isfinite(out[3*i+j])) return false;
    }
    return true;
}
inline void sym6_of(const double T[9], double* out6, size_t stride, size_t i) {
    out6[0 * stride + i] = T[0]; out6[1 * stride + i] = T[4]; out6[2 * stride + i] = T[8];
    out6[3 * stride + i] = T[1]; out6[4 * stride + i] = T[5]; out6[5 * stride + i] = T[2];
}

struct LaneIn {
    const double *F, *cpinv;           // 9 each
    double eqp, mu, kappa;
    double A, B, n, C, cap, epsdot0;
    bool use_rate, allow, has_Jvol, want_tensors;
    bool want_release = true;         // optional return-map diagnostic; standalone default retained
    double Jv, j_comp_min, j_min, dt;
    // LEVEL 1: theta*, frozen at T_n, absent on an athermal run.
    bool has_theta = false;
    double theta = 0.0, m = 0.0;
    // LEVEL 2: the element-mean THERMAL volume ratio. The elastic ratio is
    // Jbar_e = Jbar / Jbar_th -- the two means DIVIDED, not the pointwise ratio
    // averaged, so the pressure stays element-uniform -- and the conjugate
    // pressure therefore carries 1/Jbar_th. has_Jth false leaves both alone.
    bool has_Jth = false;
    double Jth = 1.0;
    const double* eig_w;               // 3, or nullptr: use sym3::eigh
    const double* eig_Q;               // 9 (columns are eigenvectors), or nullptr
    const double* Finv_in;             // 9, or nullptr: use inv3_pivoted
};
struct LaneOut {
    double s_dev[6], p, seq_trial, eqp, cpinv[9], w_ref;
    double w_dev, u_plus, u_minus;     // w_ref = w_dev + u_plus + u_minus: the damage domain's split (imppy/constitutive/multiplicative.py)
    bool mask, bad, pfloor;
    double dep, q, ln_rate, release, dep6[6], e_log[6];
    bool has_ln;
    int rays;
    double lag;                        // largest absolute component of N_end - N_first on a valid flowing point
    bool solver_failed;
};

struct TrialState {
    double F[9], J_kin, J_volume, J_thermal;
    bool bad;
};

// Validate and construct the elastic metric once. Batch and scalar callers
// share these exact checks and the same sanitized diagnostic inputs.
inline void prepare_trial(const LaneIn& in, TrialState& trial, double bbar[9]) noexcept {
    // Validate the old point state before using finite diagnostic fallbacks.
    const double eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    bool finite_F = true, finite_cp = true;
    for (int k = 0; k < 9; k++) {
        if (!std::isfinite(in.F[k])) finite_F = false;
        if (!std::isfinite(in.cpinv[k])) finite_cp = false;
    }
    double safe_cpinv[9];
    for (int k = 0; k < 9; k++) safe_cpinv[k] = finite_cp ? in.cpinv[k] : eye[k];
    double metric_asymmetry = 0.0, metric_magnitude = 0.0;
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
        double d = std::fabs(safe_cpinv[3 * r + c] - safe_cpinv[3 * c + r]);
        if (d > metric_asymmetry) metric_asymmetry = d;
        double a = std::fabs(safe_cpinv[3 * r + c]);
        if (a > metric_magnitude) metric_magnitude = a;
    }
    // np.max over a (3,3) block: NaN-propagating; with a finite safe_cpinv (the where) both are plain maxima
    double scale_cp = npmax(metric_magnitude, 1e-300);
    double det_cp = det3_closed_m(safe_cpinv);
    bool bad = (!finite_F) || (!finite_cp) || (metric_asymmetry > SYM_TOL * scale_cp) || !std::isfinite(det_cp)
               || (std::fabs(det_cp - 1.0) > DET_TOL) || !std::isfinite(in.eqp) || (in.eqp < 0.0);
    if (in.has_Jvol) bad = bad || !std::isfinite(in.Jv) || (in.Jv <= 0.0);
    double* safe_F=trial.F;
    for (int k = 0; k < 9; k++) safe_F[k] = finite_F ? in.F[k] : eye[k];
    double J = det3_closed_m(safe_F);
    bad = bad || !std::isfinite(J) || (J <= in.j_min);
    // J_kin is the point ratio used by the isochoric return; J_volume is
    // the supplied volumetric ratio, divided by thermal expansion if present.
    double J_kin = npmax(std::isfinite(J) ? J : 1.0, in.j_min);
    double J_volume = in.has_Jvol ? ((std::isfinite(in.Jv) && in.Jv > 0.0) ? in.Jv : 1.0) : J_kin;
    // Spherical thermal expansion leaves the isochoric part unchanged.
    const double J_thermal = (in.has_Jth && std::isfinite(in.Jth) && in.Jth > 0.0) ? in.Jth : 1.0;
    bad = bad || (in.has_Jth && (!std::isfinite(in.Jth) || in.Jth <= 0.0));
    if (in.has_Jth) J_volume = J_volume / J_thermal;

    // Spectral trial: w holds squared stretches, Q their directions and
    // e_tr the isochoric principal logarithmic strain.
    trial_metric(safe_F, safe_cpinv, J_kin, bbar);
    bool finite_b = true;
    for (int k = 0; k < 9; k++) if (!std::isfinite(bbar[k])) finite_b = false;
    bad = bad || !finite_b;
    if (!finite_b) for (int k = 0; k < 9; k++) bbar[k] = eye[k];
    trial.bad=bad;
    trial.J_kin=J_kin;
    trial.J_volume=J_volume;
    trial.J_thermal=J_thermal;
}

struct RayReturn {
    double strain[3];
    double increment = 0.0;
    double principal_increment[3];  // initialized only when tensors are requested
    double initial_direction[3];   // written by the first plastic ray
    int continued_rays = 0;
    bool bad = false, solver_failed = false;
};

// The caller initializes strain from the trial and enters only for plastic
// flow. Each ray uses accumulated plastic strain in its yield law, while its
// local increment follows a fixed direction. No accepted history is mutated.
inline void solve_plastic_rays(const LaneIn& in, double J_kin, double eqp_old,
                               RayReturn& out) noexcept {
    double* e_k = out.strain;
    double accumulated_increment = 0.0;
    if (in.want_tensors) std::fill_n(out.principal_increment, 3, 0.0);
    const double C_p = in.use_rate ? in.C : 0.0;
    auto yield_at = [&](double increment) {
        if (in.use_rate) return jc::sigma(eqp_old + increment, true, jc::ln_rate(increment, in.dt, in.epsdot0),
                                          in.has_theta, in.theta, in.A, in.B, in.n, C_p, in.m, in.cap);
        return jc::sigma(eqp_old + increment, false, 0.0, in.has_theta, in.theta,
                         in.A, in.B, in.n, C_p, in.m, in.cap);
    };
    for (int ray = 0; ray < RAYS_MAX; ray++) {
        double ray_lam2[3], ray_stress[3], ray_ibar, ray_q;
        principal_stress(e_k, in.mu, ray_lam2, ray_ibar, ray_stress, ray_q);
        double N[3];
        flow_normal(ray_stress, ray_q, N);
        if (ray == 0) for (int k = 0; k < 3; k++) out.initial_direction[k] = N[k];
        double ray_length = std::sqrt(2.0 / 3.0) * std::sqrt(sum3(e_k[0] * e_k[0], e_k[1] * e_k[1], e_k[2] * e_k[2]));
        double ray_minimum;
        bool valid_minimum;
        ray_minimiser(e_k, N, in.mu, J_kin, ray_length, ray_minimum, valid_minimum);
        const double q_start = q_of(0.0, e_k, N, in.mu, J_kin);
        const double yield_start = yield_at(accumulated_increment);
        double residual_start = q_start - yield_start;
        double residual_minimum = q_of(ray_minimum, e_k, N, in.mu, J_kin) - yield_at(accumulated_increment + ray_minimum);
        bool valid_ray = valid_minimum && std::isfinite(residual_start) && (residual_start >= 0.0) && std::isfinite(residual_minimum);
        if (!valid_ray) {
            out.bad = true;
            return;
        }
        // A negative minimum brackets an earlier first crossing: solve it.
        // Otherwise accept only at the shared target, or continue a new ray.
        double residual_scale = npmax(q_start, yield_start);
        bool bracketed = residual_minimum < 0.0;
        bool converged_at_minimum = !bracketed && (residual_minimum == 0.0 || residual_minimum / residual_scale <= 1e-10);
        if (!bracketed) {
            for (int k = 0; k < 3; k++) e_k[k] = e_k[k] - ray_minimum * N[k];
            if (in.want_tensors) for (int k = 0; k < 3; ++k) out.principal_increment[k] += ray_minimum * N[k];
            isochoric_log_strain(e_k);
            if (converged_at_minimum) {
                out.increment = accumulated_increment + ray_minimum;
                return;
            }
            accumulated_increment = accumulated_increment + ray_minimum;
            out.continued_rays += 1;
            continue;
        }
        // q_start and yield_start already used these same, unchanged inputs.
        const double ray_start[3] = {e_k[0], e_k[1], e_k[2]};
        const double ray_direction[3] = {N[0], N[1], N[2]};
        const double ray_mu = in.mu, ray_J = J_kin;
        auto q_fn = [&](double hv) { return q_of(hv, ray_start, ray_direction, ray_mu, ray_J); };
        auto dq_fn = [&](double hv) { return dq_of(hv, ray_start, ray_direction, ray_mu, ray_J); };
        j2::Lane consistency_law{q_start, -dq_fn(0.0), ray_minimum, eqp_old + accumulated_increment, yield_start, in.dt, in.A, in.B, in.n,
                   C_p, in.cap, in.epsdot0, in.use_rate, true, accumulated_increment,
                   in.has_theta, in.theta, in.m};
        j2::Result r = j2::solve(consistency_law, q_fn, dq_fn);
        out.solver_failed = r.failed;
        double ray_increment = r.g;
        bool invalid_increment = !std::isfinite(ray_increment) || (ray_increment < 0.0) || (ray_increment > ray_minimum * (1.0 + 1e-12));
        if (invalid_increment) {
            out.bad = true;
            ray_increment = 0.0;
        }
        for (int k = 0; k < 3; k++) e_k[k] = ray_start[k] - ray_increment * ray_direction[k];
        if (in.want_tensors) for (int k = 0; k < 3; ++k) out.principal_increment[k] += ray_increment * ray_direction[k];
        isochoric_log_strain(e_k);
        out.increment = accumulated_increment + ray_increment;
        return;
    }
    out.bad = true;  // the bounded continuation budget was exhausted
}

// Pull the updated elastic metric back to the reference configuration and
// normalize its determinant. The caller retains rollback and finite checks.
inline bool plastic_metric(const LaneIn& in, const TrialState& trial,
                           const double lam2[3], const double Q[9], double out[9]) noexcept {
    double bbar[9], Finv[9], pulled_back[9], symmetric[9];
    assemble_QdQ(Q, lam2, bbar);
    bool inverse_ok = true;
    if (in.Finv_in) for (int k = 0; k < 9; k++) Finv[k] = in.Finv_in[k];
    else if (!inv3_pivoted(trial.F, Finv)) {
        inverse_ok = false;
        for (int k = 0; k < 9; ++k) Finv[k] = k%4==0 ? 1. : 0.;
    }
    sandwich(Finv, bbar, pulled_back);
    double volume_scale = std::pow(trial.J_kin, 2.0 / 3.0);
    for (int k = 0; k < 9; k++) pulled_back[k] = pulled_back[k] * volume_scale;
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) symmetric[3 * r + c] = 0.5 * (pulled_back[3 * r + c] + pulled_back[3 * c + r]);
    double d = det3_closed_m(symmetric);
    bool ok = std::isfinite(d) && (d > 0.0);
    double scale = std::pow(ok ? d : 1.0, -1.0 / 3.0);
    if (ok) for (int k = 0; k < 9; k++) out[k] = symmetric[k] * scale;
    return inverse_ok && ok;
}

// Reconstruct stress, metric and energies from the point-local return, then
// publish outputs with rollback on invalid state. Eigenvectors are columns;
// w is private scratch and is floored below.
inline void finish_trial(const LaneIn& in, const TrialState& trial,
                         double w[3], const double Q[9], LaneOut& o) noexcept {
    bool bad=trial.bad;
    const double J_kin=trial.J_kin, J_volume=trial.J_volume;
    const double J_thermal=trial.J_thermal;
    bool finite_w = std::isfinite(w[0]) && std::isfinite(w[1]) && std::isfinite(w[2]);
    bad = bad || !finite_w || (w[0] <= STRETCH_FLOOR);
    for (int k = 0; k < 3; k++) w[k] = npmax(std::isfinite(w[k]) ? w[k] : 1.0, STRETCH_FLOOR);
    double e_tr[3];
    for (int k = 0; k < 3; k++) e_tr[k] = 0.5 * std::log(w[k]);
    {
        double m = sum3(e_tr[0], e_tr[1], e_tr[2]) / 3.0;
        for (int k = 0; k < 3; k++) e_tr[k] = e_tr[k] - m;
    }
    isochoric_log_strain(e_tr);
    double lam2_tr[3], s_tr[3], ibar_tr, q_tau_tr;
    principal_stress(e_tr, in.mu, lam2_tr, ibar_tr, s_tr, q_tau_tr);
    double seq_trial = q_tau_tr / J_kin;
    double eqp_old = std::isfinite(in.eqp) ? npmax(in.eqp, 0.0) : 0.0;
    double yield_trial = jc::sigma(eqp_old, false, 0.0, in.has_theta, in.theta,
                          in.A, in.B, in.n, in.C, in.m, in.cap);
    bool plastic_trial = (seq_trial > yield_trial * (1.0 + 1e-10)) && std::isfinite(seq_trial) && in.allow && !bad;
    RayReturn returned;
    std::copy_n(e_tr, 3, returned.strain);
    double eqp_new = eqp_old;
    double ln_rate_pl = 0.0;
    bool has_ln = false;
    if (plastic_trial) {
        solve_plastic_rays(in, J_kin, eqp_old, returned);
        bad = bad || returned.bad;
        eqp_new = eqp_old + returned.increment;
        if (in.use_rate) {
            ln_rate_pl = jc::ln_rate(returned.increment, in.dt, in.epsdot0);
            has_ln = true;
        }
    }

    // Reconstruct Cauchy stress and reference-volume stored energies.
    const double* e_new = returned.strain;
    double lam2_new[3], s_n[3], ibar_new, q_tau_new;
    principal_stress(e_new, in.mu, lam2_new, ibar_new, s_n, q_tau_new);
    double cauchy_tensor[9];
    assemble_stress(Q, s_n, J_kin, cauchy_tensor);
    double stress6[6] = {cauchy_tensor[0], cauchy_tensor[4], cauchy_tensor[8], cauchy_tensor[1], cauchy_tensor[5], cauchy_tensor[2]};
    double p, U_vol;
    bool below;
    volumetric(in.kappa, J_volume, in.j_comp_min, p, U_vol, below);
    // THE CONJUGACY FACTOR: Psi is U(Jbar_e) and dJbar_e/dF_q carries 1/Jbar_th,
    // so the stress conjugate to it is U'(Jbar_e)/Jbar_th. Without it the force
    // is not the derivative of the returned stored-energy density.
    if (in.has_Jth) p = p / J_thermal;
    double w_dev = elastic_energy(e_new, in.mu, ibar_new);
    double w_ref = U_vol + w_dev;
    // Compression-preserving damaged-energy split; see imppy/constitutive/multiplicative.py:
    // U+ is U where the mean J is tensile, U- the rest; np.where(J_volume > 1.0, U_vol, 0.0) and U_vol - u_plus
    double u_plus = (J_volume > 1.0) ? U_vol : 0.0;
    double u_minus = U_vol - u_plus;
    bad = bad || !std::isfinite(p) || !std::isfinite(seq_trial) || !std::isfinite(eqp_new)
        || !std::isfinite(w_ref) || !std::isfinite(w_dev) || !std::isfinite(u_plus) || !std::isfinite(u_minus);
    for (double value : stress6) bad = bad || !std::isfinite(value);

    // The inverse plastic metric changes only after valid positive flow.
    double cpinv_new[9];
    for (int k = 0; k < 9; k++) cpinv_new[k] = in.cpinv[k];
    bool valid_flow = plastic_trial && (returned.increment > 0.0) && !bad;
    if (valid_flow) bad = !plastic_metric(in, trial, lam2_new, Q, cpinv_new);
    for (double value : cpinv_new) bad = bad || !std::isfinite(value);

    // Failed trials retain their old plastic history and publish zero stress/
    // energy; diagnostics and optional outputs keep their separate conditions.
    if (bad) {
        for (int k = 0; k < 6; k++) stress6[k] = 0.0;
        p = 0.0; seq_trial = 0.0; eqp_new = in.eqp; w_ref = 0.0; w_dev = 0.0; u_plus = 0.0; u_minus = 0.0;
        for (int k = 0; k < 9; k++) cpinv_new[k] = in.cpinv[k];
    }
    bool publish_flow = plastic_trial && !bad;
    o.mask = publish_flow;
    o.bad = bad;
    o.pfloor = below && !bad;
    for (int k = 0; k < 6; k++) o.s_dev[k] = stress6[k];
    o.p = p; o.seq_trial = seq_trial; o.eqp = eqp_new;
    o.w_ref = w_ref; o.w_dev = w_dev;
    o.u_plus = u_plus; o.u_minus = u_minus;
    for (int k = 0; k < 9; k++) o.cpinv[k] = cpinv_new[k];
    o.dep = publish_flow ? returned.increment : 0.0;
    o.q = publish_flow ? (q_tau_new / J_kin) : 0.0;
    o.ln_rate = (publish_flow && has_ln) ? ln_rate_pl : 0.0;
    o.has_ln = has_ln;
    o.release = (in.want_release && publish_flow) ? elastic_release(e_tr,e_new,in.mu,ibar_tr,ibar_new,lam2_new) : 0.0;
    o.rays = returned.continued_rays;
    o.solver_failed = returned.solver_failed;
    o.lag = 0.0;
    if (publish_flow) {
        double final_direction[3];
        flow_normal(s_n, q_tau_new, final_direction);
        for (int k = 0; k < 3; k++) {
            double d = std::fabs(final_direction[k] - returned.initial_direction[k]);
            if (d > o.lag) o.lag = d;
        }
    }
    if (in.want_tensors) {
        double T[9];
        if (publish_flow) {
            assemble_QdQ(Q, returned.principal_increment, T);
            sym6_of(T, o.dep6, 1, 0);
        }
        else for (int k = 0; k < 6; k++) o.dep6[k] = 0.0;
        assemble_QdQ(Q, e_new, T);
        sym6_of(T, o.e_log, 1, 0);
    }
}
// Keep the allocating/reference-decomposition caller's single-point route.
inline void lane_update(const LaneIn& in, LaneOut& out) noexcept {
    TrialState trial;
    double bbar[9],w[3],Q[9];
    prepare_trial(in,trial,bbar);
    if(in.eig_w) {
        std::copy_n(in.eig_w,3,w);std::copy_n(in.eig_Q,9,Q);
    } else if(!sym3::eigh(bbar,8,w,Q)) trial.bad=true;
    finish_trial(in,trial,w,Q,out);
}

inline void lane_block(const LaneIn* inputs,int count,LaneOut* outputs) noexcept {
    // Supplied reference eigenpairs and incomplete tails keep their own route.
    bool supplied=false;
    for(int lane=0;lane<count;++lane) supplied=supplied || inputs[lane].eig_w;
    if(count<4 || supplied) {
        for(int lane=0;lane<count;++lane) lane_update(inputs[lane],outputs[lane]);
        return;
    }
    TrialState trial[4];
    double bbar[4][9],w[4][3],Q[4][9];
    for(int lane=0;lane<4;++lane) prepare_trial(inputs[lane],trial[lane],bbar[lane]);
    const unsigned converged=sym3::eigh4(bbar,8,w,Q);
    for(int lane=0;lane<4;++lane) {
        trial[lane].bad=trial[lane].bad || !(converged&(1u<<lane));
        finish_trial(inputs[lane],trial[lane],w[lane],Q[lane],outputs[lane]);
    }
}
}  // namespace mult
