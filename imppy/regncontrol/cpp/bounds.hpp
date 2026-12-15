// Local elastic/stress stiffness bounds and ordered nodal assembly. No FEM or MPI.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <stdexcept>
#include <exception>
#include <omp.h>
#include "../../cpp/numerics_cpp/array_math.hpp"
#include "../../cpp/numerics_cpp/positive_mean.hpp"
#include "bound_math.hpp"

namespace mk {
using numerics::nsum;

// A second coefficient array (second, with its rows second_out) shares the mapped gradients, their norms and their
// sum with the first: each row array is the one a separate call with that coefficient returns, bit for bit (the same
// products, merged in the same order). The first lane keeps its refusals. A refusal of the second lane (a non-finite
// or negative coefficient, a non-finite row) is reported in *second_refused and never thrown; its rows are then
// unspecified and the caller evaluates that lane alone, which raises on invalid input.
inline void nodal_gradient_bound(const double* grad,const int64_t* vertices,
                                const int64_t* gp2el,const double* coefficient,
                                size_t n,size_t width,size_t nv,double* out,int threads,
                                const double* transform=nullptr,const double* second=nullptr,
                                double* second_out=nullptr,bool* second_refused=nullptr) {
    if(width<1 || width>8) throw std::invalid_argument("invalid gradient-bound width");
    if(second && !(second_out && second_refused)) throw std::invalid_argument("invalid gradient-bound second lane");
    std::fill(out,out+nv,0.);
    if(second) { std::fill(second_out,second_out+nv,0.); *second_refused=false; }
    constexpr size_t chunk=16384;
    std::vector<double> values(std::min(chunk,n)*width);
    std::vector<double> second_values(second ? values.size() : 0);
    for(size_t begin=0;begin<n;begin+=chunk) {
        const size_t count=std::min(chunk,n-begin);
        int invalid=0,second_invalid=0;
        #pragma omp parallel for num_threads(threads) if(count>=1024) reduction(|:invalid,second_invalid)
        for(size_t lane=0;lane<count;++lane) {
            const size_t q=begin+lane;
            double norms[8],total=0.;
            for(size_t j=0;j<width;++j) {
                const double* g=grad+(q*width+j)*3;
                double mapped[3];
                if(transform) {
                    const double* a=transform+9*q;
                    for(int i=0;i<3;++i)
                        mapped[i]=(a[3*i]*g[0]+a[3*i+1]*g[1])+a[3*i+2]*g[2];
                    g=mapped;
                }
                norms[j]=bound_math::norm3(g);
                total+=norms[j];
            }
            if(!std::isfinite(total) || !std::isfinite(coefficient[q]) || coefficient[q]<0.) invalid=1;
            for(size_t j=0;j<width;++j) values[lane*width+j]=bound_math::product(coefficient[q],norms[j],total);
            if(second) {
                if(!std::isfinite(second[q]) || second[q]<0.) second_invalid=1;
                for(size_t j=0;j<width;++j) second_values[lane*width+j]=bound_math::product(second[q],norms[j],total);
            }
        }
        if(invalid) throw std::invalid_argument("gradient bound requires finite gradients and nonnegative coefficients");
        // Merge in GP/vertex order. No atomic scatter, per-thread nodal cloud,
        // or rank-count-dependent arithmetic; scratch is bounded by chunk.
        for(size_t lane=0;lane<count;++lane) for(size_t j=0;j<width;++j)
            out[vertices[gp2el[begin+lane]*width+j]]+=values[lane*width+j];
        if(second) {
            if(second_invalid) *second_refused=true;
            for(size_t lane=0;lane<count;++lane) for(size_t j=0;j<width;++j)
                second_out[vertices[gp2el[begin+lane]*width+j]]+=second_values[lane*width+j];
        }
    }
    for(size_t i=0;i<nv;++i) if(!std::isfinite(out[i]))
        throw std::overflow_error("non-finite gradient-bound rows");
    if(second) for(size_t i=0;i<nv;++i) if(!std::isfinite(second_out[i])) *second_refused=true;
}
// np.maximum / np.clip of the specification: NaN propagates, ties keep the first operand.
inline double np_maximum(double a,double b) { return std::isnan(a) ? a : (std::isnan(b) ? b : (a>=b ? a : b)); }
inline double np_clip(double x,double lo,double hi) {
    if(std::isnan(x)) return x;
    const double y=x>lo ? x : lo;
    return y<hi ? y : hi;
}
// Per-point inputs of bulk-viscosity geometric rows, implementing
// imppy/fem/damping.py geometric_point_values with explicit native arithmetic
// and -ffp-contract=off. velocity component-major (3, nn); grad (n, width, 3); cofactor (n, 3, 3);
// force_diagonal and constants (rho, c, L) (n, 3); outputs matrix (n, 3, 3), coefficient (n) and the MAX lanes
// evidence (4). Returns false, its outputs unspecified, when a live point's determinant is not positive.
inline bool geometric_points(const double* velocity,size_t nn,const int64_t* vertices,size_t width,
                             const int64_t* gp2el,const double* grad,const double* cofactor,const double* jac,
                             const double* force_diagonal,const double* constants,const double* stretch,
                             const double* activity,const double* mgp,size_t n,double j_inv_min,double rate_cap,
                             double b1,double b2,double* matrix,double* coefficient,double* evidence,
                             double hg1=0.,double hg2=0.,double* damping=nullptr) {
    for(size_t q=0;q<n;++q) {
        if(!std::isfinite(activity[q])||activity[q]<0.)
            throw std::invalid_argument("viscous geometric bound requires finite nonnegative activity");
        if(activity[q]>0. && !(jac[q]>0.)) return false;
    }
    const double inf=std::numeric_limits<double>::infinity();
    const double quadratic=damping ? (2.*b2)*b2 : 0.;
    double lanes[4]={0.,0.,0.,-inf};
    for(size_t q=0;q<n;++q) {
        const bool live=activity[q]>0.;
        if(!live) {
            std::fill(matrix+9*q,matrix+9*q+9,0.);
            coefficient[q]=0.;
            if(damping) {
                const double rho=constants[3*q],wave=constants[3*q+1],length=constants[3*q+2];
                const double bulk=length*0.;
                const double viscosity=0.+rho*(((b1*bulk)*wave)+(((quadratic*bulk)*bulk)*0.));
                damping[q]=mgp[q]*((activity[q]*np_maximum(1.,j_inv_min))*viscosity);
            }
            continue;
        }
        const double absj=live ? std::fabs(jac[q]) : 1.;
        const double denom=np_maximum(absj,j_inv_min);
        const double sign=jac[q]>0. ? 1. : -1.;
        const double inverse=1./np_maximum(std::fabs(jac[q]),j_inv_min);
        double* m=matrix+9*q;
        const double* c=cofactor+9*q;
        for(int k=0;k<9;++k) m[k]=inverse*(sign*c[k]);
        // grad_v in node order; L = (t0 + t2) + t1; the Frobenius square in two lanes
        const int64_t* corners=vertices+width*static_cast<size_t>(gp2el[q]);
        const double* g=grad+q*width*3;
        double gv[9];
        for(int i=0;i<3;++i) {
            const double vi=velocity[static_cast<size_t>(i)*nn+static_cast<size_t>(corners[0])];
            for(int j=0;j<3;++j) gv[3*i+j]=vi*g[j];
        }
        for(size_t a=1;a<width;++a) for(int i=0;i<3;++i) {
            const double vi=velocity[static_cast<size_t>(i)*nn+static_cast<size_t>(corners[a])];
            for(int j=0;j<3;++j) gv[3*i+j]=gv[3*i+j]+vi*g[3*a+j];
        }
        double L[9];
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            const double t0=gv[3*i]*m[3*j],t1=gv[3*i+1]*m[3*j+1],t2=gv[3*i+2]*m[3*j+2];
            L[3*i+j]=(t0+t2)+t1;
        }
        double s[9];
        for(int k=0;k<9;++k) s[k]=L[k]*L[k];
        const double frob=std::sqrt(((((s[6]+s[4])+s[2])+s[0])+s[8])+(((s[7]+s[5])+s[3])+s[1]));
        const double* d=force_diagonal+3*q;
        const double trace=(d[0]+d[1])+d[2];
        const double clipped=np_clip(trace,-rate_cap,rate_cap);
        const double rho=constants[3*q],wave=constants[3*q+1],length=constants[3*q+2];
        const double bulk=length*stretch[q];
        if(damping) {
            const double viscosity=0.+rho*(((b1*bulk)*wave)+(((quadratic*bulk)*bulk)*std::fabs(clipped)));
            damping[q]=mgp[q]*((activity[q]*denom)*viscosity);
        }
        const double kappa1=((rho*b1)*wave)*bulk;
        const double kappa2=(rho*(b2*b2))*(bulk*bulk);
        const bool compression=clipped<0.;
        const double pressure=kappa1*clipped+(compression ? (kappa2*std::fabs(clipped))*clipped : 0.);
        const double slope=kappa1+(compression ? (2.*kappa2)*std::fabs(clipped) : 0.);
        const double trace_l=(L[0]+L[4])+L[8];
        // Refreshed h=h_ref*sigma_min(F): h*dp/dh=clipped*slope, also at a repeated minimum or a clipped rate.
        const double inner=std::fabs(pressure)+slope*(frob+(absj<j_inv_min ? std::fabs(trace_l) : 0.)+std::fabs(clipped));
        double modulus=(denom*(denom/absj))*inner;
        double stress=std::fabs(pressure);
        if(hg1!=0. || hg2!=0.) {
            // Strain-rate stress: a min(tr L,0) I + b |dev sym L| dev sym L.
            // Geometry gives sigma*(ga gb^T-gb ga^T); its norm is at most
            // |sigma|op |ga||gb|. The rate derivative adds the whole L term,
            // doubled below the inverse floor. Coefficients here are Pa*s
            // and Pa*s^2; modulus is Pa in the mapped-gradient variables.
            double dev[9],ds[9];
            for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
                dev[3*i+j]=.5*(L[3*i+j]+L[3*j+i])-(i==j ? trace_l/3. : 0.);
                ds[3*i+j]=dev[3*i+j]*dev[3*i+j];
            }
            const double dnorm=std::sqrt(((((ds[6]+ds[4])+ds[2])+ds[0])+ds[8])+(((ds[7]+ds[5])+ds[3])+ds[1]));
            const double a=((rho*hg1)*wave)*length;
            const double b=(rho*hg2)*(length*length);
            const double hgstress=a*std::max(-trace_l,0.)+b*(dnorm*dnorm);
            const bool floored=absj<j_inv_min;
            const double hginner=(hgstress+a*(frob+(floored ? std::fabs(trace_l) : 0.)))
                +((2.*b)*dnorm)*frob*(floored ? 2. : 1.);
            modulus+=(denom*(denom/absj))*hginner;
            stress+=hgstress;
        }
        coefficient[q]=mgp[q]*(activity[q]*(live ? modulus : 0.));
        lanes[0]=np_maximum(lanes[0],stress);
        lanes[1]=np_maximum(lanes[1],std::fabs(hg1!=0. || hg2!=0. ? trace_l : trace));
        lanes[2]=np_maximum(lanes[2],live ? frob : 0.);
        lanes[3]=np_maximum(lanes[3],live ? -absj : -inf);
    }
    for(int k=0;k<4;++k) evidence[k]=lanes[k];
    return true;
}
inline double stiffness_modulus(const double* S,const double* U,const double* V,const double* grad,
                        size_t width,double kap,double mu,double J,double seq,double pressure,
                        double* bn,
                        bool hyper=false,double mean=1.,double j_comp=.3,double thermal_bulk=-1.) {
    for(size_t j=0;j<width;++j) {
        double tmp[3],bv[3];
        for(int m=0;m<3;++m) {
            if(!std::isfinite(S[m]) || S[m]<=0.) throw std::invalid_argument("invalid material stretch");
            double s=S[m];
            tmp[m]=((0.+grad[j*3]*V[m*3])+grad[j*3+1]*V[m*3+1])+grad[j*3+2]*V[m*3+2];
            tmp[m]/=s;
        }
        for(int i=0;i<3;++i) bv[i]=((0.+tmp[0]*U[i*3])+tmp[1]*U[i*3+1])+tmp[2]*U[i*3+2];
        bn[j]=bound_math::norm3(bv);
    }
    if(!std::isfinite(J) || J<=0.) throw std::invalid_argument("invalid material determinant");
    double snorm=std::sqrt(2./3.)*seq;
    double elastic=std::abs(kap-(2./3.)*mu)+2.*mu;
    double M=J*((elastic+(3.+2.*std::sqrt(3.))*snorm)+2.*std::abs(pressure));
    if(!hyper && thermal_bulk>=0.)
        M=J*((2.*mu+(3.+2.*std::sqrt(3.))*snorm)+2.*std::abs(pressure))
            +3.*thermal_bulk*J*J;
    if(hyper) {
        const double jbar=std::max(mean,j_comp);
        const double bulk=thermal_bulk>=0. ? thermal_bulk :
            mean>=j_comp ? kap*std::abs(1.-std::log(jbar))/(jbar*jbar) : 0.;
        const double tau=J*snorm;
        const double center=mu*1.000001+std::sqrt(2./3.)*tau;
        const double bnorm=std::sqrt(tau*tau+3.*center*center);
        M=((2.+4./std::sqrt(3.))*bnorm+tau)+(3.*bulk*J*J)+(2.*J*std::abs(pressure));
    }
    // std::max retains its first operand, including NaN, when !(M < 0).
    return std::max(M,0.);
}

inline void element_stiffness(const double* s,const double* u,const double* v,const double* gr,
                              const int64_t* ev,const int64_t* ge,const double* k,const double* m,
                              const double* jac,const double* se,const double* pr,const double* mg,
                              const double* ms,const double* ac,size_t n,size_t width,size_t nv,
                              double* out,bool hyper=false,double j_comp=.3,
                              int threads=1,const double* thermal_bulk=nullptr) {
        if(threads<1) throw std::invalid_argument("invalid material-bound threads");
        for(size_t g=0;g<n;++g)
            if(!std::isfinite(ac[g]) || ac[g]<0. || !std::isfinite(ms[g]) || ms[g]<0.)
                throw std::invalid_argument("invalid material stiffness activity");
        std::vector<double> means;
        if(hyper && n) {
            size_t ne=1+*std::max_element(ge,ge+n);
            means.resize(ne,0.);
            std::vector<size_t> offsets(ne+1,0);
            for(size_t g=0;g<n;++g) {
                if(ac[g]==0. || ms[g]==0.) continue;
                if(!std::isfinite(jac[g]) || jac[g]<=0.) throw std::invalid_argument("invalid hyper determinant");
                ++offsets[size_t(ge[g])+1];
            }
            for(size_t e=0;e<ne;++e) offsets[e+1]+=offsets[e];
            auto cursor=offsets;
            std::vector<size_t> points(offsets.back());
            for(size_t g=0;g<n;++g) if(ac[g]!=0. && ms[g]!=0.) points[cursor[ge[g]]++]=g;
            for(size_t e=0;e<ne;++e) if(offsets[e+1]>offsets[e]) {
                const size_t lo=offsets[e],count=offsets[e+1]-lo;
                auto value=[&](size_t k) { return jac[points[lo+k]]; };
                auto weight=[&](size_t k) { return mg[points[lo+k]]; };
                // Preserve bincount's zero-start sequential order within
                // each physical element, even for unsorted point labels.
                auto reduce=[&](auto term) { double sum=0.;for(size_t k=0;k<count;++k)sum+=term(k);return sum; };
                means[e]=numerics::positive_mean(count,value,weight,reduce);
            }
        }
        std::fill(out,out+nv,0.);
        constexpr size_t chunk=16384;
        std::vector<double> values(std::min(chunk,n)*width);
        for(size_t begin=0;begin<n;begin+=chunk) {
            const size_t count=std::min(chunk,n-begin);
            std::vector<std::exception_ptr> errors(threads);
            #pragma omp parallel num_threads(threads) if(threads>1 && count>=1024)
            {
                const size_t tid=omp_get_thread_num(), nt=omp_get_num_threads();
                try {
                    std::vector<double> bn(width);
                    for(size_t lane=count*tid/nt;lane<count*(tid+1)/nt;++lane) {
                        const size_t g=begin+lane;
                        // Removed/rigid lanes may retain invalid forensic data.
                        if(ac[g]==0. || ms[g]==0.) continue;
                        if (thermal_bulk && (!std::isfinite(thermal_bulk[g]) || thermal_bulk[g]<0.))
                            throw std::invalid_argument("invalid adiabatic bulk tangent");
                        double modulus=mk::stiffness_modulus(s+g*3,u+g*9,v+g*9,gr+g*width*3,width,k[g],m[g],jac[g],se[g],pr[g],bn.data(),hyper,hyper?means[ge[g]]:1.,j_comp,thermal_bulk?thermal_bulk[g]:-1.);
                        double total=nsum(bn.data(),bn.size());
                        for(size_t j=0;j<width;++j) {
                            const double factors[6]={mg[g],modulus,ms[g],ac[g],bn[j],total};
                            values[lane*width+j]=bound_math::positive_product(factors,6);
                        }
                    }
                } catch(...) { errors[tid]=std::current_exception(); }
            }
            for(const auto& error:errors) if(error) std::rethrow_exception(error);
            // Ordered GP/vertex merge preserves every shared-node addition.
            for(size_t lane=0;lane<count;++lane) {
                const size_t g=begin+lane;
                if(ac[g]==0. || ms[g]==0.) continue;
                for(size_t j=0;j<width;++j) out[ev[ge[g]*width+j]]+=values[lane*width+j];
            }
        }
        for(size_t i=0;i<nv;++i) if(!std::isfinite(out[i]) || out[i]<0.)
            throw std::invalid_argument("invalid material stiffness rows");

}
// A mirror of imppy/regncontrol/stability.py _mass_scaled_max(rows, inverse) for the element bound's MAX lanes:
// +inf when any row or inverse is non-finite or negative (invalid evidence reaches the MAX agreement), 0 without rows,
// else the maximum over the nodes of positive_product(row, inverse) -- the per-node product of
// imppy/regncontrol/bound_math.py positive_product. Finite nonnegative factors exclude NaN products;
// positive overflow remains +inf. The MAX fold adds no rounding and returns +0 for an all-zero set,
// including products represented as -0. It is not a summation over the nodes.
inline double mass_scaled_max(const double* rows,const double* inverse,size_t n) noexcept {
    for(size_t i=0;i<n;++i)
        if(!std::isfinite(rows[i]) || rows[i]<0. || !std::isfinite(inverse[i]) || inverse[i]<0.)
            return std::numeric_limits<double>::infinity();
    if(!n) return 0.;
    double largest=0.;
    for(size_t i=0;i<n;++i) {
        const double factors[2]={rows[i],inverse[i]};
        const double value=bound_math::positive_product(factors,2);
        if(value>largest) largest=value;
    }
    return largest;
}
} // namespace mk
