// Array-only conservative corner screening. Uncertain lower bounds always
// retain the corner for its unchanged downstream SVD/constraint law.
#pragma once
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cfenv>
#include <cfloat>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#include <vector>
#include "../../cpp/numerics_cpp/array_math.hpp"
#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace mk {
using numerics::nsum;

inline bool cell_jacobian(const double* reference,const double* current,const double* p,
                          int nv,double& ratio,double* gradient) noexcept {
    double g[8][3]{};
    if(nv==8) {
        constexpr int signs[8][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
                                  {-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
        for(int c=0;c<3;++c) if(!std::isfinite(p[c]) || std::abs(p[c])>1.) return false;
        for(int a=0;a<8;++a) {
            g[a][0]=(signs[a][0]*(1.+signs[a][1]*p[1]))*(1.+signs[a][2]*p[2])/8.;
            g[a][1]=((1.+signs[a][0]*p[0])*signs[a][1])*(1.+signs[a][2]*p[2])/8.;
            g[a][2]=((1.+signs[a][0]*p[0])*(1.+signs[a][1]*p[1]))*signs[a][2]/8.;
        }
    } else if(nv==6) {
        if(!std::isfinite(p[0]+p[1]+p[2]) || p[0]<0. || p[1]<0. || p[0]+p[1]>1. || std::abs(p[2])>1.) return false;
        const double l[3]={(1.-p[0])-p[1],p[0],p[1]}, d[3][2]={{-1.,-1.},{1.,0.},{0.,1.}};
        for(int a=0;a<3;++a) {
            for(int c=0;c<2;++c) { g[a][c]=d[a][c]*.5*(1.-p[2]); g[a+3][c]=d[a][c]*.5*(1.+p[2]); }
            g[a][2]=-.5*l[a]; g[a+3][2]=.5*l[a];
        }
    } else {
        if(!std::isfinite(p[0]+p[1]+p[2]) || p[0]<0. || p[1]<0. || p[2]<0. || p[0]+p[1]+p[2]>1.) return false;
        for(int c=0;c<3;++c) { g[0][c]=-1.; g[c+1][c]=1.; }
    }
    double j[3][3]{}, r[3][3]{}, cof[3][3], rc[3];
    for(int a=0;a<nv;++a) for(int c=0;c<3;++c) {
        if(!std::isfinite(reference[3*a+c]) || !std::isfinite(current[3*a+c])) return false;
        for(int k=0;k<3;++k) { j[c][k]+=current[3*a+c]*g[a][k]; r[c][k]+=reference[3*a+c]*g[a][k]; }
    }
    for(int c=0;c<3;++c) {
        int u=(c+1)%3,v=(c+2)%3;
        rc[c]=r[u][1]*r[v][2]-r[v][1]*r[u][2];
        for(int k=0;k<3;++k) { int a=(k+1)%3,b=(k+2)%3; cof[c][k]=j[u][a]*j[v][b]-j[v][a]*j[u][b]; }
    }
    double det=(r[0][0]*rc[0]+r[1][0]*rc[1])+r[2][0]*rc[2];
    if(det==0. || !std::isfinite(det)) return false;
    ratio=((j[0][0]*cof[0][0]+j[1][0]*cof[1][0])+j[2][0]*cof[2][0])/det;
    if(!std::isfinite(ratio)) return false;
    for(int a=0;a<nv;++a) for(int c=0;c<3;++c) {
        double value=((g[a][0]*cof[c][0]+g[a][1]*cof[c][1])+g[a][2]*cof[c][2])/det;
        if(!std::isfinite(value)) return false;
        gradient[3*a+c]=value;
    }
    return true;
}

inline bool cell_jacobians(const double* reference,const double* current,const double* points,
                           std::size_t n,int nv,double* ratios,double* gradients,int threads) noexcept {
    // Output is valid only on true. Bindings discard the entire private batch
    // on false; standalone callers must likewise check before reading it.
    int bad=0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:bad) if(n>=128)
    for(std::size_t i=0;i<n;++i)
        if(!cell_jacobian(reference+i*nv*3,current+i*nv*3,points+3*i,nv,ratios[i],gradients+i*nv*3)) bad=1;
    return bad==0;
}

struct ScreenedCorner {
    int64_t element_slot, corner;
    double F[3][3], det;
};

struct ScreenInterval { double lo, hi; };
inline ScreenInterval screen_entire() {
    return {-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
}
inline double screen_next(double x,bool upward) {
    // A normal-to-normal binary64 successor is an integer step in the IEEE
    // representation. Avoid a libm call at every interval operation. Keep
    // nextafter for exceptional values and the normal/subnormal/overflow
    // boundaries, preserving its signed-zero and floating-exception behavior.
    if constexpr(sizeof(double)==sizeof(std::uint64_t)
                 && std::numeric_limits<double>::is_iec559
                 && std::numeric_limits<double>::digits==53) {
        std::uint64_t bits;
        std::memcpy(&bits,&x,sizeof(bits));
        const double one=1.;
        std::uint64_t one_bits;
        std::memcpy(&one_bits,&one,sizeof(one_bits));
        const auto magnitude=bits & UINT64_C(0x7fffffffffffffff);
        if(one_bits==UINT64_C(0x3ff0000000000000)
           && magnitude>UINT64_C(0x0010000000000000)
           && magnitude<UINT64_C(0x7fefffffffffffff)) {
            if(upward==((bits>>63)==0)) ++bits;
            else --bits;
            std::memcpy(&x,&bits,sizeof(bits));
            return x;
        }
    }
    return std::nextafter(x,upward ? std::numeric_limits<double>::infinity()
                                 : -std::numeric_limits<double>::infinity());
}
inline double screen_down(double x) {
    return screen_next(x,false);
}
inline double screen_up(double x) {
    return screen_next(x,true);
}
inline ScreenInterval screen_add(ScreenInterval a,ScreenInterval b) {
    const double lo=a.lo+b.lo, hi=a.hi+b.hi;
    if(std::isnan(lo)||std::isnan(hi)) return screen_entire();
    return {screen_down(lo),screen_up(hi)};
}
inline ScreenInterval screen_sub(ScreenInterval a,ScreenInterval b) {
    return screen_add(a,{-b.hi,-b.lo});
}
inline ScreenInterval screen_mul(ScreenInterval a,ScreenInterval b) {
    const double p[4]={a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    for(double value:p) if(std::isnan(value)) return screen_entire();
    return {screen_down(*std::min_element(p,p+4)),screen_up(*std::max_element(p,p+4))};
}
inline bool corner_certified_safe(const double* ue,const double* grad,int64_t width,double active) {
    // The enclosure requires ordinary nearest IEEE arithmetic with gradual
    // underflow. An unsupported ambient mode disables screening, not physics.
    if(std::fegetround()!=FE_TONEAREST || !std::isfinite(active) || active<0.) return false;
#if defined(__SSE__)
    if(_mm_getcsr() & ((1u<<15)|(1u<<6))) return false;
#endif
    ScreenInterval f[3][3];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        ScreenInterval value{0.,0.};
        for(int64_t a=0;a<width;++a) {
            const double u=ue[i*width+a],g=grad[3*a+j];
            if(!std::isfinite(u)||!std::isfinite(g)) return false;
            value=screen_add(value,screen_mul({u,u},{g,g}));
        }
        f[i][j]=screen_add(value,{i==j ? 1. : 0.,i==j ? 1. : 0.});
    }
    const auto first=screen_mul(f[0][0],screen_sub(screen_mul(f[1][1],f[2][2]),screen_mul(f[1][2],f[2][1])));
    const auto second=screen_mul(f[0][1],screen_sub(screen_mul(f[1][0],f[2][2]),screen_mul(f[1][2],f[2][0])));
    const auto third=screen_mul(f[0][2],screen_sub(screen_mul(f[1][0],f[2][1]),screen_mul(f[1][1],f[2][0])));
    const auto determinant=screen_add(screen_sub(first,second),third);
    double norm_upper=0.;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        const double magnitude=std::max(std::abs(f[i][j].lo),std::abs(f[i][j].hi));
        norm_upper=screen_up(norm_upper+screen_up(magnitude*magnitude));
    }
    if(!(determinant.lo>0.)||!std::isfinite(norm_upper)||!std::isfinite(determinant.lo)) return false;
    const double numerator=screen_down(2.*determinant.lo);
    const double lower=screen_down(numerator/std::max(norm_upper,1e-30));
    // 2 det(F)/||F||_F^2 <= sigma_min(F). A strict certified inequality
    // alone can omit a corner; equality, inversion and uncertainty survive.
    return std::isfinite(lower)&&lower>active;
}

// An inexpensive enclosure of the ORIGINAL interval program. A true result
// proves that corner_certified_safe itself would return true. Unsupported
// arithmetic/domain cases use its literal fallback; selected F/det are unchanged.
inline bool corner_screen_fast_environment() noexcept {
    if constexpr(FLT_EVAL_METHOD!=0) return false;
    if constexpr(sizeof(double)!=8 || !std::numeric_limits<double>::is_iec559
                 || std::numeric_limits<double>::digits!=53)
        return false;
    if(std::fegetround()!=FE_TONEAREST) return false;
#if defined(__SSE__) && (defined(__i386__) || defined(__x86_64__)) && defined(__GNUC__)
    const unsigned csr=_mm_getcsr();
    // Gradual underflow, nearest SSE rounding, and all SSE exceptions masked.
    if(csr & ((1u<<15)|(1u<<6)|(3u<<13))) return false;
    if((csr & 0x1f80u)!=0x1f80u) return false;
    unsigned short control;
    __asm__ __volatile__("fnstcw %0" : "=m"(control));
    if((control & 0x003fu)!=0x003fu) return false;
    if(control & 0x0c00u) return false;
    return true;
#else
    // C++17 has no portable query for unmasked floating exceptions. Decline
    // platforms for which the required execution environment is unknown.
    return false;
#endif
}

inline bool corner_fast_certified_safe(const double* ue,const double* grad,std::int64_t width,
                      double active,const double (&nominal_f)[3][3]) noexcept {
    if(width<1 || width>8 || !ue || !grad
       || !std::isfinite(active) || active<0. || !corner_screen_fast_environment())
        return false;
    double umax=0.,gmax=0.;
    for(std::int64_t p=0;p<3*width;++p) {
        if(!std::isfinite(ue[p]) || !std::isfinite(grad[p])) return false;
        umax=std::max(umax,std::abs(ue[p]));
        gmax=std::max(gmax,std::abs(grad[p]));
    }
    int k=0;
    if(umax!=0. && gmax!=0.) {
        int eu=0,eg=0;
        (void)std::frexp(umax,&eu);
        (void)std::frexp(gmax,&eg);
        k=std::max(0,eu+eg);
    }
    // R=2^k bounds every rounded nominal product. T=64R bounds all
    // dot-program intermediates. q=ulp(T)=2^(k-46), and the exact dyadic
    // E=(3*width+2)q bounds the old interval endpoints relative to nominal F.
    // k<=300 is solely an arithmetic representability domain: it also makes
    // the OLD determinant, numerator and final quotient provably finite.
    if(k>300) return false;
    const double q=std::ldexp(1.,k-46);
    const double error=static_cast<double>(3*width+2)*q;
    mk::ScreenInterval f[3][3];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        const double value=nominal_f[i][j];
        if(!std::isfinite(value)) return false;
        f[i][j]={mk::screen_down(value-error),mk::screen_up(value+error)};
    }
    // Literal old determinant/norm/final-lower arithmetic on an enclosing
    // interval box. No separately approximated determinant or norm formula.
    const auto first=mk::screen_mul(f[0][0],mk::screen_sub(mk::screen_mul(f[1][1],f[2][2]),mk::screen_mul(f[1][2],f[2][1])));
    const auto second=mk::screen_mul(f[0][1],mk::screen_sub(mk::screen_mul(f[1][0],f[2][2]),mk::screen_mul(f[1][2],f[2][0])));
    const auto third=mk::screen_mul(f[0][2],mk::screen_sub(mk::screen_mul(f[1][0],f[2][1]),mk::screen_mul(f[1][1],f[2][0])));
    const auto determinant=mk::screen_add(mk::screen_sub(first,second),third);
    double norm_upper=0.;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        const double magnitude=std::max(std::abs(f[i][j].lo),std::abs(f[i][j].hi));
        norm_upper=mk::screen_up(norm_upper+mk::screen_up(magnitude*magnitude));
    }
    if(!(determinant.lo>0.) || !std::isfinite(determinant.lo)
       || !std::isfinite(determinant.hi) || !std::isfinite(norm_upper))
        return false;
    const double numerator=mk::screen_down(2.*determinant.lo);
    const double lower=mk::screen_down(numerator/std::max(norm_upper,1e-30));
    return std::isfinite(lower) && lower>active;
}

inline bool corner_candidate(const double* ue, const double* grad, int64_t width,
                             double active, ScreenedCorner& result) {
    for (int i=0;i<3;++i) for (int j=0;j<3;++j) {
        double f=0.;
        for (int64_t a=0;a<width;++a) f+=ue[i*width+a]*grad[3*a+j];
        f+=(i==j ? 1. : 0.);
        result.F[i][j]=f;
    }
    if(corner_fast_certified_safe(ue,grad,width,active,result.F)
       || corner_certified_safe(ue,grad,width,active)) return false;
    result.det=numerics::det3_numpy(result.F);
    return true;
}


inline double bpp(double d,double h) {
    return -(2.*std::log(d/h)+2.*(d-h)/d+(d-h)*(d+h)/(d*d));
}

inline void barrier(const double* S,const double* U,const double* V,double kap,
                    double mass,double activity,double r,double act,double floor,double h,
                    double* P,double& energy,double& ratio,int64_t& count) {
    double phi=0.,smax=0.,dmin=h; count=0;
    std::fill(P,P+9,0.);
    for(int m=0;m<3;++m) {
        if(!(S[m]<act)) continue;
        double raw=S[m]-r; count+=raw<floor;
        double d=std::max(raw,floor), dh=d-h;
        double bp=-(2.*dh*std::log(d/h)+dh*dh/d);
        double force=-kap*bp;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) P[i*3+j]+=force*(U[i*3+m]*V[m*3+j]);
        phi+=kap*(-(dh*dh)*std::log(d/h)+bp*(raw-d));
        smax=pyfloat::npmax(smax,force); dmin=pyfloat::npmin(dmin,d);
    }
    double kd=kap*bpp(dmin,h)+smax/std::max(S[2],std::numeric_limits<double>::min());
    ratio=kd/kap; energy=(phi*mass)*activity;
}


inline std::vector<int64_t> barrier_active(const double* s, const double* a,
                                          size_t n, double act) {
    std::vector<int64_t> active;
    for(size_t g=0;g<n;++g) if(a[g]>0. && std::isfinite(s[g*3+2]) && s[g*3+2]<act) active.push_back(g);
    return active;
}
struct BarrierEvidence {
    double ratio=0., potential=0.;
    int64_t floors=0;
};
inline BarrierEvidence barrier_fields(const double* s,const double* u,const double* v,
                                      const double* kap,const double* mg,const double* a,
                                      const std::vector<int64_t>& active,
                                      double r,double act,double floor,double h,double* p) {
    const size_t size=active.size();
    std::vector<double> energy(size);
    BarrierEvidence result;
    auto& ratio=result.ratio;
    auto& floors=result.floors;
        for(size_t k=0;k<size;++k) {
            auto g=active[k]; double rat; int64_t count;
            mk::barrier(s+g*3,u+g*9,v+g*9,kap[g],mg[g],a[g],r,act,floor,h,p+k*9,energy[k],rat,count);
            ratio=std::isnan(rat) ? rat : std::max(ratio,rat); floors+=count;
        }

    result.potential=nsum(energy.data(),energy.size());
    return result;
}

// SVDs are supplied by the owner; rows retain point then descending-mode order.
struct PointRows {
    std::vector<double> gradients, diagonal, targets;
    std::vector<int64_t> points, offsets{0}, support;
    bool any=false;
    double lowest=std::numeric_limits<double>::infinity();
};
inline PointRows point_rows(const double* s,const double* u,const double* v,const double* g,
                            const int64_t* vs,const int64_t* nn,
                            const double* vel,const double* mi,size_t n,size_t width,size_t nv,
                            double dt,double floor,double active) {
    PointRows result;
    auto& gradients=result.gradients; auto& diagonal=result.diagonal; auto& targets=result.targets;
    auto& points=result.points; auto& offsets=result.offsets; auto& support=result.support;
    auto& lowest=result.lowest;
        std::vector<double> row(width*3), gv(width), D(width);
        for(size_t p=0;p<n;++p) for(int m=2;m>=0;--m) {
            double sig=s[p*3+m]; if(sig>=active) break;
            for(int64_t j=0;j<nn[p];++j) {
                // The reference's (width,3) @ (3,) contraction folds 0,2,1
                // on the supported NumPy stack. Cancellation and signed-zero
                // fixtures distinguish this from elementwise 0,1,2 sums.
                double w=((0.+g[(p*width+j)*3]*v[p*9+m*3])+g[(p*width+j)*3+2]*v[p*9+m*3+2])+g[(p*width+j)*3+1]*v[p*9+m*3+1];
                for(int c=0;c<3;++c) row[j*3+c]=w*u[p*9+c*3+m];
                auto a=vs[p*width+j];
                gv[j]=(row[j*3]*vel[a]+row[j*3+1]*vel[a+nv])+row[j*3+2]*vel[a+2*nv];
            }
            double cd=0.;
            if(sig<=floor) {
                lowest=std::min(lowest,sig);
            } else if(sig+dt*nsum(gv.data(),nn[p])<floor) cd=(floor-sig)*(1./dt);
            else continue;
            for(int64_t j=0;j<nn[p];++j) {
                auto a=vs[p*width+j];
                D[j]=(row[j*3]*row[j*3]*mi[a]+row[j*3+1]*row[j*3+1]*mi[a+nv])+row[j*3+2]*row[j*3+2]*mi[a+2*nv];
            }
            double d=nsum(D.data(),nn[p]); if(d==0.) continue;
            points.push_back(p); diagonal.push_back(d); targets.push_back(cd);
            support.insert(support.end(),vs+p*width,vs+p*width+nn[p]);
            gradients.insert(gradients.end(),row.begin(),row.begin()+nn[p]*3);
            offsets.push_back(support.size());
        }

    return result;
}
} // namespace mk
