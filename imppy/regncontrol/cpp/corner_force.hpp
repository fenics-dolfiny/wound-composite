// CORNER_FORCE force and branchwise derivative, independent of Python/FEM/MPI.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "../../cpp/numerics_cpp/array_math.hpp"

namespace corner_force {
using V = std::array<double,3>;
using X4 = std::array<V,4>;
inline V sub(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline V add(V a,V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
inline V mul(double a,V b) { return {a*b[0],a*b[1],a*b[2]}; }
inline V divide(V a,double b) { return {a[0]/b,a[1]/b,a[2]/b}; }
inline V cross(V a,V b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
inline double dot(V a,V b) { return ((0.+a[0]*b[0])+a[1]*b[1])+a[2]*b[2]; }
inline double norm(V a) { return std::sqrt(dot(a,a)); }
struct Geometry { V normal; double normal_length, distance, gap; };
inline double barrier_potential(double x) {
    // Positive series through x^7: relative remainder <= x^6/(4*(1-x))
    // < 2.2e-19 below 2^-10. Avoid subtracting two almost equal O(x) terms
    // to recover an O(x^2) energy. No force/tangent/continuation changes.
    // Requires x >= 0: active callers ensure g < 0 and rL > 0. Above the
    // switch, one ULP of log1p gives about 2u/x relative sensitivity (~2e-13
    // at the switch); the series remainder is not total rounded error.
    if (x <= 1.0 / 1024.0)
        return (x*x)*(0.5+x*(1.0/3.0+x*(0.25+x*(0.2+x*(1.0/6.0+x/7.0)))));
    return -x-std::log1p(-x);
}
inline bool gram_resolved(double a,double b,double c,double L) {
    double ac=a*c,bb=b*b,det=ac-bb;
    double error=32.*std::numeric_limits<double>::epsilon()*(std::abs(ac)+bb);
    return std::isfinite(det) && det>std::max(error,1e-24*std::max(std::pow(L,4.),1e-300));
}

inline std::array<double,2> solve(double a,double b,double c,double y,double z) {
    // Partial-pivot 2x2 LU, not normalised barycentric clamping. This is a
    // numerical mirror, not LAPACK byte parity: pivot division can round
    // differently from reciprocal multiplication; agreement is numerical,
    // not a promise of identical bits across solver-library builds.
    if(std::abs(b)>std::abs(a)) {
        double f=a/b, q=b-f*c;
        double x1=(y-f*z)/q;
        return {(z-c*x1)/b,x1};
    }
    double f=b/a, q=c-f*b;
    double x1=(z-f*y)/q;
    return {(y-b*x1)/a,x1};
}

inline bool exact(const X4& X,double sign,double L,double K,double r,
                  std::array<double,4>& rows,bool& kink,const Geometry* geometry=nullptr) {
    rows.fill(0.); kink=true;
    for(auto x:X) for(auto v:x) if(!std::isfinite(v)) return false;
    if(!std::isfinite(L) || !(L>0.)) return false;
    V e1=sub(X[2],X[1]),e2=sub(X[3],X[1]),nr=cross(e1,e2);
    double nn=geometry ? geometry->normal_length : norm(nr);
    if(!std::isfinite(nn) || nn<1e-12*L*L) return false;
    V n=geometry ? geometry->normal : divide(mul(sign,nr),nn), ra=sub(X[0],X[1]);
    double gd=geometry ? geometry->distance : dot(n,ra), g=geometry ? geometry->gap : gd-r*L;
    if(g>=0.) { kink=false; return true; }
    double raw=1.+g/(r*L), u=std::max(raw,1./1024.), F=-K*g/u;
    kink=std::abs(raw-1./1024.)<=64.*std::numeric_limits<double>::epsilon();
    V fv=mul(F,n), q=sub(ra,mul(gd,n));
    double e11=dot(e1,e1), e12=dot(e1,e2), e22=dot(e2,e2);
    if(!gram_resolved(e11,e12,e22,L)) return false;
    auto coeff=solve(e11,e12,e22,dot(e1,q),dot(e2,q));
    std::array<double,3> w={1.-coeff[0]-coeff[1],coeff[0],coeff[1]};
    double jac[4][3][12]{};
    // At the denominator-floor join the force is continuous but its two
    // slopes differ. The full geometric Jacobian is affine in this slope;
    // the maximum of both absolute row sums bounds its convex hull.
    // Initialize this comparison only near the join. Keep it on the stack:
    // a per-lane derivative must not allocate inside an OpenMP force loop.
    std::array<double,2*4*3*12> limits;
    for(int k=0;k<12;++k) {
        X4 dx{}; dx[k/3][k%3]=1.;
        V de1=sub(dx[2],dx[1]),de2=sub(dx[3],dx[1]),dra=sub(dx[0],dx[1]);
        V dnr=add(cross(de1,e2),cross(e1,de2));
        double dnn=dot(nr,dnr)/nn;
        V dn=mul(sign,sub(divide(dnr,nn),divide(mul(dnn,nr),nn*nn)));
        double dgd=dot(dn,ra)+dot(n,dra);
        double dF=(raw>1./1024. ? -K/(u*u) : -K/(1./1024.))*dgd;
        V dfv=add(mul(dF,n),mul(F,dn));
        V dq=sub(sub(dra,mul(dgd,n)),mul(gd,dn));
        double de11=2.*dot(e1,de1),de12=dot(e2,de1)+dot(e1,de2),de22=2.*dot(e2,de2);
        double db1=dot(q,de1)+dot(e1,dq),db2=dot(q,de2)+dot(e2,dq);
        auto dc=solve(e11,e12,e22,db1-(de11*coeff[0]+de12*coeff[1]),db2-(de12*coeff[0]+de22*coeff[1]));
        std::array<double,3> dw={-dc[0]-dc[1],dc[0],dc[1]};
        for(int c=0;c<3;++c) {
            jac[0][c][k]=dfv[c];
            for(int j=0;j<3;++j) jac[j+1][c][k]=-w[j]*dfv[c]-fv[c]*dw[j];
        }
        if(kink) {
            const double slopes[2]={-K/(1./1024.),-K/(u*u)};
            for(int side=0;side<2;++side) {
                const V limiting=add(mul(slopes[side]*dgd,n),mul(F,dn));
                for(int c=0;c<3;++c) {
                    limits[((side*4)*3+c)*12+k]=limiting[c];
                    for(int j=0;j<3;++j)
                        limits[((side*4+j+1)*3+c)*12+k]=-w[j]*limiting[c]-fv[c]*dw[j];
                }
            }
        }
    }
    for(int j=0;j<4;++j) for(int c=0;c<3;++c) {
        for(double& v:jac[j][c]) { if(!std::isfinite(v)) return false; v=std::abs(v); }
        rows[j]=std::max(rows[j],numerics::nsum(jac[j][c],12));
        if(kink) for(int side=0;side<2;++side) {
            double* values=limits.data()+((side*4+j)*3+c)*12;
            for(int k=0;k<12;++k) {if(!std::isfinite(values[k]))return false;values[k]=std::abs(values[k]);}
            rows[j]=std::max(rows[j],numerics::nsum(values,12));
        }
    }
    return true;
}

// status bits: degenerate=1, active=2, derivative failure=4,
// floor kink=8, outside foot=16, denominator floor=32, unresolved Gram=64.
inline void pair(const X4& X,double sign,double L,double K,double r,
                 double* forces,double* rows,double* evidence,int64_t& status) {
    status=0;
    V e1=sub(X[2],X[1]),e2=sub(X[3],X[1]),nr=cross(e1,e2); double nn=norm(nr);
    if(!(nn>=1e-12*L*L)) { status=1; return; }
    V n=divide(mul(sign,nr),nn),ra=sub(X[0],X[1]); double gd=dot(n,ra),g=gd-r*L;
    V q=sub(ra,mul(gd,n));
    double a=dot(e1,e1),b=dot(e1,e2),c=dot(e2,e2),det=a*c-b*b;
    bool active=g<0.;
    if(!gram_resolved(a,b,c,L)) { status=4|64; return; }
    double d=det,y=dot(e1,q),z=dot(e2,q),al=(c*y-b*z)/d,be=(a*z-b*y)/d;
    std::array<double,3> w={1.-al-be,al,be};
    double W=(std::abs(w[0])+std::abs(w[1]))+std::abs(w[2]);
    if(!active) {
        double base=((K*std::max({std::abs(n[0]),std::abs(n[1]),std::abs(n[2])}))
                     *((std::abs(n[0])+std::abs(n[1]))+std::abs(n[2])))*(1.+W);
        rows[0]=base; for(int j=0;j<3;++j) rows[j+1]=std::abs(w[j])*base;
        return;
    }
    status=2; for(auto wi:w) if(wi<0.) status|=16;
    double rL=r*L,u=std::max(1.+g/rL,1./1024.),F=-K*g/u;
    if(1.+g/rL<1./1024.) status|=32;
    X4 f{}; f[0]=mul(F,n); for(int j=0;j<3;++j) f[j+1]=mul(-w[j],f[0]);
    for(int j=0;j<4;++j) for(int c0=0;c0<3;++c0) forces[j*3+c0]=f[j][c0];
    V torque=add(add(add(cross(X[0],f[0]),cross(X[1],f[1])),cross(X[2],f[2])),cross(X[3],f[3]));
    double raw_x=-g/rL,x=std::min(raw_x,1.-1./1024.);
    evidence[0]=g; evidence[1]=F; evidence[2]=W; evidence[3]=norm(torque);
    evidence[4]=((K*rL)*rL)*(barrier_potential(x)+((raw_x-x)*(raw_x+x))/(2./1024.));
    std::array<double,4> kr; bool kink;
    const Geometry geometry{n,nn,gd,g};
    if(!exact(X,sign,L,K,r,kr,kink,&geometry)) {
        status|=4; double kt=K/(u*u);
        rows[0]=kt*(1.+W); for(int j=0;j<3;++j) rows[j+1]=(kt*std::abs(w[j]))*(1.+W);
        return;
    }
    if(kink) status|=8;
    std::copy(kr.begin(),kr.end(),rows);
}
} // namespace corner_force
