// Body-membership admission of the
// reverse pass -- the native mirror of imppy/contact/membership.py, bit for bit: the same hull tetrahedra, the same
// scalar operation order of the signed volume, the same flat rule, the same flip of a grazing candidate whose point
// lies inside or on a live master cell (gap := -sqrt(gap^2 + dip^2), dip := 0).
// The AUTHORITY is the cell's own
// FE domain -- the image of its closed reference element under the trilinear / multiaffine / affine map -- decided by
// a certified branch and bound (classify_cell) mirroring imppy/contact/membership.py bit for bit; the five-tetrahedron
// hull (membership_point_in_cell) stays as a diagnostic.
#pragma once
#include "validity.hpp"
#include <algorithm>
#include <deque>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>
#include <utility>
#include <new>
#include <boost/multiprecision/cpp_int.hpp>

namespace ck {

inline constexpr std::int64_t CONTACT_CELL_POSITIVE_UNCLASSIFIED=3;
inline bool contact_cell_positive(std::int64_t verdict) noexcept {
    return verdict==1 || verdict==2 || verdict==CONTACT_CELL_POSITIVE_UNCLASSIFIED;
}

namespace exact_face_detail {
using Integer = boost::multiprecision::cpp_int;
using Q = boost::multiprecision::cpp_rational;
using Point = std::array<Q,3>;
inline Q dyadic(double value) {
    static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559
                  && std::numeric_limits<double>::digits==53);
    // Decode ORIGINAL finite input bits, including subnormals. Floating
    // construction, subtraction or a flushed residual is not authority.
    std::uint64_t bits;std::memcpy(&bits,&value,sizeof(bits));
    const unsigned field=unsigned((bits>>52)&0x7ff);
    std::uint64_t mantissa=bits&((std::uint64_t(1)<<52)-1);
    int exponent=field ? int(field)-1075 : -1074;
    if(field)mantissa|=std::uint64_t(1)<<52;
    if(!mantissa)return Q(0);
    while(!(mantissa&1)){mantissa>>=1;++exponent;}
    Q result{Integer(mantissa)};
    const Integer scale=Integer(1)<<unsigned(exponent<0 ? -exponent : exponent);
    if(exponent<0)result/=scale;else result*=scale;
    if(bits>>63)result=-result;
    return result;
}
inline Point sub(const Point& a,const Point& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline Point cross(const Point& a,const Point& b){
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline Q dot(const Point& a,const Point& b){return Q(a[0]*b[0]+a[1]*b[1]+a[2]*b[2]);}
}

inline bool selected_patch_contains_exact(const std::array<std::array<double,3>,4>& corners,
        std::size_t m,const std::array<double,3>& point,const std::vector<double>& weights,
        const std::optional<std::array<double,2>>& parameters=std::nullopt) {
    using namespace exact_face_detail;
    if((m!=3&&m!=4)||weights.size()!=m)return false;
    for(double x:point)if(!std::isfinite(x))return false;
    for(std::size_t i=0;i<m;++i){
        if(!std::isfinite(weights[i])||weights[i]<0.)return false;
        for(double x:corners[i])if(!std::isfinite(x))return false;
    }
    if(m==4&&parameters)for(double x:*parameters)if(!std::isfinite(x))return false;
    // Negative screen only: the exact proof below handles even DAZ/FTZ inputs.
    for(std::size_t j=0;j<3;++j){
        double lo=corners[0][j],hi=lo;
        for(std::size_t i=1;i<m;++i){lo=std::min(lo,corners[i][j]);hi=std::max(hi,corners[i][j]);}
        if(point[j]<lo||point[j]>hi)return false;
    }
    std::array<Point,4> P;Point X;std::array<Q,4> W;Q total=0;
    for(std::size_t j=0;j<3;++j)X[j]=dyadic(point[j]);
    for(std::size_t i=0;i<m;++i){
        W[i]=dyadic(weights[i]);if(W[i]<0)return false;total+=W[i];
        for(std::size_t j=0;j<3;++j)P[i][j]=dyadic(corners[i][j]);
    }
    if(total>0&&(m==3||W[0]*W[2]==W[1]*W[3])){
        bool same=true;
        for(std::size_t j=0;j<3;++j){Q residual=0;for(std::size_t i=0;i<m;++i)residual+=W[i]*(P[i][j]-X[j]);same=same&&residual==0;}
        if(same)return true;
    }
    if(m==4&&parameters){
        const Q u=dyadic((*parameters)[0]),v=dyadic((*parameters)[1]);
        if(u>=-1&&u<=1&&v>=-1&&v<=1){
            const std::array<Q,4> N{(1-u)*(1-v)/4,(1+u)*(1-v)/4,(1+u)*(1+v)/4,(1-u)*(1+v)/4};
            bool same=true;
            for(std::size_t j=0;j<3;++j){Q value=0;for(std::size_t i=0;i<4;++i)value+=N[i]*P[i][j];same=same&&value==X[j];}
            if(same)return true;
        }
    }
    if(m==4){
        // ORIGINAL Q1(s,t)=P0+s*E+t*F+s*t*G. For nonplanar corners
        // Cramer's exact numerators give s=a/d,t=b/d,s*t=c/d.
        const Point E=sub(P[1],P[0]),F=sub(P[3],P[0]),R=sub(X,P[0]);
        const Point G=sub(sub(P[2],P[1]),F);
        Q d=dot(E,cross(F,G)),a=dot(R,cross(F,G));
        Q b=dot(E,cross(R,G)),c=dot(E,cross(F,R));
        if(d!=0){
            if(d<0){d=-d;a=-a;b=-b;c=-c;}
            return a>=0&&a<=d&&b>=0&&b<=d&&c*d==a*b;
        }
    }
    const Point normal=cross(sub(P[1],P[0]),sub(P[2],P[0]));
    if((normal[0]==0&&normal[1]==0&&normal[2]==0)||dot(normal,sub(X,P[0]))!=0)return false;
    for(std::size_t i=0;i<m;++i)if(dot(normal,sub(P[i],P[0]))!=0)return false;
    std::array<Point,4> edges;
    for(std::size_t i=0;i<m;++i)edges[i]=sub(P[(i+1)%m],P[i]);
    for(std::size_t i=0;i<m;++i)if(dot(normal,cross(edges[i],edges[(i+1)%m]))<=0)return false;
    for(std::size_t i=0;i<m;++i)if(dot(normal,cross(edges[i],sub(X,P[i])))<0)return false;
    return true;
}

struct MembershipCells {
    // the master body's live cells at one evaluation: 8 vertex ids per cell (-1 padded), the corner count and the signed
    // reference scale of the cell's Jacobian (the validity certificates' normalisation; imppy/fem/validity.py *_ref)
    std::vector<std::int64_t> vertices;      // 8 * k
    std::vector<int> nvert;          // k
    std::vector<double> refs;        // k
};

inline double membership_volume6(const double* a,const double* b,const double* c,const double* d) {
    const double bx=b[0]-a[0],by=b[1]-a[1],bz=b[2]-a[2];
    const double cx=c[0]-a[0],cy=c[1]-a[1],cz=c[2]-a[2];
    const double dx=d[0]-a[0],dy=d[1]-a[1],dz=d[2]-a[2];
    return bx*(cy*dz-cz*dy)+by*(cz*dx-cx*dz)+bz*(cx*dy-cy*dx);
}

inline bool membership_point_in_cell(const double* point,const std::vector<std::array<double,3>>& corners) {
    static const int hex[5][4]={{0,2,5,7},{1,0,2,5},{3,0,2,7},{4,0,5,7},{6,2,5,7}};
    static const int prism[3][4]={{0,1,2,3},{3,1,2,5},{3,1,5,4}};
    static const int tet[1][4]={{0,1,2,3}};
    const size_t n=corners.size();
    const int (*table)[4]=n==8 ? hex : n==6 ? prism : n==4 ? tet : nullptr;
    const int count=n==8 ? 5 : n==6 ? 3 : n==4 ? 1 : 0;
    if(!table) throw std::invalid_argument("membership: a master cell has neither 4, 6 nor 8 corners");
    double extent=0.;
    for(int k=0;k<3;++k) {
        double lo=corners[0][k],hi=corners[0][k];
        for(size_t j=1;j<n;++j) { lo=std::min(lo,corners[j][k]); hi=std::max(hi,corners[j][k]); }
        extent=std::max(extent,hi-lo);
    }
    const double floor=64.*std::numeric_limits<double>::epsilon()*extent*extent*extent;
    for(int t=0;t<count;++t) {
        const double* a=corners[table[t][0]].data(); const double* b=corners[table[t][1]].data();
        const double* c=corners[table[t][2]].data(); const double* d=corners[table[t][3]].data();
        const double v=membership_volume6(a,b,c,d);
        if(!(std::abs(v)>floor)) continue;
        const double subs[4]={membership_volume6(point,b,c,d),membership_volume6(a,point,c,d),
                              membership_volume6(a,b,point,d),membership_volume6(a,b,c,point)};
        bool inside=true;
        for(double sub:subs) if(v>0. ? sub<0. : sub>0.) { inside=false; break; }
        if(inside) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// The certified membership of one point in one cell's FE domain: the mirror of imppy/contact/membership.py
// classify_cell, operation for operation (no FMA: -ffp-contract=off).
constexpr int MEMBERSHIP_INSIDE=1, MEMBERSHIP_OUTSIDE=0, MEMBERSHIP_INDETERMINATE=-1;
constexpr int MEMBERSHIP_DEPTH_LIMIT=24, MEMBERSHIP_BOX_BUDGET=4096;
constexpr int MEMBERSHIP_BUDGET=2, MEMBERSHIP_BAND=3, MEMBERSHIP_IMAGE=4;
inline double membership_allowance() { return 64.*std::numeric_limits<double>::epsilon(); }
using MV3=std::array<double,3>;
using MJ3=std::array<MV3,3>;

inline void membership_shape(int n,double u,double v,double w,double N[8],double dN[8][3]) {
    if(n==8) {
        const double a=1.-u,b=1.-v,c=1.-w;
        const double fu[8]={a,u,u,a,a,u,u,a},fv[8]={b,b,v,v,b,b,v,v},fw[8]={c,c,c,c,w,w,w,w};
        const double su[8]={-1.,1.,1.,-1.,-1.,1.,1.,-1.},sv[8]={-1.,-1.,1.,1.,-1.,-1.,1.,1.},sw[8]={-1.,-1.,-1.,-1.,1.,1.,1.,1.};
        for(int k=0;k<8;++k) {
            N[k]=(fu[k]*fv[k])*fw[k];
            dN[k][0]=su[k]*(fv[k]*fw[k]); dN[k][1]=sv[k]*(fu[k]*fw[k]); dN[k][2]=sw[k]*(fu[k]*fv[k]);
        }
    } else {
        const double L[3]={(1.-u)-v,u,v},dLu[3]={-1.,1.,0.},dLv[3]={-1.,0.,1.};
        const double c=1.-w;
        for(int i=0;i<3;++i) {
            N[i]=L[i]*c; N[i+3]=L[i]*w;
            dN[i][0]=dLu[i]*c; dN[i][1]=dLv[i]*c; dN[i][2]=-L[i];
            dN[i+3][0]=dLu[i]*w; dN[i+3][1]=dLv[i]*w; dN[i+3][2]=L[i];
        }
    }
}
inline void membership_map(const std::vector<MV3>& corners,int n,double u,double v,double w,MV3& X,MJ3& J) {
    double N[8],dN[8][3];
    membership_shape(n,u,v,w,N,dN);
    X={0.,0.,0.}; J={MV3{0.,0.,0.},MV3{0.,0.,0.},MV3{0.,0.,0.}};
    for(int a=0;a<n;++a) for(int i=0;i<3;++i) {
        X[i]=X[i]+N[a]*corners[a][i];
        for(int k=0;k<3;++k) J[i][k]=J[i][k]+dN[a][k]*corners[a][i];
    }
}
inline double membership_pymax(double a,double b) { return b>a ? b : a; }     // Python max(a, b): the first maximal
inline double membership_pymin(double a,double b) { return b<a ? b : a; }     // Python min(a, b)
inline double membership_abs3(const MV3& v) { return membership_pymax(membership_pymax(std::fabs(v[0]),std::fabs(v[1])),std::fabs(v[2])); }
inline bool membership_excluded(const MV3& p,const std::array<MV3,8>& images,double size) {
    const double tau=membership_allowance()*(size+membership_abs3(p));
    for(int i=0;i<3;++i) {
        double lo=images[0][i],hi=images[0][i];
        for(int j=1;j<8;++j) { lo=membership_pymin(lo,images[j][i]); hi=membership_pymax(hi,images[j][i]); }
        if(p[i]<lo-tau || p[i]>hi+tau) return true;
    }
    MV3 centre{0.,0.,0.};
    for(int j=0;j<8;++j) for(int i=0;i<3;++i) centre[i]=centre[i]+images[j][i];
    const MV3 n{p[0]-centre[0]*.125,p[1]-centre[1]*.125,p[2]-centre[2]*.125};
    const double norm1=(std::fabs(n[0])+std::fabs(n[1]))+std::fabs(n[2]);
    if(!(norm1>0.)) return false;
    double worst=-INFINITY;
    for(int j=0;j<8;++j) {
        const auto& C=images[j];
        const double d=((C[0]-p[0])*n[0]+(C[1]-p[1])*n[1])+(C[2]-p[2])*n[2];
        worst=membership_pymax(worst,d);
    }
    return worst<-(tau*norm1);
}
inline bool membership_inverse3(const MJ3& J,MJ3& Y) {
    const double c00=J[1][1]*J[2][2]-J[1][2]*J[2][1],c01=J[1][2]*J[2][0]-J[1][0]*J[2][2],c02=J[1][0]*J[2][1]-J[1][1]*J[2][0];
    const double det=(J[0][0]*c00+J[0][1]*c01)+J[0][2]*c02;
    if(!(std::isfinite(det) && det!=0.)) return false;
    const double c10=J[0][2]*J[2][1]-J[0][1]*J[2][2],c11=J[0][0]*J[2][2]-J[0][2]*J[2][0],c12=J[0][1]*J[2][0]-J[0][0]*J[2][1];
    const double c20=J[0][1]*J[1][2]-J[0][2]*J[1][1],c21=J[0][2]*J[1][0]-J[0][0]*J[1][2],c22=J[0][0]*J[1][1]-J[0][1]*J[1][0];
    Y={MV3{c00/det,c10/det,c20/det},MV3{c01/det,c11/det,c21/det},MV3{c02/det,c12/det,c22/det}};
    return true;
}
// all three coordinates computed: every zero of X - p in B lies in K(B); `contained` (K in the interior
// of B) proves exactly one; false only when Y does not exist
inline bool membership_krawczyk(const MV3& p,const std::vector<MV3>& corners,int n,const MV3& lo,const MV3& hi,
                                const std::array<MJ3,8>& jacobians,double size,MV3& K_lo,MV3& K_hi,bool& contained) {
    const double A=membership_allowance();
    MV3 m,r;
    for(int i=0;i<3;++i) { m[i]=(lo[i]+hi[i])*.5; r[i]=(hi[i]-lo[i])*.5; }
    MV3 Xm; MJ3 Jm,Y;
    membership_map(corners,n,m[0],m[1],m[2],Xm,Jm);
    if(!membership_inverse3(Jm,Y)) return false;
    const MV3 F{Xm[0]-p[0],Xm[1]-p[1],Xm[2]-p[2]};
    const double eF=A*(size+membership_abs3(p));
    MJ3 Jlo,Jhi;
    for(int i=0;i<3;++i) for(int k=0;k<3;++k) {
        double lo_=jacobians[0][i][k],hi_=jacobians[0][i][k];
        for(int j=1;j<8;++j) { lo_=membership_pymin(lo_,jacobians[j][i][k]); hi_=membership_pymax(hi_,jacobians[j][i][k]); }
        Jlo[i][k]=lo_; Jhi[i][k]=hi_;
    }
    contained=true;
    for(int i=0;i<3;++i) {
        double c=m[i],yf=0.,yabs=0.;
        for(int j=0;j<3;++j) { c=c-Y[i][j]*F[j]; yf=yf+std::fabs(Y[i][j]*F[j]); yabs=yabs+std::fabs(Y[i][j]); }
        double R=0.;
        for(int k=0;k<3;++k) {
            double slo=0.,shi=0.;
            for(int j=0;j<3;++j) {
                const double a=Y[i][j]*Jlo[j][k],b=Y[i][j]*Jhi[j][k];
                slo=slo+membership_pymin(a,b); shi=shi+membership_pymax(a,b);
            }
            const double delta=i==k ? 1. : 0.;
            const double M=membership_pymax(std::fabs(delta-shi),std::fabs(delta-slo))+A*(1.+8.*(yabs*size));
            R=R+M*r[k];
        }
        const double E=(yabs*eF+A*(std::fabs(m[i])+yf))+A*R;
        K_lo[i]=(c-R)-E; K_hi[i]=(c+R)+E;
        contained=contained && (lo[i]<K_lo[i] && K_hi[i]<hi[i]);
    }
    return true;
}
inline double membership_permanent(const MV3& a,const MV3& b,const MV3& c,const MV3& d) {
    const double bx=std::fabs(b[0]-a[0]),by=std::fabs(b[1]-a[1]),bz=std::fabs(b[2]-a[2]);
    const double cx=std::fabs(c[0]-a[0]),cy=std::fabs(c[1]-a[1]),cz=std::fabs(c[2]-a[2]);
    const double dx=std::fabs(d[0]-a[0]),dy=std::fabs(d[1]-a[1]),dz=std::fabs(d[2]-a[2]);
    return bx*(cy*dz+cz*dy)+by*(cz*dx+cx*dz)+bz*(cx*dy+cy*dx);
}
inline int membership_tet(const MV3& p,const std::vector<MV3>& corners) {
    const double A=membership_allowance();
    const auto &a=corners[0],&b=corners[1],&c=corners[2],&d=corners[3];
    const double v=membership_volume6(a.data(),b.data(),c.data(),d.data());
    if(!(std::fabs(v)>A*membership_permanent(a,b,c,d))) return MEMBERSHIP_INDETERMINATE;
    const double sign=v>0. ? 1. : -1.;
    const MV3* quads[4][4]={{&p,&b,&c,&d},{&a,&p,&c,&d},{&a,&b,&p,&d},{&a,&b,&c,&p}};
    bool inside=true,outside=false;
    for(auto& q:quads) {
        const double x=sign*membership_volume6(q[0]->data(),q[1]->data(),q[2]->data(),q[3]->data());
        const double tau=A*membership_permanent(*q[0],*q[1],*q[2],*q[3]);
        inside=inside && x>tau; outside=outside || x<-tau;
    }
    return inside ? MEMBERSHIP_INSIDE : outside ? MEMBERSHIP_OUTSIDE : MEMBERSHIP_INDETERMINATE;
}
struct MembershipAnswer { int code=MEMBERSHIP_OUTSIDE; int boxes=0; int cause=0; };
// Deterministic cell-local branch and bound. Without validity, exclusion still
// proves absence from the finite cell image: multilinear hull and Krawczyk
// exclusion need no injectivity. A root enclosure instead stays INDETERMINATE;
// it cannot make an invalid cell an INSIDE authority or a valid finite element.
inline MembershipAnswer membership_classify_cell(const double* point,const std::vector<MV3>& world,
                                                 bool certify_inside=true) {
    const int n=int(world.size());
    if(n!=4 && n!=6 && n!=8)
        throw std::invalid_argument("membership: a master cell has neither 4, 6 nor 8 corners");
    MembershipAnswer out;
    bool finite=std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
    for(const auto& c:world) finite=finite && std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]);
    if(!finite) { out.code=MEMBERSHIP_INDETERMINATE; out.cause=1; return out; }
    if(n==4) {      // the orient3d permanents bound the rounding of the RAW inputs: no cell-local shift
        const MV3 raw{point[0],point[1],point[2]};
        out.code=membership_tet(raw,world);
        if(!certify_inside && out.code==MEMBERSHIP_INSIDE) {
            out.code=MEMBERSHIP_INDETERMINATE; out.cause=MEMBERSHIP_IMAGE; return out;
        }
        out.cause=out.code==MEMBERSHIP_INDETERMINATE ? 1 : 0; return out;
    }
    const MV3 o=world[0];
    const MV3 p{point[0]-o[0],point[1]-o[1],point[2]-o[2]};
    std::vector<MV3> corners(n);
    for(int a=0;a<n;++a) corners[a]={world[a][0]-o[0],world[a][1]-o[1],world[a][2]-o[2]};
    double size=0.;
    for(const auto& c:corners) size=membership_pymax(membership_pymax(membership_pymax(size,std::fabs(c[0])),std::fabs(c[1])),std::fabs(c[2]));
    struct Box { MV3 lo,hi; int depth; };
    std::deque<Box> queue; queue.push_back({MV3{0.,0.,0.},MV3{1.,1.,1.},0});
    const double A=membership_allowance();
    bool undecided=false;
    while(!queue.empty()) {
        const Box box=queue.front(); queue.pop_front();
        ++out.boxes;
        if(out.boxes>MEMBERSHIP_BOX_BUDGET) { out.code=MEMBERSHIP_INDETERMINATE; out.cause=MEMBERSHIP_BUDGET; return out; }
        const auto& lo=box.lo; const auto& hi=box.hi;
        if(n==6 && lo[0]+lo[1]>1.) continue;
        std::array<MV3,8> images; std::array<MJ3,8> jacobians;
        for(int j=0;j<8;++j) {
            MV3 s; for(int i=0;i<3;++i) s[i]=((j>>i)&1) ? hi[i] : lo[i];
            membership_map(corners,n,s[0],s[1],s[2],images[j],jacobians[j]);
        }
        if(membership_excluded(p,images,size)) continue;
        MV3 dlo,dhi;
        for(int i=0;i<3;++i) { dlo[i]=membership_pymax(0.,lo[i]-(hi[i]-lo[i])*.5); dhi[i]=membership_pymin(1.,hi[i]+(hi[i]-lo[i])*.5); }
        std::array<MJ3,8> djac;
        for(int j=0;j<8;++j) {
            MV3 s; for(int i=0;i<3;++i) s[i]=((j>>i)&1) ? dhi[i] : dlo[i];
            MV3 X; membership_map(corners,n,s[0],s[1],s[2],X,djac[j]);
        }
        MV3 K_lo,K_hi; bool contained=false;
        // only a finite K is used: an overflow to -inf would pass K_hi < lo
        if(membership_krawczyk(p,corners,n,dlo,dhi,djac,size,K_lo,K_hi,contained) &&
           std::isfinite(K_lo[0]) && std::isfinite(K_lo[1]) && std::isfinite(K_lo[2]) &&
           std::isfinite(K_hi[0]) && std::isfinite(K_hi[1]) && std::isfinite(K_hi[2])) {
            if(contained && (n==8 || K_hi[0]+K_hi[1]<1.-A)) {
                out.code=certify_inside ? MEMBERSHIP_INSIDE : MEMBERSHIP_INDETERMINATE;
                out.cause=certify_inside ? 0 : MEMBERSHIP_IMAGE; return out;
            }
            if(n==6 && K_lo[0]+K_lo[1]>1.+A) continue;
            if(!contained && (K_hi[0]<lo[0] || K_lo[0]>hi[0] || K_hi[1]<lo[1] || K_lo[1]>hi[1] || K_hi[2]<lo[2] || K_lo[2]>hi[2]))
                continue;   // K(D) holds every zero of D and misses B (in D)
        }
        if(box.depth>=MEMBERSHIP_DEPTH_LIMIT) { undecided=true; continue; }
        MV3 mid; for(int i=0;i<3;++i) mid[i]=(lo[i]+hi[i])*.5;
        for(int j=0;j<8;++j) {
            Box child; child.depth=box.depth+1;
            for(int i=0;i<3;++i) { child.lo[i]=((j>>i)&1) ? mid[i] : lo[i]; child.hi[i]=((j>>i)&1) ? hi[i] : mid[i]; }
            queue.push_back(child);
        }
    }
    if(undecided) { out.code=MEMBERSHIP_INDETERMINATE; out.cause=MEMBERSHIP_BAND; }
    else out.code=MEMBERSHIP_OUTSIDE;
    return out;
}
// Positive-only completion of the SAME original vertex map. Only an UNKNOWN
// floating certificate enters here. Original negative/positive verdicts and
// the caller's depth-three contact policy are never changed. Rational input
// decoding is shared with the existing exact original-facet predicate.
namespace exact_cell_detail {
using Q=exact_face_detail::Q;using Point=exact_face_detail::Point;
using Hex=std::array<Q,27>;
inline Q determinant(const std::vector<Point>& vertices,const Point& p){
    std::array<Point,3> jac{};
    static constexpr int signs[8][3]={{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
        {-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
    static constexpr int tet[4][3]={{-1,-1,-1},{1,0,0},{0,1,0},{0,0,1}};
    const std::size_t count=vertices.size();
    for(std::size_t a=0;a<count;++a){Point gradient{};
        if(count==8){for(int axis=0;axis<3;++axis){Q value=Q(signs[a][axis])/8;
            for(int k=0;k<3;++k)if(k!=axis)value*=1+signs[a][k]*p[k];
            gradient[axis]=std::move(value);}}
        else if(count==6){const int j=int(a%3),sign=a<3?-1:1;
            static constexpr int dr[3]={-1,1,0},ds[3]={-1,0,1};
            const Q shape=j==0?Q(1-p[0]-p[1]):p[j-1];
            gradient={Q((1+sign*p[2])*dr[j]/2),Q((1+sign*p[2])*ds[j]/2),Q(sign*shape/2)};}
        else for(int axis=0;axis<3;++axis)gradient[axis]=tet[a][axis];
        for(int c=0;c<3;++c)for(int axis=0;axis<3;++axis)jac[c][axis]+=vertices[a][c]*gradient[axis];
    }
    return exact_face_detail::dot(jac[0],exact_face_detail::cross(jac[1],jac[2]));
}
inline Q quadratic_minimum(const Q& a,const Q& b,const Q& c){
    Q lower=std::min(a,c),curvature=a-2*b+c,numerator=a-b;
    if(curvature>0&&numerator>0&&numerator<curvature){const Q value=a-numerator*numerator/curvature;lower=std::min(lower,value);}return lower;
}
inline std::size_t index(const std::array<int,3>& p){return std::size_t(p[0]*9+p[1]*3+p[2]);}
inline Hex split(const Hex& values,int axis,int half){
    Hex result=values;int other[2],at=0;for(int k=0;k<3;++k)if(k!=axis)other[at++]=k;
    for(int i=0;i<3;++i)for(int j=0;j<3;++j){std::array<int,3> p{};p[other[0]]=i;p[other[1]]=j;
        std::array<std::size_t,3> ids;for(int k=0;k<3;++k){p[axis]=k;ids[k]=index(p);}
        const Q a=values[ids[0]],b=values[ids[1]],c=values[ids[2]],ab=(a+b)/2,bc=(b+c)/2,middle=(ab+bc)/2;
        if(half==0){result[ids[0]]=a;result[ids[1]]=ab;result[ids[2]]=middle;}
        else{result[ids[0]]=middle;result[ids[1]]=bc;result[ids[2]]=c;}
    }return result;
}
// Exact Sturm signs for fixed degree at most five. Endpoint factors are
// removed exactly, so only roots in (0,1) affect this sufficient proof.
// Euclidean degrees strictly decrease; no numerical root search is used.
inline bool root_free_unit(std::vector<Q> polynomial){
    auto trim=[](std::vector<Q>& p){while(!p.empty()&&p.back()==0)p.pop_back();};
    trim(polynomial);if(polynomial.empty()||polynomial.size()>6)return false;
    while(polynomial.size()>1&&polynomial.front()==0)polynomial.erase(polynomial.begin());
    while(polynomial.size()>1&&std::accumulate(polynomial.begin(),polynomial.end(),Q(0))==0){
        std::vector<Q> quotient(polynomial.size()-1);Q carry=polynomial.back();quotient.back()=carry;
        for(std::size_t j=polynomial.size()-2;j>0;--j){carry=polynomial[j]+carry;quotient[j-1]=carry;}
        if(polynomial.front()+carry!=0)return false;
        polynomial=std::move(quotient);trim(polynomial);
    }
    if(polynomial.size()==1)return polynomial.front()!=0;
    std::vector<Q> derivative(polynomial.size()-1);
    for(std::size_t i=1;i<polynomial.size();++i)derivative[i-1]=Q(int(i))*polynomial[i];
    std::vector<std::vector<Q>> sequence;
    sequence.push_back(std::move(polynomial));sequence.push_back(std::move(derivative));
    while(true){
        auto remainder=sequence[sequence.size()-2];const auto& divisor=sequence.back();
        while(remainder.size()>=divisor.size()){
            const Q factor=remainder.back()/divisor.back();const auto shift=remainder.size()-divisor.size();
            for(std::size_t i=0;i<divisor.size();++i)remainder[shift+i]-=factor*divisor[i];
            trim(remainder);
        }
        if(remainder.empty())break;
        for(auto& coefficient:remainder)coefficient=-coefficient;
        sequence.push_back(std::move(remainder));
    }
    auto variations=[&](bool at_one){int previous=0,count=0;
        for(const auto& p:sequence){
            const Q value=at_one?std::accumulate(p.begin(),p.end(),Q(0)):p.front();
            const int sign=value>0?1:value<0?-1:0;
            if(sign){if(previous&&previous!=sign)++count;previous=sign;}
        }return count;
    };
    return variations(false)==variations(true);
}
inline bool positive_quartic_unit(std::vector<Q> polynomial){
    while(!polynomial.empty()&&polynomial.back()==0)polynomial.pop_back();
    if(polynomial.empty()||polynomial.size()>5||polynomial.front()<=0
        ||std::accumulate(polynomial.begin(),polynomial.end(),Q(0))<=0)return false;
    return root_free_unit(std::move(polynomial));
}
inline bool positive_face_quartic(const std::array<Q,9>& face){
    std::array<Q,3> a,b,c;
    for(int j=0;j<3;++j){
        a[j]=face[j]-2*face[3+j]+face[6+j];
        b[j]=2*(face[3+j]-face[j]);c[j]=face[j];
    }
    if(std::any_of(a.begin(),a.end(),[](const Q& x){return x<=0;}))return false;
    auto power=[](const std::array<Q,3>& p){return std::array<Q,3>{{p[0],2*(p[1]-p[0]),p[0]-2*p[1]+p[2]}};};
    const auto aa=power(a),bb=power(b),cc=power(c);std::vector<Q> discriminant(5,Q(0));
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)discriminant[i+j]+=4*aa[i]*cc[j]-bb[i]*bb[j];
    // f=a(v)*(u+b(v)/(2a(v)))^2 + (4ac-b^2)/(4a(v)).
    return positive_quartic_unit(std::move(discriminant));
}
// Positive boundary plus absence of interior stationary points is a
// sufficient global minimum proof, without a Hessian sign assumption.
inline bool positive_stationary_free_face(const std::array<Q,9>& face){
    for(int side:{0,2}){
        if(quadratic_minimum(face[3*side],face[3*side+1],face[3*side+2])<=0
            ||quadratic_minimum(face[side],face[3+side],face[6+side])<=0)return false;
    }
    std::array<Q,3> a,b,c;
    for(int j=0;j<3;++j){a[j]=face[j]-2*face[3+j]+face[6+j];b[j]=2*(face[3+j]-face[j]);c[j]=face[j];}
    auto power=[](const std::array<Q,3>& p){return std::array<Q,3>{{p[0],2*(p[1]-p[0]),p[0]-2*p[1]+p[2]}};};
    const auto aa=power(a),bb=power(b),cc=power(c);std::vector<Q> stationary(6,Q(0));
    // f=a(v)u^2+b(v)u+c(v). Every interior stationary point gives
    // P(v)=4a^2*c'-2ab*b'+a'*b^2=0, including a(v)=b(v)=0.
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=1;k<3;++k){
        stationary[i+j+k-1]+=4*aa[i]*aa[j]*Q(k)*cc[k]-2*aa[i]*bb[j]*Q(k)*bb[k]+Q(k)*aa[k]*bb[i]*bb[j];
    }
    return root_free_unit(std::move(stationary));
}
inline bool positive_monotone_face(const Hex& values){
    for(int axis=0;axis<3;++axis){
        bool increasing=true,decreasing=true;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k){
            std::array<int,3> p{i,j,k};if(p[axis]==2)continue;
            auto next=p;++next[axis];const Q difference=values[index(next)]-values[index(p)];
            increasing=increasing&&difference>0;decreasing=decreasing&&difference<0;
        }
        if(!increasing&&!decreasing)continue;
        const int side=increasing?0:2;int other[2],at=0;
        for(int k=0;k<3;++k)if(k!=axis)other[at++]=k;
        std::array<Q,9> face;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            std::array<int,3> p{};p[axis]=side;p[other[0]]=i;p[other[1]]=j;
            face[std::size_t(3*i+j)]=values[index(p)];
        }
        std::array<Q,3> yy,zz;Q cross_upper=0;
        for(int j=0;j<3;++j)yy[j]=2*(face[6+j]-2*face[3+j]+face[j]);
        for(int i=0;i<3;++i)zz[i]=2*(face[3*i+2]-2*face[3*i+1]+face[3*i]);
        for(int i=0;i<2;++i)for(int j=0;j<2;++j){
            const Q mixed=4*(face[3*(i+1)+j+1]-face[3*(i+1)+j]-face[3*i+j+1]+face[3*i+j]);
            const Q magnitude=mixed<0?Q(-mixed):mixed;cross_upper=std::max(cross_upper,magnitude);
        }
        const Q a=*std::min_element(yy.begin(),yy.end()),c=*std::min_element(zz.begin(),zz.end());
        const Q determinant=a*c-cross_upper*cross_upper;
        if(a>0&&c>0&&determinant>0){
            // Bound the quadratic remainder in |delta| by [[a,-B],[-B,c]].
            // Only this midpoint proof requires the full positive Hessian.
            static constexpr int weights[3]={1,2,1};Q value=0,dy=0,dz=0;
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)value+=face[3*i+j]*weights[i]*weights[j];
            value/=16;
            for(int j=0;j<3;++j)dy+=(face[6+j]-face[j])*weights[j];
            for(int i=0;i<3;++i)dz+=(face[3*i+2]-face[3*i])*weights[i];
            dy/=4;dz/=4;
            const Q mixed=dy*dz,magnitude=mixed<0?Q(-mixed):mixed;
            const Q bound=value-(c*dy*dy+2*cross_upper*magnitude+a*dz*dz)/(2*determinant);
            if(bound>0)return true;
        }
        // Schur positivity has its own sufficient conditions and remains
        // valid for a singular/indefinite full Hessian, e.g. (u-v)^2+eps.
        if(positive_face_quartic(face))return true;
        if(positive_stationary_free_face(face))return true;
    }
    return false;
}
inline bool positive_hex(const Hex& values,int depth){
    if(std::all_of(values.begin(),values.end(),[](const Q& x){return x>0;}))return true;
    for(int i:{0,2})for(int j:{0,2})for(int k:{0,2})if(values[index({i,j,k})]<=0)return false;
    // Tensor Bernstein coefficients in the other two axes are nonnegative
    // partition-of-unity weights of these exact axis-quadratic polynomials.
    for(int axis=0;axis<3;++axis){int other[2],at=0;for(int k=0;k<3;++k)if(k!=axis)other[at++]=k;bool positive=true;
        for(int i=0;i<3&&positive;++i)for(int j=0;j<3&&positive;++j){std::array<int,3> p{};p[other[0]]=i;p[other[1]]=j;std::array<Q,3> lane;
            for(int k=0;k<3;++k){p[axis]=k;lane[k]=values[index(p)];}
            positive=quadratic_minimum(lane[0],lane[1],lane[2])>0;}
        if(positive)return true;
    }
    if(depth==0)return positive_monotone_face(values);
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)for(int k=0;k<2;++k){
        const auto child=split(split(split(values,0,i),1,j),2,k);if(!positive_hex(child,depth-1))return false;
    }return true;
}
inline bool positive(const std::vector<MV3>& corners,double reference_scale,int depth,std::vector<Q>* coefficients=nullptr){
    if((corners.size()!=4&&corners.size()!=6&&corners.size()!=8)||depth<0
            ||!std::isfinite(reference_scale)||reference_scale==0.)return false;
    std::vector<Point> vertices;vertices.reserve(corners.size());
    for(const auto& x:corners){Point p;for(int k=0;k<3;++k){if(!std::isfinite(x[k]))return false;p[k]=exact_face_detail::dyadic(x[k]);}vertices.push_back(std::move(p));}
    const Q scale=exact_face_detail::dyadic(reference_scale);
    if(vertices.size()==4){const Q value=determinant(vertices,Point{})/scale;if(value<=0)return false;if(coefficients)*coefficients={value};return true;}
    if(vertices.size()==6){std::vector<Q> values;for(const auto& p:std::array<std::array<int,2>,3>{{{0,0},{1,0},{0,1}}}){
        const Q a=determinant(vertices,{Q(p[0]),Q(p[1]),Q(-1)})/scale,
                middle=determinant(vertices,{Q(p[0]),Q(p[1]),Q(0)})/scale,
                c=determinant(vertices,{Q(p[0]),Q(p[1]),Q(1)})/scale,
                b=2*middle-(a+c)/2;
        if(quadratic_minimum(a,b,c)<=0)return false;
        values.insert(values.end(),{a,b,c});}if(coefficients)*coefficients=std::move(values);return true;}
    Hex values;for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k)
        values[index({i,j,k})]=determinant(vertices,{Q(i-1),Q(j-1),Q(k-1)})/scale;
    for(int axis=0;axis<3;++axis){const auto old=values;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k){std::array<int,3> p{i,j,k};if(p[axis]!=1)continue;
            auto low=p,high=p;low[axis]=0;high[axis]=2;values[index(p)]=2*old[index(p)]-(old[index(low)]+old[index(high)])/2;}}
    const bool proved=positive_hex(values,depth);if(proved&&coefficients)coefficients->assign(values.begin(),values.end());return proved;
}
inline bool low_hex_point(const Hex& values,const Q& threshold,int depth){
    for(int i:{0,2})for(int j:{0,2})for(int k:{0,2})if(values[index({i,j,k})]<=threshold)return true;
    if(depth==0)return false;
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)for(int k=0;k<2;++k)
        if(low_hex_point(split(split(split(values,0,i),1,j),2,k),threshold,depth-1))return true;
    return false;
}
// Complete only floating UNKNOWN. Verdict1 proves the full EPS_J floor;
// verdict2 additionally has an actual exact low-point witness. Verdict3
// proves positivity without settling that diagnostic band at this depth.
// Only failure of the original strict-positive proof remains UNKNOWN0.
inline std::int64_t contact_verdict(const std::vector<MV3>& corners,double reference_scale,std::int64_t floating,int depth=3){
    if(floating!=0)return floating;
    std::vector<Q> values;if(!positive(corners,reference_scale,depth,&values))return 0;
    const Q floor=exact_face_detail::dyadic(EPS_J);
    if(corners.size()==4)return values[0]>floor?1:2;
    if(corners.size()==6){Q lower=quadratic_minimum(values[0],values[1],values[2]);
        for(int j:{3,6})lower=std::min(lower,quadratic_minimum(values[j],values[j+1],values[j+2]));
        return lower>floor?1:2;}
    Hex polynomial,margin;std::copy(values.begin(),values.end(),polynomial.begin());
    for(std::size_t j=0;j<27;++j)margin[j]=polynomial[j]-floor;
    if(positive_hex(margin,depth))return 1;
    return low_hex_point(polynomial,floor,depth)?2:CONTACT_CELL_POSITIVE_UNCLASSIFIED;
}
} // namespace exact_cell_detail
// Raw floating tau/bmin remain diagnostics of that attempted certificate.
// This completion supplies no floating motion/reuse radius.
inline std::int64_t complete_contact_cell_verdict(const double X[8][3],int count,double ref,std::int64_t floating){
    if((count!=4&&count!=6&&count!=8)||!std::isfinite(ref)||ref==0.)return 0;
    if(floating!=0)return floating;
    try{std::vector<MV3> corners;corners.reserve(std::size_t(count));
        for(int a=0;a<count;++a)corners.push_back({X[a][0],X[a][1],X[a][2]});
        return exact_cell_detail::contact_verdict(corners,ref,floating);
    }catch(const std::bad_alloc&){return 0;}
}

// Current-corner contact validity requires a certified positive cell map.
// Mirrors membership.py cell_valid.
inline bool membership_cell_valid(const std::vector<MV3>& corners,double ref) {
    if(!std::isfinite(ref)||ref==0.)return false;
    std::int64_t verdict=0; double diag=0.;
    const int n=int(corners.size());
    if(n!=4&&n!=6&&n!=8)return false;
    if(n==8) { double X[8][3]; for(int a=0;a<8;++a) for(int d=0;d<3;++d) X[a][d]=corners[a][d]; hex_validity_one(X,ref,3,verdict,diag); }
    else if(n==6) { double X[6][3]; for(int a=0;a<6;++a) for(int d=0;d<3;++d) X[a][d]=corners[a][d]; wedge_validity_one(X,ref,3,verdict,diag); }
    else { double X[4][3]; for(int a=0;a<4;++a) for(int d=0;d<3;++d) X[a][d]=corners[a][d]; tet_validity_one(X,ref,verdict,diag); }
    if(contact_cell_positive(verdict))return true;
    return verdict==0 && exact_cell_detail::positive(corners,ref,3);
}

// The body's certified answer: INSIDE if a valid live cell certifies the point, OUTSIDE if every candidate (current
// corner box containing the point) certifies OUTSIDE, else INDETERMINATE. Invalid
// candidates may exclude their image but never certify INSIDE. Mirrors
// imppy/contact/membership.py MasterCells.classify, including existing counters.
class MembershipIndex {
public:
    MembershipIndex(const MembershipCells& cells,const double* coordinates,size_t nodes) : cells_(cells),xyz_(coordinates) {
        const size_t k=cells.nvert.size();
        if(cells.vertices.size()!=8*k) throw std::invalid_argument("membership: 8 vertex slots per cell");
        if(cells.refs.size()!=k) throw std::invalid_argument("membership: one reference scale per cell");
        valid_.assign(k,-1); counted_.assign(k,0); nonfinite_.assign(k,0);
        lower_.resize(k); upper_.resize(k);
        for(size_t c=0;c<k;++c) {
            const int n=cells.nvert[c];
            if(n!=4 && n!=6 && n!=8) throw std::invalid_argument("membership: a master cell has neither 4, 6 nor 8 corners");
            std::array<double,3> lo{INFINITY,INFINITY,INFINITY},hi{-INFINITY,-INFINITY,-INFINITY};
            for(int j=0;j<n;++j) {
                const std::int64_t v=cells.vertices[8*c+j];
                if(v<0 || size_t(v)>=nodes) throw std::invalid_argument("membership: invalid master cell vertex");
                for(int d=0;d<3;++d) {
                    if(!std::isfinite(xyz_[3*v+d])) nonfinite_[c]=1;
                    lo[d]=std::min(lo[d],xyz_[3*v+d]); hi[d]=std::max(hi[d],xyz_[3*v+d]);
                }
            }
            // a cell with a non-finite corner is a candidate for every point and invalid
            if(nonfinite_[c]) { lo={-INFINITY,-INFINITY,-INFINITY}; hi={INFINITY,INFINITY,INFINITY}; }
            lower_[c]=lo; upper_[c]=hi;
            for(int d=0;d<3;++d) { global_lower_[d]=std::min(global_lower_[d],lo[d]); global_upper_[d]=std::max(global_upper_[d],hi[d]); }
        }
    }
    // (diagnostic only) the five-tetrahedron hull answer
    bool hull_contains(const double* p) const {
        if(lower_.empty()) return false;
        for(int d=0;d<3;++d) if(!(global_lower_[d]<=p[d] && p[d]<=global_upper_[d])) return false;
        std::vector<std::array<double,3>> corners;
        for(size_t c=0;c<lower_.size();++c) {
            bool near=true;
            for(int d=0;d<3;++d) near&=lower_[c][d]<=p[d] && p[d]<=upper_[c][d];
            if(!near) continue;
            const int n=cells_.nvert[c];
            corners.resize(size_t(n));
            for(int j=0;j<n;++j) { const std::int64_t v=cells_.vertices[8*c+j]; corners[size_t(j)]={xyz_[3*v],xyz_[3*v+1],xyz_[3*v+2]}; }
            if(membership_point_in_cell(p,corners)) return true;
        }
        return false;
    }
    // `count` false (the record's inside flag): the same answer, no counter touched
    int classify(const double* p,bool count=true) const {
        int result=MEMBERSHIP_OUTSIDE,cause=-1;
        if(!(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))) { result=MEMBERSHIP_INDETERMINATE; cause=0; }
        else if(!lower_.empty()) {
            bool inside_global=true;
            for(int d=0;d<3;++d) inside_global=inside_global && global_lower_[d]<=p[d] && p[d]<=global_upper_[d];
            if(inside_global) {
                std::vector<MV3> corners;
                for(size_t c=0;c<lower_.size();++c) {
                    bool near=true;
                    for(int d=0;d<3;++d) near=near && lower_[c][d]<=p[d] && p[d]<=upper_[c][d];
                    if(!near) continue;
                    const int n=cells_.nvert[c];
                    corners.resize(size_t(n));
                    for(int j=0;j<n;++j) { const std::int64_t v=cells_.vertices[8*c+j]; corners[size_t(j)]={xyz_[3*v],xyz_[3*v+1],xyz_[3*v+2]}; }
                    if(valid_[c]<0) valid_[c]=!nonfinite_[c] && membership_cell_valid(corners,cells_.refs[c]) ? 1 : 0;
                    if(count && valid_[c]==0 && !counted_[c]) { counted_[c]=1; ++invalid_cells; }
                    const auto answer=membership_classify_cell(p,corners,valid_[c]!=0);
                    if(count) { boxes_max=std::max<std::int64_t>(boxes_max,answer.boxes); boxes_total+=answer.boxes; }
                    if(answer.code==MEMBERSHIP_INSIDE) { result=MEMBERSHIP_INSIDE; cause=-1; break; }
                    if(answer.code==MEMBERSHIP_INDETERMINATE) {
                        result=MEMBERSHIP_INDETERMINATE;
                        if(cause<0) cause=valid_[c]==0 ? 0 : answer.cause==MEMBERSHIP_BUDGET ? 2 : 1;
                    }
                }
            }
        }
        if(count) {
            ++classified[result==MEMBERSHIP_INSIDE ? 0 : result==MEMBERSHIP_OUTSIDE ? 1 : 2];
            if(result==MEMBERSHIP_INDETERMINATE) ++indeterminate_cause[size_t(cause)];
        }
        return result;
    }
    bool contains(const double* p) const { return classify(p)==MEMBERSHIP_INSIDE; }
    // counters: INSIDE / OUTSIDE / INDETERMINATE answers; INDETERMINATE by cause (invalid cell, band, budget);
    // cells whose validity certificate refused; the most boxes one cell query took; (cost) the boxes processed
    mutable std::array<std::int64_t,3> classified{},indeterminate_cause{};
    mutable std::int64_t invalid_cells=0,boxes_max=0,boxes_total=0;
private:
    const MembershipCells& cells_;
    const double* xyz_;
    mutable std::vector<signed char> valid_,counted_;
    std::vector<unsigned char> nonfinite_;
    std::vector<std::array<double,3>> lower_,upper_;
    std::array<double,3> global_lower_{INFINITY,INFINITY,INFINITY},global_upper_{-INFINITY,-INFINITY,-INFINITY};
};

// The rule on one candidate (gap, dip); returns whether it was flipped.
inline bool membership_flip(double& gap,double& dip) {
    const double g=gap,d=dip;
    gap=-std::sqrt(g*g+d*d); dip=0.;
    return true;
}

}  // namespace ck
