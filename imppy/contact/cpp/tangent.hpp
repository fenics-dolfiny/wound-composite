// Analytic loaded-friction comparison, mirrored from contact/tangent.py.
// Endpoint-local geometry and transient frozen-history views only: no
// persistent history, Python calls, FD or MPI phases.
#pragma once
#include "state.hpp"
#include "law.hpp"
#include <map>
#include <limits>
#include <numeric>
#include <boost/multiprecision/cpp_int.hpp>
#include "../../cpp/numerics_cpp/exact_binary64.hpp"

namespace ck { namespace tangent_detail {
inline double down(double x) { return adjacent(x,false); }
inline double up(double x) { return adjacent(x,true); }
inline double add_up(double a,double b) { return positive_sum_up(a,b); }
inline double mul_up(double a,double b) { return positive_product_up(a,b); }
inline double div_up(double a,double b) {
    if(!std::isfinite(b)||b<=0.) throw std::invalid_argument("nonregular contact geometry denominator");
    if(a==0.) return 0.;
    const double v=up(a/b);
    if(!std::isfinite(v)) throw std::invalid_argument("nonfinite contact geometry bound");
    return v;
}
inline double power_product(double value,double multiplier,int power) {
    if(value==0. || multiplier==0.) return 0.;
    int ea,eb; const double a=std::frexp(value,&ea),b=std::frexp(multiplier,&eb);
    const double out=std::ldexp(mul_up(a,b),ea+eb+power);
    if(!std::isfinite(out)) throw std::invalid_argument("nonfinite contact geometry bound");
    return up(out);
}
struct Interval { double lo=0.,hi=0.; Interval()=default; Interval(double v):lo(v),hi(v) {} Interval(double l,double h):lo(l),hi(h) {} };
inline Interval plus(Interval a,Interval b) { return {down(a.lo+b.lo),up(a.hi+b.hi)}; }
inline Interval neg(Interval a) { return {-a.hi,-a.lo}; }
inline Interval minus(Interval a,Interval b) { return plus(a,neg(b)); }
inline Interval times(Interval a,Interval b) {
    if((a.lo==0.&&a.hi==0.)||(b.lo==0.&&b.hi==0.)) return {};
    const double v[4]={a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    return {down(*std::min_element(v,v+4)),up(*std::max_element(v,v+4))};
}
struct SmallIntervals {
    // All triangle/quad chart temporaries fit inline; general polygons retain
    // a bounded-by-input fallback without changing the interval arithmetic.
    std::array<Interval,16> local{}; std::vector<Interval> large; size_t count=0;
    SmallIntervals()=default;
    explicit SmallIntervals(size_t n):count(n) {if(n>local.size()) large.resize(n);}
    size_t size() const {return count;}
    Interval* begin() {return count>local.size()?large.data():local.data();}
    const Interval* begin() const {return count>local.size()?large.data():local.data();}
    Interval* end() {return begin()+count;}
    const Interval* end() const {return begin()+count;}
    Interval& operator[](size_t i) {return begin()[i];}
    Interval operator[](size_t i) const {return begin()[i];}
};
struct Matrix {
    size_t rows=0,columns=0; SmallIntervals values;
    Matrix()=default;
    Matrix(size_t r,size_t c):rows(r),columns(c),values(r*c) {}
    Interval& operator()(size_t r,size_t c) { return values[r*columns+c]; }
    Interval operator()(size_t r,size_t c) const { return values[r*columns+c]; }
};
// Borrow a contiguous row or its transpose for immediate products and norms.
// The owning matrix must remain alive and unmodified while the view is used.
struct MatrixVectorView {
    const Interval* values; size_t rows,columns;
    // One dimension is one, so one coordinate is always zero.
    Interval operator()(size_t r,size_t c) const { return values[r+c]; }
};
inline MatrixVectorView row_view(const Matrix& a,size_t r) { return {a.values.begin()+r*a.columns,1,a.columns}; }
inline MatrixVectorView row_view(Matrix&&,size_t)=delete;
inline MatrixVectorView row_view(const Matrix&&,size_t)=delete;
inline MatrixVectorView trans(MatrixVectorView a) { return {a.values,a.columns,a.rows}; }
inline Matrix eye(size_t n) { Matrix out(n,n); for(size_t i=0;i<n;++i) out(i,i)=1.; return out; }
inline Matrix trans(const Matrix& a) { Matrix o(a.columns,a.rows); for(size_t i=0;i<a.rows;++i) for(size_t j=0;j<a.columns;++j) o(j,i)=a(i,j); return o; }
inline Matrix plus(const Matrix& a,const Matrix& b) {
    if(a.rows!=b.rows||a.columns!=b.columns) throw std::logic_error("contact interval shape");
    Matrix o(a.rows,a.columns); for(size_t i=0;i<o.values.size();++i) o.values[i]=plus(a.values[i],b.values[i]); return o;
}
inline Matrix neg(Matrix a) { for(auto& v:a.values) v=neg(v); return a; }
inline Matrix minus(const Matrix& a,const Matrix& b) { return plus(a,neg(b)); }
inline Matrix times(Interval a,Matrix b) { for(auto& v:b.values) v=times(a,v); return b; }
template<class Left,class Right>
inline Matrix product(const Left& a,const Right& b) {
    if(a.columns!=b.rows) throw std::logic_error("contact interval product shape");
    Matrix o(a.rows,b.columns);
    for(size_t k=0;k<a.columns;++k) for(size_t i=0;i<a.rows;++i) for(size_t j=0;j<b.columns;++j)
        o(i,j)=plus(o(i,j),times(a(i,k),b(k,j)));
    return o;
}
inline Matrix row(const Matrix& a,size_t r) { Matrix o(1,a.columns); for(size_t j=0;j<a.columns;++j) o(0,j)=a(r,j); return o; }
inline Matrix columns(const Matrix& a,const std::vector<size_t>& ids) {
    Matrix o(a.rows,ids.size()); for(size_t i=0;i<a.rows;++i) for(size_t j=0;j<ids.size();++j) o(i,j)=a(i,ids[j]); return o;
}
inline Interval dot(const Matrix& a,const Matrix& b) {
    if(a.values.size()!=b.values.size()) throw std::logic_error("contact interval dot shape");
    Interval o; for(size_t i=0;i<a.values.size();++i) o=plus(o,times(a.values[i],b.values[i])); return o;
}
inline Matrix cross_interval(const Matrix& a,const Matrix& b) {
    Matrix o(1,3); for(size_t i=0;i<3;++i) {const auto j=(i+1)%3,k=(i+2)%3; o(0,i)=minus(times(a.values[j],b.values[k]),times(a.values[k],b.values[j]));} return o;
}
inline double norm_upper(const Interval* begin,const Interval* end) {
    double scale=0.;
    for(auto p=begin;p!=end;++p) {
        const auto v=*p;
        if(!std::isfinite(v.lo)||!std::isfinite(v.hi)) throw std::invalid_argument("nonfinite contact operator");
        scale=std::max(scale,std::max(std::abs(v.lo),std::abs(v.hi)));
    }
    if(scale==0.) return 0.;
    double sum=0.;
    for(auto p=begin;p!=end;++p) {
        const auto v=*p;
        const double x=std::max(std::abs(v.lo),std::abs(v.hi));
        if(x!=0.) {const double q=up(x/scale);sum=add_up(sum,mul_up(q,q));}
    }
    return mul_up(scale,up(std::sqrt(sum)));
}
inline double norm_upper(const Matrix& a) { return norm_upper(a.values.begin(),a.values.end()); }
inline double norm_upper(MatrixVectorView a) { return norm_upper(a.values,a.values+a.rows*a.columns); }
inline std::pair<double,double> norm_bounds(const Matrix& a) {
    double scale=0.;
    for(auto v:a.values) scale=std::max(scale,v.lo>0.?v.lo:v.hi<0.?-v.hi:0.);
    double lower=scale;
    if(scale>0.) {
        double total=0.;
        for(auto interval:a.values) {
            const double v=interval.lo>0.?interval.lo:interval.hi<0.?-interval.hi:0.;
            const double q=std::max(0.,down(v/scale));total=std::max(0.,down(total+std::max(0.,down(q*q))));
        }
        lower=std::max(lower,down(scale*std::max(0.,down(std::sqrt(total)))));
    }
    return {lower,norm_upper(a)};
}
inline Matrix unit(const Matrix& a) { const auto [lo,hi]=norm_bounds(a); if(!(lo>0.)) throw std::invalid_argument("unresolved contact normal denominator"); return times({down(1./hi),up(1./lo)},a); }
inline Matrix mid(const Matrix& a) { Matrix o(a.rows,a.columns); for(size_t k=0;k<a.values.size();++k) o.values[k]=.5*a.values[k].lo+.5*a.values[k].hi; return o; }
inline Matrix coordinate_intervals(const std::vector<V3>& points) {
    Matrix o(points.size(),3); for(size_t i=0;i<points.size();++i) for(size_t j=0;j<3;++j) {
        const double p=points[i][j]; o(i,j)=p==0.?Interval{}:Interval{down(down(p)),up(up(p))};
    } return o;
}
struct ScaledPoints { std::vector<V3> points; int exponent=0; };
inline ScaledPoints scaled_points(const std::vector<Node>& ids,const double* coords,size_t count) {
    if(ids.empty()) throw std::invalid_argument("empty contact geometry");
    ScaledPoints out; double maximum=0.;
    for(Node v:ids) if(v<0||size_t(v)>=count) throw std::invalid_argument("invalid contact geometry vertex");
    const V3 origin{coords[3*ids[0]],coords[3*ids[0]+1],coords[3*ids[0]+2]};
    for(Node v:ids) { V3 x=sub({coords[3*v],coords[3*v+1],coords[3*v+2]},origin); for(double c:x) maximum=std::max(maximum,std::abs(c)); out.points.push_back(x); }
    if(!std::isfinite(maximum)||!(maximum>0.)) throw std::invalid_argument("degenerate contact geometry extent");
    std::frexp(maximum,&out.exponent);
    for(auto& p:out.points) for(auto& c:p) { const double raw=c; c=std::ldexp(c,-out.exponent);
        if(!std::isfinite(c)||(raw!=0.&&c==0.)) throw std::invalid_argument("unresolved normalized contact geometry"); }
    return out;
}
struct FrameEnvelope { std::vector<Node> vertices; int exponent=0; std::vector<double> beta,norm; };
inline FrameEnvelope frame_envelope(const std::vector<Node>& ids,const double* coords,size_t count) {
    const auto scaled=scaled_points(ids,coords,count); const auto m=ids.size(); const auto X=coordinate_intervals(scaled.points);
    Matrix area(1,3); for(size_t j=0;j<m;++j) area=plus(area,cross_interval(row(X,j),row(X,(j+1)%m)));
    const double length=norm_bounds(area).first; const auto n=unit(area);
    std::vector<double> coefficient(m,0.); if(m==4) coefficient={-.25,.25,.25,-.25}; else { coefficient[0]=-1.; coefficient[1]=1.; }
    Matrix c(1,m); for(size_t j=0;j<m;++j) c(0,j)=coefficient[j];
    const auto e=product(c,X); const auto s=dot(n,e); const auto edge=minus(e,times(s,n)); const double edge_length=norm_bounds(edge).first;
    if(!(length>0.)||!(edge_length>0.)) throw std::invalid_argument("degenerate contact material frame");
    const double E=norm_upper(e),sabs=std::max(std::abs(s.lo),std::abs(s.hi)),root2=up(std::sqrt(2.));
    std::vector<double> an(m),at(m),ds(m);
    for(size_t j=0;j<m;++j) {
        const auto delta=minus(row(X,(j+1)%m),row(X,(j+m-1)%m));
        an[j]=div_up(mul_up(root2,norm_upper(delta)),length);
        at[j]=div_up(add_up(mul_up(root2,std::abs(coefficient[j])),mul_up(add_up(sabs,E),an[j])),edge_length);
        ds[j]=add_up(mul_up(E,an[j]),std::abs(coefficient[j]));
    }
    FrameEnvelope out{ids,scaled.exponent,std::vector<double>(m*m),std::vector<double>(m)};
    for(size_t j=0;j<m;++j) {
        out.norm[j]=up(std::hypot(an[j],at[j]));
        for(size_t k=0;k<m;++k) {
            const double adjacent=std::abs(double(k==(j+1)%m)-double(k==(j+m-1)%m));
            const double nn=add_up(div_up(mul_up(adjacent,up(std::sqrt(6.))),length),mul_up(3.,mul_up(an[j],an[k])));
            double uu=mul_up(add_up(E,sabs),nn);
            uu=add_up(uu,add_up(mul_up(std::abs(coefficient[j]),an[k]),mul_up(std::abs(coefficient[k]),an[j])));
            uu=add_up(uu,add_up(mul_up(ds[j],an[k]),mul_up(ds[k],an[j])));
            const double tt=add_up(div_up(uu,edge_length),mul_up(3.,mul_up(at[j],at[k])));
            out.beta[j*m+k]=add_up(add_up(mul_up(an[k],an[j]),nn),add_up(mul_up(add_up(mul_up(2.,an[k]),at[k]),at[j]),tt));
        }
    } return out;
}
inline std::optional<double> coercivity(const Matrix& H) {
    if(!H.rows) return INFINITY;
    for(auto x:H.values) if(!std::isfinite(x.lo)||!std::isfinite(x.hi)) throw std::invalid_argument("nonfinite closest-parameter Hessian enclosure");
    if(H.rows==1) { if(H(0,0).lo>0.) return H(0,0).lo; if(H(0,0).hi<0.) return {}; }
    else {
        const auto det=minus(times(H(0,0),H(1,1)),times(H(0,1),H(1,0)));
        if(std::min(H(0,0).lo,H(1,1).lo)>0.&&det.lo>0.) return std::max(0.,down(det.lo/up(H(0,0).hi+H(1,1).hi)));
        if(std::min(H(0,0).hi,H(1,1).hi)<0.||det.hi<0.) return {};
    }
    throw std::invalid_argument("loaded friction has a nonregular closest-parameter tangent");
}
struct Chart { Matrix T,D,H; double lower=0.; };
struct InteriorSurface { Matrix normal,curvature; double area_lower=0.; };
struct ChartData { Matrix r; std::vector<double> a; std::vector<Chart> charts; int exponent=0;
    std::optional<InteriorSurface> interior; };
inline bool strict_interior_chart(const std::vector<double>& weights,std::optional<V2> xi) {
    const auto m=weights.size();
    if((m!=3&&m!=4)||std::any_of(weights.begin(),weights.end(),[](double w){return !std::isfinite(w)||!(w>0.);})) return false;
    if(m==3)return true;
    if(!xi)xi=V2{weights[1]+weights[2]-weights[0]-weights[3],weights[2]+weights[3]-weights[0]-weights[1]};
    return std::isfinite((*xi)[0])&&std::isfinite((*xi)[1])&&std::abs((*xi)[0])<1.&&std::abs((*xi)[1])<1.;
}
inline Matrix cross_matrix_interval(const Matrix& v) {
    if(v.values.size()!=3)throw std::logic_error("contact cross-operator shape");
    Matrix out(3,3);out(0,1)=neg(v.values[2]);out(0,2)=v.values[1];
    out(1,0)=v.values[2];out(1,2)=neg(v.values[0]);out(2,0)=neg(v.values[1]);out(2,1)=v.values[0];return out;
}
struct InteriorGeometry { V3 normal; double penetration=0.; };
inline std::optional<InteriorGeometry> regular_interior_geometry(const ChartData& data,const V3& outward) {
    if(!data.interior)return std::nullopt;
    if(!finite3(outward))throw std::invalid_argument("invalid strict-interior outward normal");
    Matrix direction(1,3);for(size_t j=0;j<3;++j)direction(0,j)=outward[j];
    const auto orientation=dot(data.interior->normal,direction);
    const double sign=orientation.lo>0.?1.:orientation.hi<0.?-1.:0.;
    if(sign==0.)throw std::invalid_argument("unresolved strict-interior surface orientation");
    const auto T=mid(data.charts.front().T);V3 u{},v{};
    for(size_t j=0;j<3;++j){u[j]=T(j,0).lo;v[j]=T(j,1).lo;}
    const auto area=cross(u,v);const double length=std::hypot(area[0],area[1],area[2]);
    if(!std::isfinite(length)||!(length>0.))throw std::invalid_argument("nonregular strict-interior surface normal");
    InteriorGeometry out{divs(scl(sign,area),length),0.};
    const auto relative=mid(data.r);V3 r{};for(size_t j=0;j<3;++j)r[j]=relative.values[j].lo;
    out.penetration=std::ldexp(-((out.normal[0]*r[0]+out.normal[1]*r[1])+out.normal[2]*r[2]),data.exponent);
    if(!std::isfinite(out.penetration))throw std::invalid_argument("nonfinite strict-interior normal depth");
    return out;
}
inline ChartData prepare_chart(const std::vector<Node>& vertices,const std::vector<double>& weights,const double* coords,size_t count,Node slave,std::optional<V2> xi) {
    const auto m=vertices.size(); if(weights.size()!=m) throw std::invalid_argument("contact closest-chart weight shape");
    auto ids=vertices; ids.push_back(slave); auto points=scaled_points(ids,coords,count);
    auto all=coordinate_intervals(points.points); Matrix X(m,3); for(size_t i=0;i<m;++i) for(size_t j=0;j<3;++j) X(i,j)=all(i,j);
    Matrix w(1,m); for(size_t j=0;j<m;++j) w(0,j)=weights[j];
    ChartData out; out.exponent=points.exponent; out.r=minus(row(all,m),product(w,X));
    const bool interior=strict_interior_chart(weights,xi);Matrix surface_curvature(1,3);
    for(double v:weights) out.a.push_back(-v);
    out.a.push_back(1.);
    auto append=[&](const Matrix& D,const Matrix* curvature,bool required) {
        auto T=product(trans(X),D),H=product(trans(T),T);
        if(curvature) { auto q=dot(out.r,*curvature); Matrix off(2,2); off(0,1)=off(1,0)=1.; H=minus(H,times(q,off)); }
        auto lower=coercivity(H);
        if(!lower) { if(required) throw std::invalid_argument("selected closest chart is not a minimum"); return; }
        if(!(*lower>0.)) throw std::invalid_argument("loaded friction has a nonregular closest-parameter tangent");
        out.charts.push_back({std::move(T),D,std::move(H),*lower});
    };
    std::vector<size_t> active; for(size_t j=0;j<m;++j) if(weights[j]>0.) active.push_back(j);
    if(m==4) {
        if(!xi) xi=V2{weights[1]+weights[2]-weights[0]-weights[3],weights[2]+weights[3]-weights[0]-weights[1]};
        const auto u=(*xi)[0],v=(*xi)[1]; auto lu=minus(1.,u),hu=plus(1.,u),lv=minus(1.,v),hv=plus(1.,v);
        Matrix D(4,2); const Interval entries[8]={neg(lv),neg(lu),lv,neg(hu),hv,hu,neg(hv),lu};
        for(size_t k=0;k<8;++k) D.values[k]={.25*entries[k].lo,.25*entries[k].hi};
        const auto T=product(trans(X),D),gradient=neg(product(trans(T),trans(out.r)));
        std::vector<size_t> required,weak;
        for(size_t k=0;k<2;++k) { double value=(*xi)[k]; if(std::abs(value)<1.) required.push_back(k);
            else if(!((value<=-1.&&gradient(k,0).lo>0.)||(value>=1.&&gradient(k,0).hi<0.))) weak.push_back(k); }
        Matrix c(1,4); c(0,0)=c(0,2)=.25; c(0,1)=c(0,3)=-.25; const auto curvature=product(c,X);
        surface_curvature=curvature;
        for(size_t mask=0;mask<(size_t(1)<<weak.size());++mask) {
            auto free=required; for(size_t j=0;j<weak.size();++j) if(mask&(size_t(1)<<j)) free.push_back(weak[j]); std::sort(free.begin(),free.end());
            append(columns(D,free),free.size()==2?&curvature:nullptr,!mask||(required.size()==1&&free.size()==2));
        }
    } else if(m==3) {
        Matrix full(3,2); full(0,0)=full(0,1)=-1.; full(1,0)=full(2,1)=1.;
        if(active.size()==3) append(full,nullptr,true);
        else if(active.size()==2) {
            Matrix D(m,1); D(active[0],0)=-1.; D(active[1],0)=1.; append(D,nullptr,true);
            Matrix inward(1,m); for(size_t j=0;j<m;++j) inward(0,j)=-weights[j];
            for(size_t j=0;j<m;++j) if(std::find(active.begin(),active.end(),j)==active.end()) inward(0,j)=inward(0,j).lo+1.;
            if(neg(dot(product(inward,X),out.r)).lo<=0.) append(full,nullptr,false);
        } else {
            if(active.empty()) throw std::invalid_argument("unsupported closest-chart derivative");
            append(Matrix(m,0),nullptr,true); size_t weak=0;
            for(size_t j=0;j<m;++j) if(j!=active[0]) { Matrix D(m,1); D(active[0],0)=-1.; D(j,0)=1.;
                if(neg(dot(trans(product(trans(X),D)),out.r)).lo<=0.) {append(D,nullptr,false); ++weak;} }
            if(weak==2) append(full,nullptr,false);
        }
    } else {
        if(active.size()>2||active.empty()) throw std::invalid_argument("unsupported closest-chart derivative");
        if(active.size()==2) { Matrix D(m,1); D(active[0],0)=-1.; D(active[1],0)=1.; append(D,nullptr,true); }
        else { append(Matrix(m,0),nullptr,true); auto i=active[0]; for(size_t j:{(i+m-1)%m,(i+1)%m}) {
            Matrix D(m,1); D(i,0)=-1.; D(j,0)=1.; if(neg(dot(trans(product(trans(X),D)),out.r)).lo<=0.) append(D,nullptr,false); } }
    }
    if(interior) {
        const auto& T=out.charts.front().T;
        const auto area=cross_interval(trans(columns(T,{0})),trans(columns(T,{1})));
        const double lower=norm_bounds(area).first;
        if(!(lower>0.))throw std::invalid_argument("nonregular strict-interior surface area");
        out.interior=InteriorSurface{unit(area),std::move(surface_curvature),lower};
    }
    return out;
}
// The approximate solve is only a candidate. Its interval residual and the
// certified coercivity supply the error bound, independent of solver rounding.
inline Matrix approximate_solve(const Matrix& H,const Matrix& rhs) {
    auto A=mid(H),b=mid(rhs); Matrix x(H.rows,rhs.columns); if(!H.rows) return x;
    double scale=0.; for(auto v:A.values) scale=std::max(scale,std::abs(v.lo));
    if(!(scale>0.)) throw std::invalid_argument("nonregular closest-parameter solve");
    for(auto& v:A.values) v=v.lo/scale;
    for(auto& v:b.values) v=v.lo/scale;
    if(H.rows==1) for(size_t j=0;j<rhs.columns;++j) x(0,j)=b(0,j).lo/A(0,0).lo;
    else {
        if(std::abs(A(1,0).lo)>std::abs(A(0,0).lo)) {
            for(size_t j=0;j<2;++j) std::swap(A(0,j),A(1,j));
            for(size_t j=0;j<b.columns;++j) std::swap(b(0,j),b(1,j));
        }
        const double f=A(1,0).lo/A(0,0).lo,den=A(1,1).lo-f*A(0,1).lo;
        for(size_t j=0;j<rhs.columns;++j) {const double y=(b(1,j).lo-f*b(0,j).lo)/den; x(1,j)=y; x(0,j)=(b(0,j).lo-A(0,1).lo*y)/A(0,0).lo;}
    }
    for(auto v:x.values) if(!std::isfinite(v.lo)) throw std::invalid_argument("nonfinite closest-parameter solve");
    return x;
}
struct ChartNorms { std::vector<double> relative,normal; Matrix weights;
    double tangent_residual=0.;std::vector<double> tangent_derivative; };
inline ChartNorms differentiate_chart(const ChartData& data) {
    const size_t m=data.a.size()-1;double dl=0.;Matrix n;
    if(data.interior)n=data.interior->normal;
    else {
        const auto distance=norm_bounds(data.r);dl=distance.first;
        if(!(dl>0.))throw std::invalid_argument("loaded friction has unresolved zero closest distance");
        n=times(Interval{down(1./distance.second),up(1./dl)},neg(data.r));
    }
    const auto P=minus(eye(3),product(trans(n),n));
    ChartNorms out{std::vector<double>(m+1),std::vector<double>(m+1),Matrix(m,m+1)};
    double z_upper=0.,factor=0.;
    if(data.interior) {
        const auto& T=data.charts.front().T;const double tn=norm_upper(T),area=data.interior->area_lower;
        const double determinant=std::max(0.,down(area*area));
        const double lower=std::max(0.,down(determinant/mul_up(tn,tn)));
        z_upper=div_up(norm_upper(product(trans(T),trans(data.r))),lower);
        out.tangent_residual=std::min(norm_upper(product(P,trans(data.r))),mul_up(tn,z_upper));
        factor=add_up(1.,mul_up(2.,div_up(mul_up(tn,tn),lower)));out.tangent_derivative.resize(m+1);
    }
    for(const auto& chart:data.charts) {
        const double tn=norm_upper(chart.T);
        const auto transposed_tangent=trans(chart.T);
        Matrix curvature,tangent_u,tangent_v,cross_u,cross_v;
        double tangent_norm_sum=0.,curvature_norm=0.;
        std::array<double,4> local_row_norms{};
        std::vector<double> polygon_row_norms(m>local_row_norms.size()?m:0);
        double* row_norms=m>local_row_norms.size()?polygon_row_norms.data():local_row_norms.data();
        for(size_t k=0;k<=m;++k) {
            auto rhs=times(data.a[k],transposed_tangent);
            if(k<m) rhs=plus(rhs,product(trans(row_view(chart.D,k)),data.r));
            auto parameter=approximate_solve(chart.H,rhs); double error=0.;
            if(chart.H.rows) error=div_up(norm_upper(minus(rhs,product(chart.H,parameter))),chart.lower);
            const auto relative=minus(times(data.a[k],eye(3)),product(chart.T,parameter)); const double extra=mul_up(tn,error);
            out.relative[k]=std::max(out.relative[k],add_up(norm_upper(relative),extra));
            double normal_bound;
            if(!data.interior)normal_bound=div_up(add_up(norm_upper(product(P,relative)),extra),dl);
            else {
                // Projected area derivative with certified implicit-solve error;
                // a regular surface area replaces the removable distance divisor.
                const auto& surface=*data.interior;
                // These surface operators are independent of the perturbed
                // node. Initialize them at first use, after the solve checks.
                if(k==0)curvature=trans(surface.curvature);
                auto Ju=product(curvature,row_view(parameter,1)),Jv=product(curvature,row_view(parameter,0));
                if(k<m){Ju=plus(Ju,times(chart.D(k,0),eye(3)));Jv=plus(Jv,times(chart.D(k,1),eye(3)));}
                if(k==0) {
                    tangent_u=trans(columns(chart.T,{0}));tangent_v=trans(columns(chart.T,{1}));
                    cross_u=cross_matrix_interval(tangent_u);cross_v=cross_matrix_interval(tangent_v);
                }
                const auto derivative=minus(product(cross_u,Jv),product(cross_v,Ju));
                if(k==0) {
                    tangent_norm_sum=add_up(norm_upper(tangent_u),norm_upper(tangent_v));
                    curvature_norm=norm_upper(surface.curvature);
                }
                const double solve_error=mul_up(tangent_norm_sum,mul_up(curvature_norm,error));
                normal_bound=div_up(add_up(norm_upper(product(P,derivative)),solve_error),surface.area_lower);
                const double dT=add_up(add_up(norm_upper(Ju),norm_upper(Jv)),mul_up(2.,mul_up(curvature_norm,error)));
                out.tangent_derivative[k]=std::max(out.tangent_derivative[k],mul_up(mul_up(factor,dT),z_upper));
            }
            out.normal[k]=std::max(out.normal[k],normal_bound);
            for(size_t j=0;j<m;++j) {
                const auto D=row_view(chart.D,j);
                const double parameter_norm=norm_upper(product(D,parameter));
                if(k==0)row_norms[j]=norm_upper(D);
                const double value=add_up(parameter_norm,mul_up(row_norms[j],error));
                out.weights(j,k)=std::max(out.weights(j,k).lo,value);
            }
        }
    } return out;
}
struct GeometryEnvelope {
    std::vector<Node> nodes;
    std::vector<double> values,normal_connection;
};
inline GeometryEnvelope geometry_envelope(const std::vector<Node>& vertices,const std::vector<double>& weights,Node node,
        const V3& friction,const FrameEnvelope& frame,const ChartData& chart,
        std::optional<double> normal_force=std::nullopt,const ChartNorms* differential=nullptr) {
    const auto m=vertices.size(),size=m+1; GeometryEnvelope out; out.nodes=vertices; out.nodes.push_back(node);
    const double force_scale=std::max(std::abs(friction[0]),std::max(std::abs(friction[1]),std::abs(friction[2])));
    if(force_scale==0.) {out.values.resize(size*size);return out;}
    auto norms=differential ? *differential : differentiate_chart(chart); const int exponent=frame.exponent;
    for(auto& v:norms.weights.values) v=power_product(v.lo,1.,exponent-chart.exponent);
    for(auto& v:norms.normal) v=power_product(v,1.,exponent-chart.exponent);
    const double distance=power_product(norm_upper(chart.r),1.,chart.exponent-exponent);
    if(!(distance>0.)) throw std::invalid_argument("loaded friction has zero closest distance");
    std::vector<size_t> order; std::vector<double> bn(size),beta(size*size),a(size),h(size),on(size);
    for(auto v:vertices) {auto p=std::find(frame.vertices.begin(),frame.vertices.end(),v);if(p==frame.vertices.end()) throw std::logic_error("contact frame lost anchor");order.push_back(size_t(p-frame.vertices.begin()));}
    for(size_t i=0;i<m;++i) {bn[i]=frame.norm[order[i]]; for(size_t k=0;k<m;++k) beta[i*size+k]=frame.beta[order[i]*m+order[k]]; a[i]=-weights[i];} a[m]=1.;
    for(size_t i=0;i<size;++i) {h[i]=add_up(std::abs(a[i]),mul_up(distance,bn[i]));on[i]=add_up(norms.normal[i],bn[i]);}
    V3 unit_upper{}; for(size_t d=0;d<3;++d) unit_upper[d]=friction[d]==0.?0.:up(std::abs(friction[d]/force_scale));
    const double F=contact_norm_upper(unit_upper.data(),3),moment=mul_up(distance,F);
    out.values.resize(size*size);
    for(size_t i=0;i<size;++i) for(size_t k=0;k<size;++k) {
        const double W=i<m?norms.weights(i,k).lo:0.;
        double value=mul_up(F,add_up(W,add_up(mul_up(bn[i],norms.relative[k]),mul_up(h[i],on[k]))));
        value=add_up(value,mul_up(moment,beta[i*size+k])); out.values[i*size+k]=power_product(value,force_scale,-exponent);
    }
    // An optional absolute normal-preload connection reuses this same chart.
    // Failure discards only the tighter candidate, never the robust bound.
    if(normal_force) {
        try {
            out.normal_connection.resize(size*size);
            for(size_t i=0;i<size;++i) for(size_t k=0;k<size;++k) {
                const double W=i<m?norms.weights(i,k).lo:0.;
                out.normal_connection[i*size+k]=power_product(
                    add_up(W,mul_up(std::abs(a[i]),norms.normal[k])),*normal_force,-exponent);
            }
        } catch(const std::invalid_argument&) { out.normal_connection.clear(); }
    }
 return out;
}
inline double mass_term(double value,double mass,double m0) {
    if(value==0.||mass==0.) return 0.;
    int ev,em,ei; const double mv=std::frexp(value,&ev),mm=std::frexp(m0,&em),mi=std::frexp(mass,&ei);
    return power_product(mul_up(mv,mv),div_up(mm,mi),2*ev+em-ei);
}
inline double root_mass_ratio(double m0,double mass) {
    if(mass==0.) return 0.;
    int ea,eb; const double a=std::frexp(m0,&ea),b=std::frexp(mass,&eb);
    int power=(ea-eb)/2,odd=(ea-eb)-2*power; if(odd<0) {odd+=2;--power;}
    return up(std::ldexp(std::sqrt((a/b)*(odd?2.:1.)),power));
}
inline double comparison_rate(const std::vector<double>& symmetric,const std::vector<double>& roots) {
    const size_t n=roots.size(); std::vector<double> scaled(n*n); double row_max=0.;
    for(size_t i=0;i<n;++i) {
        double row=0.;
        for(size_t j=0;j<n;++j) {
            const double value=mul_up(mul_up(symmetric[i*n+j],roots[i]),roots[j]);
            scaled[i*n+j]=value;row=add_up(row,value);
        }
        row_max=std::max(row_max,row);
    }
    return std::min(row_max,contact_norm_upper(scaled.data(),scaled.size()));
}
// Mirror of imppy/contact/tangent.py complete_dual_bounds: local node IDs,
// nonnegative stiffness/damping comparison rows and the mass-contracted pair
// step ceiling. These frozen comparisons are not a nonlinear stability proof.
struct Bounds {std::vector<Node> nodes;std::vector<double> stiffness,damping;double step=INFINITY;};
// One evaluation-local lookup for current support and extra history anchors.
// Lookup order never determines physical row order. Common TRI/QUAD unions
// use a short scan; larger supports retain indexed lookup and vector storage.
// As with a vector, inserting a new node can invalidate a borrowed row.
class BoundSupport {
public:
    static constexpr size_t absent=std::numeric_limits<size_t>::max();
    struct Row {
        Node node;
        size_t output=absent,column=absent;
        Interval coefficient_difference{};
        double normal=0.,current_spin=0.,old_spin=0.,direct=0.;
        bool current_spin_set=false,old_spin_set=false,error_set=false;
    };
private:
    std::vector<Row> rows_;
    std::map<Node,size_t> large_index_;
public:
    explicit BoundSupport(size_t expected=0) {rows_.reserve(expected);}
    Row& operator[](Node node) {
        if(rows_.size()<12) {
            for(auto& row:rows_)if(row.node==node)return row;
            rows_.push_back(Row{node});return rows_.back();
        }
        if(large_index_.empty())for(size_t i=0;i<rows_.size();++i)large_index_.emplace(rows_[i].node,i);
        const auto at=large_index_.find(node);
        if(at!=large_index_.end())return rows_[at->second];
        const size_t index=rows_.size();rows_.push_back(Row{node});
        large_index_.emplace(node,index);return rows_.back();
    }
};
struct FrictionIncrementData {
    FaceFrame previous_frame; std::vector<Node> anchors;
    std::vector<double> old_weights;  // aligned accepted weights; empty keeps lifecycle's current-only map
    V3 current_displacement{};       // current-weight corotated drive before the same-facet average
};
struct FrictionIncrementView {
    const FrictionIncrementData& history;
    const FaceFrame& current_frame;
    const double *coordinates,*increment;
    V3 displacement,slip;
    std::optional<V3> normal;
    const FrameSpin* old_spin;
    EndpointCoordinates previous_coordinates{};
};
inline Matrix represented(const V3& v) { Matrix out(1,3); for(size_t k=0;k<3;++k) out(0,k)=v[k]; return out; }
inline double onset_fraction_coupling(const V3& displacement,const V3& normal,double kt,
                                      double before,double after) {
    // Original positive gaps, not 1-rounded_tau. A transient coefficient
    // for the fraction derivative; the force and its physical mu are intact.
    if(!std::isfinite(before)||before<=0.||!std::isfinite(after)||after<=0.
            ||!std::isfinite(kt)||kt<0.)
        throw std::invalid_argument("friction onset derivative needs its original positive gap observation");
    if(onset_fraction(before,after)>=1.)
        throw std::invalid_argument("friction onset fraction cannot resolve a positive contact interval");
    const auto n=represented(normal),d=represented(displacement);
    const double tangent=norm_upper(minus(d,times(dot(n,d),n)));
    using Q=boost::multiprecision::cpp_rational;
    using Z=boost::multiprecision::cpp_int;
    const auto exact=[](double x){return imppy::exact_binary64::value<Q,Z>(x);};
    const Q sum=exact(before)+exact(after);
    const Q coefficient=exact(kt)*exact(tangent)*exact(before)/(sum*sum);
    double value=coefficient.convert_to<double>();
    if(!std::isfinite(value))throw std::invalid_argument("nonfinite contact onset derivative bound");
    if(exact(value)<coefficient)value=up(value);
    if(!std::isfinite(value))throw std::invalid_argument("nonfinite contact onset derivative bound");
    return value;
}
inline double normal_rotation_difference(const Matrix& axis,Interval cosine) {
    const auto k=unit(axis);Matrix skew(3,3);
    for(size_t i=0;i<3;++i) {
        const auto j=(i+1)%3,a=(i+2)%3;
        skew(i,j)=neg(axis.values[a]);skew(j,i)=axis.values[a];
    }
    return norm_upper(plus(plus(times(minus(cosine,Interval(1.)),eye(3)),skew),
        times(minus(Interval(1.),cosine),product(trans(k),k))));
}
inline bool normal_transport_rotation(const V3& previous,const V3& normal,double lower,double upper,Interval cosine) {
    // Certify the unchanged law at this point. Exact arithmetic is needed only
    // when outward rounding obscures a strict branch; it cannot regularize an
    // exact cut or establish stability across a later branch change.
    if(upper<1e-12||cosine.hi<-.999999)return false;
    if(lower>1e-12&&cosine.lo>-.999999)return true;
    using Q=boost::multiprecision::cpp_rational;
    using Z=boost::multiprecision::cpp_int;
    const auto exact=[](double value)->Q {
        if(!std::isfinite(value))throw std::invalid_argument("nonfinite friction normal");
        int exponent=0;const double mantissa=std::frexp(value,&exponent);
        Z numerator=std::int64_t(std::ldexp(mantissa,53));exponent-=53;
        return exponent>=0?Q(numerator<<exponent):Q(numerator)/Q(Z(1)<<(-exponent));
    };
    std::array<Q,3> a,b,axis;
    for(size_t j=0;j<3;++j){a[j]=exact(previous[j]);b[j]=exact(normal[j]);}
    Q squared=0,exact_cosine=0;
    for(size_t i=0;i<3;++i) {
        const size_t j=(i+1)%3,k=(i+2)%3;axis[i]=a[j]*b[k]-a[k]*b[j];
        squared+=axis[i]*axis[i];exact_cosine+=a[i]*b[i];
    }
    const Q threshold=exact(1e-12)*exact(1e-12),cut=exact(-.999999);
    bool rotation;
    if(squared<threshold||exact_cosine<cut)rotation=false;
    else if(squared>threshold&&exact_cosine>cut&&lower>0.)rotation=true;
    else throw std::invalid_argument("finite friction transport crosses an unresolved branch cut [CONTACT_FRICTION_TRANSPORT_UNRESOLVED]");
    const bool literal=!(norm3_fresh(cross(previous,normal))<1e-12||dot3_fresh(previous,normal)<-.999999);
    if(literal!=rotation)throw std::invalid_argument("finite friction transport crosses an unresolved branch cut [CONTACT_FRICTION_TRANSPORT_UNRESOLVED]");
    return rotation;
}
using HistoryError=std::vector<std::pair<Node,double>>;
inline HistoryError finite_history_error(const std::vector<Node>& vertices,Node slave,const V3& normal,
        const FrameSpin& spin,const ChartData* chart,
        const FrictionIncrementView& view,size_t count,double radius,std::optional<ChartNorms>& computed_differential,
        const ChartNorms* differential=nullptr,BoundSupport* shared_support=nullptr) {
    BoundSupport local_support(shared_support?0:vertices.size()+1);
    auto& support=shared_support?*shared_support:local_support;
    const auto& previous=view.history.previous_frame; const auto& current=view.current_frame;
    if(!view.coordinates||!view.increment||spin.vertices.empty())
        throw std::invalid_argument("finite friction bound needs completed-interval kinematics");
    const auto at=[&](const double* a,Node n) {if(n<0||size_t(n)>=count)throw std::invalid_argument("finite friction anchor outside endpoint");return V3{a[3*n],a[3*n+1],a[3*n+2]};};
    const Node origin=spin.vertices.front(); const auto x0=at(view.coordinates,origin);
    const auto u0=view.previous_coordinates.data ? V3{} : at(view.increment,origin);
    const double D=contact_norm_upper(view.displacement.data(),3),S=contact_norm_upper(view.slip.data(),3),nn=contact_norm_upper(normal.data(),3);
    const bool averaged=!view.history.old_weights.empty();
    if(averaged&&view.history.old_weights.size()!=vertices.size())
        throw std::invalid_argument("same-facet friction bound lost its accepted drive authority");
    const auto current_drive=averaged ? view.history.current_displacement : view.displacement;
    const double Db=contact_norm_upper(current_drive.data(),3);
    Matrix old_difference=neg(represented(current_drive));
    std::vector<double> ell; bool moved=false;
    for(size_t j=0;j<vertices.size();++j) {
        const Node node=vertices[j];
        double value=0.;
        Matrix rotated(1,3);
        if(view.previous_coordinates.data) {
            const auto now=minus(represented(at(view.coordinates,node)),represented(x0));
            const auto old=minus(represented(view.previous_coordinates.at(node)),
                                 represented(view.previous_coordinates.at(origin)));
            if(previous==current) rotated=old;
            else for(size_t k=0;k<3;++k)
                rotated=plus(rotated,times(dot(represented(previous[k]),old),represented(current[k])));
            // Identical original inputs prove zero motion; rounded global
            // increments alone cannot establish this at a translated endpoint.
            const bool fixed=at(view.coordinates,node)==view.previous_coordinates.at(node)
                && x0==view.previous_coordinates.at(origin);
            if(!fixed || previous!=current) value=norm_upper(minus(now,rotated));
        }
        else {
            const auto u=at(view.increment,node);
            const auto delta=minus(represented(u),represented(u0));
            if(previous==current) {
                if(u!=u0)value=norm_upper(delta);
                if(averaged)rotated=minus(minus(represented(at(view.coordinates,node)),represented(x0)),delta);
            } else {
                const auto now=minus(represented(at(view.coordinates,node)),represented(x0)),old=minus(now,delta);
                for(size_t k=0;k<3;++k) rotated=plus(rotated,times(dot(represented(previous[k]),old),represented(current[k])));
                value=norm_upper(minus(now,rotated));
            }
        }
        ell.push_back(value); moved=moved||value!=0.;
        if(averaged) {
            // Current weights belong to the same closest chart used by L_k.
            // data.a contains their signed physical master coefficients.
            if(!chart||chart->a.size()!=vertices.size()+1)
                throw std::invalid_argument("same-facet friction bound lost its current weight authority");
            const auto difference=minus(Interval(-chart->a[j]),Interval(view.history.old_weights[j]));
            old_difference=plus(old_difference,times(difference,rotated));
            auto& current_difference=support[node].coefficient_difference;
            current_difference=plus(current_difference,difference);
            auto& origin_difference=support[origin].coefficient_difference;
            origin_difference=minus(origin_difference,difference);
        }
    }
    if(D==0.&&S==0.&&!moved) {
        bool same=!averaged;
        if(averaged&&chart&&chart->a.size()==vertices.size()+1) {
            same=true;for(size_t j=0;j<vertices.size();++j)same=same&&view.history.old_weights[j]==-chart->a[j];
        }
        if(same) {
            if(!averaged||!view.normal)return {};
            const auto n0=represented(*view.normal),n=represented(normal);
            const auto [tlo,thi]=norm_bounds(cross_interval(n0,n));const auto cosine=dot(n0,n);
            if(thi<1e-12||cosine.hi<-.999999)return {}; // C=0, certified projection
        }
    }
    const double V=averaged ? norm_upper(old_difference) : 0.;
    if(!chart)throw std::invalid_argument("missing finite friction closest-chart authority");
    if(!differential&&!computed_differential)computed_differential=differentiate_chart(*chart);
    const auto& norms=differential ? *differential : *computed_differential;
    std::vector<Node> ids=vertices;ids.push_back(slave);
    for(size_t j=0;j<spin.vertices.size();++j) {
        auto& row=support[spin.vertices[j]];
        if(!row.current_spin_set){row.current_spin=spin.norm[j];row.current_spin_set=true;}
    }
    for(size_t j=0;j<ids.size();++j) {
        auto& row=support[ids[j]];
        if(row.column==BoundSupport::absent)row.column=j;
        row.normal=power_product(norms.normal[j],1.,-chart->exponent);
    }
    if(S!=0.) {
        const auto* old=&spin;
        if(!view.history.anchors.empty()) {
            old=view.old_spin;
            if(!old||old->vertices!=view.history.anchors)throw std::invalid_argument("finite friction bound lost original history anchors");
        }
        for(size_t j=0;j<old->vertices.size();++j) {
            auto& row=support[old->vertices[j]];
            if(!row.old_spin_set){row.old_spin=old->norm[j];row.old_spin_set=true;}
        }
    }
    const auto n=represented(normal);const auto unit=minus(Interval(1.),dot(n,n));
    const double projection=std::max(1.,std::max(std::abs(unit.lo),std::abs(unit.hi)));
    bool rotation=false;double n0norm=0.,M=0.,factor=0.,turn_norm=0.;
    if((S!=0.||averaged)&&view.normal) {
        const auto n0=represented(*view.normal);n0norm=contact_norm_upper(view.normal->data(),3);
        const auto axis=cross_interval(n0,n);const auto [tlo,thi]=norm_bounds(axis); const auto cosine=dot(n0,n);
        if(normal_transport_rotation(*view.normal,normal,tlo,thi,cosine)) {
            rotation=true;const auto one=minus(Interval(1.),cosine);
            const double turn=std::max(std::abs(one.lo),std::abs(one.hi));
            M=add_up(add_up(std::max(std::abs(cosine.lo),std::abs(cosine.hi)),thi),turn);
            factor=add_up(4.,div_up(mul_up(2.,turn),tlo));
            if(averaged)turn_norm=normal_rotation_difference(axis,cosine);
        }
    }
    std::vector<Node> order=ids;
    const auto& history_anchors=view.history.anchors.empty()?spin.vertices:view.history.anchors;
    if(S!=0.)for(Node node:history_anchors)if(std::find(order.begin(),order.end(),node)==order.end())order.push_back(node);
    // Every normal-bound key is already in ids; extra anchors retain their
    // first-appearance order, independently of support-table storage.
    if(averaged&&rotation) {
        support[slave].direct=1.;
        for(size_t j=0;j<vertices.size();++j) {
            auto& value=support[vertices[j]].direct;
            value=add_up(value,std::abs(chart->a[j]));
        }
    }
    HistoryError error;
    for(Node node:order) {
        const auto& row=support[node];
        const double nk=row.normal,bc=row.current_spin,bh=row.old_spin;double transport=0.;
        if(S!=0.) {
            const double sk=mul_up(S,bh);
            if(!rotation)transport=add_up(mul_up(projection,sk),mul_up(mul_up(mul_up(2.,nn),S),nk));
            else {
                const double ak=add_up(mul_up(nn,mul_up(n0norm,bh)),mul_up(n0norm,nk));
                transport=add_up(mul_up(projection,add_up(mul_up(M,sk),mul_up(mul_up(S,ak),factor))),mul_up(mul_up(mul_up(mul_up(2.,nn),M),S),nk));
            }
        }
        double weight=0.;
        if(row.column!=BoundSupport::absent)for(size_t j=0;j<ell.size();++j)
            weight=add_up(weight,mul_up(ell[j],power_product(norms.weights(j,row.column).lo,1.,-chart->exponent)));
        double value;
        if(averaged) {
            const auto difference=row.coefficient_difference;
            const double coefficient=std::max(std::abs(difference.lo),std::abs(difference.hi));
            const double old_error=add_up(coefficient,mul_up(V,bc)),current_error=add_up(mul_up(Db,bc),weight);
            const double drive_error=mul_up(.5,add_up(old_error,current_error));
            value=add_up(transport,mul_up(projection,drive_error));
            if(rotation) {
                const double h=add_up(row.direct,mul_up(radius,bc)),jd=add_up(h,drive_error);
                const double ak=add_up(mul_up(nn,mul_up(n0norm,bc)),mul_up(n0norm,nk));
                const double dc=add_up(mul_up(mul_up(mul_up(2.,nn),nk),turn_norm),mul_up(projection,mul_up(ak,factor)));
                value=add_up(value,mul_up(.5,add_up(mul_up(mul_up(projection,turn_norm),jd),mul_up(dc,D))));
            }
        } else value=add_up(transport,mul_up(projection,add_up(mul_up(D,bc),weight)));
        error.emplace_back(node,add_up(value,mul_up(mul_up(mul_up(2.,nn),D),nk)));
    }
    return error;
}
struct DampingPositionView {
    const double* velocity=nullptr; // component-blocked FE field, unlike interleaved coordinates
    V3 relative_velocity{};
    double load=0.;
    const ChartNorms* differential=nullptr;
};
inline std::vector<double> damping_position_matrix(const std::vector<Node>& vertices,Node slave,
        const V3& normal,const std::vector<Node>& nodes,
        const std::vector<double>& g,const std::vector<double>& correction,double damping,double mu,
        bool coupled,bool spring_only,const ChartData& chart,const ChartNorms& differential,
        const DampingPositionView& view,size_t count) {
    if(!view.velocity)throw std::invalid_argument("damped contact position bound requires nodal velocities");
    const auto at=[&](Node node) {
        if(node<0||size_t(node)>=count)throw std::invalid_argument("invalid damping velocity node");
        return V3{view.velocity[node],view.velocity[node+count],view.velocity[node+2*count]};
    };
    const double nn=contact_norm_upper(normal.data(),3),vr=contact_norm_upper(view.relative_velocity.data(),3);
    const auto reference=at(vertices.front());std::vector<double> speed;
    for(Node vertex:vertices) {const auto v=at(vertex);speed.push_back(v==reference?0.:norm_upper(minus(represented(v),represented(reference))));}
    std::vector<Node> ids=vertices;ids.push_back(slave);
    std::map<Node,double> N,gamma;std::map<std::pair<Node,Node>,double> W;
    for(size_t k=0;k<ids.size();++k) {
        const Node node=ids[k];const double nk=power_product(differential.normal[k],1.,-chart.exponent);
        N[node]=add_up(N[node],nk);double weighted=0.;
        for(size_t j=0;j<vertices.size();++j) {
            const double wjk=power_product(differential.weights(j,k).lo,1.,-chart.exponent);
            auto& w=W[{vertices[j],node}];w=add_up(w,wjk);
            weighted=add_up(weighted,mul_up(speed[j],wjk));
        }
        gamma[node]=add_up(gamma[node],mul_up(damping,add_up(mul_up(nn,weighted),mul_up(vr,nk))));
    }
    const double load_mu=coupled&&!spring_only?mu:0.;
    const double sigma=load_mu?up(std::hypot(nn,load_mu)):nn;
    const size_t n=nodes.size();std::vector<double> raw(n*n),symmetric(n*n),output(n);
    for(size_t i=0;i<n;++i)output[i]=add_up(mul_up(sigma,g[i]),mul_up(load_mu,correction[i]));
    for(size_t i=0;i<n;++i)for(size_t k=0;k<n;++k) {
        const auto ni=nodes[i],nk=nodes[k];
        const double geometry=mul_up(view.load,add_up(mul_up(nn,W[{ni,nk}]),mul_up(g[i],N[nk])));
        raw[i*n+k]=add_up(geometry,mul_up(output[i],gamma[nk]));
    }
    for(size_t i=0;i<n;++i)for(size_t k=0;k<n;++k)symmetric[i*n+k]=add_up(mul_up(.5,raw[i*n+k]),mul_up(.5,raw[k*n+i]));
    return symmetric;
}
inline std::vector<double> interior_residual_matrix(const std::vector<Node>& vertices,Node slave,
        const std::vector<Node>& nodes,const std::vector<double>& g,const std::vector<double>& h,
        double kn,double mu_kn,const ChartNorms& norms) {
    // Offset/cap-aware residual-only correction under the existing ds=0 jet:
    // Kn*(W e+g Dt+g eN) plus coupled mu*Kn*h eN. No depth divisor.
    if(norms.tangent_derivative.empty())return {};
    std::vector<Node> ids=vertices;ids.push_back(slave);
    std::map<Node,double> N,Dt;std::map<std::pair<Node,Node>,double> W;
    for(size_t k=0;k<ids.size();++k) {
        const Node nk=ids[k];N[nk]=add_up(N[nk],norms.normal[k]);Dt[nk]=add_up(Dt[nk],norms.tangent_derivative[k]);
        for(size_t j=0;j<vertices.size();++j){auto& w=W[{vertices[j],nk}];w=add_up(w,norms.weights(j,k).lo);}
    }
    const size_t n=nodes.size();std::vector<double> raw(n*n),symmetric(n*n);const double e=norms.tangent_residual;
    for(size_t i=0;i<n;++i)for(size_t k=0;k<n;++k) {
        const auto ni=nodes[i],nk=nodes[k];const double eN=mul_up(e,N[nk]);
        double value=mul_up(kn,add_up(mul_up(e,W[{ni,nk}]),mul_up(g[i],add_up(Dt[nk],eN))));
        if(mu_kn)value=add_up(value,mul_up(mul_up(mu_kn,h[i]),eN));
        raw[i*n+k]=value;
    }
    for(size_t i=0;i<n;++i)for(size_t k=0;k<n;++k)symmetric[i*n+k]=add_up(mul_up(.5,raw[i*n+k]),mul_up(.5,raw[k*n+i]));
    return symmetric;
}

inline Bounds complete_bounds(const std::vector<Node>& vertices,const std::vector<double>& weights,Node slave,
        const V3& position,const V3& closest,const V3& normal,
        const V3& friction,const FrameSpin& spin,const double* mass,size_t count,double kn,double kt,double damping,
        double mu,bool coupled,bool spring_only,const FrameEnvelope* frame,const ChartData* chart,
        double actual_spring=NAN,double penetration=NAN,const FrictionIncrementView* history=nullptr,
        const DampingPositionView* damp_position=nullptr,const V3* stable_relative=nullptr,
        double onset_coupling=0.) {
    if(!std::isfinite(onset_coupling)||onset_coupling<0.)
        throw std::invalid_argument("nonfinite contact onset derivative bound");
    std::vector<Node> raw{slave}; raw.insert(raw.end(),vertices.begin(),vertices.end());
    const auto relative=stable_relative ? *stable_relative : sub(position,closest);
    const double radius=contact_norm_upper(relative.data(),3);
    std::vector<double> raw_g{1.},raw_c{0.};
    for(size_t j=0;j<vertices.size();++j) {
        double norm=0.;
        if(!spin.vertices.empty()) {auto p=std::find(spin.vertices.begin(),spin.vertices.end(),vertices[j]);if(p==spin.vertices.end())throw std::logic_error("contact frame lost anchor");norm=spin.norm[size_t(p-spin.vertices.begin())];}
        else if(kt!=0.||friction!=V3{})throw std::logic_error("friction comparison requires its material spin");
        raw_g.push_back(std::abs(weights[j]));raw_c.push_back(mul_up(radius,norm));
    }
    Bounds out; std::vector<double> g,corr;
    BoundSupport support(raw.size());
    auto add_node=[&](Node node) {
        auto& row=support[node];
        if(row.output==BoundSupport::absent) {
            row.output=out.nodes.size();out.nodes.push_back(node);g.push_back(0.);corr.push_back(0.);
        }
        return row.output;
    };
    for(size_t j=0;j<raw.size();++j) {auto at=add_node(raw[j]);g[at]=add_up(g[at],raw_g[j]);corr[at]=add_up(corr[at],raw_c[j]);}
    // Borrow the caller's read-only differential for this call; otherwise own
    // the locally differentiated result.
    std::optional<ChartNorms> computed_differential;
    const ChartNorms* differential=damping>0.&&damp_position ? damp_position->differential : nullptr;
    const auto error=history&&mu>0.&&kt>0.
        ? finite_history_error(vertices,slave,normal,spin,chart,*history,count,radius,computed_differential,differential,&support)
        : HistoryError{};
    const bool active=std::any_of(friction.begin(),friction.end(),[](double v){return v!=0.;});
    if(damping>0.) {
        if(!damp_position||!chart)throw std::logic_error("damped contact position bound lost its chart/velocity authority");
        if(!differential&&!computed_differential)computed_differential=differentiate_chart(*chart);
    }
    if(chart&&chart->interior&&!differential&&!computed_differential)computed_differential=differentiate_chart(*chart);
    if(!differential&&computed_differential)differential=&*computed_differential;
    std::optional<double> normal_force;
    if(active&&std::isfinite(actual_spring)&&actual_spring>=0.&&std::isfinite(penetration)) {
        try {normal_force=std::max(mul_up(kn,std::max(penetration,0.)),actual_spring?up(actual_spring):0.);}
        catch(const std::invalid_argument&) {}
    }
    GeometryEnvelope geom;
    if(active) {if(!frame||!chart)throw std::logic_error("missing loaded contact tangent geometry");geom=geometry_envelope(vertices,weights,slave,friction,*frame,*chart,normal_force,differential);for(auto v:geom.nodes)add_node(v);}
    for(const auto& item:error)add_node(item.first);
    const size_t n=out.nodes.size(); std::vector<double> sym,alternative;
    std::vector<double> history_error(error.empty()?0:n);
    for(const auto& item:error) {
        auto& row=support[item.first];
        if(!row.error_set){history_error[row.output]=item.second;row.error_set=true;}
    }
    if(active) {
        std::vector<size_t> geometry_slots;geometry_slots.reserve(geom.nodes.size());
        for(Node node:geom.nodes)geometry_slots.push_back(support[node].output);
        std::vector<double> geometry(n*n);
        for(size_t i=0;i<geom.nodes.size();++i) for(size_t j=0;j<geom.nodes.size();++j) {
            auto at=geometry_slots[i]*n+geometry_slots[j];
            geometry[at]=add_up(geometry[at],geom.values[i*geom.nodes.size()+j]);
        }
        sym.resize(n*n);for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j)sym[i*n+j]=add_up(mul_up(.5,geometry[i*n+j]),mul_up(.5,geometry[j*n+i]));
        if(!geom.normal_connection.empty()) {
            try {
                std::vector<double> normal_geometry(n*n);
                for(size_t i=0;i<geom.nodes.size();++i) for(size_t j=0;j<geom.nodes.size();++j) {
                    const auto at=geometry_slots[i]*n+geometry_slots[j];
                    normal_geometry[at]=add_up(normal_geometry[at],geom.normal_connection[i*geom.nodes.size()+j]);
                }
                alternative.resize(n*n);
                for(size_t i=0;i<n;++i) for(size_t j=0;j<n;++j)
                    alternative[i*n+j]=add_up(sym[i*n+j],add_up(mul_up(.5,normal_geometry[i*n+j]),mul_up(.5,normal_geometry[j*n+i])));
            } catch(const std::invalid_argument&) {alternative.clear();}
        }
    }
    std::vector<double> h(n);double sg=0.,sh=0.,sc=0.;for(size_t i=0;i<n;++i){h[i]=add_up(g[i],corr[i]);sg=add_up(sg,g[i]);sh=add_up(sh,h[i]);sc=add_up(sc,corr[i]);}
    const double mu_kn=coupled?mul_up(mu,kn):0.,mu_c=coupled&&!spring_only?mul_up(mu,damping):0.;
    double base_c=damping;if(mu_c)base_c=up(std::hypot(damping,mu_c));
    for(size_t i=0;i<n;++i){
        double k=add_up(mul_up(mul_up(kn,g[i]),sg),mul_up(mul_up(kt,h[i]),sh));
        if(mu_kn)k=add_up(k,mul_up(mul_up(.5,mu_kn),add_up(mul_up(h[i],sg),mul_up(g[i],sh))));
        if(active)for(size_t j=0;j<n;++j)k=add_up(k,sym[i*n+j]);
        double c=mul_up(mul_up(base_c,g[i]),sg);
        if(mu_c)c=add_up(c,mul_up(mul_up(mu_c,corr[i]),sg));
        out.stiffness.push_back(k);
        out.damping.push_back(c);
    }
    // Choose one complete row vector, not an unproved entrywise mixture of
    // matrix majorants. The scalar pair minimum below is independent.
    std::optional<double> isotropic_stiffness_bound;
    if(!alternative.empty()) {
        try {
            isotropic_stiffness_bound=std::max(kt,coupled?up(std::hypot(kn,mu_kn)):kn);
            std::vector<double> rows;rows.reserve(n);
            bool dominates=true;
            for(size_t i=0;i<n;++i) {
                const double extra=add_up(add_up(mul_up(g[i],sc),mul_up(corr[i],sg)),mul_up(corr[i],sc));
                double k=add_up(mul_up(mul_up(*isotropic_stiffness_bound,g[i]),sg),mul_up(kt,extra));
                if(mu_kn)k=add_up(k,mul_up(mul_up(.5,mu_kn),add_up(mul_up(corr[i],sg),mul_up(g[i],sc))));
                for(size_t j=0;j<n;++j)k=add_up(k,alternative[i*n+j]);
                rows.push_back(k);dominates=dominates&&k<=out.stiffness[i];
            }
            if(dominates)out.stiffness.swap(rows);
        } catch(const std::invalid_argument&) {}
    }
    if(onset_coupling!=0.)for(size_t i=0;i<n;++i)
        out.stiffness[i]=add_up(out.stiffness[i],mul_up(mul_up(.5,onset_coupling),
            add_up(mul_up(h[i],sg),mul_up(g[i],sh))));
    if(!error.empty()) {
        double se=0.;for(double e:history_error)se=add_up(se,e);
        for(size_t i=0;i<n;++i){const double e=history_error[i];
            out.stiffness[i]=add_up(out.stiffness[i],mul_up(mul_up(.5,kt),add_up(mul_up(h[i],se),mul_up(e,sh))));}
    }
    const auto residual=differential?interior_residual_matrix(vertices,slave,out.nodes,g,h,kn,mu_kn,*differential):std::vector<double>{};
    if(!residual.empty())for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j)out.stiffness[i]=add_up(out.stiffness[i],residual[i*n+j]);
    std::vector<double> damp_geometry;
    if(damping>0.) {
        damp_geometry=damping_position_matrix(vertices,slave,normal,out.nodes,g,corr,
            damping,mu,coupled,spring_only,*chart,*differential,*damp_position,count);
        for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j)out.stiffness[i]=add_up(out.stiffness[i],damp_geometry[i*n+j]);
    }
double m0=INFINITY;
    for(auto v:out.nodes){if(v<0||size_t(v)>=count||!std::isfinite(mass[v])||mass[v]<0.)throw std::invalid_argument("invalid contact oscillator mass");
    if(mass[v]>0.)m0=std::min(m0,mass[v]);
    }if(!std::isfinite(m0))return out;
    double G=0.,Q=0.;for(size_t i=0;i<n;++i){G=add_up(G,mass_term(g[i],mass[out.nodes[i]],m0));Q=add_up(Q,mass_term(corr[i],mass[out.nodes[i]],m0));}
    const double rg=G?up(std::sqrt(G)):0.,rq=Q?up(std::sqrt(Q)):0.,rh=add_up(rg,rq);
    double k=add_up(mul_up(kn,G),mul_up(kt,mul_up(rh,rh))),c=mul_up(base_c,G);if(mu_kn)k=add_up(k,mul_up(mu_kn,mul_up(rg,rh)));if(mu_c)c=add_up(c,mul_up(mu_c,mul_up(rg,rq)));
    if(active) {
        std::vector<double> roots;for(auto v:out.nodes)roots.push_back(root_mass_ratio(m0,mass[v]));
        k=add_up(k,comparison_rate(sym,roots));
        if(!alternative.empty()&&isotropic_stiffness_bound) {
            try {
                const double cross=mul_up(rg,rq),extra=add_up(mul_up(2.,cross),Q);
                double alternate_k=add_up(mul_up(*isotropic_stiffness_bound,G),mul_up(kt,extra));
                if(mu_kn)alternate_k=add_up(alternate_k,mul_up(mu_kn,cross));
                alternate_k=add_up(alternate_k,comparison_rate(alternative,roots));
                k=std::min(k,alternate_k);
            } catch(const std::invalid_argument&) {}
        }
    }
    if(onset_coupling!=0.)k=add_up(k,mul_up(onset_coupling,mul_up(rg,rh)));
    if(!error.empty()) {
        double H=0.,E=0.;for(size_t i=0;i<n;++i){const double e=history_error[i];
            H=add_up(H,mass_term(h[i],mass[out.nodes[i]],m0));E=add_up(E,mass_term(e,mass[out.nodes[i]],m0));}
        k=add_up(k,mul_up(mul_up(kt,H?up(std::sqrt(H)):0.),E?up(std::sqrt(E)):0.));
    }
    if(!residual.empty()) {
        std::vector<double> roots;for(Node node:out.nodes)roots.push_back(root_mass_ratio(m0,mass[node]));
        k=add_up(k,comparison_rate(residual,roots));
    }
    if(!damp_geometry.empty()) {
        std::vector<double> roots;for(Node node:out.nodes)roots.push_back(root_mass_ratio(m0,mass[node]));
        k=add_up(k,comparison_rate(damp_geometry,roots));
    }
    out.step=oscillator_step(k,c,m0);return out;
}
}} // namespace ck::tangent_detail
