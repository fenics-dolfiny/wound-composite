// CP/weight finite differences with an analytic radial-force chain rule.
// Native counterpart of geometry.geometry_fd_rows; evidence survives failure.
#pragma once
#include <cstdint>
#include <algorithm>
#include "kernels.hpp"
#include "pairs.hpp"

namespace ck {
struct FdStats { std::int64_t central=0, one_sided=0, both_sided=0; };
struct FdGeometry {
    V3 direction{};
    V3 normal{};
    std::vector<double> weights;
    std::vector<int> branch;
    bool interior=false;
    bool valid=false;
};

inline bool geometry_fd_rows(const V3& slave,const std::vector<V3>& pts0,
                            const V3& nref,double fn,const V3& ftref,
                            std::optional<V2> accepted,double cbrt_eps,
                            std::vector<double>& out,CpStats& cp,FdStats& fd) {
    size_t m=pts0.size();
    V3 anchor=polygon_normal_newell(pts0);
    if(m==4 && accepted) {
        P4 patch; std::copy_n(pts0.begin(),4,patch.begin()); V3 unused;
        surface_point(patch,(*accepted)[0],(*accepted)[1],unused,anchor);
    }
    const bool reverse_orientation=dot3_fresh(anchor,nref)<0.;
    // Reuse only scratch; the accepted geometry remains independent of both
    // stencil legs. General polygons retain their dynamic width.
    std::vector<V3> pts(m);
    auto local_geometry = [&](const std::vector<V3>& X,FdGeometry& out) {
        out.valid=false; out.interior=false; out.branch.clear();
        std::copy(X.begin()+1,X.end(),pts.begin());
        V3 normal;
        if(!polygon_normal_newell_checked(pts,normal)) return;
        if(reverse_orientation) normal=neg(normal);
        FaceResult r;
        try { r=face_closest_eval(pts,normal,X[0],accepted,std::nullopt,true,cp); }
        catch(...) { return; }
        if(r.w.size()!=m || !finite3(r.n_use) || !std::isfinite(r.dist2)) return;
        for(auto w:r.w) if(!std::isfinite(w)) return;
        out.direction=material_residual(pts,r.w,X[0]);
        out.normal=r.n_use;
        if(!finite3(out.direction)) return;
        out.weights=std::move(r.w);
        for(size_t j=0;j<m;++j) if(out.weights[j]>1e-12) out.branch.push_back(int(j));
        if(accepted && r.has_xieta) out.branch.push_back(
            std::abs(r.xieta[0]-(*accepted)[0])>.5 || std::abs(r.xieta[1]-(*accepted)[1])>.5);
        out.interior=(m==3 || m==4) && std::all_of(out.weights.begin(),out.weights.end(),[](double w){return w>0.;});
        if(m==4) {
            P4 patch; std::copy_n(pts.begin(),4,patch.begin());
            out.interior=out.interior && r.has_xieta && std::abs(r.xieta[0])<1. && std::abs(r.xieta[1])<1. &&
                projected_kkt(patch,X[0],r.xieta[0],r.xieta[1]);
        }
        out.valid=true;
    };
    double h=0.;
    for(size_t j=0;j<m;++j) h=std::max(h,norm3_fresh(sub(pts0[(j+1)%m],pts0[j])));
    double eps=cbrt_eps*std::max(h,1e-12);
    // Local-only derivative probes must not lose their perturbation to a
    // large world's ULP. Original global certificate inputs are unchanged.
    std::vector<V3> X0; X0.reserve(m+1); X0.push_back(V3{});
    for(const auto& point:pts0) X0.push_back(sub(point,slave));
    FdGeometry base,plus,minus;
    for(auto* leg:{&base,&plus,&minus}) leg->branch.reserve(m+1);
    local_geometry(X0,base);
    if(!base.valid) return false;
    double distance=norm3_fresh(base.direction);
    if(!std::isfinite(distance) || distance<=1e-15) return false;
    V3 n=divs(base.direction,distance);
    double normal_sign=dot3_fresh(base.normal,n)>=0. ? 1. : -1.;
    double ft_dot=dot3_fresh(ftref,n);
    V3 fs=add(scl(fn,n),sub(ftref,scl(ft_dot,n)));
    auto derivative = [&](const FdGeometry& a,const FdGeometry& b,double step,std::vector<V3>& rows) {
        V3 dr=divs(sub(a.direction,b.direction),step);
        V3 dn=base.interior && a.interior && b.interior && a.branch==base.branch && b.branch==base.branch ?
            scl(normal_sign,divs(sub(a.normal,b.normal),step)) :
            divs(sub(dr,scl(dot3_fresh(n,dr),n)),distance);
        V3 df=sub(scl(fn-ft_dot,dn),scl(dot3_fresh(ftref,dn),n));
        rows[0]=df;
        for(size_t j=0;j<m;++j) {
            double dw=(a.weights[j]-b.weights[j])/step;
            rows[j+1]=sub(scl(-dw,fs),scl(base.weights[j],df));
        }
    };
    std::vector<V3> rows(m+1,V3{0.,0.,0.});
    std::vector<V3> xp=X0,xm=X0,a(m+1),b(m+1);
    for(size_t q=0;q<m+1;++q) for(int c=0;c<3;++c) {
        xp=X0; xm=X0; xp[q][c]+=eps; xm[q][c]-=eps;
        local_geometry(xp,plus); local_geometry(xm,minus);
        if(!plus.valid || !minus.valid) return false;
        bool bp=plus.branch==base.branch,bm=minus.branch==base.branch;
        if(bp && bm) { ++fd.central; derivative(plus,minus,2.*eps,a); }
        else if(bp) { ++fd.one_sided; derivative(plus,base,eps,a); }
        else if(bm) { ++fd.one_sided; derivative(base,minus,eps,a); }
        else { ++fd.both_sided; derivative(plus,base,eps,a); derivative(base,minus,eps,b); }
        for(size_t j=0;j<m+1;++j) for(int d=0;d<3;++d)
            rows[j][d]+=(bp || bm) ? std::abs(a[j][d]) :
                pyfloat::npmax(std::abs(a[j][d]),std::abs(b[j][d]));
    }
    out.resize(m+1);
    for(size_t j=0;j<m+1;++j) out[j]=pyfloat::npmax(pyfloat::npmax(rows[j][0],rows[j][1]),rows[j][2]);
    return true;
}
} // namespace ck
