// C++ mirror of the per-pair helpers of the scalar physics loop: the slip
// transport, the material point and the candidate validator
// (imppy/contact/state.py), the Newell polygon normal (imppy/contact/geometry.py),
// the pair force map and the nodal work (imppy/contact/work.py). Shared by
// the primitive bindings and the complete local transaction in execution.hpp.
// Same contract as kernels.hpp: the bits of the Python line.

// Orders : np.dot follows the address of its SECOND
// operand and every operand here is a fresh array to make scalar evaluation order explicit
// (dot3_fresh); w @ X[v] sums sequentially from +0.0 for any face size;
// Python's sum() over the nodal dots starts from 0 and adds sequentially;
// a scalar times a vector is elementwise; np.cross is the plain formula.
#pragma once
#include <initializer_list>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <optional>
#include <vector>

#include "kernels.hpp"
#include "../../cpp/numerics_cpp/exact_binary64.hpp"

namespace ck {

static constexpr double PARTITION_TOL = 1e-9;      // _PARTITION_TOL (imppy/contact/state.py)

// Positive finite gaps; preserve ordinary Python onset_tau rounding unless
// their sum overflows. A finite crossing must not silently become tau=0.
inline double onset_fraction(double before,double after) noexcept {
    const double total=before+after;
    if(std::isfinite(total)) return before/total;
    const double scale=std::max(before,after);
    before/=scale; after/=scale;
    return before/(before+after);
}

using FaceFrame = std::array<V3,3>;
struct MaterialFrame { std::vector<int64_t> vertices; FaceFrame basis; };

// Borrow the original completed endpoint for one evaluation. Compact MPI
// fields already contain these coordinates at stride 10; serial history uses 3.
struct EndpointCoordinates {
    const double* data=nullptr;
    size_t stride=3;
    V3 at(int64_t node) const { return {data[stride*node],data[stride*node+1],data[stride*node+2]}; }
};

// Recover only exceptional Newell-area norms; ordinary caller reductions
// retain their original association/bits. Raw nonfinite data is never repaired.
inline double newell_area_norm(const V3& raw,double ordinary) {
    if(std::isfinite(ordinary) && ordinary>=std::sqrt(std::numeric_limits<double>::min())) return ordinary;
    if(!finite3(raw)) return ordinary;
    const double scale=std::max(std::abs(raw[0]),std::max(std::abs(raw[1]),std::abs(raw[2])));
    if(scale==0.) return ordinary;
    const double x=raw[0]/scale,y=raw[1]/scale,z=raw[2]/scale;
    return scale*std::sqrt((x*x+y*y)+z*z);
}

// Cyclic material ordering is retained with the spring. No world-axis fallback.
inline FaceFrame material_frame(const std::vector<int64_t>& vertices,const double* coordinates,
                                size_t count,const double* increment=nullptr,size_t stride=3) {
    if(vertices.size()<3) throw std::invalid_argument("contact material frame needs a face");
    std::vector<V3> points; points.reserve(vertices.size());
    for(auto n:vertices) {
        if(n<0 || size_t(n)>=count) throw std::invalid_argument("invalid contact material frame vertex");
        V3 p{coordinates[stride*n],coordinates[stride*n+1],coordinates[stride*n+2]};
        if(increment) for(int j=0;j<3;++j) p[j]-=increment[3*n+j];
        points.push_back(p);
    }
    const auto origin=points.front();
    for(auto& point:points) point=sub(point,origin);
    V3 area{}; double edge2=0.;
    for(size_t i=0;i<points.size();++i) {
        area=add(area,cross(points[i],points[(i+1)%points.size()]));
        edge2=std::max(edge2,dot3_red(points[i],points[i]));
    }
    auto length=newell_area_norm(area,norm3_red(area));
    if(!std::isfinite(length) || length<=64.*EPS*edge2)
        throw std::invalid_argument("degenerate contact material frame");
    auto normal=divs(area,length);
    const auto direction=points.size()==4 ? scl(.25,add(points[1],sub(points[2],points[3]))) : points[1];
    auto edge=sub(direction,scl(dot3_red(direction,normal),normal));
    length=norm3_red(edge);
    if(!std::isfinite(length) || length<=64.*EPS*std::sqrt(edge2))
        throw std::invalid_argument("degenerate contact material frame edge");
    auto tangent=divs(edge,length);
    return {tangent,cross(normal,tangent),normal};
}
inline V3 rotate_material(const V3& vector,const FaceFrame& previous,const FaceFrame& current) {
    if(previous==current) return vector;
    V3 out{};
    for(int j=0;j<3;++j) out=add(out,scl(dot3_red(previous[j],vector),current[j]));
    return out;
}

inline double adjacent(double x,bool upward) {
    const auto word=imppy::exact_binary64::bits(x);
    const auto magnitude=word & 0x7fffffffffffffffULL;
    // Inside the normal range both neighbours are finite normal numbers.
    // IEEE sign/magnitude order gives their exact encoding without libm.
    // Range boundaries, subnormals, zeros and nonfinite inputs use nextafter
    // to retain its exceptional-value and floating-environment behaviour.
    if(magnitude>0x0010000000000000ULL && magnitude<0x7fefffffffffffffULL) {
        const bool increment=(word>>63) ? !upward : upward;
        const auto next=increment ? word+1 : word-1;
        double result;std::memcpy(&result,&next,sizeof result);return result;
    }
    return std::nextafter(x,upward ? INFINITY : -INFINITY);
}
inline double positive_sum_up(double a,double b) {
    if(a==0.) return b;
    if(b==0.) return a;
    const double value=adjacent(a+b,true);
    if(!std::isfinite(value)) throw std::invalid_argument("nonfinite contact operator bound");
    return value;
}
inline double positive_product_up(double a,double b) {
    if(a==0. || b==0.) return 0.;
    const double value=adjacent(a*b,true);
    if(!std::isfinite(value)) throw std::invalid_argument("nonfinite contact operator bound");
    return value;
}
inline double contact_norm_upper(const double* values,size_t count) {
    double scale=0.;
    for(size_t k=0;k<count;++k) {
        if(!std::isfinite(values[k])) throw std::invalid_argument("nonfinite contact operator");
        scale=std::max(scale,std::abs(values[k]));
    }
    if(scale==0.) return 0.;
    double sum=0.;
    for(size_t k=0;k<count;++k) if(values[k]!=0.) {
        const double q=std::nextafter(std::abs(values[k])/scale,INFINITY);
        sum=positive_sum_up(sum,positive_product_up(q,q));
    }
    return positive_product_up(scale,std::nextafter(std::sqrt(sum),INFINITY));
}
using SpinMatrix=std::array<V3,3>;
struct FrameSpin {
    std::vector<int64_t> vertices;
    std::vector<SpinMatrix> matrix;
    std::vector<double> norm;
};
// Analytic spin of the exact ordered material frame; cached per evaluation.
// omega=sum B_j v_j, B_j=[n]cross Dn_j+n b^T Dt_j. No finite differences.
inline FrameSpin material_spin_jacobian(const std::vector<int64_t>& vertices,const double* coordinates,
        size_t count,const FaceFrame& frame) {
    FrameSpin out; out.vertices=vertices;
    std::vector<V3> points;
    for(auto v:vertices) {
        if(v<0 || size_t(v)>=count) throw std::invalid_argument("invalid material spin vertex");
        points.push_back({coordinates[3*v],coordinates[3*v+1],coordinates[3*v+2]});
    }
    if(points.size()<3) throw std::invalid_argument("contact material spin needs a face");
    const auto origin=points.front(); for(auto& x:points) x=sub(x,origin);
    V3 area{}; for(size_t j=0;j<points.size();++j) area=add(area,cross(points[j],points[(j+1)%points.size()]));
    const auto &t=frame[0],&b=frame[1],&n=frame[2];
    const double length=newell_area_norm(area,norm3_red(area));
    const V3 e=points.size()==4 ? scl(.25,add(points[1],sub(points[2],points[3]))) : points[1];
    const double edge_length=norm3_red(sub(e,scl(dot3_red(e,n),n)));
    out.matrix.resize(points.size()); out.norm.resize(points.size());
    for(size_t j=0;j<points.size();++j) {
        const double c=points.size()==4 ? (j==0 || j==3 ? -.25 : .25) : j==0 ? -1. : j==1 ? 1. : 0.;
        const auto delta=sub(points[(j+1)%points.size()],points[(j+points.size()-1)%points.size()]);
        for(size_t k=0;k<3;++k) {
            V3 direction{}; direction[k]=1.;
            const auto da=cross(direction,delta);
            const auto dn=divs(sub(da,scl(dot3_red(da,n),n)),length);
            const auto de=scl(c,direction);
            const auto dedge=sub(sub(sub(de,scl(dot3_red(de,n),n)),scl(dot3_red(n,e),dn)),scl(dot3_red(dn,e),n));
            const auto dt=divs(sub(dedge,scl(dot3_red(dedge,t),t)),edge_length);
            const auto spin=add(cross(n,dn),scl(dot3_red(b,dt),n));
            for(size_t i=0;i<3;++i) out.matrix[j][i][k]=spin[i];
        }
        double flat[9]; for(size_t i=0;i<3;++i) for(size_t k=0;k<3;++k) flat[3*i+k]=out.matrix[j][i][k];
        out.norm[j]=contact_norm_upper(flat,9);
    }
    return out;
}
inline V3 spin_adjoint(const SpinMatrix& matrix,const V3& moment) {
    V3 result;
    for(size_t k=0;k<3;++k) result[k]=-dot3_red({matrix[0][k],matrix[1][k],matrix[2][k]},moment);
    return result;
}

// slip_transport(s_prev, n_prev, n_cur)
inline V3 slip_transport(const V3& s, const std::optional<V3>& n_prev, const V3& n1) {
    auto project = [&n1](const V3& v) {
        double d = dot3_fresh(v, n1);
        return V3{v[0] - d * n1[0], v[1] - d * n1[1], v[2] - d * n1[2]};
    };
    if (!n_prev) return project(s);
    const V3& n0 = *n_prev;
    V3 axis = cross(n0, n1);
    double sin_t = norm3_fresh(axis);
    double cos_t = dot3_fresh(n0, n1);
    if (sin_t < 1e-12 || cos_t < -0.999999) return project(s);
    V3 k = {axis[0] / sin_t, axis[1] / sin_t, axis[2] / sin_t};
    V3 ks = cross(k, s);
    double d = dot3_fresh(k, s);
    V3 s_rot;
    for (int i = 0; i < 3; i++) s_rot[i] = ((s[i] * cos_t) + (ks[i] * sin_t)) + ((k[i] * d) * (1.0 - cos_t));
    return project(s_rot);
}

// Only the private tangential-law input changes. The prepared corotated
// increment remains the authority for normal approach, work and derivatives.
inline V3 normal_averaged_drive(const V3& d,const std::optional<V3>& previous,const V3& n) {
    if(!previous||*previous==n)return d;
    const auto axis=cross(*previous,n);
    const double sine=norm3_fresh(axis),cosine=dot3_fresh(*previous,n);
    if(sine<1e-12||cosine<-.999999)return d;
    const V3 k{axis[0]/sine,axis[1]/sine,axis[2]/sine};
    const auto kd=cross(k,d);const double projection=dot3_fresh(k,d);
    V3 result;
    for(size_t i=0;i<3;++i) {
        const double correction=((cosine-1.)*d[i]+sine*kd[i])+((1.-cosine)*k[i])*projection;
        result[i]=d[i]+.5*correction;
    }
    return result;
}

// _partition_weights: finite (m >= 3) weights forming a partition of unity
inline bool partition_weights_ok(const std::vector<double>& w) {
    if (w.size() < 3) return false;
    for (double x : w) if (!std::isfinite(x)) return false;
    double s = 0.0 + np_pairwise_sum(w.data(), int(w.size()));
    if (std::fabs(s - 1.0) > PARTITION_TOL) return false;
    for (double x : w) if (x < -PARTITION_TOL || x > 1.0 + PARTITION_TOL) return false;
    return true;
}

// _vertex_ids on values already known to be numeric: exact integers in [0, n)
inline bool vertex_ids_ok(const std::vector<double>& vf, std::int64_t n_nodes, std::vector<std::int64_t>& v) {
    if (vf.empty()) return false;
    v.resize(vf.size());
    for (size_t i = 0; i < vf.size(); i++) {
        if (!std::isfinite(vf[i]) || vf[i] != std::nearbyint(vf[i])) return false;   // np.round: to nearest, ties to even
        if (vf[i] < 0.0 || vf[i] >= double(n_nodes)) return false;                    // range on the double: the cast below is then defined
        v[i] = std::int64_t(vf[i]);
    }
    return true;
}

// w @ X[v] after partition, index-range and matching-size checks.
inline bool material_point_from_ids(const std::vector<double>& w,const std::vector<std::int64_t>& v,const double* X,V3& x) {
    if(w.size()==3) {
        std::array<V3,3> points;
        for(size_t a=0;a<3;++a) points[a]={X[3*v[a]],X[3*v[a]+1],X[3*v[a]+2]};
        x=triangle_material_point(points,w);
        return finite3(x);
    }
    for (int d = 0; d < 3; d++) {
        double acc = 0.0;
        for (size_t a = 0; a < w.size(); a++) acc = acc + w[a] * X[3 * v[a] + d];
        x[d] = acc;
    }
    return finite3(x);
}
// After the type checks: w @ X[v], retaining the validated IDs on success.
// Both outputs may be incomplete on failure; callers must check the verdict.
inline bool pair_material_point(const std::vector<double>& w, const std::vector<double>& vf, const double* X, std::int64_t n_nodes, V3& x,
                                std::vector<std::int64_t>& v) {
    if (!partition_weights_ok(w)) return false;
    if (!vertex_ids_ok(vf, n_nodes, v)) return false;
    if (w.size() != v.size()) return false;
    return material_point_from_ids(w,v,X,x);
}
inline bool pair_material_point(const std::vector<double>& w, const std::vector<double>& vf, const double* X, std::int64_t n_nodes, V3& x) {
    std::vector<std::int64_t> v;
    return pair_material_point(w,vf,X,n_nodes,x,v);
}
inline bool pair_material_point(const std::vector<double>& w,const std::vector<std::int64_t>& v,const double* X,std::int64_t n_nodes,V3& x) {
    // Above this range, keep the packet path's potentially rounded index conversion.
    constexpr auto exact_integer_limit=std::int64_t{1}<<std::numeric_limits<double>::digits;
    if(n_nodes>exact_integer_limit)
        return pair_material_point(w,std::vector<double>(v.begin(),v.end()),X,n_nodes,x);
    if(!partition_weights_ok(w) || v.empty()) return false;
    for(auto node:v) if(node<0 || node>=n_nodes) return false;
    if(w.size()!=v.size()) return false;
    return material_point_from_ids(w,v,X,x);
}

// Validated pair stencil in query-local coordinates. World material points
// remain views only: sub-ULP tangential components must reach the force map.
template<class IDs> inline V3 pair_residual(const IDs& ids,const std::vector<double>& w,
        const double* coords,const V3& query,size_t stride=3) {
    size_t first=0,second=0,count=0;
    for(size_t j=0;j<ids.size();++j) if(w[j]!=0.) {
        if(count==0)first=j;else if(count==1)second=j;
        ++count;
    }
    auto point=[&](size_t j) { return V3{coords[stride*ids[j]],coords[stride*ids[j]+1],coords[stride*ids[j]+2]}; };
    if(count==1)return scl(w[first],sub(point(first),query));
    if(count==2) {
        if(point(second)<point(first))std::swap(first,second);
        return add(scl(w[first],sub(point(first),query)),scl(w[second],sub(point(second),query)));
    }
    V3 result{};
    for(size_t j=0;j<ids.size();++j) for(int d=0;d<3;++d)
        result[d]+=w[j]*(coords[stride*ids[j]+d]-query[d]);
    return result;
}

// Raw-area degeneracy is decided before supplying the public fallback axis.
inline bool polygon_normal_newell_checked(const std::vector<V3>& p,V3& normal,double* area=nullptr) {
    int m = int(p.size());
    if (m < 3) return false;
    V3 n = {0.0, 0.0, 0.0};
    const V3 origin=p.front();
    for (int i = 0; i < m; i++) {
        const V3 p0 = sub(p[i],origin);
        const V3 p1 = sub(p[(i + 1) % m],origin);
        n[0] += (p0[1] - p1[1]) * (p0[2] + p1[2]);
        n[1] += (p0[2] - p1[2]) * (p0[0] + p1[0]);
        n[2] += (p0[0] - p1[0]) * (p0[1] + p1[1]);
    }
    double nn = newell_area_norm(n,norm3_fresh(n));
    double maxe2 = 0.0;                         // (GUARDS) numpy (e*e).sum(axis=1).max(): red3 per edge, NaN propagates
    for (int i = 0; i < m; i++) {
        V3 e = sub(p[(i + 1) % m], p[i]);
        double d = red3(e[0] * e[0], e[1] * e[1], e[2] * e[2]);
        if (i == 0) maxe2 = d;
        else if (std::isnan(maxe2)) break;
        else if (std::isnan(d) || d > maxe2) maxe2 = d;
    }
    if (!std::isfinite(nn) || nn <= GUARD_EPS * maxe2) return false;
    normal=divs(n,nn);
    if (area) *area=0.5*nn;
    return true;
}

// face's owner-cell layers (E, V / A): E the cell's extent normal to the face (corners' signed distances to the plane
// through the face's vertex mean with its checked unit Newell normal), V / A the mean thickness (Gauss-Legendre volume
// over the face's vector area |N| / 2); the local layer min(V / A, E)
inline double det3_rows(const double J[3][3]) {
    return (J[0][0]*(J[1][1]*J[2][2]-J[1][2]*J[2][1])-J[0][1]*(J[1][0]*J[2][2]-J[1][2]*J[2][0]))
           +J[0][2]*(J[1][0]*J[2][1]-J[1][1]*J[2][0]);
}
inline double cell_det(const std::vector<V3>& C,const double (*dN)[3]) {
    double J[3][3]={{0.,0.,0.},{0.,0.,0.},{0.,0.,0.}};
    for(size_t a=0;a<C.size();++a)
        for(int i=0;i<3;++i) {
            const double local=C[a][i]-C[0][i];
            for(int k=0;k<3;++k) J[i][k]=J[i][k]+dN[a][k]*local;
        }
    return det3_rows(J);
}
inline double cell_volume(const std::vector<V3>& C) {
    const double g[2]={0.5-0.5/std::sqrt(3.),0.5+0.5/std::sqrt(3.)};
    if(C.size()==4) {
        const double J[3][3]={{C[1][0]-C[0][0],C[2][0]-C[0][0],C[3][0]-C[0][0]},
                              {C[1][1]-C[0][1],C[2][1]-C[0][1],C[3][1]-C[0][1]},
                              {C[1][2]-C[0][2],C[2][2]-C[0][2],C[3][2]-C[0][2]}};
        return det3_rows(J)/6.;
    }
    double V=0.;
    if(C.size()==8) {
        const double su[8]={-1.,1.,1.,-1.,-1.,1.,1.,-1.},sv[8]={-1.,-1.,1.,1.,-1.,-1.,1.,1.},sw[8]={-1.,-1.,-1.,-1.,1.,1.,1.,1.};
        for(double u:g) for(double v:g) for(double w:g) {
            const double a=1.-u,b=1.-v,c=1.-w;
            const double fu[8]={a,u,u,a,a,u,u,a},fv[8]={b,b,v,v,b,b,v,v},fw[8]={c,c,c,c,w,w,w,w};
            double dN[8][3];
            for(int k=0;k<8;++k) { dN[k][0]=su[k]*(fv[k]*fw[k]); dN[k][1]=sv[k]*(fu[k]*fw[k]); dN[k][2]=sw[k]*(fu[k]*fv[k]); }
            V=V+0.125*cell_det(C,dN);
        }
        return V;
    }
    if(C.size()==6) {
        const double tri[3][2]={{1./6.,1./6.},{2./3.,1./6.},{1./6.,2./3.}};
        const double dLu[3]={-1.,1.,0.},dLv[3]={-1.,0.,1.};
        for(const auto& uv:tri) for(double w:g) {
            const double u=uv[0],v=uv[1];
            const double L[3]={(1.-u)-v,u,v};
            const double c=1.-w;
            double dN[6][3];
            for(int i=0;i<3;++i) { dN[i][0]=dLu[i]*c; dN[i][1]=dLv[i]*c; dN[i][2]=-L[i]; }
            for(int i=0;i<3;++i) { dN[3+i][0]=dLu[i]*w; dN[3+i][1]=dLv[i]*w; dN[3+i][2]=L[i]; }
            V=V+(1./12.)*cell_det(C,dN);
        }
        return V;
    }
    return NAN;
}
inline std::pair<double,double> cell_layers(const std::vector<V3>& face,const std::vector<V3>& cell) {
    V3 n;
    double area;
    if(cell.empty() || !polygon_normal_newell_checked(face,n,&area) || area==0.) return {NAN,NAN};
    // The span is independent of the projection origin.
    const V3& origin=face.front();
    double hi=0.,lo=0.;
    for(size_t i=0;i<cell.size();++i) {
        const V3 q=sub(cell[i],origin);
        const double s=(q[0]*n[0]+q[1]*n[1])+q[2]*n[2];
        if(!std::isfinite(s)) return {NAN,NAN};
        hi=i==0 ? s : pyfloat::pymax(hi,s);
        lo=i==0 ? s : pyfloat::pymin(lo,s);
    }
    const double V=cell_volume(cell);
    return {hi-lo,(V>0. && std::isfinite(V)) ? V/area : NAN};
}

inline V3 polygon_normal_newell(const std::vector<V3>& p) {
    V3 normal;
    return polygon_normal_newell_checked(p,normal) ? normal : V3{0.,0.,1.};
}


// Normal admissibility of a candidate, after its material point is accepted.
template<class ExtraFinite>
inline bool candidate_normal(const V3& nn,const ExtraFinite& extra_finite,V3& unit) {
    if (!finite3(nn)) return false;
    double ln=norm3_fresh(nn);
    if (!std::isfinite(ln) || ln<=1e-14) return false;
    for (double e:extra_finite) if (!std::isfinite(e)) return false;
    unit=divs(nn,ln);
    return true;
}

// Validated local CSR; outputs are component-major and must not alias inputs.
inline void scatter_pair_forces(const int64_t* ns,const int64_t* off,const int64_t* vs,
                                const double* w,const double* f,const double* h,
                                size_t n,size_t nv,double* out,double* hout) {
    // Pair-major, then master-major, exactly as the original scalar scatter.
    for(size_t i=0;i<n;++i) {
        for(int c=0;c<3;++c) { out[ns[i]+c*nv]+=f[i*3+c]; hout[ns[i]+c*nv]+=h[i*3+c]; }
        for(int64_t j=off[i];j<off[i+1];++j) for(int c=0;c<3;++c) {
            out[vs[j]+c*nv]-=w[j]*f[i*3+c]; hout[vs[j]+c*nv]-=w[j]*h[i*3+c];
        }
    }
}

struct NodalForce { std::int64_t node; V3 force; };
// Keep first-occurrence order (slave first), including repeated/slave supports.
// An unordered lookup accelerates indexing but never determines output order.
inline std::vector<NodalForce> pair_force_map(std::int64_t slave,const std::vector<std::int64_t>& vertices,
                                             const std::vector<double>& weights,const V3& f) {
    std::vector<NodalForce> out{{slave,f}};
    std::unordered_map<std::int64_t,size_t> positions{{slave,0}};
    const size_t n=std::min(vertices.size(),weights.size());
    for (size_t i=0;i<n;++i) {
        const std::int64_t vn=vertices[i];
        const double wj=weights[i];
        const V3 fj={(-wj)*f[0],(-wj)*f[1],(-wj)*f[2]};
        auto found=positions.find(vn);
        if (found!=positions.end()) {
            V3& c=out[found->second].force;
            c={c[0]+fj[0],c[1]+fj[1],c[2]+fj[2]};
        } else {
            positions.emplace(vn,out.size());
            out.push_back({vn,{0.0+fj[0],0.0+fj[1],0.0+fj[2]}});
        }
    }
    return out;
}

// Reuse the current support for normal and tangent maps in one evaluation.
// TRI/QUAD slots stay on the stack; other supports retain the general map.
// Inputs are borrowed only for this stencil's lifetime, not across steps.
class PairForceStencil {
    std::int64_t slave_;
    const std::vector<std::int64_t>& vertices_;
    const std::vector<double>& weights_;
    size_t terms_,size_=1;
    std::array<std::int64_t,5> nodes_;
    std::array<size_t,4> slots_;
public:
    PairForceStencil(std::int64_t slave,const std::vector<std::int64_t>& vertices,
                     const std::vector<double>& weights)
        : slave_(slave),vertices_(vertices),weights_(weights),
          terms_(std::min(vertices.size(),weights.size())) {
        if(terms_>slots_.size()) return;
        nodes_[0]=slave;
        for(size_t j=0;j<terms_;++j) {
            size_t slot=0;
            while(slot<size_ && nodes_[slot]!=vertices[j]) ++slot;
            if(slot==size_) nodes_[size_++]=vertices[j];
            slots_[j]=slot;
        }
    }
    std::vector<NodalForce> forces(const V3& force) const {
        if(terms_>slots_.size()) return pair_force_map(slave_,vertices_,weights_,force);
        std::vector<NodalForce> out;
        out.reserve(size_);
        out.push_back({slave_,force});
        for(size_t j=1;j<size_;++j) out.push_back({nodes_[j],{0.,0.,0.}});
        // Keep individual weighted contributions: combining duplicate weights
        // first changes cancellation and can hide nonfinite operands.
        for(size_t j=0;j<terms_;++j) {
            const double weight=weights_[j];
            const V3 reaction={(-weight)*force[0],(-weight)*force[1],(-weight)*force[2]};
            auto& target=out[slots_[j]].force;
            target={target[0]+reaction[0],target[1]+reaction[1],target[2]+reaction[2]};
        }
        return out;
    }
};

// Caller supplies validated nonnegative indices, in Python dictionary order.
inline double nodal_work(const std::vector<NodalForce>& forces,const double* du) {
    double acc=0.0;
    for (const auto& entry:forces) {
        const std::int64_t n=entry.node;
        const V3 r={du[3*n],du[3*n+1],du[3*n+2]};
        acc=acc+dot3_fresh(r,entry.force);
    }
    return acc;
}

// the passive law's swept
// approach, objective: -n · du_obj, du_obj the corotated relative increment over the face's own ordered vertices at the
// two levels; the raw -n · du_rel bit for bit when the face's frame did not turn.
inline double objective_swept(const V3& normal,const std::vector<int64_t>& anchors,const double* coordinates,
                              const double* increment,size_t count,const V3& relative,const V3& displacement,
                              EndpointCoordinates old={},const V3* old_relative=nullptr) {
    if(bool(old.data)!=bool(old_relative)) throw std::invalid_argument("incomplete contact endpoint authority");
    const auto current=material_frame(anchors,coordinates,count);
    const auto previous=old.data ? material_frame(anchors,old.data,count,nullptr,old.stride)
                                : material_frame(anchors,coordinates,count,increment);
    if(previous==current) return -dot3_fresh(normal,displacement);
    const auto prior=old_relative ? *old_relative : sub(relative,displacement);
    return -dot3_fresh(normal,sub(relative,rotate_material(prior,previous,current)));
}

}  // namespace ck
