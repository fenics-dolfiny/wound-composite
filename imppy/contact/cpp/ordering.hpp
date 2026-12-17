// Face ordering with the installed numerical runtime's native SVD and sort.
// The ABI is supplied once by a binding; no Python object/callback enters the
// geometry path. Keeping the scalar SVD preserves its singular-vector signs.
#pragma once
#include "kernels.hpp"
#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <numeric>

namespace ck {
using NumericLoop=void (*)(char**,const intptr_t*,const intptr_t*,void*);
using NumericArgSort=int (*)(void*,intptr_t*,intptr_t,void*);
struct OrderingBackend {
    NumericLoop svd=nullptr,atan2=nullptr;
    void *svd_data=nullptr,*atan2_data=nullptr;
    NumericArgSort argsort=nullptr;
    void require() const {
        if(!svd || !atan2 || !argsort) throw std::runtime_error("native contact ordering backend is unavailable");
    }
};
inline OrderingBackend ordering_backend;
inline V3 plane_normal_pca(const std::vector<V3>& points) {
    if(points.size()<3) return {0.,0.,1.};
    ordering_backend.require();
    const auto center=mean_rows(points);
    std::vector<V3> centered(points.size()),left(points.size());
    for(size_t i=0;i<points.size();++i) centered[i]=sub(points[i],center);
    double values[3]{NAN,NAN,NAN},right[9]; std::fill_n(right,9,NAN);
    char* args[]{reinterpret_cast<char*>(centered.data()),reinterpret_cast<char*>(left.data()),
                 reinterpret_cast<char*>(values),reinterpret_cast<char*>(right)};
    const intptr_t dimensions[]{1,intptr_t(points.size()),3,3};
    const intptr_t steps[]{0,0,0,0,3*sizeof(double),sizeof(double),3*sizeof(double),sizeof(double),
                          sizeof(double),3*sizeof(double),sizeof(double)};
    std::fenv_t environment; std::feholdexcept(&environment);
    ordering_backend.svd(args,dimensions,steps,ordering_backend.svd_data);
    const bool failed=std::fetestexcept(FE_INVALID); std::fesetenv(&environment);
    const V3 normal{right[6],right[7],right[8]};
    const double length=norm3_fresh(normal);
    return failed || !std::isfinite(length) || length<1e-20 ? V3{0.,0.,1.} : divs(normal,length);
}
inline std::vector<int64_t> face_vertex_order(const std::vector<V3>& points) {
    ordering_backend.require();
    std::vector<int64_t> result(points.size()); std::iota(result.begin(),result.end(),0);
    if(points.size()<3) return result;
    const auto normal=plane_normal_pca(points),center=mean_rows(points);
    V3 t1,t2; tangent_basis_from_normal(normal,t1,t2);
    const auto uv=project_uv(points,center,t1,t2);
    V2 average{}; for(const auto& row:uv) { average[0]+=row[0]; average[1]+=row[1]; }
    average[0]/=double(uv.size()); average[1]/=double(uv.size());
    std::vector<double> x(uv.size()),y(uv.size()),angles(uv.size());
    for(size_t i=0;i<uv.size();++i) { x[i]=uv[i][0]-average[0]; y[i]=uv[i][1]-average[1]; }
    char* args[]{reinterpret_cast<char*>(y.data()),reinterpret_cast<char*>(x.data()),reinterpret_cast<char*>(angles.data())};
    const intptr_t dimensions[]{intptr_t(uv.size())},steps[]{sizeof(double),sizeof(double),sizeof(double)};
    ordering_backend.atan2(args,dimensions,steps,ordering_backend.atan2_data);
    static_assert(sizeof(int64_t)==sizeof(intptr_t));
    if(ordering_backend.argsort(angles.data(),reinterpret_cast<intptr_t*>(result.data()),intptr_t(result.size()),nullptr)<0)
        throw std::runtime_error("native contact angle ordering failed");
    return result;
}
struct OrderedFaceResult { std::vector<int64_t> order; FaceResult value; };
inline OrderedFaceResult unordered_face_eval(const std::vector<V3>& points,const V3& normal,const V3& query,
        const std::optional<V2>& initial,const std::optional<double>& hint,bool local_only,CpStats& stats) {
    OrderedFaceResult result; result.order=face_vertex_order(points);
    std::vector<V3> ordered(points.size());
    for(size_t i=0;i<points.size();++i) ordered[i]=points[result.order[i]];
    result.value=face_closest_eval(ordered,normal,query,initial,hint,local_only,stats);
    return result;
}
} // namespace ck
