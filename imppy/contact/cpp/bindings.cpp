// pybind11 module `_contact_cpp`: the C++ closest-point family behind the
// Python signatures of imppy/contact/geometry.py / imppy/contact/search.py and
// the local/distributed contact transaction bindings. imppy/contact/kernels.py
// provides the source-checked service bundle; native adapters also load it.
#include <pybind11/numpy.h>
#include "selection_bindings.h"
#include "array_bindings.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <unordered_set>

#include <omp.h>                 // OpenMP over independent lanes

#include "kernels.hpp"
#include "pairs.hpp"
#include "geometry_fd.hpp"
#include "law.hpp"
#include "search.hpp"
#include "validity.hpp"
#include "spatial.hpp"
#include "ordering.hpp"

// OpenMP over the lanes of the batched entries. Every
// lane writes its own slots and nothing is reduced across lanes, so the bits
// do not depend on the thread count through cross-lane reduction. The count follows the
// configuration (output.threads, per rank) through set_threads; a batch
// below CK_OMP_MIN lanes stays serial (the forward loop's per-node fallback
// calls hand over a handful of items each).
// Kernel calls release the GIL while Python can configure another bundle.
// The count is execution policy only; no numerical state is shared by lanes.
static std::atomic<int> g_threads{1};
static const std::int64_t CK_OMP_MIN = 1024;
// The batched quad prepass has its own team threshold. Every lane writes
// only its own output slots and performs no cross-lane reduction.
static const std::int64_t CK_OMP_MIN_QUAD = 256;
// Validity certificates have a smaller team threshold for their heavier
// per-element work; verdicts remain disjoint per-lane outputs.
static const std::int64_t CK_OMP_MIN_VALIDITY = 64;
static void set_threads(int n) { g_threads.store(n < 1 ? 1 : n,std::memory_order_relaxed); }
static int get_threads() { return g_threads.load(std::memory_order_relaxed); }

namespace py = pybind11;
namespace contact_bridge { void bind_state(py::module_&); void bind_selection(py::module_&); void bind_protocol(py::module_&); void bind_contact_search(py::module_&); void bind_distributed_contact(py::module_&); }
namespace contact_bridge { void bind_ordering(py::module_&); }
namespace contact_bridge { void bind_contact_lifecycle(py::module_&); }
// Contiguous views can still begin at unaligned byte-buffer offsets. Read-only
// conversions borrow aligned inputs and copy exceptional unaligned ones.
static constexpr int READONLY_ARRAY_ALIGNMENT = py::detail::npy_api::NPY_ARRAY_ALIGNED_;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
using ArrL = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
// Mutable outputs must stay borrowed: an ALIGNED conversion could copy them.
using MutableArray = py::array_t<double, py::array::c_style>;
using IndexArray = py::array_t<int64_t, py::array::c_style | READONLY_ARRAY_ALIGNMENT>;

#ifndef CONTACT_CPP_SOURCE_SHA256
#define CONTACT_CPP_SOURCE_SHA256 "unhashed"
#endif

namespace {

py::tuple pack_candidate_reply_py(const IndexArray& candidates,const IndexArray& history,const IndexArray& faces) {
    if(candidates.ndim()!=1 || history.ndim()!=1 || faces.ndim()!=1)
        throw std::invalid_argument("candidate indices must be vectors");
    const auto cr=candidates.data(), hr=history.data(), f=faces.data();
    const auto n=candidates.size(), nh=history.size(), nf=faces.size();
    py::array_t<int64_t> ids(n); auto out=ids.mutable_data();
    std::vector<int64_t> rows;
    {
        py::gil_scoped_release release;
        rows=contact_spatial::pack_candidate_reply(cr,n,hr,nh,f,nf,out);
    }
    return py::make_tuple(contact_bridge::copied_array(rows),ids);
}

py::tuple remap_candidates_py(const IndexArray& offsets,const IndexArray& candidates,const IndexArray& faces) {
    if(offsets.ndim()!=1 || offsets.size()==0 || candidates.ndim()!=1 || faces.ndim()!=1)
        throw std::invalid_argument("invalid candidate CSR vectors");
    const auto off=offsets.data(), ids=candidates.data(), f=faces.data();
    const auto nq=offsets.size()-1, n=candidates.size(), nf=faces.size();
    if(off[0]!=0 || off[nq]!=n || !std::is_sorted(off,off+nq+1))
        throw std::invalid_argument("invalid candidate CSR offsets");
    contact_spatial::RemappedCandidates result;
    {
        py::gil_scoped_release release;
        result=contact_spatial::remap_candidates(off,ids,f,nq,nf);
    }
    return py::make_tuple(contact_bridge::copied_array(result.offsets),contact_bridge::copied_array(result.rows));
}

py::tuple owner_groups_py(const IndexArray& indices,const IndexArray& counts) {
    if(indices.ndim()!=1 || counts.ndim()!=1)
        throw std::invalid_argument("owner connectivity must be int64 vectors");
    contact_spatial::OwnerGroups out;
    {
        py::gil_scoped_release release;
        out=contact_spatial::owner_groups(indices.data(),counts.data(),counts.size(),indices.size());
    }
    py::dict groups;
    const int widths[3]={8,6,4};
    for(int i=0;i<3;++i) {
        auto vertices=contact_bridge::copied_array(out.vertices[i]);
        vertices.resize({py::ssize_t(out.ids[i].size()),py::ssize_t(widths[i])});
        groups[py::int_(widths[i])]=py::make_tuple(contact_bridge::copied_array(out.ids[i]),vertices);
    }
    return py::make_tuple(contact_bridge::copied_array(out.faces),out.cells.size(),groups);
}

py::tuple screen_forward_candidates_py(const IndexArray& nodes,const Arr& coordinates,
        const Arr& centers,const Arr& normals,const Arr& thresholds,
        const py::array_t<bool,py::array::c_style | py::array::forcecast>& active,
        const IndexArray& offsets,const IndexArray& faces) {
    if(nodes.ndim()!=1 || offsets.ndim()!=1 || faces.ndim()!=1 || coordinates.ndim()!=2
            || coordinates.shape(1)!=3 || centers.ndim()!=2 || centers.shape(1)!=3
            || normals.ndim()!=2 || normals.shape(0)!=centers.shape(0) || normals.shape(1)!=3
            || thresholds.ndim()!=1 || thresholds.size()!=centers.shape(0)
            || active.ndim()!=1 || active.size()!=centers.shape(0))
        throw std::invalid_argument("invalid forward screening arrays");
    const auto nv=coordinates.shape(0),nf=centers.shape(0);
    for(py::ssize_t i=0;i<nodes.size();++i)
        if(nodes.data()[i]<0 || nodes.data()[i]>=nv) throw std::invalid_argument("invalid forward query node");
    if(offsets.size()) {
        const auto off=offsets.data();
        if(offsets.size()!=nv+1 || off[0]!=0 || off[nv]!=faces.size()
                || !std::is_sorted(off,off+offsets.size()))
            throw std::invalid_argument("invalid forward screening CSR");
        for(py::ssize_t i=0;i<faces.size();++i)
            if(faces.data()[i]<0 || faces.data()[i]>=nf) throw std::invalid_argument("invalid forward screening face");
    } else if(faces.size()) throw std::invalid_argument("faces without forward screening offsets");
    ck::ScreenedCandidates out;
    {
        py::gil_scoped_release release;
        out=ck::screen_forward_candidates(nodes.data(),nodes.size(),coordinates.data(),centers.data(),
            normals.data(),thresholds.data(),active.data(),nf,offsets.data(),faces.data(),offsets.size()!=0,get_threads());
    }
    return py::make_tuple(contact_bridge::copied_array(out.nodes),contact_bridge::copied_array(out.offsets),contact_bridge::copied_array(out.faces));
}

py::tuple face_group_geometry_py(const Arr& points) {
    if(points.ndim()!=3 || (points.shape(1)!=3 && points.shape(1)!=4) || points.shape(2)!=3)
        throw std::invalid_argument("face_group_geometry: expected (n,3|4,3)");
    const py::ssize_t n=points.shape(0), m=points.shape(1);
    Arr centers({n,py::ssize_t(3)}), normals({n,py::ssize_t(3)}), edges(n), norms(n);
    const double* p=points.data();
    double *c=centers.mutable_data(), *u=normals.mutable_data();
    double *e=edges.mutable_data(), *r=norms.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if(n>=CK_OMP_MIN)
        for(py::ssize_t i=0;i<n;++i)
            ck::face_group_geometry(p+3*m*i,int(m),c+3*i,u+3*i,e[i],r[i]);
    }
    return py::make_tuple(centers,normals,edges,norms);
}

// Binding-owned storage keeps all NumPy buffers alive while the native call
// runs without the GIL. Geometry and certificate entries share one contract.
struct ForwardOwnerArrays {
    Arr ca, fa, centers, normals, edges;
    py::array_t<bool> eroded, inverted, footprint;
    ck::ForwardOwnerInput input{};
    ck::ForwardOwnerOutput output{};

    ForwardOwnerArrays(const Arr& coordinates,const IndexArray& offsets,
        const IndexArray& vertices,const IndexArray& owner_offsets,const IndexArray& owner_vertices,
        py::object activity,py::object face_activity,
        double threshold,const Arr& bounds,double dip_factor,double h_contact) {
    if(coordinates.ndim()!=2 || coordinates.shape(1)!=3
            || bounds.ndim()!=2 || bounds.shape(0)!=2 || bounds.shape(1)!=3
            || offsets.ndim()!=1 || !offsets.size() || vertices.ndim()!=1
            || owner_offsets.ndim()!=1 || owner_offsets.size()!=offsets.size() || owner_vertices.ndim()!=1)
        throw std::invalid_argument("invalid forward owner geometry arrays");
    const py::ssize_t nf=offsets.size()-1;
    const bool has_activity=!activity.is_none(), has_face_activity=!face_activity.is_none();
    ca=has_activity ? activity.cast<Arr>() : Arr(0);
    fa=has_face_activity ? face_activity.cast<Arr>() : Arr(0);
    if(ca.ndim()!=1 || fa.ndim()!=1 || (has_face_activity && fa.size()!=nf))
        throw std::invalid_argument("invalid forward owner geometry activity");
    centers=Arr({nf,py::ssize_t(3)}); normals=Arr({nf,py::ssize_t(3)}); edges=Arr(nf);
    eroded=py::array_t<bool>(nf); inverted=py::array_t<bool>(nf); footprint=py::array_t<bool>(nf);
    input={coordinates.data(),ca.data(),fa.data(),bounds.data(),
        offsets.data(),vertices.data(),owner_offsets.data(),owner_vertices.data(),
        size_t(coordinates.shape(0)),size_t(nf),size_t(vertices.size()),size_t(owner_vertices.size()),
        size_t(ca.size()),has_activity,has_face_activity,threshold,dip_factor,h_contact};
    output={centers.mutable_data(),normals.mutable_data(),edges.mutable_data(),
        eroded.mutable_data(),inverted.mutable_data(),footprint.mutable_data()};
    }
};

py::tuple forward_owner_geometry_py(const Arr& coordinates,const IndexArray& offsets,
        const IndexArray& vertices,const IndexArray& owner_offsets,const IndexArray& owner_vertices,
        py::object activity,py::object face_activity,
        double threshold,const Arr& bounds,double dip_factor,double h_contact) {
    ForwardOwnerArrays a(coordinates,offsets,vertices,owner_offsets,owner_vertices,
        activity,face_activity,threshold,bounds,dip_factor,h_contact);
    {
        py::gil_scoped_release release;
        ck::forward_owner_geometry(a.input,a.output,get_threads());
    }
    return py::make_tuple(a.centers,a.normals,a.edges,a.eroded,a.inverted,a.footprint);
}

py::tuple forward_owner_precompute_py(const Arr& coordinates,const IndexArray& offsets,
        const IndexArray& vertices,const IndexArray& owner_offsets,const IndexArray& owner_vertices,
        py::object activity,py::object face_activity,
        double threshold,const Arr& bounds,double dip_factor,double h_contact,
        const IndexArray& face_elements,const IndexArray& first_face,const Arr& reference,double quad_epsilon,
        py::object topology) {
    ForwardOwnerArrays a(coordinates,offsets,vertices,owner_offsets,owner_vertices,
        activity,face_activity,threshold,bounds,dip_factor,h_contact);
    if(face_elements.ndim()!=1 || size_t(face_elements.size())!=a.input.faces
            || first_face.ndim()!=1 || reference.ndim()!=1 || reference.size()!=first_face.size())
        throw std::invalid_argument("invalid forward owner certificate arrays");
    ck::ForwardCertificateInput certificate{face_elements.data(),first_face.data(),reference.data(),
        size_t(first_face.size()),quad_epsilon,0};
    // Equal sizes do not establish identity. Verify the caller's tables before
    // borrowing a topology's previously certified geometry.
    ck::CertificateCache* cache=contact_bridge::topology_certificates(topology,a.input,certificate);
    py::array_t<bool> masked(py::ssize_t(a.input.faces));     // (rim rule) validity-only mask (nts.py masked_out)
    a.output.masked=masked.mutable_data();
    ck::ForwardOwnerEvidence evidence;
    {
        py::gil_scoped_release release;
        evidence=ck::forward_owner_precompute(a.input,certificate,a.output,get_threads(),cache);
    }
    py::dict counts;
    const char* keys[]={"inverted","undecided","degenerate_el","folded","degenerate","disagreement"};
    for(size_t i=0;i<evidence.validity.size();++i) counts[keys[i]]=evidence.validity[i];
    return py::make_tuple(py::make_tuple(a.centers,a.normals,a.edges,a.eroded,
        evidence.eroded,evidence.gross_flip,counts),masked,contact_bridge::reserve_block(evidence));
}

ck::V3 to_v3(const Arr& a, const char* what) {
    if (a.ndim() != 1 || a.shape(0) != 3) throw std::invalid_argument(std::string(what) + ": expected shape (3,)");
    const double* p = a.data();
    return {p[0], p[1], p[2]};
}

std::vector<ck::V3> to_rows(const Arr& a, const char* what) {
    if (a.ndim() != 2 || a.shape(1) != 3 || a.shape(0) < 1) throw std::invalid_argument(std::string(what) + ": expected shape (m, 3), m >= 1");
    std::vector<ck::V3> rows(size_t(a.shape(0)));
    const double* p = a.data();
    for (py::ssize_t i = 0; i < a.shape(0); i++) rows[size_t(i)] = {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
    return rows;
}

ck::P4 to_p4(const Arr& a, const char* what) {
    if (a.ndim() != 2 || a.shape(0) != 4 || a.shape(1) != 3) throw std::invalid_argument(std::string(what) + ": expected shape (4, 3)");
    const double* p = a.data();
    ck::P4 P;
    for (int k = 0; k < 4; k++) P[k] = {p[3 * k], p[3 * k + 1], p[3 * k + 2]};
    return P;
}

// Borrow contiguous input storage; load only the lane consumed by the kernel.
// Arguments own these buffers through the complete GIL-free call.
struct PatchRows {
    const double* values; size_t count;
    PatchRows(const Arr& a,const char* what) {
        if(a.ndim()!=3 || a.shape(1)!=4 || a.shape(2)!=3)
            throw std::invalid_argument(std::string(what)+": expected shape (n, 4, 3)");
        values=a.data(); count=size_t(a.shape(0));
    }
    size_t size() const { return count; }
    ck::P4 operator[](size_t i) const {
        ck::P4 out;
        for(size_t k=0;k<4;++k) out[k]={values[12*i+3*k],values[12*i+3*k+1],values[12*i+3*k+2]};
        return out;
    }
};
struct PointRows {
    const double* values; size_t stride;
    PointRows(const Arr& a,size_t n,const char* what) {
        if(a.ndim()==1 && a.shape(0)==3) stride=0;
        else if(a.ndim()==2 && a.shape(1)==3 && size_t(a.shape(0))==n) stride=3;
        else throw std::invalid_argument(std::string(what)+": expected shape (3,) or (n, 3)");
        values=a.data();
    }
    ck::V3 operator[](size_t i) const { const auto* p=values+stride*i; return {p[0],p[1],p[2]}; }
};

py::array_t<double> arr3(const ck::V3& v) {
    py::array_t<double> a(3);
    double* p = a.mutable_data();
    p[0] = v[0]; p[1] = v[1]; p[2] = v[2];
    return a;
}

py::array_t<double> arr_vec(const std::vector<double>& v) {
    py::array_t<double> a(py::ssize_t(v.size()));
    double* p = a.mutable_data();
    for (size_t i = 0; i < v.size(); i++) p[i] = v[i];
    return a;
}

std::optional<double> opt_double(const py::object& o) {
    if (o.is_none()) return std::nullopt;
    return o.cast<double>();
}

std::optional<ck::V2> opt_pair(const py::object& o) {
    if (o.is_none()) return std::nullopt;
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    if (py::len(s) != 2) throw std::invalid_argument("expected a pair (xi, eta)");
    return ck::V2{s[0].cast<double>(), s[1].cast<double>()};
}

std::optional<std::int64_t> opt_long(const py::object& o) {
    if (o.is_none()) return std::nullopt;
    return o.cast<std::int64_t>();
}

// _CP_STATS is the Python dict; the increments of one call are merged the way
// the Python solvers write them (+= for counters, max() for the two maxima).

void merge_stats(py::dict d, const ck::CpStats& s) {
    auto add = [&](const char* k, std::int64_t v) {
        if (v) d[k] = py::int_(d[k].cast<std::int64_t>() + v);
    };
    ck::visit_cp_counters([&](const char* name,auto member) {
        add(name,s.*member);
    });
    if (s.cert_boxes_max >= 0) {
        std::int64_t cur = d["cert_boxes_max"].cast<std::int64_t>();
        if (s.cert_boxes_max > cur) d["cert_boxes_max"] = py::int_(s.cert_boxes_max);
    }
    if (s.gain_max > -ck::INF) {
        double cur = d["gain_max"].cast<double>();
        if (s.gain_max > cur) d["gain_max"] = py::float_(s.gain_max);
    }
}

py::object face_closest_eval_py(const Arr& pts, const Arr& normal, const Arr& x, const py::object& xi_eta0,
                                const py::object& d2_hint, bool local_only, py::dict stats) {
    std::vector<ck::V3> rows = to_rows(pts, "face_pts3");
    ck::V3 n = to_v3(normal, "face_normal");
    ck::V3 xp = to_v3(x, "x_point3");
    ck::CpStats st;
    ck::FaceResult r;
    try {
        r = ck::face_closest_eval(rows, n, xp, opt_pair(xi_eta0), opt_double(d2_hint), local_only, st);
    } catch (...) {
        merge_stats(stats, st);                 // the reference counts as it goes; so does the mirror
        throw;
    }
    merge_stats(stats, st);
    py::object x_closest = r.has_x_closest ? py::object(arr3(r.x_closest)) : py::object(py::none());
    py::object xieta = r.has_xieta ? py::object(py::make_tuple(r.xieta[0], r.xieta[1])) : py::object(py::none());
    return py::make_tuple(arr_vec(r.w), arr3(r.n_use), x_closest, r.gap_signed, r.dip, r.dist2, xieta);
}

py::object unordered_face_eval_py(py::sequence vertices,const Arr& pts,const Arr& normal,const Arr& x,
        const py::object& xi_eta0,const py::object& d2_hint,bool local_only,py::dict stats) {
    const auto points=to_rows(pts,"face_pts3");
    if(size_t(vertices.size())!=points.size()) throw py::value_error("face identities and coordinates disagree");
    const auto n=to_v3(normal,"face_normal"),query=to_v3(x,"x_point3");
    const auto initial=opt_pair(xi_eta0); const auto hint=opt_double(d2_hint);
    ck::OrderedFaceResult result; ck::CpStats delta;
    try { py::gil_scoped_release release; result=ck::unordered_face_eval(points,n,query,initial,hint,local_only,delta); }
    catch(...) { merge_stats(stats,delta); throw; }
    merge_stats(stats,delta);
    py::list ordered; for(auto index:result.order) ordered.append(vertices[index]);
    const auto& r=result.value;
    return py::make_tuple(ordered,arr_vec(r.w),arr3(r.n_use),
        r.has_x_closest ? py::object(arr3(r.x_closest)) : py::object(py::none()),r.gap_signed,r.dip,r.dist2,
        r.has_xieta ? py::object(py::make_tuple(r.xieta[0],r.xieta[1])) : py::object(py::none()));
}

py::tuple exact_reverse_quads_py(const Arr& patches, const Arr& normals, const Arr& points,
                                const py::array& q_obj, const py::array& f_obj, const py::array& p_obj,
                                py::dict stats) {
    using Indices = py::array_t<int64_t, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
    if (patches.ndim()!=3 || patches.shape(1)!=4 || patches.shape(2)!=3 ||
        normals.ndim()!=2 || normals.shape(1)!=3 || points.ndim()!=2 || points.shape(1)!=3)
        throw py::value_error("invalid exact reverse geometry");
    const auto count=q_obj.size();
    for (const auto& a : {q_obj, f_obj, p_obj})
        if (!a.dtype().is(py::dtype::of<int64_t>()) || a.ndim()!=1 || a.size()!=count)
            throw py::value_error("invalid exact reverse index");
    Indices qs(q_obj), fs(f_obj), ps(p_obj);
    for (py::ssize_t k=0;k<count;++k)
        if(qs.data()[k]<0 || qs.data()[k]>=patches.shape(0) || fs.data()[k]<0 || fs.data()[k]>=normals.shape(0) ||
           ps.data()[k]<0 || ps.data()[k]>=points.shape(0)) throw py::value_error("exact reverse index out of range");
    py::array_t<double> weights({count,py::ssize_t(4)}), normal({count,py::ssize_t(3)}), gap(count), d2(count), xe({count,py::ssize_t(2)});
    auto w=weights.mutable_data(), no=normal.mutable_data(), g=gap.mutable_data(), d=d2.mutable_data(), x=xe.mutable_data();
    ck::CpStats st;
    try {
        py::gil_scoped_release release;
        std::vector<ck::V3> patch(4);
        // Serial within the batch preserves exception and statistics order.
        // Owners execute independently under MPI; no collective lives here.
        for(py::ssize_t k=0;k<count;++k) {
            const auto Q=patches.data()+12*qs.data()[k], N=normals.data()+3*fs.data()[k], X=points.data()+3*ps.data()[k];
            for(int j=0;j<4;++j) patch[j]={Q[3*j],Q[3*j+1],Q[3*j+2]};
            auto r=ck::face_closest_eval(patch,{N[0],N[1],N[2]},{X[0],X[1],X[2]},std::nullopt,std::nullopt,false,st);
            for(int j=0;j<4;++j) w[4*k+j]=r.w[j];
            for(int j=0;j<3;++j) no[3*k+j]=r.n_use[j];
            g[k]=r.gap_signed; d[k]=r.dist2;
            x[2*k]=r.has_xieta ? r.xieta[0] : std::numeric_limits<double>::quiet_NaN();
            x[2*k+1]=r.has_xieta ? r.xieta[1] : std::numeric_limits<double>::quiet_NaN();
        }
    } catch (...) { merge_stats(stats,st); throw; }
    merge_stats(stats,st);
    return py::make_tuple(weights,normal,gap,d2,xe);
}

py::object geometry_fd_rows_py(const Arr& slave,const Arr& pts,const Arr& nref,
                              double fn,const Arr& ftref,const py::object& accepted,
                              double cbrt_eps,py::dict stats,py::dict fdstats) {
    auto x=to_v3(slave,"slave"), n=to_v3(nref,"normal"), ft=to_v3(ftref,"tangential force");
    auto points=to_rows(pts,"master points"); auto xe=opt_pair(accepted);
    if(points.size()<3) return py::none();
    ck::CpStats cp; ck::FdStats fd; std::vector<double> rows; bool ok;
    {
        // No Python object access in the stencil or its nested closest-point
        // evaluations. Merge all evidence only after reacquiring the GIL.
        py::gil_scoped_release release;
        ok=ck::geometry_fd_rows(x,points,n,fn,ft,xe,cbrt_eps,rows,cp,fd);
    }
    merge_stats(stats,cp);
    fdstats["central"]=fdstats["central"].cast<std::int64_t>()+fd.central;
    fdstats["one_sided"]=fdstats["one_sided"].cast<std::int64_t>()+fd.one_sided;
    fdstats["both_sided"]=fdstats["both_sided"].cast<std::int64_t>()+fd.both_sided;
    if(!ok) return py::none();
    return arr_vec(rows);
}

py::tuple centroid_candidates_py(Arr points,Arr centroids,Arr normals,IndexArray order,int64_t count) {
    for (const auto& a:{points,centroids,normals})
        if (a.ndim()!=2 || a.shape(1)!=3) throw py::value_error("centroid geometry must have shape (n,3)");
    const auto nq=points.shape(0),nf=centroids.shape(0);
    if (normals.shape(0)!=nf || order.ndim()!=1 || order.size()!=nf)
        throw py::value_error("centroids, normals and face order must agree");
    for (const auto& a:{points,centroids,normals})
        for (py::ssize_t i=0;i<a.size();++i)
            if (!std::isfinite(a.data()[i])) throw py::value_error("centroid geometry must be finite");
    const py::ssize_t k=count<=0 ? nf : std::min<int64_t>(count,nf);
    py::array_t<int64_t> indices({nq,k});
    py::array_t<double> distances({nq,k});
    if (!k || !nq) return py::make_tuple(indices,distances);
    const int nt=nq>=32 ? int(std::min<int64_t>(get_threads(),nq)) : 1;
    // Allocate scratch before OpenMP: no allocation/exception inside a lane.
    std::vector<std::vector<ck::CentroidCandidate>> scratch(nt,std::vector<ck::CentroidCandidate>(k));
    std::vector<char> valid(nq,1);
    auto x=points.data(),c=centroids.data(),n=normals.data();
    auto ord=order.data(); auto out=indices.mutable_data(); auto d=distances.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt>1)
        for (py::ssize_t i=0;i<nq;++i)
            valid[i]=ck::centroid_row(x+3*i,c,n,ord,nf,k,scratch[omp_get_thread_num()].data(),out+i*k,d+i*k);
    }
    if (std::find(valid.begin(),valid.end(),0)!=valid.end()) throw py::value_error("invalid centroid distance");
    return py::make_tuple(indices,distances);
}

py::tuple reverse_quad_eval_py(IndexArray candidates,IndexArray quad_local,Arr patches,Arr normals,Arr points) {
    if (candidates.ndim()!=2 || quad_local.ndim()!=1 || patches.ndim()!=3 || patches.shape(1)!=4 || patches.shape(2)!=3
        || normals.ndim()!=2 || normals.shape(0)!=quad_local.size() || normals.shape(1)!=3
        || points.ndim()!=2 || points.shape(0)!=candidates.shape(0) || points.shape(1)!=3)
        throw py::value_error("invalid indexed quad geometry");
    const auto* cand=candidates.data(); const auto* ql=quad_local.data();
    const auto npair=candidates.size(),width=candidates.shape(1);
    for (py::ssize_t i=0;i<quad_local.size();++i)
        if (ql[i]<-1 || ql[i]>=patches.shape(0)) throw py::value_error("invalid indexed quad mapping");
    py::ssize_t count=0;
    for (py::ssize_t i=0;i<npair;++i) {
        if (cand[i]<0 || cand[i]>=quad_local.size()) throw py::value_error("invalid candidate face");
        count+=ql[cand[i]]>=0;
    }
    py::array_t<int64_t> lanes{count}; auto ids=lanes.mutable_data();
    for (py::ssize_t i=0,j=0;i<npair;++i) if (ql[cand[i]]>=0) ids[j++]=i;
    py::array_t<double> W({count,py::ssize_t(4)}),gap{count},dip{count},dist2{count};
    py::array_t<double> xieta({count,py::ssize_t(2)}),n_out({count,py::ssize_t(3)});
    py::array_t<bool> inside{count},nonconv{count};
    auto w=W.mutable_data(),g=gap.mutable_data(),d=dip.mutable_data(),d2=dist2.mutable_data();
    auto xe=xieta.mutable_data(),no=n_out.mutable_data();
    auto in=inside.mutable_data(),nc=nonconv.mutable_data();
    auto q=patches.data(),n=normals.data(),x=points.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if(count>=CK_OMP_MIN_QUAD)
        for (py::ssize_t i=0;i<count;++i) {
            const auto face=cand[ids[i]],row=ids[i]/width;
            ck::P4 patch;
            for (int v=0;v<4;++v) for (int c=0;c<3;++c) patch[v][c]=q[12*ql[face]+3*v+c];
            ck::V3 normal{n[3*face],n[3*face+1],n[3*face+2]},point{x[3*row],x[3*row+1],x[3*row+2]};
            const auto value=ck::quad_closest_lane(patch,normal,point,0.,0.,10);
            for (int v=0;v<4;++v) w[4*i+v]=value.W[v];
            g[i]=value.gap; d[i]=value.dip; d2[i]=value.dist2;
            xe[2*i]=value.xi; xe[2*i+1]=value.eta;
            in[i]=value.inside; nc[i]=value.nonconv;
            for (int c=0;c<3;++c) no[3*i+c]=value.n_out[c];
        }
    }
    return py::make_tuple(lanes,W,gap,dip,dist2,xieta,inside,n_out,nonconv);
}

py::tuple contact_law_batch_py(Arr normal,Arr velocity,Arr displacement,Arr slip0,Arr normal0,ArrL has_normal0,
                              Arr fields,double kn,double cn,double kt,double cap,double mu,double tau,
                              bool use_tau,bool spring_only) {
    if(fields.ndim()!=2 || fields.shape(1)!=4) throw py::value_error("law fields must have shape (n,4)");
    auto n=fields.shape(0);
    for(const auto& a:{normal,velocity,displacement,slip0,normal0})
        if(a.ndim()!=2 || a.shape(0)!=n || a.shape(1)!=3) throw py::value_error("law vectors must have shape (n,3)");
    if(has_normal0.ndim()!=1 || has_normal0.size()!=n) throw py::value_error("invalid previous-normal mask");
    py::array_t<double> scalars({n,py::ssize_t(15)}),vectors({n,py::ssize_t(6),py::ssize_t(3)});
    auto s=scalars.mutable_data(),out=vectors.mutable_data();
    auto nn=normal.data(),vv=velocity.data(),du=displacement.data(),old=slip0.data(),prev=normal0.data(),f=fields.data();
    auto has=has_normal0.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for num_threads(get_threads()) if(n >= CK_OMP_MIN)
        for(py::ssize_t i=0;i<n;++i) {
            auto v3=[i](const double* p) { return ck::V3{p[3*i],p[3*i+1],p[3*i+2]}; };
            std::optional<ck::V3> previous=has[i] ? std::optional<ck::V3>(v3(prev)) : std::nullopt;
            ck::contact_law(v3(nn),v3(vv),v3(du),v3(old),previous,f+4*i,kn,cn,kt,cap,mu,tau,use_tau,spring_only,s+15*i,out+18*i);
        }
    }
    return py::make_tuple(scalars,vectors);
}

void scatter_pair_forces_py(const py::object& nodes_input,const py::object& offsets_input,
                           const py::object& vertices_input,const py::object& weights_input,
                           const py::object& forces_input,const py::object& histories_input,
                           MutableArray force,MutableArray history) {
    if(force.ndim()!=1 || force.size()%3 || history.ndim()!=1
       || history.size()!=force.size() || !force.writeable() || !history.writeable()) throw py::value_error("invalid force buffers");
    if(force.size()!=0 && (reinterpret_cast<std::uintptr_t>(force.data())%alignof(double)!=0
                          || reinterpret_cast<std::uintptr_t>(history.data())%alignof(double)!=0))
        throw py::value_error("force buffers must be aligned native float64 arrays");
    auto overlap=[](const py::array& a,const py::array& b) {
        auto pa=reinterpret_cast<uintptr_t>(a.data()),pb=reinterpret_cast<uintptr_t>(b.data());
        return a.nbytes()>0 && b.nbytes()>0 && pa<pb+b.nbytes() && pb<pa+a.nbytes();
    };
    if(overlap(force,history)) throw py::value_error("force buffers must not alias each other");
    for(const auto& input:{nodes_input,offsets_input,vertices_input})
        if(!IndexArray::check_(input))
            throw py::type_error("force indices must be C-contiguous native int64 arrays");
    // An aligned conversion can copy an unaligned input and hide its original
    // overlap. Check contiguous original ndarrays before any such conversion;
    // strided numeric inputs keep their established copying contract.
    for(const auto& input:{nodes_input,offsets_input,vertices_input,weights_input,forces_input,histories_input}) {
        if(!py::isinstance<py::array>(input)) continue;
        const auto original=py::reinterpret_borrow<py::array>(input);
        if((original.flags() & py::array::c_style) && (overlap(force,original) || overlap(history,original)))
            throw py::value_error("force buffers must not alias inputs");
    }
    const auto nodes=IndexArray::ensure(nodes_input),offsets=IndexArray::ensure(offsets_input),vertices=IndexArray::ensure(vertices_input);
    const auto weights=Arr::ensure(weights_input),forces=Arr::ensure(forces_input),histories=Arr::ensure(histories_input);
    if(!nodes || !offsets || !vertices || !weights || !forces || !histories)
        throw py::type_error("force inputs cannot be converted to native numeric arrays");
    if(nodes.ndim()!=1 || vertices.ndim()!=1) throw py::value_error("invalid force buffers");
    auto n=nodes.size(),nv=force.size()/3;
    if(offsets.ndim()!=1 || offsets.size()!=n+1 || weights.ndim()!=1 || weights.size()!=vertices.size()) throw py::value_error("invalid force CSR");
    for(const auto& a:{forces,histories}) if(a.ndim()!=2 || a.shape(0)!=n || a.shape(1)!=3) throw py::value_error("invalid pair force batch");
    auto off=offsets.data(),vs=vertices.data(),ns=nodes.data();
    if(off[0]!=0 || off[n]!=vertices.size()) throw py::value_error("invalid CSR endpoints");
    for(py::ssize_t i=0;i<n;++i) {
        if(ns[i]<0 || ns[i]>=nv || off[i]<0 || off[i+1]<off[i] || off[i+1]>vertices.size()) throw py::value_error("invalid node/offset");
    }
    for(py::ssize_t j=0;j<vertices.size();++j) if(vs[j]<0 || vs[j]>=nv) throw py::value_error("invalid master vertex");
    for(const py::array& input:std::vector<py::array>{nodes,offsets,vertices,weights,forces,histories})
        if(overlap(force,input) || overlap(history,input)) throw py::value_error("force buffers must not alias inputs");
    auto out=force.mutable_data(),hout=history.mutable_data();
    auto f=forces.data(),h=histories.data(),w=weights.data();
    py::gil_scoped_release release;
    ck::scatter_pair_forces(ns,off,vs,w,f,h,n,nv,out,hout);
}

py::object quad_closest_eval_batched_py(const Arr& Q, const Arr& N3, const Arr& X, const Arr& xi, const Arr& eta, int max_it) {
    const PatchRows patches(Q, "Q");
    size_t n = patches.size();
    const PointRows normals(N3, n, "N3");
    const PointRows points(X, n, "X");
    if (xi.ndim() != 1 || eta.ndim() != 1 || size_t(xi.shape(0)) != n || size_t(eta.shape(0)) != n)
        throw std::invalid_argument("xi, eta: expected shape (n,)");
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> W({nn, py::ssize_t(4)});
    py::array_t<double> gap{nn}, dip{nn}, dist2{nn};
    py::array_t<double> xieta({nn, py::ssize_t(2)});
    py::array_t<bool> inside{nn}, nonconv{nn};
    py::array_t<double> n_out({nn, py::ssize_t(3)});
    double* pW = W.mutable_data();
    double* pg = gap.mutable_data();
    double* pd = dip.mutable_data();
    double* pd2 = dist2.mutable_data();
    double* px = xieta.mutable_data();
    bool* pin = inside.mutable_data();
    bool* pnc = nonconv.mutable_data();
    double* pn = n_out.mutable_data();
    const double* pxi = xi.data();
    const double* peta = eta.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_QUAD)
        for (size_t i = 0; i < n; i++) {
            ck::LaneResult L = ck::quad_closest_lane(patches[i], normals[i], points[i], pxi[i], peta[i], max_it);
            for (int k = 0; k < 4; k++) pW[4 * i + k] = L.W[k];
            pg[i] = L.gap; pd[i] = L.dip; pd2[i] = L.dist2;
            px[2 * i] = L.xi; px[2 * i + 1] = L.eta;
            pin[i] = L.inside; pnc[i] = L.nonconv;
            for (int d = 0; d < 3; d++) pn[3 * i + d] = L.n_out[d];
        }
    }
    return py::make_tuple(W, gap, dip, dist2, xieta, inside, n_out, nonconv);
}

py::array_t<bool> convex_on_patches_py(const Arr& Q4, const Arr& X) {
    const PatchRows patches(Q4, "Q4");
    const PointRows points(X, patches.size(), "X");
    py::array_t<bool> out(py::ssize_t(patches.size()));
    bool* p = out.mutable_data();
    const size_t n = patches.size();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) p[i] = ck::convex_on_patch(patches[i], points[i]);
    }
    return out;
}

py::array_t<double> patch_lower_bound_py(const Arr& Q4, const Arr& X, int levels) {
    const PatchRows patches(Q4, "Q4");
    const PointRows points(X, patches.size(), "X");
    py::array_t<double> out(py::ssize_t(patches.size()));
    double* p = out.mutable_data();
    if (levels < 0 || levels > 20) throw std::invalid_argument("levels must be in [0, 20]");   // before the parallel region: a lane must not throw
    const size_t n = patches.size();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) p[i] = ck::patch_lower_bound(patches[i], points[i], levels);
    }
    return out;
}

py::object bernstein_min_py(const Arr& Q4, const Arr& X) {
    const PatchRows patches(Q4, "Q4");
    const PointRows points(X, patches.size(), "x");
    const py::ssize_t np_ = py::ssize_t(patches.size());
    py::array_t<double> lower{np_}, cmin{np_};
    double* pl = lower.mutable_data();
    double* pc = cmin.mutable_data();
    const size_t n = patches.size();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) ck::bernstein_min(patches[i], points[i], pl[i], pc[i]);
    }
    return py::make_tuple(lower, cmin);
}

py::object quad_closest_robust_py(const Arr& P, const Arr& x, int grid, int max_it, bool certify,
                                  const py::object& cert_max_boxes, const py::object& start, py::dict stats) {
    ck::CpStats st;
    ck::RobustResult r;
    try {
        r = ck::quad_closest_robust(to_p4(P, "P"), to_v3(x, "x"), st, grid, max_it, certify,
                                    opt_long(cert_max_boxes), opt_pair(start));
    } catch (...) {
        merge_stats(stats, st);
        throw;
    }
    merge_stats(stats, st);
    return py::make_tuple(r.xi, r.eta, r.d2, r.verified);
}

py::object bilinear_quad_eval_3d_py(const Arr& pts, const Arr& x, double xi0, double eta0, int max_it,
                                    const py::object& d2_hint, bool local_only, py::dict stats) {
    ck::CpStats st;
    ck::QuadEval q;
    try {
        q = ck::bilinear_quad_eval_3d(to_p4(pts, "pts3_ord"), to_v3(x, "x3"), xi0, eta0, st, max_it,
                                      opt_double(d2_hint), local_only);
    } catch (...) {
        merge_stats(stats, st);
        throw;
    }
    merge_stats(stats, st);
    return py::make_tuple(q.xi, q.eta, arr3(q.xq), arr3(q.n), q.converged, py::str(ck::outcome_name(q.outcome)));
}

py::object convex_exterior_repair_py(const Arr& P, const Arr& x, double xi_e, double eta_e, int max_it, py::dict stats) {
    ck::CpStats st;
    double xi, eta;
    bool ok;
    try {
        ck::convex_exterior_repair(to_p4(P, "P"), to_v3(x, "x"), xi_e, eta_e, st, xi, eta, ok, max_it);
    } catch (...) {
        merge_stats(stats, st);
        throw;
    }
    merge_stats(stats, st);
    return py::make_tuple(xi, eta, ok);
}

bool convex_on_patch_py(const Arr& P, const Arr& x) { return ck::convex_on_patch(to_p4(P, "P"), to_v3(x, "x")); }

py::object edge_param_py(const Arr& w) {
    if (w.ndim() != 1 || w.shape(0) != 4) throw std::invalid_argument("w_edge: expected shape (4,)");
    ck::V2 p = ck::edge_param(w.data());
    return py::make_tuple(p[0], p[1]);
}

py::object free_hessian_min_py(const Arr& P, const Arr& x, double xi, double eta, bool fix_xi, bool fix_eta) {
    ck::Hess h = ck::free_hessian_min(to_p4(P, "P"), to_v3(x, "x"), xi, eta, fix_xi, fix_eta);
    py::array_t<double> v(2);
    v.mutable_data()[0] = h.v[0];
    v.mutable_data()[1] = h.v[1];
    return py::make_tuple(h.lam, v, h.tr);
}

bool projected_kkt_py(const Arr& P, const Arr& x, double xi, double eta, double tol_rel) {
    return ck::projected_kkt(to_p4(P, "P"), to_v3(x, "x"), xi, eta, tol_rel);
}

py::object surface_point_py(const Arr& P, double xi, double eta) {
    ck::V3 xq, n;
    ck::surface_point(to_p4(P, "P"), xi, eta, xq, n);
    return py::make_tuple(arr3(xq), arr3(n));
}

py::object certify_global_py(const Arr& P, const Arr& x, double U, double xi_u, double eta_u, double rtol, double atol,
                             std::int64_t max_boxes, int max_levels, const py::object& boxes0) {
    std::vector<ck::Box> boxes;
    const std::vector<ck::Box>* bp = nullptr;
    if (!boxes0.is_none()) {
        Arr b = boxes0.cast<Arr>();
        if (b.ndim() != 2 || b.shape(1) != 4) throw std::invalid_argument("boxes0: expected shape (nb, 4)");
        const double* p = b.data();
        for (py::ssize_t i = 0; i < b.shape(0); i++) boxes.push_back({p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]});
        bp = &boxes;
    }
    ck::CertResult c = ck::certify_global(to_p4(P, "P"), to_v3(x, "x"), U, xi_u, eta_u, rtol, atol, max_boxes, max_levels, bp);
    return py::make_tuple(c.ok, c.U, c.xi, c.eta, c.n_boxes);
}

py::object closest_on_edges_py(const Arr& pts, const Arr& x) {
    std::vector<ck::V3> rows = to_rows(pts, "pts3_ord");
    ck::V3 q;
    std::vector<double> w;
    ck::closest_on_edges(rows, to_v3(x, "x3"), q, w);
    return py::make_tuple(arr3(q), arr_vec(w));
}

// (VALIDITY) the certificates, element by element
template <int NV>
void rows_of(const double* X, size_t i, double out[NV][3]) {
    const double* p = X + i * NV * 3;
    for (int a = 0; a < NV; a++) for (int d = 0; d < 3; d++) out[a][d] = p[3 * a + d];
}

// with_reserve : also the per-cell rounding reserve tau (hex_certificate)
py::object hex_validity_py(const Arr& X, const Arr& ref, int max_depth, double min_ratio, bool with_reserve=false) {
    if (!std::isfinite(min_ratio) || min_ratio < 0.0 || max_depth < 0 || max_depth > 8) throw std::invalid_argument("invalid certificate policy");
    if (X.ndim() != 3 || X.shape(1) != 8 || X.shape(2) != 3) throw std::invalid_argument("X: expected shape (n, 8, 3)");
    size_t n = size_t(X.shape(0));
    if (ref.ndim() != 1 || size_t(ref.shape(0)) != n) throw std::invalid_argument("ref: expected shape (n,)");
    py::array_t<std::int64_t> verdict{py::ssize_t(n)};
    py::array_t<double> mc{py::ssize_t(n)};
    std::int64_t* pv = verdict.mutable_data();
    double* pm = mc.mutable_data();
    py::array_t<double> tau{py::ssize_t(with_reserve ? n : 0)}, low{py::ssize_t(with_reserve ? n : 0)};
    double* pt = with_reserve ? tau.mutable_data() : nullptr;
    double* pb = with_reserve ? low.mutable_data() : nullptr;
    const double* pref = ref.data();
    const double* coordinates=X.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_VALIDITY)
        for (size_t i = 0; i < n; i++) {
            double Xe[8][3];
            rows_of<8>(coordinates, i, Xe);
            ck::hex_validity_one(Xe, pref[i], max_depth, pv[i], pm[i], min_ratio, pt ? pt+i : nullptr, pb ? pb+i : nullptr);
        }
    }
    if(with_reserve)return py::make_tuple(verdict, mc, tau, low);
    return py::make_tuple(verdict, mc);
}

// with_reserve : also the per-cell rounding reserve tau (wedge_certificate)
py::object wedge_validity_py(const Arr& X, const Arr& ref, int max_depth, double min_ratio, bool with_reserve=false) {
    if (!std::isfinite(min_ratio) || min_ratio < 0.0 || max_depth < 0 || max_depth > 8) throw std::invalid_argument("invalid certificate policy");
    if (X.ndim() != 3 || X.shape(1) != 6 || X.shape(2) != 3) throw std::invalid_argument("X: expected shape (n, 6, 3)");
    size_t n = size_t(X.shape(0));
    if (ref.ndim() != 1 || size_t(ref.shape(0)) != n) throw std::invalid_argument("ref: expected shape (n,)");
    py::array_t<std::int64_t> verdict{py::ssize_t(n)};
    py::array_t<double> me{py::ssize_t(n)};
    std::int64_t* pv = verdict.mutable_data();
    double* pm = me.mutable_data();
    py::array_t<double> tau{py::ssize_t(with_reserve ? n : 0)}, low{py::ssize_t(with_reserve ? n : 0)};
    double* pt = with_reserve ? tau.mutable_data() : nullptr;
    double* pb = with_reserve ? low.mutable_data() : nullptr;
    const double* pref = ref.data();
    const double* coordinates=X.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_VALIDITY)
        for (size_t i = 0; i < n; i++) {
            double Xe[6][3];
            rows_of<6>(coordinates, i, Xe);
            ck::wedge_validity_one(Xe, pref[i], max_depth, pv[i], pm[i], min_ratio, pt ? pt+i : nullptr, pb ? pb+i : nullptr);
        }
    }
    if(with_reserve)return py::make_tuple(verdict, me, tau, low);
    return py::make_tuple(verdict, me);
}

// with_reserve : also the rounding reserve tau (tet_certificate)
py::object tet_validity_py(const Arr& X, const Arr& ref, double min_ratio, bool with_reserve=false) {
    if (!std::isfinite(min_ratio) || min_ratio < 0.0) throw std::invalid_argument("invalid certificate policy");
    if (X.ndim() != 3 || X.shape(1) != 4 || X.shape(2) != 3) throw std::invalid_argument("X: expected shape (n, 4, 3)");
    size_t n = size_t(X.shape(0));
    if (ref.ndim() != 1 || size_t(ref.shape(0)) != n) throw std::invalid_argument("ref: expected shape (n,)");
    py::array_t<std::int64_t> verdict{py::ssize_t(n)};
    py::array_t<double> dd{py::ssize_t(n)};
    std::int64_t* pv = verdict.mutable_data();
    double* pm = dd.mutable_data();
    py::array_t<double> tau{py::ssize_t(with_reserve ? n : 0)};
    double* pt = with_reserve ? tau.mutable_data() : nullptr;
    const double* pref = ref.data();
    const double* coordinates=X.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_VALIDITY)
        for (size_t i = 0; i < n; i++) {
            double Xe[4][3];
            rows_of<4>(coordinates, i, Xe);
            ck::tet_validity_one(Xe, pref[i], pv[i], pm[i], min_ratio, pt ? pt+i : nullptr);
        }
    }
    if(with_reserve)return py::make_tuple(verdict, dd, tau, dd);
    return py::make_tuple(verdict, dd);
}

static void check_cell_tables(const Arr& ref,const Arr& scale,py::ssize_t n,py::ssize_t nv) {
    const int nc=nv==8 ? 27 : nv==6 ? 9 : 1;
    for (py::ssize_t i=0;i<n;++i) {
        if (!std::isfinite(scale.data()[i]) || scale.data()[i]==0.) throw std::invalid_argument("invalid reference scale");
        for (int p=0;p<nc;++p) {
            const double value=ref.data()[i*nc+p];
            const bool corner=nv==4 || (nv==6 ? p%3!=1 : (p/9!=1 && p/3%3!=1 && p%3!=1));
            if (!std::isfinite(value) || (corner && value<=0.)) throw std::invalid_argument("invalid reference coefficients");
        }
    }
}

// Own any converted reserve array until all released-GIL readers return.
// A missing reserve means zero; +infinity remains a valid conservative reserve.
Arr checked_reference_reserve(const py::object& input,py::ssize_t count) {
    Arr reserve;
    if(input.is_none()) return reserve;
    reserve=Arr::ensure(input);
    if(!reserve || reserve.ndim()!=1 || reserve.shape(0)!=count)
        throw std::invalid_argument("invalid whole-cell reference reserve");
    for(py::ssize_t i=0;i<count;++i)
        if(std::isnan(reserve.data()[i]) || reserve.data()[i]<0.)
            throw std::invalid_argument("invalid whole-cell reference reserve");
    return reserve;
}

py::object cell_validity_py(const Arr& X, const Arr& ref, const Arr& scale, int depth, double threshold,
                            bool witness=false,py::object reference_reserve=py::none()) {
    if (depth<0 || depth>8 || !std::isfinite(threshold) || threshold<0. || threshold>1.)
        throw std::invalid_argument("invalid whole-cell certificate policy");
    if (X.ndim()!=3 || X.shape(2)!=3 || (X.shape(1)!=8 && X.shape(1)!=6 && X.shape(1)!=4))
        throw std::invalid_argument("cell coordinates must have shape (n, 8|6|4, 3)");
    const auto n=X.shape(0), nv=X.shape(1);
    const int nc=nv==8 ? 27 : nv==6 ? 9 : 1;
    if (ref.ndim()!=2 || ref.shape(0)!=n || ref.shape(1)!=nc || scale.ndim()!=1 || scale.shape(0)!=n)
        throw std::invalid_argument("invalid whole-cell reference shape");
    Arr reserve=checked_reference_reserve(reference_reserve,n);
    const double* pr=reference_reserve.is_none() ? nullptr : reserve.data();
    check_cell_tables(ref,scale,n,nv);
    py::array_t<std::int64_t> verdict(n);
    py::array_t<double> minimum(n);
    py::array_t<double> points({witness ? n : py::ssize_t(0), py::ssize_t(3)});
    auto* pv=verdict.mutable_data(); auto* pm=minimum.mutable_data();
    const auto *x=X.data(), *r=ref.data(), *s=scale.data();
    auto* pp=points.mutable_data();
    {
        py::gil_scoped_release release;
        if (witness) {
            if (nv==8) ck::cell_witness_batch<8>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pp,pr);
            else if (nv==6) ck::cell_witness_batch<6>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pp,pr);
            else ck::cell_witness_batch<4>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pp,pr);
        }
        else if (nv==8) ck::cell_validity_batch<8>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pr);
        else if (nv==6) ck::cell_validity_batch<6>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pr);
        else ck::cell_validity_batch<4>(x,r,s,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,pv,pm,pr);
    }
    if (witness) return py::make_tuple(verdict,minimum,points);
    return py::make_tuple(verdict,minimum);
}

// Records are disjoint owned scratch from one immutable group generation.
// No conversion of mutable arrays is permitted; reject misalignment/aliasing
// before releasing the GIL or publishing any learned certificate.
py::object cell_validity_carried_py(const Arr& X,const Arr& ref,const Arr& scale,int depth,double threshold,
        py::object reference_reserve,const IndexArray& rows,MutableArray at,MutableArray radius,
        MutableArray record_threshold,MutableArray record_minimum,MutableArray cap) {
    if(depth<0 || depth>8 || !std::isfinite(threshold) || threshold<0. || threshold>1.)
        throw std::invalid_argument("invalid whole-cell certificate policy");
    if(X.ndim()!=3 || X.shape(1)!=8 || X.shape(2)!=3)
        throw std::invalid_argument("carried whole-cell coordinates must have shape (n,8,3)");
    const auto n=X.shape(0);
    if(ref.ndim()!=2 || ref.shape(0)!=n || ref.shape(1)!=27 || scale.ndim()!=1 || scale.shape(0)!=n)
        throw std::invalid_argument("invalid whole-cell reference shape");
    check_cell_tables(ref,scale,n,8);
    if(at.ndim()!=3 || at.shape(1)!=8 || at.shape(2)!=3 || radius.ndim()!=1 || record_threshold.ndim()!=1
       || record_minimum.ndim()!=1 || cap.ndim()!=1 || radius.shape(0)!=at.shape(0)
       || record_threshold.shape(0)!=at.shape(0) || record_minimum.shape(0)!=at.shape(0) || cap.shape(0)!=at.shape(0))
        throw std::invalid_argument("invalid whole-cell certificate records");
    if(rows.ndim()!=1 || rows.shape(0)!=n)throw std::invalid_argument("invalid whole-cell record rows");
    for(py::ssize_t i=0;i<n;++i)
        if(rows.data()[i]<0 || rows.data()[i]>=at.shape(0) || (i>0 && rows.data()[i]<=rows.data()[i-1]))
            throw std::invalid_argument("whole-cell record rows must be strictly increasing record indices");
    Arr reserve=checked_reference_reserve(reference_reserve,n);
    const double* pr=reference_reserve.is_none() ? nullptr : reserve.data();
    const std::array<py::array,5> outputs{at,radius,record_threshold,record_minimum,cap};
    const auto range=[](const py::array& a) {
        const auto begin=reinterpret_cast<std::uintptr_t>(a.data());
        const auto size=std::size_t(a.nbytes());
        if(size>std::numeric_limits<std::uintptr_t>::max()-begin)
            throw std::invalid_argument("invalid whole-cell buffer range");
        return std::make_pair(begin,begin+size);
    };
    const auto overlaps=[&](const py::array& a,const py::array& b) {
        const auto x=range(a),y=range(b);
        return a.nbytes()!=0 && b.nbytes()!=0 && x.first<y.second && y.first<x.second;
    };
    const std::array<py::array,5> inputs{X,ref,scale,rows,reserve};
    for(std::size_t i=0;i<outputs.size();++i) {
        if(!outputs[i].writeable() || (outputs[i].size()!=0 &&
           reinterpret_cast<std::uintptr_t>(outputs[i].data())%alignof(double)!=0))
            throw std::invalid_argument("whole-cell records require aligned writable float64 buffers");
        for(std::size_t j=0;j<i;++j)if(overlaps(outputs[i],outputs[j]))
            throw std::invalid_argument("whole-cell record buffers must not alias");
        for(const auto& input:inputs)if(input && overlaps(outputs[i],input))
            throw std::invalid_argument("whole-cell records must not alias inputs");
    }
    py::array_t<std::int64_t> verdict(n);py::array_t<double> minimum(n);
    const auto *x=X.data(),*r=ref.data(),*sc=scale.data();const auto* ids=rows.data();
    auto *v=verdict.mutable_data();auto* low=minimum.mutable_data();
    auto *a=at.mutable_data(),*rad=radius.mutable_data(),*th=record_threshold.mutable_data(),
         *mn=record_minimum.mutable_data(),*cp=cap.mutable_data();
    {
        py::gil_scoped_release release;
        ck::cell_validity_carried_batch(x,r,sc,n,depth,threshold,get_threads(),CK_OMP_MIN_VALIDITY,v,low,pr,
                                       ids,a,rad,th,mn,cp);
    }
    return py::make_tuple(verdict,minimum);
}

py::array_t<std::int64_t> triangle_face_validity_py(const Arr& P, double eps) {
    if (P.ndim() != 3 || P.shape(1) != 3 || P.shape(2) != 3) throw std::invalid_argument("P: expected shape (n, 3, 3)");
    size_t n = size_t(P.shape(0));
    py::array_t<std::int64_t> verdict{py::ssize_t(n)};
    std::int64_t* pv = verdict.mutable_data();
    const double* coordinates=P.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_VALIDITY)
        for (size_t i = 0; i < n; i++) {
            double Pe[3][3];
            rows_of<3>(coordinates, i, Pe);
            pv[i] = ck::triangle_face_validity_one(Pe, eps);
        }
    }
    return verdict;
}

py::array_t<std::int64_t> quad_face_validity_py(const Arr& P, double eps) {
    if (P.ndim() != 3 || P.shape(1) != 4 || P.shape(2) != 3) throw std::invalid_argument("P: expected shape (n, 4, 3)");
    size_t n = size_t(P.shape(0));
    py::array_t<std::int64_t> verdict{py::ssize_t(n)};
    std::int64_t* pv = verdict.mutable_data();
    const double* coordinates=P.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(get_threads()) if (std::int64_t(n) >= CK_OMP_MIN_VALIDITY)
        for (size_t i = 0; i < n; i++) {
            double Pe[4][3];
            rows_of<4>(coordinates, i, Pe);
            pv[i] = ck::quad_face_validity_one(Pe, eps);
        }
    }
    return verdict;
}

// (PAIRS) the per-pair helpers
std::optional<ck::V3> opt_v3(const py::object& o, const char* what) {
    if (o.is_none()) return std::nullopt;
    return to_v3(o.cast<Arr>(), what);
}

py::array_t<double> slip_transport_py(const Arr& s_prev, const py::object& n_prev, const Arr& n_cur) {
    return arr3(ck::slip_transport(to_v3(s_prev, "s_prev"), opt_v3(n_prev, "n_prev"), to_v3(n_cur, "n_cur")));
}

// the vertex ids: numpy's dtype kinds b, O, S, U are malformed (None); any
// other dtype converts to float and must hold exact integers in range
bool vertex_values(const py::object& verts, std::vector<double>& vf) {
    py::array va = py::array::ensure(verts);
    if (!va) return false;
    char kind = va.dtype().kind();
    if (kind == 'b' || kind == 'O' || kind == 'S' || kind == 'U') return false;
    Arr f = py::cast<Arr>(va);
    vf.assign(f.data(), f.data() + f.size());
    return true;
}

bool weight_values(const py::object& weights, std::vector<double>& w) {
    try {
        Arr a = py::cast<Arr>(weights);
        w.assign(a.data(), a.data() + a.size());
        return true;
    } catch (const py::error_already_set&) {
        return false;
    } catch (const py::cast_error&) {
        return false;
    }
}

const double* coords_ptr(const Arr& X, std::int64_t& n_nodes) {
    if (X.ndim() != 2 || X.shape(1) != 3) return nullptr;
    n_nodes = std::int64_t(X.shape(0));
    return X.data();
}

py::object pair_material_point_py(const py::object& weights, const py::object& verts, const Arr& cur_coords) {
    std::int64_t n;
    const double* X = coords_ptr(cur_coords, n);
    if (!X) return py::none();
    std::vector<double> w, vf;
    if (!weight_values(weights, w) || !vertex_values(verts, vf)) return py::none();
    ck::V3 x;
    if (!ck::pair_material_point(w, vf, X, n, x)) return py::none();
    return arr3(x);
}

py::tuple cell_layers_py(const py::object& face_pts, const py::object& cell_pts) {   // geometry.py cell_layers
    auto rows3 = [](const py::object& o, std::vector<ck::V3>& out) {
        auto a = Arr::ensure(o);
        if (!a || a.ndim() != 2 || a.shape(1) != 3) return false;
        out.resize(size_t(a.shape(0)));
        for (py::ssize_t i = 0; i < a.shape(0); ++i) out[size_t(i)] = {a.at(i, 0), a.at(i, 1), a.at(i, 2)};
        return true;
    };
    std::vector<ck::V3> face, cell;
    if (!rows3(face_pts, face) || !rows3(cell_pts, cell)) return py::make_tuple(NAN, NAN);
    const auto r = ck::cell_layers(face, cell);
    return py::make_tuple(r.first, r.second);
}

py::object candidate_geometry_py(const py::object& weights, const py::object& verts, const py::object& normal,
                                 const Arr& cur_coords, const std::vector<double>& extra_finite) {
    std::int64_t n;
    const double* X = coords_ptr(cur_coords, n);
    if (!X) return py::none();
    std::vector<double> w, vf;
    if (!weight_values(weights, w) || !vertex_values(verts, vf)) return py::none();
    ck::V3 x;
    if (!ck::pair_material_point(w, vf, X, n, x)) return py::none();
    std::vector<double> nv;
    if (!weight_values(normal, nv) || nv.size() != 3) return py::none();
    ck::V3 unit;
    if (!ck::candidate_normal({nv[0],nv[1],nv[2]},extra_finite,unit)) return py::none();
    return py::make_tuple(arr3(x),arr3(unit));
}

py::array_t<double> polygon_normal_newell_py(const Arr& pts) {
    if (pts.ndim() != 2 || pts.shape(1) != 3) throw std::invalid_argument("pts: expected shape (m, 3)");
    std::vector<ck::V3> rows(size_t(pts.shape(0)));
    const double* p = pts.data();
    for (py::ssize_t i = 0; i < pts.shape(0); i++) rows[size_t(i)] = {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
    return arr3(ck::polygon_normal_newell(rows));
}

// pair_force_map: {slave: f.copy(), vertex: (0.0 + (-w) f) accumulated}
py::dict pair_force_map_py(std::int64_t slave, const py::object& verts, const py::object& weights, const Arr& force_slave) {
    ck::V3 f = to_v3(force_slave, "force_slave");
    py::sequence vs = py::reinterpret_borrow<py::sequence>(verts);
    py::sequence ws = py::reinterpret_borrow<py::sequence>(weights);
    size_t n = std::min(py::len(vs), py::len(ws));  // zip stops at the shorter
    std::vector<std::int64_t> vertices; std::vector<double> values;
    vertices.reserve(n); values.reserve(n);
    for (size_t i=0;i<n;++i) {
        vertices.push_back(py::int_(vs[i]).cast<std::int64_t>());  // Python int(), not a numeric-array cast
        values.push_back(py::float_(ws[i]).cast<double>());
    }
    auto forces=ck::pair_force_map(slave,vertices,values,f);
    py::dict out;
    for (const auto& entry:forces) out[py::int_(entry.node)]=arr3(entry.force);
    return out;
}

// nodal_force_work: float(sum(np.dot(du_nodes[int(n)], f) for n, f in force_map.items()))
double nodal_work_py(const py::dict& force_map, const Arr& du_nodes) {
    if (du_nodes.ndim() != 2 || du_nodes.shape(1) != 3) throw std::invalid_argument("du_nodes: expected shape (n, 3)");
    std::int64_t n_nodes = std::int64_t(du_nodes.shape(0));
    const double* du = du_nodes.data();
    std::vector<ck::NodalForce> forces;
    forces.reserve(force_map.size());
    for (auto item:force_map) {
        std::int64_t n=item.first.cast<std::int64_t>();
        if (n<0) n+=n_nodes;  // NumPy negative indexing is boundary adaptation
        if (n<0 || n>=n_nodes) throw std::out_of_range("node index out of range");
        forces.push_back({n,to_v3(py::cast<Arr>(item.second),"force")});
    }
    return ck::nodal_work(forces,du);
}

py::array_t<double> cross3_py(const Arr& a, const Arr& b) { return arr3(ck::cross(to_v3(a, "a"), to_v3(b, "b"))); }
double norm3_py(const Arr& v) { return ck::norm3_fresh(to_v3(v, "v")); }

double det3_py(const Arr& A) {
    if (A.ndim() != 2 || A.shape(0) != 3 || A.shape(1) != 3) throw std::invalid_argument("A: expected shape (3, 3)");
    double M[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) M[i][j] = A.data()[3 * i + j];
    return ck::det3_numpy(M);
}

}  // namespace

// ---------------------------------------------------------------------------
// THE HYBRID SELECTOR OF EVERY SEARCHED NODE IN ONE CALL.
// The per-node sequence of imppy/contact/search.forward_select_hybrid, decision by decision, with the exact
// helper (ck::face_closest_eval, the mirror of the Python one) on the candidates the sequence needs, in
// the sequence's order, the tracked face restarted from its parametric point, every other candidate from
// the centre with the running-best distance hint -- exactly the scalar loop's arguments. The counters
// of the closest-point statistics are accumulated over the call and merged once: sums and maxima only, so
// one merge equals the per-call merges of the Python line. Node k's candidates are
// cands[node_off[k]:node_off[k+1]]; candidate c uses pts_flat[cand_off[c]:cand_off[c+1]]. lane_d2 is NaN
// where the prepass had no admissible value (Python's None); me_cand is None in the fallback phase (no far
// skip, hyst 0, hyst_face -1) and the per-candidate max edge in the tracked phase, whose far threshold is
// (4 me + 1e-12) ** 2 through libm pow, as CPython's float ** 2 (arithmetic_self_test pins that fact).
// ---------------------------------------------------------------------------
// Admit original topology values before any signed conversion. These are
// packed row/face identities, never interpolated numeric fields.
ArrL hybrid_indices(py::handle field,const char* name) {
    auto raw=py::array::ensure(field);
    if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u'))
        throw py::value_error(std::string(name)+": expected a one-dimensional integer array");
    if(raw.dtype().kind()=='u') {
        auto values=py::array_t<uint64_t,py::array::c_style|py::array::forcecast|READONLY_ARRAY_ALIGNMENT>::ensure(raw);
        if(!values) throw py::value_error("cannot convert unsigned hybrid indices");
        for(py::ssize_t i=0;i<values.size();++i)
            if(values.data()[i]>uint64_t(std::numeric_limits<std::int64_t>::max()))
                throw py::value_error(std::string(name)+": index exceeds signed long");
    }
    return py::cast<ArrL>(raw);
}

py::object select_hybrid_batched_py(const Arr& pts_flat, const py::object& cand_offsets, const Arr& normals, const py::object& node_offsets,
                                    const py::object& candidate_ids, const Arr& lane_d2, const Arr& lane_delta, const py::object& me_cand,
                                    const py::object& history_faces, double hyst, const Arr& X, const Arr& xi_eta0,
                                    const py::array_t<bool,py::array::c_style|py::array::forcecast>& has_xieta0, py::dict stats, const py::object& enabled,
                                    const py::object& lane_lower, const py::object& evidence) {
    const auto cand_off=hybrid_indices(cand_offsets,"cand_off");
    const auto node_off=hybrid_indices(node_offsets,"node_off");
    const auto cands=hybrid_indices(candidate_ids,"cands");
    const auto hyst_face=hybrid_indices(history_faces,"hyst_face");
    if(lane_d2.ndim()!=1 || lane_delta.ndim()!=1 || has_xieta0.ndim()!=1)
        throw std::invalid_argument("hybrid lane distances, bounds and history flags must be one dimensional");
    if (pts_flat.ndim() != 2 || pts_flat.shape(1) != 3) throw std::invalid_argument("pts_flat: expected (M, 3)");
    if (normals.ndim() != 2 || normals.shape(1) != 3) throw std::invalid_argument("normals: expected (n_cand, 3)");
    if (X.ndim() != 2 || X.shape(1) != 3) throw std::invalid_argument("X: expected (n_nodes, 3)");
    if (xi_eta0.ndim() != 2 || xi_eta0.shape(1) != 2) throw std::invalid_argument("xi_eta0: expected (n_nodes, 2)");
    const size_t n_cand = size_t(normals.shape(0)), n_nodes = size_t(X.shape(0)), M = size_t(pts_flat.shape(0));
    if(size_t(xi_eta0.shape(0))!=n_nodes) throw std::invalid_argument("xi_eta0: expected one row per node");
    if (size_t(cand_off.shape(0)) != n_cand + 1 || size_t(node_off.shape(0)) != n_nodes + 1) throw std::invalid_argument("offsets: expected n_cand + 1 and n_nodes + 1");
    if (size_t(cands.shape(0)) != n_cand || size_t(lane_d2.shape(0)) != n_cand || size_t(lane_delta.shape(0)) != n_cand) throw std::invalid_argument("cands / lane_d2 / lane_delta: expected n_cand");
    if (size_t(hyst_face.shape(0)) != n_nodes || size_t(has_xieta0.shape(0)) != n_nodes) throw std::invalid_argument("hyst_face / has_xieta0: expected n_nodes");
    const bool tracked = !me_cand.is_none();
    Arr me = tracked ? me_cand.cast<Arr>() : Arr(py::ssize_t(0));
    if (tracked && (me.ndim()!=1 || size_t(me.shape(0)) != n_cand)) throw std::invalid_argument("me_cand: expected n_cand");
    const double *pp = pts_flat.data(), *pn = normals.data(), *pd2 = lane_d2.data(), *pdl = lane_delta.data(), *pX = X.data(), *pxe = xi_eta0.data();
    const double* pme = tracked ? me.data() : nullptr;
    const std::int64_t *pco = cand_off.data(), *pno = node_off.data(), *pc = cands.data(), *phf = hyst_face.data();
    const bool* phx = has_xieta0.data();
    py::array_t<bool,py::array::c_style|py::array::forcecast> flags;
    const bool* mask=nullptr;
    if(!enabled.is_none()) {
        flags=py::array_t<bool,py::array::c_style|py::array::forcecast>::ensure(enabled);
        if(!flags || flags.ndim()!=1 || size_t(flags.size())!=n_cand)
            throw std::invalid_argument("enabled: expected one flag per candidate");
        mask=flags.data();
    }
    Arr lower_arr; const double* plower=nullptr;                       // optional per-candidate lower bounds
    if(!lane_lower.is_none()) {
        lower_arr=lane_lower.cast<Arr>();
        if(lower_arr.ndim()!=1 || size_t(lower_arr.shape(0))!=n_cand) throw std::invalid_argument("lane_lower: expected one bound per candidate");
        plower=lower_arr.data();
    }
    for (size_t c = 0; c < n_cand; c++) if (pco[c] < 0 || pco[c + 1] < pco[c] || size_t(pco[c + 1]) > M) throw std::invalid_argument("cand_off: out of range");
    for (size_t k = 0; k < n_nodes; k++) if (pno[k] < 0 || pno[k + 1] < pno[k] || size_t(pno[k + 1]) > n_cand) throw std::invalid_argument("node_off: out of range");
    const py::ssize_t nn = py::ssize_t(n_nodes);
    py::array_t<std::int64_t> best_pos{nn}, w_off{nn + 1}; py::array_t<double> best_d2{nn}, n_use({nn, py::ssize_t(3)}), gap{nn}, dip{nn}, xieta({nn, py::ssize_t(2)});
    py::array_t<bool> has_xieta{nn}, has_res{nn}; py::array_t<std::int64_t> st_out({nn, py::ssize_t(5)});
    std::int64_t *pbp = best_pos.mutable_data(), *pwo = w_off.mutable_data(), *pst = st_out.mutable_data();
    double *pbd = best_d2.mutable_data(), *pnu = n_use.mutable_data(), *pg = gap.mutable_data(), *pdp = dip.mutable_data(), *pxo = xieta.mutable_data();
    bool *phxo = has_xieta.mutable_data(), *phr = has_res.mutable_data();
    std::vector<double> w_all;
    ck::CpStats st;
    const ck::HybridCandidates candidates{pp,pn,pd2,pdl,pme,pco,pno,pc,mask,plower};
    const ck::HybridQueries queries{pX,pxe,phf,phx,n_nodes};
    ck::HybridOutput output{pbp,pwo,pst,pbd,pnu,pg,pdp,pxo,phxo,phr};
    py::array evidence_arr;     // (forward witness) (n_nodes, 2) hyst_kept / far_nearer, written IN PLACE: never a
                                // converted copy (otherwise the writes would be lost)
    if(!evidence.is_none()) {
        // check_: an int64 C-contiguous ndarray as it is (equivalent dtype, no conversion)
        if(!py::array_t<std::int64_t,py::array::c_style>::check_(evidence))
            throw std::invalid_argument("evidence: expected a writable C-contiguous int64 (n_nodes, 2)");
        evidence_arr=py::reinterpret_borrow<py::array>(evidence);
        if(evidence_arr.ndim()!=2 ||
           size_t(evidence_arr.shape(0))!=n_nodes || evidence_arr.shape(1)!=2 ||
           !(evidence_arr.flags() & py::array::c_style) || !evidence_arr.writeable())
            throw std::invalid_argument("evidence: expected a writable C-contiguous int64 (n_nodes, 2)");
        if(evidence_arr.size()!=0 && reinterpret_cast<std::uintptr_t>(evidence_arr.data())%alignof(std::int64_t)!=0)
            throw std::invalid_argument("evidence: expected aligned native integer output");
        output.evidence=static_cast<std::int64_t*>(evidence_arr.mutable_data());
    }
    try {
        py::gil_scoped_release release;
        ck::select_hybrid(candidates,queries,tracked,hyst,output,w_all,st);
    } catch (...) {
        merge_stats(stats, st);
        throw;
    }
    merge_stats(stats, st);
    return py::make_tuple(best_pos, best_d2, arr_vec(w_all), w_off, n_use, gap, dip, xieta, has_xieta, has_res, st_out);
}

PYBIND11_MODULE(_contact_cpp, m) {
    py::register_exception<contact_spatial::NonfiniteQuery>(m, "NonfiniteQuery", PyExc_FloatingPointError);
    // (shared-feature classification) Registered HERE, on the module imppy.contact.kernels._CPP_MODULE names, because
    // imppy/contact/features.py aliases this very class: the two paths must raise one type.
    // ValueError is the base, so every existing `except ValueError` keeps catching it.
    const auto feature_refused=py::register_exception<ck::ContactFeatureRefused>(m, "ContactFeatureRefused", PyExc_ValueError);
    py::register_exception<ck::ContactFeatureGeometryUnresolved>(m, "ContactFeatureGeometryUnresolved", feature_refused.ptr());
    if(const char* audit=std::getenv("IMPY_CONTACT_FACE_RECHECK")) ck::certificate_audit_flag().store(audit[0]=='1');
    m.def("set_certificate_audit",[](bool on) { ck::certificate_audit_flag().store(on); },
          "re-verify every reused owner-cell verdict and refuse a disagreement (tests and witnesses)");
    m.def("certificate_audit",[]() { return ck::certificate_audit_flag().load(); });
    contact_bridge::bind_ordering(m);
    contact_bridge::bind_state(m);
    contact_bridge::bind_selection(m);
    contact_bridge::bind_protocol(m);
    contact_bridge::bind_contact_search(m);
    contact_bridge::bind_distributed_contact(m);
    contact_bridge::bind_contact_lifecycle(m);
    py::class_<contact_spatial::AABBIndex>(m, "AABBIndex")
        .def(py::init([](Arr lower, Arr upper) {
            if (lower.ndim() != 2 || upper.ndim() != 2 || lower.shape(1) != 3
                || upper.shape(1) != 3 || lower.shape(0) != upper.shape(0))
                throw py::value_error("AABB bounds must have equal (n,3) shapes");
            return contact_spatial::AABBIndex(lower.data(), upper.data(), lower.shape(0));
        }))
        .def("query", [](const contact_spatial::AABBIndex &index, Arr points) {
            if (points.ndim() != 2 || points.shape(1) != 3)
                throw py::value_error("contact queries must have shape (n,3)");
            auto p = points.unchecked<2>();
            std::vector<std::int64_t> offsets{0}, rows;
            contact_spatial::AABBIndex::QueryScratch scratch;
            for (std::int64_t k = 0; k < points.shape(0); ++k) {
                const auto& found = index.query({p(k,0), p(k,1), p(k,2)},scratch);
                rows.insert(rows.end(), found.begin(), found.end());
                offsets.push_back(static_cast<std::int64_t>(rows.size()));
            }
            ArrL off(offsets.size()), ids(rows.size());
            std::copy(offsets.begin(), offsets.end(), off.mutable_data());
            std::copy(rows.begin(), rows.end(), ids.mutable_data());
            return py::make_tuple(off, ids);
        });
    m.doc() = "C++ mirror of the contact closest-point family (see imppy/contact/kernels.py)";
    m.attr("SOURCE_SHA256") = CONTACT_CPP_SOURCE_SHA256;
    m.attr("COMPILER") = __VERSION__;
    // the constants transcribed across the boundary, for
    // the load-time comparison against the Python modules
    m.attr("CP_FP_ALLOWANCE") = ck::CP_FP_ALLOWANCE;
    m.attr("GN_SINGULAR_REL") = ck::GN_SINGULAR_REL;
    m.attr("GUARD_EPS") = ck::GUARD_EPS;
    m.attr("CP_CERT_RTOL") = ck::CP_CERT_RTOL;
    m.attr("CP_CERT_FLOOR_REL") = ck::CP_CERT_FLOOR_REL;
    m.attr("CP_CERT_MAX_BOXES") = ck::CP_CERT_MAX_BOXES;
    m.attr("GN_MAX_IT_EXT") = ck::GN_MAX_IT_EXT;
    m.attr("EPS_J") = ck::EPS_J;
    m.attr("CP_BERN_T") = py::make_tuple(py::make_tuple(1.0, -1.0, 1.0), py::make_tuple(1.0, 0.0, -1.0), py::make_tuple(1.0, 1.0, 1.0));
    {
        py::list cp;
        for (int k = 0; k < 4; k++) cp.append(py::make_tuple(ck::CP_CORNER_PARAM[k][0], ck::CP_CORNER_PARAM[k][1]));
        m.attr("CP_CORNER_PARAM") = cp;
    }
    m.def("np_clip", &pyfloat::npclip, py::arg("x"), py::arg("lo"), py::arg("hi"));
    m.def("np_maximum", &pyfloat::npmax, py::arg("a"), py::arg("b"));
    m.def("np_minimum", &pyfloat::npmin, py::arg("a"), py::arg("b"));
    m.def("red3", &ck::red3, py::arg("a"), py::arg("b"), py::arg("c"));
    m.def("face_closest_eval", &face_closest_eval_py, py::arg("pts"), py::arg("normal"), py::arg("x"),
          py::arg("xi_eta0"), py::arg("d2_hint"), py::arg("local_only"), py::arg("stats"));
    m.def("unordered_face_eval", &unordered_face_eval_py, py::arg("face_verts"), py::arg("face_pts3"), py::arg("face_normal"), py::arg("x_point3"), py::arg("xi_eta0"), py::arg("d2_hint"), py::arg("local_only"), py::arg("stats"));
    m.def("geometry_fd_rows", &geometry_fd_rows_py, py::arg("slave"), py::arg("pts"), py::arg("nref"), py::arg("fn"), py::arg("ftref"), py::arg("accepted"), py::arg("cbrt_eps"), py::arg("stats"), py::arg("fdstats"));
    m.def("face_group_geometry", &face_group_geometry_py, py::arg("P"));
    m.def("forward_owner_geometry", &forward_owner_geometry_py, py::arg("coordinates"), py::arg("face_offsets"), py::arg("face_vertices"), py::arg("owner_offsets"), py::arg("owner_vertices"), py::arg("activity"), py::arg("face_activity"), py::arg("threshold"), py::arg("bounds"), py::arg("dip_factor"), py::arg("h_contact"));
    m.def("forward_owner_precompute", &forward_owner_precompute_py, py::arg("coordinates"), py::arg("offsets"),
          py::arg("vertices"), py::arg("owner_offsets"), py::arg("owner_vertices"), py::arg("activity"),
          py::arg("face_activity"), py::arg("threshold"), py::arg("bounds"), py::arg("dip_factor"), py::arg("h_contact"),
          py::arg("face_elements"), py::arg("first_face"), py::arg("reference"), py::arg("quad_epsilon"),
          py::arg("topology")=py::none());
    m.def("owner_groups", &owner_groups_py, py::arg("indices"), py::arg("counts"));
    m.def("screen_forward_candidates", &screen_forward_candidates_py, py::arg("nodes"), py::arg("coordinates"), py::arg("centers"), py::arg("normals"), py::arg("thresholds"), py::arg("active"), py::arg("offsets"), py::arg("faces"));
    m.def("exact_reverse_quads", &exact_reverse_quads_py, py::arg("patches"), py::arg("normals"), py::arg("points"), py::arg("quad_rows"), py::arg("normal_rows"), py::arg("point_rows"), py::arg("stats"));
    m.def("contact_law_batch", &contact_law_batch_py, py::arg("normal"), py::arg("velocity"), py::arg("displacement"), py::arg("slip0"), py::arg("normal0"), py::arg("has_normal0"), py::arg("fields"), py::arg("kn"), py::arg("cn"), py::arg("kt"), py::arg("sigma_cap"), py::arg("mu"), py::arg("tau_max"), py::arg("use_tau"), py::arg("spring_only"));
    m.def("pack_candidate_reply", &pack_candidate_reply_py, py::arg("candidate_rows").noconvert(),
          py::arg("history_rows").noconvert(), py::arg("face_numbers").noconvert());
    m.def("remap_candidates", &remap_candidates_py, py::arg("offsets").noconvert(),
          py::arg("candidates").noconvert(), py::arg("face_numbers").noconvert());
    m.def("centroid_candidates", &centroid_candidates_py,py::arg("points"),py::arg("centroids"),
          py::arg("normals"),py::arg("face_order").noconvert(),py::arg("count"));
    m.def("reverse_quad_eval", &reverse_quad_eval_py,py::arg("candidates").noconvert(),
          py::arg("quad_local").noconvert(),py::arg("patches"),py::arg("normals"),py::arg("points"));
    m.def("scatter_pair_forces", &scatter_pair_forces_py,py::arg("nodes").noconvert(),py::arg("offsets").noconvert(),
          py::arg("vertices").noconvert(),py::arg("weights"),py::arg("forces"),py::arg("histories"),
          py::arg("force").noconvert(),py::arg("history").noconvert());
    m.def("select_hybrid_batched", &select_hybrid_batched_py, py::arg("pts_flat"), py::arg("cand_off"), py::arg("normals"),
          py::arg("node_off"), py::arg("cands"), py::arg("lane_d2"), py::arg("lane_delta"), py::arg("me_cand"), py::arg("hyst_face"),
          py::arg("hyst"), py::arg("X"), py::arg("xi_eta0"), py::arg("has_xieta0"), py::arg("stats"),
          py::arg("enabled")=py::none(), py::arg("lane_lower")=py::none(), py::arg("evidence")=py::none());
    m.def("quad_closest_eval_batched", &quad_closest_eval_batched_py, py::arg("Q"), py::arg("N3"), py::arg("X"),
          py::arg("xi"), py::arg("eta"), py::arg("max_it") = 10);
    m.def("convex_on_patches", &convex_on_patches_py, py::arg("Q4"), py::arg("X"));
    m.def("patch_lower_bound", &patch_lower_bound_py, py::arg("Q4"), py::arg("X"), py::arg("levels") = 2);
    m.def("biquadratic_bernstein_min", &bernstein_min_py, py::arg("Q4"), py::arg("x"));
    m.def("quad_closest_robust", &quad_closest_robust_py, py::arg("P"), py::arg("x"), py::arg("grid") = 17,
          py::arg("max_it") = 80, py::arg("certify") = true, py::arg("cert_max_boxes") = py::none(),
          py::arg("start") = py::none(), py::arg("stats"));
    m.def("bilinear_quad_eval_3d", &bilinear_quad_eval_3d_py, py::arg("pts3_ord"), py::arg("x3"), py::arg("xi0") = 0.0,
          py::arg("eta0") = 0.0, py::arg("max_it") = 10, py::arg("d2_hint") = py::none(), py::arg("local_only") = false,
          py::arg("stats"));
    m.def("convex_exterior_repair", &convex_exterior_repair_py, py::arg("P"), py::arg("x"), py::arg("xi_e"),
          py::arg("eta_e"), py::arg("max_it") = 80, py::arg("stats"));
    m.def("convex_on_patch", &convex_on_patch_py, py::arg("P"), py::arg("x"));
    m.def("edge_param", &edge_param_py, py::arg("w_edge"));
    m.def("free_hessian_min", &free_hessian_min_py, py::arg("P"), py::arg("x"), py::arg("xi"), py::arg("eta"),
          py::arg("fix_xi") = false, py::arg("fix_eta") = false);
    m.def("projected_kkt", &projected_kkt_py, py::arg("P"), py::arg("x"), py::arg("xi"), py::arg("eta"),
          py::arg("tol_rel") = 1e-6);
    m.def("surface_point", &surface_point_py, py::arg("P"), py::arg("xi"), py::arg("eta"));
    m.def("certify_global", &certify_global_py, py::arg("P"), py::arg("x"), py::arg("U"), py::arg("xi_u"),
          py::arg("eta_u"), py::arg("rtol") = ck::CP_CERT_RTOL, py::arg("atol") = 0.0,
          py::arg("max_boxes") = std::int64_t(ck::CP_CERT_MAX_BOXES), py::arg("max_levels") = 40, py::arg("boxes0") = py::none());
    m.def("closest_on_edges_3d", &closest_on_edges_py, py::arg("pts3_ord"), py::arg("x3"));
    m.def("set_threads", &set_threads, py::arg("n"), "OpenMP threads over the lanes of the batched entries (bits independent of it)");
    m.def("get_threads", &get_threads);
    m.attr("OPENMP") = 1;
    m.def("hex_validity", [](const Arr& X, const Arr& ref, int d, double r) { return hex_validity_py(X, ref, d, r); },
          py::arg("X"), py::arg("ref"), py::arg("max_depth") = 3, py::arg("min_ratio") = ck::EPS_J);
    m.def("wedge_validity", [](const Arr& X, const Arr& ref, int d, double r) { return wedge_validity_py(X, ref, d, r); },
          py::arg("X"), py::arg("ref"), py::arg("max_depth") = 3, py::arg("min_ratio") = ck::EPS_J);
    m.def("tet_validity", [](const Arr& X, const Arr& ref, double r) { return tet_validity_py(X, ref, r); },
          py::arg("X"), py::arg("ref"), py::arg("min_ratio") = ck::EPS_J);
    // (verdict, minimum, tau, bmin): the certificates with their rounding reserve and their smallest top-level
    // coefficient (imppy/fem/validity.py *_certificate; a tet's bmin is its d)
    m.def("hex_certificate", [](const Arr& X, const Arr& ref, int d, double r) { return hex_validity_py(X, ref, d, r, true); },
          py::arg("X"), py::arg("ref"), py::arg("max_depth") = 3, py::arg("min_ratio") = ck::EPS_J);
    m.def("wedge_certificate", [](const Arr& X, const Arr& ref, int d, double r) { return wedge_validity_py(X, ref, d, r, true); },
          py::arg("X"), py::arg("ref"), py::arg("max_depth") = 3, py::arg("min_ratio") = ck::EPS_J);
    m.def("tet_certificate", [](const Arr& X, const Arr& ref, double r) { return tet_validity_py(X, ref, r, true); },
          py::arg("X"), py::arg("ref"), py::arg("min_ratio") = ck::EPS_J);
    m.def("cell_validity", [](const Arr& x,const Arr& r,const Arr& s,int d,double t,py::object e) { return cell_validity_py(x,r,s,d,t,false,e); }, py::arg("X"), py::arg("reference_coefficients"), py::arg("scale"), py::arg("max_depth")=6, py::arg("min_ratio")=1e-8,py::arg("reference_reserve")=py::none());
    m.def("cell_validity_carried",&cell_validity_carried_py,
          py::arg("X"),py::arg("reference_coefficients"),py::arg("scale"),py::arg("max_depth"),
          py::arg("min_ratio"),py::arg("reference_reserve"),py::arg("rows").noconvert(),
          py::arg("at").noconvert(),py::arg("radius").noconvert(),py::arg("record_threshold").noconvert(),
          py::arg("record_minimum").noconvert(),py::arg("cap").noconvert());
    m.def("cell_witness", [](const Arr& x,const Arr& r,const Arr& s,int d,double t,py::object e) { return cell_validity_py(x,r,s,d,t,true,e); }, py::arg("X"), py::arg("reference_coefficients"), py::arg("scale"), py::arg("max_depth")=6, py::arg("min_ratio")=1e-8,py::arg("reference_reserve")=py::none());
    m.def("quad_face_validity", &quad_face_validity_py, py::arg("P"), py::arg("degeneracy_eps"));
    m.def("triangle_face_validity", &triangle_face_validity_py, py::arg("P"), py::arg("degeneracy_eps"));
    m.def("det3", &det3_py, py::arg("A"));
    m.def("slip_transport", &slip_transport_py, py::arg("s_prev"), py::arg("n_prev"), py::arg("n_cur"));
    m.def("pair_material_point", &pair_material_point_py, py::arg("weights"), py::arg("verts"), py::arg("cur_coords"));
    m.def("cell_layers", &cell_layers_py, py::arg("face_pts"), py::arg("cell_pts"));
    m.def("candidate_geometry", &candidate_geometry_py, py::arg("weights"), py::arg("verts"), py::arg("normal"),
          py::arg("cur_coords"), py::arg("extra_finite"));
    m.def("polygon_normal_newell", &polygon_normal_newell_py, py::arg("pts"));
    m.def("pair_force_map", &pair_force_map_py, py::arg("slave"), py::arg("verts"), py::arg("weights"), py::arg("force_slave"));
    m.def("nodal_work", &nodal_work_py, py::arg("force_map"), py::arg("du_nodes"));
    m.def("cross3", &cross3_py, py::arg("a"), py::arg("b"));
    m.def("norm3", &norm3_py, py::arg("v"));
    m.attr("PARTITION_TOL") = ck::PARTITION_TOL;
    m.def("py_hypot", &pyfloat::hypot2, py::arg("a"), py::arg("b"));
    m.def("py_sq", &pyfloat::sq, py::arg("x"));
    m.def("dot3_fresh", [](const Arr& a, const Arr& b) { return ck::dot3_fresh(to_v3(a, "a"), to_v3(b, "b")); });
    m.def("dot3_off8", [](const Arr& a, const Arr& b) { return ck::dot3_off8(to_v3(a, "a"), to_v3(b, "b")); });
}
