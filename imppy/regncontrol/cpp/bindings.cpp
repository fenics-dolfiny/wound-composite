// Array-only rank-local kernels. Validate before releasing the GIL; never
// forcecast mutable buffers (writes into an implicit copy would be lost).
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <exception>
#include <atomic>
#include <memory>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#include <omp.h>
#include <unistd.h>
#include "bounds.hpp"
#include "distortion.hpp"
#include "dynamics.hpp"
#include "coarse_qp.hpp"
#include "coarse_prepare.hpp"
#include "sparse_coarse_protocol.hpp"
#include "exact_cell.hpp"
#include "exact_witness.hpp"
#include "viscous_hourglass.hpp"

static std::uint64_t native_page_size() {
    const auto size=sysconf(_SC_PAGESIZE);return size>0 ? size : 0;
}

namespace mk::exact_cell_binding {
namespace py = pybind11;
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;

inline void align_input(Input& input) {
    if (reinterpret_cast<std::uintptr_t>(input.data()) % alignof(double) == 0) return;
    std::vector<py::ssize_t> dimensions(input.shape(), input.shape() + input.ndim());
    Input copy(dimensions);
    std::memcpy(copy.mutable_data(), input.data(), input.nbytes());
    input = std::move(copy);
}

inline int depth(const py::object& value, const char* message) {
    if (!PyLong_CheckExact(value.ptr())) throw py::value_error(message);
    int overflow = 0;
    const std::int64_t result = PyLong_AsLongAndOverflow(value.ptr(), &overflow);
    if (overflow || PyErr_Occurred()) {
        PyErr_Clear();
        throw py::value_error(message);
    }
    if (result < 0 || result > 8) throw py::value_error(message);
    return static_cast<int>(result);
}

inline bool positive(Input coordinates, Input reference_coefficients, double scale,
                     const py::object& max_depth, double min_ratio,
                     const py::object& reference_reserve) {
    const int limit = depth(max_depth, "invalid whole-cell certificate depth");
    const double reserve = reference_reserve.is_none() ? 0. : py::cast<double>(reference_reserve);
    if (!exact_cell::valid_policy(scale, min_ratio, reserve)) return false;
    if (coordinates.ndim() != 2 || coordinates.shape(1) != 3
            || reference_coefficients.ndim() != 1)
        throw py::value_error("invalid whole-cell exact completion shape");
    const auto count = coordinates.shape(0);
    const auto width = count == 8 ? 27 : count == 6 ? 9 : count == 4 ? 1 : 0;
    if (!width || reference_coefficients.size() != width)
        throw py::value_error("invalid whole-cell exact completion shape");
    align_input(coordinates);
    align_input(reference_coefficients);
    py::gil_scoped_release release;
    return exact_cell::cell_positive(coordinates.data(), static_cast<std::size_t>(count),
                                    reference_coefficients.data(), scale, min_ratio, limit, reserve);
}

inline py::object negative(Input reference, Input start, Input current,
                           Input reference_coefficients, double scale,
                           const py::object& max_depth, double min_ratio,
                           const py::object& reference_reserve) {
    const int limit = depth(max_depth, "invalid whole-cell witness depth");
    const double reserve = reference_reserve.is_none() ? 0. : py::cast<double>(reference_reserve);
    if (!exact_cell::valid_policy(scale, min_ratio, reserve)) return py::none();
    if (current.ndim() != 2)
        throw py::value_error("invalid whole-cell witness geometry shape");
    if (current.shape(0) != 8) return py::none();
    if (current.shape(1) != 3 || reference.ndim() != 2 || start.ndim() != 2
            || reference.shape(0) != 8 || reference.shape(1) != 3
            || start.shape(0) != 8 || start.shape(1) != 3
            || reference_coefficients.ndim() != 1 || reference_coefficients.size() != 27)
        throw py::value_error("invalid whole-cell witness geometry shape");
    align_input(reference);
    align_input(start);
    align_input(current);
    align_input(reference_coefficients);
    std::optional<std::array<double, 3>> result;
    {
        py::gil_scoped_release release;
        result = exact_cell::negative_hex_point(reference.data(), start.data(), current.data(),
                     reference_coefficients.data(), scale, min_ratio, limit, reserve);
    }
    if (!result) return py::none();
    return py::make_tuple((*result)[0], (*result)[1], (*result)[2]);
}

inline void bind(py::module_& module) {
    module.def("exact_cell_positive", &positive,
               py::arg("coordinates"), py::arg("reference_coefficients"), py::arg("scale"),
               py::kw_only(), py::arg("max_depth"), py::arg("min_ratio"),
               py::arg("reference_reserve") = py::none());
    module.def("exact_negative_hex_point", &negative,
               py::arg("reference"), py::arg("start"), py::arg("current"),
               py::arg("reference_coefficients"), py::arg("scale"), py::kw_only(),
               py::arg("max_depth"), py::arg("min_ratio"),
               py::arg("reference_reserve") = py::none());
}
} // namespace mk::exact_cell_binding

namespace py = pybind11;
using A = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using IndexArray = py::array_t<int64_t, py::array::c_style>;
using Mutable = py::array_t<double, py::array::c_style>;
using Mask = py::array_t<bool, py::array::c_style>;
static int g_threads=1;

template<class T,int Flags> static void aligned(py::array_t<T,Flags>& a) {
    if(reinterpret_cast<std::uintptr_t>(a.data())%alignof(T)==0)return;
    // Coercible inputs and local read-only index arguments already own a
    // by-value Python handle. Normalize only exceptional unaligned storage;
    // mutable no-convert double buffers must retain their caller's writes.
    if constexpr((Flags&py::array::forcecast)||std::is_same_v<T,int64_t>) {
        std::vector<py::ssize_t> dimensions(a.shape(),a.shape()+a.ndim());
        py::array_t<T,Flags> copy(dimensions);
        std::memcpy(copy.mutable_data(),a.data(),size_t(a.nbytes()));
        a=std::move(copy);
    } else throw py::value_error("mutable mechanics buffer must be aligned");
}
template<class T,int Flags> static void aligned(const py::array_t<T,Flags>& a) {
    if(reinterpret_cast<std::uintptr_t>(a.data())%alignof(T)!=0)
        throw py::value_error("mechanics buffer must be aligned");
}
template<class Array> static void shape(Array& a, std::initializer_list<py::ssize_t> dims) {
    aligned(a);
    if (a.ndim() != py::ssize_t(dims.size())) throw py::value_error("invalid array rank");
    int j = 0;
    for (auto d : dims) if (a.shape(j++) != d) throw py::value_error("invalid array shape");
}

#include "corner_force.hpp"

template<class T> static py::array_t<T> owned_array(const std::vector<T>& values) {
    py::array_t<T> out(values.size());
    std::copy(values.begin(), values.end(), out.mutable_data());
    return out;
}

static py::tuple corner_candidates(A displacement,A grad,I vertices,I counts,I elements,double active) {
    if(vertices.ndim()!=2 || grad.ndim()!=4 || displacement.ndim()!=1 || displacement.size()%3 || elements.ndim()!=1)
        throw py::value_error("invalid corner batch");
    auto ne=vertices.shape(0), width=vertices.shape(1), nc=grad.shape(1), nv=displacement.size()/3;
    shape(grad,{ne,nc,width,3}); shape(counts,{ne});
    shape(vertices,{ne,width}); shape(elements,{elements.size()}); shape(displacement,{3*nv});
    const auto ev=vertices.data(), nn=counts.data(), els=elements.data();
    for(py::ssize_t k=0;k<elements.size();++k) {
        auto e=els[k];
        if(e<0 || e>=ne) throw py::value_error("corner element out of range");
        if(nn[e]<0 || nn[e]>nc) throw py::value_error("invalid corner count");
        // The reference contraction includes padded support slots too.
        for(py::ssize_t a=0;a<width;++a) if(ev[e*width+a]<0 || ev[e*width+a]>=nv)
            throw py::value_error("corner vertex out of range");
    }
    // Capture configuration while holding the GIL: another Python caller
    // may select a different bundle once this call releases it.
    const int threads=g_threads;
    std::vector<std::vector<mk::ScreenedCorner>> batches(threads);
    std::vector<std::exception_ptr> errors(threads);
    const auto u=displacement.data(), gr=grad.data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel num_threads(threads) if (elements.size() >= 128)
        {
            const int tid=omp_get_thread_num(), nt=omp_get_num_threads();
            try {
                // One component-major gather per element, reused at every
                // corner and gradient component. Scratch is O(width/thread).
                std::vector<double> ue(3*width);
                const auto begin=elements.size()*tid/nt, end=elements.size()*(tid+1)/nt;
                for (auto k=begin;k<end;++k) {
                    auto e=els[k];
                    for (int i=0;i<3;++i) for (py::ssize_t a=0;a<width;++a)
                        ue[i*width+a]=u[ev[e*width+a]+i*nv];
                    for(int64_t c=0;c<nn[e];++c) {
                        mk::ScreenedCorner result;
                        if (mk::corner_candidate(ue.data(),gr+((e*nc+c)*width)*3,width,active,result)) {
                            result.element_slot=k; result.corner=c;
                            batches[tid].push_back(result);
                        }
                    }
                }
            } catch (...) { errors[tid]=std::current_exception(); }
        }
    }
    for (auto error:errors) if (error) std::rethrow_exception(error);
    py::ssize_t size=0;
    for (const auto& batch:batches) size+=batch.size();
    py::array_t<int64_t> ei(size), ci(size);
    py::array_t<double> F({size,py::ssize_t(3),py::ssize_t(3)}), det(size);
    py::ssize_t row=0;
    // Contiguous thread partitions merge in original (element-slot, corner)
    // order, independent of thread count. Only selected matrices are stored.
    for (const auto& batch:batches) for (const auto& value:batch) {
        ei.mutable_data()[row]=value.element_slot; ci.mutable_data()[row]=value.corner;
        det.mutable_data()[row]=value.det;
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) F.mutable_data()[9*row+3*i+j]=value.F[i][j];
        ++row;
    }
    return py::make_tuple(ei,ci,F,det);
}

static void velocity_kick(Mutable velocity, const Mutable& acceleration, const Mask& free, double factor) {
    const auto n=velocity.size();
    shape(velocity,{n}); shape(acceleration,{n}); shape(free,{n});
    if (!velocity.writeable()) throw py::value_error("velocity must be writable");
    const auto lo=reinterpret_cast<std::uintptr_t>(velocity.data()), hi=lo+velocity.nbytes();
    for (const py::array& a : {py::array(acceleration),py::array(free)}) {
        const auto p=reinterpret_cast<std::uintptr_t>(a.data());
        if(n && lo<p+a.nbytes() && p<hi) throw py::value_error("velocity must not overlap acceleration or free mask");
    }
    auto v=velocity.mutable_data();
    const auto a=acceleration.data();
    const auto mask=free.data();
    const int threads=g_threads;
    py::gil_scoped_release release;
    mk::velocity_kick(v,a,mask,n,factor,threads);
}

static py::tuple barrier_fields(A S,A U,A V,A kappa,A mass,A activity,double r,double act,double floor,double h) {
    if(S.ndim()!=2) throw py::value_error("invalid barrier batch");
    auto n=S.shape(0); shape(S,{n,3}); shape(U,{n,3,3}); shape(V,{n,3,3});
    shape(kappa,{n}); shape(mass,{n}); shape(activity,{n});
    if(!std::isfinite(r) || !std::isfinite(act) || !std::isfinite(floor) || !std::isfinite(h)
       || !(r>=0.) || !(act>r) || !(floor>0.) || !(floor<h))
        throw py::value_error("invalid barrier parameters");
    auto s=S.data(), u=U.data(), v=V.data(), kap=kappa.data(), mg=mass.data(), a=activity.data();
    std::vector<int64_t> active;
    { py::gil_scoped_release release; active=mk::barrier_active(s,a,n,act); }
    auto size=py::ssize_t(active.size());
    py::array_t<int64_t> indices(size); std::copy(active.begin(),active.end(),indices.mutable_data());
    py::array_t<double> P({size,py::ssize_t(3),py::ssize_t(3)}); auto p=P.mutable_data();
    mk::BarrierEvidence result;
    {
        py::gil_scoped_release release;
        result=mk::barrier_fields(s,u,v,kap,mg,a,active,r,act,floor,h,p);
    }
    return py::make_tuple(indices,P,result.potential,result.ratio,result.floors);
}

static py::array_t<double> element_stiffness(A S,A U,A V,A grad,I vertices,I gp2el,
                                            A kap,A mu,A J,A seq,A pressure,A mass,A mask,A activity,int64_t nv,bool hyper,double j_comp,py::object thermal_bulk) {
    if(!std::isfinite(j_comp) || j_comp<=0.) throw py::value_error("invalid pressure continuation threshold");
    if(S.ndim()!=2 || grad.ndim()!=3 || vertices.ndim()!=2 || nv<0) throw py::value_error("invalid stiffness batch");
    auto n=S.shape(0),width=vertices.shape(1); shape(S,{n,3}); shape(U,{n,3,3}); shape(V,{n,3,3});
    shape(grad,{n,width,3}); shape(gp2el,{n}); shape(vertices,{vertices.shape(0),width});
    shape(kap,{n}); shape(mu,{n}); shape(J,{n}); shape(seq,{n});
    shape(pressure,{n}); shape(mass,{n}); shape(mask,{n}); shape(activity,{n});
    const auto ev=vertices.data(), ge=gp2el.data();
    for(py::ssize_t g=0;g<n;++g) {
        if(ge[g]<0 || ge[g]>=vertices.shape(0)) throw py::value_error("element out of range");
        for(py::ssize_t j=0;j<width;++j) if(ev[ge[g]*width+j]<0 || ev[ge[g]*width+j]>=nv) throw py::value_error("vertex out of range");
    }
    py::array_t<double> nodes(nv); auto out=nodes.mutable_data();
    auto s=S.data(),u=U.data(),v=V.data(),gr=grad.data(),k=kap.data(),m=mu.data(),jac=J.data();
    auto se=seq.data(),pr=pressure.data(),mg=mass.data(),ms=mask.data(),ac=activity.data();
    const int threads=g_threads;
    A thermal;
    const double* tb=nullptr;
    if(!thermal_bulk.is_none()) {
        thermal=py::cast<A>(thermal_bulk); shape(thermal,{n}); tb=thermal.data();
    }
    {
        py::gil_scoped_release release;
        mk::element_stiffness(s,u,v,gr,ev,ge,k,m,jac,se,pr,mg,ms,ac,n,width,nv,out,hyper,j_comp,threads,tb);
    }
    return nodes;
}

// mirror of imppy/fem/damping.py geometric_point_values: (matrix, coefficient, evidence), the same refusal.
static py::tuple geometric_points(A velocity,IndexArray vertices,IndexArray gp2el,A grad,A cofactor,A determinant,
                                  A force_diagonal,A constants,A stretch,A activity,A mgp_diag,double j_inv_min,
                                  double rate_cap,double b1,double b2,double hg1,double hg2,bool with_damping) {
    if(with_damping && (hg1!=0. || hg2!=0.))
        throw py::value_error("the native damping coefficient covers bulk viscosity alone");
    if(!std::isfinite(j_inv_min) || !(j_inv_min>0.) || !std::isfinite(rate_cap) || !(rate_cap>0.)
       || !std::isfinite(b1) || b1<0. || !std::isfinite(b2) || b2<0.
       || !std::isfinite(hg1) || hg1<0. || !std::isfinite(hg2) || hg2<0.)
        throw py::value_error("invalid geometric-point controls");
    if(velocity.ndim()!=2 || velocity.shape(0)!=3 || vertices.ndim()!=2 || grad.ndim()!=3)
        throw py::value_error("invalid geometric-point shapes");
    const auto n=grad.shape(0),width=vertices.shape(1),nn=velocity.shape(1);
    if(width<1) throw py::value_error("invalid geometric-point width");
    shape(grad,{n,width,3}); shape(gp2el,{n}); shape(cofactor,{n,3,3}); shape(determinant,{n});
    shape(velocity,{3,nn}); shape(vertices,{vertices.shape(0),width});
    shape(force_diagonal,{n,3}); shape(constants,{n,3}); shape(stretch,{n}); shape(activity,{n}); shape(mgp_diag,{n});
    const auto ev=vertices.data(),ge=gp2el.data();
    for(py::ssize_t i=0;i<vertices.size();++i) if(ev[i]<0 || ev[i]>=nn)
        throw py::value_error("geometric-point vertex out of range");
    for(py::ssize_t q=0;q<n;++q) if(ge[q]<0 || ge[q]>=vertices.shape(0))
        throw py::value_error("geometric-point element out of range");
    py::array_t<double> matrix({n,py::ssize_t(3),py::ssize_t(3)}),coefficient(n),evidence(4);
    py::array_t<double> damping(with_damping ? n : py::ssize_t(0));
    double* const damping_out=with_damping ? damping.mutable_data() : nullptr;
    bool accepted;
    {
        py::gil_scoped_release release;
        accepted=mk::geometric_points(velocity.data(),size_t(nn),ev,size_t(width),ge,grad.data(),cofactor.data(),
            determinant.data(),force_diagonal.data(),constants.data(),stretch.data(),activity.data(),mgp_diag.data(),
            size_t(n),j_inv_min,rate_cap,b1,b2,matrix.mutable_data(),coefficient.mutable_data(),evidence.mutable_data(),hg1,hg2,
            damping_out);
    }
    if(!accepted) {
        PyErr_SetString(PyExc_FloatingPointError,"viscous geometric bound: a live point has a nonpositive determinant");
        throw py::error_already_set();
    }
    if(with_damping) return py::make_tuple(matrix,coefficient,evidence,damping);
    return py::make_tuple(matrix,coefficient,evidence);
}

// Validate before forcecasting, which would discard imaginary components.
static A real_gradient_input(py::handle value) {
    if(py::isinstance<py::array>(value)) {
        const auto input=py::reinterpret_borrow<py::array>(value);
        const char kind=input.dtype().kind();
        if((kind=='f' && input.itemsize()<=8) ||
           ((kind=='i' || kind=='u') && input.itemsize()<=4))
            return A(input);
    }
    // Validate wide arrays and original sequences before dtype inference
    // can round an integer. The solver's double arrays stay on the path above.
    return py::module_::import("imppy.regncontrol.bound_math")
        .attr("gradient_values")(value).cast<A>();
}

static py::array_t<double> nodal_gradient_bound(py::object gradients,IndexArray vertices,IndexArray gp2el,
                                              py::object weights,int64_t nv,py::object transform) {
    A grad=real_gradient_input(gradients), coefficient=real_gradient_input(weights);
    if(grad.ndim()!=3 || vertices.ndim()!=2 || nv<0) throw py::value_error("invalid gradient-bound shapes");
    const auto n=grad.shape(0),width=vertices.shape(1);
    if(width<1 || width>8) throw py::value_error("invalid gradient-bound width");
    shape(grad,{n,width,3}); shape(gp2el,{n}); shape(coefficient,{n}); shape(vertices,{vertices.shape(0),width});
    A matrix;
    const double* mapping=nullptr;
    if(!transform.is_none()) {
        matrix=real_gradient_input(transform);
        shape(matrix,{n,3,3}); mapping=matrix.data();
    }
    const auto ev=vertices.data(),ge=gp2el.data();
    for(py::ssize_t i=0;i<vertices.size();++i) if(ev[i]<0 || ev[i]>=nv)
        throw py::value_error("gradient-bound vertex out of range");
    for(py::ssize_t q=0;q<n;++q) if(ge[q]<0 || ge[q]>=vertices.shape(0))
        throw py::value_error("gradient-bound element out of range");
    py::array_t<double> result(nv);
    const auto gr=grad.data(),coef=coefficient.data(); auto out=result.mutable_data();
    const int threads=g_threads;
    try {
        py::gil_scoped_release release;
        mk::nodal_gradient_bound(gr,ev,ge,coef,n,width,nv,out,threads,mapping);
    } catch(const std::overflow_error& error) {
        // The GIL is reacquired before translating the owner's arithmetic
        // refusal to the same exception class as the Python reference.
        PyErr_SetString(PyExc_FloatingPointError,error.what());
        throw py::error_already_set();
    }
    return result;
}

// Two coefficient arrays over one mapping: (rows of the first, rows of the second or None). The first lane validates
// and raises exactly as nodal_gradient_bound does. None for the second means that lane was refused (bounds.hpp): the
// caller evaluates it alone and receives that call's exception.
static py::tuple nodal_gradient_bound_pair(py::object gradients,IndexArray vertices,IndexArray gp2el,
                                           py::object weights,py::object other_weights,int64_t nv,py::object matrix) {
    A grad=real_gradient_input(gradients), coefficient=real_gradient_input(weights);
    A second=real_gradient_input(other_weights), transform=real_gradient_input(matrix);
    if(grad.ndim()!=3 || vertices.ndim()!=2 || nv<0) throw py::value_error("invalid gradient-bound shapes");
    const auto n=grad.shape(0),width=vertices.shape(1);
    if(width<1 || width>8) throw py::value_error("invalid gradient-bound width");
    shape(grad,{n,width,3}); shape(gp2el,{n}); shape(coefficient,{n}); shape(second,{n});
    shape(vertices,{vertices.shape(0),width}); shape(transform,{n,3,3});
    const auto ev=vertices.data(),ge=gp2el.data();
    for(py::ssize_t i=0;i<vertices.size();++i) if(ev[i]<0 || ev[i]>=nv)
        throw py::value_error("gradient-bound vertex out of range");
    for(py::ssize_t q=0;q<n;++q) if(ge[q]<0 || ge[q]>=vertices.shape(0))
        throw py::value_error("gradient-bound element out of range");
    py::array_t<double> result(nv),other(nv);
    const auto gr=grad.data(),coef=coefficient.data(),coef2=second.data(),mapping=transform.data();
    auto out=result.mutable_data(),out2=other.mutable_data();
    const int threads=g_threads;
    bool refused=false;
    try {
        py::gil_scoped_release release;
        mk::nodal_gradient_bound(gr,ev,ge,coef,n,width,nv,out,threads,mapping,coef2,out2,&refused);
    } catch(const std::overflow_error& error) {
        PyErr_SetString(PyExc_FloatingPointError,error.what());
        throw py::error_already_set();
    }
    if(refused) return py::make_tuple(result,py::none());
    return py::make_tuple(result,other);
}

// The element bound's MAX lanes, each a mirror of imppy/regncontrol/stability.py _mass_scaled_max (mk::
// mass_scaled_max): without geometric rows (None) the 1-tuple of the material lane; with them the 3-tuple (material +
// geometric, material, geometric), the sum formed node by node as numpy's elementwise addition. Rows and inverse are
// the assembled vertex rows and the vertex inverse mass, equal 1-D lengths.
static py::tuple mass_scaled_maxima(A material,py::object geometric,A inverse) {
    if(material.ndim()!=1 || inverse.ndim()!=1 || material.size()!=inverse.size())
        throw py::value_error("invalid mass-scaled lane rows");
    const auto n=size_t(material.size());
    shape(material,{py::ssize_t(n)}); shape(inverse,{py::ssize_t(n)});
    const double* rows=material.data();
    const double* minv=inverse.data();
    if(geometric.is_none()) {
        double lane;
        { py::gil_scoped_release release; lane=mk::mass_scaled_max(rows,minv,n); }
        return py::make_tuple(lane);
    }
    A extra=py::cast<A>(geometric);
    if(extra.ndim()!=1 || size_t(extra.size())!=n) throw py::value_error("invalid mass-scaled lane rows");
    shape(extra,{py::ssize_t(n)});
    const double* more=extra.data();
    double total,alone,added;
    {
        py::gil_scoped_release release;
        std::vector<double> sum(n);
        for(size_t i=0;i<n;++i) sum[i]=rows[i]+more[i];
        total=mk::mass_scaled_max(sum.data(),minv,n);
        alone=mk::mass_scaled_max(rows,minv,n);
        added=mk::mass_scaled_max(more,minv,n);
    }
    return py::make_tuple(total,alone,added);
}

static py::tuple corner_force_pairs(A coords,A signs,A lengths,A stiffness,double r) {
    if(coords.ndim()!=3) throw py::value_error("invalid CORNER_FORCE batch");
    auto n=coords.shape(0); shape(coords,{n,4,3}); shape(signs,{n}); shape(lengths,{n}); shape(stiffness,{n});
    if(!(r>0.) || !std::isfinite(r))
        throw py::value_error("invalid CORNER_FORCE activation ratio");
    py::array_t<double> forces({n,py::ssize_t(4),py::ssize_t(3)}), rows({n,py::ssize_t(4)}), evidence({n,py::ssize_t(5)});
    py::array_t<int64_t> status(n);
    auto f=forces.mutable_data(), k=rows.mutable_data(), e=evidence.mutable_data(); auto st=status.mutable_data();
    auto x=coords.data(), s=signs.data(), L=lengths.data(), K=stiffness.data();
    const int threads=g_threads;
    {
        py::gil_scoped_release release;
        std::fill(f,f+n*12,0.); std::fill(k,k+n*4,0.); std::fill(e,e+n*5,0.);
        // pairs are independent: each writes only its own
        // force, row, evidence and status slots, and corner_force::pair holds no shared
        // state, so the loop runs on the configured threads; bit-identical.
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && n>=1024)
        for(py::ssize_t p=0;p<n;++p) {
            corner_force::X4 X; for(int j=0;j<4;++j) for(int c=0;c<3;++c) X[j][c]=x[p*12+j*3+c];
            corner_force::pair(X,s[p],L[p],K[p],r,f+p*12,k+p*4,e+p*5,st[p]);
        }
    }
    return py::make_tuple(forces,rows,evidence,status);
}


// Python boundary validation, separate from the native CSR numerical view.
struct Rows : mk::ImpulseRows {
    template<int VelocityFlags>
    Rows(I& o,I& v,A& g,A& d,A& t,py::array_t<double,VelocityFlags>& vel) {
        if (d.ndim()!=1 || vel.ndim()!=1 || vel.size()%3) throw py::value_error("invalid row/velocity rank");
        n=d.size(); nv=vel.size()/3;
        shape(o,{py::ssize_t(n+1)}); shape(t,{py::ssize_t(n)});
        shape(d,{py::ssize_t(n)}); shape(vel,{py::ssize_t(3*nv)});
        if (v.ndim()!=1) throw py::value_error("vertices must be a vector");
        shape(g,{v.size(),3}); shape(v,{v.size()});
        off=o.data(); verts=v.data(); grad=g.data(); diag=d.data(); target=t.data();
        if(off[0]!=0 || off[n]!=v.size()) throw py::value_error("invalid CSR endpoints");
        for(size_t k=0;k<n;++k) {
            if(off[k]<0 || off[k+1]<off[k] || off[k+1]>v.size()) throw py::value_error("invalid CSR offsets");
            for(int64_t a=off[k];a<off[k+1];++a) {
                if(verts[a]<0 || size_t(verts[a])>=nv) throw py::value_error("vertex out of range");
                for(int64_t b=off[k];b<a;++b) if(verts[a]==verts[b]) throw py::value_error("duplicate row vertex");
            }
        }
    }
};

// Per-pass immutable native operator. Numerical work belongs in dynamics.hpp;
// this adapter owns validation and the lease while native methods release GIL.
class PreparedImpulse {
    std::unique_ptr<mk::PreparedImpulse> data;
    std::atomic_flag busy=ATOMIC_FLAG_INIT;
    struct Lease {
        std::atomic_flag& flag;
        explicit Lease(std::atomic_flag& f):flag(f) {
            if(flag.test_and_set()) throw std::runtime_error("DC workspace already in use");
        }
        ~Lease() { flag.clear(); }
    };
    void buffers(const Mutable& velocity,const Mutable& lam) const {
        shape(velocity,{py::ssize_t(data->dofs())}); shape(lam,{py::ssize_t(data->size())});
        if(!velocity.writeable() || !lam.writeable()) throw py::value_error("read-only DC state");
        auto v=reinterpret_cast<uintptr_t>(velocity.data()),l=reinterpret_cast<uintptr_t>(lam.data());
        if(velocity.size() && lam.size() && v<l+lam.nbytes() && l<v+velocity.nbytes())
            throw py::value_error("aliased DC velocity/multipliers");
    }
    void output_buffers(const Mutable& input,Mutable& output,size_t inputs,size_t outputs) const {
        shape(input,{py::ssize_t(inputs)}); shape(output,{py::ssize_t(outputs)});
        if(!output.writeable()) throw py::value_error("read-only DC operation output");
        const auto a=reinterpret_cast<uintptr_t>(input.data()),b=reinterpret_cast<uintptr_t>(output.data());
        if(input.size() && output.size() && (a<=b ? b-a<size_t(input.nbytes()) : a-b<size_t(output.nbytes())))
            throw py::value_error("aliased DC operation input/output");
    }
public:
    PreparedImpulse(I off,I verts,A grad,A diag,A target,A minv,I owners,size_t base,
                    py::list groups,A al,A ap,double rtol) {
        Rows r(off,verts,grad,diag,target,minv);
        shape(owners,{py::ssize_t(r.n)}); shape(al,{py::ssize_t(r.n)}); shape(ap,{py::ssize_t(r.n)});
        if(base>r.n || !std::isfinite(rtol) || rtol<=0.) throw py::value_error("invalid DC pass parameters");
        for(size_t k=0;k<r.n;++k)
            if(!(r.diag[k]>0.) || !std::isfinite(r.diag[k]) || !std::isfinite(r.target[k]) ||
               !std::isfinite(al.data()[k]) || al.data()[k]<0. || !std::isfinite(ap.data()[k]) || ap.data()[k]<0.)
                throw py::value_error("invalid DC row data");
        for(py::ssize_t k=0;k<grad.size();++k)
            if(!std::isfinite(grad.data()[k])) throw py::value_error("nonfinite DC gradient");
        for(py::ssize_t k=0;k<minv.size();++k)
            if(!std::isfinite(minv.data()[k]) || minv.data()[k]<0.) throw py::value_error("invalid inverse mass");
        std::vector<std::vector<int64_t>> indices;
        for(auto item:groups) {
            I group=py::cast<I>(item);
            if(group.ndim()!=1) throw py::value_error("invalid DC group");
            shape(group,{group.size()});
            std::vector<unsigned char> seen(r.n,0);
            for(py::ssize_t j=0;j<group.size();++j) {
                auto k=group.data()[j];
                if(k<0 || size_t(k)>=r.n || seen[k]++) throw py::value_error("invalid/duplicate DC group row");
            }
            indices.emplace_back(group.data(),group.data()+group.size());
        }
        data=std::make_unique<mk::PreparedImpulse>(r,minv.data(),owners.data(),base,std::move(indices),
                                                  al.data(),ap.data(),rtol);
    }
    void sweep(size_t group,Mutable velocity,Mutable lam,double relaxation) {
        Lease lease(busy); buffers(velocity,lam);
        if(group>=data->groups() || !std::isfinite(relaxation) || !(relaxation>0. && relaxation<2.))
            throw py::value_error("invalid DC group/relaxation");
        auto v=velocity.mutable_data(),l=lam.mutable_data();
        py::gil_scoped_release release;
        data->sweep(group,v,l,relaxation);
    }
    void patch(Mutable velocity,Mutable lam) {
        Lease lease(busy); buffers(velocity,lam);
        auto v=velocity.mutable_data(),l=lam.mutable_data();
        py::gil_scoped_release release;
        data->patch(v,l);
    }
    py::tuple check(Mutable velocity,Mutable lam) {
        Lease lease(busy); buffers(velocity,lam);
        const auto v=velocity.data(),l=lam.data(); mk::ImpulseCheck result;
        { py::gil_scoped_release release; result=data->check(v,l); }
        return py::make_tuple(result.good,result.primal,result.comp,result.residual);
    }
    py::array_t<double> global_scales() {
        Lease lease(busy); std::vector<double> scales;
        { py::gil_scoped_release release; data->global_scales(scales); }
        return owned_array(scales);
    }
    void row_product(Mutable velocity,Mutable output) {
        Lease lease(busy); output_buffers(velocity,output,data->dofs(),data->size());
        const auto v=velocity.data(); auto out=output.mutable_data();
        py::gil_scoped_release release; data->row_product(v,out);
    }
    void gradient(Mutable velocity,Mutable output) {
        Lease lease(busy); output_buffers(velocity,output,data->dofs(),data->size());
        const auto v=velocity.data(); auto out=output.mutable_data();
        py::gil_scoped_release release; data->gradient(v,out);
    }
    void transpose(Mutable values,Mutable output) {
        Lease lease(busy); output_buffers(values,output,data->size(),data->dofs());
        const auto v=values.data(); auto out=output.mutable_data();
        py::gil_scoped_release release; data->transpose(v,out);
    }
};

// Standalone updates borrow their row/index/mass inputs. Check ORIGINAL
// storage before forcecast, then the normalized storage actually consumed.
// PreparedImpulse owns copies and retains its existing mutable-state guard.
static bool impulse_storage_overlap(const py::array& first,const py::array& second) {
    if(!first.size() || !second.size()) return false;
    if((first.flags()&py::array::c_style) && (second.flags()&py::array::c_style)) {
        const auto a=reinterpret_cast<uintptr_t>(first.data()),b=reinterpret_cast<uintptr_t>(second.data());
        return a<=b ? b-a<size_t(first.nbytes()) : a-b<size_t(second.nbytes());
    }
    // Coercible strided views are exceptional. Use bounded byte envelopes:
    // ambiguous overlap is conservatively refused, never exhaustively solved.
    return py::cast<bool>(py::module_::import("numpy").attr("may_share_memory")(first,second));
}
static void coarse_prepare_disjoint(std::initializer_list<py::array> inputs,
                                    std::initializer_list<py::array> outputs) {
    for (const auto& out : outputs) {
        if (!out.writeable()) throw py::value_error("coarse preparation output must be writable");
        for (const auto& in : inputs)
            if (impulse_storage_overlap(out,in))
                throw py::value_error("coarse preparation outputs must not alias inputs");
    }
    for (auto first=outputs.begin();first!=outputs.end();++first)
        for (auto second=first+1;second!=outputs.end();++second)
            if (impulse_storage_overlap(*first,*second))
                throw py::value_error("coarse preparation outputs must be disjoint");
}

static void coarse_labels(const IndexArray& rows, const IndexArray& dofs,
                          const IndexArray& order, IndexArray parent, IndexArray labels) {
    for (const auto& array : {rows,dofs,order,parent,labels}) {
        aligned(static_cast<const IndexArray&>(array));
        if (array.ndim()!=1) throw py::value_error("coarse labels require vectors");
    }
    const auto k=rows.size(),nr=parent.size();
    if (dofs.size()!=k || order.size()!=k || labels.size()!=nr)
        throw py::value_error("coarse label shape mismatch");
    coarse_prepare_disjoint({rows,dofs,order},{parent,labels});
    const auto r=rows.data(),d=dofs.data(),p=order.data();
    // Strict (key, original position) ordering proves a complete permutation
    // without allocating a visited table. Validate every index before writes.
    int64_t previous_dof=-1,previous_index=-1;
    for (py::ssize_t i=0;i<k;++i) {
        if (r[i]<0 || r[i]>=nr || d[i]<0 || p[i]<0 || p[i]>=k)
            throw py::value_error("coarse incidence index out of range");
        const auto q=p[i];
        if (d[q]<previous_dof || (d[q]==previous_dof && q<=previous_index))
            throw py::value_error("coarse incidence must be a stable sorted permutation");
        previous_dof=d[q];previous_index=q;
    }
    mk::coarse_labels_fill(r,d,p,k,nr,parent.mutable_data(),labels.mutable_data());
}

static int64_t coarse_csr_fill(const IndexArray& rows,const IndexArray& columns,
                              const IndexArray& order,const IndexArray& indices,
                              const Mutable& weights,IndexArray ptr,IndexArray out_columns,
                              Mutable out_values) {
    for (const auto& array : {rows,columns,order,indices,ptr,out_columns}) {
        aligned(static_cast<const IndexArray&>(array));
        if (array.ndim()!=1) throw py::value_error("coarse CSR indices require vectors");
    }
    aligned(weights);aligned(static_cast<const Mutable&>(out_values));
    if (weights.ndim()!=1 || out_values.ndim()!=1 || ptr.size()<1)
        throw py::value_error("coarse CSR values require vectors");
    const auto k=rows.size(),nr=ptr.size()-1;
    if (columns.size()!=k || order.size()!=k || indices.size()!=k
            || out_columns.size()!=k || out_values.size()!=k)
        throw py::value_error("coarse CSR shape mismatch");
    coarse_prepare_disjoint({rows,columns,order,indices,weights},{ptr,out_columns,out_values});
    const auto r=rows.data(),c=columns.data(),p=order.data(),take=indices.data();
    const auto w=weights.data();
    int64_t previous_row=-1,previous_column=-1,previous_index=-1;
    double sum=0.;
    for (py::ssize_t i=0;i<k;++i) {
        if (r[i]<0 || r[i]>=nr || c[i]<0 || p[i]<0 || p[i]>=k
                || take[i]<0 || take[i]>=weights.size())
            throw py::value_error("coarse CSR index out of range");
    }
    for (py::ssize_t i=0;i<k;++i) {
        const auto q=p[i],row=r[q],column=c[q];
        if (row<previous_row || (row==previous_row && column<previous_column)
                || (row==previous_row && column==previous_column && q<=previous_index))
            throw py::value_error("coarse CSR order must be a stable sorted permutation");
        if (row!=previous_row || column!=previous_column) sum=0.;
        const auto value=w[take[q]];
        if (!std::isfinite(value) || !std::isfinite(sum+=value))
            throw py::value_error("nonfinite coarse duplicate coefficient sum");
        previous_row=row;previous_column=column;previous_index=q;
    }
    // Repeat the same scalar additions only after all validation succeeds.
    // This gives malformed/overflowing input an unchanged-output refusal.
    return mk::coarse_csr_fill(r,c,p,take,w,k,nr,ptr.mutable_data(),
                               out_columns.mutable_data(),out_values.mutable_data());
}

static void impulse_storage(const Mutable& velocity,const Mutable& lam,
                            std::initializer_list<py::handle> inputs) {
    if(impulse_storage_overlap(velocity,lam)) throw py::value_error("aliased DC velocity/multipliers");
    for(auto input:inputs) {
        auto check=[&](const py::array& array){
            if(impulse_storage_overlap(velocity,array) || impulse_storage_overlap(lam,array))
                throw py::value_error("DC mutable state overlaps fixed operator inputs");
        };
        if(py::isinstance<py::array>(input)) check(py::reinterpret_borrow<py::array>(input));
        else if(PyObject_CheckBuffer(input.ptr())) {
            auto array=py::array::ensure(input);
            if(array) check(array);
        }
    }
}

static void sweep(py::object offsets,py::object vertices,py::object gradients,py::object diagonal,
                  py::object targets,py::object indices,Mutable velocity,py::object inverse,Mutable lam,double relaxation) {
    impulse_storage(velocity,lam,{offsets,vertices,gradients,diagonal,targets,indices,inverse});
    I off=py::cast<I>(offsets),verts=py::cast<I>(vertices),group=py::cast<I>(indices);
    A grad=py::cast<A>(gradients),diag=py::cast<A>(diagonal),target=py::cast<A>(targets),minv=py::cast<A>(inverse);
    Rows r(off,verts,grad,diag,target,velocity);
    shape(minv,{velocity.size()}); shape(lam,{py::ssize_t(r.n)});
    if(group.ndim()!=1 || !velocity.writeable() || !lam.writeable()) throw py::value_error("invalid mutable buffer/group");
    shape(group,{group.size()});
    if(!std::isfinite(relaxation) || !(relaxation>0. && relaxation<2.)) throw py::value_error("invalid DC relaxation");
    for(py::ssize_t j=0;j<group.size();++j) if(group.data()[j]<0 || size_t(group.data()[j])>=r.n) throw py::value_error("row out of range");
    for(size_t k=0;k<r.n;++k) if(!(r.diag[k]>0) || !std::isfinite(r.diag[k])) throw py::value_error("invalid diagonal");
    impulse_storage(velocity,lam,{off,verts,grad,diag,target,group,minv});
    auto v=velocity.mutable_data(), l=lam.mutable_data(); const auto mi=minv.data(); const auto ids=group.data(); auto ng=group.size();
    py::gil_scoped_release release;
    mk::impulse_sweep(r,ids,ng,v,mi,l,relaxation);
}

static py::tuple check(I off,I verts,A grad,A diag,A target,A velocity,A lam,A al,A ap,double rtol) {
    Rows r(off,verts,grad,diag,target,velocity);
    shape(lam,{py::ssize_t(r.n)}); shape(al,{py::ssize_t(r.n)}); shape(ap,{py::ssize_t(r.n)});
    const auto v=velocity.data(), l=lam.data(), a=al.data(), b=ap.data();
    mk::ImpulseCheck result;
    { py::gil_scoped_release release; result=mk::impulse_check(r,v,l,a,b,rtol); }
    return py::make_tuple(result.good,result.primal,result.comp,result.residual);
}

static size_t pair_sweep(py::object offsets,py::object vertices,py::object gradients,py::object diagonal,
                         py::object targets,py::object indices,py::object row_owners,
                         py::ssize_t base_count,Mutable velocity,py::object inverse,Mutable lam) {
    impulse_storage(velocity,lam,{offsets,vertices,gradients,diagonal,targets,indices,row_owners,inverse});
    I off=py::cast<I>(offsets),verts=py::cast<I>(vertices),group=py::cast<I>(indices),owners=py::cast<I>(row_owners);
    A grad=py::cast<A>(gradients),diag=py::cast<A>(diagonal),target=py::cast<A>(targets),minv=py::cast<A>(inverse);
    Rows r(off,verts,grad,diag,target,velocity);
    shape(minv,{velocity.size()}); shape(lam,{py::ssize_t(r.n)}); shape(owners,{py::ssize_t(r.n)});
    if(group.ndim()!=1 || base_count<0 || size_t(base_count)>r.n || !velocity.writeable() || !lam.writeable())
        throw py::value_error("invalid mutable buffer/group/base count");
    shape(group,{group.size()});
    std::vector<unsigned char> seen(r.n,0);
    for(py::ssize_t j=0;j<group.size();++j) {
        if(group.data()[j]<0 || size_t(group.data()[j])>=r.n) throw py::value_error("row out of range");
        if(seen[group.data()[j]]++) throw py::value_error("duplicate group row");
    }
    for(size_t k=0;k<r.n;++k) if(!(r.diag[k]>0) || !std::isfinite(r.diag[k])) throw py::value_error("invalid diagonal");
    impulse_storage(velocity,lam,{off,verts,grad,diag,target,group,owners,minv});
    auto v=velocity.mutable_data(),l=lam.mutable_data(); const auto mi=minv.data();
    const auto ids=group.data(),own=owners.data(); const auto ng=group.size();
    py::gil_scoped_release release;
    return mk::impulse_pair_sweep(r,ids,ng,own,base_count,v,mi,l);
}

static size_t patch_sweep(py::object offsets,py::object vertices,py::object gradients,py::object diagonal,
                         py::object targets,Mutable velocity,py::object inverse,Mutable lam) {
    impulse_storage(velocity,lam,{offsets,vertices,gradients,diagonal,targets,inverse});
    I off=py::cast<I>(offsets),verts=py::cast<I>(vertices);
    A grad=py::cast<A>(gradients),diag=py::cast<A>(diagonal),target=py::cast<A>(targets),minv=py::cast<A>(inverse);
    Rows r(off,verts,grad,diag,target,velocity);
    shape(minv,{velocity.size()}); shape(lam,{py::ssize_t(r.n)});
    if(!velocity.writeable() || !lam.writeable()) throw py::value_error("invalid mutable buffers");
    for(size_t k=0;k<r.n;++k) if(!(r.diag[k]>0) || !std::isfinite(r.diag[k])) throw py::value_error("invalid diagonal");
    impulse_storage(velocity,lam,{off,verts,grad,diag,target,minv});
    auto v=velocity.mutable_data(),l=lam.mutable_data(); const auto mi=minv.data();
    py::gil_scoped_release release;
    return mk::impulse_patch_sweep(r,v,mi,l);
}

static py::tuple preflight(I off,I verts,A grad,A diag,A target,A velocity,
                          double dt,double stretch_atol,double fe_factor,double eps) {
    Rows r(off,verts,grad,diag,target,velocity);
    const auto v=velocity.data();
    mk::ImpulsePreflight result;
    { py::gil_scoped_release release; result=mk::impulse_preflight(r,v,dt,stretch_atol,fe_factor,eps); }
    return py::make_tuple(result.good,owned_array(result.ap),owned_array(result.al));
}

// SVDs are supplied by the caller: corner LAPACK remains the same validated
// decomposition as the reference. The native distortion domain constructs rows.
static py::tuple point_rows(A S,A U,A V,A grad,I vertices,I counts,A velocity,A minv,
                            double dt,double floor,double active) {
    if(S.ndim()!=2 || vertices.ndim()!=2 || velocity.ndim()!=1 || velocity.size()%3 || !(dt>0)) throw py::value_error("invalid point batch");
    auto n=S.shape(0), width=vertices.shape(1), nv=velocity.size()/3;
    shape(S,{n,3}); shape(U,{n,3,3}); shape(V,{n,3,3}); shape(grad,{n,width,3}); shape(vertices,{n,width});
    shape(counts,{n}); shape(minv,{velocity.size()}); shape(velocity,{3*nv});
    for(py::ssize_t i=0;i<n;++i) {
        if(counts.data()[i]<0 || counts.data()[i]>width) throw py::value_error("invalid vertex count");
        for(int64_t j=0;j<counts.data()[i];++j) if(vertices.data()[i*width+j]<0 || vertices.data()[i*width+j]>=nv) throw py::value_error("vertex out of range");
    }
    mk::PointRows result;
    {
        py::gil_scoped_release release;
        result=mk::point_rows(S.data(),U.data(),V.data(),grad.data(),vertices.data(),counts.data(),
                              velocity.data(),minv.data(),n,width,nv,
                              dt,floor,active);
    }
    auto ga=owned_array(result.gradients); ga.resize({py::ssize_t(result.support.size()),py::ssize_t(3)});
    return py::make_tuple(owned_array(result.offsets),owned_array(result.support),ga,owned_array(result.diagonal),
                          owned_array(result.targets),owned_array(result.points),result.any,result.lowest);
}

static py::tuple cell_jacobians(A reference,A current,A points) {
    if(reference.ndim()!=3 || (reference.shape(1)!=8 && reference.shape(1)!=6 && reference.shape(1)!=4))
        throw py::value_error("invalid cell point geometry shapes");
    const auto n=reference.shape(0),nv=reference.shape(1);
    shape(reference,{n,nv,3}); shape(current,{n,nv,3}); shape(points,{n,3});
    py::array_t<double> ratios(n), gradients({n,nv,py::ssize_t(3)});
    auto q=ratios.mutable_data(),g=gradients.mutable_data();
    const auto r=reference.data(),x=current.data(),p=points.data();
    const int threads=g_threads;
    bool good;
    { py::gil_scoped_release release; good=mk::cell_jacobians(r,x,p,n,nv,q,g,threads); }
    if(!good) throw py::value_error("invalid cell point geometry or singular reference");
    return py::make_tuple(ratios,gradients);
}

// Rare bounded sparse proposal. Strict readonly inputs; only private returned
// multipliers are writable. The original physical operator remains authority.
// One bounded native proposal at a time, including its returned host array.
// A nonblocking lease never waits while the Python GIL is held.
static std::atomic_flag coarse_proposal_busy=ATOMIC_FLAG_INIT;
struct CoarseProposalLease {
    bool held=!coarse_proposal_busy.test_and_set(std::memory_order_acquire);
    ~CoarseProposalLease(){if(held)coarse_proposal_busy.clear(std::memory_order_release);}
};

static py::tuple coarse_projection_impl(const IndexArray& offsets,const IndexArray& indices,
                                  const Mutable& values,py::ssize_t columns,
                                  const Mutable& rhs,const Mutable& primal_atol,
                                  const Mutable& dual_atol,std::uint64_t retained_bytes,
                                  const py::object& primal_start,const py::object& dual_start,
                                  std::uint64_t workspace_bytes,bool persistent) {
    if(workspace_bytes<mk::sparse_wire::memory_limit
            || workspace_bytes>mk::sparse_wire::workspace_ceiling)
        throw py::value_error("invalid sparse coarse workspace budget");
    const auto m=rhs.size(),z=indices.size();
    shape(offsets,{m+1});shape(indices,{z});shape(values,{z});
    shape(rhs,{m});shape(primal_atol,{m});shape(dual_atol,{m});
    if(m<=0 || columns<=0 || m>std::numeric_limits<int>::max()
            || columns>std::numeric_limits<int>::max() || z>std::numeric_limits<int>::max())
        throw py::value_error("invalid sparse coarse dimensions");
    const double* primal=nullptr;
    if(!primal_start.is_none()) {
        if(!py::isinstance<py::array>(primal_start))
            throw py::value_error("coarse primal seed requires a float64 array");
        const auto seed=py::reinterpret_borrow<py::array>(primal_start);
        if(!seed.dtype().is(py::dtype::of<double>()) || seed.ndim()!=1 || seed.shape(0)!=columns
                || !(seed.flags()&py::array::c_style)
                || reinterpret_cast<std::uintptr_t>(seed.data())%alignof(double))
            throw py::value_error("coarse primal seed requires aligned C-order matching float64 storage");
        primal=static_cast<const double*>(seed.data());
        for(py::ssize_t j=0;j<columns;++j)if(!std::isfinite(primal[j]))
            throw py::value_error("coarse primal seed must be finite");
        // primal_start keeps this exact borrowed array alive through release.
    }
    const double* dual=nullptr;
    if(!dual_start.is_none()) {
        if(!primal || !py::isinstance<py::array>(dual_start))
            throw py::value_error("coarse dual seed requires a matching primal and float64 array");
        const auto seed=py::reinterpret_borrow<py::array>(dual_start);
        if(!seed.dtype().is(py::dtype::of<double>()) || seed.ndim()!=1 || seed.shape(0)!=m
                || !(seed.flags()&py::array::c_style)
                || reinterpret_cast<std::uintptr_t>(seed.data())%alignof(double))
            throw py::value_error("coarse dual seed requires aligned C-order matching float64 storage");
        dual=static_cast<const double*>(seed.data());
        for(py::ssize_t j=0;j<m;++j)if(!std::isfinite(dual[j]) || dual[j]<0.)
            throw py::value_error("coarse dual seed must be finite and nonnegative");
    }
    if(retained_bytes>=mk::sparse_wire::memory_limit)
        return py::make_tuple(false,py::array_t<double>(0),0);
    const auto page=native_page_size();
    if(page<=0)return py::make_tuple(false,py::array_t<double>(0),0);
    if(workspace_bytes%static_cast<std::uint64_t>(page))
        throw py::value_error("sparse coarse workspace budget must be page aligned");
    auto reserved=mk::sparse_wire::reserved_bytes(retained_bytes,m,z,columns,primal!=nullptr,page,dual!=nullptr);
    if(primal && !dual && reserved>=mk::sparse_wire::memory_limit) {
        primal=nullptr; // Keep the retained host charge and try only the original cold payload.
        reserved=mk::sparse_wire::reserved_bytes(retained_bytes,m,z,columns,false,page);
    }
    if(reserved>=mk::sparse_wire::memory_limit)
        return py::make_tuple(false,py::array_t<double>(0),0);
    const auto ptr=offsets.data(),index=indices.data();
    if(ptr[0] || ptr[m]!=z)throw py::value_error("invalid sparse coarse offsets");
    for(py::ssize_t j=0;j<m;++j) {
        if(ptr[j]<0 || ptr[j]>ptr[j+1] || ptr[j+1]>z)
            throw py::value_error("invalid sparse coarse offsets");
        if(!std::isfinite(rhs.data()[j]) || !std::isfinite(primal_atol.data()[j])
                || !std::isfinite(dual_atol.data()[j]) || primal_atol.data()[j]<0.
                || dual_atol.data()[j]<0.)throw py::value_error("invalid sparse coarse row data");
        std::int64_t previous=-1;
        for(auto k=ptr[j];k<ptr[j+1];++k) {
            if(index[k]<=previous || index[k]>=columns || !std::isfinite(values.data()[k]))
                throw py::value_error("invalid sparse coarse coefficient or column");
            previous=index[k];
        }
    }
    CoarseProposalLease lease;
    if(!lease.held)return py::make_tuple(false,py::array_t<double>(0),0);
    py::array_t<double> multipliers(m);
    std::uint64_t outer=0;bool proposed=false;
    const auto data=values.data(),h=rhs.data(),pi=primal_atol.data(),alpha=dual_atol.data();
    auto output=multipliers.mutable_data();
    {
        py::gil_scoped_release release;
        proposed=mk::coarse_qp_proposal(ptr,index,data,static_cast<int>(m),
            static_cast<int>(columns),static_cast<std::uint64_t>(z),h,
            pi,alpha,retained_bytes,outer,output,primal,dual,workspace_bytes,persistent);
    }
    return py::make_tuple(proposed,multipliers,outer);
}

// Independent components retain original operands; optional starts stay
// borrowed from their 8/9/10-argument tuples until the one bounded child exits.
static py::tuple coarse_projection_batch(const py::tuple& packets,
                    std::uint64_t aggregate_retained_bytes,std::uint64_t workspace_bytes,bool persistent) {
    const auto declined=[](){return py::make_tuple(false,py::tuple(0),py::tuple(0));};
    if(workspace_bytes<mk::sparse_wire::memory_limit || workspace_bytes>mk::sparse_wire::workspace_ceiling)
        throw py::value_error("invalid sparse coarse workspace budget");
    const auto count=packets.size();
    if(!count || count>static_cast<py::size_t>(std::numeric_limits<int>::max()))
        throw py::value_error("invalid coarse batch component count");
    const auto page=native_page_size();
    if(page<=0)return declined();
    if(workspace_bytes%static_cast<std::uint64_t>(page))
        throw py::value_error("sparse coarse workspace budget must be page aligned");
    if(aggregate_retained_bytes>=mk::sparse_wire::memory_limit)return declined();
    // Fixed per-component views/tuple/array-header storage is covered by the
    // coordinator's conservative 4096-byte metadata allowance per original row.
    static_assert(sizeof(mk::CoarseBatchComponent)+sizeof(mk::sparse_wire::BatchComponent)+256<4096,
                  "coarse batch metadata exceeds admitted allowance");
    if(mk::sparse_wire::mul(4096,count)>aggregate_retained_bytes)return declined();
    CoarseProposalLease lease;
    if(!lease.held)return declined();
    std::vector<mk::CoarseBatchComponent> components;components.reserve(count);
    auto input_bytes=mk::sparse_wire::add(sizeof(mk::sparse_wire::BatchInput),
                            mk::sparse_wire::mul(sizeof(mk::sparse_wire::BatchComponent),count));
    std::uint64_t output_bytes=sizeof(mk::sparse_wire::BatchOutput),all_rows=0;
    auto array=[](const py::handle& object,bool integer) -> py::array {
        if(!py::isinstance<py::array>(object))throw py::value_error("coarse batch requires readonly array operands");
        auto a=py::reinterpret_borrow<py::array>(object);
        if(a.ndim()!=1 || !(a.flags()&py::array::c_style)
                || !a.dtype().is(integer ? py::dtype::of<std::int64_t>() : py::dtype::of<double>())
                || reinterpret_cast<std::uintptr_t>(a.data())%alignof(double))
            throw py::value_error("coarse batch requires aligned C-order exact array operands");
        return a;
    };
    for(py::size_t j=0;j<count;++j) {
        const auto packet=packets[j];
        if(!PyTuple_CheckExact(packet.ptr()) || py::len(packet)<8 || py::len(packet)>10)
            throw py::value_error("coarse batch requires cold, primal or paired argument tuples");
        const auto args=py::reinterpret_borrow<py::tuple>(packet);
        auto ptr_array=array(args[0],true),index_array=array(args[1],true),value_array=array(args[2],false);
        auto rhs_array=array(args[4],false),pi_array=array(args[5],false),alpha_array=array(args[6],false);
        if(!PyLong_CheckExact(args[3].ptr()) || !PyLong_CheckExact(args[7].ptr()))
            throw py::value_error("invalid coarse batch dimensions or retained bytes");
        const auto n=py::cast<std::uint64_t>(args[3]);
        const auto retained=py::cast<std::uint64_t>(args[7]);
        const auto m=static_cast<std::uint64_t>(rhs_array.size()),z=static_cast<std::uint64_t>(index_array.size());
        if(!m || !n || m>std::numeric_limits<int>::max() || n>std::numeric_limits<int>::max() || z>std::numeric_limits<int>::max()
                || ptr_array.size()!=static_cast<py::ssize_t>(m+1)
                || value_array.size()!=static_cast<py::ssize_t>(z)
                || pi_array.size()!=static_cast<py::ssize_t>(m) || alpha_array.size()!=static_cast<py::ssize_t>(m))
            throw py::value_error("invalid sparse coarse dimensions");
        const double* primal=nullptr;
        const double* dual=nullptr;
        if(args.size()>8) {
            const auto seed=array(args[8],false);
            if(seed.size()!=static_cast<py::ssize_t>(n))throw py::value_error("invalid coarse batch primal seed shape");
            primal=static_cast<const double*>(seed.data());
            for(std::uint64_t k=0;k<n;++k)if(!std::isfinite(primal[k]))
                throw py::value_error("coarse batch primal seed must be finite");
        }
        if(args.size()>9) {
            const auto seed=array(args[9],false);
            if(seed.size()!=static_cast<py::ssize_t>(m))throw py::value_error("invalid coarse batch dual seed shape");
            dual=static_cast<const double*>(seed.data());
            for(std::uint64_t k=0;k<m;++k)if(!std::isfinite(dual[k]) || dual[k]<0.)
                throw py::value_error("coarse batch dual seed must be finite and nonnegative");
        }
        if(retained>=mk::sparse_wire::memory_limit || retained>aggregate_retained_bytes)return declined();
        auto reserved=mk::sparse_wire::reserved_bytes(retained,m,z,n,primal!=nullptr,page,dual!=nullptr);
        if(primal && !dual && reserved>=mk::sparse_wire::memory_limit) {
            primal=nullptr; // Preserve optional prelaunch fallback, retaining its complete host charge.
            reserved=mk::sparse_wire::reserved_bytes(retained,m,z,n,false,page);
        }
        if(reserved>=mk::sparse_wire::memory_limit)return declined();
        const auto* ptr=static_cast<const std::int64_t*>(ptr_array.data());
        const auto* index=static_cast<const std::int64_t*>(index_array.data());
        const auto* values=static_cast<const double*>(value_array.data());
        const auto* rhs=static_cast<const double*>(rhs_array.data());
        const auto* pi=static_cast<const double*>(pi_array.data());
        const auto* alpha=static_cast<const double*>(alpha_array.data());
        if(ptr[0] || ptr[m]!=static_cast<std::int64_t>(z))throw py::value_error("invalid sparse coarse offsets");
        for(std::uint64_t r=0;r<m;++r) {
            if(ptr[r]<0 || ptr[r]>ptr[r+1] || ptr[r+1]>static_cast<std::int64_t>(z))
                throw py::value_error("invalid sparse coarse offsets");
            if(!std::isfinite(rhs[r]) || !std::isfinite(pi[r]) || !std::isfinite(alpha[r]) || pi[r]<0. || alpha[r]<0.)
                throw py::value_error("invalid sparse coarse row data");
            std::int64_t previous=-1;
            for(auto k=ptr[r];k<ptr[r+1];++k) {
                if(index[k]<=previous || index[k]>=static_cast<std::int64_t>(n) || !std::isfinite(values[k]))
                    throw py::value_error("invalid sparse coarse coefficient or column");
                previous=index[k];
            }
        }
        components.push_back({ptr,index,values,rhs,pi,alpha,m,n,z,retained,0,nullptr,primal,dual});
        all_rows=mk::sparse_wire::add(all_rows,m);
        input_bytes=mk::sparse_wire::add(input_bytes,mk::sparse_wire::input_bytes(m,z,primal ? n : 0,dual ? m : 0));
        output_bytes=mk::sparse_wire::add(output_bytes,mk::sparse_wire::output_bytes(m));
    }
    if(all_rows>std::numeric_limits<int>::max() || mk::sparse_wire::batch_reserved_bytes(aggregate_retained_bytes,
            input_bytes,output_bytes,all_rows,page)>=mk::sparse_wire::memory_limit)return declined();
    py::tuple multipliers(count),outer(count);
    for(py::size_t j=0;j<count;++j) {
        py::array_t<double> output(components[j].m);
        components[j].output=output.mutable_data();multipliers[j]=std::move(output);
    }
    bool proper=false;
    {
        py::gil_scoped_release release;
        proper=mk::coarse_qp_batch(components,aggregate_retained_bytes,workspace_bytes,persistent);
    }
    if(!proper)return declined();
    for(py::size_t j=0;j<count;++j)outer[j]=py::int_(components[j].outer);
    return py::make_tuple(true,std::move(multipliers),std::move(outer));
}

static py::tuple coarse_projection(const IndexArray& offsets,const IndexArray& indices,
                                  const Mutable& values,py::ssize_t columns,
                                  const Mutable& rhs,const Mutable& primal_atol,
                                  const Mutable& dual_atol,std::uint64_t retained_bytes,
                                  const py::object& primal_start,std::uint64_t workspace_bytes,bool persistent) {
    return coarse_projection_impl(offsets,indices,values,columns,rhs,primal_atol,dual_atol,
                                  retained_bytes,primal_start,py::none(),workspace_bytes,persistent);
}

static py::tuple coarse_projection_with_dual(const IndexArray& offsets,const IndexArray& indices,
                                  const Mutable& values,py::ssize_t columns,
                                  const Mutable& rhs,const Mutable& primal_atol,
                                  const Mutable& dual_atol,std::uint64_t retained_bytes,
                                  const py::object& primal_start,const py::object& dual_start,
                                  std::uint64_t workspace_bytes,bool persistent) {
    if(primal_start.is_none() || dual_start.is_none())
        throw py::value_error("coarse paired seeds require both primal and dual arrays");
    return coarse_projection_impl(offsets,indices,values,columns,rhs,primal_atol,dual_atol,
                                  retained_bytes,primal_start,dual_start,workspace_bytes,persistent);
}

PYBIND11_MODULE(_regncontrol_cpp,m) {
#if defined(__linux__)
    m.attr("coarse_worker_supported")=true;
#else
    m.attr("coarse_worker_supported")=false;
#endif
    mk::exact_cell_binding::bind(m);
    m.attr("SOURCE_SHA256")=REGNCONTROL_CPP_SOURCE_SHA256;
    m.def("set_threads",[](int n){g_threads=std::max(n,1);});
    mk::viscous_hourglass::bind(m);
    m.def("coarse_projection",&coarse_projection,py::arg("offsets").noconvert(),
          py::arg("indices").noconvert(),py::arg("values").noconvert(),py::arg("columns"),
          py::arg("rhs").noconvert(),py::arg("primal_atol").noconvert(),
          py::arg("dual_atol").noconvert(),py::arg("retained_bytes"),
          py::arg("primal_start")=py::none(),py::kw_only(),
          py::arg("workspace_bytes")=mk::sparse_wire::memory_limit,py::arg("persistent")=false);
    m.def("coarse_projection_with_dual",&coarse_projection_with_dual,py::arg("offsets").noconvert(),
          py::arg("indices").noconvert(),py::arg("values").noconvert(),py::arg("columns"),
          py::arg("rhs").noconvert(),py::arg("primal_atol").noconvert(),
          py::arg("dual_atol").noconvert(),py::arg("retained_bytes"),
          py::arg("primal_start"),py::arg("dual_start"),py::kw_only(),
          py::arg("workspace_bytes")=mk::sparse_wire::memory_limit,py::arg("persistent")=false);
    m.def("coarse_projection_batch",&coarse_projection_batch,
          py::arg("components").noconvert(),py::arg("aggregate_retained_bytes"),py::kw_only(),
          py::arg("workspace_bytes")=mk::sparse_wire::memory_limit,py::arg("persistent")=false);
    // (opt-in distortion.impulse.speed.coarse_persistent_worker): the route is a
    // per-call keyword (persistent=...) supplied by the calling bundle.
    m.def("coarse_worker_shutdown",[](){
        py::gil_scoped_release release;mk::coarse_worker_shutdown();});
    m.def("coarse_labels",&coarse_labels,py::arg("rows").noconvert(),
          py::arg("dofs").noconvert(),py::arg("order").noconvert(),
          py::arg("parent").noconvert(),py::arg("labels").noconvert());
    m.def("coarse_csr_fill",&coarse_csr_fill,py::arg("rows").noconvert(),
          py::arg("columns").noconvert(),py::arg("order").noconvert(),
          py::arg("indices").noconvert(),py::arg("weights").noconvert(),
          py::arg("ptr").noconvert(),py::arg("out_columns").noconvert(),
          py::arg("out_values").noconvert());
    py::class_<PreparedImpulse>(m,"PreparedImpulse")
        .def(py::init<I,I,A,A,A,A,I,size_t,py::list,A,A,double>())
        .def("sweep",&PreparedImpulse::sweep,py::arg("group"),py::arg("velocity").noconvert(),
             py::arg("lam").noconvert(),py::arg("relaxation"))
        .def("patch",&PreparedImpulse::patch,py::arg("velocity").noconvert(),py::arg("lam").noconvert())
        .def("check",&PreparedImpulse::check,py::arg("velocity").noconvert(),py::arg("lam").noconvert())
        .def("global_scales",&PreparedImpulse::global_scales)
        .def("row_product",&PreparedImpulse::row_product,py::arg("velocity").noconvert(),py::arg("output").noconvert())
        .def("gradient",&PreparedImpulse::gradient,py::arg("velocity").noconvert(),py::arg("output").noconvert())
        .def("transpose",&PreparedImpulse::transpose,py::arg("values").noconvert(),py::arg("output").noconvert());
    m.def("velocity_kick",&velocity_kick,py::arg("velocity").noconvert(),py::arg("acceleration").noconvert(),
          py::arg("free").noconvert(),py::arg("factor"));
    m.def("impulse_rows",&point_rows);
    m.def("cell_jacobians",&cell_jacobians);
    m.def("corner_candidates",&corner_candidates);
    m.def("impulse_preflight",&preflight);
    m.def("impulse_sweep",&sweep,py::arg("offsets"),py::arg("vertices"),py::arg("gradients"),py::arg("diagonal"),py::arg("target"),py::arg("group"),py::arg("velocity").noconvert(),py::arg("minv"),py::arg("lam").noconvert(),py::arg("relaxation")=1.);
    m.def("impulse_check",&check);
    m.def("impulse_patch_sweep",&patch_sweep,py::arg("offsets"),py::arg("vertices"),py::arg("gradients"),
          py::arg("diagonal"),py::arg("target"),py::arg("velocity").noconvert(),py::arg("minv"),py::arg("lam").noconvert());
    m.def("impulse_pair_sweep",&pair_sweep,py::arg("offsets"),py::arg("vertices"),py::arg("gradients"),
          py::arg("diagonal"),py::arg("target"),py::arg("group"),py::arg("owners"),py::arg("base_count"),
          py::arg("velocity").noconvert(),py::arg("minv"),py::arg("lam").noconvert());
    m.def("corner_force_pairs",&corner_force_pairs,py::arg("coords"),py::arg("signs"),py::arg("lengths"),
          py::arg("stiffness"),py::arg("activation"));
    m.def("barrier_fields",&barrier_fields);
    m.def("element_stiffness",&element_stiffness,py::arg("S"),py::arg("U"),py::arg("V"),
          py::arg("grad"),py::arg("vertices"),py::arg("gp2el"),py::arg("kap"),py::arg("mu"),
          py::arg("J"),py::arg("seq"),py::arg("pressure"),py::arg("mass"),py::arg("mask"),
          py::arg("activity"),py::arg("nv"),py::arg("hyper")=false,py::arg("j_comp")=.3,
          py::arg("thermal_bulk")=py::none());
    m.def("nodal_gradient_bound",&nodal_gradient_bound,py::arg("grad"),py::arg("vertices").noconvert(),
          py::arg("gp2el").noconvert(),py::arg("coefficient"),py::arg("n_vertices"),py::arg("transform")=py::none());
    m.def("geometric_points",&geometric_points,py::arg("velocity"),py::arg("vertices").noconvert(),
          py::arg("gp2el").noconvert(),py::arg("grad"),py::arg("cofactor"),py::arg("determinant"),
          py::arg("force_diagonal"),py::arg("constants"),py::arg("stretch"),py::arg("activity"),py::arg("mgp_diag"),
          py::arg("j_inv_min"),py::arg("rate_cap"),py::arg("b1"),py::arg("b2"),
          py::arg("strain_rate_c1")=0.,py::arg("strain_rate_c2")=0.,py::arg("with_damping")=false);
    m.def("nodal_gradient_bound_pair",&nodal_gradient_bound_pair,py::arg("grad"),py::arg("vertices").noconvert(),
          py::arg("gp2el").noconvert(),py::arg("coefficient"),py::arg("second"),py::arg("n_vertices"),
          py::arg("transform"));
    m.def("mass_scaled_maxima",&mass_scaled_maxima,py::arg("material"),py::arg("geometric"),py::arg("inverse"));
}
