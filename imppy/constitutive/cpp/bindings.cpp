// Batched Johnson-Cook law and return entries corresponding to
// imppy/constitutive/johnson_cook.py and plastic_return.py, plus local Jacobi decompositions
// (sym3.hpp). The loader's residual/orthogonality coupons cover only their
// explicitly tested entries; they are not a general LAPACK certification.
// Pointwise kernels run independently under the configured OpenMP team.
// The fused step also combines compensated work sums across element ranges.
// Erosion extrema preserve their value and first point index across teams.
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <atomic>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "element_operators.hpp"
#include "hypo.hpp"
#include "j2solve.hpp"
#include "jc.hpp"
#include "mult.hpp"
#include "sym3.hpp"
#include "kinematics.hpp"
#include "damage.hpp"
#include "erosion.hpp"
#include "table_force.hpp"
#include "thermoelastic.hpp"
#include "hypo_step.hpp"
#include "hypo_step_team.hpp"   // the chunked step and its lending binding

namespace py = pybind11;
static constexpr int READONLY_ARRAY_ALIGNMENT = py::detail::npy_api::NPY_ARRAY_ALIGNED_;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
using ArrL = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
using ArrB = py::array_t<bool, py::array::c_style | py::array::forcecast>;

static ArrL integer_indices(const py::object& obj, const char* name) {
    py::array a = py::array::ensure(obj);
    if (!a || (a.dtype().kind() != 'i' && a.dtype().kind() != 'u'))
        throw py::index_error(std::string(name) + ": expected an integer index array");
    // Reject unsigned overflow BEFORE forcecast can wrap a large id to a long.
    if (a.dtype().kind() == 'u') {
        auto u = py::cast<py::array_t<unsigned long long, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>>(a);
        for (py::ssize_t i = 0; i < u.size(); ++i)
            if (u.data()[i] > static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max()))
                throw py::index_error(std::string(name) + ": index exceeds long range");
    } else if (a.itemsize() > py::ssize_t(sizeof(std::int64_t))) {
        auto s = py::cast<py::array_t<long long, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>>(a);
        for (py::ssize_t i = 0; i < s.size(); ++i)
            if (s.data()[i] > std::numeric_limits<std::int64_t>::max() || s.data()[i] < std::numeric_limits<std::int64_t>::min())
                throw py::index_error(std::string(name) + ": index exceeds long range");
    }
    return py::cast<ArrL>(a);
}


// Entries operate only on this rank's local arrays; MPI belongs to the driver.

// Atomic because Python may configure another call while a kernel releases the GIL.
static std::atomic<int> g_threads{1};
static const std::int64_t CK_OMP_MIN = 1024;
static void set_threads(int n) { g_threads = n < 1 ? 1 : n; }
static int get_threads() { return g_threads; }

static size_t lanes_of(const Arr& a, const char* what) {
    if (a.ndim() != 1) throw std::invalid_argument(std::string(what) + ": expected a 1-d array");
    return size_t(a.shape(0));
}
static const double* same_lanes(const Arr& a, size_t n, const char* what) {
    if (lanes_of(a, what) != n) throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(n) + " lanes");
    return a.data();
}

static size_t mats3(const Arr& a, const char* what) {
    if (a.ndim() != 3 || a.shape(1) != 3 || a.shape(2) != 3) throw std::invalid_argument(std::string(what) + ": expected shape (n, 3, 3)");
    return size_t(a.shape(0));
}
static const double* same_mats3(const Arr& a, size_t n, const char* what) {
    if (mats3(a, what) != n) throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(n) + " matrices");
    return a.data();
}
static py::array_t<double> mats3_out(size_t n) { return py::array_t<double>({py::ssize_t(n), py::ssize_t(3), py::ssize_t(3)}); }

struct ByteSpan { const char* lo; size_t bytes; };
static ByteSpan byte_span(const py::array& array) {
    return {reinterpret_cast<const char*>(array.data()), size_t(array.nbytes())};
}
static py::array original_array(py::handle object, const char* error) {
    auto array=py::isinstance<py::array>(object) ? py::reinterpret_borrow<py::array>(object)
                                               : py::array::ensure(object);
    if (!array) throw std::invalid_argument(error);
    return array;
}
static bool spans_overlap(const ByteSpan& a, const ByteSpan& b) {
    return a.bytes && b.bytes && a.lo < b.lo + b.bytes && b.lo < a.lo + a.bytes;
}
template <class T>
static T* own_storage(const py::object& obj, std::vector<py::array>& keep, py::ssize_t rows, size_t n, const char* what) {
    // the caller's own C-contiguous, writable array of exactly this dtype and shape, never a converted copy
    if (!py::isinstance<py::array_t<T>>(obj))
        throw std::invalid_argument(std::string(what) + ": expected an array of the exact dtype");
    auto a = py::cast<py::array_t<T>>(obj);
    const bool shape_ok = rows ? (a.ndim() == 2 && a.shape(0) == rows && size_t(a.shape(1)) == n)
                               : (a.ndim() == 1 && size_t(a.shape(0)) == n);
    if (a.ptr() != obj.ptr() || !(a.flags() & py::array::c_style) || !a.writeable() || !shape_ok)
        throw std::invalid_argument(std::string(what) + ": expected the caller's writable C-contiguous array of shape ("
                                    + (rows ? std::to_string(rows) + ", " : std::string()) + std::to_string(n) + ")");
    if (a.size() && reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T))
        throw std::invalid_argument(std::string(what) + ": mutable storage must be aligned");
    keep.push_back(a);
    return a.mutable_data();
}

// Reusable outputs must not overwrite one another or any caller input,
// including a strided original that forcecast copied before this boundary.
static void check_scratch_aliases(const std::vector<py::array>& scratch,
                                 std::initializer_list<py::handle> originals) {
    std::vector<ByteSpan> spans;
    for (const auto& a:scratch) spans.push_back(byte_span(a));
    for (size_t i=0;i<spans.size();++i) for (size_t j=i+1;j<spans.size();++j)
        if (spans_overlap(spans[i],spans[j])) throw std::invalid_argument("multiplicative scratch arrays overlap");
    py::object shares=py::none();
    for (const auto& original:originals) {
        if (original.is_none()) continue;
        const auto a=original_array(original,"multiplicative update: expected an array-like input");
        if (a.flags() & py::array::c_style) {
            const auto input=byte_span(a);
            for (const auto& output:spans)
                if (spans_overlap(output,input)) throw std::invalid_argument("multiplicative scratch overlaps an input");
        } else {
            if (shares.is_none()) shares=py::module_::import("numpy").attr("shares_memory");
            for (const auto& output:scratch)
                if (py::cast<bool>(shares(output,a))) throw std::invalid_argument("multiplicative scratch overlaps an input");
        }
    }
}

template<class T>
static py::array_t<T> scratch_row(py::handle owner,T* data,size_t n,py::ssize_t rows=0) {
    if (rows) {
        const std::vector<py::ssize_t> shape{rows,py::ssize_t(n)};
        if (data) return py::array_t<T>(shape,{py::ssize_t(n*sizeof(T)),py::ssize_t(sizeof(T))},data,owner);
        return py::array_t<T>(shape);
    }
    const std::vector<py::ssize_t> shape{py::ssize_t(n)};
    if (data) return py::array_t<T>(shape,{py::ssize_t(sizeof(T))},data,owner);
    return py::array_t<T>(shape);
}

// Keep present inputs alive through released-GIL work. An absent input owns
// no NumPy placeholder; supplied empty arrays are still present inputs.
static std::optional<Arr> optional_array(const py::object& object) {
    if (object.is_none()) return std::nullopt;
    return py::cast<Arr>(object);
}

static const double* temperature_lanes(const Arr& a, size_t n) {
    const double* values = same_lanes(a, n, "theta_star");
    for (size_t i=0; i<n; ++i)
        if (!std::isfinite(values[i]) || values[i]<0.0 || values[i]>1.0)
            throw std::invalid_argument("theta_star must be finite in [0, 1]");
    return values;
}

// Borrow the common strength columns in their validation order. The binding
// arguments retain ownership; no conversion, allocation or material arithmetic.
static std::array<const double*, 5> strength_lanes(size_t size, const Arr& A, const Arr& B,
                                                 const Arr& nn, const Arr& C, const Arr& cap) {
    return {same_lanes(A, size, "A"), same_lanes(B, size, "B"), same_lanes(nn, size, "n"),
            same_lanes(C, size, "C"), same_lanes(cap, size, "cap")};
}

// Keep any converted temperature array alive until the released-GIL work ends.
// Presence is separate from the data pointer: an empty batch can still supply it.
struct TemperatureLanes {
    const std::optional<Arr> owner;
    const bool present;
    const double* const data;

    TemperatureLanes(const py::object& theta, size_t size)
        : owner(optional_array(theta)), present(owner.has_value()),
          data(present ? temperature_lanes(*owner, size) : nullptr) {}
};

// jc_sigma(ep, ln_eps or None, A, B, n, C, cap, m, theta): lane strength (reference: johnson_cook.jc_sigma_vec).
// theta=None is athermal; otherwise the homologous temperature factor is applied.
py::array_t<double> jc_sigma_py(const Arr& ep, const py::object& ln_eps, const Arr& A, const Arr& B, const Arr& nn,
                                const Arr& C, const Arr& cap, const py::object& mm, const py::object& theta) {
    const size_t n = lanes_of(ep, "ep");
    const double* pe = ep.data();
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const bool has_ln = !ln_eps.is_none();
    const auto ln = optional_array(ln_eps);
    const double* pl = has_ln ? same_lanes(*ln, n, "ln_eps") : nullptr;
    // theta and m are OPTIONAL: absent means an athermal lane, and then the
    // thermal factor is one whatever m is -- the reference's contract exactly.
    const TemperatureLanes thermal(theta, n);
    const bool has_m = !mm.is_none();
    const auto mma = optional_array(mm);
    const double* pm = has_m ? same_lanes(*mma, n, "m") : nullptr;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++)
            po[i] = jc::sigma(pe[i], has_ln, has_ln ? pl[i] : 0.0, thermal.present, thermal.present ? thermal.data[i] : 0.0,
                              pA[i], pB[i], pn[i], pC[i], pm ? pm[i] : 0.0, pcap[i]);
    }
    return out;
}

py::array_t<double> jc_dsigma_py(const Arr& ep, const Arr& B, const Arr& nn, const Arr& cap) {
    const size_t n = lanes_of(ep, "ep");
    const double *pe = ep.data(), *pB = same_lanes(B, n, "B"), *pn = same_lanes(nn, n, "n"), *pcap = same_lanes(cap, n, "cap");
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = jc::dsigma(pe[i], pB[i], pn[i], pcap[i]);
    }
    return out;
}

py::array_t<double> jc_plastic_work_py(const Arr& ep_old, const Arr& dep, const py::object& ln_eps, const Arr& A,
                                       const Arr& B, const Arr& nn, const Arr& C, const Arr& cap,
                                       const py::object& mm, const py::object& theta) {
    const size_t n = lanes_of(ep_old, "ep_old");
    const double *pe = ep_old.data(), *pd = same_lanes(dep, n, "dep");
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const bool has_ln = !ln_eps.is_none();
    const auto ln = optional_array(ln_eps);
    const double* pl = has_ln ? same_lanes(*ln, n, "ln_eps") : nullptr;
    // theta and m are OPTIONAL: absent means an athermal lane, and then the
    // thermal factor is one whatever m is -- the reference's contract exactly.
    const TemperatureLanes thermal(theta, n);
    const bool has_m = !mm.is_none();
    const auto mma = optional_array(mm);
    const double* pm = has_m ? same_lanes(*mma, n, "m") : nullptr;
    for (size_t i = 0; i < n; ++i)
        if (pn[i] <= -1.0 || pcap[i] <= 0.0)
            throw std::invalid_argument("JC work integral requires n > -1 and cap > 0");
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++)
            po[i] = jc::plast_work(pe[i], pd[i], has_ln, has_ln ? pl[i] : 0.0, thermal.present, thermal.present ? thermal.data[i] : 0.0,
                                     pA[i], pB[i], pn[i], pC[i], pm ? pm[i] : 0.0, pcap[i]);
    }
    return out;
}

py::array_t<double> jc_ln_rate_py(const Arr& g, double dt, const Arr& epsdot0) {
    const size_t n = lanes_of(g, "g");
    const double *pg = g.data(), *pe = same_lanes(epsdot0, n, "epsdot0");
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = jc::ln_rate(pg[i], dt, pe[i]);
    }
    return out;
}

// eigh3(A (n,3,3) symmetric) -> (w (n,3) ascending, V (n,3,3) columns)
py::object eigh3_py(const Arr& A, int sweeps) {
    const size_t n = mats3(A, "A");
    if (sweeps < 1 || sweeps > 64) throw std::invalid_argument("sweeps must be in [1, 64]");
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> w({nn, py::ssize_t(3)}), V({nn, py::ssize_t(3), py::ssize_t(3)});
    const double* pa = A.data(); double* pw = w.mutable_data(); double* pv = V.mutable_data();
    std::vector<unsigned char> converged(n);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t first = 0; first < n; first+=4) {
            if(n-first>=4) {
                double values[4][3],vectors[4][9];
                const unsigned mask=sym3::eigh4(reinterpret_cast<const double(*)[9]>(pa+9*first),sweeps,values,vectors);
                for(int lane=0;lane<4;++lane) {
                    std::copy_n(values[lane],3,pw+3*(first+lane));
                    std::copy_n(vectors[lane],9,pv+9*(first+lane));
                    converged[first+lane]=bool(mask&(1u<<lane));
                }
            } else for(size_t i=first;i<n;++i)
                converged[i]=sym3::eigh(pa+9*i,sweeps,pw+3*i,pv+9*i);
        }
    }
    if(std::find(converged.begin(),converged.end(),0)!=converged.end())
        throw std::invalid_argument("symmetric eigensolver did not converge to finite eigenpairs");
    return py::make_tuple(w, V);
}

// svd3(F (n,3,3)) -> (U (n,3,3), S (n,3) descending, Vt (n,3,3)): numpy's shapes and order
py::object svd3_py(const Arr& F, int sweeps) {
    const size_t n = mats3(F, "F");
    if (sweeps < 1 || sweeps > 64) throw std::invalid_argument("sweeps must be in [1, 64]");
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> U({nn, py::ssize_t(3), py::ssize_t(3)}), S({nn, py::ssize_t(3)}), Vt({nn, py::ssize_t(3), py::ssize_t(3)});
    const double* pf = F.data(); double* pu = U.mutable_data(); double* ps = S.mutable_data(); double* pvt = Vt.mutable_data();
    std::int64_t n_fail=0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_fail) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) {
            double Vm[9];
            if(!sym3::svd(pf + 9 * i, sweeps, pu + 9 * i, ps + 3 * i, Vm)) ++n_fail;
            for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) pvt[9 * i + 3 * r + c] = Vm[3 * c + r];
        }
    }
    if(n_fail) throw std::invalid_argument("svd3: decomposition did not converge to finite orthogonal factors on " + std::to_string(n_fail) + " lane(s)");
    return py::make_tuple(U, S, Vt);
}


// ---------------------------------------------------------------------------
// Element-local means, volumetric update, determinants and polar factors.
// Each
// element's block [offsets[e], offsets[e+1]) is one lane, so a partition by
// element ranges keeps every reduction local.
// ---------------------------------------------------------------------------
using Elements = elem::Blocks;
static Elements elements_of(const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& offsets,
                            const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& counts, size_t n_pt) {
    if (offsets.ndim() != 1 || counts.ndim() != 1 || offsets.shape(0) != counts.shape(0) + 1)
        throw std::invalid_argument("offsets (E+1,) and counts (E,) expected");
    Elements E{size_t(counts.shape(0)), n_pt, offsets.data(), counts.data()};
    if (E.off[0] != 0 || E.off[E.n_el] < 0 || size_t(E.off[E.n_el]) != n_pt)
        throw std::invalid_argument("offsets must cover every point from zero");
    for (size_t e = 0; e < E.n_el; e++)
        if (E.off[e] < 0 || E.off[e + 1] < E.off[e] || size_t(E.off[e + 1]) > n_pt ||
            E.cnt[e] < 1 || E.off[e + 1] - E.off[e] != E.cnt[e])
            throw std::invalid_argument("counts must equal the block lengths, all positive");
    return E;
}
// element_mean: positive-total-weight mean, repeated to the points
py::array_t<double> element_mean_py(const Arr& values, const Arr& weights, const py::object& offsets_obj, const py::object& counts_obj) {
    const size_t n = lanes_of(values, "values");
    const double *pv = values.data(), *pw = same_lanes(weights, n, "weights");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    size_t e_lo = 0, e_hi = E.n_el;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    std::int64_t first_zero = std::int64_t(E.n_el);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(min:first_zero) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            if (elem::mean(pv,pw,E.off[e],E.off[e+1],po) && std::int64_t(e)<first_zero) first_zero=std::int64_t(e);
    }
    if (first_zero < std::int64_t(E.n_el))
        throw std::invalid_argument("block mean: element " + std::to_string(first_zero) + " has zero total weight");
    return out;
}


// element_mean_J(J, weights, offsets, counts, j_min): NaN on every point of an element with any bad point
py::array_t<double> element_mean_J_py(const Arr& J, const Arr& weights, const py::object& offsets_obj, const py::object& counts_obj, double j_min) {
    const size_t n = lanes_of(J, "J");
    const double *pj = J.data(), *pw = same_lanes(weights, n, "weights");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    size_t e_lo = 0, e_hi = E.n_el;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    std::int64_t first_zero = std::int64_t(E.n_el);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(min:first_zero) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            if (elem::mean_J(pj,pw,E.off[e],E.off[e+1],j_min,po) && std::int64_t(e)<first_zero) first_zero=std::int64_t(e);
    }
    if (first_zero < std::int64_t(E.n_el))
        throw std::invalid_argument("block mean: element " + std::to_string(first_zero) + " has zero total weight");
    return out;
}


// Native tuple order maps to HypoVolumetric: volumetric_strain_increment,
// bulk_modulus, mean_stress_increment, p and n_clamp (hypo_return.py).
py::object hypo_volumetric_py(const Arr& trD_dt, const Arr& w_bbar, const py::object& offsets_obj, const py::object& counts_obj, const Arr& kappa,
                              const Arr& p, const Arr& p_bound, const py::object& thermal_dvol) {
    const size_t n = lanes_of(trD_dt, "trD_dt");
    const double *pt = trD_dt.data(), *pw = same_lanes(w_bbar, n, "w_bbar"), *pk = same_lanes(kappa, n, "kappa"),
                 *pp = same_lanes(p, n, "p"), *pb = same_lanes(p_bound, n, "p_bound");
    // Optional reference-only strain subtraction before the B-bar mean.
    // Production Level 2 publishes its state-based committed thermal hydrostat.
    const bool has_dv = !thermal_dvol.is_none();
    const auto dva = optional_array(thermal_dvol);
    const double* pdv = has_dv ? same_lanes(*dva, n, "thermal_dvol") : nullptr;
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    size_t e_lo = 0, e_hi = E.n_el, p_lo = 0, p_hi = n;
    // Mean admission is serial and private: invalid weights/products cannot
    // throw from the following unprotected OpenMP loops or publish pressure.
    std::vector<double> means(E.n_el);
    for(size_t e=e_lo;e<e_hi;++e)
        means[e]=hypo::volumetric_mean(pt,pw,E.off[e],E.off[e+1],pdv);
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> trD_bar{nn}, K_eff{nn}, incr{nn}, p_new{nn};
    double *ptb = trD_bar.mutable_data(), *pK = K_eff.mutable_data(), *pi = incr.mutable_data(), *pn = p_new.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            for(std::int64_t k=E.off[e];k<E.off[e+1];++k) ptb[k]=means[e];
    }
    std::int64_t n_clamp = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_clamp) if (std::int64_t(p_hi - p_lo) >= CK_OMP_MIN)
        for (size_t i = p_lo; i < p_hi; i++)
            n_clamp += hypo::volumetric_lane(i,pk,pp,pb,ptb,pK,pi,pn);
    }
    return py::make_tuple(trD_bar, K_eff, incr, p_new, n_clamp);
}

// Closed-form and LU determinants have deliberately distinct arithmetic contracts.
py::array_t<double> det3_closed_py(const Arr& A) {
    const size_t n = mats3(A, "A");
    const double* pa = A.data();
    py::array_t<double> out{py::ssize_t(n)}; double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = mult::det3_closed_m(pa + 9 * i);
    }
    return out;
}
py::array_t<double> det3_lu_py(const Arr& A) {
    const size_t n = mats3(A, "A");
    const double* pa = A.data();
    py::array_t<double> out{py::ssize_t(n)}; double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = kin::det3_lu(pa + 9 * i);
    }
    return out;
}


// polar3(F) -> (R, S descending, J, U raw, Vt): R = U V^T from our SVD with the driver's handedness
// rule (det R < 0: the last column of U is negated and R re-formed), J = det F in the closed form
// (mult::det3_closed_m; the Python reference's determinant3, bit-exact), U as the SVD returned it (the caches
// keep the raw factors) and Vt. v_start (optional, (n, 3, 3)): the previous decomposition's Vt per lane, a start
// for the Jacobi sweeps; any orthogonal start converges to the same decomposition, a close one sooner.
py::object polar3_py(const Arr& F, int sweeps, py::object v_start) {
    const size_t n = mats3(F, "F");
    if (sweeps < 1 || sweeps > 64) throw std::invalid_argument("sweeps must be in [1, 64]");
    const py::ssize_t nn = py::ssize_t(n);
    const bool has_v0 = !v_start.is_none();
    Arr v0 = has_v0 ? py::cast<Arr>(v_start) : Arr(py::ssize_t(0));
    if (has_v0 && (v0.ndim() != 3 || size_t(v0.shape(0)) != n || v0.shape(1) != 3 || v0.shape(2) != 3))
        throw std::invalid_argument("v_start: expected the shape of F");
    const double* pv0 = has_v0 ? v0.data() : nullptr;
    py::array_t<double> R({nn, py::ssize_t(3), py::ssize_t(3)}), S({nn, py::ssize_t(3)}), J{nn};
    py::array_t<double> Uo({nn, py::ssize_t(3), py::ssize_t(3)}), Vto({nn, py::ssize_t(3), py::ssize_t(3)});
    const double* pf = F.data(); double* pr = R.mutable_data(); double* ps = S.mutable_data(); double* pj = J.mutable_data();
    // Match np.linalg.svd's refusal of nonfinite input before the local SVD.
    // Rank agreement and per-point recovery belong to the Python owner.
    std::int64_t n_nonfinite = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_nonfinite) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) { bool ok = true; for (int k = 0; k < 9; k++) ok = ok && std::isfinite(pf[9 * i + k]); if (!ok) n_nonfinite++; }
    }
    if (n_nonfinite > 0) throw std::domain_error("polar3: non-finite F on " + std::to_string(n_nonfinite) + " lane(s)");
    double* pu = Uo.mutable_data(); double* pvt = Vto.mutable_data();
    std::int64_t n_fail=0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_fail) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i+=4)
            n_fail+=kin::polar_block(pf+9*i,std::min(size_t(4),n-i),sweeps,pr+9*i,ps+3*i,pj+i,pu+9*i,pvt+9*i,
                             pv0 ? pv0+9*i : nullptr);
    }
    if(n_fail) throw std::invalid_argument("polar3: decomposition did not converge to finite orthogonal factors on " + std::to_string(n_fail) + " lane(s)");
    return py::make_tuple(R, S, J, Uo, Vto);
}

// ---------------------------------------------------------------------------
// Multiplicative-path lane helpers (mult.hpp), batched over (m, 3) arrays.
// Exact Python/native agreement additionally depends on NumPy's host/build
// reduction and transcendental-function dispatch.
// ---------------------------------------------------------------------------
static size_t rows3(const Arr& a, const char* what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument(std::string(what) + ": expected shape (m, 3)");
    return size_t(a.shape(0));
}
py::object mult_principal_stress_py(const Arr& e, const Arr& mu) {
    const size_t m = rows3(e, "e"); const double* pe = e.data(); const double* pmu = same_lanes(mu, m, "mu");
    const py::ssize_t mm = py::ssize_t(m);
    py::array_t<double> lam2({mm, py::ssize_t(3)}), ibar{mm}, s({mm, py::ssize_t(3)}), q{mm};
    double *pl = lam2.mutable_data(), *pi = ibar.mutable_data(), *ps = s.mutable_data(), *pq = q.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t i = 0; i < m; i++) mult::principal_stress(pe + 3 * i, pmu[i], pl + 3 * i, pi[i], ps + 3 * i, pq[i]);
    }
    return py::make_tuple(lam2, ibar, s, q);
}
py::array_t<double> mult_q_of_py(const Arr& h, const Arr& e, const Arr& N, const Arr& mu, const Arr& J) {
    const size_t m = rows3(e, "e"); const double *ph = same_lanes(h, m, "h"), *pe = e.data(), *pmu = same_lanes(mu, m, "mu"), *pJ = same_lanes(J, m, "J");
    if (rows3(N, "N") != m) throw std::invalid_argument("N: expected (m, 3)");
    const double* pN = N.data();
    py::array_t<double> out{py::ssize_t(m)}; double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t i = 0; i < m; i++) po[i] = mult::q_of(ph[i], pe + 3 * i, pN + 3 * i, pmu[i], pJ[i]);
    }
    return out;
}
py::array_t<double> mult_dq_of_py(const Arr& h, const Arr& e, const Arr& N, const Arr& mu, const Arr& J) {
    const size_t m = rows3(e, "e"); const double *ph = same_lanes(h, m, "h"), *pe = e.data(), *pmu = same_lanes(mu, m, "mu"), *pJ = same_lanes(J, m, "J");
    if (rows3(N, "N") != m) throw std::invalid_argument("N: expected (m, 3)");
    const double* pN = N.data();
    py::array_t<double> out{py::ssize_t(m)}; double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t i = 0; i < m; i++) po[i] = mult::dq_of(ph[i], pe + 3 * i, pN + 3 * i, pmu[i], pJ[i]);
    }
    return out;
}
py::object mult_ray_minimiser_py(const Arr& e, const Arr& N, const Arr& mu, const Arr& J, const Arr& g_ray) {
    const size_t m = rows3(e, "e"); const double *pe = e.data(), *pmu = same_lanes(mu, m, "mu"), *pJ = same_lanes(J, m, "J"), *pg = same_lanes(g_ray, m, "g_ray");
    if (rows3(N, "N") != m) throw std::invalid_argument("N: expected (m, 3)");
    const double* pN = N.data();
    py::array_t<double> h{py::ssize_t(m)}; py::array_t<bool> valid{py::ssize_t(m)};
    double* ph = h.mutable_data(); bool* pv = valid.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t i = 0; i < m; i++) { bool v; mult::ray_minimiser(pe + 3 * i, pN + 3 * i, pmu[i], pJ[i], pg[i], ph[i], v); pv[i] = v; }
    }
    return py::make_tuple(h, valid);
}
py::object mult_volumetric_py(const Arr& kappa, const Arr& Jv, double j_c) {
    const size_t m = lanes_of(kappa, "kappa"); const double *pk = kappa.data(), *pJ = same_lanes(Jv, m, "Jv");
    py::array_t<double> p{py::ssize_t(m)}, U{py::ssize_t(m)}; py::array_t<bool> below{py::ssize_t(m)};
    double *pp = p.mutable_data(), *pU = U.mutable_data(); bool* pb = below.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t i = 0; i < m; i++) { bool b; mult::volumetric(pk[i], pJ[i], j_c, pp[i], pU[i], b); pb[i] = b; }
    }
    return py::make_tuple(p, U, below);
}
py::array_t<double> mult_trial_metric_py(const Arr& F, const Arr& C, const Arr& J_kin) {
    if (F.ndim() != 3 || F.shape(1) != 3 || F.shape(2) != 3 || C.ndim() != 3 || C.shape(1) != 3 || C.shape(2) != 3 || C.shape(0) != F.shape(0))
        throw std::invalid_argument("F, C: expected shapes (n, 3, 3)");
    const size_t n = size_t(F.shape(0)); const double *pf = F.data(), *pc = C.data(), *pJ = same_lanes(J_kin, n, "J_kin");
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> out({nn, py::ssize_t(3), py::ssize_t(3)}); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) mult::trial_metric(pf + 9 * i, pc + 9 * i, pJ[i], po + 9 * i);
    }
    return out;
}
py::array_t<double> mult_assemble_stress_py(const Arr& Q, const Arr& s, const Arr& J) {
    const size_t n = mats3(Q, "Q");
    if (rows3(s, "s") != n) throw std::invalid_argument("s: expected (n, 3)");
    const double *pq = Q.data(), *ps = s.data(), *pJ = same_lanes(J, n, "J");
    const py::ssize_t nn = py::ssize_t(n);
    py::array_t<double> out({nn, py::ssize_t(3), py::ssize_t(3)}); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) mult::assemble_stress(pq + 9 * i, ps + 3 * i, pJ[i], po + 9 * i);
    }
    return out;
}


// ---------------------------------------------------------------------------
// Per-lane linear consistency solve and complete hypoelastic return.
// ---------------------------------------------------------------------------
py::array_t<double> solve_j2_linear_py(const Arr& q0, const Arr& k0, const Arr& gmax, const Arr& ep, const Arr& y0, double dt,
                                       const Arr& A, const Arr& B, const Arr& nn, const Arr& C, const Arr& cap, const Arr& epsdot0,
                                       bool use_rate, const py::object& g_offset) {
    const size_t n = lanes_of(q0, "q0");
    const double *pq = q0.data(), *pk = same_lanes(k0, n, "k0"), *pg = same_lanes(gmax, n, "gmax"), *pe = same_lanes(ep, n, "ep"),
                 *py0 = same_lanes(y0, n, "y0");
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const double* pe0 = same_lanes(epsdot0, n, "epsdot0");
    const bool has_off = !g_offset.is_none();
    const auto off = optional_array(g_offset);
    const double* po = has_off ? same_lanes(*off, n, "g_offset") : nullptr;
    py::array_t<double> out{py::ssize_t(n)}; double* pout = out.mutable_data();
    std::int64_t n_fail = 0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_fail) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) {
            j2::Lane L{pq[i], pk[i], pg[i], pe[i], py0[i], dt, pA[i], pB[i], pn[i], use_rate ? pC[i] : 0.0, pcap[i], pe0[i], use_rate, has_off, has_off ? po[i] : 0.0};
            j2::Result r = j2::solve_linear(L);
            pout[i] = r.g;
            if (r.failed) n_fail += 1;
        }
    }
    if (n_fail) throw std::runtime_error(j2::failure_message(n_fail));
    return out;
}

// hypo_return on arrays: the outputs of imppy/constitutive/hypo_return.HypoReturn as arrays (the wrapper builds the dataclass)
py::object hypo_return_py(const Arr& s_trial, const Arr& seq, const Arr& eqp, const Arr& mu,
                          const py::array_t<bool, py::array::c_style | py::array::forcecast>& allow,
                          const py::array_t<bool, py::array::c_style | py::array::forcecast>& active,
                          double dt, bool use_rate, const Arr& A, const Arr& B, const Arr& nn, const Arr& C, const Arr& cap, const Arr& epsdot0,
                          const Arr& mm, const py::object& theta) {
    const size_t n = lanes_of(seq, "seq");
    if(!(std::isfinite(dt) && dt>0.)) throw std::invalid_argument("hypo_return: dt must be finite and positive");
    // Validate rank-local inputs before entering the OpenMP loop.
    if (s_trial.ndim() != 2 || s_trial.shape(0) != 6 || size_t(s_trial.shape(1)) != n) throw std::invalid_argument("s_trial: expected shape (6, n)");
    if (allow.ndim() != 1 || size_t(allow.shape(0)) != n || active.ndim() != 1 || size_t(active.shape(0)) != n) throw std::invalid_argument("allow, active: expected (n,) bool");
    const double *pst = s_trial.data(), *pseq = seq.data(), *peqp = same_lanes(eqp, n, "eqp"), *pmu = same_lanes(mu, n, "mu");
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const double* pe0 = same_lanes(epsdot0, n, "epsdot0");
    const bool* pal = allow.data(); const bool* pac = active.data();
    const double* pmm = same_lanes(mm, n, "m");
    const TemperatureLanes thermal(theta, n);
    hypo::Card card{pA, pB, pn, pC, pcap, pe0, pmm, thermal.data};
    const py::ssize_t nn_ = py::ssize_t(n);
    py::array_t<double> seq_o{nn_}, eqp_o{nn_}, scale_o{nn_}, scale_pre{nn_}, dep_o{nn_}, work_o{nn_}, yield_o{nn_};
    py::array_t<double> s_new({py::ssize_t(6), nn_});
    py::array_t<bool> mask_o{nn_};
    py::array_t<std::int64_t> ev_o({nn_, py::ssize_t(2)});      // per lane: [non-finite ep_new; sanitise bits 1 scale, 2 eqp]
    hypo::Out out{seq_o.mutable_data(), eqp_o.mutable_data(), scale_o.mutable_data(), scale_pre.mutable_data(), dep_o.mutable_data(),
                  work_o.mutable_data(), yield_o.mutable_data(), s_new.mutable_data(), mask_o.mutable_data(), ev_o.mutable_data()};
    std::int64_t n_fail = 0; double max_dep = 0.0; bool dep_nan = false, invalid_mu = false;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_fail) reduction(max:max_dep) reduction(|:dep_nan,invalid_mu) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) {
            if(!(std::isfinite(pmu[i]) && pmu[i]>0.)) { invalid_mu=true; continue; }
            bool failed = false; double dep_i = 0.0;
            hypo::lane_return(i, pseq, peqp, pmu, pal, card, dt, use_rate, out, failed, dep_i);
            if (failed) n_fail += 1;
            if (std::isnan(dep_i)) dep_nan = true;
            else if (dep_i > max_dep) max_dep = dep_i;
        }
    }
    if(invalid_mu) throw std::invalid_argument("hypo_return: mu must be finite and positive");
    if (n_fail) throw std::runtime_error(j2::failure_message(n_fail));
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++)
            hypo::lane_finish(i, n, pst, pac, out);
    }
    if (dep_nan) max_dep = NAN;
    return py::make_tuple(seq_o, eqp_o, scale_o, scale_pre, dep_o, work_o, s_new, mask_o, yield_o, max_dep, ev_o);
}


// ---------------------------------------------------------------------------
// multiplicative_update returns full-lane arrays; the wrapper slices the
// plastic set. eig_w/eig_Q/Finv are optional reference-decomposition inputs;
// no shipped runtime supplies them.
// The tuple keeps its field order. Disabled tensor/release outputs are None.
// Private scratch borrows stress/evidence rows and returns substep/lag scalars
// instead of their full arrays. Metric and split energies always stay fresh.
// ---------------------------------------------------------------------------
py::object multiplicative_update_py(const py::object& F_obj, const py::object& cp_obj, const py::object& eqp_obj, double dt,
                                    const py::object& mu_obj, const py::object& kappa_obj,
                                    const py::object& A_obj, const py::object& B_obj, const py::object& nn_obj, const py::object& C_obj,
                                    const py::object& cap_obj, const py::object& epsdot0_obj, bool use_rate,
                                    const py::object& allow_obj, double j_comp_min, double j_min,
                                    bool want_tensors, const py::object& J_vol, const py::object& eig_w, const py::object& eig_Q, const py::object& Finv,
                                    const py::object& mm_obj, const py::object& theta, const py::object& J_th_bar, bool want_release,
                                    const py::object& scratch_obj) {
    const Arr F=py::cast<Arr>(F_obj), cpinv=py::cast<Arr>(cp_obj), eqp=py::cast<Arr>(eqp_obj),
              mu=py::cast<Arr>(mu_obj), kappa=py::cast<Arr>(kappa_obj), A=py::cast<Arr>(A_obj),
              B=py::cast<Arr>(B_obj), nn=py::cast<Arr>(nn_obj), C=py::cast<Arr>(C_obj),
              cap=py::cast<Arr>(cap_obj), epsdot0=py::cast<Arr>(epsdot0_obj), mm=py::cast<Arr>(mm_obj);
    const ArrB allow=py::cast<ArrB>(allow_obj);
    const size_t n = mats3(F, "F");
    // Validate rank-local inputs before entering the OpenMP loop, as in hypo_return.
    if (cpinv.ndim() != 3 || size_t(cpinv.shape(0)) != n || cpinv.shape(1) != 3 || cpinv.shape(2) != 3) throw std::invalid_argument("cpinv: expected shape (n, 3, 3)");
    const double *pF = F.data(), *pcp = cpinv.data(), *peqp = same_lanes(eqp, n, "eqp"), *pmu = same_lanes(mu, n, "mu"), *pk = same_lanes(kappa, n, "kappa");
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const double* pe0 = same_lanes(epsdot0, n, "epsdot0");
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(pmu[i]) || pmu[i] <= 0.0 || !std::isfinite(pk[i]) || pk[i] <= 0.0)
            throw std::invalid_argument("multiplicative_update: moduli must be finite and positive");
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument("multiplicative_update: dt must be finite and positive");
    if (allow.ndim() != 1 || size_t(allow.shape(0)) != n) throw std::invalid_argument("allow: expected (n,) bool");
    const bool* pal = allow.data();
    const bool has_Jv = !J_vol.is_none();
    const auto jv = optional_array(J_vol);
    const double* pjv = has_Jv ? same_lanes(*jv, n, "J_vol") : nullptr;
    const double* pmm = same_lanes(mm, n, "m");
    const TemperatureLanes thermal(theta, n);
    const bool has_jth = !J_th_bar.is_none();
    const auto jtha = optional_array(J_th_bar);
    const double* pjth = has_jth ? same_lanes(*jtha, n, "J_th_bar") : nullptr;
    const bool has_eig = !eig_w.is_none();
    if (has_eig != !eig_Q.is_none()) throw std::invalid_argument("eig_w and eig_Q must be supplied together");
    const auto ew = optional_array(eig_w), eq = optional_array(eig_Q);
    if (has_eig && (ew->ndim() != 2 || size_t(ew->shape(0)) != n || ew->shape(1) != 3 || eq->ndim() != 3 || size_t(eq->shape(0)) != n || eq->shape(1) != 3 || eq->shape(2) != 3)) throw std::invalid_argument("eig_w (n,3), eig_Q (n,3,3) expected");
    const bool has_finv = !Finv.is_none();
    const auto fi = optional_array(Finv);
    if (has_finv && (fi->ndim() != 3 || size_t(fi->shape(0)) != n || fi->shape(1) != 3 || fi->shape(2) != 3)) throw std::invalid_argument("Finv (n,3,3) expected");
    const double* pew = has_eig ? ew->data() : nullptr; const double* peq = has_eig ? eq->data() : nullptr; const double* pfi = has_finv ? fi->data() : nullptr;
    const py::ssize_t nn_ = py::ssize_t(n);
    const bool reuse=!scratch_obj.is_none();
    py::object values=py::none(), flags=py::none(), release_owner=py::none(), tensors=py::none();
    double *sd=nullptr,*sr=nullptr,*st=nullptr;
    bool* sb=nullptr;
    std::vector<py::array> scratch;
    if (reuse) {
        const auto buffers=py::cast<py::tuple>(scratch_obj);
        if (buffers.size()!=4) throw std::invalid_argument("multiplicative scratch: expected four buffers");
        values=py::reinterpret_borrow<py::object>(buffers[0]); flags=py::reinterpret_borrow<py::object>(buffers[1]);
        release_owner=py::reinterpret_borrow<py::object>(buffers[2]); tensors=py::reinterpret_borrow<py::object>(buffers[3]);
        sd=own_storage<double>(values,scratch,12,n,"multiplicative scratch (float64)");
        sb=own_storage<bool>(flags,scratch,3,n,"multiplicative scratch (bool)");
        if (want_release) sr=own_storage<double>(release_owner,scratch,0,n,"multiplicative release scratch");
        else if (!release_owner.is_none()) throw std::invalid_argument("unexpected multiplicative release scratch");
        if (want_tensors) st=own_storage<double>(tensors,scratch,12,n,"multiplicative tensor scratch");
        else if (!tensors.is_none()) throw std::invalid_argument("unexpected multiplicative tensor scratch");
        check_scratch_aliases(scratch,{F_obj,cp_obj,eqp_obj,mu_obj,kappa_obj,A_obj,B_obj,nn_obj,C_obj,
                                     cap_obj,epsdot0_obj,allow_obj,J_vol,eig_w,eig_Q,Finv,mm_obj,theta,J_th_bar});
    }
    auto output=[&](size_t row,py::ssize_t rows=0) { return scratch_row<double>(values,sd ? sd+row*n : nullptr,n,rows); };
    auto flag=[&](size_t row) { return scratch_row<bool>(flags,sb ? sb+row*n : nullptr,n); };
    auto s_dev=output(0,6), p_o=output(6), seq_o=output(7), eqp_o=output(8);
    // These five arrays are retained as physical state. They always own fresh
    // storage so subsequent trials cannot overwrite accepted/snapshotted data.
    py::array_t<double> cp_o({nn_, py::ssize_t(3), py::ssize_t(3)}), w_o{nn_};
    py::array_t<double> wd_o{nn_}, up_o{nn_}, um_o{nn_};        // the split of w_ref: deviatoric, tensile volumetric, compressive volumetric
    auto dep_o=output(9), q_o=output(10), ln_o=output(11);
    py::object lag_o=py::none(), rays_o=py::none();
    double* plag=nullptr;
    std::int64_t* pr=nullptr;
    if (!reuse) {
        auto lag=py::array_t<double>(nn_);
        auto rays=py::array_t<std::int64_t>(nn_);
        plag=lag.mutable_data(); pr=rays.mutable_data();
        lag_o=std::move(lag); rays_o=std::move(rays);
    }
    py::object rel_o = py::none(), dep6_o = py::none(), elog_o = py::none();
    double *prel = nullptr, *pd6 = nullptr, *pel = nullptr;
    if (want_release) {
        auto rel = scratch_row<double>(release_owner,sr,n);
        prel = rel.mutable_data(); rel_o = std::move(rel);
    }
    if (want_tensors) {
        auto dep6 = scratch_row<double>(tensors,st,n,6);
        auto elog = scratch_row<double>(tensors,st ? st+6*n : nullptr,n,6);
        pd6 = dep6.mutable_data(); pel = elog.mutable_data();
        dep6_o = std::move(dep6); elog_o = std::move(elog);
    }
    auto mask_o=flag(0), bad_o=flag(1), pfl_o=flag(2);
    double *ps = s_dev.mutable_data(), *pp = p_o.mutable_data(), *pseq = seq_o.mutable_data(), *peo = eqp_o.mutable_data(), *pcpo = cp_o.mutable_data(),
           *pw = w_o.mutable_data(), *pwd = wd_o.mutable_data(), *pup = up_o.mutable_data(), *pum = um_o.mutable_data(), *pdep = dep_o.mutable_data(), *pq = q_o.mutable_data(), *pln = ln_o.mutable_data();
    bool *pm = mask_o.mutable_data(), *pb = bad_o.mutable_data(), *ppf = pfl_o.mutable_data();
    std::int64_t n_fail = 0, n_substep=0; bool any_ln = false, nan_lag=false;
    double dir_lag=0.;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(+:n_fail,n_substep) reduction(|:any_ln,nan_lag) reduction(max:dir_lag) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t first = 0; first < n; first+=4) {
            mult::LaneIn inputs[4]; mult::LaneOut outputs[4];
            const int count=int(std::min(size_t(4),n-first));
            for(int lane=0;lane<count;++lane) {
                const size_t i=first+lane;
                auto& in=inputs[lane];
                in.F = pF + 9 * i; in.cpinv = pcp + 9 * i; in.eqp = peqp[i]; in.mu = pmu[i]; in.kappa = pk[i];
                in.A = pA[i]; in.B = pB[i]; in.n = pn[i]; in.C = pC[i]; in.cap = pcap[i]; in.epsdot0 = pe0[i];
                in.use_rate = use_rate; in.allow = pal[i]; in.has_Jvol = has_Jv; in.want_tensors = want_tensors;
                in.want_release = want_release;
                in.Jv = has_Jv ? pjv[i] : 0.0; in.j_comp_min = j_comp_min; in.j_min = j_min; in.dt = dt;
                in.eig_w = has_eig ? pew + 3 * i : nullptr; in.eig_Q = has_eig ? peq + 9 * i : nullptr; in.Finv_in = has_finv ? pfi + 9 * i : nullptr;
                in.has_theta = thermal.present; in.theta = thermal.present ? thermal.data[i] : 0.0; in.m = pmm[i];
                in.has_Jth = has_jth; in.Jth = has_jth ? pjth[i] : 1.0;
            }
            mult::lane_block(inputs,count,outputs);
            for(int lane=0;lane<count;++lane) {
                const size_t i=first+lane;
                const auto& o=outputs[lane];
                for (int k = 0; k < 6; k++) ps[size_t(k) * n + i] = o.s_dev[k];
                if (want_tensors) for (int k = 0; k < 6; k++) { pd6[size_t(k) * n + i] = o.dep6[k]; pel[size_t(k) * n + i] = o.e_log[k]; }
                pp[i] = o.p; pseq[i] = o.seq_trial; peo[i] = o.eqp; for (int k = 0; k < 9; k++) pcpo[9 * i + k] = o.cpinv[k]; pw[i] = o.w_ref; pwd[i] = o.w_dev; pup[i] = o.u_plus; pum[i] = o.u_minus;
                pdep[i] = o.dep; pq[i] = o.q; pln[i] = o.ln_rate; pm[i] = o.mask; pb[i] = o.bad; ppf[i] = o.pfloor;
                if (!reuse) { plag[i]=o.lag; pr[i]=o.rays; }
                else if (o.mask) {
                    n_substep+=o.rays>0;
                    nan_lag=nan_lag || std::isnan(o.lag);
                    dir_lag=std::max(dir_lag,o.lag);
                }
                if (want_release) prel[i] = o.release;
                if (o.solver_failed) n_fail += 1;
                any_ln = any_ln | o.has_ln;
            }
        }
    }
    if (n_fail) throw std::runtime_error(j2::failure_message(n_fail));
    if (reuse) {
        rays_o=py::int_(n_substep);
        lag_o=py::float_(nan_lag ? std::numeric_limits<double>::quiet_NaN() : dir_lag);
    }
    return py::make_tuple(s_dev, p_o, seq_o, eqp_o, cp_o, w_o, wd_o, up_o, um_o, mask_o, bad_o, pfl_o, dep_o, q_o, ln_o, rel_o, rays_o, lag_o, dep6_o, elog_o, any_ln);
}

// Dimensionless objective increments. The independent Python rate-based
// reference remains in constitutive/increment.py. All outputs are private
// trial arrays; any invalid cell refuses before constitutive history writes.
py::tuple material_increment_py(const Arr& current, const py::object& previous_obj,
        const Arr& weights, const py::object& offsets_obj, const py::object& counts_obj,
        const ArrB& enabled, const std::string& rate, const py::object& rotation_obj) {
    const size_t n=mats3(current,"current F");
    if (rate!="gn" && rate!="jaumann") throw std::invalid_argument("unknown objective stress rate");
    same_lanes(weights,n,"weights");
    if (enabled.ndim()!=1 || size_t(enabled.shape(0))!=n)
        throw std::invalid_argument("material increment: enabled must have shape (n,)");
    Arr previous, transport;
    const double *old=nullptr,*rotation=nullptr;
    if (!previous_obj.is_none()) {
        previous=py::cast<Arr>(previous_obj); same_mats3(previous,n,"previous F"); old=previous.data();
    }
    if (!rotation_obj.is_none()) {
        transport=py::cast<Arr>(rotation_obj); same_mats3(transport,n,"total-polar transport"); rotation=transport.data();
    }
    const auto offsets=integer_indices(offsets_obj,"offsets"), counts=integer_indices(counts_obj,"counts");
    const auto E=elements_of(offsets,counts,n);
    const bool* live=enabled.data();
    for (size_t e=0;e<E.n_el;++e) for (auto q=E.off[e]+1;q<E.off[e+1];++q)
        if (live[q]!=live[E.off[e]])
            throw std::invalid_argument("objective material existence/staging must be uniform within a cell");
    py::array_t<double> cell{py::ssize_t(E.n_el)}, dev({py::ssize_t(n),py::ssize_t(3),py::ssize_t(3)}),
                        rotations({py::ssize_t(n),py::ssize_t(3),py::ssize_t(3)});
    std::vector<double> j0(n),j1(n);
    auto *pcell=cell.mutable_data(),*pdev=dev.mutable_data(),*prot=rotations.mutable_data();
    unsigned errors=0;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(|:errors) if (std::int64_t(n)>=CK_OMP_MIN)
        for (size_t q=0;q<n;q+=4)
            errors|=kin::material_increment_block(current.data()+9*q,old ? old+9*q : nullptr,live+q,
                std::min(size_t(4),n-q),rotation ? rotation+9*q : nullptr,rate=="gn",pdev+9*q,prot+9*q,j0.data()+q,j1.data()+q);
        // Means retain the guarded positive-weight reduction, including
        // exceptional products. Exceptions remain outside OpenMP regions.
        if (!errors) for (size_t e=0;e<E.n_el;++e) {
            const double mean0=hypo::volumetric_mean(j0.data(),weights.data(),E.off[e],E.off[e+1]);
            const double mean1=hypo::volumetric_mean(j1.data(),weights.data(),E.off[e],E.off[e+1]);
            if (!(mean0>0. && mean1>0.)) throw std::domain_error("objective material increment requires positive cell volumes");
            const double change=(mean1-mean0)/mean0;
            const double value=std::fabs(change)<.5 ? std::log1p(change) : std::log(mean1)-std::log(mean0);
            if (!std::isfinite(value)) throw std::domain_error("objective material increments are not representable");
            pcell[e]=live[E.off[e]] ? value : 0.;
        }
    }
    if (errors & 1u) throw std::domain_error("objective material increment requires finite positive live endpoint Jacobians");
    if (errors & 2u) throw std::domain_error("objective material increment has an unresolved relative stretch");
    if (errors & 4u) throw std::invalid_argument("objective material increment: invalid total-polar transport");
    if (errors) throw std::domain_error("objective material increments are not representable");
    return py::make_tuple(cell,dev,rotations);
}

// ---------------------------------------------------------------------------
// The damage domain : imppy/constitutive/damage.py's kernel and element-level helpers.
// damage_step runs over the FLOWING SET (the lanes idx of the state), the state's
// defect classes over every local lane;
// the element entries over ELEMENTS, with fixed ordered block reductions
// (reduce_block, reduce_block_prod). The wrapper validates as the reference
// does before calling, formats the reference's reasons from the bits, and
// assembles the n-lane arrays from the per-set ones.
// ---------------------------------------------------------------------------
py::object damage_step_py(const Arr& omega, const Arr& D, const py::object& idx_obj, const Arr& dep, const Arr& ep_old, const Arr& q,
                          const Arr& p, const Arr& J, const py::object& ln_rate, double dt, bool deletion,
                          const Arr& D1, const Arr& D2, const Arr& D3, const Arr& D4, const Arr& D5, const Arr& eps0, const py::object& law_obj,
                          const Arr& g_f, const Arr& h_e, const Arr& A, const Arr& B, const Arr& nn, const Arr& C, const Arr& cap,
                          const Arr& m_exp, const py::object& theta) {
    const size_t n = lanes_of(omega, "omega");
    const double *pom = omega.data(), *pD = same_lanes(D, n, "D");
    const double *p1 = same_lanes(D1, n, "D1"), *p2 = same_lanes(D2, n, "D2"), *p3 = same_lanes(D3, n, "D3"), *p4 = same_lanes(D4, n, "D4"),
                 *p5 = same_lanes(D5, n, "D5"), *pe0 = same_lanes(eps0, n, "epsdot0"), *pgf = same_lanes(g_f, n, "g_f"), *phe = same_lanes(h_e, n, "h_e");
    const auto [pA, pB, pn, pC, pcap] = strength_lanes(n, A, B, nn, C, cap);
    const auto idx = integer_indices(idx_obj, "idx");
    const auto law = integer_indices(law_obj, "rate_law");
    if (law.ndim() != 1 || size_t(law.shape(0)) != n) throw std::invalid_argument("rate_law: expected " + std::to_string(n) + " lanes");
    const std::int64_t* plaw = law.data();
    if (idx.ndim() != 1) throw std::invalid_argument("idx: expected a 1-d array");
    const size_t m = size_t(idx.shape(0));
    const std::int64_t* pidx = idx.data();
    const double *pdep = same_lanes(dep, m, "dep"), *pep = same_lanes(ep_old, m, "ep_old"), *pq = same_lanes(q, m, "q"),
                 *pp = same_lanes(p, m, "p"), *pJ = same_lanes(J, m, "J");
    const bool has_ln = !ln_rate.is_none();
    const auto lna = optional_array(ln_rate);
    const double* pln = has_ln ? same_lanes(*lna, m, "ln_rate_strength") : nullptr;
    // m (the exponent) is per LANE; theta is per FLOWING lane, like dep and q --
    // it is the value the corrector ran with on the lanes that flowed.
    const double* pmm = same_lanes(m_exp, n, "m");
    const TemperatureLanes thermal(theta, m);
    for (size_t j = 0; j < m; j++) if (pidx[j] < 0 || size_t(pidx[j]) >= n) throw std::invalid_argument("idx out of range");
    // the committed state's defect classes, every lane, every rank
    py::array_t<std::int64_t> st_o{py::ssize_t(n)};
    std::int64_t* pst = st_o.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) pst[i] = dmg::state_bits(pom[i], pD[i], deletion);
    }
    // the increment on the flowing set
    const py::ssize_t mm = py::ssize_t(m);
    py::array_t<double> om_o{mm}, D_o{mm}, dD_o{mm}, tr_o{mm}, ef_o{mm}, eta_o{mm}, w_o{mm}, dA_o{mm};
    py::array_t<std::int64_t> code_o{mm};
    double *pomo = om_o.mutable_data(), *pDo = D_o.mutable_data(), *pdD = dD_o.mutable_data(), *ptr = tr_o.mutable_data(),
           *pef = ef_o.mutable_data(), *peta = eta_o.mutable_data(), *pw = w_o.mutable_data(), *pdA = dA_o.mutable_data();
    std::int64_t* pcode = code_o.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(m) >= CK_OMP_MIN)
        for (size_t j = 0; j < m; j++) {
            const size_t i = size_t(pidx[j]);
            dmg::LaneOut o;
            dmg::lane(pom[i], pD[i], pst[i] != 0, pdep[j], pep[j], pq[j], pp[j], pJ[j], has_ln, has_ln ? pln[j] : 0.0, dt, deletion,
                      p1[i], p2[i], p3[i], p4[i], p5[i], pe0[i], plaw[i], pgf[i], phe[i], pA[i], pB[i], pn[i], pC[i], pcap[i],
                      thermal.present, thermal.present ? thermal.data[j] : 0.0, pmm[i], o);
            pomo[j] = o.omega; pDo[j] = o.D; pdD[j] = o.dD; ptr[j] = o.trunc; pef[j] = o.eps_f; peta[j] = o.eta; pw[j] = o.w_post; pdA[j] = o.dA;
            pcode[j] = o.code;
        }
    }
    return py::make_tuple(st_o, om_o, D_o, dD_o, tr_o, code_o, ef_o, eta_o, w_o, dA_o);
}

// damage_block_mean(values, weights, offsets, counts): fixed-order sum(w*v)/sum(w), repeated to the points;
// the first element whose total weight is not positive (the reference raises on it), or -1
py::object damage_block_mean_py(const Arr& values, const Arr& weights, const py::object& offsets_obj, const py::object& counts_obj) {
    const size_t n = lanes_of(values, "values");
    const double *pv = values.data(), *pw = same_lanes(weights, n, "weights");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    size_t e_lo = 0, e_hi = E.n_el;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    std::int64_t first_zero = std::int64_t(E.n_el);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(min:first_zero) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            if (dmg::block_mean(pv,pw,E.off[e],E.off[e+1],po) && std::int64_t(e)<first_zero) first_zero=std::int64_t(e);
    }
    return py::make_tuple(out, first_zero >= std::int64_t(E.n_el) ? -std::int64_t(1) : first_zero);
}

// Element failure count; absent thresholds retain the all-lanes rule.
py::array_t<bool> damage_element_failure_py(const py::array_t<bool, py::array::c_style | py::array::forcecast>& failed,
                                            const py::object& offsets_obj, const py::object& counts_obj, py::object minimum) {
    if (failed.ndim() != 1) throw std::invalid_argument("failed: expected a 1-d bool array");
    const size_t n = size_t(failed.shape(0));
    const bool* pf = failed.data();
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    if (E.off[0]!=0 || size_t(E.off[E.n_el])!=n)
        throw std::invalid_argument("element failure: offsets must cover all points from zero");
    if (!minimum.is_none() && !py::isinstance<py::array_t<std::int64_t>>(minimum))
        throw std::invalid_argument("element failure: thresholds must be an int64 array");
    ArrL required = minimum.is_none() ? counts : minimum.cast<ArrL>();
    if (required.ndim()!=1 || size_t(required.shape(0))!=E.n_el)
        throw std::invalid_argument("element failure: one threshold per element required");
    for (size_t e=0;e<E.n_el;++e)
        if (required.data()[e]<1 || required.data()[e]>E.cnt[e])
            throw std::invalid_argument("element failure: threshold outside actual GP count");
    const std::int64_t* prequired = required.data();
    size_t e_lo = 0, e_hi = E.n_el;
    py::array_t<bool> out{py::ssize_t(E.n_el)};
    bool* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            po[e]=dmg::element_failure(pf,E.off[e],E.off[e+1],prequired[e]);
    }
    return out;
}

// damage_damaged_energy(a, b_plus, b_minus, D, weights, offsets, counts): (psi_q, Y_q) with d = 1 - D, the element means of d and
// of b_plus in the native fixed block order; first zero-total-weight element, or -1
py::object damage_damaged_energy_py(const Arr& a, const Arr& b_plus, const Arr& b_minus, const Arr& D, const Arr& weights,
                                    const py::object& offsets_obj, const py::object& counts_obj) {
    const size_t n = lanes_of(a, "a");
    const double *pa = a.data(), *pbp = same_lanes(b_plus, n, "b_plus"), *pbm = same_lanes(b_minus, n, "b_minus"),
                 *pD = same_lanes(D, n, "D"), *pw = same_lanes(weights, n, "weights");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    size_t e_lo = 0, e_hi = E.n_el;
    py::array_t<double> psi_o{py::ssize_t(n)}, Y_o{py::ssize_t(n)};
    double *ppsi = psi_o.mutable_data(), *pY = Y_o.mutable_data();
    std::int64_t first_zero = std::int64_t(E.n_el);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(min:first_zero) if (std::int64_t(e_hi - e_lo) >= CK_OMP_MIN)
        for (size_t e = e_lo; e < e_hi; e++)
            if (dmg::damaged_energy(pa,pbp,pbm,pD,pw,E.off[e],E.off[e+1],ppsi,pY) && std::int64_t(e)<first_zero) first_zero=std::int64_t(e);
    }
    return py::make_tuple(psi_o, Y_o, first_zero >= std::int64_t(E.n_el) ? -std::int64_t(1) : first_zero);
}

// damage_dissip(weights, Y, dD): the per-lane terms w Y dD (the reference sums them with numpy's own reduction)
py::array_t<double> damage_dissipation_py(const Arr& weights, const Arr& Y, const Arr& dD) {
    const size_t n = lanes_of(weights, "weights");
    const double *pw = weights.data(), *pY = same_lanes(Y, n, "Y"), *pdD = same_lanes(dD, n, "dD");
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = dmg::dissipation(pw[i],pY[i],pdD[i]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// The erosion and deletion path : the collapse
// policy's point test and its element scatter, the activity contract's
// evidence (minima, maxima, counts with numpy's NaN rules), the element-average
// det F minimum, the two energy densities. Every entry processes rank-local
// arrays only; the Python driver owns inter-rank assembly and reductions.
// ---------------------------------------------------------------------------


// element_J_min_parts(act, v, j): minimum j/v over existing (act>0) elements,
// each requiring positive finite reference volume and finite integral.
// Empty selection: (+inf,0); corrupt live evidence: -inf for collective refusal.
py::object element_J_min_parts_py(const Arr& act, const Arr& v, const Arr& j) {
    const size_t n = lanes_of(act, "act");
    const double *pa = act.data(), *pv = same_lanes(v, n, "v"), *pj = same_lanes(j, n, "j");
    auto result = [&] {
        py::gil_scoped_release release;
        return ero::element_J_min_parts(pa,pv,pj,n,g_threads,CK_OMP_MIN);
    }();
    return py::make_tuple(result.minimum,result.count);
}

// elements_with_points(point_mask, gp2el, n_el): local elements owning a flagged point
py::array_t<bool> elements_with_points_py(const ArrB& point_mask, const py::object& gp2el_obj, std::int64_t n_el) {
    const auto gp2el = integer_indices(gp2el_obj, "gp2el");
    if (point_mask.ndim() != 1 || gp2el.ndim() != 1 || gp2el.shape(0) != point_mask.shape(0)) throw std::invalid_argument("point_mask and gp2el: one 1-d shape");
    if (n_el < 0) throw std::invalid_argument("n_el must be non-negative");
    const size_t n = size_t(point_mask.shape(0));
    const bool* pm = point_mask.data(); const std::int64_t* pe = gp2el.data();
    py::array_t<bool> out{py::ssize_t(n_el)};
    bool* po = out.mutable_data();
    for (size_t i=0;i<n;++i) if (pm[i] && (pe[i]<0 || pe[i]>=n_el))
        throw std::out_of_range("gp2el out of range");
    {
        py::gil_scoped_release release;
        ero::elements_with_points(pm,pe,n,n_el,po);
    }
    return out;
}

// collapsed_points(sigma3, J, j_abort, sigma_abort): per point, fail closed
py::array_t<bool> collapsed_points_py(const Arr& sigma3, const Arr& J, double j_abort, double sigma_abort) {
    const size_t n = lanes_of(sigma3, "sigma3");
    const double *ps = sigma3.data(), *pJ = same_lanes(J, n, "J");
    py::array_t<bool> out{py::ssize_t(n)};
    bool* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t i = 0; i < n; i++) po[i] = ero::collapsed(ps[i], pJ[i], j_abort, sigma_abort);
    }
    return out;
}

// collapse_evidence(sigma3, J, exist|None): (sigma_min, J_min, n_exist) over the existing points -- the minimum
// where every existing value is finite, 0.0 / -inf where one is not (fail closed); n_exist = 0 means no evidence
py::object collapse_evidence_py(const Arr& sigma3, const Arr& J, const py::object& exist) {
    const size_t n = lanes_of(sigma3, "sigma3");
    const double *ps = sigma3.data(), *pJ = same_lanes(J, n, "J");
    const bool has_ex = !exist.is_none();
    ArrB ex = has_ex ? py::cast<ArrB>(exist) : ArrB(py::ssize_t(0));
    if (has_ex && (ex.ndim() != 1 || size_t(ex.shape(0)) != n)) throw std::invalid_argument("exist: expected (n,) bool");
    const bool* pex = has_ex ? ex.data() : nullptr;
    auto result = [&] {
        py::gil_scoped_release release;
        return ero::collapse_evidence(ps,pJ,pex,has_ex,n,g_threads,CK_OMP_MIN);
    }();
    return py::make_tuple(result.sigma_min,result.J_min,result.count);
}

// existing_field_stats(exist, s6, eqp): (vm_max, eqp_max, n_exist) over the existing points; a NaN propagates as np.max does
py::object existing_field_stats_py(const ArrB& exist, const Arr& s11, const Arr& s22, const Arr& s33, const Arr& s12, const Arr& s23, const Arr& s13,
                                   const Arr& eqp) {
    const size_t n = lanes_of(s11, "s11");
    if (exist.ndim() != 1 || size_t(exist.shape(0)) != n) throw std::invalid_argument("exist: expected (n,) bool");
    const bool* pex = exist.data();
    const double *p11 = s11.data(), *p22 = same_lanes(s22, n, "s22"), *p33 = same_lanes(s33, n, "s33"), *p12 = same_lanes(s12, n, "s12"),
                 *p23 = same_lanes(s23, n, "s23"), *p13 = same_lanes(s13, n, "s13"), *pe = same_lanes(eqp, n, "eqp");
    auto result = [&] {
        py::gil_scoped_release release;
        return ero::existing_field_stats(pex,p11,p22,p33,p12,p23,p13,pe,n,g_threads,CK_OMP_MIN);
    }();
    return py::make_tuple(result.vm_max,result.eqp_max,result.count);
}

// beyond_validity_parts(exist, J, j_min): (n_beyond, n_exist)
py::object beyond_validity_parts_py(const ArrB& exist, const Arr& J, double j_min) {
    const size_t n = lanes_of(J, "J");
    if (exist.ndim() != 1 || size_t(exist.shape(0)) != n) throw std::invalid_argument("exist: expected (n,) bool");
    const bool* pex = exist.data(); const double* pJ = J.data();
    auto result = [&] {
        py::gil_scoped_release release;
        return ero::beyond_validity_parts(pex,pJ,j_min,n,g_threads,CK_OMP_MIN);
    }();
    return py::make_tuple(result.beyond,result.existing);
}

// strain_energy_points(weight, p, s6, kappa, mu, mgp, gp_J|None, d|None, dbar|None)
py::array_t<double> strain_energy_points_py(const Arr& weight, const Arr& p, const Arr& s11, const Arr& s22, const Arr& s33, const Arr& s12,
                                            const Arr& s23, const Arr& s13, const Arr& kappa, const Arr& mu, const Arr& mgp,
                                            const py::object& gp_J, const py::object& d, const py::object& dbar) {
    const size_t n = lanes_of(weight, "weight");
    const double *pw = weight.data(), *pp = same_lanes(p, n, "p"), *p11 = same_lanes(s11, n, "s11"), *p22 = same_lanes(s22, n, "s22"),
                 *p33 = same_lanes(s33, n, "s33"), *p12 = same_lanes(s12, n, "s12"), *p23 = same_lanes(s23, n, "s23"), *p13 = same_lanes(s13, n, "s13"),
                 *pk = same_lanes(kappa, n, "kappa"), *pm = same_lanes(mu, n, "mu"), *pg = same_lanes(mgp, n, "mgp_diag");
    const bool has_J = !gp_J.is_none(), has_d = !d.is_none();
    Arr Ja = has_J ? py::cast<Arr>(gp_J) : Arr(py::ssize_t(0)); const double* pJ = has_J ? same_lanes(Ja, n, "gp_J") : nullptr;
    Arr da = has_d ? py::cast<Arr>(d) : Arr(py::ssize_t(0)); const double* pd = has_d ? same_lanes(da, n, "d") : nullptr;
    Arr dba = has_d ? py::cast<Arr>(dbar) : Arr(py::ssize_t(0)); const double* pdb = has_d ? same_lanes(dba, n, "dbar") : nullptr;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    bool invalid_J = false, invalid_energy = false;
    {
        py::gil_scoped_release release;
        // A small stack mask separates the vectorizable ordinary arithmetic
        // from exceptional exponent work. No point array or persistent cache.
        constexpr size_t block=128;
        const size_t blocks=(n+block-1)/block;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) reduction(|:invalid_J,invalid_energy) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t chunk = 0; chunk < blocks; ++chunk) {
          unsigned char scaled[block];
          const size_t start=chunk*block, count=std::min(block,n-start);
          #pragma omp simd reduction(|:invalid_J,invalid_energy)
          for (size_t j=0;j<count;++j) {
            const size_t i=start+j;
            const bool bad_live = !std::isfinite(pk[i]) | (pk[i] <= 0.0) | !std::isfinite(pm[i]) | (pm[i] <= 0.0)
                | !std::isfinite(pp[i]) | !std::isfinite(p11[i]) | !std::isfinite(p22[i]) | !std::isfinite(p33[i])
                | !std::isfinite(p12[i]) | !std::isfinite(p23[i]) | !std::isfinite(p13[i]);
            const bool bad_damage = has_d ? (!std::isfinite(pd[i]) | (pd[i] < 0.0) | (pd[i] > 1.0)
                | !std::isfinite(pdb[i]) | (pdb[i] < 0.0) | (pdb[i] > 1.0)) : false;
            const bool bad_energy = !std::isfinite(pw[i]) | (pw[i] < 0.0) | !std::isfinite(pg[i]) | (pg[i] < 0.0)
                | ((pw[i] != 0.0) & (bad_live | bad_damage));
            const bool bad_J=has_J ? ((pw[i] != 0.0) & (!std::isfinite(pJ[i]) | (pJ[i] <= 0.0))) : false;
            const auto energy=ero::hypo_energy_ordinary(pw[i],pp[i],p11[i],p22[i],p33[i],p12[i],p23[i],p13[i],pk[i],pm[i],pg[i],
                has_J,has_J?pJ[i]:0.0,has_d,has_d?pd[i]:0.0,has_d?pdb[i]:0.0);
            invalid_energy |= bad_energy;
            invalid_J |= bad_J;
            po[i]=(bad_energy | bad_J) ? 0.0 : energy.value;
            scaled[j]=energy.exceptional & !(bad_energy | bad_J);
          }
          for (size_t j=0;j<count;++j) if(scaled[j]) {
            const size_t i=start+j;
            po[i]=ero::hypo_energy_scaled(pw[i],pp[i],p11[i],p22[i],p33[i],p12[i],p23[i],p13[i],pk[i],pm[i],pg[i],
                has_J?pJ[i]:1.0,has_d,has_d?pd[i]:0.0,has_d?pdb[i]:0.0);
          }
        }
    }
    if (invalid_J) throw std::invalid_argument("hypo energy: included Jacobian must be finite and positive");
    if (invalid_energy) throw std::invalid_argument("hypo energy: included stresses/moduli must be finite with positive moduli and valid weights/degradation");
    return out;
}

// hyper_energy_points(weight, mgp, w_ref, w_dev, u_plus, u_minus, d|None, dbar|None)
py::array_t<double> hyper_energy_points_py(const Arr& weight, const Arr& mgp, const Arr& w_ref, const Arr& w_dev, const Arr& u_plus, const Arr& u_minus,
                                           const py::object& d, const py::object& dbar) {
    const size_t n = lanes_of(weight, "weight");
    const double *pw = weight.data(), *pg = same_lanes(mgp, n, "mgp_diag"), *pr = same_lanes(w_ref, n, "w_ref"), *pv = same_lanes(w_dev, n, "w_dev"),
                 *pu = same_lanes(u_plus, n, "u_plus"), *pmn = same_lanes(u_minus, n, "u_minus");
    const bool has_d = !d.is_none();
    Arr da = has_d ? py::cast<Arr>(d) : Arr(py::ssize_t(0)); const double* pd = has_d ? same_lanes(da, n, "d") : nullptr;
    Arr dba = has_d ? py::cast<Arr>(dbar) : Arr(py::ssize_t(0)); const double* pdb = has_d ? same_lanes(dba, n, "dbar") : nullptr;
    py::array_t<double> out{py::ssize_t(n)};
    double* po = out.mutable_data();
    bool invalid_weights = false, invalid_fields = false, invalid_degradation = false;
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN) reduction(|:invalid_weights,invalid_fields,invalid_degradation)
        for (size_t i = 0; i < n; i++) {
            const bool bad_weight = !std::isfinite(pw[i]) || pw[i] < 0.
                || !std::isfinite(pg[i]) || pg[i] < 0.;
            const bool included = pw[i] != 0.;
            const bool bad_fields = included && (has_d
                ? (!std::isfinite(pv[i]) || !std::isfinite(pu[i]) || !std::isfinite(pmn[i])
                   || !std::isfinite(pd[i]) || !std::isfinite(pdb[i]))
                : !std::isfinite(pr[i]));
            const bool bad_degradation = included && has_d
                && (pd[i] < 0. || pd[i] > 1. || pdb[i] < 0. || pdb[i] > 1.);
            invalid_weights |= bad_weight;
            invalid_fields |= bad_fields;
            invalid_degradation |= bad_degradation;
            if (bad_weight || bad_fields || bad_degradation) {
                po[i] = 0.;
                continue;
            }
            po[i] = ero::hyper_energy(pw[i], pg[i], pr[i], pv[i], pu[i], pmn[i], has_d, has_d ? pd[i] : 0.0, has_d ? pdb[i] : 0.0);
        }
    }
    if (invalid_weights) throw std::invalid_argument("hyper energy: weights must be finite and nonnegative");
    if (invalid_fields) throw std::invalid_argument("hyper energy: included consumed fields must be finite");
    if (invalid_degradation) throw std::invalid_argument("hyper energy: included degradation must lie in [0,1]");
    return out;
}

// ---------------------------------------------------------------------------
// Gauss-point kinematics corresponding to imppy/fem/kinematics.py.
// Expression order is explicit; host/build math dispatch can change last bits.
// Nothing is reduced across
// points and nothing is distributed: on every rank the points are its own.
// ---------------------------------------------------------------------------
py::array_t<double> rotation_increment_py(const py::object& a_obj, const py::object& b_obj, const py::object& storage) {
    const Arr a = py::cast<Arr>(a_obj), b = py::cast<Arr>(b_obj);
    const size_t n = mats3(a, "r_new");
    const double *pa = a.data(), *pb = same_mats3(b, n, "r_old");
    py::array_t<double> out;
    if (storage.is_none()) out = mats3_out(n);
    else {
        if (!py::isinstance<py::array_t<double>>(storage))
            throw std::invalid_argument("rotation_increment: out must be float64");
        out = py::cast<py::array_t<double>>(storage);
        if (!(out.flags() & py::array::c_style) || !out.writeable() ||
            out.ndim() != 3 || out.shape(0) != std::int64_t(n) || out.shape(1) != 3 || out.shape(2) != 3)
            throw std::invalid_argument("rotation_increment: out must be writable C-order float64 with matching shape");
        if (out.size() && reinterpret_cast<std::uintptr_t>(out.data()) % alignof(double))
            throw std::invalid_argument("rotation_increment: out must be aligned");
        const auto lo = reinterpret_cast<std::uintptr_t>(out.data());
        const auto bytes = n * 9 * sizeof(double);
        for (const double* p : {pa, pb}) {
            const auto ip = reinterpret_cast<std::uintptr_t>(p);
            if (bytes && lo < ip + bytes && ip < lo + bytes)
                throw std::invalid_argument("rotation_increment: out must not overlap inputs");
        }
        // Forcecast may copy a strided or differently typed input. Its
        // original storage is still an input, never an alias of out.
        for (const py::object& obj : {a_obj, b_obj}) {
            if (obj.is_none()) continue;
            auto src = py::array::ensure(obj);
            if (!src) throw std::invalid_argument("rotation_increment: expected an array-like input");
            if ((src.flags() & py::array::c_style) && src.dtype().is(py::dtype::of<double>())
                && (!src.size() || reinterpret_cast<std::uintptr_t>(src.data()) % alignof(double) == 0)) continue;
            if (py::cast<bool>(py::module_::import("numpy").attr("shares_memory")(out, src)))
                throw std::invalid_argument("rotation_increment: out must not overlap inputs");
        }
    }
    double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; ++g)
            kin::rotation_increment(pa + 9*g, pb + 9*g, po + 9*g);
    }
    return out;
}


struct GradientInput {
    ArrL elverts, gp2el;
    size_t n;
    int maxn;
};

static GradientInput gradient_input(const Arr& a, std::int64_t nv, const py::object& elverts_obj,
                                    const py::object& gp2el_obj, const Arr& gradN) {
    // ArrL arguments would forcecast before this function sees the dtype,
    // silently turning 0.9 into vertex 0. Validate at the extension boundary.
    const ArrL elverts = integer_indices(elverts_obj, "elverts");
    const ArrL gp2el = integer_indices(gp2el_obj, "gp2el");
    if (nv < 0 || a.ndim() != 1 || a.shape(0) != 3 * nv) throw std::invalid_argument("a: expected 3 * nv entries, component-major");
    if (elverts.ndim() != 2) throw std::invalid_argument("elverts: expected shape (n_el, maxn)");
    const std::int64_t n_el = std::int64_t(elverts.shape(0)); const int maxn = int(elverts.shape(1));
    if (maxn < 1) throw std::invalid_argument("elverts: expected at least one vertex per element");
    if (gradN.ndim() != 3 || gradN.shape(1) != maxn || gradN.shape(2) != 3) throw std::invalid_argument("gradN: expected shape (n_gp, maxn, 3)");
    const size_t n = size_t(gradN.shape(0));
    if (gp2el.ndim() != 1 || size_t(gp2el.shape(0)) != n) throw std::invalid_argument("gp2el: expected one element per point");
    const std::int64_t *pev = elverts.data(), *pel = gp2el.data();
    for (std::int64_t k = 0; k < n_el * maxn; k++) if (pev[k] < 0 || pev[k] >= nv) throw std::invalid_argument("elverts: vertex number out of range");
    for (size_t g = 0; g < n; g++) if (pel[g] < 0 || pel[g] >= n_el) throw std::invalid_argument("gp2el: element number out of range");
    return {elverts, gp2el, n, maxn};
}

py::array_t<double> gp_gradients_py(const Arr& a, std::int64_t nv, const py::object& elverts_obj, const py::object& gp2el_obj, const Arr& gradN) {
    const auto input = gradient_input(a, nv, elverts_obj, gp2el_obj, gradN);
    const auto n = input.n; const auto maxn = input.maxn;
    const double *pa = a.data(), *pg = gradN.data();
    const std::int64_t *pev = input.elverts.data(), *pel = input.gp2el.data();
    py::array_t<double> out = mats3_out(n); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        kin::gradient_points(n, maxn, pev, pel, pg, g_threads.load(std::memory_order_relaxed), CK_OMP_MIN,
            [&](size_t g, const std::int64_t* vertices, int width, const double* gradients) {
                kin::gradient(pa, nv, vertices, width, gradients, po + 9*g);
            });
    }
    return out;
}

py::object gp_deformation_py(const Arr& a, std::int64_t nv, const py::object& elverts,
                             const py::object& gp2el, const Arr& gradN, double floor) {
    const auto input = gradient_input(a, nv, elverts, gp2el, gradN);
    const auto n = input.n; const auto maxn = input.maxn;
    auto F = mats3_out(n), inverse = mats3_out(n);
    const double *pa = a.data(), *pg = gradN.data();
    const std::int64_t *pev = input.elverts.data(), *pel = input.gp2el.data();
    double *pf = F.mutable_data(), *pi = inverse.mutable_data();
    {
        py::gil_scoped_release release;
        kin::gradient_points(n, maxn, pev, pel, pg, g_threads.load(std::memory_order_relaxed), CK_OMP_MIN,
            [&](size_t g, const std::int64_t* vertices, int width, const double* gradients) {
                kin::gradient_deformation(pa, nv, vertices, width, gradients, floor, pf + 9*g, pi + 9*g);
            });
    }
    return py::make_tuple(F, inverse);
}

py::object gp_rates_py(const Arr& a, std::int64_t nv, const py::object& elverts,
                       const py::object& gp2el, const Arr& gradN, const Arr& inverse, bool keep_L) {
    const auto input = gradient_input(a, nv, elverts, gp2el, gradN);
    const auto n = input.n; const auto maxn = input.maxn;
    const double *pa = a.data(), *pg = gradN.data(), *pi = same_mats3(inverse, n, "inverse");
    const std::int64_t *pev = input.elverts.data(), *pel = input.gp2el.data();
    auto dev = mats3_out(n), L = mats3_out(keep_L ? n : 0);
    py::array_t<double> trace{py::ssize_t(n)};
    double *pd = dev.mutable_data(), *pt = trace.mutable_data(), *pl = L.mutable_data();
    {
        py::gil_scoped_release release;
        kin::gradient_points(n, maxn, pev, pel, pg, g_threads.load(std::memory_order_relaxed), CK_OMP_MIN,
            [&](size_t g, const std::int64_t* vertices, int width, const double* gradients) {
                kin::gradient_rates(pa, nv, vertices, width, gradients, pi + 9*g,
                                    keep_L ? pl + 9*g : nullptr, pt[g], pd + 9*g);
            });
    }
    return py::make_tuple(keep_L ? py::object(L) : py::none(), trace, dev);
}

py::tuple gp_prepared_py(const Arr& u, const Arr& v, std::int64_t nv, const py::object& elverts,
                        const py::object& gp2el, const Arr& gradN, const py::object& offsets,
                        double floor, bool keep_L, bool keep_force_diagonal) {
    const auto input=gradient_input(u,nv,elverts,gp2el,gradN);
    const auto off=integer_indices(offsets,"offsets");
    const auto n=input.n, ne=size_t(input.elverts.shape(0));
    if (v.ndim()!=1 || v.size()!=u.size() || off.ndim()!=1 || size_t(off.size())!=ne+1
            || off.data()[0]!=0 || off.data()[ne]!=std::int64_t(n))
        throw std::invalid_argument("gp_prepared: invalid velocity/offsets");
    for (size_t e=0; e<ne; ++e) {
        if (off.data()[e]<0 || off.data()[e]>off.data()[e+1] || off.data()[e+1]>std::int64_t(n))
            throw std::invalid_argument("gp_prepared: invalid element offsets");
        for (std::int64_t q=off.data()[e]; q<off.data()[e+1]; ++q)
            if (input.gp2el.data()[q]!=std::int64_t(e))
                throw std::invalid_argument("gp_prepared: points must be element-contiguous");
    }
    auto F=mats3_out(n), inverse=mats3_out(n), L=mats3_out(keep_L ? n : 0);
    auto dev=mats3_out(n), C=mats3_out(n);
    Arr trace{py::ssize_t(n)}, J{py::ssize_t(n)};
    py::object diagonal=py::none();
    double* pdiag=nullptr;
    if (keep_force_diagonal) {
        Arr values({py::ssize_t(n),py::ssize_t(3)});
        pdiag=values.mutable_data();
        diagonal=std::move(values);
    }
    auto pf=F.mutable_data(), pi=inverse.mutable_data(), pl=L.mutable_data(), pt=trace.mutable_data();
    auto pd=dev.mutable_data(), pc=C.mutable_data(), pj=J.mutable_data();
    const auto pu=u.data(), pv=v.data(), pg=gradN.data();
    const auto pe=input.elverts.data(), po=off.data();
    const int threads=g_threads.load(std::memory_order_relaxed);
    {
        py::gil_scoped_release release;
        if (input.maxn==8)
            kin::prepared_elements<8>(ne,n,input.maxn,pu,pv,nv,pe,po,pg,floor,threads,CK_OMP_MIN,
                                      pf,pi,keep_L ? pl : nullptr,pt,pd,pc,pj,pdiag);
        else
            kin::prepared_elements<0>(ne,n,input.maxn,pu,pv,nv,pe,po,pg,floor,threads,CK_OMP_MIN,
                                      pf,pi,keep_L ? pl : nullptr,pt,pd,pc,pj,pdiag);
    }
    return py::make_tuple(F,inverse,keep_L ? py::object(L) : py::none(),trace,dev,C,J,diagonal);
}

// Internal force on the padded element tables (table_force.hpp), serial. Inputs are read in place: the
// caller's own aligned C-contiguous arrays of the exact dtype and shape (read-only admitted), never a
// converted copy. An extent of -1 admits any length.
template <class T>
static py::array_t<T> in_place(const py::object& obj, std::initializer_list<py::ssize_t> shape, const char* what) {
    if (!py::isinstance<py::array_t<T>>(obj))
        throw std::invalid_argument(std::string(what) + ": expected an array of the exact dtype");
    auto a = py::cast<py::array_t<T>>(obj);
    bool shape_ok = a.ndim() == py::ssize_t(shape.size());
    py::ssize_t axis = 0;
    for (const auto extent : shape) {
        shape_ok = shape_ok && (extent < 0 || a.shape(axis) == extent);
        ++axis;
    }
    if (a.ptr() != obj.ptr() || !(a.flags() & py::array::c_style) || !shape_ok
            || (a.size() && reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T)))
        throw std::invalid_argument(std::string(what) + ": expected an aligned C-contiguous array of the stated shape");
    return a;
}

struct TableInput {
    py::array_t<std::int64_t> elverts, offsets;
    py::array_t<double> gradN, weights, activity;
    size_t ne, n;
};

static TableInput table_input(const py::object& elverts, const py::object& offsets, const py::object& gradN,
                              const py::object& weights, const py::object& activity, std::int64_t nv) {
    if (nv < 0 || nv > std::numeric_limits<py::ssize_t>::max()/3)
        throw std::invalid_argument("nv: unrepresentable component-major vertex count");
    auto cells = in_place<std::int64_t>(elverts, {-1, 8}, "elverts (ne, 8)");
    auto gradients = in_place<double>(gradN, {-1, 8, 3}, "gradN (ngp, 8, 3)");
    const py::ssize_t ne = cells.shape(0), n = gradients.shape(0);
    TableInput t{cells, in_place<std::int64_t>(offsets, {ne + 1}, "offsets (ne+1,)"), gradients,
                 in_place<double>(weights, {n}, "weights (ngp,)"), in_place<double>(activity, {ne}, "activity (ne,)"),
                 size_t(ne), size_t(n)};
    const std::int64_t *pe = t.elverts.data(), *po = t.offsets.data();
    const double* pa = t.activity.data();
    if (po[0] != 0 || po[ne] != std::int64_t(n)) throw std::invalid_argument("offsets: expected 0 to ngp");
    for (size_t e = 0; e < t.ne; ++e) {
        if (po[e+1] < po[e]) throw std::invalid_argument("offsets: points must be cell-contiguous");
        if (!(pa[e] >= 0. && pa[e] <= 1.)) throw std::invalid_argument("activity: cell activity must be finite in [0, 1]");
    }
    for (size_t k = 0; k < 8*t.ne; ++k)
        if (pe[k] < 0 || pe[k] >= nv) throw std::invalid_argument("elverts: vertex number out of range");
    return t;
}

// Refuse after the GIL is reacquired: ValueError on the input, FloatingPointError on the result.
static void table_status(int status, const char* what) {
    if (status == tf::NONFINITE_PIOLA)
        throw std::invalid_argument(std::string(what) + ": Piola stress on existing material must be finite");
    if (status == tf::DAMAGE_RANGE)
        throw std::invalid_argument(std::string(what) + ": D on existing material must be finite in [0, 1]");
    if (status == tf::NONFINITE_FORCE) {
        PyErr_SetString(PyExc_FloatingPointError, (std::string(what) + ": internal force is unrepresentable").c_str());
        throw py::error_already_set();
    }
}

py::array_t<double> table_piola_scatter_py(const py::object& elverts, const py::object& offsets,
                                           const py::object& gradN, const py::object& weights,
                                           const py::object& activity, const py::object& piola, std::int64_t nv) {
    const auto t = table_input(elverts, offsets, gradN, weights, activity, nv);
    const auto P = in_place<double>(piola, {py::ssize_t(t.n), 3, 3}, "piola (ngp, 3, 3)");
    py::array_t<double> f{py::ssize_t(3*nv)};
    const std::int64_t *pe = t.elverts.data(), *po = t.offsets.data();
    const double *pg = t.gradN.data(), *pw = t.weights.data(), *pa = t.activity.data(), *pp = P.data();
    double* pf = f.mutable_data();
    const size_t ne = t.ne, size = size_t(3*nv);
    int status;
    {
        py::gil_scoped_release release;
        std::fill(pf, pf + size, 0.);
        status = tf::piola_scatter<8>(ne, nv, pe, po, pg, pw, pa, pp, pf);
        if (status == tf::OK) status = tf::finite_force(pf, size);
    }
    table_status(status, "table_piola_scatter");
    return f;
}

py::array_t<double> table_internal_force_py(const py::object& elverts, const py::object& offsets,
        const py::object& gradN, const py::object& weights, const py::object& activity, const py::object& cofactor,
        const py::object& s11, const py::object& s22, const py::object& s33, const py::object& s12,
        const py::object& s23, const py::object& s13, const py::object& p, const py::object& damage,
        const py::object& dbar, const py::object& q, std::int64_t nv) {
    const auto t = table_input(elverts, offsets, gradN, weights, activity, nv);
    const py::ssize_t n = py::ssize_t(t.n);
    if (damage.is_none() != dbar.is_none())
        throw std::invalid_argument("table_internal_force: damage and its current cell mean must be given together");
    const auto C = in_place<double>(cofactor, {n, 3, 3}, "cofactor (ngp, 3, 3)");
    const std::array<py::array_t<double>, 6> stress{in_place<double>(s11, {n}, "s11 (ngp,)"),
        in_place<double>(s22, {n}, "s22 (ngp,)"), in_place<double>(s33, {n}, "s33 (ngp,)"),
        in_place<double>(s12, {n}, "s12 (ngp,)"), in_place<double>(s23, {n}, "s23 (ngp,)"),
        in_place<double>(s13, {n}, "s13 (ngp,)")};
    const auto pressure = in_place<double>(p, {n}, "p (ngp,)");
    py::array_t<double> D, mean, bulk;
    if (!damage.is_none()) {
        D = in_place<double>(damage, {n}, "damage (ngp,)");
        mean = in_place<double>(dbar, {n}, "dbar (ngp,)");
    }
    if (!q.is_none()) bulk = in_place<double>(q, {n}, "q (ngp,)");
    py::array_t<double> f{py::ssize_t(3*nv)};
    std::array<const double*, 6> components;
    for (int k = 0; k < 6; ++k) components[k] = stress[k].data();
    const std::int64_t *pe = t.elverts.data(), *po = t.offsets.data();
    const double *pg = t.gradN.data(), *pw = t.weights.data(), *pa = t.activity.data(), *pc = C.data();
    const double *const *ps = components.data(), *pp = pressure.data();
    const double *pd = damage.is_none() ? nullptr : D.data(), *pm = damage.is_none() ? nullptr : mean.data();
    const double* pq = q.is_none() ? nullptr : bulk.data();
    double* pf = f.mutable_data();
    const size_t ne = t.ne, size = size_t(3*nv);
    int status;
    {
        py::gil_scoped_release release;
        std::fill(pf, pf + size, 0.);
        status = tf::internal_force<8>(ne, nv, pe, po, pg, pw, pa, pc, ps, pp, pd, pm, pq, pf);
        if (status == tf::OK) status = tf::finite_force(pf, size);
    }
    table_status(status, "table_internal_force");
    return f;
}

py::object trial_stress_py(const py::sequence& stress, const py::object& dev_obj, const py::object& mu_obj,
                           double dt, const py::object& activity_obj, const std::string& rate,
                           const py::object& rotation, const py::object& L_obj,
                           const py::object& storage) {
    const int code = rate == "gn" ? 0 : rate == "jaumann" ? 1 : -1;
    if (code < 0) throw std::invalid_argument("unknown objective stress rate");
    if (stress.size() != 6) throw std::invalid_argument("trial_stress requires six stress components");
    const Arr dev = py::cast<Arr>(dev_obj), mu = py::cast<Arr>(mu_obj), activity = py::cast<Arr>(activity_obj);
    const size_t n = mats3(dev, "Ddev");
    const double *pd = dev.data(), *pm = same_lanes(mu, n, "mu"), *pa = same_lanes(activity, n, "activity");
    std::array<Arr, 6> components;
    std::array<const double*, 6> pc;
    std::vector<py::object> originals{dev_obj, mu_obj, activity_obj, rotation, L_obj};
    for (int k = 0; k < 6; ++k) {
        originals.push_back(py::reinterpret_borrow<py::object>(stress[k]));
        components[k] = py::cast<Arr>(stress[k]);
        pc[k] = same_lanes(components[k], n, "stress component");
    }
    Arr R, L;
    const double *pr = nullptr, *pl = nullptr;
    if (!rotation.is_none()) { R = py::cast<Arr>(rotation); pr = same_mats3(R, n, "rotation"); }
    if (!L_obj.is_none()) { L = py::cast<Arr>(L_obj); pl = same_mats3(L, n, "L"); }
    if (code != 0 && L_obj.is_none())
        throw std::invalid_argument("trial_stress: rate requires velocity-gradient inputs");
    py::array_t<double> out;
    if (storage.is_none()) out = py::array_t<double>({py::ssize_t(6), py::ssize_t(n)});
    else {
        if (!py::isinstance<py::array_t<double>>(storage)) throw std::invalid_argument("trial_stress: out must be float64");
        out = py::cast<py::array_t<double>>(storage);
        if (!(out.flags() & py::array::c_style) || !out.writeable() || out.ndim() != 2 || out.shape(0) != 6 || out.shape(1) != std::int64_t(n))
            throw std::invalid_argument("trial_stress: out must be writable C-order float64 with shape (6,n)");
        if (out.size() && reinterpret_cast<std::uintptr_t>(out.data()) % alignof(double))
            throw std::invalid_argument("trial_stress: out must be aligned");
        const auto lo = reinterpret_cast<std::uintptr_t>(out.data()), bytes = size_t(out.nbytes());
        for (const auto& obj : originals) {
            if (obj.is_none()) continue;
            const auto src = py::array::ensure(obj);
            if (!src) throw std::invalid_argument("trial_stress: expected an array-like input");
            bool overlap;
            if (src.flags() & py::array::c_style) {
                const auto ip = reinterpret_cast<std::uintptr_t>(src.data());
                overlap = bytes && src.nbytes() && lo < ip + src.nbytes() && ip < lo + bytes;
            } else overlap = py::cast<bool>(py::module_::import("numpy").attr("shares_memory")(out, src));
            if (overlap) throw std::invalid_argument("trial_stress: out must not overlap inputs");
        }
    }
    py::array_t<double> equivalent{py::ssize_t(n)};
    double *po = out.mutable_data(), *pq = equivalent.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; ++g)
            kin::trial_stress(g, n, pc.data(), pd + 9*g, pm[g], dt, pa[g], code,
                              pr ? pr + 9*g : nullptr, pl ? pl + 9*g : nullptr, po, pq[g]);
    }
    return py::make_tuple(out, equivalent);
}
py::object deformation_py(const Arr& grad_u, double j_inv_min) {
    const size_t n = mats3(grad_u, "grad_u"); const double* p = grad_u.data();
    py::array_t<double> F = mats3_out(n), Finv = mats3_out(n), J{py::ssize_t(n)};
    double *pF = F.mutable_data(), *pI = Finv.mutable_data(), *pJ = J.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) kin::deformation(p + 9 * g, j_inv_min, pF + 9 * g, pJ[g], pI + 9 * g);
    }
    return py::make_tuple(F, J, Finv);
}
py::object spatial_rates_py(const Arr& grad_v, const Arr& Finv) {
    const size_t n = mats3(grad_v, "grad_v"); const double *pv = grad_v.data(), *pF = same_mats3(Finv, n, "Finv");
    py::array_t<double> L = mats3_out(n), D = mats3_out(n), Ddev = mats3_out(n), trD{py::ssize_t(n)};
    double *pL = L.mutable_data(), *pD = D.mutable_data(), *pDd = Ddev.mutable_data(), *pt = trD.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) kin::spatial_rates(pv + 9 * g, pF + 9 * g, pL + 9 * g, pD + 9 * g, pt[g], pDd + 9 * g);
    }
    return py::make_tuple(L, D, trD, Ddev);
}
py::array_t<double> trial_gn_py(const Arr& dR, const Arr& S_old, const Arr& D_dev, const Arr& mu, double dt) {
    const size_t n = mats3(dR, "dR");
    const double *pR = dR.data(), *pS = same_mats3(S_old, n, "S_old"), *pD = same_mats3(D_dev, n, "D_dev"), *pmu = same_lanes(mu, n, "mu");
    py::array_t<double> out = mats3_out(n); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) kin::trial_gn(pR + 9 * g, pS + 9 * g, pD + 9 * g, pmu[g], dt, po + 9 * g);
    }
    return out;
}
py::array_t<double> trial_jaumann_py(const Arr& L, const Arr& S_old, const Arr& D_dev, const Arr& mu, double dt) {
    const size_t n = mats3(L, "L");
    const double *pL = L.data(), *pS = same_mats3(S_old, n, "S_old"), *pD = same_mats3(D_dev, n, "D_dev"), *pmu = same_lanes(mu, n, "mu");
    py::array_t<double> out = mats3_out(n); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) kin::trial_jaumann(pL + 9 * g, pS + 9 * g, pD + 9 * g, pmu[g], dt, po + 9 * g);
    }
    return out;
}
py::array_t<double> deviatoric_py(const Arr& S) {
    const size_t n = mats3(S, "S"); const double* pS = S.data();
    py::array_t<double> out = mats3_out(n); double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) kin::deviatoric(pS + 9 * g, po + 9 * g);
    }
    return out;
}
py::array_t<double> von_mises_py(const Arr& S) {
    const size_t n = mats3(S, "S"); const double* pS = S.data();
    py::array_t<double> out{py::ssize_t(n)}; double* po = out.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(static) num_threads(g_threads.load(std::memory_order_relaxed)) if (std::int64_t(n) >= CK_OMP_MIN)
        for (size_t g = 0; g < n; g++) po[g] = kin::von_mises(pS + 9 * g);
    }
    return out;
}

static py::array_t<double> thermoelastic_advance_py(
    const Arr& room, const Arr& capacity, const Arr& alpha, const Arr& kappa,
    const Arr& weights, const py::object& offsets_object, const Arr& T0,
    const Arr& J0, const Arr& d0, const Arr& J, const Arr& d, const Arr& heat,
    double floor, bool hypo) {
    size_t n=lanes_of(room,"room");
    for (const Arr* a : {&capacity,&alpha,&kappa,&weights,&T0,&J0,&d0,&J,&d,&heat})
        same_lanes(*a,n,"thermoelastic input");
    auto offsets=integer_indices(offsets_object,"thermal offsets");
    if (offsets.ndim()!=1 || offsets.size()<1)
        throw std::invalid_argument("thermal offsets must cover the point array");
    const auto n_cells=offsets.size()-1;
    const std::int64_t* p_offsets=offsets.data();
    if (p_offsets[0]!=0 || p_offsets[n_cells]!=std::int64_t(n))
        throw std::invalid_argument("thermal offsets must cover the point array");
    for (std::int64_t i=0;i<n_cells;++i)
        if (p_offsets[i+1]<=p_offsets[i])
            throw std::invalid_argument("thermal offsets must define positive blocks");
    if (!std::isfinite(floor) || floor<=0. || floor>=1.)
        throw std::invalid_argument("thermal compression floor must be in (0, 1)");
    py::array_t<double> output({py::ssize_t(n),py::ssize_t(thermoelastic::OUTPUTS)});
    const double *p_room=room.data(), *p_capacity=capacity.data(), *p_alpha=alpha.data(),
                 *p_kappa=kappa.data(), *p_weights=weights.data(), *p_T0=T0.data(),
                 *p_J0=J0.data(), *p_d0=d0.data(), *p_J=J.data(), *p_d=d.data(), *p_heat=heat.data();
    double* p_output=output.mutable_data();
    {
        py::gil_scoped_release release;
        thermoelastic::advance_batch(n_cells, p_offsets, p_room, p_capacity, p_alpha,
            p_kappa, p_weights, p_T0, p_J0, p_d0, p_J, p_d, p_heat, floor, hypo,
            g_threads.load(std::memory_order_relaxed), p_output);
    }
    return output;
}

static py::tuple hypo_thermal_volume_py(const Arr& kappa, const Arr& J, const Arr& H, double floor) {
    size_t n=lanes_of(kappa,"kappa");
    same_lanes(J,n,"J"); same_lanes(H,n,"H");
    if (!std::isfinite(floor) || floor<=0. || floor>=1.)
        throw std::invalid_argument("thermal compression floor must be in (0, 1)");
    py::array_t<double> pressure{py::ssize_t(n)}, energy{py::ssize_t(n)};
    const double *p_kappa=kappa.data(), *p_J=J.data(), *p_H=H.data();
    double *p_pressure=pressure.mutable_data(), *p_energy=energy.mutable_data();
    {
        py::gil_scoped_release release;
        thermoelastic::hypo_volume_batch(n,p_kappa,p_J,p_H,floor,p_pressure,p_energy);
    }
    return py::make_tuple(pressure,energy);
}

// ---------------------------------------------------------------------------
// Fused hypoelastic step and two verdict scans (hypo_step.hpp). Shapes, dtypes and the
// in/out arrays' flags are validated while the GIL is held; the in/out history views are the caller's own storage
// (never a forcecast copy) and may not overlap each other, the scratch or an input; the serial passes run with the
// GIL released. Rank-local arrays only.
// ---------------------------------------------------------------------------
using ArrI = py::array_t<int, py::array::c_style | py::array::forcecast | READONLY_ARRAY_ALIGNMENT>;
// The lending binding of the step (hypo_step_team.hpp): the contact extension's borrower services
// table (a plain C table, bound once at setup; 0 unbinds), the minimum flowing-point
// demand and the target point count per element range. Dispatch selects a serial step, a local OpenMP team for
// a sufficiently large unbound batch, or the bound lending team. A production
// table uses the configured contact team; a team of one is also admissible.
static const hteam::ServicesV1* g_hs_services = nullptr;
static std::int64_t g_hs_demand_min = 1024;
static std::int64_t g_hs_chunk_lanes = 64;
static hteam::Stats g_hs_stats;
static std::uint32_t g_hs_demand = 0;   // the next call's demand: the last call's flowing lanes
static void set_hypo_step_lending(std::uintptr_t address, std::int64_t demand_min, std::int64_t chunk_lanes) {
    if (demand_min < 0) throw std::invalid_argument("hypo_step lending: demand_min must be nonnegative");
    if (chunk_lanes < 1) throw std::invalid_argument("hypo_step lending: chunk_lanes must be positive");
    if (address == 0) { g_hs_services = nullptr; g_hs_demand_min = demand_min; g_hs_chunk_lanes = chunk_lanes; return; }
    const auto* table = reinterpret_cast<const hteam::ServicesV1*>(address);
    if (table->magic != hteam::SERVICES_MAGIC || table->version != hteam::SERVICES_VERSION ||
        table->size != sizeof(hteam::ServicesV1))
        throw std::invalid_argument("hypo_step lending: the services table's magic, version or size disagrees (ABI)");
    // Match the provider's existing 8-bit node-rank capacity on every platform.
    constexpr int lending_team_capacity=256;
    if (table->team < 1 || table->team > lending_team_capacity)
        throw std::invalid_argument("hypo_step lending: services' team exceeds the supported range [1, "+
                                    std::to_string(lending_team_capacity)+"]");
    if (!table->begin || !table->enter || !table->join || !table->item || !table->leave || !table->close || !table->end)
        throw std::invalid_argument("hypo_step lending: an entry of the services table is missing");
    g_hs_services = table; g_hs_demand_min = demand_min; g_hs_chunk_lanes = chunk_lanes;
}
// Per-process dispatch counters (hteam::Stats), available to explicit diagnostics.
static py::dict hypo_step_lending_py() {
    py::dict out;
    out["bound"] = g_hs_services != nullptr;
    out["team"] = g_hs_services ? int(g_hs_services->team) : 1;
    out["demand_min"] = g_hs_demand_min; out["chunk_lanes"] = g_hs_chunk_lanes;
    out["updates"] = g_hs_stats.updates; out["serial"] = g_hs_stats.serial; out["chunked"] = g_hs_stats.chunked;
    out["local_parallel"] = g_hs_stats.local_parallel;
    out["asks"] = g_hs_stats.asks; out["forks"] = g_hs_stats.forks; out["refused"] = g_hs_stats.refused;
    out["unlent_refusal"] = g_hs_stats.unlent_refusal;
    out["ranges_last"] = g_hs_stats.ranges_last; out["gap_waits"] = g_hs_stats.gap_waits;
    out["demand_next"] = std::int64_t(g_hs_demand);
    return out;
}

// Decode damage in field order, retaining every converted owner until the
// native step finishes. The returned record borrows only from `keep`.
static hstep::Damage hypo_damage_input(const py::object& object, size_t n,
                                       std::vector<py::array>& keep, std::vector<ByteSpan>& inputs) {
    hstep::Damage damage{};
    const auto t=py::cast<py::tuple>(object);
    if (t.size()!=19) throw std::invalid_argument("hypo_step: the damage record has 19 entries");
    ArrB lanes=py::cast<ArrB>(py::object(t[0])); keep.push_back(lanes);
    if (lanes.ndim()!=1 || size_t(lanes.shape(0))!=n) throw std::invalid_argument("damage lanes: expected (n,) bool");
    inputs.push_back(byte_span(lanes)); damage.lanes=lanes.data();
    auto field=[&](py::ssize_t index,const char* name) {
        Arr a=py::cast<Arr>(py::object(t[index])); keep.push_back(a);
        same_lanes(a,n,name); inputs.push_back(byte_span(a)); return a.data();
    };
    const double** fields[]={&damage.omega,&damage.D,&damage.D1,&damage.D2,&damage.D3,&damage.D4,&damage.D5,&damage.eps0};
    const char* names[]={"omega","D","D1","D2","D3","D4","D5","epsdot0"};
    for (size_t k=0;k<8;++k) *fields[k]=field(k+1,names[k]);
    const auto law=integer_indices(py::object(t[9]),"rate_law"); keep.push_back(law);
    if (law.ndim()!=1 || size_t(law.shape(0))!=n) throw std::invalid_argument("rate_law: expected "+std::to_string(n)+" lanes");
    damage.law=law.data();
    const double** rest[]={&damage.g_f,&damage.h_e,&damage.A,&damage.B,&damage.n,&damage.C,&damage.m,&damage.cap};
    const char* rest_names[]={"g_f","h_e","strength.A","strength.B","strength.n","strength.C","strength.m","strength.eqp_cap"};
    for (size_t k=0;k<8;++k) *rest[k]=field(k+10,rest_names[k]);
    damage.deletion=py::cast<bool>(py::object(t[18]));
    return damage;
}

// Original arrays remain inputs even when forcecast made disjoint copies.
// Preserve the step's order: collect originals, inspect contiguous spans,
// then perform exact NumPy overlap checks for noncontiguous inputs.
static void check_hypo_aliases(const std::vector<ByteSpan>& own, std::vector<ByteSpan>& inputs,
                               std::vector<py::array>& keep, std::initializer_list<py::handle> originals,
                               const py::object& damage, std::initializer_list<py::handle> mutable_arrays) {
    std::vector<py::array> strided;
    auto original_input=[&](py::handle object) {
        if (object.is_none()) return;
        auto a=original_array(object,"hypo_step: expected an array-like read input");
        keep.push_back(a);
        if (a.flags() & py::array::c_style) inputs.push_back(byte_span(a));
        else strided.push_back(a);
    };
    for (auto object:originals) original_input(object);
    if (!damage.is_none()) {
        const auto fields=py::cast<py::tuple>(damage);
        for (py::ssize_t k=0;k<18;++k) original_input(fields[k]);
    }
    for (size_t a=0;a<own.size();++a) {
        for (size_t b=a+1;b<own.size();++b)
            if (spans_overlap(own[a],own[b])) throw std::invalid_argument("hypo_step: in/out arrays overlap");
        for (const auto& input:inputs)
            if (spans_overlap(own[a],input)) throw std::invalid_argument("hypo_step: an in/out array overlaps an input");
    }
    if (!strided.empty()) {
        auto shares=py::module_::import("numpy").attr("shares_memory");
        for (auto output:mutable_arrays) for (const auto& input:strided)
            if (py::cast<bool>(shares(output,input)))
                throw std::invalid_argument("hypo_step: an in/out array overlaps an input");
    }
}

static hstep::Scratch hypo_scratch(double* sd,bool* sb,std::int64_t* sl,size_t n) {
    hstep::Scratch sc{};
    sc.s_tr=sd; sc.seq_tr=sd+6*n; sc.seq_o=sd+7*n; sc.eqp_o=sd+8*n; sc.scale=sd+9*n;
    sc.scale_pre=sd+10*n; sc.dep=sd+11*n; sc.yield_el=sd+12*n; sc.d_dep=sd+13*n;
    sc.d_ep=sd+14*n; sc.d_q=sd+15*n; sc.d_p=sd+16*n; sc.d_J=sd+17*n; sc.d_ln=sd+18*n;
    sc.mask=sb; sc.allow=sb+n; sc.active=sb+2*n;
    sc.ev=sl; sc.d_idx=sl+2*n;
    return sc;
}

// Fresh output owners live across the GIL release. The native record holds
// pointers into these arrays; result() retains them in the returned tuple.
struct HypoStepOutput {
    py::array_t<double> work,pdi,plate,bullet,omega,D,dD,trunc;
    py::array_t<bool> bad;
    hstep::Outputs native{};
    const bool reduced,has_damage;

    HypoStepOutput(size_t n,size_t n_plate,bool totals,bool damage)
        : work(py::ssize_t(n)),pdi(py::ssize_t(n)),plate(py::ssize_t(n_plate)),
          bullet(py::ssize_t(totals ? 0 : n-n_plate)),reduced(totals),has_damage(damage) {
        native={work.mutable_data(),pdi.mutable_data(),totals ? nullptr : plate.mutable_data(),
                totals ? nullptr : bullet.mutable_data(),nullptr,nullptr,nullptr,nullptr,nullptr};
        if (damage) {
            const auto size=py::ssize_t(n);
            omega=py::array_t<double>{size}; D=py::array_t<double>{size}; dD=py::array_t<double>{size};
            trunc=py::array_t<double>{size}; bad=py::array_t<bool>{size};
            native.omega=omega.mutable_data(); native.D=D.mutable_data(); native.dD=dD.mutable_data();
            native.trunc=trunc.mutable_data(); native.bad=bad.mutable_data();
        }
    }

    py::tuple result(const hstep::Evidence& ev,const hstep::Scratch& sc) const {
        py::list counters;
        for (std::int64_t v:{ev.n_fail,ev.trd_count,ev.trd_first,ev.n_clamp,ev.incr_count}) counters.append(v);
        for (std::int64_t v:ev.incr_idx) counters.append(v);
        counters.append(ev.p_count);
        for (std::int64_t v:ev.p_idx) counters.append(v);
        for (std::int64_t v:ev.s_first) counters.append(v);
        for (std::int64_t v:{ev.seq_first,ev.mean_first,std::int64_t(ev.any_bad_trial),ev.n_flow,ev.radial_count,ev.radial_j,
                ev.radial_lane,ev.scale_count,ev.scale_first,ev.eqp_count,ev.eqp_first,ev.m,std::int64_t(ev.damage_bits)})
            counters.append(v);
        py::list values;
        for (const double* group:{ev.incr_K,ev.incr_trd,ev.p_before,ev.p_trd,ev.p_K})
            for (int k=0;k<5;++k) values.append(group[k]);
        values.append(ev.radial_seq);
        if (ev.status)
            return py::make_tuple(ev.status,ev.message,py::tuple(counters),py::tuple(values),ev.max_dep,
                                  py::none(),py::none(),py::none(),py::none(),py::none(),py::none());
        py::object damage_out=py::none(),damage_in=py::none();
        if (has_damage) damage_out=py::make_tuple(omega,D,dD,trunc,bad);
        if (ev.damage_bits) {
            const size_t m=size_t(ev.m);
            py::array_t<std::int64_t> idx{py::ssize_t(m)};
            std::copy(sc.d_idx,sc.d_idx+m,idx.mutable_data());
            py::list rows; rows.append(idx);
            for (const double* r:{sc.d_dep,sc.d_ep,sc.d_q,sc.d_p,sc.d_J,sc.d_ln}) {
                py::array_t<double> a{py::ssize_t(m)};
                std::copy(r,r+m,a.mutable_data()); rows.append(a);
            }
            damage_in=py::tuple(rows);
        }
        if (reduced) {
            const double plate_work=ev.work.body[0].value(),bullet_work=ev.work.body[1].value();
            // Same 11-item envelope; slot 7 holds (total, plate, projectile).
            return py::make_tuple(ev.status,ev.message,py::tuple(counters),py::tuple(values),ev.max_dep,
                work,pdi,py::make_tuple(plate_work+bullet_work,plate_work,bullet_work),py::none(),damage_out,damage_in);
        }
        return py::make_tuple(ev.status,ev.message,py::tuple(counters),py::tuple(values),ev.max_dep,
                              work,pdi,plate,bullet,damage_out,damage_in);
    }
};

py::tuple hypo_step_py(double dt, const py::object& trace_obj, const py::object& deviator_obj, const py::object& L_obj,
                       const py::object& rotation_obj, const std::string& rate,
                       const py::object& offsets_obj, const py::object& counts_obj, const py::object& cells_obj,
                       const py::object& points_obj, const py::object& mgp_obj, const py::object& J_obj, double j_min,
                       const py::object& kappa_obj, const py::object& mu_obj, const py::object& p_bound_obj, const py::object& p_obj, const py::object& seq_obj, const py::object& eqp_obj,
                       const py::object& s11_obj, const py::object& s22_obj, const py::object& s33_obj,
                       const py::object& s12_obj, const py::object& s23_obj, const py::object& s13_obj,
                       const py::object& excluded_obj, const py::object& A_obj, const py::object& B_obj, const py::object& nn_obj, const py::object& C_obj,
                       const py::object& cap_obj, const py::object& epsdot0_obj, const py::object& mm_obj, bool use_rate, const py::object& mat_obj,
                       const py::object& damage_obj, const py::object& D_work_obj, const py::object& scratch_d_obj,
                       const py::object& scratch_b_obj, const py::object& scratch_l_obj,
                       const py::object& cell_increment_obj, bool work_totals) {
    if (!(std::isfinite(dt) && dt > 0.0)) throw std::invalid_argument("hypo_step: dt must be finite and positive");
    const int code = rate == "gn" ? 0 : rate == "jaumann" ? 1 : -1;
    if (code < 0) throw std::invalid_argument("unknown objective stress rate");
    if (code != 0 && L_obj.is_none()) throw std::invalid_argument("trial_stress: rate requires velocity-gradient inputs");
    const Arr trace=trace_obj.is_none() ? Arr(py::ssize_t(0)) : py::cast<Arr>(trace_obj),
              deviator=py::cast<Arr>(deviator_obj), mgp=py::cast<Arr>(mgp_obj),
              kappa=py::cast<Arr>(kappa_obj), mu=py::cast<Arr>(mu_obj), p_bound=py::cast<Arr>(p_bound_obj),
              A=py::cast<Arr>(A_obj), B=py::cast<Arr>(B_obj), nn=py::cast<Arr>(nn_obj), C=py::cast<Arr>(C_obj),
              cap=py::cast<Arr>(cap_obj), epsdot0=py::cast<Arr>(epsdot0_obj), mm=py::cast<Arr>(mm_obj);
    const size_t n = mats3(deviator, "Ddev");
    std::vector<py::array> keep;
    std::vector<ByteSpan> inputs, own;
    auto input = [&](const Arr& a) -> const double* {
        inputs.push_back(byte_span(a));
        return a.data();
    };
    auto lanes = [&](const Arr& a, const char* what) -> const double* { same_lanes(a, n, what); return input(a); };
    auto opt_lanes = [&](const py::object& obj, const char* what) -> const double* {
        if (obj.is_none()) return nullptr;
        Arr a = py::cast<Arr>(obj); keep.push_back(a); return lanes(a, what);
    };
    auto opt_mats = [&](const py::object& obj, const char* what) -> const double* {
        if (obj.is_none()) return nullptr;
        Arr a = py::cast<Arr>(obj); keep.push_back(a); same_mats3(a, n, what); return input(a);
    };
    hstep::Inputs in{};
    in.n = n; in.dt = dt; in.rate = code;
    if (!trace_obj.is_none()) in.trace = lanes(trace,"trace");
    if (trace_obj.is_none() && cell_increment_obj.is_none())
        throw std::invalid_argument("hypo_step: trace or a cell increment is required");
    if (!cell_increment_obj.is_none() && (code!=0 || !L_obj.is_none()))
        throw std::invalid_argument("hypo_step: direct increments require a supplied objective rotation");
    in.deviator = input(deviator);  // mats3 already established n and the 3x3 shape
    in.L = opt_mats(L_obj, "L");
    in.rotation = opt_mats(rotation_obj, "rotation");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    const auto counts = integer_indices(counts_obj, "counts");
    Elements E = elements_of(offsets, counts, n);
    in.n_el = E.n_el; in.off = E.off;
    if (!cell_increment_obj.is_none()) {
        Arr a=py::cast<Arr>(cell_increment_obj); keep.push_back(a);
        if (lanes_of(a,"cell increment")!=E.n_el)
            throw std::invalid_argument("cell increment: expected one value per element");
        in.cell_increment=input(a);
    }
    if (cells_obj.is_none() == points_obj.is_none())
        throw std::invalid_argument("hypo_step: give exactly one of the per-element and the per-point activity");
    if (!cells_obj.is_none()) {
        Arr a = py::cast<Arr>(cells_obj); keep.push_back(a);
        if (lanes_of(a, "cell activity") != E.n_el) throw std::invalid_argument("cell activity: expected one value per element");
        in.cell_activity = input(a);
    }
    in.point_activity = opt_lanes(points_obj, "point activity");
    in.mgp = lanes(mgp, "mgp_diag");
    in.J = opt_lanes(J_obj, "J");
    in.j_min = j_min;
    in.kappa = lanes(kappa, "kappa"); in.mu = lanes(mu, "mu"); in.p_bound = lanes(p_bound, "p_bound");
    if (!excluded_obj.is_none()) {
        ArrB x = py::cast<ArrB>(excluded_obj); keep.push_back(x);
        if (x.ndim() != 1 || size_t(x.shape(0)) != n) throw std::invalid_argument("excluded: expected (n,) bool");
        inputs.push_back(byte_span(x));
        in.excluded = x.data();
    }
    in.card = hypo::Card{lanes(A, "A"), lanes(B, "B"), lanes(nn, "n"), lanes(C, "C"), lanes(cap, "cap"),
                         lanes(epsdot0, "epsdot0"), lanes(mm, "m"), nullptr};
    in.use_rate = use_rate;
    ArrI mat = py::cast<ArrI>(mat_obj); keep.push_back(mat);
    if (mat.ndim() != 1 || size_t(mat.shape(0)) != n) throw std::invalid_argument("mat_idx: expected (n,) integers");
    inputs.push_back(byte_span(mat));
    in.mat_idx = mat.data();
    hstep::Damage damage{};
    if (!damage_obj.is_none()) {
        damage=hypo_damage_input(damage_obj,n,keep,inputs);
        in.damage=&damage;
    }
    in.D_work = opt_lanes(D_work_obj, "D (work)");
    hstep::History h{};
    h.p = own_storage<double>(p_obj, keep, 0, n, "p");
    h.seq = own_storage<double>(seq_obj, keep, 0, n, "seq");
    h.eqp = own_storage<double>(eqp_obj, keep, 0, n, "eqp");
    const py::object* stress[6] = {&s11_obj, &s22_obj, &s33_obj, &s12_obj, &s23_obj, &s13_obj};
    for (int k = 0; k < 6; ++k) h.s[k] = own_storage<double>(*stress[k], keep, 0, n, "stress component");
    double* sd = own_storage<double>(scratch_d_obj, keep, 19, n, "hypo_step scratch (float64)");
    bool* sb = own_storage<bool>(scratch_b_obj, keep, 3, n, "hypo_step scratch (bool)");
    std::int64_t* sl = own_storage<std::int64_t>(scratch_l_obj, keep, 0, 3 * n, "hypo_step scratch (int64)");
    for (double* p : {h.p, h.seq, h.eqp, h.s[0], h.s[1], h.s[2], h.s[3], h.s[4], h.s[5]})
        own.push_back({reinterpret_cast<const char*>(p), n * sizeof(double)});
    own.push_back({reinterpret_cast<const char*>(sd), 19 * n * sizeof(double)});
    own.push_back({reinterpret_cast<const char*>(sb), 3 * n * sizeof(bool)});
    own.push_back({reinterpret_cast<const char*>(sl), 3 * n * sizeof(std::int64_t)});
    check_hypo_aliases(own,inputs,keep,
        {trace_obj,deviator_obj,L_obj,rotation_obj,offsets_obj,counts_obj,cells_obj,points_obj,mgp_obj,J_obj,
         kappa_obj,mu_obj,p_bound_obj,excluded_obj,A_obj,B_obj,nn_obj,C_obj,cap_obj,epsdot0_obj,mm_obj,mat_obj,
         D_work_obj,cell_increment_obj},damage_obj,
        {p_obj,seq_obj,eqp_obj,s11_obj,s22_obj,s33_obj,s12_obj,s23_obj,s13_obj,scratch_d_obj,scratch_b_obj,scratch_l_obj});
    auto sc=hypo_scratch(sd,sb,sl,n);
    size_t n_plate = 0;
    if (!work_totals) for (size_t q=0;q<n;++q) n_plate+=in.mat_idx[q]==0 ? 1 : 0;
    HypoStepOutput output(n,n_plate,work_totals,in.damage!=nullptr);
    hstep::Evidence ev;
    {
        py::gil_scoped_release release;
        // the demand: the previous call's flowing-lane count (0 at the first call and after a status other than
        // 0), kept here so the per-update path carries no host-side state
        const std::uint32_t demand = g_hs_demand;
        g_hs_demand = 0;
        hteam::step(in, h, sc, output.native, ev, g_hs_services, demand, g_hs_demand_min, g_hs_chunk_lanes, g_hs_stats,
                    g_threads.load(std::memory_order_relaxed));
        if (ev.status == 0)
            g_hs_demand = std::uint32_t(std::min<std::int64_t>(std::max<std::int64_t>(ev.n_flow, std::int64_t(0)), std::int64_t(UINT32_MAX)));
    }
    return output.result(ev,sc);
}

// first_nonfinite(arrays): (index of the first array holding a non-finite value, its first lane), or (-1, -1)
py::tuple first_nonfinite_py(const py::sequence& arrays) {
    std::vector<Arr> held;
    std::vector<const double*> data;
    std::vector<size_t> sizes;
    for (const auto& item : arrays) {
        held.push_back(py::cast<Arr>(item));
        data.push_back(held.back().data());
        sizes.push_back(size_t(held.back().size()));
    }
    hstep::FirstBad r{-1, -1};
    {
        py::gil_scoped_release release;
        r = hstep::first_nonfinite(data, sizes);
    }
    return py::make_tuple(r.array, r.lane);
}

// eqp_crossing(eqp, calib, cells|None, mask|None, offsets): the first existing lane beyond its limit, or -1
std::int64_t eqp_crossing_py(const Arr& eqp, const Arr& calib, const py::object& cells_obj, const py::object& mask_obj,
                     const py::object& offsets_obj) {
    const size_t n = lanes_of(eqp, "eqp");
    const double* pc = same_lanes(calib, n, "calib");
    const auto offsets = integer_indices(offsets_obj, "offsets");
    if (offsets.ndim() != 1 || offsets.shape(0) < 1) throw std::invalid_argument("offsets: expected (E+1,)");
    const size_t n_el = size_t(offsets.shape(0)) - 1;
    const std::int64_t* off = offsets.data();
    if (off[0] != 0 || off[n_el] != std::int64_t(n)) throw std::invalid_argument("offsets must cover every point from zero");
    for (size_t e = 0; e < n_el; ++e)
        if (off[e + 1] < off[e]) throw std::invalid_argument("offsets must not decrease");
    if (cells_obj.is_none() == mask_obj.is_none())
        throw std::invalid_argument("eqp_crossing: give exactly one of the per-element activity and the point mask");
    Arr cells = cells_obj.is_none() ? Arr(py::ssize_t(0)) : py::cast<Arr>(cells_obj);
    ArrB mask = mask_obj.is_none() ? ArrB(py::ssize_t(0)) : py::cast<ArrB>(mask_obj);
    if (!cells_obj.is_none() && lanes_of(cells, "cell activity") != n_el)
        throw std::invalid_argument("cell activity: expected one value per element");
    if (!mask_obj.is_none() && (mask.ndim() != 1 || size_t(mask.shape(0)) != n))
        throw std::invalid_argument("mask: expected (n,) bool");
    const double* pcells = cells_obj.is_none() ? nullptr : cells.data();
    const bool* pmask = mask_obj.is_none() ? nullptr : mask.data();
    const double* pe = eqp.data();
    py::gil_scoped_release release;
    return hstep::eqp_crossing(pe, pc, n, pcells, pmask, off, n_el);
}

PYBIND11_MODULE(_constitutive_cpp, m) {
    m.def("thermoelastic_advance", &thermoelastic_advance_py);
    m.def("hypo_thermal_volume", &hypo_thermal_volume_py);
    m.doc() = "the C++ plasticity kernels (execution.use_cpp)";
    m.attr("SOURCE_SHA256") = CONSTITUTIVE_CPP_SOURCE_SHA256;
    m.attr("OPENMP") = _OPENMP;  // compiler-supported OpenMP version, not a fabricated capability
    m.def("set_threads", &set_threads, py::arg("n"));
    m.def("get_threads", &get_threads);
    m.def("jc_sigma", &jc_sigma_py, py::arg("ep"), py::arg("ln_eps"), py::arg("A"), py::arg("B"), py::arg("n"), py::arg("C"), py::arg("cap"),
          py::arg("m") = py::none(), py::arg("theta") = py::none());
    m.def("jc_dsigma", &jc_dsigma_py, py::arg("ep"), py::arg("B"), py::arg("n"), py::arg("cap"));
    m.def("jc_plastic_work", &jc_plastic_work_py, py::arg("ep_old"), py::arg("dep"), py::arg("ln_eps"), py::arg("A"), py::arg("B"),
          py::arg("n"), py::arg("C"), py::arg("cap"),
          py::arg("m") = py::none(), py::arg("theta") = py::none());
    m.def("jc_ln_rate", &jc_ln_rate_py, py::arg("g"), py::arg("dt"), py::arg("epsdot0"));
    m.def("element_mean", &element_mean_py, py::arg("values"), py::arg("weights"), py::arg("offsets"), py::arg("counts"));
    m.def("element_mean_J", &element_mean_J_py, py::arg("J"), py::arg("weights"), py::arg("offsets"), py::arg("counts"), py::arg("j_min"));
    m.def("hypo_volumetric", &hypo_volumetric_py, py::arg("trD_dt"), py::arg("w_bbar"), py::arg("offsets"), py::arg("counts"), py::arg("kappa"),
          py::arg("p"), py::arg("p_bound"), py::arg("thermal_dvol") = py::none());
    m.def("det3_closed", &det3_closed_py, py::arg("A"));
    m.def("det3_lu", &det3_lu_py, py::arg("A"));
    m.def("polar3", &polar3_py, py::arg("F"), py::arg("sweeps") = 10, py::arg("v_start") = py::none());
    m.def("mult_principal_stress", &mult_principal_stress_py, py::arg("e"), py::arg("mu"));
    m.def("mult_q_of", &mult_q_of_py, py::arg("h"), py::arg("e"), py::arg("N"), py::arg("mu"), py::arg("J"));
    m.def("mult_dq_of", &mult_dq_of_py, py::arg("h"), py::arg("e"), py::arg("N"), py::arg("mu"), py::arg("J"));
    m.def("mult_ray_minimiser", &mult_ray_minimiser_py, py::arg("e"), py::arg("N"), py::arg("mu"), py::arg("J"), py::arg("g_ray"));
    m.def("mult_volumetric", &mult_volumetric_py, py::arg("kappa"), py::arg("Jv"), py::arg("j_c"));
    m.def("mult_trial_metric", &mult_trial_metric_py, py::arg("F"), py::arg("C"), py::arg("J_kin"));
    m.def("mult_assemble_stress", &mult_assemble_stress_py, py::arg("Q"), py::arg("s"), py::arg("J"));
    m.def("solve_j2_linear", &solve_j2_linear_py, py::arg("q0"), py::arg("k0"), py::arg("gmax"), py::arg("ep"), py::arg("y0"), py::arg("dt"),
          py::arg("A"), py::arg("B"), py::arg("n"), py::arg("C"), py::arg("cap"), py::arg("epsdot0"), py::arg("use_rate"), py::arg("g_offset"));
    m.def("hypo_return", &hypo_return_py, py::arg("s_trial"), py::arg("seq"), py::arg("eqp"), py::arg("mu"),
          py::arg("allow"), py::arg("active"), py::arg("dt"), py::arg("use_rate"), py::arg("A"), py::arg("B"), py::arg("n"), py::arg("C"), py::arg("cap"),
          py::arg("epsdot0"), py::arg("m"), py::arg("theta") = py::none());
    m.def("damage_step", &damage_step_py, py::arg("omega"), py::arg("D"), py::arg("idx"), py::arg("dep"), py::arg("ep_old"), py::arg("q"),
          py::arg("p"), py::arg("J"), py::arg("ln_rate_strength"), py::arg("dt"), py::arg("deletion"), py::arg("D1"), py::arg("D2"), py::arg("D3"),
          py::arg("D4"), py::arg("D5"), py::arg("epsdot0"), py::arg("rate_law"), py::arg("g_f"), py::arg("h_e"), py::arg("A"), py::arg("B"),
          py::arg("n"), py::arg("C"), py::arg("cap"), py::arg("m"), py::arg("theta") = py::none());
    m.def("damage_block_mean", &damage_block_mean_py, py::arg("values"), py::arg("weights"), py::arg("offsets"), py::arg("counts"));
    m.def("damage_element_failure", &damage_element_failure_py, py::arg("failed"), py::arg("offsets"), py::arg("counts"), py::arg("minimum")=py::none());
    m.def("damage_damaged_energy", &damage_damaged_energy_py, py::arg("a"), py::arg("b_plus"), py::arg("b_minus"), py::arg("D"), py::arg("weights"),
          py::arg("offsets"), py::arg("counts"));
    m.def("damage_dissip", &damage_dissipation_py, py::arg("weights"), py::arg("Y"), py::arg("dD"));
    m.def("element_J_min_parts", &element_J_min_parts_py, py::arg("act"), py::arg("v"), py::arg("j"));
    m.def("elements_with_points", &elements_with_points_py, py::arg("point_mask"), py::arg("gp2el"), py::arg("n_el"));
    m.def("collapsed_points", &collapsed_points_py, py::arg("sigma3"), py::arg("J"), py::arg("j_abort"), py::arg("sigma_abort"));
    m.def("collapse_evidence", &collapse_evidence_py, py::arg("sigma3"), py::arg("J"), py::arg("exist"));
    m.def("existing_field_stats", &existing_field_stats_py, py::arg("exist"), py::arg("s11"), py::arg("s22"), py::arg("s33"), py::arg("s12"), py::arg("s23"),
          py::arg("s13"), py::arg("eqp"));
    m.def("beyond_validity_parts", &beyond_validity_parts_py, py::arg("exist"), py::arg("J"), py::arg("j_min"));
    m.def("strain_energy_points", &strain_energy_points_py, py::arg("weight"), py::arg("p"), py::arg("s11"), py::arg("s22"), py::arg("s33"), py::arg("s12"),
          py::arg("s23"), py::arg("s13"), py::arg("kappa"), py::arg("mu"), py::arg("mgp_diag"), py::arg("gp_J"), py::arg("d"), py::arg("dbar"));
    m.def("hyper_energy_points", &hyper_energy_points_py, py::arg("weight"), py::arg("mgp_diag"), py::arg("w_ref"), py::arg("w_dev"), py::arg("u_plus"),
          py::arg("u_minus"), py::arg("d"), py::arg("dbar"));
    m.def("multiplicative_update", &multiplicative_update_py,
          "Finite-strain trial. Default outputs are independent arrays. Private scratch supplies "
          "(values[12,n], flags[3,n], optional release[n], optional tensors[12,n]); transient rows are "
          "borrowed until reuse and tuple slots 16/17 become substep-count/direction-lag scalars.",
          py::arg("F"), py::arg("cpinv"), py::arg("eqp"), py::arg("dt"), py::arg("mu"), py::arg("kappa"),
          py::arg("A"), py::arg("B"), py::arg("n"), py::arg("C"), py::arg("cap"), py::arg("epsdot0"), py::arg("use_rate"), py::arg("allow"),
          py::arg("j_comp_min"), py::arg("j_min"), py::arg("want_tensors"), py::arg("J_vol"), py::arg("eig_w"), py::arg("eig_Q"), py::arg("Finv"),
          py::arg("m"), py::arg("theta") = py::none(), py::arg("J_th_bar") = py::none(), py::arg("want_release") = true,
          py::arg("scratch") = py::none());
    m.def("eigh3", &eigh3_py, py::arg("A"), py::arg("sweeps") = 8);
    m.def("svd3", &svd3_py, py::arg("F"), py::arg("sweeps") = 10);
    m.def("gp_gradients", &gp_gradients_py, py::arg("a"), py::arg("nv"), py::arg("elverts"), py::arg("gp2el"), py::arg("gradN"));
    m.def("gp_deformation", &gp_deformation_py, py::arg("a"), py::arg("nv"), py::arg("elverts"), py::arg("gp2el"), py::arg("gradN"), py::arg("j_inv_min"));
    m.def("gp_rates", &gp_rates_py, py::arg("a"), py::arg("nv"), py::arg("elverts"), py::arg("gp2el"), py::arg("gradN"), py::arg("inverse"), py::kw_only(), py::arg("need_velocity_gradient"));
    m.def("gp_prepared", &gp_prepared_py, py::arg("u"), py::arg("v"), py::arg("nv"), py::arg("elverts"),
          py::arg("gp2el"), py::arg("gradN"), py::arg("offsets"), py::arg("j_inv_min"),
          py::kw_only(), py::arg("need_velocity_gradient"), py::arg("need_force_diagonal")=true);
    m.def("table_piola_scatter", &table_piola_scatter_py, py::arg("elverts"), py::arg("offsets"), py::arg("gradN"),
          py::arg("weights"), py::arg("activity"), py::arg("piola"), py::arg("nv"));
    m.def("table_internal_force", &table_internal_force_py, py::arg("elverts"), py::arg("offsets"), py::arg("gradN"),
          py::arg("weights"), py::arg("activity"), py::arg("cofactor"), py::arg("s11"), py::arg("s22"), py::arg("s33"),
          py::arg("s12"), py::arg("s23"), py::arg("s13"), py::arg("p"), py::arg("damage"), py::arg("dbar"),
          py::arg("q"), py::arg("nv"));
    m.def("trial_stress", &trial_stress_py, py::arg("stress"), py::arg("Ddev"), py::arg("mu"), py::arg("dt"), py::arg("activity"), py::kw_only(),
          py::arg("rate"), py::arg("rotation") = py::none(), py::arg("L") = py::none(), py::arg("out") = py::none());
    m.def("deformation", &deformation_py, py::arg("grad_u"), py::arg("j_inv_min"));
    m.def("spatial_rates", &spatial_rates_py, py::arg("grad_v"), py::arg("Finv"));
    m.def("rotation_increment", &rotation_increment_py, py::arg("r_new"), py::arg("r_old"), py::arg("out") = py::none());
    m.def("trial_gn", &trial_gn_py, py::arg("dR"), py::arg("S_old"), py::arg("D_dev"), py::arg("mu"), py::arg("dt"));
    m.def("trial_jaumann", &trial_jaumann_py, py::arg("L"), py::arg("S_old"), py::arg("D_dev"), py::arg("mu"), py::arg("dt"));
    m.def("deviatoric", &deviatoric_py, py::arg("S"));
    m.def("von_mises", &von_mises_py, py::arg("S"));
    m.def("hypo_step", &hypo_step_py,
          "Fused local material trial. cell_increment supplies log-volume per cell and dimensionless deviator; "
          "otherwise trace/deviator are rates. work_totals replaces body arrays in slots 7/8 with "
          "(total, plate, projectile)/None; per-point work remains in slot 6.",
          py::arg("dt"), py::arg("trace"), py::arg("deviator"), py::arg("L"),
          py::arg("rotation"), py::arg("rate"), py::arg("offsets"), py::arg("counts"),
          py::arg("cell_activity"), py::arg("point_activity"), py::arg("mgp_diag"), py::arg("J"), py::arg("j_min"),
          py::arg("kappa"), py::arg("mu"), py::arg("p_bound"),
          py::arg("p"), py::arg("seq"), py::arg("eqp"), py::arg("s11"), py::arg("s22"),
          py::arg("s33"), py::arg("s12"), py::arg("s23"), py::arg("s13"), py::arg("excluded"), py::arg("A"),
          py::arg("B"), py::arg("n"), py::arg("C"), py::arg("cap"), py::arg("epsdot0"), py::arg("m"),
          py::arg("use_rate"), py::arg("mat_idx"), py::arg("damage"), py::arg("D_work"), py::arg("scratch_d"),
          py::arg("scratch_b"), py::arg("scratch_l"), py::arg("cell_increment") = py::none(),
          py::arg("work_totals") = false);
    m.def("material_increment", &material_increment_py, py::arg("current"), py::arg("previous"),
          py::arg("weights"), py::arg("offsets"), py::arg("counts"), py::arg("enabled"),
          py::arg("rate"), py::arg("total_rotation") = py::none());
    // Lending setup: services address (0 unbinds), minimum demand and target range size in points.
    m.def("set_hypo_step_lending", &set_hypo_step_lending, py::arg("address"), py::arg("demand_min") = std::int64_t(1024),
          py::arg("chunk_lanes") = std::int64_t(64));
    m.def("hypo_step_lending", &hypo_step_lending_py);
    m.def("first_nonfinite", &first_nonfinite_py, py::arg("arrays"));
    m.def("eqp_crossing", &eqp_crossing_py, py::arg("eqp"), py::arg("calib"), py::arg("cell_activity"),
          py::arg("point_mask"), py::arg("offsets"));
}
