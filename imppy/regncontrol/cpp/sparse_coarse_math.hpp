// One numerical implementation for the isolated Linux workers.
// The host supplies immutable input bytes, a bounded output mapping and
// the measured page size; all original-row and optimizer work gates remain.
#pragma once
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <vector>
#include "sparse_coarse_protocol.hpp"
#include "qp_proposal_context.hpp"
#include "piqp/piqp.hpp"
namespace mk::sparse_worker {
namespace wire=mk::sparse_wire;
static int validate_component(const wire::Input& h,const std::int64_t* ptr,
        const std::int64_t* index,const double* values,const double* rhs,
        const double* pi,const double* alpha,double& tau,double& gap) {
        if(ptr[0] || ptr[h.m]!=static_cast<std::int64_t>(h.nnz))return 68;
        tau=std::numeric_limits<double>::infinity();double rhsnorm=0.;
        for(std::uint64_t j=0;j<h.m;++j) {
            if(ptr[j]<0 || ptr[j]>ptr[j+1] || ptr[j+1]>static_cast<std::int64_t>(h.nnz)
                    || !std::isfinite(rhs[j]) || !std::isfinite(pi[j]) || pi[j]<0.
                    || !std::isfinite(alpha[j]) || alpha[j]<0.)return 69;
            // PIQP represents a lower bound <= -PIQP_INF as absent. Refuse
            // this vendor-specific finite range before setup, rather than
            // silently dropping an original constraint. This is a proposer
            // domain limit, not a physical contact or distortion threshold.
            if(rhs[j]<=-PIQP_INF)return 71;
            tau=std::min(tau,std::min(pi[j],alpha[j]));rhsnorm=std::max(rhsnorm,std::abs(rhs[j]));
            std::int64_t previous=-1;
            for(auto k=ptr[j];k<ptr[j+1];++k) {
                if(index[k]<=previous || index[k]>=static_cast<std::int64_t>(h.n)
                        || !std::isfinite(values[k]))return 70;
                previous=index[k];
            }
        }
        gap=tau*std::max(rhsnorm,tau);
        if(!(tau>0.) || !(gap>0.) || !std::isfinite(gap))return 71;
    return 0;
}
// Pinned Eigen AMD uses signed storage indices for its full symmetric graph,
// elbow allocation, mark/hash sums and 8*(k+1) workspace. This sufficient bound
// also covers worst-case triangular factor fill; it is not a matrix-size limit.
// Unsupported dimensions/providers keep the original I64 numerical path.
static bool local_i32_index_domain(std::uint64_t n,std::uint64_t m,std::uint64_t nnz) noexcept {
#if EIGEN_WORLD_VERSION==3 && EIGEN_MAJOR_VERSION==4 && EIGEN_MINOR_VERSION==0
    constexpr std::uint64_t limit=std::numeric_limits<std::int32_t>::max();
    // The short-circuit precedes subtraction, addition and quadratic products.
    // Then k<=INT32_MAX, so every following expression fits unsigned I64.
    if(n>limit || m>limit || nnz>limit || n>limit-m)return false;
    const std::uint64_t k=n+m;
    return k*(k+1)/2<=limit && 2*k*k+8*k+8<=limit;
#else
    (void)n;(void)m;(void)nnz;
    return false;
#endif
}
template<typename I>
static int solve_component_indexed(const wire::Input& h,const std::int64_t* ptr,
        const std::int64_t* index,const double* values,const double* rhs,
        const double* pi,const double* alpha,double tau,double gap,wire::Output* result,
        const double* primal_start=nullptr,const double* dual_start=nullptr) {
    auto* mu=reinterpret_cast<double*>(result+1);
        using Sparse=Eigen::SparseMatrix<double,Eigen::ColMajor,I>;
        using WireRowSparse=Eigen::SparseMatrix<double,Eigen::RowMajor,std::int64_t>;
        using Vector=Eigen::VectorXd;
        Sparse C=Eigen::Map<const WireRowSparse>(h.m,h.n,h.nnz,ptr,index,values);
        Sparse H(h.n,h.n);H.setIdentity();Sparse A(0,h.n);
        Vector g=Vector::Zero(h.n),b(0),lower=Eigen::Map<const Vector>(rhs,h.m);
        Vector upper=Vector::Constant(h.m,std::numeric_limits<double>::infinity());
        // Optional normalized hints are borrowed from this sealed input only.
        // Cold setup/solve and every original-row/work/resource gate remain.
        piqp::SparseSolver<double,I> qp;
        qp.settings().eps_abs=tau;qp.settings().eps_rel=0.;
        qp.settings().check_duality_gap=true;
        qp.settings().eps_duality_gap_abs=gap;qp.settings().eps_duality_gap_rel=0.;
        qp.settings().max_iter=wire::max_outer;
        qp.settings().iterative_refinement_max_iter=wire::max_refine;
        qp.settings().iterative_refinement_eps_abs=std::min(1e-12,tau);
        qp.settings().iterative_refinement_eps_rel=0.;
        qp.settings().kkt_solver=piqp::KKTSolver::sparse_ldlt;
        qp.settings().num_threads=1;
        qp.settings().compute_timings=false;qp.settings().verbose=false;
        mk::qp_proposal::budget={};
        mk::qp_proposal::row_gate.configure(h.n,h.m,ptr,index,values,rhs,pi,alpha);
        qp.setup(H,g,A,b,C,lower,upper);
        const mk::qp_proposal::FullInteriorWorkerScope full_interior_scope;
        const auto status = !primal_start ? qp.solve()
            : dual_start ? qp.solve(Eigen::Map<const Vector>(primal_start,h.n),
                                   Eigen::Map<const Vector>(dual_start,h.m))
                         : qp.solve(Eigen::Map<const Vector>(primal_start,h.n));
        bool proper=status==piqp::PIQP_SOLVED || status==piqp::PIQP_MAX_ITER_REACHED;
        const auto& work=mk::qp_proposal::budget;
        if(qp.result().info.iter<0 || qp.result().info.iter>wire::max_outer
                || work.outer!=static_cast<std::uint64_t>(qp.result().info.iter)
                || work.stage>wire::max_inner || work.total>wire::max_outer*wire::max_inner)return 73;
        if(!qp.result().x.allFinite())proper=false;
        for(std::uint64_t j=0;j<h.m;++j) {
            const double raw=qp.result().z_l[j];
            if(!std::isfinite(raw))proper=false;
            mu[j]=raw>0. ? raw : 0.;
        }
        // Commit a complete result header last. Partial writes or signals are
        // bounded failed proposals, never partly accepted multipliers.
        *result={wire::output_magic,wire::version,h.m,static_cast<std::uint64_t>(proper),
                 work.outer,work.total,wire::output_bytes(h.m),REGNCONTROL_CPP_SOURCE_SHA256};
        return 0;
}
static int solve_component(const wire::Input& h,const std::int64_t* ptr,
        const std::int64_t* index,const double* values,const double* rhs,
        const double* pi,const double* alpha,double tau,double gap,wire::Output* result,
        const double* primal_start=nullptr,const double* dual_start=nullptr) {
    if(local_i32_index_domain(h.n,h.m,h.nnz))
        return solve_component_indexed<std::int32_t>(h,ptr,index,values,rhs,pi,alpha,tau,gap,result,primal_start,dual_start);
    return solve_component_indexed<std::int64_t>(h,ptr,index,values,rhs,pi,alpha,tau,gap,result,primal_start,dual_start);
}
struct ComponentArrays {
    const std::int64_t* ptr;
    const std::int64_t* index;
    const double* values;
    const double* rhs;
    const double* pi;
    const double* alpha;
};
static ComponentArrays component_arrays(const wire::Input& h) {
    const auto* ptr=reinterpret_cast<const std::int64_t*>(&h+1);
    const auto* index=ptr+h.m+1;
    const auto* values=reinterpret_cast<const double*>(index+h.nnz);
    const auto* rhs=values+h.nnz;const auto* pi=rhs+h.m;const auto* alpha=pi+h.m;
    return {ptr,index,values,rhs,pi,alpha};
}
template<class MapOutput>
static int solve_batch(const void* input,std::uint64_t input_size,std::uint64_t output_size,
                      std::uint64_t total,std::uint64_t retained,std::uint64_t expected,std::uint64_t page,MapOutput& map_output) {
    const auto& header=*static_cast<const wire::BatchInput*>(input);
    if(header.magic!=wire::batch_input_magic
            || (header.version!=wire::batch_version && header.version!=wire::warm_batch_version)
            || !header.components || header.components>INT_MAX || !header.all_rows || header.all_rows>INT_MAX
            || header.components>header.all_rows || header.bytes!=input_size || header.output_bytes!=output_size
            || header.max_units!=wire::batch_max_units
            || std::memcmp(header.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0)return 67;
    auto in=wire::add(sizeof(wire::BatchInput),wire::mul(sizeof(wire::BatchComponent),header.components));
    if(in>input_size)return 67;
    if(!page)return 67;
    const auto reserved=wire::batch_reserved_bytes(retained,input_size,output_size,header.all_rows,page);
    if(total%static_cast<std::uint64_t>(page) || reserved>=wire::memory_limit || total-reserved!=expected
            || wire::mul(4096,header.components)>retained)return 67;
    const auto* descriptors=reinterpret_cast<const wire::BatchComponent*>(&header+1);
    std::uint64_t out=sizeof(wire::BatchOutput),rows=0,previous=0;
    struct Policy {double tau=0.,gap=0.;};
    std::vector<Policy> policies(static_cast<std::size_t>(header.components));
    for(std::uint64_t j=0;j<header.components;++j) {
        const auto& d=descriptors[j];
        if(!d.n || !d.m || d.n>INT_MAX || d.m>INT_MAX || d.nnz>INT_MAX
                || d.ordinal>=header.all_rows || (j && d.ordinal<=previous)
                || d.input_offset!=in || d.output_offset!=out
                || (d.input_bytes!=wire::input_bytes(d.m,d.nnz)
                    && (header.version!=wire::warm_batch_version
                        || (d.input_bytes!=wire::input_bytes(d.m,d.nnz,d.n)
                            && d.input_bytes!=wire::input_bytes(d.m,d.nnz,d.n,d.m))))
                || d.output_bytes!=wire::output_bytes(d.m))return 67;
        in=wire::add(in,d.input_bytes);out=wire::add(out,d.output_bytes);rows=wire::add(rows,d.m);
        if(in>input_size || out>output_size || rows>header.all_rows)return 67;
        previous=d.ordinal;
        const auto& h=*reinterpret_cast<const wire::Input*>(static_cast<const char*>(input)+d.input_offset);
        if(h.magic!=wire::input_magic || h.version!=wire::version || h.n!=d.n || h.m!=d.m || h.nnz!=d.nnz
                || h.outer!=wire::max_outer || h.bytes!=d.input_bytes
                || std::memcmp(h.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0)return 67;
        const auto a=component_arrays(h);
        const int error=validate_component(h,a.ptr,a.index,a.values,a.rhs,a.pi,a.alpha,policies[j].tau,policies[j].gap);
        if(error)return error;
        const auto* primal=a.alpha+h.m;
        if(d.input_bytes!=wire::input_bytes(d.m,d.nnz))
            for(std::uint64_t k=0;k<h.n;++k)if(!std::isfinite(primal[k]))return 70;
        if(d.input_bytes==wire::input_bytes(d.m,d.nnz,d.n,d.m))
            for(std::uint64_t k=0;k<h.m;++k)if(!std::isfinite(primal[h.n+k]) || primal[h.n+k]<0.)return 70;
    }
    if(in!=input_size || out!=output_size)return 67;
    void* output=map_output(output_size);
    if(!output)return 72;
    auto* result=static_cast<wire::BatchOutput*>(output);
    mk::qp_proposal::BatchCounts counts;
    struct Context {
        explicit Context(mk::qp_proposal::BatchCounts& value) {mk::qp_proposal::batch_counts=&value;}
        ~Context(){mk::qp_proposal::batch_counts=nullptr;mk::qp_proposal::row_gate=mk::qp_proposal::RowGate{};}
    } context(counts);
    bool proper=true;
    try {
        for(std::uint64_t j=0;j<header.components;++j) {
            const auto& d=descriptors[j];
            const auto& h=*reinterpret_cast<const wire::Input*>(static_cast<const char*>(input)+d.input_offset);
            const auto a=component_arrays(h);
            auto* r=reinterpret_cast<wire::Output*>(static_cast<char*>(output)+d.output_offset);
            const auto* primal=d.input_bytes!=wire::input_bytes(d.m,d.nnz) ? a.alpha+h.m : nullptr;
            const auto* dual=d.input_bytes==wire::input_bytes(d.m,d.nnz,d.n,d.m) ? primal+h.n : nullptr;
            const int error=solve_component(h,a.ptr,a.index,a.values,a.rhs,a.pi,a.alpha,policies[j].tau,policies[j].gap,r,primal,dual);
            mk::qp_proposal::row_gate=mk::qp_proposal::RowGate{};
            if(error || r->proper!=1){proper=false;break;}
        }
    } catch(const std::exception&) {proper=false;}
    // One final commit: spent failed-component charges stay in the ledger.
    *result={wire::batch_output_magic,header.version,header.components,
             static_cast<std::uint64_t>(proper),counts.outer,counts.total,output_size,REGNCONTROL_CPP_SOURCE_SHA256};
    return 0;
}
// One request on (input_fd, output_fd): the unchanged one-shot body. `extended`
// is the one-shot argc==4 route (admitted workspace + retained + expected).
template<class MapOutput>
static int run_request_bytes(const void* input_data,std::uint64_t input_size,std::uint64_t output_size,
                       bool extended,std::uint64_t total,std::uint64_t retained,std::uint64_t expected,
                       std::uint64_t page,MapOutput& map_output) {
    try {
        if(input_size<sizeof(wire::Input)
                || (extended && input_size>wire::memory_limit))return 65;
        const auto& h=*static_cast<const wire::Input*>(input_data);
        if(h.magic==wire::batch_input_magic) {
            if(!extended)return 64;
            return solve_batch(input_data,static_cast<std::uint64_t>(input_size),
                               static_cast<std::uint64_t>(output_size),total,retained,expected,page,map_output);
        }
        if(h.magic!=wire::input_magic || h.version!=wire::version
                || std::memcmp(h.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0 || !h.n || !h.m
                || h.n>INT_MAX || h.m>INT_MAX || h.nnz>INT_MAX
                || h.outer!=wire::max_outer
                || (h.bytes!=wire::input_bytes(h.m,h.nnz) && h.bytes!=wire::input_bytes(h.m,h.nnz,h.n)
                    && h.bytes!=wire::input_bytes(h.m,h.nnz,h.n,h.m))
                || h.bytes!=static_cast<std::uint64_t>(input_size)
                || wire::output_bytes(h.m)!=static_cast<std::uint64_t>(output_size))return 67;
        const auto* ptr=reinterpret_cast<const std::int64_t*>(&h+1);
        const auto* index=ptr+h.m+1;
        const auto* values=reinterpret_cast<const double*>(index+h.nnz);
        const auto* rhs=values+h.nnz;const auto* pi=rhs+h.m;const auto* alpha=pi+h.m;
        const bool warm=h.bytes!=wire::input_bytes(h.m,h.nnz);
        const bool paired=h.bytes==wire::input_bytes(h.m,h.nnz,h.n,h.m);
        if(extended) {
            if(!page)return 67;
            const auto reserved=wire::reserved_bytes(retained,h.m,h.nnz,h.n,warm,page,paired);
            if(total%static_cast<std::uint64_t>(page) || reserved>=wire::memory_limit
                    || total-reserved!=expected)return 67;
        }
        const auto* primal_start=alpha+h.m;
        const auto* dual_start=paired ? primal_start+h.n : nullptr;
        if(warm)for(std::uint64_t j=0;j<h.n;++j)if(!std::isfinite(primal_start[j]))return 70;
        if(paired)for(std::uint64_t j=0;j<h.m;++j)
            if(!std::isfinite(dual_start[j]) || dual_start[j]<0.)return 70;
        double tau=0.,gap=0.;
        const int error=validate_component(h,ptr,index,values,rhs,pi,alpha,tau,gap);
        if(error)return error;
        void* output=map_output(output_size);
        if(!output)return 72;
        auto* result=static_cast<wire::Output*>(output);
        return solve_component(h,ptr,index,values,rhs,pi,alpha,tau,gap,result,
                               warm ? primal_start : nullptr,dual_start);
    } catch(const std::exception&) {return 74;}
}

}
