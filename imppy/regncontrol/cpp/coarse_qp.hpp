// Rank-local sparse mass-metric QP proposal interface, without FEM or MPI.
// Optional primal/dual starts are inputs; only dual multipliers are returned.
// The caller checks them against the original physical rows before acceptance.
#pragma once
#include <cstdint>
#include <vector>
#include "sparse_coarse_protocol.hpp"
namespace mk {
// (opt-in persistent worker) The persistent route is chosen PER CALL (persistent=true)
// by the calling bundle; one bounded worker process serves every such call.
void coarse_worker_shutdown();
struct CoarseBatchComponent {
    const std::int64_t* ptr=nullptr;
    const std::int64_t* index=nullptr;
    const double* values=nullptr;
    const double* rhs=nullptr;
    const double* pi=nullptr;
    const double* alpha=nullptr;
    std::uint64_t m=0,n=0,nnz=0,retained=0,outer=0;
    double* output=nullptr;
    const double* primal_start=nullptr;
    const double* dual_start=nullptr;
};
bool coarse_qp_batch(std::vector<CoarseBatchComponent>& components,
                     std::uint64_t aggregate_retained,std::uint64_t workspace_bytes,bool persistent=false);
bool coarse_qp_proposal(const std::int64_t* offsets,const std::int64_t* indices,
                       const double* values,int m,int n,std::uint64_t nnz,
                       const double* rhs,const double* primal_atol,const double* dual_atol,
                       std::uint64_t retained_bytes,std::uint64_t& outer,double* output,
                       const double* primal_start=nullptr,const double* dual_start=nullptr,
                       std::uint64_t workspace_bytes=sparse_wire::memory_limit,bool persistent=false);
}
