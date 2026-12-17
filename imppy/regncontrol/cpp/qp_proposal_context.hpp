// Functional work limits and publication KKT for the isolated QP proposer.
// This process-local context holds no simulation history or diagnostic channels.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "sparse_coarse_protocol.hpp"
namespace mk { namespace qp_proposal {
// Active only inside one bounded batch; no scalar context or history is shared.
struct BatchCounts {
    std::uint64_t total=0,outer=0;
};
inline BatchCounts* batch_counts=nullptr;
// Functional capability, scoped to the worker's owned lower-only QP.
inline bool full_interior_worker_armed=false;
struct FullInteriorWorkerScope {
    const bool previous=full_interior_worker_armed;
    FullInteriorWorkerScope(){full_interior_worker_armed=true;}
    ~FullInteriorWorkerScope(){full_interior_worker_armed=previous;}
    FullInteriorWorkerScope(const FullInteriorWorkerScope&)=delete;
    FullInteriorWorkerScope& operator=(const FullInteriorWorkerScope&)=delete;
};
struct Budget {
    std::uint64_t outer=0, stage=0, total=0;
    void next_outer(std::uint64_t actual) {
        if(actual!=outer+1 || actual>sparse_wire::max_outer)
            throw std::runtime_error("bounded QP outer work limit");
        if(batch_counts) {
            if(batch_counts->outer==UINT64_MAX)
                throw std::runtime_error("bounded batch outer work overflow");
            ++batch_counts->outer;
        }
        outer=actual;stage=0;
    }
    void charge() {
        // One unit is one numeric factor attempt or one KKT linear solve,
        // including each refinement correction. Each full CSR traversal in the
        // extra stopping gate is another unit. Initial work is also charged.
        if(stage>=sparse_wire::max_inner || total>=sparse_wire::max_outer*sparse_wire::max_inner)
            throw std::runtime_error("bounded QP inner work limit");
        if(batch_counts && batch_counts->total>=sparse_wire::batch_max_units)
            throw std::runtime_error("bounded batch aggregate work limit");
        ++stage;++total;
        if(batch_counts)++batch_counts->total;
    }
};
inline Budget budget;
struct RowGate {
    std::uint64_t m=0;
    const std::int64_t* ptr=nullptr;
    const std::int64_t* column=nullptr;
    const double* value=nullptr;
    const double* rhs=nullptr;
    const double* pi=nullptr;
    const double* alpha=nullptr;
    std::vector<long double> x,mu;
    void configure(std::uint64_t columns,std::uint64_t rows,
                   const std::int64_t* offsets,const std::int64_t* indices,
                   const double* coefficients,const double* lower,
                   const double* primal_tolerance,const double* dual_tolerance) {
        m=rows;ptr=offsets;column=indices;value=coefficients;
        rhs=lower;pi=primal_tolerance;alpha=dual_tolerance;
        x.resize(columns);mu.resize(m);
    }
    template<class Expression>
    bool accepts(const Expression& lower_dual) {
        // Match exactly the positive-part multiplier representation published
        // in the sealed output. Unscaling expressions are evaluated in double.
        for(std::uint64_t j=0;j<m;++j) {
            const double raw=lower_dual(static_cast<std::int64_t>(j));
            if(!std::isfinite(raw))return false;
            mu[j]=raw>0. ? raw : 0.;
        }
        std::fill(x.begin(),x.end(),0.L);
        ::mk::qp_proposal::budget.charge();
        for(std::uint64_t j=0;j<m;++j)
            for(auto k=ptr[j];k<ptr[j+1];++k)
                x[column[k]]+=static_cast<long double>(value[k])*mu[j];
        ::mk::qp_proposal::budget.charge();
        bool proper=true;
        for(std::uint64_t j=0;j<m;++j) {
            long double phi=-static_cast<long double>(rhs[j]);
            for(auto k=ptr[j];k<ptr[j+1];++k)
                phi+=static_cast<long double>(value[k])*x[column[k]];
            const long double p=pi[j],a=alpha[j],u=mu[j];
            const long double natural=std::abs(u-std::max(0.L,u-phi));
            const long double complement=std::abs(u*phi);
            const long double bound=a*std::abs(phi)+p*u+a*p;
            proper=proper && std::isfinite(phi) && std::isfinite(natural)
                && std::isfinite(complement) && std::isfinite(bound)
                && phi>=-p && natural<=a && complement<=bound;
        }
        // Long-double evaluation is a proposal stopping check, not an exact
        // certificate. Original owned physical-row checks govern acceptance.
        return proper;
    }
};
inline RowGate row_gate;
}}
