// Worker-only full steps: remove the fixed fraction only for a genuine
// full strict-interior point whose TRUE original-unit KKT merit stays within
// the existing accuracy target or does not worsen the ordinary-point merit.
// Final original-row checks govern publication; no global convergence theorem
// is asserted for this guarded step choice.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include "qp_proposal_context.hpp"
#include "piqp/typedefs.hpp"
namespace piqp { namespace detail {
template<class T> struct InteriorWorkspace {
    Vec<T> x,dual,primal;
    InteriorWorkspace(isize n,isize m):x(n),dual(n),primal(m){}
};
template<class T> struct InteriorMetrics {T dual,primal,gap,complement,merit;};
inline bool interior_work_room() noexcept {
    constexpr std::uint64_t amount=4+2; // four emitted passes + original final row gate
    constexpr auto cap=::mk::sparse_wire::max_outer*::mk::sparse_wire::max_inner;
    const auto& b=::mk::qp_proposal::budget;const auto* batch=::mk::qp_proposal::batch_counts;
    return b.stage<=::mk::sparse_wire::max_inner-amount && b.total<=cap-amount
        && (!batch || batch->total<=::mk::sparse_wire::batch_max_units-amount);
}
template<class Data,class Preconditioner,class Settings,class Result,class Direction,class T>
bool interior_metrics(const Data& data,const Result& current,const Direction& step,T a,
        const Preconditioner& preconditioner,const Settings& settings,
        InteriorWorkspace<T>& w,InteriorMetrics<T>& metric) {
    for(isize i=0;i<data.n;++i) {
        w.x[i]=current.x[i]+a*step.x[i];w.dual[i]=T(0);
        if(!std::isfinite(w.x[i]) || !std::isfinite(data.c[i]))return false;
    }
    // P_utri is the actual scaled symmetric objective; mirror offdiagonals once.
    ::mk::qp_proposal::budget.charge();
    for(isize j=0;j<data.P_utri.outerSize();++j)
        for(auto k=data.P_utri.outerIndexPtr()[j];k<data.P_utri.outerIndexPtr()[j+1];++k) {
            const auto i=data.P_utri.innerIndexPtr()[k];const T v=data.P_utri.valuePtr()[k];
            w.dual[i]+=v*w.x[j];if(i!=j)w.dual[j]+=v*w.x[i];
        }
    T xPx=T(0),cx=T(0),hz=T(0),sum=T(0);
    for(isize i=0;i<data.n;++i) {
        xPx+=w.x[i]*w.dual[i];cx+=data.c[i]*w.x[i];w.dual[i]+=data.c[i];
        if(!std::isfinite(xPx) || !std::isfinite(cx) || !std::isfinite(w.dual[i]))return false;
    }
    // GT's jth CSC column is the jth constraint row. One pass contracts BOTH
    // C*x and C^T*z, without cached/proximal residuals or a separate G*x pass.
    ::mk::qp_proposal::budget.charge();
    for(isize j=0;j<data.m;++j) {
        const T s=current.s_l[j]+a*step.s_l[j],z=current.z_l[j]+a*step.z_l[j];
        if(!std::isfinite(s) || !std::isfinite(z) || !(s>T(0)) || !(z>T(0)))return false;
        const T product=s*z;if(!std::isfinite(product))return false;
        sum+=product;hz+=data.h_l[j]*z;
        if(!std::isfinite(sum) || !std::isfinite(hz))return false;
        T phi=-data.h_l[j]-s;
        for(auto k=data.GT.outerIndexPtr()[j];k<data.GT.outerIndexPtr()[j+1];++k) {
            const auto i=data.GT.innerIndexPtr()[k];const T v=data.GT.valuePtr()[k];
            phi+=v*w.x[i];w.dual[i]-=v*z;
        }
        if(!std::isfinite(phi))return false;
        w.primal[j]=phi;
    }
    for(isize i=0;i<data.n;++i) {
        if(!std::isfinite(w.dual[i]))return false;
    }
    if(!(sum>T(0)))return false;
    // Actual preconditioner maps these freshly formed residuals/costs into
    // original units. Expressions are consumed while owned vectors stay alive.
    metric.dual=preconditioner.unscale_dual_res(w.dual).template lpNorm<Eigen::Infinity>();
    metric.primal=preconditioner.unscale_primal_res_ineq(w.primal).template lpNorm<Eigen::Infinity>();
    metric.gap=preconditioner.unscale_cost(std::abs(xPx+cx-hz));
    metric.complement=preconditioner.unscale_cost(sum);
    if(!std::isfinite(metric.dual) || !std::isfinite(metric.primal) || !std::isfinite(metric.gap)
       || !std::isfinite(metric.complement) || metric.dual<T(0) || metric.primal<T(0)
       || metric.gap<T(0) || !(metric.complement>T(0)))return false;
    metric.merit=(std::max)((std::max)(metric.dual/settings.eps_abs,metric.primal/settings.eps_abs),
        (std::max)(metric.gap/settings.eps_duality_gap_abs,metric.complement/settings.eps_duality_gap_abs));
    return std::isfinite(metric.merit);
}
template<class Data,class Preconditioner,class Settings,class Result,class Direction,class T>
bool prefer_full_interior_step(const Data& data,const Result& current,const Direction& step,
        T as,T az,T tau,const Preconditioner& preconditioner,const Settings& settings,
        std::unique_ptr<InteriorWorkspace<T>>& optional) {
    if(!::mk::qp_proposal::full_interior_worker_armed || as!=T(1) || az!=T(1)
       || data.n<=0 || data.m<=0 || data.p!=0 || data.n_h_l!=data.m || data.n_h_u!=0
       || data.n_x_l!=0 || data.n_x_u!=0 || !std::isfinite(tau) || !(tau>T(0)) || !(tau<T(1))
       || settings.eps_rel!=T(0) || settings.eps_duality_gap_rel!=T(0) || !settings.check_duality_gap
       || !std::isfinite(settings.eps_abs) || !(settings.eps_abs>T(0))
       || !std::isfinite(settings.eps_duality_gap_abs) || !(settings.eps_duality_gap_abs>T(0))
       || ::mk::qp_proposal::row_gate.m!=static_cast<std::uint64_t>(data.m)
       || ::mk::qp_proposal::row_gate.x.size()!=static_cast<std::size_t>(data.n)
       || !interior_work_room())return false;
    if(!optional) {
        const auto n=static_cast<std::uint64_t>(data.n),m=static_cast<std::uint64_t>(data.m);
        constexpr auto limit=static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
        if(n>limit/2 || m>limit-2*n || 2*n+m>limit/sizeof(T)
           || 2*n+m>::mk::sparse_wire::workspace_ceiling/sizeof(T))return false;
        try {optional=std::make_unique<InteriorWorkspace<T>>(data.n,data.m);}
        catch(const std::bad_alloc&){return false;} // partial arrays unwind before fallback
    }
    InteriorMetrics<T> ordinary,full;
    return interior_metrics(data,current,step,T(1),preconditioner,settings,*optional,full)
        && interior_metrics(data,current,step,tau,preconditioner,settings,*optional,ordinary)
        && full.merit<=(std::max)(T(1),ordinary.merit);
}
}} // namespace piqp::detail
