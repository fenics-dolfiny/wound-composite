// Shared packet construction, analytic halfspace and result admission.
// OS hosts supply bounded descriptors, immutable input and execute_job.
#pragma once
#include "coarse_qp.hpp"
namespace mk {
namespace {
enum class HalfspaceResult { defer,refused,solved };
HalfspaceResult halfspace(const double* values,std::uint64_t nnz,const double* rhs,
                          const double* pi,const double* alpha,double* output) {
        const double tau=std::min(pi[0],alpha[0]);
        const double gap=tau*std::max(std::abs(rhs[0]),tau);
        // Preserve the worker's strict tolerance/range admission.
        if(!(tau>0.) || !(gap>0.) || !std::isfinite(gap))return HalfspaceResult::refused;
        if(rhs[0]<=0.)return HalfspaceResult::solved; // output and actual optimizer work are +0/0.
        double diagonal=0.;bool ordinary=true;
        for(std::uint64_t k=0;k<nnz;++k) {
            const double square=values[k]*values[k];
            if(values[k]!=0. && !std::isnormal(square))ordinary=false;
            diagonal+=square; // Original CSR coefficient order, no new norm.
        }
        if(ordinary && std::isfinite(diagonal) && diagonal>0.) {
            const double mu=rhs[0]/diagonal;
            if(std::isnormal(mu) && mu>0.) {output[0]=mu;return HalfspaceResult::solved;}
        }
        // Zero/cancelled rows or lost floating-point range use the unchanged
        // bounded worker once. This is not a numerical retry.
    return HalfspaceResult::defer;
}
}
bool coarse_qp_proposal(const std::int64_t* ptr,const std::int64_t* index,
                       const double* values,int m,int n,std::uint64_t nnz,
                       const double* rhs,const double* pi,const double* alpha,
                       std::uint64_t retained,std::uint64_t& outer,double* output,
                       const double* primal_start,const double* dual_start,std::uint64_t workspace_bytes,bool persistent) {
    outer=0;std::fill(output,output+m,0.);
    if(dual_start && !primal_start)return false;
    const auto page=page_size();if(page<=0)return false;
    if(workspace_bytes<wire::memory_limit || workspace_bytes>wire::workspace_ceiling
            || workspace_bytes%static_cast<std::uint64_t>(page))return false;
    auto reserved=wire::reserved_bytes(retained,m,nnz,n,primal_start!=nullptr,page,dual_start!=nullptr);
    if(primal_start && !dual_start && reserved>=wire::memory_limit) {
        primal_start=nullptr; // Optional prelaunch overhead, never a numerical retry.
        reserved=wire::reserved_bytes(retained,m,nnz,n,false,page);
    }
    if(reserved>=wire::memory_limit)return false;
    const auto input_size=wire::input_bytes(m,nnz,primal_start ? n : 0,dual_start ? m : 0);
    const auto output_size=wire::output_bytes(m);
    const std::uint64_t child_limit=workspace_bytes-reserved;
    // A single half-space has the same strictly convex Euclidean
    // projection in closed form. The binding has already checked every
    // original CSR/hint input, and the ordinary wire admission above stands.
    // The original physical owned-row KKT remains the acceptance authority.
    if(m==1) {
        const auto state=halfspace(values,nnz,rhs,pi,alpha,output);
        if(state==HalfspaceResult::solved)return true;
        if(state==HalfspaceResult::refused)return false;
    }
    Fd input,output_fd;
    if(!create_and_resize(input,"imppy-coarse-input",input_size)
            || !create_and_resize(output_fd,"imppy-coarse-output",output_size))return false;
    const wire::Input header{wire::input_magic,wire::version,static_cast<std::uint64_t>(n),
                            static_cast<std::uint64_t>(m),nnz,wire::max_outer,input_size,REGNCONTROL_CPP_SOURCE_SHA256};
    std::uint64_t position=0;
    if(!write_at(input.value,&header,sizeof(header),position)
            || !write_at(input.value,ptr,wire::mul(8,static_cast<std::uint64_t>(m)+1),position)
            || !write_at(input.value,index,wire::mul(8,nnz),position)
            || !write_at(input.value,values,wire::mul(8,nnz),position)
            || !write_at(input.value,rhs,wire::mul(8,m),position)
            || !write_at(input.value,pi,wire::mul(8,m),position)
            || !write_at(input.value,alpha,wire::mul(8,m),position)
            || (primal_start && !write_at(input.value,primal_start,wire::mul(8,n),position))
            || (dual_start && !write_at(input.value,dual_start,wire::mul(8,m),position))
            || position!=input_size
            || !seal_input_output(input,output_fd))return false;
    const auto stream=[&](Descriptor fd) {
        wire::Output r{};
        Verdict v=Verdict::fault;
        if(read_at(fd,&r,sizeof(r),0)) {
            if(r.magic!=wire::output_magic || r.version!=wire::version || r.m!=static_cast<std::uint64_t>(m)
                    || r.bytes!=output_size || r.outer>wire::max_outer
                    || std::memcmp(r.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0
                    || r.inner>wire::max_outer*wire::max_inner)v=Verdict::fault;
            else if(r.proper==0)v=Verdict::result;
            else if(r.proper!=1)v=Verdict::fault;
            else if(read_at(fd,output,wire::mul(8,static_cast<std::uint64_t>(m)),sizeof(r))) {
                v=Verdict::accept;
                for(int j=0;j<m;++j)if(!std::isfinite(output[j]) || output[j]<0.){v=Verdict::fault;break;}
                if(v==Verdict::accept)outer=r.outer;
            }
        }
        if(v!=Verdict::accept){std::fill(output,output+m,0.);outer=0;}
        return v;
    };
    double time=0.;if(!seconds(time))return false;
    return execute_job(input.value,output_fd.value,input_size,output_size,workspace_bytes,retained,
                       child_limit,workspace_bytes!=wire::memory_limit,persistent,time+wire::wall_seconds,stream);
}

bool coarse_qp_batch(std::vector<CoarseBatchComponent>& components,
                     std::uint64_t retained,std::uint64_t workspace_bytes,bool persistent) {
    try {
        double start=0.;if(!seconds(start))return false;
        const double deadline=start+wire::wall_seconds;
        const auto page=page_size();
        if(page<=0 || components.empty() || retained>=wire::memory_limit
                || workspace_bytes<wire::memory_limit || workspace_bytes>wire::workspace_ceiling
                || workspace_bytes%static_cast<std::uint64_t>(page))return false;
        const auto count=static_cast<std::uint64_t>(components.size());
        auto input_bound=wire::add(sizeof(wire::BatchInput),wire::mul(sizeof(wire::BatchComponent),count));
        std::uint64_t output_bound=sizeof(wire::BatchOutput),all_rows=0;
        bool warm_batch=false;
        for(auto& c:components) {
            if(!c.m || !c.n || c.m>INT_MAX || c.n>INT_MAX || c.nnz>INT_MAX
                    || c.retained>=wire::memory_limit || retained<c.retained
                    || (c.dual_start && !c.primal_start))return false;
            // Admit all hints before any analytic halfspace or optimizer.
            if(c.primal_start)for(std::uint64_t k=0;k<c.n;++k)
                if(!std::isfinite(c.primal_start[k]))return false;
            if(c.dual_start)for(std::uint64_t k=0;k<c.m;++k)
                if(!std::isfinite(c.dual_start[k]) || c.dual_start[k]<0.)return false;
            auto component_reserved=wire::reserved_bytes(c.retained,c.m,c.nnz,c.n,c.primal_start!=nullptr,page,c.dual_start!=nullptr);
            if(c.primal_start && !c.dual_start && component_reserved>=wire::memory_limit) {
                c.primal_start=nullptr; // Existing optional prelaunch cold routing; no optimizer was called.
                component_reserved=wire::reserved_bytes(c.retained,c.m,c.nnz,c.n,false,page);
            }
            if(component_reserved>=wire::memory_limit)return false;
            warm_batch=warm_batch || c.primal_start!=nullptr;
            all_rows=wire::add(all_rows,c.m);
            input_bound=wire::add(input_bound,wire::input_bytes(c.m,c.nnz,c.primal_start ? c.n : 0,c.dual_start ? c.m : 0));
            output_bound=wire::add(output_bound,wire::output_bytes(c.m));
            c.outer=0;std::fill(c.output,c.output+c.m,0.);
        }
        // ALL pending arrays/output rows remain charged, including host m1.
        if(wire::batch_reserved_bytes(retained,input_bound,output_bound,all_rows,page)
                >=wire::memory_limit)return false;
        std::vector<std::uint64_t> deferred;deferred.reserve(components.size());
        for(std::uint64_t j=0;j<count;++j) {
            auto& c=components[j];
            if(c.m==1) {
                const auto state=halfspace(c.values,c.nnz,c.rhs,c.pi,c.alpha,c.output);
                if(state==HalfspaceResult::refused)return false;
                if(state==HalfspaceResult::solved)continue;
            }
            deferred.push_back(j);
        }
        double time=0.;if(!seconds(time) || time>=deadline)return false;
        if(deferred.empty())return true;
        const auto active=static_cast<std::uint64_t>(deferred.size());
        auto input_size=wire::add(sizeof(wire::BatchInput),wire::mul(sizeof(wire::BatchComponent),active));
        std::uint64_t output_size=sizeof(wire::BatchOutput);
        std::vector<wire::BatchComponent> descriptors;descriptors.reserve(deferred.size());
        for(const auto j:deferred) {
            const auto& c=components[j];
            const auto ib=wire::input_bytes(c.m,c.nnz,c.primal_start ? c.n : 0,c.dual_start ? c.m : 0),ob=wire::output_bytes(c.m);
            descriptors.push_back({input_size,ib,output_size,ob,c.n,c.m,c.nnz,j});
            input_size=wire::add(input_size,ib);output_size=wire::add(output_size,ob);
        }
        const auto reserved=wire::batch_reserved_bytes(retained,input_size,output_size,all_rows,page);
        if(reserved>=wire::memory_limit || input_size>input_bound || output_size>output_bound)return false;
        const std::uint64_t child_limit=workspace_bytes-reserved;
        Fd input,output_fd;
        if(!create_and_resize(input,"imppy-coarse-batch-input",input_size)
            || !create_and_resize(output_fd,"imppy-coarse-batch-output",output_size))return false;
        const auto version=warm_batch ? wire::warm_batch_version : wire::batch_version;
        const wire::BatchInput header{wire::batch_input_magic,version,active,all_rows,
                                     input_size,output_size,wire::batch_max_units,REGNCONTROL_CPP_SOURCE_SHA256};
        std::uint64_t position=0;
        if(!write_at(input.value,&header,sizeof(header),position)
                || !write_at(input.value,descriptors.data(),wire::mul(sizeof(wire::BatchComponent),active),position))return false;
        for(const auto& d:descriptors) {
            const auto& c=components[d.ordinal];
            const wire::Input h{wire::input_magic,wire::version,c.n,c.m,c.nnz,
                                wire::max_outer,d.input_bytes,REGNCONTROL_CPP_SOURCE_SHA256};
            if(position!=d.input_offset || !write_at(input.value,&h,sizeof(h),position)
                    || !write_at(input.value,c.ptr,wire::mul(8,wire::add(c.m,1)),position)
                    || !write_at(input.value,c.index,wire::mul(8,c.nnz),position)
                    || !write_at(input.value,c.values,wire::mul(8,c.nnz),position)
                    || !write_at(input.value,c.rhs,wire::mul(8,c.m),position)
                    || !write_at(input.value,c.pi,wire::mul(8,c.m),position)
                    || !write_at(input.value,c.alpha,wire::mul(8,c.m),position)
                    || (c.primal_start && !write_at(input.value,c.primal_start,wire::mul(8,c.n),position))
                    || (c.dual_start && !write_at(input.value,c.dual_start,wire::mul(8,c.m),position)))return false;
        }
        if(position!=input_size
                || !seal_input_output(input,output_fd))return false;
        const auto clear=[&]() {
            for(const auto& d:descriptors){auto& c=components[d.ordinal];std::fill(c.output,c.output+c.m,0.);c.outer=0;}
        };
        const auto stream=[&](Descriptor fd) {
            wire::BatchOutput r{};
            if(!read_at(fd,&r,sizeof(r),0)){clear();return Verdict::fault;}
            if(r.magic!=wire::batch_output_magic || r.version!=version || r.components!=active
                    || r.bytes!=output_size || r.total>wire::batch_max_units
                    || std::memcmp(r.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0){clear();return Verdict::fault;}
            if(r.proper==0){clear();return Verdict::result;}
            if(r.proper!=1){clear();return Verdict::fault;}
            std::uint64_t outer=0,total=0;
            for(const auto& d:descriptors) {
                auto& c=components[d.ordinal];
                wire::Output out{};
                if(!read_at(fd,&out,sizeof(out),d.output_offset)
                        || out.magic!=wire::output_magic || out.version!=wire::version || out.m!=c.m
                        || out.proper!=1 || out.outer>wire::max_outer || out.inner>wire::batch_max_units
                        || out.bytes!=d.output_bytes
                        || std::memcmp(out.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0
                        || !read_at(fd,c.output,wire::mul(8,c.m),wire::add(d.output_offset,sizeof(out)))){clear();return Verdict::fault;}
                for(std::uint64_t k=0;k<c.m;++k)if(!std::isfinite(c.output[k]) || c.output[k]<0.){clear();return Verdict::fault;}
                c.outer=out.outer;
                outer=wire::add(outer,out.outer);total=wire::add(total,out.inner);
            }
            if(outer!=r.outer || total!=r.total){clear();return Verdict::fault;}
            return Verdict::accept;
        };
        if(!seconds(time) || time>=deadline)return false;
        return execute_job(input.value,output_fd.value,input_size,output_size,workspace_bytes,retained,
                           child_limit,true,persistent,deadline,stream);
    } catch(const std::exception&) {return false;}
}
}
