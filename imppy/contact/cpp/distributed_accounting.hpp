// Contact diagnostics are reduced only after physical owners have complete
// nodal forces/stiffness. Ratios and absolute damper scales are not additive
// over task partitions. No FEM or Python API belongs in this arithmetic.
#pragma once
#include "operator.hpp"
#include "protocol.hpp"

namespace ck {
using ContactScalars=std::map<std::string,double>;
struct OwnerDampingHistory { Ids nodes; std::vector<V3> forces; };
struct ContactAccountingHistory {
    std::optional<OwnerDampingHistory> damping;
    double min_work=0.,injection_energy=0.;
    Node injection_events=0;
};
struct DistributedContactEvidence {
    ContactScalars values;
    std::array<Node,3> rejections{}; // cone, deep, grazing (canonical key order)
    std::array<Node,6> validity{}; // degenerate, degenerate_el, disagreement, folded, inverted, undecided
    Node active_peak=0;
    double force_absolute=0.,bullet_force_z=0.;
};
inline ContactScalars local_contact_sums(const OperatorResult& result) {
    const auto& r=result.law; const auto& a=r.acc; const auto& f=result.forward_counts;
    return {
        {"stored_contact_energy",r.stored},{"released_E",a.released_E},{"deletion_E",a.deletion_E},
        {"sep_events",double(a.sep_events)},{"rev_support_rejected",double(r.reverse_rejected)},
        {"rev_rejected_engaged",double(r.reverse_rejected_engaged)},{"fwd_rejected_engaged",double(r.forward_rejected_engaged)},
        {"switch",double(r.switches)},{"switch_residue",r.switch_residue},{"opposite_overlap_n",double(r.opp_n)},
        {"candidate_invalid",double(r.candidate_invalid)},{"deep_tracked",double(r.deep_tracked)},
        {"onset_hist",double(r.onset_hist)},{"onset_nohist",double(r.onset_nohist)},{"onset_tau_sum",r.onset_tau_sum},
        {"sep_E",a.sep_E},{"phantom_E",r.phantom},{"weight_gross",a.weight_gross},
        {"weight_n_gross",a.weight_gross_n},{"weight_t_gross",a.weight_gross_t},{"area_gross",a.area_gross},
        {"onset_gross",a.onset_gross},{"released_Et",a.released_Et},{"area_remark",a.area_remark},
        {"weight_remark",a.weight_remark},{"onset_weight",a.onset_weight},{"weight_n_remark",a.weight_remark_n},
        {"weight_t_remark",a.weight_remark_t},{"slip_kink",a.slip_kink},{"transport_loss",a.transport_loss},
        {"transport_fallback_n",double(a.transport_fallback_n)},{"regrace_n",double(a.regrace_n)},{"regrace_Et",a.regrace_Et},
        {"overlap_accepted",a.overlap_accepted},{"overlap_accepted_n",double(a.overlap_accepted_n)},
        {"onset_weight_n",a.onset_weight_n},{"onset_weight_t",a.onset_weight_t},
        {"trunc_abs",a.trunc_abs},{"deact_overlap_n",double(a.deact_overlap_n)},
        {"deact_overlap_passive_n",double(a.deact_overlap_passive_n)},
        {"deact_unclassified_n",double(a.deact_unclassified_n)},
        {"deact_transfer_loaded_n",double(a.deact_transfer_loaded_n)},
        {"frame_fallback_n",double(r.frame_fallback)},     // published always, summed
        {"contact_area",r.total_area},{"contact_area_node",r.total_area_node},
        {"rejected_no_support_fwd",double(r.rejected_no_support[0])},
        {"rejected_no_support_rev",double(r.rejected_no_support[1])},
        {"n_active",double(r.active)},{"fric_power",r.fric_power},{"fric_dD_sum",r.fric_dD},
        {"n_trac_capped",double(r.capped)},{"n_pen_warn",double(r.pen_warn)},{"damp_power",r.damp_power},{"damp_work",0.},
        {"n_track_reset",double(f[1])},{"n_global_path",double(f[7])},{"n_geom_fd_fail",double(r.geom_fail)},
        {"n_local_skip_far",double(f[2])},{"hyb_scalar",double(f[3])},{"hyb_batched",double(f[4])},
        {"hyb_ambiguous",double(f[5])},{"hyb_violation",double(f[6])},{"n_deep_skip_fwd",double(r.deep_skip)},
        {"n_slave_eroded",double(f[0])},{"n_bmaster_eroded",0.},{"n_plate_slave_eroded",double(r.plate_eroded)}};
}
inline ContactScalars local_contact_maxima(const ContactResult& r) {
    return {{"opposite_overlap_max",r.opp_max},{"deep_tracked_max",r.deep_tracked_max},
        {"overlap_accepted_max",r.acc.overlap_accepted_max},{"pen_max",r.max_pen},{"tmax",r.max_traction},
        {"geom_fd_row_max",r.geom_fd_row_max},{"deep_skip_max",r.deep_skip_max},{"offset_max",r.offset_max}};
}

inline std::pair<double,double> owner_damping_work(OwnerDampingHistory& current,const std::optional<OwnerDampingHistory>& old,
        const Ids& rows,const std::vector<double>& values,size_t width,const std::vector<double>& coordinates,
        const std::vector<double>* previous) {
    for(size_t i=0;i<rows.size();++i) {
        const auto* value=values.data()+i*width;
        V3 force{value[0]-value[3],value[1]-value[4],value[2]-value[5]};
        for(double component:force)if(!force_work_finite(component))throw std::invalid_argument("nonfinite owner damping endpoint");
        if(!force_work_zero(force[0])||!force_work_zero(force[1])||!force_work_zero(force[2])) {
            current.nodes.push_back(rows[i]);current.forces.push_back(force);
        }
    }
    if(!old) return {0.,0.};
    if(!previous || previous->size()!=coordinates.size()) throw std::invalid_argument("owner damping history has no matching endpoint");
    Ids nodes; std::set_union(old->nodes.begin(),old->nodes.end(),current.nodes.begin(),current.nodes.end(),std::back_inserter(nodes));
    // Work belongs to assembled physical-owner damping maps, not task pair maps.
    // Signed local work is correctly rounded; scale is a conservative upper bound.
    // The subsequent ordinary MPI scalar reduction remains unchanged.
    return original_damping_work([&](auto&& scalar) {
        size_t a=0,b=0;
        for(Node node:nodes) {
            V3 first{},last{};
            if(a<old->nodes.size()&&old->nodes[a]==node)first=old->forces[a++];
            if(b<current.nodes.size()&&current.nodes[b]==node)last=current.forces[b++];
            for(size_t d=0;d<3;++d)
                scalar(first[d],last[d],coordinates.at(3*node+d),previous->at(3*node+d));
        }
    });
}
template<class Prepare=std::nullptr_t>
inline DistributedContactEvidence reduce_contact_evidence(ContactCommunication& comm,const OperatorResult& local,
        const ForwardOwnerEvidence& geometry,const Ids& rows,const std::vector<double>& values,size_t width,
        const std::vector<double>& coordinates,const std::vector<double>* previous,MatrixView mass,
        const Ids& bullet_membership,const ContactParameters& parameters,ContactAccountingHistory& history,
        Prepare prepare=nullptr) {
    // NativeDistributedContact supplies its immutable sorted-unique index;
    // original input custody and assembled-force traversal remain separate.
    ContactScalars sums,maxima;
    std::vector<ContactReductionPair> packed;
    OwnerDampingHistory damping;
    size_t number_sums=0,number_maxima=0;
    comm.phase("contact owner diagnostic preparation",[&] {
        if constexpr(!std::is_same_v<Prepare,std::nullptr_t>) prepare();
        if(values.size()!=width*rows.size() || width<9) throw std::invalid_argument("contact owner diagnostic layout differs");
        sums=local_contact_sums(local); maxima=local_contact_maxima(local.law);
        const auto damper=owner_damping_work(damping,history.damping,rows,values,width,coordinates,previous);
        sums["damp_work"]=damper.first;
        V3 force{},moment{};
        std::vector<double> absolute(3*rows.size()),bullet;
        double dt=1e9;
        for(size_t i=0;i<rows.size();++i) {
            const auto node=rows[i]; const auto* value=values.data()+i*width;
            const V3 f{value[0],value[1],value[2]},x{coordinates.at(3*node),coordinates.at(3*node+1),coordinates.at(3*node+2)};
            force=add(force,f); moment=add(moment,cross(x,f));
            for(size_t d=0;d<3;++d) absolute[3*i+d]=std::abs(f[d]);
            if(std::binary_search(bullet_membership.begin(),bullet_membership.end(),node)) bullet.push_back(value[2]);
            const double k=value[6],c=value[7],m=mass(size_t(node),0);
            if(!std::isfinite(k)||!std::isfinite(c)||!std::isfinite(m)||k<0.||c<0.||m<0.)
                throw std::invalid_argument("invalid contact oscillator coefficients");
            if((k>0. || c>0.) && m>0.) dt=std::fmin(dt,oscillator_step(k,c,m));
        }
        dt=pyfloat::pymin(dt,local.law.dt_pair);
        number_sums=sums.size(); number_maxima=maxima.size();
        packed.resize(number_sums+3+6+2+13+2);
        size_t at=0; for(const auto& value:sums) packed[at++].sum=value.second;
        for(auto j:{1,2,0}) packed[at++].sum=double(local.law.rejected_by[j]);
        for(auto j:{4,2,5,3,0,1}) packed[at++].sum=double(geometry.validity[j]);
        packed[at++].sum=double(geometry.eroded); packed[at++].sum=double(geometry.gross_flip);
        for(double x:force) packed[at++].sum=x;
        for(double x:moment) packed[at++].sum=x;
        packed[at++].sum=contact_array_sum(absolute,parameters.reduction_block);
        for(double x:local.law.moment_n) packed[at++].sum=x;
        for(double x:local.law.moment_t) packed[at++].sum=x;
        packed[at++].sum=damper.second; packed[at++].sum=contact_array_sum(bullet,parameters.reduction_block);
        at=0; for(const auto& value:maxima) packed[at++].maximum=value.second;
        packed[at++].maximum=double(local.law.active); packed[at++].maximum=-dt;
    });
    comm.mixed(packed);
    DistributedContactEvidence result;
    size_t at=0; for(const auto& value:sums) result.values[value.first]=packed[at++].sum;
    for(auto& x:result.rejections) x=Node(packed[at++].sum);
    for(auto& x:result.validity) x=Node(packed[at++].sum);
    result.values["n_master_eroded"]=packed[at++].sum; result.values["face_inverted"]=packed[at++].sum;
    const auto base=at; result.force_absolute=packed[base+6].sum;
    const auto norm=[&](size_t first) { return norm3_fresh({packed[first].sum,packed[first+1].sum,packed[first+2].sum}); };
    const auto denominator=pyfloat::pymax(result.force_absolute*parameters.h,1e-300);
    result.values["balance_force_rel"]=norm(base)/pyfloat::pymax(result.force_absolute,1e-300);
    result.values["balance_moment_rel"]=norm(base+3)/denominator;
    result.values["balance_moment_n_rel"]=norm(base+7)/denominator;
    result.values["balance_moment_t_rel"]=norm(base+10)/denominator;
    const auto scale=packed[base+13].sum; result.bullet_force_z=packed[base+14].sum;
    at=0; for(const auto& value:maxima) result.values[value.first]=packed[at++].maximum;
    result.active_peak=Node(packed[number_maxima].maximum); result.values["dt_pair_min"]=-packed[number_maxima+1].maximum;
    const auto work=result.values.at("damp_work"); history.min_work=pyfloat::pymin(history.min_work,work);
    if(work<-(128.*std::numeric_limits<double>::epsilon())*pyfloat::pymax(scale,1.)) {
        ++history.injection_events; history.injection_energy-=work;
    }
    history.damping=std::move(damping); return result;
}
} // namespace ck
