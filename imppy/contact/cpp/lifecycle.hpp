// Topology-change transactions. Physical arithmetic is shared with the law;
// relabeling is out-of-place so permutations cannot overwrite surviving keys.
#pragma once
#include "execution.hpp"
#include <type_traits>
namespace ck {
struct ContactClosure {
    ContactStepAccum acc;
    Node pairs_closed=0,keys_remapped=0;
    // the per-birth record's lifecycle rows, produced here before each closure / transfer: [step, node,
    // action (0 closed: its face removed, 1 transferred, 2 closed: the slave left the surface), face, 4 vertex ids, g,
    // g0, fn, last active step] (imppy/contact/nts.py remap_role_histories / rebuild_eroded_surface mirror it); built only
    // when the caller records (output.contact_diagnostics: close_contact_topology's `record`)
    std::vector<double> record;
};
constexpr size_t RECORD_LIFECYCLE=12;   // record.append_surface_lifecycle adds the pass column
inline void lifecycle_row(std::vector<double>& out,const ContactHistory& h,Node step,Node node,int action) {
    const auto* face=h.face.find(node); const auto* vertices=h.vertices.find(node); const auto* offset=h.offset.find(node);
    out.push_back(double(step)); out.push_back(double(node)); out.push_back(double(action));
    out.push_back(face ? double(*face) : -2.);
    for(size_t k=0;k<4;++k) out.push_back(vertices && k<vertices->size() ? double((*vertices)[k]) : -1.);
    out.push_back(h.gap.get(node)); out.push_back(offset ? *offset : NAN); out.push_back(h.force.get(node));
    out.push_back(double(h.active_step.get(node,-1)));
}
// `population`: the nodes whose pairing identities live in
// this face map when both directions share one history (the bullet body's nodes
// for the plate map, the plate body's for the bullet map); their face ids are in
// two index spaces, so a map is applied to its population only and the other
// population's rows are kept untouched. Empty means every key belongs to the
// map (one role). Mirrors
// imppy/contact/nts.py remap_role_histories(nodes=...).
inline ContactClosure close_contact_topology(ContactHistory& history,const std::vector<Node>& face_map,
        const std::vector<Node>& removed,const std::vector<double>& displacement,Node step,
        bool remap_role,bool forward_tracker,bool reverse_tracker,const std::vector<Node>& population={},
        bool record=false,bool deleted_masters=false,const std::vector<Node>& deleted_slaves={},bool defer_body=false,
        EndpointCoordinates current={},EndpointCoordinates previous={}) {
    if(displacement.size()%3) throw std::invalid_argument("invalid closure displacement layout");
    const size_t count=displacement.size()/3;
    for(double value:displacement) if(!std::isfinite(value))
        throw std::invalid_argument("nonfinite contact closure displacement");
    if(bool(current.data)!=bool(previous.data) || (current.data && (current.stride<3||previous.stride<3)))
        throw std::invalid_argument("contact closure needs both valid original endpoint views");
    if(defer_body) {
        if(std::any_of(displacement.begin(),displacement.end(),[](double x) { return x!=0.; }))
            throw std::invalid_argument("body episode handoff needs zero completed displacement");
        if(current.data)for(size_t n=0;n<count;++n)for(size_t d=0;d<3;++d)
            if(!force_work_same(current.at(n)[d],previous.at(n)[d]))
                throw std::invalid_argument("body episode handoff needs identical original endpoints");
    }
    auto mapped=[&](Node f) { return f>=0 && size_t(f)<face_map.size() ? face_map[f] : Node(-1); };
    std::set<Node> targets;
    for(Node f:face_map) if(f>=0 && !targets.insert(f).second)
        throw std::invalid_argument("contact face remap must be injective");
    for(Node n:removed) if(n<0 || size_t(n)>=count) throw std::invalid_argument("invalid removed slave");
    const std::set<Node> removed_set(removed.begin(),removed.end()),deleted_nodes(deleted_slaves.begin(),deleted_slaves.end());
    for(Node n:deleted_nodes) if(!removed_set.count(n))
        throw std::invalid_argument("a deleted slave must be a departed contact slave");
    const bool everyone=population.empty();
    std::set<Node> members(population.begin(),population.end());
    for(Node n:members) if(n<0 || size_t(n)>=count) throw std::invalid_argument("invalid population node");
    auto ours=[&](Node n) { return everyone || members.count(n)!=0; };
    ContactParameters parameters; parameters.step=step;
    ContactExecution execution(history,parameters,nullptr,nullptr,displacement.data(),nullptr,count,true,previous,current);
    ContactClosure out;
    std::map<Node,Node> deferred;
    if(remap_role) {
        for(Node n:history.face.keys()) {
            if(!ours(n)) continue;
            Node f=mapped(history.face.get(n));
            if(f<0) {
                if(defer_body && deleted_masters && history.face.get(n)>=0 && !deleted_nodes.count(n) &&
                   history.active_step.contains(n) && !history.closed.contains(n)) {
                    deferred.emplace(n,history.face.get(n)); history.face.set(n,-1); continue;
                }
                if(record) lifecycle_row(out.record,history,step,n,0);
                const Node old=history.face.get(n);
                out.pairs_closed+=execution.close_removed(n,(deleted_masters && old>=0 && size_t(old)<face_map.size()) ||
                                                           deleted_nodes.count(n)!=0); }
            else history.face.set(n,f);
        }
        for(Node n:history.onset.keys()) {
            if(!ours(n)) continue;
            auto observation=history.onset.get(n); Node f=mapped(observation.face);
            if(f<0) history.onset.erase(n);
            else if(f!=observation.face) { observation.face=f; history.onset.set(n,std::move(observation)); }
        }
        auto pairs=[&](auto& channel) {
            std::decay_t<decltype(channel)> next;
            for(const auto& row:channel.rows) if(row.live) {
                if(!ours(row.key.first)) { next.set(row.key,row.value); continue; }
                Node f=mapped(row.key.second);
                const auto pending=deferred.find(row.key.first);
                const bool carry=pending!=deferred.end() && pending->second==row.key.second;
                if(f<0 && !carry) {
                    if constexpr(std::is_same_v<std::decay_t<decltype(channel)>,PairHistory<double>>)
                        execution.released_orphan(row.value,(deleted_masters && row.key.second>=0 &&
                                                   size_t(row.key.second)<face_map.size()) || deleted_nodes.count(row.key.first)!=0);
                } else {
                    next.set({row.key.first,carry ? Node(-1) : f},row.value);
                    out.keys_remapped+=f!=row.key.second;
                }
            }
            channel=std::move(next);
        };
        pairs(history.slip); pairs(history.normal); pairs(history.frame); pairs(history.tangent_energy); pairs(history.tangent_force);
        execution.refresh_pair_index(true);
    }
    if(forward_tracker && history.has_tracker) {
        if(history.tracker.size()!=count || history.xieta.size()!=count)
            throw std::invalid_argument("closure tracker layout differs");
        for(size_t i=0;i<count;++i) {
            if(history.tracker[i]>=0) history.tracker[i]=mapped(history.tracker[i]);
            if(history.tracker[i]<0) history.xieta[i]={0.,0.};
        }
    }
    if(reverse_tracker) for(Node n:history.reverse_face.keys()) {
        Node f=mapped(history.reverse_face.get(n));
        if(f<0) { history.reverse_face.erase(n); history.reverse_normal.erase(n); }
        else history.reverse_face.set(n,f);
    }
    for(Node n:removed) {
        if(record && (history.active_step.contains(n) || history.face.contains(n))) lifecycle_row(out.record,history,step,n,2);
        out.pairs_closed+=execution.close_removed(n,deleted_nodes.count(n)!=0);
        if(history.has_tracker) {
            history.tracker.at(size_t(n))=-1;
            history.xieta.at(size_t(n))={0.,0.};
        }
        history.reverse_face.erase(n); history.reverse_normal.erase(n);
    }
    out.acc=execution.closure_accum();
    // Transfer-only stick energy retains the exact same-sequence subsequence bound. Explicit normal+stick deletion
    // closures validate their owned pre-mutation energies above; independently rounded mixed totals do not support
    // an exact upper-bound comparison without a term-count/error bound.
    if(!(std::isfinite(out.acc.deletion_E) && out.acc.deletion_E>=0. &&
         std::isfinite(out.acc.released_E) && out.acc.released_E>=0. &&
         std::isfinite(out.acc.released_Et) && out.acc.released_Et>=0. &&
         std::isfinite(out.acc.sep_E) && out.acc.sep_E>=0.) ||
       (!deleted_masters && deleted_nodes.empty() && !(out.acc.deletion_E<=out.acc.released_Et)))
        throw std::runtime_error("invalid topology deletion energy");
    return out;
}
inline Node history_node(Node key) { return key; }
inline Node history_node(const Pair& key) { return key.first; }
inline void retain_contact_tasks(ContactHistory& history,const std::set<Node>& nodes) {
    visit_history(history,[&](const char*,auto& channel) {
        // erase() marks the row dead and updates its index without moving rows.
        for(const auto& row:channel.rows) if(row.live && !nodes.count(history_node(row.key))) channel.erase(row.key);
    });
    if(history.has_tracker) for(size_t n=0;n<history.tracker.size();++n) if(!nodes.count(Node(n))) {
        history.tracker[n]=-1; history.xieta.at(n)={0.,0.};
    }
}
inline void merge_contact_channels(ContactHistory& target,const ContactHistory& source) {
    visit_history(target,[&](const char*,auto& channel,const auto& input) {
        for(const auto& row:input.rows) if(row.live) {
            if(channel.contains(row.key)) throw std::invalid_argument("duplicate contact history channel custody");
            channel.set(row.key,row.value);
        }
    },source);
}
} // namespace ck
