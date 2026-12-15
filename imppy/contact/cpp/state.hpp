// Typed, Python-free contact history. Lookup never determines accumulation order.
#pragma once
#include "pairs.hpp"
#include <utility>
#include <set>
#include <algorithm>
#include <type_traits>
#include <tuple>

namespace ck {
using Node = int64_t;
using Pair = std::pair<Node, Node>;
struct PairHash {
    size_t operator()(const Pair& p) const {
        return std::hash<Node>{}(p.first) ^ (std::hash<Node>{}(p.second) +
            size_t(0x9e3779b9) + (std::hash<Node>{}(p.first)<<6) + (std::hash<Node>{}(p.first)>>2));
    }
};
template<class K, class V, class Hash=std::hash<K>> struct HistoryChannel {
    struct Row { K key; V value; bool live=true; size_t token=0; };
    std::vector<Row> rows;
    std::unordered_map<K, size_t, Hash> index;
    size_t next_token=0;
    void swap(HistoryChannel& other) noexcept {
        static_assert(noexcept(rows.swap(other.rows)) && noexcept(index.swap(other.index)));
        rows.swap(other.rows);index.swap(other.index);std::swap(next_token,other.next_token);
    }
    friend void swap(HistoryChannel& first,HistoryChannel& second) noexcept {first.swap(second);}
    const V* find(const K& k) const {
        auto it=index.find(k); return it==index.end() ? nullptr : &rows[it->second].value;
    }
    V get(const K& k, V fallback=V{}) const { auto v=find(k); return v ? *v : std::move(fallback); }
    bool contains(const K& k) const { return index.count(k)!=0; }
    // Native counterpart of the Python reference's map/observation identity guard.
    // Tokens survive storage relocation, but not replacement of a value.
    size_t identity(const K& k) const {
        auto it=index.find(k); return it==index.end() ? 0 : rows[it->second].token;
    }
    void set(const K& k, V v) {
        auto it=index.find(k);
        if(it!=index.end()) { rows[it->second].value=std::move(v); rows[it->second].token=++next_token; }
        else { index.emplace(k,rows.size()); rows.push_back({k,std::move(v),true,++next_token}); }
    }
    void erase(const K& k) {
        auto it=index.find(k); if(it==index.end()) return;
        rows[it->second].live=false; index.erase(it);
    }
    V pop(const K& k, V fallback=V{}) { V v=get(k,std::move(fallback)); erase(k); return v; }
    std::vector<K> keys() const {
        std::vector<K> result; result.reserve(index.size());
        for(const auto& r:rows) if(r.live) result.push_back(r.key);
        return result;
    }
    void compact() {
        if(rows.size()<=2*index.size()+64) return;
        std::vector<Row> live; live.reserve(index.size());
        for(auto& row:rows) if(row.live) live.push_back(std::move(row));
        rows=std::move(live); index.clear();
        for(size_t i=0;i<rows.size();++i) index.emplace(rows[i].key,i);
    }
};
template<class V> using NodeHistory=HistoryChannel<Node,V>;
template<class V> using PairHistory=HistoryChannel<Pair,V,PairHash>;
using ForceMap=std::vector<NodalForce>;
struct OnsetRecord {
    Node step=0, face=-1;
    double gap=0;
    std::vector<double> weights;
    std::vector<Node> vertices;
};
struct ContactHistory {
    bool has_tracker=false;
    NodeHistory<double> gap, energy, force, active_time;
    NodeHistory<Node> face, active_step;
    NodeHistory<bool> cap;
    NodeHistory<std::vector<double>> weights;
    NodeHistory<std::vector<Node>> vertices;
    NodeHistory<std::pair<Node,double>> closed;
    PairHistory<V3> slip, normal;
    PairHistory<MaterialFrame> frame;
    PairHistory<double> tangent_energy;
    PairHistory<ForceMap> tangent_force;
    NodeHistory<ForceMap> normal_force;
    NodeHistory<OnsetRecord> onset;
    NodeHistory<Node> reverse_face;
    NodeHistory<V3> reverse_normal;
    // Every production episode carries one immutable positive K_n [N/m] and
    // its zero-load offset. Numerical facet changes cannot retune either.
    NodeHistory<double> offset;
    NodeHistory<double> nodal_stiffness;
    std::vector<Node> tracker;
    std::vector<std::array<double,2>> xieta;
    std::optional<std::vector<double>> previous_coordinates, previous_damping;
    auto components() noexcept {
        return std::tie(has_tracker,gap,energy,force,active_time,face,active_step,cap,weights,vertices,closed,
                        slip,normal,frame,tangent_energy,tangent_force,normal_force,onset,reverse_face,
                        reverse_normal,offset,nodal_stiffness,tracker,xieta,previous_coordinates,previous_damping);
    }
    void swap(ContactHistory& other) noexcept {
        auto first=components(),second=other.components();
        static_assert(noexcept(first.swap(second)));
        first.swap(second);
    }
    friend void swap(ContactHistory& first,ContactHistory& second) noexcept {first.swap(second);}
};
// Detached trial state remains mandatory for rollback. Retain its allocations
// between evaluations instead of repeatedly destroying every map node and
// nested vector. Publication is a nonthrowing ownership swap; an abandoned
// trial never modifies the committed state. The owner must exclude concurrent
// use of these three distinct histories for the lifetime of this object.
struct HistoryStaging {
    ContactHistory& trial;
    ContactHistory& spare;
    HistoryStaging(ContactHistory& value,ContactHistory& scratch,const ContactHistory& committed)
        :trial(value),spare(scratch) {
        static_assert(std::is_nothrow_swappable_v<ContactHistory>);
        trial.swap(spare);
        try { trial=committed; }
        catch(...) { trial.swap(spare); throw; }
    }
    ~HistoryStaging() { trial.swap(spare); }
    HistoryStaging(const HistoryStaging&)=delete;
    HistoryStaging& operator=(const HistoryStaging&)=delete;
    void publish(ContactHistory& committed) noexcept { committed.swap(trial); }
};
// Visit corresponding sparse channels in schema order. Additional histories
// supply matching typed references; dense trackers and endpoints stay separate.
template<class History,class Function,class... Others> void visit_history(History& h,Function&& f,Others&... others) {
    f("engage.g",h.gap,others.gap...); f("engage.face",h.face,others.face...); f("engage.E",h.energy,others.energy...);
    f("engage.fn_prev",h.force,others.force...); f("engage.last_active",h.active_step,others.active_step...);
    f("engage.last_active_t",h.active_time,others.active_time...); f("engage.cap",h.cap,others.cap...);
    f("engage.w",h.weights,others.weights...); f("engage.verts",h.vertices,others.vertices...); f("engage.closed_at",h.closed,others.closed...);
    f("engage.g0",h.offset,others.offset...); f("engage.Kn",h.nodal_stiffness,others.nodal_stiffness...);
    f("slip_history",h.slip,others.slip...); f("slip_normal",h.normal,others.normal...); f("slip_stored_E",h.tangent_energy,others.tangent_energy...);
    f("slip_frame",h.frame,others.frame...);
    f("ft_nodal_prev",h.tangent_force,others.tangent_force...); f("normal_force_prev",h.normal_force,others.normal_force...);
    f("gap_prev",h.onset,others.onset...); f("rev_last_face",h.reverse_face,others.reverse_face...); f("rev_entry_normal",h.reverse_normal,others.reverse_normal...);
}
inline std::pair<std::set<Node>,std::set<Node>> history_support(const ContactHistory& h) {
    std::set<Node> faces,nodes;
    auto keys=[&](const auto& channel) { for(const auto& row:channel.rows) if(row.live) nodes.insert(row.key); };
    keys(h.gap); keys(h.energy); keys(h.force); keys(h.active_step);
    keys(h.active_time); keys(h.cap); keys(h.weights); keys(h.closed);
    keys(h.reverse_normal); keys(h.offset); keys(h.nodal_stiffness);
    // These node-keyed channels also carry referenced faces or vertices.
    for(const auto& row:h.face.rows) if(row.live) {
        nodes.insert(row.key); if(row.value>=0) faces.insert(row.value);
    }
    for(const auto& row:h.vertices.rows) if(row.live) {
        nodes.insert(row.key); nodes.insert(row.value.begin(),row.value.end());
    }
    for(const auto& row:h.reverse_face.rows) if(row.live) {
        nodes.insert(row.key); faces.insert(row.value);
    }
    auto pair_key=[&](const Pair& key) {
        nodes.insert(key.first);
        if(key.second>=0) faces.insert(key.second);
        else if(key.second!=-1 || h.face.get(key.first,-2)!=-1)
            throw std::invalid_argument("negative contact facet without a body-episode handoff");
    };
    auto pairs=[&](const auto& channel) { for(const auto& row:channel.rows) if(row.live) pair_key(row.key); };
    pairs(h.slip); pairs(h.normal);
    for(const auto& row:h.frame.rows) if(row.live) {
        pair_key(row.key); nodes.insert(row.value.vertices.begin(),row.value.vertices.end());
    }
    pairs(h.tangent_energy);
    auto force_nodes=[&](const ForceMap& values) { for(const auto& value:values) nodes.insert(value.node); };
    for(const auto& row:h.tangent_force.rows) if(row.live) {
        pair_key(row.key); force_nodes(row.value);
    }
    for(const auto& row:h.onset.rows) if(row.live) {
        nodes.insert(row.key); faces.insert(row.value.face);
        nodes.insert(row.value.vertices.begin(),row.value.vertices.end());
    }
    // A normal-force row contributes its map's nodes, independently of its key.
    for(const auto& row:h.normal_force.rows) if(row.live) force_nodes(row.value);
    return {std::move(faces),std::move(nodes)};
}
// the nodes holding a non-zero previous damping force (component-major, 3 n): with history_support, the support
// the forward search keeps searchable (state.py _damped_nodes; distributed_history_need routes the same nodes)
inline std::set<Node> damped_support(const ContactHistory& h) {
    std::set<Node> nodes;
    if(!h.previous_damping) return nodes;
    const auto& d=*h.previous_damping;
    if(d.size()%3) throw std::invalid_argument("native contact damper support layout differs");
    const size_t n=d.size()/3;
    for(size_t i=0;i<n;++i) if(d[i]!=0. || d[n+i]!=0. || d[2*n+i]!=0.) nodes.insert(Node(i));
    return nodes;
}

using IndexMap=std::unordered_map<Node,Node>;
template<class Channel,class Key,class Value>
void relabel_channel(Channel& channel,Key key,Value value) {
    Channel result;
    for(const auto& row:channel.rows) if(row.live) result.set(key(row.key),value(row.value));
    channel=std::move(result);
}
inline void remap_history(ContactHistory& h,const IndexMap& nodes,const IndexMap& faces) {
    std::set<Node> body_pending;
    for(const auto& row:h.face.rows) if(row.live && row.value==-1) body_pending.insert(row.key);
    const auto node=[&](Node n) { return nodes.at(n); };
    const auto face=[&](Node f) { return faces.at(f); };
    const auto identity=[](const auto& value) { return value; };
    const auto pair=[&](const Pair& p) {
        return Pair{node(p.first),p.second==-1 && body_pending.count(p.first) ? Node(-1) : face(p.second)};
    };
    const auto vertices=[&](std::vector<Node> values) {
        for(auto& n:values) n=node(n);
        return values;
    };
    const auto force=[&](ForceMap values) {
        for(auto& f:values) f.node=node(f.node);
        return values;
    };
    relabel_channel(h.gap,node,identity); relabel_channel(h.energy,node,identity);
    relabel_channel(h.force,node,identity); relabel_channel(h.active_time,node,identity);
    relabel_channel(h.face,node,[&](Node f) { return f<0 ? f : face(f); });
    relabel_channel(h.active_step,node,identity); relabel_channel(h.cap,node,identity);
    relabel_channel(h.weights,node,identity); relabel_channel(h.vertices,node,vertices);
    relabel_channel(h.closed,node,identity);
    relabel_channel(h.offset,node,identity); relabel_channel(h.nodal_stiffness,node,identity);
    relabel_channel(h.slip,pair,identity); relabel_channel(h.normal,pair,identity);
    relabel_channel(h.frame,pair,[&](MaterialFrame value) {
        value.vertices=vertices(std::move(value.vertices)); return value;
    });
    relabel_channel(h.tangent_energy,pair,identity); relabel_channel(h.tangent_force,pair,force);
    relabel_channel(h.normal_force,node,force);
    relabel_channel(h.onset,node,[&](OnsetRecord value) {
        value.face=face(value.face); value.vertices=vertices(std::move(value.vertices)); return value;
    });
    relabel_channel(h.reverse_face,node,face); relabel_channel(h.reverse_normal,node,identity);
}
inline void remap_trackers(ContactHistory& h,const IndexMap& nodes,const IndexMap& faces,size_t count) {
    std::vector<Node> tracker(count,-1);
    std::vector<V2> xi(count,V2{0.,0.});
    if(h.has_tracker) for(const auto& [old_node,new_node]:nodes) {
        if(old_node<0 || size_t(old_node)>=h.tracker.size() || size_t(old_node)>=h.xieta.size() ||
           new_node<0 || size_t(new_node)>=count)
            throw std::out_of_range("contact tracker node map out of range");
        auto f=h.tracker[old_node];
        if(f>=0) tracker[new_node]=faces.at(f);
        xi[new_node]=h.xieta[old_node];
    }
    h.tracker=std::move(tracker); h.xieta=std::move(xi); h.has_tracker=true;
}
inline std::vector<Pair> tracked_pairs(const ContactHistory& h,const std::vector<Node>* selected=nullptr) {
    std::vector<Pair> result;
    if(!h.has_tracker) return result;
    auto append=[&](Node n) {
        if(n<0 || size_t(n)>=h.tracker.size()) throw std::out_of_range("contact tracked node out of range");
        if(h.tracker[n]>=0) result.emplace_back(n,h.tracker[n]);
    };
    if(selected) for(auto n:*selected) append(n);
    else for(size_t n=0;n<h.tracker.size();++n) append(Node(n));
    return result;
}
inline bool has_tracked(const ContactHistory& h) {
    return std::any_of(h.tracker.begin(),h.tracker.end(),[](Node f) { return f>=0; });
}
inline void reset_tracker(ContactHistory& h) { std::fill(h.tracker.begin(),h.tracker.end(),-1); }
} // namespace ck
