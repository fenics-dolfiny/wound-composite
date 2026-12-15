// Typed, endpoint-atomic contact task transfer and erosion closure. FEM owners
// never migrate; sparse histories travel directly to their next task custodian.
#pragma once
#include "lifecycle.hpp"
#include "search_protocol.hpp"
namespace ck {
template<class T> struct HistoryCodec;
template<> struct HistoryCodec<Node> {
    static void put(ContactPacketWriter& w,Node v) { w.integer(v); }
    static Node get(ContactPacketReader& r) { return r.integer(); }
};
template<> struct HistoryCodec<double> {
    static void put(ContactPacketWriter& w,double v) { w.number(v); }
    static double get(ContactPacketReader& r) { return r.number(); }
};
template<> struct HistoryCodec<bool> {
    static void put(ContactPacketWriter& w,bool v) { w.integer(v); }
    static bool get(ContactPacketReader& r) {
        Node v=r.integer(); if(v!=0 && v!=1) throw std::invalid_argument("invalid contact history boolean"); return bool(v);
    }
};
template<class T,size_t N> struct HistoryCodec<std::array<T,N>> {
    static void put(ContactPacketWriter& w,const std::array<T,N>& v) { for(const auto& x:v) HistoryCodec<T>::put(w,x); }
    static std::array<T,N> get(ContactPacketReader& r) {
        std::array<T,N> v; for(auto& x:v) x=HistoryCodec<T>::get(r); return v;
    }
};
template<class A,class B> struct HistoryCodec<std::pair<A,B>> {
    static void put(ContactPacketWriter& w,const std::pair<A,B>& v) { HistoryCodec<A>::put(w,v.first); HistoryCodec<B>::put(w,v.second); }
    static std::pair<A,B> get(ContactPacketReader& r) {
        auto a=HistoryCodec<A>::get(r); auto b=HistoryCodec<B>::get(r); return {std::move(a),std::move(b)};
    }
};
template<class T> struct HistoryCodec<std::vector<T>> {
    static void put(ContactPacketWriter& w,const std::vector<T>& v) { w.integer(Node(v.size())); for(const auto& x:v) HistoryCodec<T>::put(w,x); }
    static std::vector<T> get(ContactPacketReader& r) {
        std::vector<T> v(r.count()); for(auto& x:v) x=HistoryCodec<T>::get(r); return v;
    }
};
template<> struct HistoryCodec<NodalForce> {
    static void put(ContactPacketWriter& w,const NodalForce& v) { w.integer(v.node); w.vector(v.force); }
    static NodalForce get(ContactPacketReader& r) { auto n=r.integer(); auto f=r.vector(); return {n,f}; }
};
template<> struct HistoryCodec<MaterialFrame> {
    static void put(ContactPacketWriter& w,const MaterialFrame& v) {
        w.counted(v.vertices); HistoryCodec<FaceFrame>::put(w,v.basis);
    }
    static MaterialFrame get(ContactPacketReader& r) {
        MaterialFrame v; v.vertices=r.counted(); v.basis=HistoryCodec<FaceFrame>::get(r); return v;
    }
};
template<> struct HistoryCodec<OnsetRecord> {
    static void put(ContactPacketWriter& w,const OnsetRecord& v) {
        w.integer(v.step); w.integer(v.face); w.number(v.gap);
        HistoryCodec<std::vector<double>>::put(w,v.weights); w.counted(v.vertices);
    }
    static OnsetRecord get(ContactPacketReader& r) {
        OnsetRecord v; v.step=r.integer(); v.face=r.integer(); v.gap=r.number();
        v.weights=HistoryCodec<std::vector<double>>::get(r); v.vertices=r.counted(); return v;
    }
};
inline void encode_history(ContactPacketWriter& w,const ContactHistory& history) {
    w.integer(6);  // Required K_n schema; only nodal stiffness histories are carried.
    visit_history(history,[&](const char*,const auto& channel) {
        w.integer(Node(channel.index.size()));
        for(const auto& row:channel.rows) if(row.live) {
            HistoryCodec<std::decay_t<decltype(row.key)>>::put(w,row.key);
            HistoryCodec<std::decay_t<decltype(row.value)>>::put(w,row.value);
        }
    });
}
inline ContactHistory decode_history(ContactPacketReader& r) {
    ContactHistory history;
    if(r.integer()!=6) throw std::invalid_argument("unsupported contact history schema; nodal history version 6 is required");
    visit_history(history,[&](const char*,auto& channel) {
        using Row=typename std::decay_t<decltype(channel)>::Row;
        const auto count=r.count(2);
        for(size_t i=0;i<count;++i) {
            auto key=HistoryCodec<decltype(Row::key)>::get(r);
            auto value=HistoryCodec<decltype(Row::value)>::get(r);
            if(channel.contains(key)) throw std::invalid_argument("duplicate contact packet history key");
            channel.set(key,std::move(value));
        }
    });
    return history;
}
struct ContactTask { Node home=0; double area=0.,effective=0.; ContactNodeRecord metadata; bool assigned=true; };
struct ContactLifecycleView {
    Ids nodes;
    std::vector<ContactFaceRecord> faces;
    NodeMetadata metadata;
    std::map<Node,ContactTask> tasks;
    std::map<Node,Node> overrides;
    std::set<Node> home_nodes;
    Node step=-1;
};
struct ContactHistoryTransfer {
    Node step=-1;
    std::map<Node,ContactTask> tasks;
    ContactHistory history; // sparse channels use physical IDs on the wire
    std::map<Node,std::pair<Node,V2>> trackers;
    std::optional<std::map<Node,V3>> previous;
    std::vector<ContactFaceRecord> faces;
    NodeMetadata metadata;
};
inline void encode_transfer(ContactPacketWriter& w,const ContactHistoryTransfer& t) {
    w.integer(t.step); w.integer(Node(t.tasks.size()));
    for(const auto& [n,task]:t.tasks) {
        w.integer(n); w.integer(task.home); w.number(task.area); w.number(task.effective);
        w.integer(task.metadata.host); w.vector(task.metadata.reference);
    }
    encode_history(w,t.history);
    w.integer(Node(t.trackers.size()));
    for(const auto& [n,v]:t.trackers) { w.integer(n); HistoryCodec<std::pair<Node,V2>>::put(w,v); }
    w.integer(bool(t.previous));
    if(t.previous) { w.integer(Node(t.previous->size())); for(const auto& [n,x]:*t.previous) { w.integer(n); w.vector(x); } }
    write_faces(w,t.faces); write_metadata(w,t.metadata);
}
inline ContactHistoryTransfer decode_transfer(ContactPacketReader& r) {
    ContactHistoryTransfer t; t.step=r.integer(); auto count=r.count(8);
    for(size_t i=0;i<count;++i) {
        Node n=r.integer(); ContactTask task; task.home=r.integer(); task.area=r.number(); task.effective=r.number();
        task.metadata.host=r.integer(); task.metadata.reference=r.vector();
        if(!t.tasks.emplace(n,task).second) throw std::invalid_argument("duplicate contact task packet custody");
    }
    t.history=decode_history(r); count=r.count(4);
    for(size_t i=0;i<count;++i) {
        Node n=r.integer(); auto value=HistoryCodec<std::pair<Node,V2>>::get(r);
        if(!t.trackers.emplace(n,value).second) throw std::invalid_argument("duplicate contact tracker custody");
    }
    if(HistoryCodec<bool>::get(r)) {
        t.previous.emplace(); count=r.count(4);
        for(size_t i=0;i<count;++i) { Node n=r.integer(); V3 x=r.vector();
            if(!t.previous->emplace(n,x).second) throw std::invalid_argument("duplicate previous contact endpoint"); }
    }
    t.faces=read_faces(r); t.metadata=read_metadata(r); return t;
}
struct ContactMigrationPacket {
    std::optional<ContactHistoryTransfer> transfer;
    std::vector<std::array<Node,3>> updates;
};
inline Bytes encode_migration(const ContactMigrationPacket& p) {
    ContactPacketWriter w; w.integer(6); w.integer(bool(p.transfer));
    if(p.transfer) encode_transfer(w,*p.transfer);
    HistoryCodec<std::vector<std::array<Node,3>>>::put(w,p.updates); return std::move(w.bytes);
}
inline ContactMigrationPacket decode_migration(const Bytes& bytes) {
    ContactPacketReader r(bytes); if(r.integer()!=6) throw std::invalid_argument("invalid contact migration version");
    ContactMigrationPacket p; if(HistoryCodec<bool>::get(r)) p.transfer=decode_transfer(r);
    p.updates=HistoryCodec<std::vector<std::array<Node,3>>>::get(r); r.end(); return p;
}
inline IndexMap index_map(const Ids& ids) {
    IndexMap result;
    for(size_t i=0;i<ids.size();++i) if(!result.emplace(ids[i],Node(i)).second)
        throw std::invalid_argument("duplicate contact view identity");
    return result;
}
inline ContactHistoryTransfer pack_contact_history(const ContactLifecycleView& view,const ContactHistory& source,const Ids& slaves) {
    ContactHistoryTransfer t; t.step=view.step;
    auto local=index_map(view.nodes); IndexMap nodes,faces;
    for(size_t i=0;i<view.nodes.size();++i) nodes.emplace(Node(i),view.nodes[i]);
    for(size_t i=0;i<view.faces.size();++i) faces.emplace(Node(i),view.faces[i].number);
    std::set<Node> selected;
    // Before the first evaluation, assigned tasks have metadata but no
    // local history slots. Once stepping starts, a missing slot is an error.
    for(Node n:slaves) {
        const auto it=local.find(n);
        if(it!=local.end()) selected.insert(it->second);
        else if(view.step!=-1 || source.previous_coordinates || source.has_tracker)
            throw std::invalid_argument("contact migration lacks an endpoint history slot");
        t.tasks.emplace(n,view.tasks.at(n));
    }
    // Select sparse leaves only: never copy the rank's dense coordinates or
    // tracker arrays once per destination/batch.
    visit_history(t.history,[&](const char*,auto& channel,const auto& input) {
        for(const auto& row:input.rows)
            if(row.live && selected.count(history_node(row.key))) channel.set(row.key,row.value);
    },source);
    remap_history(t.history,nodes,faces);
    if(source.has_tracker) for(Node n:slaves) {
        Node i=local.at(n),f=source.tracker.at(i);
        t.trackers.emplace(n,std::make_pair(f>=0 ? faces.at(f) : Node(-1),source.xieta.at(i)));
    }
    auto [needed_faces,needed_nodes]=history_support(t.history);
    for(const auto& [n,tracker]:t.trackers) if(tracker.first>=0) {
        needed_nodes.insert(n); needed_faces.insert(tracker.first);
        for(const auto& f:view.faces) if(f.number==tracker.first) needed_faces.insert(f.neighbors.begin(),f.neighbors.end());
    }
    needed_nodes.insert(slaves.begin(),slaves.end());
    for(const auto& f:view.faces) if(needed_faces.count(f.number)) {
        t.faces.push_back(f); const auto support=contact_face_nodes(f); needed_nodes.insert(support.begin(),support.end());
    }
    if(source.previous_coordinates) t.previous.emplace();
    for(Node n:needed_nodes) {
        auto task=view.tasks.find(n);
        t.metadata.emplace(n,task!=view.tasks.end() ? task->second.metadata : view.metadata.at(n));
        if(t.previous) { Node i=local.at(n); const auto& x=*source.previous_coordinates;
            t.previous->emplace(n,V3{x.at(3*i),x.at(3*i+1),x.at(3*i+2)}); }
    }
    // Dense storage and physical-owner damping endpoints are not task payloads.
    t.history.tracker.clear(); t.history.xieta.clear(); t.history.has_tracker=false;
    t.history.previous_coordinates.reset(); t.history.previous_damping.reset(); return t;
}
inline bool same_metadata(const ContactNodeRecord& a,const ContactNodeRecord& b) { return a.host==b.host && a.reference==b.reference; }
inline void merge_contact_history(ContactLifecycleView& view,ContactHistory& state,const std::map<Node,Node>& outgoing,
                                  std::vector<ContactHistoryTransfer>& incoming) {
    const auto old_nodes=view.nodes; const auto old_faces=view.faces;
    std::map<Node,ContactFaceRecord> records;
    for(const auto& f:view.faces) records.emplace(f.number,f);
    std::map<Node,V3> previous; const bool have_previous=bool(state.previous_coordinates);
    if(have_previous) for(size_t i=0;i<old_nodes.size();++i) {
        const auto& x=*state.previous_coordinates; previous.emplace(old_nodes[i],V3{x.at(3*i),x.at(3*i+1),x.at(3*i+2)});
    }
    std::set<Node> retained;
    for(size_t i=0;i<old_nodes.size();++i) if(!outgoing.count(old_nodes[i])) retained.insert(Node(i));
    retain_contact_tasks(state,retained);
    for(const auto& [n,peer]:outgoing) { (void)peer; view.tasks.erase(n); }
    for(const auto& t:incoming) {
        if(t.step!=view.step) throw std::invalid_argument("contact migration crossed an endpoint boundary");
        if(bool(t.previous)!=have_previous) throw std::invalid_argument("contact migration previous endpoint presence differs");
        visit_history(t.history,[&](const char*,const auto& channel) {
            for(const auto& row:channel.rows) if(row.live && !t.tasks.count(history_node(row.key)))
                throw std::invalid_argument("contact packet contains another task's history");
        });
        for(const auto& [n,v]:t.trackers) {
            (void)v;
            if(!t.tasks.count(n)) throw std::invalid_argument("contact packet contains another task's tracker");
        }
        for(const auto& [n,task]:t.tasks) if(!view.tasks.emplace(n,task).second)
            throw std::invalid_argument("duplicate contact history custody");
        for(const auto& f:t.faces) {
            auto [it,added]=records.emplace(f.number,f);
            if(!added && !same_contact_face(it->second,f)) throw std::invalid_argument("contact migration has inconsistent face topology");
        }
        for(const auto& [n,m]:t.metadata) {
            auto [it,added]=view.metadata.emplace(n,m);
            if(!added && !same_metadata(it->second,m)) throw std::invalid_argument("contact migration has inconsistent vertex ownership/reference");
        }
        if(t.previous) for(const auto& [n,x]:*t.previous) {
            auto [it,added]=previous.emplace(n,x);
            if(!added && it->second!=x) throw std::invalid_argument("contact migration has inconsistent previous endpoint coordinates");
        }
    }
    std::set<Node> ids(old_nodes.begin(),old_nodes.end());
    for(const auto& t:incoming) for(const auto& [n,m]:t.metadata) { (void)m; ids.insert(n); }
    view.nodes.assign(ids.begin(),ids.end()); view.faces.clear();
    for(const auto& [n,f]:records) { (void)n; view.faces.push_back(f); }
    std::stable_sort(view.faces.begin(),view.faces.end(),[](const auto& a,const auto& b) {
        return (a.order>=0 ? a.order : a.number)<(b.order>=0 ? b.order : b.number);
    });
    auto nl=index_map(view.nodes); IndexMap fl,nmap,fmap;
    for(size_t i=0;i<view.faces.size();++i) fl.emplace(view.faces[i].number,Node(i));
    for(size_t i=0;i<old_nodes.size();++i) nmap.emplace(Node(i),nl.at(old_nodes[i]));
    for(size_t i=0;i<old_faces.size();++i) fmap.emplace(Node(i),fl.at(old_faces[i].number));
    remap_history(state,nmap,fmap); remap_trackers(state,nmap,fmap,view.nodes.size());
    if(have_previous) {
        state.previous_coordinates.emplace(); auto& x=*state.previous_coordinates; x.reserve(3*view.nodes.size());
        for(Node n:view.nodes) { auto value=previous.at(n); x.insert(x.end(),value.begin(),value.end()); }
    }
    for(auto& t:incoming) {
        for(const auto& [n,v]:t.trackers) {
            auto i=nl.at(n); state.tracker[i]=v.first>=0 ? fl.at(v.first) : Node(-1); state.xieta[i]=v.second;
        }
        remap_history(t.history,nl,fl); merge_contact_channels(state,t.history);
    }
}
struct ContactMigrationResult { bool moved=false,changed=false; ContactLifecycleView view; TransportStats stats; };
inline ContactMigrationResult migrate_contact(std::shared_ptr<ContactCommunication> comm,ContactHistory& state,
        ContactLifecycleView view,std::map<Node,Node> destinations,int batch,int window) {
    ContactMigrationResult result; std::vector<Ids> tasks(comm->size);
    std::vector<std::vector<std::array<Node,3>>> updates(comm->size); std::vector<double> rounds(1);
    comm->phase("contact migration plan",[&] {
        if(batch<1 || window<1) throw std::invalid_argument("invalid contact migration batch/window");
        for(auto it=destinations.begin();it!=destinations.end();) {
            const auto [n,peer]=*it;
            if(!view.tasks.count(n) || !view.tasks.at(n).assigned || peer<=0 || peer>=comm->size) throw std::invalid_argument("contact migration requires local tasks and worker destinations");
            if(peer==comm->rank) { it=destinations.erase(it); continue; }
            const auto home=view.tasks.at(n).home;
            if(home<=0 || home>=comm->size) throw std::invalid_argument("invalid contact task home");
            tasks[peer].push_back(n); updates[home].push_back({n,comm->rank,peer}); ++it;
        }
        for(int peer=0;peer<comm->size;++peer) rounds[0]=std::max(rounds[0],double((std::max(tasks[peer].size(),updates[peer].size())+batch-1)/batch));
    },&rounds);
    if(!rounds[0]) { result.view=std::move(view); return result; }
    std::vector<ContactHistoryTransfer> incoming; std::vector<std::array<Node,3>> changes;
    NativePeerExchange peers(comm,window);
    for(int round=0;round<int(rounds[0]);++round) {
        auto make=[&](int peer)->std::optional<ContactMigrationPacket> {
            size_t start=size_t(round)*batch; ContactMigrationPacket packet;
            if(start<tasks[peer].size()) packet.transfer=pack_contact_history(view,state,
                Ids(tasks[peer].begin()+start,tasks[peer].begin()+std::min(start+batch,tasks[peer].size())));
            if(start<updates[peer].size()) packet.updates.assign(updates[peer].begin()+start,
                updates[peer].begin()+std::min(start+batch,updates[peer].size()));
            if(packet.transfer || !packet.updates.empty()) return packet;
            return {};
        };
        auto receive=[&](const ContactMigrationPacket& packet)->std::optional<ContactMigrationPacket> {
            if(packet.transfer) {
                if(comm->rank==0) throw std::invalid_argument("contact migration sent tasks to the empty master");
                incoming.push_back(*packet.transfer);
            }
            changes.insert(changes.end(),packet.updates.begin(),packet.updates.end()); return {};
        };
        peers.roundtrip<ContactMigrationPacket,ContactMigrationPacket>(make,receive,[](const auto&) {},
            encode_migration,decode_migration,encode_migration,decode_migration,[] {},result.stats,"contact history migration");
    }
    comm->phase("contact migration commit",[&] {
        result.changed=!destinations.empty() || !incoming.empty();
        if(result.changed) merge_contact_history(view,state,destinations,incoming);
        std::set<Node> seen;
        for(const auto& change:changes) {
            const auto [n,old,next]=change;
            auto it=view.overrides.find(n); Node custodian=it==view.overrides.end() ? comm->rank : it->second;
            if(!seen.insert(n).second || !view.home_nodes.count(n) || custodian!=old)
                throw std::invalid_argument("contact migration has inconsistent home custody");
            if(next==comm->rank) view.overrides.erase(n); else view.overrides[n]=next;
        }
    });
    result.moved=true; result.view=std::move(view); return result;
}
struct ContactSurfaceClosure {
    ContactClosure closure;
    std::vector<ContactFaceRecord> faces;
    TransportStats stats;
};
inline ContactSurfaceClosure close_distributed_surface(std::shared_ptr<ContactCommunication> comm,
        ContactHistory& state,const ContactLifecycleView& view,const std::vector<ContactFaceRecord>& owners,
        const Ids& mesh_nodes,const std::vector<unsigned char>& owned,const std::vector<double>& reference,
        MatrixView displacement,const std::optional<std::vector<double>>& previous,const Ids& removed,Node step,int window,
        bool defer_body=false) {
    ContactSurfaceClosure result; std::map<Node,ContactFaceRecord> local,live;
    Ids needed,hosts; std::vector<double> coordinates;
    std::shared_ptr<IndexMap> index;
    comm->phase("surface native input preparation",[&] {
        if(reference.size()!=3*mesh_nodes.size() || owned.size()!=mesh_nodes.size() ||
           displacement.rows!=mesh_nodes.size() || displacement.columns!=3 ||
           (previous && previous->size()!=reference.size())) throw std::invalid_argument("invalid native surface endpoint layout");
        index=std::make_shared<IndexMap>(index_map(mesh_nodes));
        for(const auto& f:owners) if(!local.emplace(f.number,f).second) throw std::invalid_argument("duplicate surface owner face");
        for(const auto& f:view.faces) needed.push_back(f.number);
        for(Node n:view.nodes) hosts.push_back(view.metadata.at(n).host);
        coordinates.resize(reference.size());
        for(size_t i=0;i<mesh_nodes.size();++i) for(size_t j=0;j<3;++j) {
            const double x=reference[3*i+j]+displacement(i,j);
            if(!force_work_finite(x)||(previous&&!force_work_finite((*previous)[3*i+j])))
                throw std::invalid_argument("nonfinite surface closure endpoint");
            coordinates[3*i+j]=x;
        }
    });
    NativePeerExchange peers(comm,window);
    auto encode_ids=[](const Ids& ids) { ContactPacketWriter w; w.counted(ids); return std::move(w.bytes); };
    auto decode_ids=[](const Bytes& b) { ContactPacketReader r(b); auto ids=r.counted(); r.end(); return ids; };
    auto encode_faces=[](const std::vector<ContactFaceRecord>& f) { ContactPacketWriter w; write_faces(w,f); return std::move(w.bytes); };
    auto decode_faces=[](const Bytes& b) { ContactPacketReader r(b); auto f=read_faces(r); r.end(); return f; };
    peers.roundtrip<Ids,std::vector<ContactFaceRecord>>(
        [&](int peer)->std::optional<Ids> { if(peer && !needed.empty()) return needed; return {}; },
        [&](const Ids& ids)->std::optional<std::vector<ContactFaceRecord>> {
            std::vector<ContactFaceRecord> found;
            for(Node n:ids) { auto it=local.find(n); if(it!=local.end()) found.push_back(it->second); }
            if(!found.empty()) return found;
            return {};
        },
        [&](const std::vector<ContactFaceRecord>& found) {
            for(const auto& f:found) if(!live.emplace(f.number,f).second)
                throw std::invalid_argument("multiple physical owners of a contact surface face");
        },encode_ids,decode_ids,encode_faces,decode_faces,[] {},result.stats,"surface history lookup");
    auto ownership=std::make_shared<const std::vector<unsigned char>>(owned);
    NativeOwnerExchange fetch(comm,index,ownership);
    const MatrixView now_view{coordinates.data(),mesh_nodes.size(),3,3,1};
    const MatrixView old_view{previous ? previous->data() : coordinates.data(),mesh_nodes.size(),3,3,1};
    // Same owner exchange/physical IDs; send originals, never rounded global DU.
    fetch.rebuild_fetch(view.nodes,hosts,{now_view,old_view},result.stats); fetch.transfer(true,result.stats);
    const auto& ghost=fetch.consume_fetch(result.stats);
    std::vector<ContactReductionPair> packed;
    comm->phase("surface native history closure",[&] {
        Ids mapping,removed_rows; auto rows=index_map(view.nodes);
        for(size_t i=0;i<view.faces.size();++i) mapping.push_back(live.count(view.faces[i].number) ? Node(i) : Node(-1));
        for(Node n:removed) { auto it=rows.find(n); if(it!=rows.end()) removed_rows.push_back(it->second); }
        // The nodal domain's producers retain every positive-material slave support, and a master face leaves only
        // with its owner dead. Nodal episodes close on that actual removal, with no facet-offset transfer/rebirth.
        const auto count=view.nodes.size();
        if(ghost.size()!=6*count)throw std::invalid_argument("surface original endpoint fetch layout differs");
        std::vector<double> increment(3*count);
        for(size_t n=0;n<count;++n)for(size_t d=0;d<3;++d)increment[3*n+d]=ghost[6*n+d]-ghost[6*n+3+d];
        const auto now=count ? EndpointCoordinates{ghost.data(),6} : EndpointCoordinates{};
        const auto old=count ? EndpointCoordinates{ghost.data()+3,6} : EndpointCoordinates{};
        result.closure=close_contact_topology(state,mapping,removed_rows,increment,step,true,true,true,{},
            false,true,removed_rows,defer_body,now,old);
        result.faces=view.faces;
        for(auto& f:result.faces) { auto it=live.find(f.number); if(it!=live.end()) f=it->second; }
        visit_contact_step_accum(result.closure.acc,[&](const char*,auto& value,bool maximum) {
            packed.push_back({maximum ? 0. : double(value),maximum ? double(value) : -INF});
        });
        packed.push_back({double(result.closure.pairs_closed),-INF});
        packed.push_back({double(result.closure.keys_remapped),-INF});
    });
    comm->mixed(packed); size_t slot=0;
    visit_contact_step_accum(result.closure.acc,[&](const char*,auto& value,bool maximum) {
        const auto& entry=packed[slot++];
        value=std::decay_t<decltype(value)>(maximum ? entry.maximum : entry.sum);
    });
    result.closure.pairs_closed=Node(packed[slot++].sum); result.closure.keys_remapped=Node(packed[slot++].sum);
    return result;
}
} // namespace ck
