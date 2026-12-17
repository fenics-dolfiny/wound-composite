// Typed reverse requests, owner-local exact partials and canonical winner
// publication. Neither Python objects nor replicated surface fields occur.
#pragma once
#include "reverse.hpp"
#include "search_protocol.hpp"
#include <functional>

namespace ck {
struct ReverseProtocolQuery {
    std::vector<ReverseQuery> queries;
    Ids history;
    Node generation=0;
    Ids known;
};
// distance_upper is an outward squared-distance bound [m^2].
struct RemoteReversePartial { ContactCandidate candidate; Ids vertices; Node order=-1; bool rejected=false; double distance_upper=INF; };
struct ReverseProtocolReply {
    std::map<Node,std::array<std::optional<RemoteReversePartial>,3>> partials;
    ContactReply topology;
    std::vector<double> activity; // delivered record values, even when connectivity is retained
    bool nodal=false;
    std::map<Node,FeatureDistanceObligation> geometry_obligations;
};
inline Bytes encode_reverse_query(const ReverseProtocolQuery& query) {
    if(query.generation<0 || !std::is_sorted(query.known.begin(),query.known.end()) ||
       std::adjacent_find(query.known.begin(),query.known.end())!=query.known.end() ||
       std::any_of(query.known.begin(),query.known.end(),[](Node n) { return n<0; }))
        throw std::invalid_argument("invalid retained reverse topology request");
    ContactPacketWriter w; w.integer(5);
    w.integer(Node(query.queries.size()));
    for(const auto& q:query.queries) {
        w.integer(q.node); w.vector(q.point); w.integer(bool(q.entry)); if(q.entry) w.vector(*q.entry);
        w.integer(q.previous); w.integer(q.physical_custody);
        w.integer(q.exposed_face); w.number(q.exposed_upper);
    }
    w.counted(query.history); w.integer(query.generation); w.counted(query.known); return std::move(w.bytes);
}
inline ReverseProtocolQuery decode_reverse_query(const Bytes& bytes) {
    ContactPacketReader r(bytes); ReverseProtocolQuery out;
    if(r.integer()!=5) throw std::invalid_argument("invalid reverse query version");
    const auto n=r.count(9); out.queries.reserve(n);
    std::set<Node> seen;
    for(size_t i=0;i<n;++i) {
        ReverseQuery q; q.node=r.integer(); q.point=r.vector(); const auto entry=r.integer();
        if(entry!=0 && entry!=1) throw std::invalid_argument("invalid reverse entry flag");
        if(entry) q.entry=r.vector();
        q.previous=r.integer();
        const auto custody=r.integer();
        if(custody!=0 && custody!=1) throw std::invalid_argument("invalid reverse custody flag");
        q.physical_custody=bool(custody);
        q.exposed_face=r.integer(); q.exposed_upper=r.number();
        if(q.exposed_face<-1 || !std::isfinite(q.exposed_upper) || q.exposed_upper<0.)
            throw std::invalid_argument("invalid exposed reverse query");
        if(!seen.insert(q.node).second) throw std::invalid_argument("duplicate reverse query node");
        out.queries.push_back(q);
    }
    out.history=r.counted(); out.generation=r.integer(); out.known=r.counted(); r.end();
    if(out.generation<0 || !std::is_sorted(out.known.begin(),out.known.end()) ||
       std::adjacent_find(out.known.begin(),out.known.end())!=out.known.end() ||
       std::any_of(out.known.begin(),out.known.end(),[](Node n) { return n<0; }))
        throw std::invalid_argument("invalid retained reverse topology request");
    return out;
}
inline Bytes encode_reverse_reply(const ReverseProtocolReply& reply,
                                  ContactReplyMode mode=ContactReplyMode::geometry) {
    if(reply.activity.size()!=reply.topology.selected.size())
        throw std::invalid_argument("reverse current activity and selected faces disagree");
    if(!reply.nodal && !reply.geometry_obligations.empty())
        throw std::invalid_argument("geometry obligations require nodal reverse replies");
    ContactPacketWriter w; w.integer(reply.nodal ? 4 : 3);
    w.integer(Node(reply.partials.size()));
    for(const auto& row:reply.partials) {
        w.integer(row.first);
        for(const auto& item:row.second) {
            w.integer(bool(item)); if(!item) continue;
            const auto& p=*item; const auto& c=p.candidate;
            w.integer(c.face); w.integer(p.order); w.integer(p.rejected);
            w.number(c.d2); w.number(c.gap); w.number(c.dip); w.vector(c.normal);
            if(reply.nodal) w.number(p.distance_upper);
            w.integer(bool(c.xieta)); if(c.xieta) for(auto x:*c.xieta) w.number(x);
            w.counted(p.vertices);
            if(p.vertices.size()!=c.weights.size()) throw std::invalid_argument("reverse winner support size differs");
            for(auto x:c.weights) w.number(x);
        }
    }
    if(reply.nodal) {
        w.integer(Node(reply.geometry_obligations.size()));
        for(const auto& [node,obligation]:reply.geometry_obligations) {
            w.integer(node); w.number(obligation.lower); w.integer(Node(obligation.reason));
        }
    }
    w.integer(Node(reply.activity.size())); for(double value:reply.activity) w.number(value);
    write_contact_reply(w,reply.topology,mode);
    return std::move(w.bytes);
}
inline ReverseProtocolReply read_reverse_reply(const Bytes& bytes,ContactReplyMode mode) {
    ContactPacketReader r(bytes); ReverseProtocolReply out;
    const auto version=r.integer();
    if(version!=3 && version!=4) throw std::invalid_argument("invalid reverse reply version");
    out.nodal=version==4;
    const auto n=r.count(2);
    for(size_t i=0;i<n;++i) {
        const auto node=r.integer();
        std::array<std::optional<RemoteReversePartial>,3> row;
        for(auto& value:row) {
            const auto present=r.integer(); if(present!=0 && present!=1) throw std::invalid_argument("invalid reverse partial flag");
            if(!present) continue;
            RemoteReversePartial p; auto& c=p.candidate; c.node=node;
            c.face=r.integer(); p.order=r.integer(); const auto rejected=r.integer();
            if(rejected!=0 && rejected!=1) throw std::invalid_argument("invalid reverse rejection flag");
            p.rejected=rejected; c.d2=r.number(); c.gap=r.number(); c.dip=r.number(); c.normal=r.vector();
            if(out.nodal) {
                p.distance_upper=r.number();
                if(!std::isfinite(c.d2) || c.d2<0. || std::isnan(p.distance_upper) || p.distance_upper<c.d2)
                    throw std::invalid_argument("invalid nodal reverse distance bound");
            }
            const auto xe=r.integer(); if(xe!=0 && xe!=1) throw std::invalid_argument("invalid reverse parametric flag");
            if(xe) c.xieta=V2{r.number(),r.number()};
            p.vertices=r.counted(); if(p.vertices.size()>r.remaining()/8) throw std::invalid_argument("truncated reverse weights");
            c.weights.resize(p.vertices.size()); for(auto& x:c.weights) x=r.number();
            value=std::move(p);
        }
        if(!out.partials.emplace(node,std::move(row)).second) throw std::invalid_argument("duplicate reverse partial row");
    }
    if(out.nodal) {
        const auto count=r.count(3);
        for(size_t i=0;i<count;++i) {
            const auto node=r.integer(); const auto lower=r.number(); const auto reason=r.integer();
            if(node<0 || !std::isfinite(lower) || lower<0. || (reason!=1 && reason!=2) ||
               !out.geometry_obligations.emplace(node,FeatureDistanceObligation{lower,FeatureGeometryFailure(reason)}).second)
                throw std::invalid_argument("invalid nodal reverse geometry obligation");
        }
    }
    out.activity.resize(r.count()); for(auto& value:out.activity) value=r.number();
    Bytes remaining(bytes.begin()+r.position,bytes.end()); out.topology=read_contact_reply(remaining,mode); r.position=bytes.size();
    if(out.activity.size()!=out.topology.selected.size() ||
       std::any_of(out.activity.begin(),out.activity.end(),[](double x) { return !std::isfinite(x) || x<0.; }))
        throw std::invalid_argument("invalid reverse current face activity");
    r.end(); return out;
}
inline ReverseProtocolReply decode_reverse_reply(const Bytes& bytes) {
    return read_reverse_reply(bytes,ContactReplyMode::geometry);
}
// Owner tokens identify immutable connectivity/reference authority, not an
// endpoint's current activity or geometry. Copies share immutable retained
// records; each constructor/reconfiguration and changed feature star gets a
// process-unique token, so abandoned trial tokens can never name new contents.
struct ReverseSearchCache {
    Node owner_generation=0;
    ContactTopologyCache retained;
    ReverseSearchCache() { invalidate_owner(); }
    void invalidate_owner() {
        const auto token=next_certificate_identity();
        if(token>uint64_t(std::numeric_limits<Node>::max()))
            throw std::overflow_error("reverse topology generation exhausted");
        owner_generation=Node(token);
    }
};
inline bool same_reverse_topology(const ContactFaceRecord& a,const ContactFaceRecord& b) {
    return a.number==b.number && a.order==b.order && a.vertices==b.vertices && a.owner_vertices==b.owner_vertices &&
           a.neighbors==b.neighbors && a.feature_support==b.feature_support &&
           a.has_nodal_owner==b.has_nodal_owner && a.volume_element==b.volume_element &&
           std::memcmp(a.volume_scale.data(),b.volume_scale.data(),8*sizeof(double))==0;
}
inline std::shared_ptr<const RetainedContactTopology> reverse_topology_reply(const ReverseProtocolReply& reply,
        const std::shared_ptr<const RetainedContactTopology>& previous) {
    const auto& topology=reply.topology;
    if(topology.generation<=0 || topology.selected.size()!=reply.activity.size() ||
       std::any_of(reply.activity.begin(),reply.activity.end(),[](double x) { return !std::isfinite(x) || x<0.; }))
        throw std::invalid_argument("invalid retained reverse topology reply");
    std::shared_ptr<const RetainedContactTopology> cache=previous;
    if(!cache || cache->generation!=topology.generation || !topology.faces.empty() || !topology.metadata.empty()) {
        auto next=std::make_shared<RetainedContactTopology>();
        if(cache && cache->generation==topology.generation) *next=*cache;
        next->generation=topology.generation;
        std::set<Node> seen;
        for(const auto& face:topology.faces) {
            if(!seen.insert(face.number).second) throw std::invalid_argument("duplicate reverse topology face");
            const auto old=next->faces.find(face.number);
            if(old!=next->faces.end() && !same_reverse_topology(old->second,face))
                throw std::invalid_argument("reverse topology changed without a new owner generation");
            next->faces[face.number]=face;
        }
        for(const auto& node:topology.metadata) {
            const auto old=next->metadata.find(node.first);
            if(old!=next->metadata.end() && (old->second.host!=node.second.host ||
               std::memcmp(old->second.reference.data(),node.second.reference.data(),3*sizeof(double))))
                throw std::invalid_argument("reverse reference ownership changed without a new owner generation");
            next->metadata[node.first]=node.second;
        }
        cache=std::move(next);
    }
    std::set<Node> selected;
    for(Node number:topology.selected) {
        if(!selected.insert(number).second) throw std::invalid_argument("duplicate selected reverse face");
        const auto& face=cache->faces.at(number);
        for(Node node:contact_face_nodes(face)) (void)cache->metadata.at(node);
    }
    return cache;
}
struct NativeReverseSearchResult {
    NativeSearchResult support;
    std::map<Node,RemoteReversePartial> selected;
    std::array<Node,3> filter{};
};
struct ReverseSearchWorkspace {
    Ids face_ids,active_of;
    std::map<Node,size_t> face_of;
    std::optional<ReverseFaceIndex> index;
    void prepare(const std::vector<ContactFaceRecord>& faces,const ReverseGeometry& geometry,bool indexed) {
        bool same=face_ids.size()==faces.size();
        for(size_t f=0;same && f<faces.size();++f) same=face_ids[f]==faces[f].number;
        if(!same) {
            face_ids.clear(); face_of.clear();
            for(size_t f=0;f<faces.size();++f) {
                if(!face_of.emplace(faces[f].number,f).second)
                    throw std::invalid_argument("duplicate reverse owner face identity");
                face_ids.push_back(faces[f].number);
            }
        }
        active_of.assign(faces.size(),-1);
        for(size_t f=0;f<geometry.active.size();++f) {
            const Node row=geometry.active[f];
            if(row<0 || size_t(row)>=faces.size() || active_of[size_t(row)]>=0)
                throw std::invalid_argument("invalid reverse active face row");
            active_of[size_t(row)]=Node(f);
        }
        if(indexed) {
            if(index) index->reset(geometry.lower,geometry.upper,geometry.active);
            else index.emplace(geometry.lower,geometry.upper,geometry.active);
        }
    }
};
// Split only the packet-wide indexed nodal route. A generic/mixed packet keeps
// its original whole-packet dispatch, rather than changing search arithmetic
// when a subset happens to have no entry filter or only usable index points.
template<class Finalize>
struct ReverseReplySlices {
    template<class Reply> using Partial=ReverseSelection;
    const ReverseGeometry& geometry;
    const ReversePolicy& policy;
    const ReverseFaceIndex* index;
    Finalize finalize;
    ReverseReplySlices(const ReverseGeometry& g,const ReversePolicy& p,const ReverseFaceIndex* i,Finalize f)
        :geometry(g),policy(p),index(i),finalize(std::move(f)) {}
    size_t count(const ReverseProtocolQuery& request,int threads) const {
        if(!policy.nodal || !geometry.features || policy.topk<=0 || !index ||
           index->size()!=geometry.active.size() ||
           std::any_of(request.queries.begin(),request.queries.end(),[&](const auto& q) {
               return bool(q.entry) || !index->usable(q.point);
           })) return 1;
        return std::min(size_t(threads),std::max(size_t(1),request.queries.size()/4));
    }
    static std::pair<size_t,size_t> range(size_t size,size_t part,size_t parts) {
        if(!parts || part>=parts) throw std::invalid_argument("invalid reverse query range");
        const size_t width=size/parts,extra=size%parts;
        const size_t begin=part*width+std::min(part,extra);
        return {begin,begin+width+size_t(part<extra)};
    }
    Node local_bytes(const ReverseProtocolQuery& request) const {
        Node bytes=40;
        const auto add=[&](size_t count,Node width) {
            if(count>uint64_t(std::numeric_limits<Node>::max()-bytes)/uint64_t(width))
                throw std::overflow_error("reverse local work size exceeds int64");
            bytes+=Node(count)*width;
        };
        add(request.queries.size(),72); add(request.history.size(),8); add(request.known.size(),8);
        for(const auto& q:request.queries) if(q.entry) add(1,24);
        return bytes;
    }
    std::optional<ReverseProtocolReply> join(const ReverseProtocolQuery& request,
            std::vector<std::optional<ReverseSelection>>& parts,size_t begin,size_t end) const {
        if(end==begin+1 && parts[begin]) return finalize(request,std::move(*parts[begin]));
        ReverseSelection found;
        for(size_t i=begin;i<end;++i) {
            if(!parts[i]) throw std::invalid_argument("missing reverse query range reply");
            found.partials.merge(parts[i]->partials);
            if(!parts[i]->partials.empty()) throw std::invalid_argument("duplicate reverse query range node");
            found.geometry_obligations.merge(parts[i]->geometry_obligations);
            if(!parts[i]->geometry_obligations.empty()) throw std::invalid_argument("duplicate reverse geometry range node");
        }
        return finalize(request,std::move(found));
    }
};
inline NativeReverseSearchResult distributed_reverse_search(ContactCommunication& comm,NativePeerExchange& peers,
        const std::vector<ContactFaceRecord>& faces,const std::map<Node,ContactNodeRecord>& metadata,const Ids& mesh_nodes,
        ReverseGeometry& geometry,const std::vector<ReverseQuery>& queries,const std::set<Node>& history,
        const std::set<Node>& mandatory,const ReversePolicy& policy,int batch_size,bool reset,TransportStats& transport,CpStats& stats,
        const std::vector<std::array<double,6>>* query_directory=nullptr,double radius2=INF,
        const std::function<void(const NativeReverseSearchResult&)>& completed={},
        std::vector<double>* completion_evidence=nullptr,ReverseSearchCache* cache=nullptr,
        ReverseSearchWorkspace* scratch=nullptr,const std::set<Node>* deferred_geometry_nodes=nullptr) {
    if(batch_size<1) throw std::invalid_argument("reverse query batch must be positive");
    NativeReverseSearchResult out;
    ContactTopologyCache next_cache=cache ? cache->retained : ContactTopologyCache{};
    const Node owner_generation=cache ? cache->owner_generation : 1;
    ReverseSearchWorkspace temporary;
    auto& workspace=scratch ? *scratch : temporary;
    const auto& face_of=workspace.face_of;
    // One immutable bound tree per physical endpoint, reused by every peer
    // request/batch. Current coordinates/topology are never reused as stale bounds.
    const ReverseFaceIndex* nearest_index=nullptr;
    std::vector<double> count{double((queries.size()+batch_size-1)/batch_size)};
    const bool indexed=policy.nodal;
    comm.phase(indexed ? "nodal nearest bound index" : "native reverse owner preparation",[&] {
        workspace.prepare(faces,geometry,indexed);
        if(indexed) nearest_index=&*workspace.index;
    },&count); // Reuse the mandatory batch-count MAX; no extra collective.
    const size_t batches=std::max<size_t>(1,size_t(count[0]));
    std::map<Node,ContactFaceRecord> records;
    std::map<Node,Node> record_owners;
    // Query ranges own their CP/search scratch and counters. Owner geometry,
    // the bound index and topology generation are immutable inside the team.
    const auto answer_queries=[&geometry,&face_of,&policy,&nearest_index,radius2](
            const ReverseProtocolQuery& request,size_t begin,size_t end,CpStats& stats,Node& peak) {
        peak=std::max(peak,Node(request.queries.size()));
        std::vector<ReverseQuery> local_queries(request.queries.begin()+begin,request.queries.begin()+end);
        for(auto& q:local_queries) { auto previous=face_of.find(q.previous); q.previous=previous==face_of.end() ? -1 : Node(previous->second); }
        for(auto& q:local_queries) if(q.exposed_face>=0) {
            const auto owner=face_of.find(q.exposed_face);
            q.exposed_face=owner==face_of.end() ? -2 : Node(owner->second);
        }
        return reverse_select(geometry,local_queries,policy,stats,true,false,nullptr,nullptr,nearest_index,radius2,policy.nodal);
    };
    // Keep conversion and needed/history support assembly after ALL queries in
    // the original packet. A malformed mapping therefore retains its original
    // query-stat prefix, and selected topology/geometry is materialized once.
    const auto finish_answer=[&geometry,&face_of,&faces,&metadata,&mesh_nodes,&comm,&policy,&workspace,
                              owner_generation](const ReverseProtocolQuery& request,ReverseSelection found)
            -> std::optional<ReverseProtocolReply> {
        ReverseProtocolReply reply;
        reply.nodal=policy.nodal;
        reply.geometry_obligations=std::move(found.geometry_obligations);
        std::set<Node> needed;
        for(auto number:request.history) if(face_of.count(number)) needed.insert(number);
        for(auto& row:found.partials) {
            auto& values=reply.partials[row.first];
            for(size_t j=0;j<3;++j) if(row.second[j]) {
                RemoteReversePartial p; p.candidate=std::move(row.second[j]->candidate); p.rejected=row.second[j]->rejected;
                p.distance_upper=row.second[j]->distance_upper;
                const auto& f=faces.at(size_t(p.candidate.face)); p.candidate.face=f.number; p.order=f.order;
                for(auto v:p.candidate.vertices) p.vertices.push_back(mesh_nodes.at(size_t(v)));
                p.candidate.vertices.clear(); needed.insert(f.number); values[j]=std::move(p);
            }
        }
        auto& topology=reply.topology; topology.peer=comm.rank; topology.generation=owner_generation; topology.offsets={0};
        for(auto number:needed) {
            const auto& f=faces.at(face_of.at(number)); topology.selected.push_back(number); reply.activity.push_back(f.activity);
            if(!policy.nodal) {
                ContactFaceFields fields; const Node active=workspace.active_of.at(face_of.at(number)); fields.invalid=active<0;
                if(active>=0) { fields.center=geometry.centers[size_t(active)]; fields.normal=geometry.normals[size_t(active)]; }
                if(geometry.features) { fields.has_features=true; fields.features=geometry.features->fields.at(face_of.at(number)); }
                topology.geometry.push_back(fields);
            }
            if(request.generation!=owner_generation || !std::binary_search(request.known.begin(),request.known.end(),number)) {
                topology.faces.push_back(f);
                for(auto node:contact_face_nodes(f)) topology.metadata[node]=metadata.at(node);
            }
        }
        // A broadcast history lookup often reaches an unrelated owner. The
        // peer protocol permits no reply; an empty map/topology contributes
        // nothing to selection or mandatory-history custody validation below.
        if(reply.partials.empty() && topology.selected.empty() && reply.geometry_obligations.empty()) return std::nullopt;
        return reply;
    };
    const auto answer_into=[&](const ReverseProtocolQuery& request,CpStats& stats,Node& peak) {
        return finish_answer(request,answer_queries(request,0,request.queries.size(),stats,peak));
    };
    const auto reply_mode=policy.nodal ? ContactReplyMode::topology_only : ContactReplyMode::geometry;
    const auto encode_reply=[reply_mode](const ReverseProtocolReply& reply) {
        return encode_reverse_reply(reply,reply_mode);
    };
    const auto decode_reply=[reply_mode](const Bytes& bytes) { return read_reverse_reply(bytes,reply_mode); };
    std::map<Node,FeatureGeometryFailure> unresolved_geometry;
    for(size_t batch=0;batch<batches;++batch) {
        ReverseProtocolQuery request;
        const auto begin=std::min(batch*size_t(batch_size),queries.size()),end=std::min(begin+size_t(batch_size),queries.size());
        request.queries.assign(queries.begin()+begin,queries.begin()+end);
        if(batch==0) request.history.assign(history.begin(),history.end());
        std::map<Node,std::array<std::optional<RemoteReversePartial>,3>> winners;
        std::map<Node,FeatureDistanceObligation> geometry_obligations;
        const auto make_request=[&](int peer) -> std::optional<ReverseProtocolQuery> {
            if(peer==0 || (request.queries.empty() && request.history.empty())) return std::nullopt;
            ReverseProtocolQuery routed;
            routed.history=request.history;
            const auto retained=next_cache.find(peer);
            if(retained!=next_cache.end()) {
                routed.generation=retained->second->generation;
                for(const auto& face:retained->second->faces) routed.known.push_back(face.first);
            }
            if(query_directory) {
                const auto& box=query_directory->at(size_t(peer));
                for(const auto& q:request.queries) {
                    bool keep=true; for(int d=0;d<3;++d) keep=keep && !(q.point[d]<box[d]) && !(q.point[d]>box[d+3]);
                    if(keep) routed.queries.push_back(q);
                }
                if(routed.queries.empty() && routed.history.empty()) return std::nullopt;
            } else routed.queries=request.queries;
            return routed;
        };
        const auto consume_reply=[&](const ReverseProtocolReply& reply) {
            if(reply.topology.peer<=0 || reply.topology.peer>=comm.size)
                throw std::invalid_argument("invalid reverse face-owner reply");
            if(reply.nodal!=policy.nodal) throw std::invalid_argument("reverse reply mode differs from query");
            for(const auto& [node,obligation]:reply.geometry_obligations) {
                if(std::none_of(request.queries.begin(),request.queries.end(),[&](const auto& q) { return q.node==node; }))
                    throw std::invalid_argument("reverse geometry obligation has no query");
                const auto old=geometry_obligations.find(node);
                if(old==geometry_obligations.end() || obligation.lower<old->second.lower) geometry_obligations[node]=obligation;
            }
            const auto at=next_cache.find(int(reply.topology.peer));
            const auto retained=reverse_topology_reply(reply,at==next_cache.end() ? nullptr : at->second);
            next_cache[int(reply.topology.peer)]=retained;
            for(size_t i=0;i<reply.topology.selected.size();++i) {
                const Node number=reply.topology.selected[i];
                auto old=record_owners.find(number);
                if(old!=record_owners.end() && old->second!=reply.topology.peer)
                    throw std::invalid_argument("reverse contact face has duplicate physical owners");
                record_owners[number]=reply.topology.peer; records[number]=retained->faces.at(number);
                records[number].activity=reply.activity[i];
                if(!policy.nodal) out.support.geometry[number]=reply.topology.geometry.at(i);
                for(Node node:contact_face_nodes(records[number])) {
                    const auto& metadata=retained->metadata.at(node);
                    const auto old=out.support.metadata.emplace(node,metadata);
                    if(!old.second && (old.first->second.host!=metadata.host ||
                       std::memcmp(old.first->second.reference.data(),metadata.reference.data(),3*sizeof(double))))
                        throw std::invalid_argument("reverse owners disagree on shared reference metadata");
                }
            }
            for(const auto& row:reply.partials) for(size_t j=0;j<3;++j) if(row.second[j]) {
                auto& old=winners[row.first][j]; const auto& next=*row.second[j];
                if(!old || std::tie(next.candidate.d2,next.order)<std::tie(old->candidate.d2,old->order)) old=next;
            }
        };
        if(policy.reply_threads>1) {
            // Private range counters, folded in original packet/query order.
            std::vector<CpStats> slot_stats;
            std::vector<Node> slot_peaks;
            // A window holding fewer than 4 queries per thread answers serially: below that a thread's share is
            // comparable to the wake-ups a region costs on every rank of the node at once.  With core lending
            // (policy.lend_bytes > 0) the agreed lending lane on request bytes decides instead (protocol.hpp).
            peers.roundtrip_slots<ReverseProtocolQuery,ReverseProtocolReply>(make_request,
                [&slot_stats,&slot_peaks](size_t n) { slot_stats.assign(n,CpStats{}); slot_peaks.assign(n,Node(0)); },
                [](const ReverseProtocolQuery& query) { return query.queries.size(); },
                [&answer_queries,&slot_stats,&slot_peaks](const ReverseProtocolQuery& query,size_t slot,
                                                         size_t part,size_t parts) {
                    const auto range=ReverseReplySlices<decltype(finish_answer)>::range(query.queries.size(),part,parts);
                    return answer_queries(query,range.first,range.second,slot_stats[slot],slot_peaks[slot]);
                },
                [&](size_t slot) {
                    merge_cp_statistics(stats,slot_stats[slot]);
                    transport.query_points_peak=std::max(transport.query_points_peak,slot_peaks[slot]);
                },
                consume_reply,encode_reverse_query,decode_reverse_query,encode_reply,decode_reply,[] {},
                transport,policy.reply_threads,size_t(4*policy.reply_threads),"native reverse exact search",
                policy.lend_bytes,ReverseReplySlices(geometry,policy,nearest_index,finish_answer));
        } else {
            peers.roundtrip<ReverseProtocolQuery,ReverseProtocolReply>(make_request,
                [&](const ReverseProtocolQuery& query) { return answer_into(query,stats,transport.query_points_peak); },
                consume_reply,encode_reverse_query,decode_reverse_query,encode_reply,decode_reply,[] {},
                transport,"native reverse exact search");
        }
        for(const auto& q:request.queries) {
            const auto& best=winners[q.node];
            if(policy.nodal) {
                auto winner=best[1];
                if(winner && best[2] && std::isfinite(best[2]->candidate.d2) &&
                   best[2]->candidate.d2==winner->candidate.d2) winner=best[2];
                const auto obligation=geometry_obligations.find(q.node);
                if(obligation!=geometry_obligations.end() &&
                   !(winner && obligation->second.lower>winner->distance_upper)) {
                    unresolved_geometry.emplace(q.node,obligation->second.reason);
                    continue;
                }
                if(winner) out.selected[q.node]=std::move(*winner);
                continue;
            }
            const bool feature_choice=geometry.features &&
                ((best[0] && shared_feature(best[0]->candidate.weights)) || (best[1] && shared_feature(best[1]->candidate.weights)));
            const bool filtered=q.entry && best[0] && !feature_choice;
            auto winner=best[filtered ? 0 : 1]; if(!winner) continue;
            const Node changed=filtered && best[1] && best[0]->candidate.face!=best[1]->candidate.face;
            out.filter[0]+=changed; if(reset) out.filter[1]+=changed;
            if(best[2] && (!filtered || !best[2]->rejected) && std::isfinite(best[2]->candidate.d2)) {
                const auto& prior=*best[2];
                const bool shared_custody=geometry.features && q.physical_custody &&
                    prior.candidate.d2==winner->candidate.d2 &&
                    same_feature(prior.vertices,prior.candidate.weights,winner->vertices,winner->candidate.weights);
                const bool interior_hysteresis=!(geometry.features &&
                    (feature_choice || shared_feature(prior.candidate.weights))) &&
                    prior.candidate.d2<=winner->candidate.d2/(1.-policy.hysteresis);
                if(shared_custody || interior_hysteresis) winner=best[2];
            }
            out.selected[q.node]=std::move(*winner);
        }
        if(reset) out.filter[2]+=Node(request.queries.size());
    }
    comm.phase("native reverse retained support",[&] {
        std::set<Node> retained=history; for(const auto& row:out.selected) retained.insert(row.second.candidate.face);
        for(auto number:mandatory) if(!records.count(number)) throw std::invalid_argument("reverse contact history face has no owner");
        std::set<Node> nodes;
        for(const auto& item:records) if(retained.count(item.first)) {
            out.support.faces.push_back(item.second);
            const auto support=contact_face_nodes(item.second); nodes.insert(support.begin(),support.end());
        }
        std::sort(out.support.faces.begin(),out.support.faces.end(),[](const auto& a,const auto& b) { return a.order<b.order; });
        for(auto it=out.support.metadata.begin();it!=out.support.metadata.end();) {
            if(!nodes.count(it->first)) it=out.support.metadata.erase(it); else ++it;
        }
        if(completed) completed(out);
        for(const auto& [node,reason]:unresolved_geometry)
            if(!deferred_geometry_nodes || !deferred_geometry_nodes->count(node))
                throw ContactFeatureGeometryUnresolved(reason);
        if(cache) cache->retained=retain_contact_topology(next_cache,retained);
    },completion_evidence);
    return out;
}
} // namespace ck
