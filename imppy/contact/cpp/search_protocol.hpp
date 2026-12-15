// Sparse topology/geometry exchange in native form. Stable identities are
// signed int64 throughout; current fields are never retained as a valid halo.
#pragma once
#include <chrono>
#include "protocol.hpp"
#include "spatial.hpp"
#include "features.hpp"
#include <cstring>

namespace ck {
struct ContactNodeRecord { Node host=0; V3 reference{}; };
struct ContactFaceRecord {
    Node number=0,order=-1;
    Ids vertices,owner_vertices,neighbors;
    double activity=1.;
    std::vector<FeatureLoop> feature_support;
    bool has_nodal_owner=false;
    Node volume_element=-1;
    std::array<double,8> volume_scale{}; // V, Dbar(6), retained-orphan face layer stiffness per unit area
};
inline bool same_contact_face(const ContactFaceRecord& a,const ContactFaceRecord& b) {
    return a.number==b.number && a.order==b.order && a.vertices==b.vertices && a.owner_vertices==b.owner_vertices &&
           a.neighbors==b.neighbors && a.feature_support==b.feature_support && std::memcmp(&a.activity,&b.activity,sizeof(double))==0 &&
           a.has_nodal_owner==b.has_nodal_owner && a.volume_element==b.volume_element &&
           std::memcmp(a.volume_scale.data(),b.volume_scale.data(),8*sizeof(double))==0;
}
inline std::set<Node> contact_face_nodes(const ContactFaceRecord& face) {
    std::set<Node> nodes(face.vertices.begin(),face.vertices.end());
    nodes.insert(face.owner_vertices.begin(),face.owner_vertices.end());
    for(const auto& patch:face.feature_support) nodes.insert(patch.begin(),patch.end());
    return nodes;
}
struct ContactFaceFields {
    V3 center{},normal{}; double edge=0.; bool invalid=false;
    bool has_features=false;
    FeatureFields features{};
};
constexpr size_t contact_geometry_width=73;
inline void pack_contact_geometry(const ContactFaceFields& g,double* row) {
    std::copy(g.center.begin(),g.center.end(),row); std::copy(g.normal.begin(),g.normal.end(),row+3);
    row[6]=g.edge; row[7]=g.invalid; row[8]=g.has_features;
    for(size_t j=0;j<4;++j) std::copy(g.features[j].begin(),g.features[j].end(),row+9+16*j);
}
inline ContactFaceFields unpack_contact_geometry(const double* row) {
    ContactFaceFields g; std::copy_n(row,3,g.center.begin()); std::copy_n(row+3,3,g.normal.begin()); g.edge=row[6];
    if((row[7]!=0 && row[7]!=1) || (row[8]!=0 && row[8]!=1)) throw std::invalid_argument("invalid contact geometry flags");
    g.invalid=bool(row[7]); g.has_features=bool(row[8]);
    for(size_t j=0;j<4;++j) std::copy_n(row+9+16*j,16,g.features[j].begin());
    return g;
}
struct ContactQuery {
    Ids nodes,history,known;
    std::vector<V3> points;
    Node generation=0;
};
struct ContactReply {
    Node peer=0,generation=0;
    Ids selected,queries,offsets,candidates;
    std::vector<ContactFaceRecord> faces;
    std::map<Node,ContactNodeRecord> metadata;
    std::vector<ContactFaceFields> geometry;
};
enum class ContactReplyMode { geometry, topology_only };

// Explicit little-endian words avoid struct padding, host endianness, alignment
// assumptions and integer-to-double identity loss. Readers validate lengths
// before allocating, including nested face records from a corrupt peer.
struct ContactPacketWriter {
    Bytes bytes;
    // One little-endian word: the same eight bytes, appended together.
    void word(uint64_t value) {
        unsigned char little[8];
        for(int i=0;i<8;++i) little[i]=static_cast<unsigned char>((value>>(8*i))&255);
        bytes.insert(bytes.end(),little,little+8);
    }
    void integer(Node value) { uint64_t bits; std::memcpy(&bits,&value,8); word(bits); }
    void number(double value) { uint64_t bits; std::memcpy(&bits,&value,8); word(bits); }
    void vector(const V3& value) { for(double x:value) number(x); }
    void ids(const Ids& values) { for(Node x:values) integer(x); }
    void counted(const Ids& values) { integer(Node(values.size())); ids(values); }
};
struct ContactPacketReader {
    const Bytes& bytes;
    size_t position=0;
    explicit ContactPacketReader(const Bytes& b):bytes(b) {}
    size_t remaining() const { return bytes.size()-position; }
    uint64_t word() {
        if(remaining()<8) throw std::invalid_argument("truncated native contact packet");
        uint64_t value=0; for(int i=0;i<8;++i) value|=uint64_t(bytes[position++])<<(8*i); return value;
    }
    Node integer() { auto bits=word(); Node value; std::memcpy(&value,&bits,8); return value; }
    double number() { auto bits=word(); double value; std::memcpy(&value,&bits,8); return value; }
    size_t count(size_t words=1) {
        const auto n=integer();
        if(n<0 || words==0 || uint64_t(n)>remaining()/8/words)
            throw std::invalid_argument("invalid native contact packet count");
        return size_t(n);
    }
    V3 vector() { V3 out{}; for(auto& x:out) x=number(); return out; }
    Ids ids(size_t n) {
        if(n>remaining()/8) throw std::invalid_argument("invalid native contact identity count");
        Ids out(n); for(auto& x:out) x=integer(); return out;
    }
    Ids counted() { const auto n=count(); return ids(n); }
    void end() const { if(remaining()) throw std::invalid_argument("trailing native contact packet data"); }
};
using NodeMetadata=std::map<Node,ContactNodeRecord>;
inline void write_metadata(ContactPacketWriter& w,const NodeMetadata& metadata) {
    w.integer(Node(metadata.size()));
    for(const auto& [n,m]:metadata) { w.integer(n); w.integer(m.host); w.vector(m.reference); }
}
inline NodeMetadata read_metadata(ContactPacketReader& r) {
    NodeMetadata metadata; const auto count=r.count(5);
    for(size_t i=0;i<count;++i) {
        Node n=r.integer(),host=r.integer(); V3 reference=r.vector();
        if(n<0 || host<0 || !metadata.emplace(n,ContactNodeRecord{host,reference}).second)
            throw std::invalid_argument("invalid contact vertex metadata");
    }
    return metadata;
}
inline void write_faces(ContactPacketWriter& w,const std::vector<ContactFaceRecord>& faces) {
    w.integer(Node(faces.size()));
    for(const auto& f:faces) { w.integer(f.number); w.integer(f.order); w.number(f.activity);
        w.counted(f.vertices); w.counted(f.owner_vertices); w.counted(f.neighbors);
        w.integer(Node(f.feature_support.size())); for(const auto& patch:f.feature_support) w.counted(patch);
        w.integer(f.has_nodal_owner);
        if(f.has_nodal_owner) { w.integer(f.volume_element); for(double x:f.volume_scale) w.number(x); }
    }
}
inline std::vector<ContactFaceRecord> read_faces(ContactPacketReader& r) {
    std::vector<ContactFaceRecord> faces(r.count(6));
    for(auto& f:faces) { f.number=r.integer(); f.order=r.integer(); f.activity=r.number();
        f.vertices=r.counted(); f.owner_vertices=r.counted(); f.neighbors=r.counted();
        f.feature_support.resize(r.count(4));
        for(auto& patch:f.feature_support) {
            patch=r.counted();
            if(patch.size()!=3 && patch.size()!=4) throw std::invalid_argument("invalid physical feature migration patch");
        }
        const auto nodal=r.integer();
        if(nodal!=0 && nodal!=1) throw std::invalid_argument("invalid nodal contact face flag");
        f.has_nodal_owner=bool(nodal);
        if(f.has_nodal_owner) {
            f.volume_element=r.integer();
            for(auto& x:f.volume_scale) x=r.number();
            if(f.volume_element<0 || !(f.volume_scale[0]>0.) || !(f.volume_scale[7]>0.) ||
               !std::all_of(f.volume_scale.begin(),f.volume_scale.end(),[](double x) { return std::isfinite(x); }))
                throw std::invalid_argument("invalid nodal contact face reference scale");
        }
        if(f.number<0 || f.vertices.size()<3 || f.owner_vertices.empty()) throw std::invalid_argument("invalid contact migration face"); }
    return faces;
}
inline Bytes encode_contact_query(const ContactQuery& query) {
    if(query.nodes.size()!=query.points.size() || query.generation<0 ||
       std::any_of(query.known.begin(),query.known.end(),[](Node n) { return n<0; }))
        throw std::invalid_argument("invalid native contact query layout");
    ContactPacketWriter out;
    out.integer(1); out.integer(24+32*Node(query.nodes.size())+8*Node(query.history.size()));
    out.integer(query.generation); out.integer(Node(query.known.size()));
    out.integer(1); out.integer(Node(query.nodes.size())); out.integer(Node(query.history.size()));
    out.ids(query.nodes); for(const auto& point:query.points) out.vector(point);
    out.ids(query.history); out.ids(query.known); return std::move(out.bytes);
}
inline ContactQuery decode_contact_query(const Bytes& bytes) {
    ContactPacketReader in(bytes);
    const auto version=in.integer(),length=in.integer(),generation=in.integer(),known=in.integer();
    if(version!=1 || length<24 || generation<0 || known<0 || uint64_t(length)>in.remaining() ||
       uint64_t(known)!=(in.remaining()-size_t(length))/8 || (in.remaining()-size_t(length))%8)
        throw std::invalid_argument("invalid native topology query header");
    const auto query_version=in.integer(),n=in.integer(),h=in.integer();
    if(query_version!=1 || n<0 || h<0 || uint64_t(n)>uint64_t(length-24)/32 ||
       uint64_t(h)!=(uint64_t(length-24)-32*uint64_t(n))/8 || (length-24)%8)
        throw std::invalid_argument("invalid native forward query header");
    ContactQuery out; out.generation=generation; out.nodes=in.ids(size_t(n)); out.points.resize(size_t(n));
    for(auto& point:out.points) point=in.vector();
    out.history=in.ids(size_t(h)); out.known=in.ids(size_t(known)); in.end();
    if(std::any_of(out.known.begin(),out.known.end(),[](Node n) { return n<0; }))
        throw std::invalid_argument("invalid retained contact face identity");
    return out;
}
// Append into an embedding packet without allocating a second byte buffer.
inline void write_contact_reply(ContactPacketWriter& out,const ContactReply& reply,
                                ContactReplyMode mode=ContactReplyMode::geometry) {
    const bool geometry=mode==ContactReplyMode::geometry;
    if((geometry && reply.geometry.size()!=reply.selected.size()) ||
       (!geometry && !reply.geometry.empty()) || reply.offsets.size()!=reply.queries.size()+1 ||
       reply.offsets.front()!=0 || reply.offsets.back()!=Node(reply.candidates.size()) ||
       !std::is_sorted(reply.offsets.begin(),reply.offsets.end()))
        throw std::invalid_argument("invalid native contact reply layout");
    out.integer(geometry ? 4 : 5); out.integer(reply.peer); out.integer(reply.generation);
    out.counted(reply.selected); out.counted(reply.queries); out.counted(reply.offsets); out.counted(reply.candidates);
    write_faces(out,reply.faces); write_metadata(out,reply.metadata);
    if(geometry) for(const auto& fields:reply.geometry) {
        out.vector(fields.center); out.vector(fields.normal); out.number(fields.edge); out.integer(fields.invalid);
        out.integer(fields.has_features);
        if(fields.has_features) for(const auto& row:fields.features) for(auto value:row) out.number(value);
    }
}
inline Bytes encode_contact_reply(const ContactReply& reply) {
    ContactPacketWriter out; write_contact_reply(out,reply); return std::move(out.bytes);
}
inline ContactReply read_contact_reply(const Bytes& bytes,ContactReplyMode mode) {
    ContactPacketReader in(bytes);
    const bool geometry=mode==ContactReplyMode::geometry;
    if(in.integer()!=(geometry ? 4 : 5)) throw std::invalid_argument("invalid native contact reply version");
    ContactReply out; out.peer=in.integer(); out.generation=in.integer();
    if(out.peer<0 || out.generation<0) throw std::invalid_argument("invalid native contact reply ownership");
    out.selected=in.counted(); out.queries=in.counted(); out.offsets=in.counted(); out.candidates=in.counted();
    if(out.offsets.size()!=out.queries.size()+1 || out.offsets.front()!=0 ||
       out.offsets.back()!=Node(out.candidates.size()) || !std::is_sorted(out.offsets.begin(),out.offsets.end()))
        throw std::invalid_argument("invalid native contact candidate offsets");
    out.faces=read_faces(in); out.metadata=read_metadata(in);
    if(geometry) {
        if(out.selected.size()>in.remaining()/72) throw std::invalid_argument("truncated native contact geometry");
        out.geometry.resize(out.selected.size());
        for(auto& fields:out.geometry) {
            fields.center=in.vector(); fields.normal=in.vector(); fields.edge=in.number(); const auto invalid=in.integer();
            if(invalid!=0 && invalid!=1) throw std::invalid_argument("invalid native contact geometry mask");
            fields.invalid=bool(invalid);
            const auto features=in.integer();
            if(features!=0 && features!=1) throw std::invalid_argument("invalid native contact feature flag");
            fields.has_features=bool(features);
            if(features) for(auto& row:fields.features) for(auto& value:row) value=in.number();
        }
    }
    in.end(); return out;
}
// Generic search consumes geometry; nodal search reconstructs current fields
// on the owner and carries immutable topology only. Each entry
// refuses the other wire format, including otherwise well-formed packets.
inline ContactReply decode_contact_reply(const Bytes& bytes) {
    return read_contact_reply(bytes,ContactReplyMode::geometry);
}

inline std::pair<std::vector<double>,std::vector<double>> contact_prism_bounds(
        const std::vector<ContactFaceFields>& fields,double factor,const V3& qlo,const V3& qhi,double feature_h=0.) {
    std::vector<double> lo(3*fields.size()),hi(lo.size());
    for(int d=0;d<3;++d) if(!std::isfinite(qlo[d]) || !std::isfinite(qhi[d]) || qlo[d]>qhi[d])
        throw std::invalid_argument("invalid distributed contact query extent");
    for(size_t i=0;i<fields.size();++i) {
        const auto& f=fields[i];
        const double radius=contact_spatial::forward_search_radius(f.edge,factor,feature_h);
        if(!std::isfinite(radius) || radius<0) throw std::invalid_argument("invalid distributed contact prism radius");
        V3 a{},b{};
        for(int d=0;d<3;++d) {
            if(!std::isfinite(f.center[d]) || !std::isfinite(f.normal[d]))
                throw std::invalid_argument("non-finite distributed contact search geometry");
            a[d]=(qlo[d]-f.center[d])*f.normal[d]; b[d]=(qhi[d]-f.center[d])*f.normal[d];
        }
        const double tlo=(std::min(a[0],b[0])+std::min(a[1],b[1]))+std::min(a[2],b[2]);
        const double thi=(std::max(a[0],b[0])+std::max(a[1],b[1]))+std::max(a[2],b[2]);
        for(int d=0;d<3;++d) {
            const double u=f.center[d]+f.normal[d]*tlo,v=f.center[d]+f.normal[d]*thi;
            const double scale=std::max(1.,std::max(std::abs(u),std::abs(v))+radius);
            const double pad=(128.*std::numeric_limits<double>::epsilon())*scale;
            lo[3*i+d]=(std::min(u,v)-radius)-pad; hi[3*i+d]=(std::max(u,v)+radius)+pad;
        }
    }
    return {std::move(lo),std::move(hi)};
}

struct RetainedContactTopology {
    Node generation=0;
    std::map<Node,ContactFaceRecord> faces;
    std::map<Node,ContactNodeRecord> metadata;
};
struct NativeSearchResult {
    std::vector<ContactFaceRecord> faces;
    std::map<Node,ContactNodeRecord> metadata;
    std::map<Node,ContactFaceFields> geometry;
    std::map<Node,Ids> candidates;
};
using ContactTopologyCache=std::map<int,std::shared_ptr<const RetainedContactTopology>>;

inline ContactTopologyCache retain_contact_topology(const ContactTopologyCache& retained,const std::set<Node>& used) {
    std::set<Node> nearby=used;
    for(const auto& owner:retained) for(const auto& item:owner.second->faces)
        if(used.count(item.first)) nearby.insert(item.second.neighbors.begin(),item.second.neighbors.end());
    ContactTopologyCache result;
    for(const auto& owner:retained) {
        auto next=std::make_shared<RetainedContactTopology>(); next->generation=owner.second->generation;
        std::set<Node> nodes;
        for(const auto& item:owner.second->faces) if(nearby.count(item.first)) {
            next->faces.emplace(item);
            const auto support=contact_face_nodes(item.second); nodes.insert(support.begin(),support.end());
        }
        if(next->faces.empty()) continue;
        if(next->faces.size()==owner.second->faces.size()) result.emplace(owner);
        else {
            for(auto node:nodes) next->metadata.emplace(node,owner.second->metadata.at(node));
            result.emplace(owner.first,std::move(next));
        }
    }
    return result;
}

class NativeContactSearch {
    std::shared_ptr<ContactCommunication> comm;
    NativePeerExchange peers;
    // the owner faces' number -> row lookup, rebuilt only when the topology it indexes changes
    // (the generation, the face count and the face table's identity), not on every search
    IndexMap cached_face_of; Node cached_generation=-1; size_t cached_faces=0; const void* cached_table=nullptr;
public:
    ContactTopologyCache retained;
    NativeContactSearch(std::shared_ptr<ContactCommunication> c,int window):comm(c),peers(std::move(c),window) {}
    template<class Prepare=std::nullptr_t>
    NativeSearchResult search(const std::vector<ContactFaceRecord>& faces,const std::vector<ContactFaceFields>& geometry,
            const std::map<Node,ContactNodeRecord>& owner_metadata,Node generation,const Ids& query_nodes,
            const std::vector<V3>& query_points,const std::set<Node>& needed,const std::set<Node>& mandatory,
            const V3& qlo,const V3& qhi,double dip_factor,int batch_size,TransportStats& stats,
            bool history_only=false,const NativeSearchResult* support=nullptr,double feature_h=0.,
            Prepare prepare=nullptr) {
        comm->require_main_thread();
        std::unique_ptr<contact_spatial::AABBIndex> index;
        IndexMap& face_of=cached_face_of; std::vector<std::array<double,6>> directory(comm->size);
        Node batches=1;
        Bytes local_directory,gathered;
        ContactTopologyCache next_cache;
        NativeSearchResult result;
        std::map<Node,ContactFaceRecord> selected;
        std::map<Node,int> selected_owners;
        std::set<Node> used,unknown;
        std::map<int,Ids> by_owner;
        // Preparation must be agreed before the directory, not only after the
        // first peer packet. A corrupt local geometry cannot strand the root.
        comm->phase("contact native search preparation",[&] {
            if constexpr(!std::is_same_v<Prepare,std::nullptr_t>) prepare();
            if(!std::isfinite(feature_h) || feature_h<0.) throw std::invalid_argument("invalid contact feature radius");
            if(faces.size()!=geometry.size() || query_nodes.size()!=query_points.size() || batch_size<1 || generation<0)
                throw std::invalid_argument("incompatible native search inputs");
            if(cached_generation!=generation || cached_faces!=faces.size() || cached_table!=static_cast<const void*>(faces.data())) {
                face_of.clear();
                for(size_t i=0;i<faces.size();++i)
                    if(!face_of.emplace(faces[i].number,Node(i)).second) throw std::invalid_argument("duplicate native owner face");
                cached_generation=generation; cached_faces=faces.size(); cached_table=static_cast<const void*>(faces.data());
            }
            if(history_only) {
                if(!query_nodes.empty()) throw std::invalid_argument("history phase contains spatial queries");
            } else {
                auto bounds=contact_prism_bounds(geometry,dip_factor,qlo,qhi,feature_h);
                index=std::make_unique<contact_spatial::AABBIndex>(bounds.first.data(),bounds.second.data(),faces.size());
                std::array<double,6> box{INF,INF,INF,-INF,-INF,-INF};
                for(size_t i=0;i<faces.size();++i) for(int d=0;d<3;++d) {
                    box[d]=std::min(box[d],bounds.first[3*i+d]); box[d+3]=std::max(box[d+3],bounds.second[3*i+d]);
                }
                ContactPacketWriter entry; for(double x:box) entry.number(x);
                entry.integer(Node((query_nodes.size()+size_t(batch_size)-1)/size_t(batch_size)));
                local_directory=std::move(entry.bytes); gathered.resize(local_directory.size()*comm->size);
            }
            next_cache=retained;
            if(support) {
                result=*support;
                for(const auto& face:support->faces) { selected[face.number]=face; used.insert(face.number); }
                for(const auto& owner:next_cache) for(const auto& face:owner.second->faces) if(selected.count(face.first)) {
                    if(!selected_owners.emplace(face.first,owner.first).second)
                        throw std::invalid_argument("contact support contains duplicate face owners");
                }
            }
            for(auto node:query_nodes) result.candidates[node]={};
            unknown=needed;
            for(const auto& owner:next_cache) for(const auto& face:owner.second->faces)
                if(unknown.erase(face.first)) by_owner[owner.first].push_back(face.first);
        });
        if(!history_only) {
            comm->directory(local_directory,gathered); stats.received_bytes+=(comm->size-1)*56;
            ContactPacketReader in(gathered);
            for(int peer=0;peer<comm->size;++peer) {
                for(auto& x:directory[peer]) x=in.number();
                batches=std::max(batches,in.integer());
            }
            stats.fallback_queries+=Node(query_nodes.size());
        }
        auto answer=[&](const ContactQuery& query)->std::optional<ContactReply> {
            struct ReplyClock { TransportStats& s; std::chrono::steady_clock::time_point t0=std::chrono::steady_clock::now();
                                ~ReplyClock() { s.reply_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); } } _clock{stats};
            stats.query_points_peak=std::max(stats.query_points_peak,Node(query.nodes.size()));
            ContactReply reply; reply.peer=comm->rank; reply.generation=generation; reply.queries=query.nodes; reply.offsets={0};
            // sorted scratch vectors in place of per-query sets: the selected rows ascending
            // (the set's order), the peer's known faces searched in the sorted list it sent (built from an
            // ordered map), the support nodes sorted and deduplicated -- the reply has stable ordering
            std::vector<Node> rows;
            contact_spatial::AABBIndex::QueryScratch scratch;
            if(history_only && !query.nodes.empty()) throw std::invalid_argument("history request contains spatial queries");
            for(const auto& point:query.points) {
                for(auto row:index->query(point,scratch)) { rows.push_back(row); reply.candidates.push_back(faces[row].number); }
                reply.offsets.push_back(Node(reply.candidates.size()));
            }
            for(auto number:query.history) { auto row=face_of.find(number); if(row!=face_of.end()) rows.push_back(row->second); }
            std::sort(rows.begin(),rows.end()); rows.erase(std::unique(rows.begin(),rows.end()),rows.end());
            if(rows.empty()) return std::nullopt;
            const Ids* known=&query.known; Ids known_sorted;
            if(!std::is_sorted(query.known.begin(),query.known.end())) { known_sorted=query.known; std::sort(known_sorted.begin(),known_sorted.end()); known=&known_sorted; }
            std::vector<Node> nodes;
            for(auto row:rows) {
                const auto& face=faces[row]; reply.selected.push_back(face.number); reply.geometry.push_back(geometry[row]);
                if(query.generation!=generation || !std::binary_search(known->begin(),known->end(),face.number)) {
                    reply.faces.push_back(face);
                    const auto support=contact_face_nodes(face); nodes.insert(nodes.end(),support.begin(),support.end());
                }
            }
            std::sort(nodes.begin(),nodes.end()); nodes.erase(std::unique(nodes.begin(),nodes.end()),nodes.end());
            for(auto node:nodes) reply.metadata.emplace(node,owner_metadata.at(node));
            return reply;
        };
        auto accept=[&](const ContactReply& reply) {
            if(reply.peer<=0 || reply.peer>=comm->size || reply.selected.size()!=reply.geometry.size())
                throw std::invalid_argument("invalid native face-owner reply");
            auto at=next_cache.find(int(reply.peer));
            std::shared_ptr<const RetainedContactTopology> cache=at==next_cache.end() ? nullptr : at->second;
            if(!cache || cache->generation!=reply.generation || !reply.faces.empty()) {
                auto update=std::make_shared<RetainedContactTopology>();
                if(cache && cache->generation==reply.generation) *update=*cache;
                update->generation=reply.generation;
                for(const auto& face:reply.faces) update->faces[face.number]=face;
                for(const auto& node:reply.metadata) update->metadata[node.first]=node.second;
                cache=next_cache[int(reply.peer)]=std::move(update);
            }
            for(size_t i=0;i<reply.queries.size();++i) {
                auto& pool=result.candidates.at(reply.queries[i]);
                pool.insert(pool.end(),reply.candidates.begin()+reply.offsets[i],reply.candidates.begin()+reply.offsets[i+1]);
            }
            for(size_t i=0;i<reply.selected.size();++i) {
                auto number=reply.selected[i]; const auto& face=cache->faces.at(number);
                auto found=selected.find(number);
                // Multiple rows from one owner are ordinary batch repetition;
                // physical face ownership must remain unambiguous.
                auto owner=selected_owners.emplace(number,int(reply.peer));
                if(!owner.second && owner.first->second!=reply.peer)
                    throw std::invalid_argument("contact reply contains duplicate face owners");
                if(found==selected.end()) selected.emplace(number,face);
                used.insert(number); result.geometry[number]=reply.geometry[i];
                for(auto node:contact_face_nodes(face)) result.metadata[node]=cache->metadata.at(node);
            }
        };
        for(Node batch=0;batch<batches;++batch) {
            auto request=[&](int peer)->std::optional<ContactQuery> {
                if(peer==0) return std::nullopt;
                ContactQuery query;
                const size_t begin=std::min(query_nodes.size(),size_t(batch)*size_t(batch_size));
                const size_t end=std::min(query_nodes.size(),begin+size_t(batch_size));
                for(size_t i=begin;i<end;++i) {
                    bool keep=true;
                    for(int d=0;d<3;++d) keep&=query_points[i][d]>=directory[peer][d] && query_points[i][d]<=directory[peer][d+3];
                    if(keep) { query.nodes.push_back(query_nodes[i]); query.points.push_back(query_points[i]); }
                }
                if(batch==0) {
                    query.history.assign(unknown.begin(),unknown.end());
                    const auto& known=by_owner[peer]; query.history.insert(query.history.end(),known.begin(),known.end());
                }
                if(query.nodes.empty() && query.history.empty()) return std::nullopt;
                auto cache=next_cache.find(peer);
                if(cache!=next_cache.end()) {
                    query.generation=cache->second->generation;
                    for(const auto& face:cache->second->faces) query.known.push_back(face.first);
                }
                return query;
            };
            auto finish=[&] {
                if(batch!=batches-1) return;
                for(auto number:mandatory) if(!selected.count(number))
                    throw std::invalid_argument("contact history face has no owner: "+std::to_string(number));
                result.faces.clear(); result.faces.reserve(selected.size());
                for(const auto& face:selected) result.faces.push_back(face.second);
                std::stable_sort(result.faces.begin(),result.faces.end(),[](const auto& a,const auto& b) {
                    return (a.order<0 ? a.number : a.order)<(b.order<0 ? b.number : b.order);
                });
                next_cache=retain_contact_topology(next_cache,used);
            };
            peers.roundtrip<ContactQuery,ContactReply>(request,answer,accept,encode_contact_query,decode_contact_query,
                                                       encode_contact_reply,decode_contact_reply,finish,stats);
        }
        retained=std::move(next_cache); return result;
    }
};
} // namespace ck
