// Owner-authoritative nodal material side and excluded-boundary evidence.
#pragma once
#include <cstdint>
#include "search_protocol.hpp"
#include "membership.hpp"
#include "operator.hpp"

namespace ck {
struct NodalDomainTopology {
    // One identity names this object's immutable tables throughout its lifetime.
    NodalDomainTopology()=default;
    NodalDomainTopology(const NodalDomainTopology&)=delete;
    NodalDomainTopology& operator=(const NodalDomainTopology&)=delete;
    MembershipCells cells;                 // ALL owned master-body cells, including interior and invalid cells
    Ids cell_ids,element_rows;
    std::vector<unsigned char> live;        // binary material generation; raw activity is supplied at each endpoint
    std::vector<ContactFaceRecord> faces;   // current physical boundary, including noncontact faces
    std::vector<unsigned char> selected;
    Ids face_cells;
    Ids face_offsets{0},vertices,owner_offsets{0},owner_vertices,face_elements,first_face;
    std::vector<double> reference;
    Ids cell_boundary_owner;
    std::shared_ptr<const FeatureTopology> physical;
    std::shared_ptr<const IndexMap> face_of;
    size_t mesh_nodes=0;
    const uint64_t identity=next_certificate_identity();

    void prepare(const IndexMap& local_of,size_t nodes) {
        const size_t nc=cell_ids.size(),nf=faces.size();
        if(cells.nvert.size()!=nc || cells.refs.size()!=nc || cells.vertices.size()!=8*nc ||
           element_rows.size()!=nc || live.size()!=nc || selected.size()!=nf || face_cells.size()!=nf)
            throw std::invalid_argument("inconsistent nodal physical-domain tables");
        if(!std::is_sorted(cell_ids.begin(),cell_ids.end()) ||
           std::adjacent_find(cell_ids.begin(),cell_ids.end())!=cell_ids.end())
            throw std::invalid_argument("nodal owned cells require canonical unique identities");
        std::set<Node> element_indices;
        for(size_t e=0;e<nc;++e) {
            const int width=cells.nvert[e];
            if(cell_ids[e]<0 || element_rows[e]<0 || !element_indices.insert(element_rows[e]).second || live[e]>1 ||
               (width!=4 && width!=6 && width!=8) || !std::isfinite(cells.refs[e]) || cells.refs[e]==0.)
                throw std::invalid_argument("invalid nodal owned material cell");
            for(int j=0;j<width;++j) if(cells.vertices[8*e+j]<0 || size_t(cells.vertices[8*e+j])>=nodes)
                throw std::invalid_argument("nodal material cell has no local geometric support");
        }
        mesh_nodes=nodes;
        face_offsets.assign(1,0); vertices.clear(); owner_offsets.assign(1,0); owner_vertices.clear();
        face_elements.clear(); first_face.clear(); reference.clear();
        auto lookup=std::make_shared<IndexMap>();
        cell_boundary_owner.assign(nc,-1);
        std::vector<FeatureLoop> loops;
        for(size_t f=0;f<nf;++f) {
            const auto& face=faces[f]; const Node e=face_cells[f];
            if(face.number<0 || e<0 || size_t(e)>=nc || !live[e] || selected[f]>1 ||
               !lookup->emplace(face.number,Node(f)).second || (face.vertices.size()!=3 && face.vertices.size()!=4))
                throw std::invalid_argument("invalid nodal physical boundary owner");
            FeatureLoop loop;
            for(Node global:face.vertices) {
                const Node local=local_of.at(global);
                bool belongs=false;
                for(int j=0;j<cells.nvert[size_t(e)];++j) belongs|=cells.vertices[8*size_t(e)+size_t(j)]==local;
                if(local<0 || size_t(local)>=nodes || !belongs)
                    throw std::invalid_argument("nodal physical face is outside its owner cell");
                vertices.push_back(local); loop.push_back(local);
            }
            face_offsets.push_back(Node(vertices.size())); loops.push_back(std::move(loop));
            const auto width=cells.nvert[e];
            for(int j=0;j<width;++j) owner_vertices.push_back(cells.vertices[8*size_t(e)+j]);
            owner_offsets.push_back(Node(owner_vertices.size()));
            Node boundary=cell_boundary_owner[e];
            if(boundary<0) {
                boundary=Node(first_face.size()); cell_boundary_owner[e]=boundary;
                first_face.push_back(Node(f)); reference.push_back(cells.refs[e]);
            }
            face_elements.push_back(boundary);
        }
        physical=std::make_shared<const FeatureTopology>(std::move(loops));
        face_of=std::move(lookup);
    }
};

// Mutable scratch is private to one controller/endpoint. Immutable numbering
// survives evaluations; the certificate memo also follows controller updates.
// A fork/rebuild starts fresh. No physical state is stored here.
class NodalDomainFields {
    const NodalDomainTopology* topology=nullptr;
    const double* xyz=nullptr;
    size_t nodes=0;
    ForwardOwnerInput input{};
    ForwardCertificateInput certificate{};
    ForwardOwnerOutput output{};
    std::vector<double> activity;
    std::vector<int> interior_valid;
    Ids indexed_cells;
    std::vector<double> membership_lower,membership_upper;
    std::optional<contact_spatial::AABBIndex> index;
    // Material-domain replies run on the controller's serial owner path.
    // Retain only allocations between queries; query() clears their contents.
    contact_spatial::AABBIndex::QueryScratch membership_scratch;
    std::vector<MV3> membership_corners;
    bool nonfinite_live=false;
    std::array<double,6> material_box{INF,INF,INF,-INF,-INF,-INF};
    FeatureEvidence shadow;
    std::array<double,6> bounds{-INF,-INF,-INF,INF,INF,INF};
public:
    OperatorWorkspace workspace;
    LazyCertificate certifier;
    std::vector<double> flags;              // -1 lane, 0 floor, 1 validity, 2 noncontact

    void prepare(const NodalDomainTopology& source,const double* coordinates,size_t count,
                 const double* current_activity,size_t activity_count,double active_min,double quad_epsilon,int threads) {
        topology=&source; xyz=coordinates; nodes=count;
        if(count!=source.mesh_nodes || (count && !coordinates) || !std::isfinite(active_min) || active_min<0. ||
           !std::isfinite(quad_epsilon) || quad_epsilon<0. || threads<1)
            throw std::invalid_argument("invalid nodal physical-domain endpoint layout or policy");
        const size_t nc=source.cell_ids.size(),nf=source.faces.size();
        interior_valid.assign(nc,-1);
        membership_lower.clear(); membership_upper.clear(); index.reset();
        indexed_cells.clear(); nonfinite_live=false;
        material_box={INF,INF,INF,-INF,-INF,-INF};
        for(size_t e=0;e<nc;++e) {
            if(current_activity && size_t(source.element_rows[e])>=activity_count)
                throw std::invalid_argument("nodal material activity has no owned element row");
            const double a=current_activity ? current_activity[source.element_rows[e]] : 1.;
            if(!std::isfinite(a) || a<0. || bool(a>0.)!=bool(source.live[e]))
                throw std::invalid_argument("nodal physical domain crossed a material generation without rebuild");
            if(!source.live[e]) continue;
            V3 lower{INF,INF,INF},upper{-INF,-INF,-INF};
            bool finite=true;
            for(int j=0;j<source.cells.nvert[e];++j) {
                const Node v=source.cells.vertices[8*e+j];
                for(int d=0;d<3;++d) {
                    const double q=coordinates[3*size_t(v)+d];
                    finite=finite && std::isfinite(q);
                    lower[d]=std::min(lower[d],q); upper[d]=std::max(upper[d],q);
                }
            }
            // The serial membership reference treats a nonfinite live cell as
            // invalid and a candidate for EVERY point. Keep it outside the
            // finite AABB index and retain its global uncertainty explicitly.
            if(!finite) { nonfinite_live=true; interior_valid[e]=0; continue; }
            for(int d=0;d<3;++d) { material_box[d]=std::min(material_box[d],lower[d]); material_box[d+3]=std::max(material_box[d+3],upper[d]); }
            indexed_cells.push_back(Node(e));
            membership_lower.insert(membership_lower.end(),lower.begin(),lower.end());
            membership_upper.insert(membership_upper.end(),upper.begin(),upper.end());
        }
        // Preserve the index constructor's bounds admission at preparation.
        // Ordinary forward endpoints need the directory, not the member tree.
        for(size_t i=0;i<membership_lower.size();++i)
            if(!std::isfinite(membership_lower[i]) || !std::isfinite(membership_upper[i]) ||
               membership_lower[i]>membership_upper[i])
                throw std::invalid_argument("invalid contact AABB table");
        activity.resize(nf);
        for(size_t f=0;f<nf;++f) activity[f]=current_activity ? current_activity[source.element_rows[source.face_cells[f]]] : 1.;
        output=workspace.owner_fields(nf);
        input={coordinates,nullptr,activity.data(),bounds.data(),source.face_offsets.data(),source.vertices.data(),
               source.owner_offsets.data(),source.owner_vertices.data(),count,nf,source.vertices.size(),source.owner_vertices.size(),
               0,false,true,active_min,2.,0.,true};
        certificate={source.face_elements.data(),source.first_face.data(),source.reference.data(),source.reference.size(),
                     quad_epsilon,source.identity};
        certifier.prepare(input,certificate,output,threads,&workspace.certificates);
        flags.assign(nf,-1.);
        shadow={}; shadow.topology=source.physical.get(); shadow.coordinates=coordinates; shadow.nv=count;
        for(size_t f=0;f<nf;++f) {
            const int reason=!source.selected[f] ? 2 : activity[f]<active_min ? 0 : certifier.face_invalid(f) ? 1 : -1;
            flags[f]=double(reason);
            if(reason>=0) shadow.shadow.emplace_back(f,reason);
        }
        shadow.prepare_shadow_geometry();
    }
    double activity_of(Node face) const { return activity.at(size_t(topology->face_of->at(face))); }
    std::array<double,7> directory() const {
        return {material_box[0],material_box[1],material_box[2],material_box[3],material_box[4],material_box[5],double(nonfinite_live)};
    }
    bool excluded(Node face) const { return flags.at(size_t(topology->face_of->at(face)))!=-1.; }
    bool has_excluded() const { return !shadow.shadow.empty(); }   // some face of this endpoint carries a flag other than -1
    void geometry(Node face,ContactFaceFields& fields) const {
        const auto f=size_t(topology->face_of->at(face));
        std::copy_n(output.centers+3*f,3,fields.center.data());
        std::copy_n(output.normals+3*f,3,fields.normal.data()); fields.edge=output.edges[f]; fields.invalid=flags[f]!=-1.;
    }
    int classify(const V3& point) {
        if(!finite3(point)) return MEMBERSHIP_INDETERMINATE;
        // This tree and its canonical cell order belong only to this endpoint.
        // The query answer phase already agrees failures on every participant.
        if(!index) index.emplace(membership_lower.data(),membership_upper.data(),std::int64_t(indexed_cells.size()));
        int answer=nonfinite_live ? MEMBERSHIP_INDETERMINATE : MEMBERSHIP_OUTSIDE;
        auto& corners=membership_corners;
        for(std::int64_t row:index->query(point,membership_scratch)) {
            const auto e=size_t(indexed_cells[size_t(row)]);
            corners.resize(size_t(topology->cells.nvert[e]));
            for(size_t j=0;j<corners.size();++j) {
                const auto v=topology->cells.vertices[8*e+j];
                corners[j]={xyz[3*size_t(v)],xyz[3*size_t(v)+1],xyz[3*size_t(v)+2]};
            }
            const Node boundary=topology->cell_boundary_owner[e];
            if(boundary>=0) interior_valid[e]=certifier.cell_bad(size_t(boundary)) ? 0 : 1;
            else if(interior_valid[e]<0) interior_valid[e]=membership_cell_valid(corners,topology->cells.refs[e]) ? 1 : 0;
            // A finite invalid cell can exclude its image; it can never
            // certify INSIDE. An unresolved image still vetoes OUTSIDE.
            const int code=membership_classify_cell(point.data(),corners,interior_valid[e]!=0).code;
            if(code==MEMBERSHIP_INSIDE) return code;
            if(code==MEMBERSHIP_INDETERMINATE) answer=code;
        }
        return answer;
    }
    std::optional<FeatureEvidence::RimHit> rim(const V3& point,double distance2,CpStats& stats,Node* global_face=nullptr) const {
        size_t physical_face=std::numeric_limits<size_t>::max();
        const auto answer=shadow.rim_test(point,distance2,stats,&physical_face);
        if(global_face) *global_face=answer ? topology->faces.at(physical_face).number : -1;
        return answer;
    }
};

struct NodalDomainQuery { Node node=0; V3 point{}; double distance2=0.; bool lane=false,membership=false; };
struct NodalDomainAnswer {
    Node node=0; int side=MEMBERSHIP_OUTSIDE;
    std::optional<FeatureEvidence::RimHit> rim;
    Node rim_face=-1;
};
struct NodalDomainReply { Node peer=-1; std::vector<NodalDomainAnswer> rows; };
inline Bytes encode_nodal_domain_query(const std::vector<NodalDomainQuery>& rows) {
    ContactPacketWriter out; out.integer(1); out.integer(Node(rows.size()));
    for(const auto& q:rows) { out.integer(q.node); out.vector(q.point); out.number(q.distance2); out.integer(q.lane); out.integer(q.membership); }
    return std::move(out.bytes);
}
inline std::vector<NodalDomainQuery> decode_nodal_domain_query(const Bytes& bytes) {
    ContactPacketReader in(bytes); if(in.integer()!=1) throw std::invalid_argument("invalid nodal domain query version");
    std::vector<NodalDomainQuery> rows(in.count(7));
    for(auto& q:rows) {
        q.node=in.integer(); q.point=in.vector(); q.distance2=in.number(); const Node lane=in.integer(),membership=in.integer();
        if(q.node<0 || !finite3(q.point) || !std::isfinite(q.distance2) || q.distance2<0. ||
           (lane!=0 && lane!=1) || (membership!=0 && membership!=1)) throw std::invalid_argument("invalid nodal domain query");
        q.lane=bool(lane); q.membership=bool(membership);
    }
    in.end(); return rows;
}
inline Bytes encode_nodal_domain_answer(const NodalDomainReply& reply) {
    ContactPacketWriter out; out.integer(2); out.integer(reply.peer); out.integer(Node(reply.rows.size()));
    for(const auto& row:reply.rows) {
        out.integer(row.node); out.integer(row.side); out.integer(bool(row.rim));
        if(row.rim) { out.number(row.rim->first); out.integer(row.rim->second); out.integer(row.rim_face); }
    }
    return std::move(out.bytes);
}
inline NodalDomainReply decode_nodal_domain_answer(const Bytes& bytes) {
    ContactPacketReader in(bytes); if(in.integer()!=2) throw std::invalid_argument("invalid nodal domain answer version");
    NodalDomainReply reply; reply.peer=in.integer(); reply.rows.resize(in.count(3));
    for(auto& row:reply.rows) {
        row.node=in.integer(); const Node side=in.integer(),rim=in.integer();
        if(row.node<0 || (side!=MEMBERSHIP_INSIDE && side!=MEMBERSHIP_OUTSIDE && side!=MEMBERSHIP_INDETERMINATE) ||
           (rim!=0 && rim!=1)) throw std::invalid_argument("invalid nodal domain answer");
        row.side=int(side);
        if(rim) {
            FeatureEvidence::RimHit hit; hit.first=in.number(); const Node reason=in.integer();
            if(!std::isfinite(hit.first) || hit.first<0. || reason<0 || reason>2)
                throw std::invalid_argument("invalid nodal excluded-boundary evidence");
            hit.second=int(reason);
            row.rim_face=in.integer();
            if(row.rim_face<0) throw std::invalid_argument("invalid nodal excluded face identity");
            row.rim=hit;
        }
    }
    in.end(); return reply;
}
// Called inside a phase: a refused query stops every rank at that phase's agreement.
inline void validate_nodal_domain_queries(const std::vector<NodalDomainQuery>& queries,int batch) {
    if(batch<1) throw std::invalid_argument("invalid nodal material query batch");
    std::set<Node> seen;
    for(const auto& q:queries) if(q.node<0 || !seen.insert(q.node).second || !finite3(q.point) ||
          !std::isfinite(q.distance2) || q.distance2<0.) throw std::invalid_argument("invalid nodal material endpoint query");
}
// What query_nodal_domain returns when no rank holds an excluded face and no query asks membership: an owner
// answers side OUTSIDE without membership and no rim without an excluded face, so the round has nothing to carry.
inline std::map<Node,NodalDomainAnswer> default_nodal_domain_answers(const std::vector<NodalDomainQuery>& queries) {
    std::map<Node,NodalDomainAnswer> result;
    for(const auto& q:queries) result.emplace(q.node,NodalDomainAnswer{q.node,MEMBERSHIP_OUTSIDE,std::nullopt,-1});
    return result;
}
inline std::map<Node,NodalDomainAnswer> query_nodal_domain(ContactCommunication& comm,NativePeerExchange& peers,
        NodalDomainFields& fields,const std::vector<NodalDomainQuery>& queries,int batch,TransportStats& transport,CpStats& stats) {
    std::vector<double> rounds(1); Bytes local_directory,gathered;
    comm.phase("nodal material query preparation",[&] {
        validate_nodal_domain_queries(queries,batch);
        rounds[0]=double((queries.size()+size_t(batch)-1)/size_t(batch));
        ContactPacketWriter out; for(double x:fields.directory()) out.number(x);
        local_directory=std::move(out.bytes); gathered.resize(local_directory.size()*size_t(comm.size));
    },&rounds);
    comm.directory(local_directory,gathered);
    transport.received_bytes+=Node(comm.size-1)*56;
    std::vector<std::array<double,7>> directory(size_t(comm.size));
    comm.phase("nodal material owner directory",[&] {
        ContactPacketReader in(gathered); for(auto& box:directory) for(auto& x:box) x=in.number(); in.end();
    });
    std::map<Node,NodalDomainAnswer> result;
    const auto answer=[&](const std::vector<NodalDomainQuery>& rows)->std::optional<NodalDomainReply> {
        NodalDomainReply reply; reply.peer=comm.rank; auto& out=reply.rows; out.reserve(rows.size());
        for(const auto& q:rows) {
            NodalDomainAnswer row; row.node=q.node;
            row.side=q.membership ? fields.classify(q.point) : MEMBERSHIP_OUTSIDE;
            if(q.lane) row.rim=fields.rim(q.point,q.distance2,stats,&row.rim_face);
            out.push_back(std::move(row));
        }
        return reply;
    };
    for(size_t b=0;b<std::max<size_t>(1,size_t(rounds[0]));++b) {
        const auto begin=std::min(b*size_t(batch),queries.size()),end=std::min(begin+size_t(batch),queries.size());
        const std::vector<NodalDomainQuery> rows(queries.begin()+begin,queries.begin()+end);
        for(const auto& q:rows) result.emplace(q.node,NodalDomainAnswer{q.node,MEMBERSHIP_OUTSIDE,std::nullopt,-1});
        std::map<int,std::vector<NodalDomainQuery>> pending;
        peers.roundtrip<std::vector<NodalDomainQuery>,NodalDomainReply>(
            [&](int peer)->std::optional<std::vector<NodalDomainQuery>> {
                if(peer==0 || rows.empty()) return std::nullopt;
                const auto& box=directory.at(size_t(peer));
                std::vector<NodalDomainQuery> routed;
                for(const auto& q:rows) {
                    bool contains=true; double gap2=0.;
                    for(int d=0;d<3;++d) {
                        contains=contains && !(q.point[d]<box[d]) && !(q.point[d]>box[d+3]);
                        double gap=box[d]-q.point[d]; if(q.point[d]-box[d+3]>gap) gap=q.point[d]-box[d+3];
                        if(0.>gap) gap=0.;
                        gap2+=gap*gap;
                    }
                    // Every owned physical face lies in the live-cell union box. This uses the shadow's SAME
                    // floating nonnegative box-gap arithmetic and its 4*d2 cap: a removed peer cannot trigger it.
                    if(box[6]!=0. || (q.membership && contains) || (q.lane && !(gap2>4.*q.distance2))) routed.push_back(q);
                }
                if(routed.empty()) return std::nullopt;
                pending.emplace(peer,routed); return routed;
            },answer,[&](const NodalDomainReply& reply) {
                const auto found=pending.find(int(reply.peer));
                if(reply.peer<=0 || reply.peer>=comm.size || found==pending.end() || reply.rows.size()!=found->second.size())
                    throw std::invalid_argument("nodal material answer lost physical-owner query custody");
                const auto& expected=found->second; const auto& replies=reply.rows;
                for(size_t i=0;i<expected.size();++i) {
                    if(replies[i].node!=expected[i].node) throw std::invalid_argument("nodal material answer reordered query custody");
                    auto& target=result.at(replies[i].node); const auto& next=replies[i];
                    if(next.side==MEMBERSHIP_INSIDE || (next.side==MEMBERSHIP_INDETERMINATE && target.side!=MEMBERSHIP_INSIDE)) target.side=next.side;
                    if(next.rim) {
                        if(!target.rim || std::tie(next.rim->first,next.rim_face)<std::tie(target.rim->first,target.rim_face)) {
                            target.rim=next.rim; target.rim_face=next.rim_face;
                        }
                    }
                }
                pending.erase(found);
            },encode_nodal_domain_query,decode_nodal_domain_query,encode_nodal_domain_answer,decode_nodal_domain_answer,
            [&] { if(!pending.empty()) throw std::invalid_argument("nodal material physical owner did not answer"); },transport,"nodal material evidence");
    }
    return result;
}
} // namespace ck
