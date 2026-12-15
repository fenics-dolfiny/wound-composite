// Forward search orchestration and packed winners. No Python callbacks.
#pragma once
#include <cstdint>
#include "execution.hpp"
#include "search.hpp"
#include "features.hpp"
#include "spatial.hpp"
#include <stdexcept>
#include <exception>
#include <memory>

namespace ck {
struct ForwardSelection {
    std::vector<Node> nodes;
    std::vector<ContactCandidate> candidates;
    std::unordered_map<Node,size_t> index;
    // erosion, reset, far, exact, batched, ambiguous, violation, fallback
    std::array<Node,8> counts{};
    // outside the envelope without history (skipped), kept only by history, searched below the reference z cutoff
    std::array<Node,3> query{};
    std::vector<Node> fallback_nodes() const {
        std::vector<Node> out;
        for(auto n:nodes) {
            auto it=index.find(n);
            if(it==index.end() || candidates[it->second].face<0) out.push_back(n);
        }
        return out;
    }
    void set(ContactCandidate c) {
        auto it=index.find(c.node);
        if(it==index.end()) { index[c.node]=candidates.size(); candidates.push_back(std::move(c)); }
        else candidates[it->second]=std::move(c);
    }
    ForwardSelection remap(const std::unordered_map<Node,Node>& nodes_map,
                           const std::unordered_map<Node,Node>& faces_map) const {
        ForwardSelection out; out.counts=counts; out.query=query;
        for(auto n:nodes) out.nodes.push_back(nodes_map.at(n));
        for(auto c:candidates) {
            c.node=nodes_map.at(c.node);
            if(c.face>=0) {
                c.face=faces_map.at(c.face);
                for(auto& v:c.vertices) v=double(nodes_map.at(Node(v)));
            }
            out.set(std::move(c));
        }
        return out;
    }
};

struct ForwardSearchInput {
    const double *coordinates,*centers,*normals,*edges,*activity,*xieta;
    const Node *face_offsets,*vertices,*ring_offsets,*ring_faces,*slaves,*tracker;
    const Node *pool_offsets,*pool_faces;
    const bool* eroded;
    size_t nv,nf,ns,na,nt,nxi;
    double old_zmin,active_min,hysteresis,dip_factor;   // old_zmin: the reference world-z cutoff, counted only
    bool sparse=false;
    LazyCertificate* certifier=nullptr;   // certificates on demand; eroded is the complete mask otherwise (last: aggregate initializers)
    double feature_h=0.;   // physical horizon, with or without feature evidence
    const FeatureEvidence* features=nullptr;
    // the query decision: the envelope (lo, hi; inclusive) and the per-node
    // history mask, both inputs (imppy/contact/nts.py forward_envelope / forward_history_mask; distributed: the reduced
    // envelope and the held flags over the view's nodes)
    std::array<double,6> envelope{-INF,-INF,-INF,INF,INF,INF};
    const unsigned char* history=nullptr;
    size_t nh=0;
    bool masked(Node face) const { return certifier ? certifier->masked(face) : eroded[face]; }
    bool witness=false;   // the record's forward witness: the selection's evidence on the candidates
    std::vector<std::int64_t> capture;   // (capture) the captured node ids (sorted): every query of theirs keeps its row
    // (nodal penalty reference, contact.kn_mode 'nodal') the gap is the certified NEAREST boundary distance: the tracker's
    // ring is no selector, every queried node takes the fallback's exact minimum (hysteresis 0) over the faces whose
    // current box, inflated by the certification radius R0 = sqrt(2) h, holds it (nodal_index; nts.py screens every
    // face instead -- both sets hold every face that can beat a winner certified within R0, nodal_certified)
    bool nodal=false;
    const contact_spatial::AABBIndex* nodal_index=nullptr;
};
struct ForwardQueryResult {
    bool searchable=false;
    std::optional<ContactCandidate> candidate;
    std::array<Node,8> counts{};
    std::array<Node,3> query{};       // see ForwardSelection::query
    CpStats stats;
    std::exception_ptr failure;
};

// Only independent queries execute on worker threads. Scratch is bounded by
// a chunk plus one support list per thread. Publish in query order, including
// the first exception and its preceding evidence; never throw out of OpenMP.
template<class Compute,class Publish>
inline void forward_query_batches(size_t queries,int threads,CpStats& stats,Compute compute,Publish publish) {
    if(threads<1) throw std::invalid_argument("forward query threads must be positive");
    for(size_t begin=0;begin<queries;begin+=256) {
        const size_t count=std::min<size_t>(256,queries-begin);
        std::vector<ForwardQueryResult> results(count);
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && count>=32)
        for(size_t i=0;i<count;++i) {
            try { compute(begin+i,results[i]); }
            catch(...) { results[i].failure=std::current_exception(); }
        }
        for(size_t i=0;i<count;++i) {
            merge_cp_statistics(stats,results[i].stats);
            if(results[i].failure) std::rethrow_exception(results[i].failure);
            publish(begin+i,results[i]);
        }
    }
}

// Work storage is bounded by one node's candidate support, not all node/face
// pairs. Numerical helpers and canonical candidate ordering are unchanged.
class ForwardQueryCandidates {
    const ForwardSearchInput& in;
    Node node,previous;
    bool tracked,has_xi;
    V3 x;
    V2 xi;
    const std::vector<Node>& faces;
    std::vector<double> points,normals,edges;
    std::vector<std::int64_t> offsets{0},node_offsets,ids;
    std::unique_ptr<bool[]> enabled;
public:
    ForwardQueryCandidates(const ForwardSearchInput& input,Node query,
            const std::vector<Node>& support,bool is_tracked)
        :in(input),node(query),tracked(is_tracked),faces(support) {
        const auto row=[](const double* a,Node n) { return V3{a[3*n],a[3*n+1],a[3*n+2]}; };
        x=row(in.coordinates,node);
        previous=tracked && size_t(node)<in.nt ? in.tracker[node] : -1;
        has_xi=tracked && size_t(node)<in.nxi;
        xi=has_xi ? V2{in.xieta[2*node],in.xieta[2*node+1]} : V2{};
        node_offsets={0,std::int64_t(faces.size())}; ids.assign(faces.begin(),faces.end());
        // Pack original geometry once. The selector orders conservative
        // box bounds and evaluates only survivors; no Newton prepass is needed.
        const size_t nf=faces.size();
        size_t entries=0;
        for(auto face:faces) entries+=size_t(in.face_offsets[face+1]-in.face_offsets[face]);
        points.reserve(3*entries); normals.reserve(3*nf); edges.reserve(nf); offsets.reserve(nf+1);
        for(auto face:faces) {
            for(auto v=in.face_offsets[face];v<in.face_offsets[face+1];++v) {
                const auto point=row(in.coordinates,in.vertices[v]);
                points.insert(points.end(),point.begin(),point.end());
            }
            offsets.push_back(std::int64_t(points.size()/3));
            const auto normal=row(in.normals,face);
            normals.insert(normals.end(),normal.begin(),normal.end());
            edges.push_back(in.edges[face]);
        }
    }

    void reject(Node face) {
        if(!enabled) {
            enabled=std::make_unique<bool[]>(faces.size());
            std::fill_n(enabled.get(),faces.size(),true);
        }
        for(size_t c=0;c<faces.size();++c) if(faces[c]==face) enabled[c]=false;
    }
    ContactCandidate select(ForwardSelection& out,CpStats& stats) const {
        std::int64_t position=-1,weight_offsets[2]{},counts[5]{};
        double d2=INF,gap=0.,dip=0.; V3 normal{}; V2 result_xi{};
        bool has_result=false,has_result_xi=false;
        std::vector<double> weights;
        const std::int64_t hint=previous;
        HybridCandidates candidates{points.data(),normals.data(),nullptr,nullptr,
            tracked ? edges.data() : nullptr,offsets.data(),node_offsets.data(),ids.data(),enabled.get(),
            nullptr};
        HybridQueries queries{x.data(),xi.data(),&hint,&has_xi,1};
        HybridOutput output{&position,weight_offsets,counts,&d2,normal.data(),&gap,&dip,
            result_xi.data(),&has_result_xi,&has_result};
        std::int64_t evidence[2]{0,0};
        if(in.witness) output.evidence=evidence;          // the hysteresis / far-skip evidence levels
        select_hybrid(candidates,queries,tracked,tracked ? in.hysteresis : 0.,output,weights,stats);
        out.counts[2]+=counts[3]; out.counts[3]+=counts[0]; out.counts[4]+=counts[1];
        out.counts[5]+=counts[2]; out.counts[6]+=counts[4];
        ContactCandidate result; result.node=node; result.d2=INF;
        if(position>=0 && has_result) {
            result.face=faces[position]; result.d2=d2; result.gap=gap; result.dip=dip;
            result.normal=normal; result.weights=std::move(weights);
            for(auto v=in.face_offsets[result.face];v<in.face_offsets[result.face+1];++v)
                result.vertices.push_back(double(in.vertices[v]));
            if(has_result_xi) result.xieta=result_xi;
            if(tracked && d2>pyfloat::sq(4.*in.edges[result.face]+1e-12)) {
                result=ContactCandidate{}; result.node=node; result.d2=INF;
                result.reset=true; ++out.counts[1];
                result.fw_far_fail=1; result.fw_elig_fail=-1;     // eligibility is never called after a far reset
            }
        }
        result.fw_hyst=evidence[0]; result.fw_far=evidence[1];
        return result;
    }
};

inline ContactCandidate forward_select_node(const ForwardSearchInput& in,Node node,
        const std::vector<Node>& faces,bool tracked,ForwardSelection& out,CpStats& stats,bool complete=false) {
    if(complete) {
        ContactCandidate winner; winner.node=node; winner.d2=INF;
        const V3 x{in.coordinates[3*node],in.coordinates[3*node+1],in.coordinates[3*node+2]};
        FeatureProjections projections;
        std::optional<FeatureGeometryFailure> unresolved;
        double unresolved_lower=INF;
        for(const auto face:faces) {
            std::vector<double> vertices; std::vector<V3> points;
            for(auto k=in.face_offsets[face];k<in.face_offsets[face+1];++k) {
                const auto v=in.vertices[k]; vertices.push_back(double(v));
                points.push_back({in.coordinates[3*v],in.coordinates[3*v+1],in.coordinates[3*v+2]});
            }
            const V3 normal{in.normals[3*face],in.normals[3*face+1],in.normals[3*face+2]};
            const auto unverified=stats.unverified,failed=stats.cert_fail;
            const auto result=face_closest_eval(points,normal,x,std::nullopt,std::nullopt,false,stats);
            ++out.counts[3];
            if(!result.has_x_closest || !std::isfinite(result.dist2) ||
               stats.unverified!=unverified || stats.cert_fail!=failed)
                throw std::runtime_error("nodal contact: complete nearest search has an uncertified face projection");
            bool eligible=result.dist2<=winner.d2;
            if(in.features) try {
                if(eligible) eligible=in.features->eligible(face,vertices,result.w,x,result.dist2,stats,&projections);
                else if(shared_feature(result.w)) try {
                    in.features->check_normal(face,vertices,result.w);
                } catch(const ContactFeatureGeometryUnresolved&) {
                    // Retain the incident-star strict-loser proof before
                    // requiring a potentially weak whole-face certificate.
                    if(in.features->eligible(face,vertices,result.w,x,result.dist2,stats,&projections)) throw;
                }
            } catch(const ContactFeatureGeometryUnresolved& error) {
                if(stats.unverified!=unverified || stats.cert_fail!=failed)
                    throw std::runtime_error("nodal contact: complete nearest search has an uncertified feature projection");
                const double lower=feature_distance_lower(points,result.w,x);
                if(!unresolved || lower<unresolved_lower) { unresolved=error.reason; unresolved_lower=lower; }
                eligible=false;
            }
            if(stats.unverified!=unverified || stats.cert_fail!=failed)
                throw std::runtime_error("nodal contact: complete nearest search has an uncertified feature projection");
            if(!eligible || !(result.dist2<winner.d2)) continue;
            winner.face=face; winner.d2=result.dist2; winner.vertices=std::move(vertices);
            winner.weights=result.w; winner.normal=result.n_use; winner.gap=result.gap_signed; winner.dip=result.dip;
            winner.xieta=result.has_xieta ? std::optional<V2>(result.xieta) : std::nullopt;
        }
        if(unresolved) {
            std::vector<V3> points;
            for(auto v:winner.vertices) points.push_back({in.coordinates[3*size_t(v)],in.coordinates[3*size_t(v)+1],in.coordinates[3*size_t(v)+2]});
            if(winner.face<0 || !(unresolved_lower>feature_distance_upper(winner.d2,points,x,winner.weights)))
                throw ContactFeatureGeometryUnresolved(*unresolved);
        }
        return winner;
    }
    ForwardQueryCandidates prepared(in,node,faces,tracked);
    FeatureProjections projections;  // One query at one coordinate endpoint.
    int rejects=0;                   // the fallback's eligibility rejections before the final winner
    for(;;) {
        auto result=prepared.select(out,stats);
        result.fw_elig_rejects=rejects;
        if(result.face<0 || !in.features) return result;
        V3 x{in.coordinates[3*node],in.coordinates[3*node+1],in.coordinates[3*node+2]};
        if(in.features->eligible(result.face,result.vertices,result.weights,x,result.d2,stats,&projections)) return result;
        if(tracked) {
            const std::int64_t hyst=result.fw_hyst,far=result.fw_far;
            result=ContactCandidate{}; result.node=node; result.d2=INF; result.reset=true; ++out.counts[1];
            result.fw_hyst=hyst; result.fw_far=far; result.fw_elig_fail=1;
            return result;
        }
        ++rejects;
        // Restart the bounds without the blocked incumbent; it must not prune
        // an admissible second candidate. Geometry and approximate lanes stay
        // valid for this query, but exact probes must use the new hints.
        prepared.reject(result.face);
    }
}

// the forward query decision, the ONE predicate of the selection and of the record's prepass: an active node is
// queried iff inside the envelope (per axis !(x < lo) && !(x > hi): a NaN coordinate is kept and fails loudly
// downstream) or holding history (the mask or a valid tracker face)
struct ForwardKept { bool kept=false,by_history=false; };
inline ForwardKept forward_query_kept(const ForwardSearchInput& in,Node node) {
    const double* x=in.coordinates+3*size_t(node);
    bool in_box=true;
    for(int d=0;d<3;++d) in_box=in_box && !(x[d]<in.envelope[d]) && !(x[d]>in.envelope[3+d]);
    const Node previous=size_t(node)<in.nt ? in.tracker[node] : -1;
    const bool held=(in.history && size_t(node)<in.nh && in.history[node]) || (previous>=0 && size_t(previous)<in.nf);
    return {in_box || held,!in_box && held};
}
inline ForwardSelection forward_tracked(const ForwardSearchInput& in,CpStats& stats,int threads=1) {
    ForwardSelection out;
    forward_query_batches(in.ns,threads,stats,[&](size_t i,ForwardQueryResult& result) {
        auto node=in.slaves[i];
        if(in.activity && size_t(node)<in.na && in.activity[node]<in.active_min) {
            ++result.counts[0]; return;
        }
        const auto kept=forward_query_kept(in,node);
        if(!kept.kept) { ++result.query[0]; return; }
        result.query[1]+=kept.by_history; result.query[2]+=in.coordinates[3*node+2]<in.old_zmin;
        result.searchable=true;
        if(in.nodal) return;      // (nodal) no ring selection: the fallback queries every searchable node
        auto previous=size_t(node)<in.nt ? in.tracker[node] : -1;
        if(previous<0 || size_t(previous)>=in.nf) return;
        std::vector<Node> faces;
        for(auto k=in.ring_offsets[previous];k<in.ring_offsets[previous+1];++k)
            if(!in.masked(in.ring_faces[k])) faces.push_back(in.ring_faces[k]);
        ForwardSelection local;
        result.candidate=forward_select_node(in,node,faces,true,local,result.stats);
        result.counts=local.counts;
    },[&](size_t i,ForwardQueryResult& result) {
        if(result.searchable) out.nodes.push_back(in.slaves[i]);
        if(result.candidate) out.set(std::move(*result.candidate));
        for(size_t j=0;j<out.counts.size();++j) out.counts[j]+=result.counts[j];
        for(size_t j=0;j<out.query.size();++j) out.query[j]+=result.query[j];
    });
    return out;
}

inline ForwardSelection forward_fallback(const ForwardSearchInput& in,const ForwardSelection& tracked,CpStats& stats,int threads=1) {
    for(auto node:tracked.nodes) if(node<0 || size_t(node)>=in.nv)
        throw std::invalid_argument("forward selection view requires remapping");
    ForwardSelection out=tracked;
    auto queries=out.fallback_nodes(); out.counts[7]+=Node(queries.size());
    forward_query_batches(queries.size(),threads,stats,[&](size_t i,ForwardQueryResult& result) {
        const auto node=queries[i];
        std::vector<Node> faces;
        if(in.nodal) {      // (nodal) the conservative box query (sorted face ids), the live faces only
            if(!in.nodal_index) throw std::invalid_argument("nodal contact: the forward search needs its box index");
            const contact_spatial::Point point{in.coordinates[3*node],in.coordinates[3*node+1],in.coordinates[3*node+2]};
            contact_spatial::AABBIndex::QueryScratch scratch;
            for(std::int64_t face:in.nodal_index->query(point,scratch)) if(!in.masked(Node(face))) faces.push_back(Node(face));
        }
        auto begin=in.nodal ? Node(0) : in.sparse ? in.pool_offsets[node] : 0;
        auto end=in.nodal ? Node(0) : in.sparse ? in.pool_offsets[node+1] : Node(in.nf);
        for(auto k=begin;k<end;++k) {
            auto face=in.sparse ? in.pool_faces[k] : k;
            V3 rel{},normal{};
            for(size_t d=0;d<3;++d) {
                rel[d]=in.coordinates[3*node+d]-in.centers[3*face+d];
                normal[d]=in.normals[3*face+d];
            }
            double gap=dot3_red(rel,normal);
            V3 dip{rel[0]-gap*normal[0],rel[1]-gap*normal[1],rel[2]-gap*normal[2]};
            const double radius=contact_spatial::forward_search_radius(in.edges[face],in.dip_factor,in.feature_h);
            if(norm3_red(dip)<=radius && !in.masked(face)) faces.push_back(face);
        }
        if(faces.empty()) {
            if(in.witness) {      // the fallback qualifier reaches every fallback node: its tracked candidate (or
                                  // a default one) unchanged, flagged -- nts.py phase F the same
                auto old=tracked.index.find(node);
                ContactCandidate c=old!=tracked.index.end() ? tracked.candidates[old->second] : ContactCandidate{};
                c.node=node; c.fw_fallback=true;
                result.candidate=std::move(c);
            }
            return;
        }
        ForwardSelection local;
        result.candidate=forward_select_node(in,node,faces,false,local,result.stats);
        result.counts=local.counts;
        auto old=tracked.index.find(node);
        if(old!=tracked.index.end()) {
            const auto& t=tracked.candidates[old->second];
            result.candidate->reset=t.reset;
            // the tracked phase's evidence travels with the fallback's winner
            result.candidate->fw_hyst=t.fw_hyst; result.candidate->fw_far=t.fw_far;
            result.candidate->fw_far_fail=t.fw_far_fail; result.candidate->fw_elig_fail=t.fw_elig_fail;
        }
        result.candidate->fw_fallback=true;
    },[&](size_t,ForwardQueryResult& result) {
        if(result.candidate) out.set(std::move(*result.candidate));
        for(size_t j=0;j<out.counts.size();++j) out.counts[j]+=result.counts[j];
    });
    return out;
}

inline std::vector<ContactCandidate> selection_candidates(const ForwardSelection& selection) {
    std::vector<ContactCandidate> out; out.reserve(selection.nodes.size());
    for(auto node:selection.nodes) {
        auto at=selection.index.find(node);
        if(at!=selection.index.end()) out.push_back(selection.candidates[at->second]);
        else { ContactCandidate c; c.node=node; out.push_back(std::move(c)); }
    }
    return out;
}

// (nodal penalty reference; imppy/contact/selection.py nodal_forward_custody the same) episode custody only at a genuine
// equal-distance tie: the live episode's face is kept iff its exact current distance (the scalar helper on its ordered
// loop, no incumbent pruning) EQUALS the certified nearest one and it is eligible -- any feature. Never a farther face.
inline void nodal_forward_custody(const ForwardSearchInput& in,ContactCandidate& winner,Node previous,CpStats& stats) {
    if(winner.face<0 || previous<0 || previous==winner.face || size_t(previous)>=in.nf || in.masked(previous)) return;
    std::vector<double> vertices;
    std::vector<V3> points;
    for(auto k=in.face_offsets[previous];k<in.face_offsets[previous+1];++k) {
        const auto node=in.vertices[k]; vertices.push_back(double(node));
        points.push_back({in.coordinates[3*node],in.coordinates[3*node+1],in.coordinates[3*node+2]});
    }
    const V3 x{in.coordinates[3*winner.node],in.coordinates[3*winner.node+1],in.coordinates[3*winner.node+2]};
    const V3 normal{in.normals[3*previous],in.normals[3*previous+1],in.normals[3*previous+2]};
    const auto old=face_closest_eval(points,normal,x,std::nullopt,std::nullopt,false,stats);
    if(!old.has_x_closest || old.dist2!=winner.d2 ||
       (in.features && !in.features->eligible(previous,vertices,old.w,x,old.dist2,stats))) return;
    winner.face=previous; winner.vertices=std::move(vertices); winner.weights=old.w;
    winner.normal=old.n_use; winner.gap=old.gap_signed; winner.dip=old.dip;
    winner.xieta=old.has_xieta ? std::optional<V2>(old.xieta) : std::nullopt;
}
} // namespace ck
