// Reverse owner preparation and candidate selection. All scratch and search
// decisions stay native; the Python implementation provides the reference.
#pragma once
#include <cstdint>
#include "selection.hpp"
#include "membership.hpp"
#include "reverse_index.hpp"
#include <optional>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <set>

namespace ck {
// The selection witness: rows
// for the record, under output.contact_diagnostics, on live calls. It reads the selection's own lanes; it never evaluates a lane
// (no exact()), never touches CpStats and classifies membership uncounted; no decision depends on it.
constexpr size_t WITNESS_SELECT=59,WITNESS_LANE=15,WITNESS_MOTION=7,WITNESS_SEL=3,WITNESS_QUERY=15,WITNESS_LANES_PER_EVENT=64;
enum : int { LANE_UNVISITED=-1,LANE_PRUNED=0,LANE_FINITE=1,LANE_NONFINITE=2,LANE_INELIGIBLE=3 };
enum : int { WITNESS_FILTER=1,WITNESS_KEEP=2,WITNESS_GRAZING=4,WITNESS_HANDOVER=8,WITNESS_BLOCKED=16 };
struct ReverseWitness {
    double step=0.;
    const std::vector<double>* previous=nullptr;     // the contact history's previous coordinates (3 per node)
    std::vector<double> select,lane,sel,query;
    std::int64_t dead=0;                                      // eligibility blockers that are not active lanes
    std::set<std::vector<std::int64_t>> active_sets;          // the active faces' vertex sets, sorted
    bool dead_blocker(const FeatureLoop& patch) const {
        std::vector<std::int64_t> key(patch.begin(),patch.end()); std::sort(key.begin(),key.end());
        return !active_sets.count(key);
    }
};
// The boundary signature: FNV-1a 64 over the canonical vertex loops (each rotated to start at its smallest id,
// orientation kept; sorted lexicographically; per loop its length then its ids, int64 little-endian), low 52 bits.
inline double witness_signature(const std::vector<std::vector<Node>>& loops) {
    std::vector<std::vector<std::int64_t>> canonical;
    for(const auto& loop:loops) {
        std::vector<std::int64_t> c(loop.begin(),loop.end());
        if(!c.empty()) std::rotate(c.begin(),std::min_element(c.begin(),c.end()),c.end());
        canonical.push_back(std::move(c));
    }
    std::sort(canonical.begin(),canonical.end());
    uint64_t h=1469598103934665603ULL;
    auto mix=[&](int64_t value) { uint64_t v=uint64_t(value); for(int b=0;b<8;++b) { h^=(v>>(8*b))&0xffULL; h*=1099511628211ULL; } };
    for(const auto& c:canonical) { mix(int64_t(c.size())); for(auto v:c) mix(int64_t(v)); }
    return double(h&((uint64_t(1)<<52)-1));
}
struct ReversePolicy {
    double h_min=0.,hysteresis=0.;
    int topk=0;
    bool nodal=false;   // (nodal penalty reference) the unfiltered nearest eligible lane, custody at exact ties only
    int reply_threads=1;   // owner-reply OpenMP threads per rank; 1 = the serial roundtrip
    Node lend_bytes=0;     // B_lend of lend-only core lending (parallel.contact_lend_bytes); 0 = no lending
};
struct ReverseInput {
    ForwardOwnerInput owner{};
    ForwardCertificateInput certificate{};
    ReversePolicy policy;
    std::vector<Node> slaves,bullet_vertices;
    std::array<Node,3> filter{};
    bool reset=false;
    const FeatureEvidence* features=nullptr;
    // Master live cells for body-membership admission (absent: selection without this membership test).
    std::optional<MembershipCells> membership;
};
struct ReverseGeometry {
    std::vector<Node> active;
    std::vector<V3> centers,normals;
    std::vector<V3> lower,upper;
    std::vector<unsigned char> degenerate;
    std::vector<std::vector<Node>> vertices;
    std::vector<std::vector<V3>> points;
    std::vector<unsigned char> quad;
    std::vector<Node> masked;     // (rim rule) faces live by activity but masked by validity (nts.py masked_out)
    ForwardOwnerEvidence evidence;
    V3 minimum{INF,INF,INF},maximum{-INF,-INF,-INF};
    double zthreshold=-INF;
    const FeatureEvidence* features=nullptr;
};
inline ReverseGeometry reverse_owner_precompute(const ReverseInput& in,double bullet_top,int threads) {
    const auto& owner=in.owner;
    const auto nf=owner.faces;
    std::vector<double> centers(3*nf),normals(3*nf),edges(nf);
    auto eroded=std::make_unique<bool[]>(nf),inverted=std::make_unique<bool[]>(nf),scope=std::make_unique<bool[]>(nf);
    ForwardOwnerOutput fields{centers.data(),normals.data(),edges.data(),eroded.get(),inverted.get(),scope.get()};
    // CSR validation and numerical primitives are shared; reverse diagnostics
    // have their own scope and double normalization, overwritten below.
    forward_owner_geometry(owner,fields,threads);
    polygon_owner_geometry(owner,fields);
    std::vector<unsigned char> active(nf,0),degenerate(nf,0);
    const double h=std::max(in.policy.h_min,owner.h_contact);
    for(size_t f=0;f<nf;++f) {
        const auto begin=owner.face_offsets[f],width=owner.face_offsets[f+1]-begin;
        auto c=V3{centers[3*f],centers[3*f+1],centers[3*f+2]};
        auto n=V3{normals[3*f],normals[3*f+1],normals[3*f+2]};
        scope[f]=true; inverted[f]=false;
        const bool regular=width==3 || width==4;
        if(!regular && eroded[f]) continue;
        if(width==4) {
            double p[12],raw;
            for(int j=0;j<4;++j) std::copy_n(owner.coordinates+3*owner.face_vertices[begin+j],3,p+3*j);
            double unused[3],unit[3],edge;
            face_group_geometry(p,4,unused,unit,edge,raw);
            degenerate[f]=!std::isfinite(raw) || raw<1e-20 || .5*raw<in.certificate.quad_epsilon*edge*edge;
        }
        const double length=regular ? norm3_red(n) : norm3_fresh(n);
        n=length>1e-20 ? divs(n,length) : V3{0.,0.,1.};
        std::copy(n.begin(),n.end(),normals.begin()+3*f);
        active[f]=!eroded[f];
        if(regular) {
            V3 oc{}; const auto ob=owner.owner_offsets[f],oe=owner.owner_offsets[f+1];
            for(auto j=ob;j<oe;++j) for(int d=0;d<3;++d) oc[d]+=owner.coordinates[3*owner.owner_vertices[j]+d];
            for(int d=0;d<3;++d) oc[d]/=std::max<Node>(oe-ob,1);
            inverted[f]=active[f] && dot3_red(n,sub(c,oc))<0.;
        }
    }
    ReverseGeometry out;
    out.features=in.features;
    out.evidence=contact_owner_certificate(owner,in.certificate,fields,threads);
    out.zthreshold=bullet_top+2.*h;
    for(size_t f=0;f<nf;++f) if(active[f] && eroded[f]) out.masked.push_back(Node(f));
    for(size_t f=0;f<nf;++f) if(active[f] && !eroded[f]) {
        out.active.push_back(Node(f));
        out.centers.push_back({centers[3*f],centers[3*f+1],centers[3*f+2]});
        out.normals.push_back({normals[3*f],normals[3*f+1],normals[3*f+2]});
        out.degenerate.push_back(degenerate[f]);
        const auto b=owner.face_offsets[f],e=owner.face_offsets[f+1];
        out.vertices.emplace_back(owner.face_vertices+b,owner.face_vertices+e);
        out.points.emplace_back();
        for(auto v:out.vertices.back()) out.points.back().push_back({owner.coordinates[3*v],owner.coordinates[3*v+1],owner.coordinates[3*v+2]});
        // The owner loop defines the surface, even when a planar projection
        // would sort its vertices in a different order.
        out.quad.push_back(e-b==4 && !degenerate[f]);
        V3 lo{INF,INF,INF},hi{-INF,-INF,-INF};
        for(const auto& point:out.points.back()) for(int d=0;d<3;++d) {
            lo[d]=pyfloat::npmin(lo[d],point[d]); hi[d]=pyfloat::npmax(hi[d],point[d]);
        }
        out.lower.push_back(lo); out.upper.push_back(hi);
        for(int d=0;d<3;++d) {
            out.minimum[d]=pyfloat::npmin(out.minimum[d],lo[d]);
            out.maximum[d]=pyfloat::npmax(out.maximum[d],hi[d]);
        }
    }
    for(int d=0;d<3;++d) { out.minimum[d]-=2.*h; out.maximum[d]+=2.*h; }
    return out;
}
struct ReverseQuery {
    Node node; V3 point; std::optional<V3> entry; Node previous=-1;
    bool physical_custody=false; // engaged face agrees, within physical grace
    bool engaged=false;          // (witness only) the node holds an engaged pair
    Node exposed_face=-1;
    double exposed_upper=0.; // outward squared-distance bound [m^2]
};
// Seed count controls work, never completeness. AABB farthest-corner distance
// bounds any convex face interpolation, including a computed closest point.
// Preserve both filter phases, equality ties and hysteresis custody.
struct ReverseCandidateScratch {
    std::vector<Node> faces,seeds;
    std::vector<CentroidCandidate> heap;
    std::vector<double> distances,lower;
    std::vector<unsigned char> seed;
};
inline const std::vector<Node>& reverse_candidates(const ReverseGeometry& g,const ReverseQuery& q,int count,
                                                  ReverseCandidateScratch& work) {
    const auto nf=g.active.size(); auto& faces=work.faces; faces.clear();
    // Entry filtering uses the local closest-point normal, unknown until
    // evaluation. A representative-normal seed cannot bound that phase.
    if(q.entry || g.features || count<=0 || size_t(count)>=nf) { faces.resize(nf); std::iota(faces.begin(),faces.end(),0); return faces; }
    auto& scratch=work.heap; auto& seeds=work.seeds; auto& distances=work.distances;
    scratch.resize(count); seeds.resize(count); distances.resize(count);
    if(!centroid_row(q.point.data(),g.centers.front().data(),g.normals.front().data(),g.active.data(),Node(nf),
            count,scratch.data(),seeds.data(),distances.data())) throw std::invalid_argument("nonfinite reverse centroid distance");
    auto& lower=work.lower; auto& seed=work.seed;
    lower.resize(nf); seed.assign(nf,0);
    for(auto f:seeds) seed[f]=1;
    double plain=INF;
    for(size_t f=0;f<nf;++f) {
        const auto bounds=reverse_box_bounds<ReverseBoxMeasure::nearest_and_farthest>(g.lower[f],g.upper[f],q.point);
        lower[f]=bounds.lower;
        if(seed[f]) plain=std::min(plain,bounds.farthest_squared+bounds.allowance);
    }
    for(size_t f=0;f<nf;++f)
        if(seed[f] || lower[f]<=plain || g.active[f]==q.previous) faces.push_back(Node(f));
    return faces;
}
inline std::vector<Node> reverse_candidates(const ReverseGeometry& g,const ReverseQuery& q,int count) {
    ReverseCandidateScratch work;
    reverse_candidates(g,q,count,work);
    return std::move(work.faces);
}
// distance_upper is an outward squared-distance bound [m^2].
struct ReversePartial { ContactCandidate candidate; bool rejected=false; double distance_upper=INF; };
using ReversePartials=std::array<std::optional<ReversePartial>,3>;
// Consume only after all geometry succeeds, so a caller can still record an
// unresolved candidate. The caller owns finite checks and failure policy.
inline ReversePartial finish_reverse_candidate(ContactCandidate&& c,const ReverseGeometry& geometry,size_t f,
                                               const V3& point,bool enclose_distance,bool rejected=false) {
    c.dip=std::sqrt(std::max(c.d2-pyfloat::sq(c.gap),0.));
    if(geometry.features) {
        const auto residual=material_residual(geometry.points[f],c.weights,point);
        geometry.features->classify(c.face,c.vertices,c.weights,neg(residual),c.d2,c.gap,c.dip);
    }
    const double upper=enclose_distance ? feature_distance_upper(c.d2,geometry.points[f],point,c.weights) : INF;
    if(!c.xieta) c.xieta=V2{NAN,NAN};
    return ReversePartial{std::move(c),rejected,upper};
}
struct FeatureDistanceObligation {
    double lower=0.;
    FeatureGeometryFailure reason=FeatureGeometryFailure::normal;
};
struct ReverseSelection {
    std::vector<ContactCandidate> candidates;
    std::map<Node,ReversePartials> partials;
    // Present only when undefined geometry needs another owner's distance.
    std::map<Node,FeatureDistanceObligation> geometry_obligations;
    std::array<Node,3> filter{};
    std::array<Node,2> membership{};    // grazing winners tested, admitted by membership
    // the inside-nearest rule: consulted, inside, replaced (filter), replaced (hysteresis / custody), exact ties
    // kept by the previous face, inside flips of a face-interior closest point, outside, indeterminate
    std::array<Node,8> inside{};
};
// Competitor-only certificate pruning for the nodal owner reply: the strict rule
// uses a rigorous lower bound and a strict prune. The
// kernel prunes a nonconvex quad only when its refined Bernstein bound lo meets
// lo >= hint*(1-CP_CERT_RTOL). With T=(sqrt(b)(1+16 eps)+64 eps R)^2, b the
// current eligible best and R the infinity norm over the face's points and the
// query, hint=T/(1-CP_CERT_RTOL) gives fl(hint*(1-rtol))>=T(1-4 eps), so a pruned
// face lies at distance >= (sqrt(b)(1+16 eps)+64 eps R)(1-2 eps). The distance an
// unpruned evaluation returns is the squared norm (8 eps) of a point built in
// absolute coordinates within 19 eps R of the patch, hence
// >= (1-8 eps)(d-19 eps R)^2 >= (sqrt(b)(1+9 eps)+39 eps R)^2 > b: the pruned face
// could neither win nor tie the competitor. No hint for a nonfinite or negative
// b, a nonfinite coordinate or R=0, where T=b and a tie could be pruned.
inline std::optional<double> competitor_prune_hint(double b,const std::vector<V3>& points,const V3& x) {
    return feature_distance_hint(b,points,x);
}
// Finite payload, not a proof verdict. Missing coordinates preserve the old chart.
inline bool assign_reverse_projection(ContactCandidate& c,const FaceResult& r,const std::vector<Node>& vertices) {
    c.d2=std::isfinite(r.dist2) ? r.dist2 : INF;
    if(!std::isfinite(c.d2)) return false;
    c.gap=r.gap_signed; c.normal=r.n_use; c.weights=r.w;
    c.vertices.assign(vertices.begin(),vertices.end());
    if(r.has_xieta) c.xieta=r.xieta;
    return true;
}
// Provisional quad fields are stored even for a nonfinite distance. The caller
// keeps the patch for its optional lower bound and owns all reroute decisions.
inline bool reverse_quad_projection(const ReverseGeometry& geometry,size_t f,const V3& point,ContactCandidate& c,P4& patch) {
    std::copy_n(geometry.points[f].begin(),4,patch.begin());
    const auto r=quad_closest_lane(patch,geometry.normals[f],point,0.,0.,10);
    c.d2=std::isfinite(r.dist2) ? r.dist2 : INF; c.gap=r.gap; c.normal=r.n_out;
    c.weights.assign(r.W,r.W+4); c.xieta=V2{r.xi,r.eta};
    c.vertices.assign(geometry.vertices[f].begin(),geometry.vertices[f].end());
    return r.nonconv;
}
// Current MPI nodal owner replies need the unfiltered nearest and the prior
// physical face. A centroid seed is only an implementation work order: the
// conservative index instead proves that every unvisited face is farther.
// Canonical minima use the ORIGINAL row, independently of tree traversal.
// A face's certificate may be pruned against the current eligible best only
// (competitor_prune_hint). A strictly farther face is not checked for
// eligibility, but an exact tie must retain any unresolved geometry obligation.
// Tracker identity never changes traversal or pruning. A previous face only
// needs slot2 when it can exactly tie the owner minimum: the global minimum
// cannot be farther than this owner's. Physical OLD support travels separately
// in request.history. Expected undefined geometry becomes a
// distance obligation; it cannot seed the eligible best or the pruning bound. A
// pruned or skipped face neither tightens the index bound nor reaches
// eligible(), so extra faces may be visited -- provably farther than the best
// in computed arithmetic, because the index allowance 64 eps scale^2 dominates
// the distance-form margin's cross term 38 eps sqrt(b) R while sqrt(b) << R,
// which the nodal query radius guarantees (b <= 2 h^2) -- and the feature
// evidence of such faces is not read (counters and refusals of irrelevant
// faces may differ).
inline ReverseSelection reverse_select_nodal(ReverseGeometry& geometry,const std::vector<ReverseQuery>& queries,
        CpStats& stats,bool reset,const ReverseFaceIndex& index,double radius2=INF,bool defer_geometry=false,
        bool exhaustive=false) {
    ReverseSelection out;
    ReverseFaceIndex::QueryScratch index_scratch;
    for(const auto& query:queries) {
        FeatureProjections projections;
        std::optional<ContactCandidate> best,previous;
        size_t best_row=geometry.active.size();
        const size_t previous_row=query.previous>=0 ? index.row(query.previous) : geometry.active.size();
        double upper=index.radius_upper(radius2,query.point);
        const auto unresolved=[&](const ContactCandidate& c,size_t f,FeatureGeometryFailure reason) {
            // For any z, 2 min_i z.(P_i-x)-|z|^2 bounds the distance to
            // the whole convex hull, hence every TRI/Q1 point. The existing
            // original-input interval certificate also covers a triangle by
            // repeating its final corner. A weak/unsupported proof stays 0.
            const double lower=feature_distance_lower(geometry.points[f],c.weights,query.point);
            const auto old=out.geometry_obligations.find(query.node);
            if(old==out.geometry_obligations.end() || lower<old->second.lower)
                out.geometry_obligations[query.node]={lower,reason};
        };
        const auto evaluate=[&](size_t f) {
            const auto unverified_before=stats.unverified,failed_before=stats.cert_fail;
            ContactCandidate c; c.node=query.node; c.face=geometry.active[f]; c.d2=INF;
            bool flagged=false;
            const auto exact=[&] {
                const std::optional<double> hint=best && !exhaustive
                    ? competitor_prune_hint(best->d2,geometry.points[f],query.point) : std::nullopt;
                const auto unverified_before=stats.unverified,failed_before=stats.cert_fail;
                const auto r=face_closest_eval(geometry.points[f],geometry.normals[f],query.point,
                                               std::nullopt,hint,false,stats);
                flagged=false;
                // Only a completed full, proved projection may seed this query's cache.
                if(assign_reverse_projection(c,r,geometry.vertices[f]) && c.d2>=0. &&
                   stats.unverified==unverified_before && stats.cert_fail==failed_before &&
                   shared_feature(c.weights) && geometry.features) {
                    const auto& feature=*geometry.features;
                    const size_t face=size_t(c.face);
                    const auto& points=geometry.points[f];
                    const auto& stars=feature.shared_stars ? *feature.shared_stars : feature.stars;
                    if((points.size()==3 || points.size()==4) && feature.coordinates
                       && face<feature.loops.size() && face<stars.size()
                       && (feature.anchors.empty() || face<feature.anchors.size())) {
                        const auto& loop=feature.anchors.empty() ? feature.loops[face] : feature.anchors[face];
                        bool same=loop.size()==points.size() && finite3(query.point);
                        if(same && projections.find(loop)==projections.end()
                           && std::find(stars[face].begin(),stars[face].end(),loop)!=stars[face].end()) {
                            double radius=std::max({std::abs(query.point[0]),std::abs(query.point[1]),std::abs(query.point[2])});
                            for(size_t j=0;j<loop.size() && same;++j) {
                                const auto node=loop[j];
                                if(node<0 || size_t(node)>=feature.nv || !finite3(points[j])
                                   || std::memcmp(feature.coordinates+3*node,points[j].data(),3*sizeof(double))!=0) same=false;
                                else for(auto value:points[j]) radius=std::max(radius,std::abs(value));
                            }
                            if(same && std::isfinite(radius)) projections.emplace(loop,std::make_pair(c.d2,radius));
                        }
                    }
                }
            };
            if(geometry.quad[f]) {
                P4 patch; flagged=reverse_quad_projection(geometry,f,query.point,c,patch);
                if(std::isfinite(c.d2) && shared_feature(c.weights)) { exact(); ++stats.reroute; }
                if(flagged) { exact(); ++stats.reroute; }
            } else exact();
            if(!std::isfinite(c.d2)) return;
            if(best && c.d2>best->d2) {
                // A raw computed loser is not necessarily separated by an
                // outward proof. Check just its normal (no incident solves),
                // so undefined geometry has the same obligation whichever
                // face/tracker was visited first.
                if(shared_feature(c.weights)) try {
                    geometry.features->check_normal(c.face,c.vertices,c.weights);
                } catch(const ContactFeatureGeometryUnresolved& error) {
                    // A closer incident patch may already prove this feature
                    // irrelevant without needing its undefined normal.
                    try {
                        if(!geometry.features->eligible(c.face,c.vertices,c.weights,query.point,c.d2,stats,&projections)) return;
                    } catch(const ContactFeatureGeometryUnresolved&) {}
                    if(stats.unverified!=unverified_before || stats.cert_fail!=failed_before)
                        throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: unresolved feature projection");
                    unresolved(c,f,error.reason);
                }
                return;
            }
            try {
                if(!geometry.features->eligible(c.face,c.vertices,c.weights,query.point,c.d2,stats,&projections)) return;
            } catch(const ContactFeatureGeometryUnresolved& error) {
                if(stats.unverified!=unverified_before || stats.cert_fail!=failed_before)
                    throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: unresolved feature projection");
                unresolved(c,f,error.reason); return;
            }
            upper=std::min(upper,c.d2+index.allowance(f,query.point));
            if(f==previous_row) previous=c;
            if(!best || c.d2<best->d2 || (c.d2==best->d2 && f<best_row)) { best=std::move(c); best_row=f; }
        };
        if(query.exposed_face!=-1) {
            const auto row=index.row(query.exposed_face);
            if(row<geometry.active.size()) {
                evaluate(row);
                if(best && feature_distance_upper(best->d2,geometry.points[row],query.point,best->weights)>query.exposed_upper)
                    throw std::invalid_argument("exposed boundary witness does not enclose the current projection");
            }
        } else if(exhaustive) {
            for(size_t f=0;f<geometry.active.size();++f) evaluate(f);
        } else index.nearest(query.point,[&] { return upper; },evaluate,index_scratch);
        if(previous && (!best || previous->d2!=best->d2)) previous.reset();
        const auto finish=[&](std::optional<ContactCandidate> value,size_t f)->std::optional<ReversePartial> {
            if(!value) return std::nullopt;
            auto& c=*value;
            try {
                // Enclose the same feasible point as the competitor certificate.
                return finish_reverse_candidate(std::move(c),geometry,f,query.point,true);
            } catch(const ContactFeatureGeometryUnresolved& error) {
                unresolved(c,f,error.reason); return std::nullopt;
            }
        };
        auto& row=out.partials[query.node];
        // Nodal global selection consumes slots 1/2. These entry-free queries
        // leave the filtered slot 0 empty.
        row[1]=finish(std::move(best),best_row); row[2]=finish(std::move(previous),previous_row);
        const auto pending=out.geometry_obligations.find(query.node);
        if(pending!=out.geometry_obligations.end()) {
            if(row[1] && pending->second.lower>row[1]->distance_upper) out.geometry_obligations.erase(pending);
            else if(!defer_geometry) throw ContactFeatureGeometryUnresolved(pending->second.reason);
        }
        if(reset) ++out.filter[2];
    }
    return out;
}
inline ReverseSelection reverse_select(ReverseGeometry& geometry,const std::vector<ReverseQuery>& queries,
        const ReversePolicy& policy,CpStats& stats,bool partials=false,bool reset=false,
        const MembershipIndex* membership=nullptr,ReverseWitness* witness=nullptr,const ReverseFaceIndex* endpoint_index=nullptr,
        double radius2=INF,bool defer_geometry=false) {
    ReverseSelection out;
    const auto nf=geometry.active.size();
    if(nf==0 || queries.empty()) return out;
    if(policy.nodal && partials && !witness && geometry.features &&
            std::none_of(queries.begin(),queries.end(),[](const auto& q) { return bool(q.entry); })) {
        std::optional<ReverseFaceIndex> local_index;
        if(!endpoint_index) { local_index.emplace(geometry.lower,geometry.upper,geometry.active); endpoint_index=&*local_index; }
        if(endpoint_index->size()==nf && std::all_of(queries.begin(),queries.end(),[&](const auto& q) { return endpoint_index->usable(q.point); }))
            return reverse_select_nodal(geometry,queries,stats,reset,*endpoint_index,radius2,defer_geometry,policy.topk==0);
    }
    if(witness && witness->active_sets.empty()) for(const auto& loop:geometry.vertices) {
        std::vector<std::int64_t> key(loop.begin(),loop.end()); std::sort(key.begin(),key.end()); witness->active_sets.insert(key);
    }
    ReverseCandidateScratch work;
    struct Lane {
        ContactCandidate candidate;
        bool rejected=false,flagged=false;
        bool cp_failed=false,geometry_unresolved=false;  // one query's proof state, never persistent history
        double lower=0.;
    };
    // Witness bookkeeping stays in a side vector sized only for a witness call.
    struct WitnessLane { int status=LANE_UNVISITED; double raw=INF,bound=NAN; bool raw_set=false,was_flagged=false,
                         has_blocker=false; FeatureBlocker blocker; };
    std::vector<WitnessLane> wl;
    std::vector<Lane> lanes;
    std::vector<Node> visit;
    std::vector<double> lower,allowance;
    // Complete nodal selection has the same unfiltered distance bound as an
    // owner reply. Entry/history and membership still finish below; witness
    // calls retain their original per-lane census and visitation order.
    std::optional<ReverseFaceIndex> local_index;
    if(policy.nodal && !partials && !witness && geometry.features && policy.topk>0 && size_t(policy.topk)<nf && !endpoint_index) {
        local_index.emplace(geometry.lower,geometry.upper,geometry.active);
        endpoint_index=&*local_index;
    }
    ReverseFaceIndex::QueryScratch index_scratch;
    for(const auto& query:queries) {
        if(query.exposed_face>=0) {
            const auto found=std::find(geometry.active.begin(),geometry.active.end(),query.exposed_face);
            if(found==geometry.active.end()) throw std::invalid_argument("exposed boundary witness refers to an inactive face");
            const size_t f=size_t(found-geometry.active.begin());
            const auto unverified=stats.unverified,failed=stats.cert_fail;
            const auto r=face_closest_eval(geometry.points[f],geometry.normals[f],query.point,std::nullopt,std::nullopt,false,stats);
            ContactCandidate c; c.node=query.node;c.face=query.exposed_face;c.d2=r.dist2;c.gap=r.gap_signed;c.normal=r.n_use;c.weights=r.w;
            c.vertices.assign(geometry.vertices[f].begin(),geometry.vertices[f].end());
            if(r.has_xieta) c.xieta=r.xieta;
            if(!std::isfinite(c.d2) || c.gap>=0. || !tangent_detail::strict_interior_chart(c.weights,c.xieta) ||
               stats.unverified!=unverified || stats.cert_fail!=failed ||
               feature_distance_upper(c.d2,geometry.points[f],query.point,c.weights)>query.exposed_upper)
                throw std::invalid_argument("exposed boundary witness does not enclose an admitted interior projection");
            c.dip=std::sqrt(std::max(c.d2-pyfloat::sq(c.gap),0.));
            const auto residual=material_residual(geometry.points[f],c.weights,query.point);
            geometry.features->classify(c.face,c.vertices,c.weights,neg(residual),c.d2,c.gap,c.dip);
            c.membership=true;
            out.candidates.push_back(std::move(c));
            continue;
        }
        const auto& faces=reverse_candidates(geometry,query,policy.topk,work);
        lanes.clear(); lanes.resize(faces.size());
        if(witness) wl.assign(faces.size(),WitnessLane{});
        const bool bounded=geometry.features && policy.topk>0 && size_t(policy.topk)<nf;
        const bool indexed=bounded && policy.nodal && !partials && !witness && endpoint_index &&
            endpoint_index->size()==nf && endpoint_index->usable(query.point);
        visit.resize(faces.size()); std::iota(visit.begin(),visit.end(),0);
        lower.resize(faces.size()); allowance.resize(faces.size());
        if(bounded) {
            for(size_t f=0;f<nf;++f) {
                const auto bounds=reverse_box_bounds(geometry.lower[f],geometry.upper[f],query.point);
                allowance[f]=bounds.allowance; lower[f]=bounds.lower;
            }
            if(!indexed) std::stable_sort(visit.begin(),visit.end(),[&](Node a,Node b) {
                return std::tie(lower[a],geometry.active[a],a)<std::tie(lower[b],geometry.active[b],b);
            });
            auto& scratch=work.heap; auto& seeds=work.seeds; auto& distances=work.distances;
            scratch.resize(policy.topk); seeds.resize(policy.topk); distances.resize(policy.topk);
            if(!centroid_row(query.point.data(),geometry.centers.front().data(),geometry.normals.front().data(),
                    geometry.active.data(),Node(nf),policy.topk,scratch.data(),seeds.data(),distances.data()))
                throw std::invalid_argument("nonfinite reverse centroid distance");
            auto& seeded=work.seed; seeded.assign(nf,0); for(auto f:seeds) seeded[f]=1;
            if(indexed) visit.assign(seeds.begin(),seeds.end());
            else {
                for(auto f:visit) if(!seeded[f]) seeds.push_back(f);
                visit.swap(seeds);
            }
        }
        // Unvisited rows cannot be minima (ContactCandidate defaults d2 to
        // zero). Keep the original row identities for ties and prior custody.
        for(size_t j=0;j<faces.size();++j) {
            const auto f=faces[j]; if(f<0 || size_t(f)>=nf) throw std::invalid_argument("invalid reverse candidate face");
            auto& c=lanes[j].candidate; c.node=query.node; c.face=geometry.active[f]; c.d2=INF;
        }
        FeatureProjections projections;
        double plain_bound=INF,filtered_bound=INF;
        auto exact=[&](size_t j) {
            const auto f=faces[j];
            const auto unverified_before=stats.unverified,failed_before=stats.cert_fail;
            auto r=face_closest_eval(geometry.points[f],geometry.normals[f],query.point,std::nullopt,std::nullopt,false,stats);
            auto& lane=lanes[j]; auto& c=lane.candidate; lane.flagged=false;
            if(policy.nodal) lane.cp_failed|=stats.unverified!=unverified_before || stats.cert_fail!=failed_before;
            assign_reverse_projection(c,r,geometry.vertices[f]);
        };
        const auto unresolved=[&](size_t j,FeatureGeometryFailure reason) {
            const auto& c=lanes[j].candidate;
            const double bound=feature_distance_lower(geometry.points[faces[j]],c.weights,query.point);
            const auto old=out.geometry_obligations.find(query.node);
            if(old==out.geometry_obligations.end() || bound<old->second.lower)
                out.geometry_obligations[query.node]={bound,reason};
            lanes[j].geometry_unresolved=true;
            if(witness) {
                wl[j].status=LANE_PRUNED; wl[j].bound=bound; wl[j].has_blocker=false;
            }
        };
        const auto eligible=[&](size_t j) {
            const auto& c=lanes[j].candidate;
            const auto unverified_before=stats.unverified,failed_before=stats.cert_fail;
            try {
                return geometry.features->eligible(c.face,c.vertices,c.weights,query.point,c.d2,stats,&projections,
                                                    witness ? &wl[j].blocker : nullptr);
            } catch(const ContactFeatureGeometryUnresolved& error) {
                if(!policy.nodal) throw;
                if(lanes[j].cp_failed || stats.unverified!=unverified_before || stats.cert_fail!=failed_before)
                    throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: unresolved feature projection");
                unresolved(j,error.reason); return false;
            }
        };
        const auto evaluate=[&](size_t j) {
            const auto f=faces[j];
            auto& lane=lanes[j]; auto& c=lane.candidate;
            // Nodal distance ignores the entry class and keeps the
            // previous face only at exact ties. Other modes retain both entry
            // phase bounds and their existing custody exception.
            if(bounded && lower[j]>(query.entry && !policy.nodal ? std::max(plain_bound,filtered_bound) : plain_bound)
                       && (policy.nodal || c.face!=query.previous)) { if(witness) { wl[j].status=LANE_PRUNED; wl[j].bound=lower[j]; } return; }
            if(geometry.quad[f]) {
                P4 patch; lane.flagged=reverse_quad_projection(geometry,f,query.point,c,patch);
                if(witness) wl[j].was_flagged=lane.flagged;
                // Batched boundary arithmetic is not the canonical segment
                // evaluator. Normalize before minima, eligibility and bounds.
                if(geometry.features && std::isfinite(c.d2) && shared_feature(c.weights)) { exact(j); ++stats.reroute; }
                if(lane.flagged && !query.entry && !partials && !geometry.features && c.face!=query.previous)
                    lane.lower=patch_lower_bound(patch,query.point);
            } else exact(j);
            // A flagged iterate cannot determine its final entry class.
            if(lane.flagged && (query.entry || bounded)) { exact(j); ++stats.reroute; }
            lane.rejected=query.entry && std::isfinite(c.d2) && dot3_fresh(c.normal,*query.entry)<-.2;
            if(bounded && std::isfinite(c.d2)) {
                if(witness) { wl[j].raw=c.d2; wl[j].raw_set=true; }
                if(!eligible(j)) {
                    c.d2=INF;
                    if(witness && !lane.geometry_unresolved) {
                        wl[j].status=LANE_INELIGIBLE; wl[j].has_blocker=true;
                        witness->dead+=witness->dead_blocker(wl[j].blocker.patch);
                    }
                } else {
                    const double upper=c.d2+allowance[j]; plain_bound=std::min(plain_bound,upper);
                    if(query.entry && !lane.rejected) filtered_bound=std::min(filtered_bound,upper);
                }
            }
        };
        for(auto j:visit) evaluate(size_t(j));
        if(indexed) endpoint_index->nearest(query.point,[&] { return plain_bound; },[&](size_t f) {
            // With features, reverse_candidates keeps every original row, so
            // f is also its lane. Seeds have already been evaluated once.
            if(!work.seed[f]) evaluate(f);
        },index_scratch);
        auto minima=[&]() {
            std::array<size_t,2> best{0,0}; double filtered=INF,unfiltered=INF;
            for(size_t j=0;j<lanes.size();++j) {
                auto& l=lanes[j];
                if(!l.rejected && l.candidate.d2<filtered) { best[0]=j; filtered=l.candidate.d2; }
                if(l.candidate.d2<unfiltered) { best[1]=j; unfiltered=l.candidate.d2; }
            }
            return best;
        };
        auto best=minima();
        auto use_filter=[&]() { return query.entry && !lanes[best[0]].rejected && std::isfinite(lanes[best[0]].candidate.d2); };
        const bool filtered=use_filter();
        const bool found=filtered || std::isfinite(lanes[best[1]].candidate.d2);
        for(size_t j=0;j<lanes.size();++j) if(!policy.nodal && lanes[j].flagged && lanes[j].candidate.face==query.previous) {
            exact(j); ++stats.reroute;
        }
        // Only the rewritten lane can change this admissible minimum. Preserve
        // the first-lane tie (including its signed zero) when updating it.
        double upper=INF; size_t minimum=lanes.size(); bool minimum_ready=false;
        const bool can_prune=!partials && !geometry.features;
        auto admit_minimum=[&](size_t j) {
            const auto& l=lanes[j];
            if((!filtered || !l.rejected) && (l.candidate.d2<upper ||
                    (std::isfinite(upper) && l.candidate.d2==upper && j<minimum))) {
                upper=l.candidate.d2; minimum=j;
            }
        };
        auto refresh_minimum=[&]() {
            upper=INF; minimum=lanes.size();
            for(size_t j=0;j<lanes.size();++j) admit_minimum(j);
        };
        for(size_t j=0;j<lanes.size();++j) if(lanes[j].flagged) {
            if(can_prune && (!found || (filtered && lanes[j].rejected))) continue;
            if(can_prune && !minimum_ready) { refresh_minimum(); minimum_ready=true; }
            if(can_prune && lanes[j].candidate.d2>upper && lanes[j].lower>=upper*(1.-1e-7)) {
                lanes[j].candidate.d2=INF; lanes[j].flagged=false; ++stats.pruned;
                if(witness) { wl[j].status=LANE_PRUNED; wl[j].bound=lanes[j].lower; }
            } else {
                exact(j); ++stats.reroute;
                if(can_prune) { if(j==minimum) refresh_minimum(); else admit_minimum(j); }
            }
        }
        if(geometry.features && !bounded) for(size_t j=0;j<lanes.size();++j) {
            auto& c=lanes[j].candidate;
            if(!std::isfinite(c.d2)) continue;
            if(witness) { wl[j].raw=c.d2; wl[j].raw_set=true; }
            if(!eligible(j)) {
                c.d2=INF;
                if(witness && !lanes[j].geometry_unresolved) {
                    wl[j].status=LANE_INELIGIBLE; wl[j].has_blocker=true;
                    witness->dead+=witness->dead_blocker(wl[j].blocker.patch);
                }
            }
        }
        best=minima();
        // A shared nearest feature has one geometric side, not two facet
        // entry classes. A farther filtered/previous feature cannot replace
        // the actual nearest result and claim its signed-distance contract.
        const bool feature_choice=geometry.features &&
            (shared_feature(lanes[best[1]].candidate.weights) || shared_feature(lanes[best[0]].candidate.weights));
        const bool use=use_filter() && !feature_choice;
        Node changed=use && best[0]!=best[1]; out.filter[0]+=changed;
        if(reset) { out.filter[1]+=changed; ++out.filter[2]; }
        auto finish=[&](size_t j) -> std::optional<ReversePartial> {
            auto c=lanes[j].candidate; if(!std::isfinite(c.d2)) return std::nullopt;
            try {
                return finish_reverse_candidate(std::move(c),geometry,size_t(faces[j]),query.point,
                                                policy.nodal && partials,lanes[j].rejected);
            } catch(const ContactFeatureGeometryUnresolved& error) {
                if(!policy.nodal) throw;
                if(lanes[j].cp_failed)
                    throw std::runtime_error("CONTACT_CLOSEST_POINT_UNVERIFIED: unresolved feature projection");
                unresolved(j,error.reason); return std::nullopt;
            }
        };
        const auto resolve_geometry=[&](const std::optional<ReversePartial>& nearest,size_t j) {
            const auto pending=out.geometry_obligations.find(query.node);
            if(pending==out.geometry_obligations.end()) return;
            const double bound=nearest ? (partials ? nearest->distance_upper
                : feature_distance_upper(nearest->candidate.d2,geometry.points[faces[j]],query.point,nearest->candidate.weights)) : INF;
            if(nearest && pending->second.lower>bound)
                out.geometry_obligations.erase(pending);
            else if(!partials || !defer_geometry) throw ContactFeatureGeometryUnresolved(pending->second.reason);
        };
        size_t previous=lanes.size();
        for(size_t j=0;j<lanes.size();++j) if(lanes[j].candidate.face==query.previous) { previous=j; break; }
        if(partials) {
            auto& row=out.partials[query.node];
            if(!policy.nodal && !lanes[best[0]].rejected) row[0]=finish(best[0]);
            row[1]=finish(best[1]);
            if(previous<lanes.size() && (!policy.nodal ||
               (std::isfinite(lanes[previous].candidate.d2) &&
                lanes[previous].candidate.d2==lanes[best[1]].candidate.d2))) row[2]=finish(previous);
            resolve_geometry(row[1],best[1]);
        } else {
            size_t winner=best[use ? 0 : 1];
            int reason=use && best[0]!=best[1] ? 1 : 0;    // (witness) 0 nearest, 1 filter, 2 hysteresis, 3 shared custody
            if(!policy.nodal && previous<lanes.size() && (!use || !lanes[previous].rejected) && std::isfinite(lanes[previous].candidate.d2)) {
                const auto& prior=lanes[previous].candidate; const auto& nearest=lanes[winner].candidate;
                const bool shared_custody=geometry.features && query.physical_custody && prior.d2==nearest.d2 &&
                    same_feature(prior.vertices,prior.weights,nearest.vertices,nearest.weights);
                const bool interior_hysteresis=!(geometry.features && (feature_choice || shared_feature(prior.weights))) &&
                    prior.d2<=nearest.d2/(1.-policy.hysteresis);
                if(shared_custody || interior_hysteresis) { if(winner!=previous) reason=shared_custody ? 3 : 2; winner=previous; }
            }
            // a query the body certifies INSIDE takes the unfiltered nearest
            // lane k = best[1] (post-eligibility), independent of the entry filter and of interior hysteresis; an exact
            // d2 tie between k and the previous lane keeps the previous one. Membership is consulted when w != k or
            // the previous lane ties k (not under nodal selection); otherwise when the selected lane's gap >= 0. OUTSIDE / INDETERMINATE keep the policy.
            // Mirrored by imppy/contact/nts.py _reverse_search_batch.
            const size_t chosen=winner;
            const size_t k=best[1];
            int inside_code=-2;            // -2 not consulted
            auto consult=[&]() {
                inside_code=membership->classify(query.point.data());
                ++out.membership[0]; ++out.inside[0];
                if(inside_code==MEMBERSHIP_INSIDE) { ++out.membership[1]; ++out.inside[1]; }
                else ++out.inside[inside_code==MEMBERSHIP_OUTSIDE ? 6 : 7];
            };
            // also when w == k but the previous lane ties k exactly: the tie rule must not depend on the
            // entry (whether the filter had already picked k)
            const bool prior_tie=previous<lanes.size() && previous!=winner && std::isfinite(lanes[previous].candidate.d2) &&
                                 lanes[previous].candidate.d2==lanes[k].candidate.d2;
            if(!policy.nodal && membership && (winner!=k || prior_tie) && std::isfinite(lanes[k].candidate.d2)) {
                consult();
                if(inside_code==MEMBERSHIP_INSIDE) {
                    size_t pick=k;
                    if(previous<lanes.size() && previous!=k && std::isfinite(lanes[previous].candidate.d2) &&
                       lanes[previous].candidate.d2==lanes[k].candidate.d2) { pick=previous; ++out.inside[4]; }
                    if(pick!=winner && reason!=0) ++out.inside[reason==1 ? 2 : 3];   // a reason-0 tie: ties_kept only (nts.py)
                    winner=pick;
                }
            }
            if(policy.nodal) {
                // (nodal penalty reference; nts.py _reverse_search_batch the same) the gap is the current NEAREST boundary
                // distance: the unfiltered nearest eligible lane k for every query (no entry filter, no interior
                // hysteresis, no INSIDE condition), the previous lane only at an exact d2 tie with it; the side is decided
                // below (membership at a gap >= 0)
                if(!geometry.features) throw std::invalid_argument("nodal contact: the reverse nearest-lane selection "
                                                                   "needs the feature search (every face a lane, pruned by conservative bounds only)");
                winner=k;
                if(previous<lanes.size() && previous!=k && std::isfinite(lanes[previous].candidate.d2) &&
                   lanes[previous].candidate.d2==lanes[k].candidate.d2) winner=previous;
                reason=winner==k ? 0 : 3;
            }
            if(lanes[winner].flagged) { ++stats.selected_uncertified; exact(winner); }
            auto result=finish(winner);
            double chosen_gap=NAN;
            if(witness) {      // w's own gap, for the record only (finish() evaluates nothing)
                if(chosen==winner) { if(result) chosen_gap=result->candidate.gap; }
                else if(auto w=finish(chosen)) chosen_gap=w->candidate.gap;
            }
            // Complete selection cannot publish a winner while an undefined
            // nearest/tied feature remains unresolved. Membership and the rim
            // rule retain their existing side policy after this distance proof.
            resolve_geometry(result,winner);
            bool consulted=inside_code!=-2,was_replaced=winner!=chosen,was_flipped=false;
            if(membership && result && result->candidate.gap>=0. && inside_code==-2) { consult(); }
            consulted=inside_code!=-2;
            if(inside_code==MEMBERSHIP_INSIDE && result) {
                // the rule's evidence for the record (imppy/contact/nts.py the same)
                auto& c=result->candidate;
                c.flip_gap=c.gap; c.flip_dip=c.dip; c.flip_lanes=Node(lanes.size());
                c.flip_replaced=was_replaced; c.flipped=c.gap>=0.;
                was_flipped=c.gap>=0.;
                if(c.gap>=0.) {
                    // a consistent closed surface excludes an INSIDE point whose closest point is interior to
                    // its face with a non-negative gap beyond rounding: counted, expected 0
                    // the rounding scale of the gap: the point's and the face vertices' magnitudes; the
                    // counter fires for an orientation / closedness defect OR k not the global nearest (eligibility)
                    double scale=std::max({std::fabs(query.point[0]),std::fabs(query.point[1]),std::fabs(query.point[2])});
                    for(const auto& v:geometry.points[faces[winner]])
                        scale=std::max({scale,std::fabs(v[0]),std::fabs(v[1]),std::fabs(v[2])});
                    if(!shared_feature(c.weights) && c.gap>=64.*EPS*scale) ++out.inside[5];
                    membership_flip(c.gap,c.dip);
                }
                c.membership=true;     // its admission is counted
            }
            if(result && geometry.features && !geometry.features->shadow.empty()) {
                // the lane certifies its side only when nearer
                // than every shadow face; else the certified membership decides (an answer already consulted is
                // reused; a rim consult is counted by the classifier only), INDETERMINATE / no membership undecided
                auto& c=result->candidate;
                const double d2_sel=c.gap*c.gap+c.dip*c.dip;
                if(const auto rim=geometry.features->rim_test(query.point,d2_sel,stats)) {
                    const int code=inside_code!=-2 ? inside_code : membership ? membership->classify(query.point.data()) : -2;
                    const int kind=code==MEMBERSHIP_INSIDE ? 0 : code==MEMBERSHIP_OUTSIDE ? 1 : 2;
                    if(kind==0) membership_flip(c.gap,c.dip);
                    else if(kind==1) { c.gap=std::sqrt(d2_sel); c.dip=0.; }
                    c.rim=kind; c.rim_reason=rim->second; c.rim_width=std::sqrt(d2_sel)-std::sqrt(rim->first);
                }
            }
            if(witness) {      // rows only
                const size_t L=lanes.size();
                const auto code=[](int answer) { return answer==MEMBERSHIP_INSIDE ? 1 : answer==MEMBERSHIP_OUTSIDE ? 0 : 2; };
                {   // every query's inputs: step, node, x (3), x_prev (3), entry present, entry (3), previous, custody, engaged
                    std::array<double,WITNESS_QUERY> qr; qr.fill(NAN);
                    const auto* prev=witness->previous;
                    const bool have_prev=prev && prev->size()>=size_t(3*query.node+3);
                    qr[0]=witness->step; qr[1]=double(query.node);
                    for(int d=0;d<3;++d) { qr[2+d]=query.point[d]; if(have_prev) qr[5+d]=(*prev)[3*size_t(query.node)+d]; }
                    qr[8]=query.entry ? 1. : 0.; if(query.entry) for(int d=0;d<3;++d) qr[9+d]=(*query.entry)[d];
                    qr[12]=double(query.previous); qr[13]=query.physical_custody ? 1. : 0.; qr[14]=query.engaged ? 1. : 0.;
                    witness->query.insert(witness->query.end(),qr.begin(),qr.end());
                }
                size_t e=L; double d2e=INF,pruned_lower=INF; Node finite=0,pruned=0,nonfinite=0,ineligible=0,rejected=0;
                for(size_t j=0;j<L;++j) {
                    auto& l=wl[j];
                    if(l.status==LANE_PRUNED) { ++pruned; pruned_lower=std::min(pruned_lower,l.bound); continue; }
                    if(!l.raw_set) { l.raw=lanes[j].candidate.d2; l.raw_set=true; }
                    if(l.status!=LANE_INELIGIBLE) l.status=std::isfinite(lanes[j].candidate.d2) ? LANE_FINITE : LANE_NONFINITE;
                    finite+=l.status==LANE_FINITE; nonfinite+=l.status==LANE_NONFINITE; ineligible+=l.status==LANE_INELIGIBLE;
                    rejected+=lanes[j].rejected && std::isfinite(l.raw);
                    if(l.raw<d2e) { d2e=l.raw; e=j; }
                }
                const double d2k=lanes[k].candidate.d2,d2b0=lanes[best[0]].rejected ? INF : lanes[best[0]].candidate.d2;
                const double d2w=lanes[chosen].candidate.d2;
                const ContactCandidate* fin=result ? &result->candidate : nullptr;
                const Node final_face=fin ? fin->face : -1;
                int cert=-1,bits=0;
                if(use && best[0]!=best[1]) bits|=WITNESS_FILTER;
                if(reason>=2 && chosen!=k) bits|=WITNESS_KEEP;
                if(consulted) { cert=code(membership->classify(query.point.data(),false)); if(cert!=0) bits|=WITNESS_GRAZING; }
                if(query.engaged && previous<L && std::isfinite(wl[previous].raw) && final_face!=query.previous) bits|=WITNESS_HANDOVER;
                if(e<L && wl[e].status==LANE_INELIGIBLE && wl[e].has_blocker && !(d2k<=d2e+wl[e].blocker.allowance)) bits|=WITNESS_BLOCKED;
                if(bits) {
                    if(cert<0 && membership) cert=code(membership->classify(query.point.data(),false));
                    double aabb=NAN;
                    if(bounded) { aabb=INF; for(size_t f=0;f<nf;++f) aabb=std::min(aabb,lower[f]); }
                    const auto* prev=witness->previous;
                    const bool have_prev=prev && prev->size()>=size_t(3*query.node+3);
                    Node ties=0; for(size_t j=0;j<L;++j) ties+=lanes[j].candidate.d2==d2w;
                    const bool blocked=e<L && wl[e].has_blocker;
                    std::array<double,WITNESS_SELECT> r;
                    r.fill(NAN);
                    r[0]=witness->step; r[1]=double(query.node); r[2]=1.; r[3]=double(bits);
                    for(int d=0;d<3;++d) { r[4+d]=query.point[d]; if(have_prev) r[7+d]=(*prev)[3*size_t(query.node)+d]; }
                    r[10]=query.entry ? 1. : 0.; if(query.entry) for(int d=0;d<3;++d) r[11+d]=(*query.entry)[d];
                    r[14]=use ? 1. : 0.; r[15]=double(query.previous); r[16]=previous<L ? 1. : 0.;
                    r[17]=std::find(geometry.active.begin(),geometry.active.end(),query.previous)!=geometry.active.end() ? 1. : 0.;
                    r[18]=query.engaged ? 1. : 0.; r[19]=query.physical_custody ? 1. : 0.;
                    r[20]=double(nf); r[21]=double(L); r[22]=double(finite); r[23]=double(pruned); r[24]=double(nonfinite);
                    r[25]=double(ineligible); r[26]=double(rejected);
                    r[27]=e<L ? double(lanes[e].candidate.face) : -1.; r[28]=d2e;
                    r[29]=std::isfinite(d2k) ? double(lanes[k].candidate.face) : -1.; r[30]=d2k;
                    r[31]=std::isfinite(d2b0) ? double(lanes[best[0]].candidate.face) : -1.; r[32]=d2b0;
                    r[33]=previous<L ? wl[previous].raw : NAN;
                    r[34]=previous<L ? double(lanes[previous].rejected && std::isfinite(wl[previous].raw)) : -1.;
                    r[35]=double(lanes[chosen].candidate.face); r[36]=d2w; r[37]=chosen_gap; r[38]=double(reason);
                    r[39]=feature_choice ? 1. : 0.;
                    r[40]=double(final_face); if(fin) { r[41]=fin->gap; r[42]=fin->dip; }
                    r[43]=was_replaced ? 1. : 0.; r[44]=was_flipped ? 1. : 0.;
                    r[45]=double(ties); r[46]=previous<L && lanes[previous].candidate.d2==d2w ? 1. : 0.;
                    for(int v=0;v<4;++v) r[47+v]=blocked && size_t(v)<wl[e].blocker.patch.size() ? double(wl[e].blocker.patch[size_t(v)]) : -1.;
                    if(blocked) { r[51]=wl[e].blocker.other2; r[52]=witness->dead_blocker(wl[e].blocker.patch) ? 1. : 0.;
                                  r[53]=wl[e].blocker.allowance; } else r[52]=-1.;
                    r[54]=aabb; r[55]=pruned_lower; r[56]=double(cert);
                    r[57]=membership ? double(membership->hull_contains(query.point.data())) : -1.;
                    // e, k, w, best[0] and the previous lane first (distinct, non-pruned), then index order; <= 64
                    std::vector<size_t> order; std::vector<unsigned char> taken(L,0);
                    for(size_t j:{e,size_t(k),chosen,size_t(best[0]),previous})
                        if(j<L && !taken[j] && wl[j].status!=LANE_PRUNED) { taken[j]=1; order.push_back(j); }
                    for(size_t j=0;j<L;++j) if(!taken[j] && wl[j].status!=LANE_PRUNED) order.push_back(j);
                    const size_t written=order.size();
                    for(size_t q=0;q<std::min(written,WITNESS_LANES_PER_EVENT);++q) {
                        const size_t j=order[q];
                        const auto& l=wl[j]; const auto& c=lanes[j].candidate;
                        const bool ok=std::isfinite(l.raw);
                        std::array<double,WITNESS_LANE> a;
                        a.fill(NAN);
                        a[0]=witness->step; a[1]=double(query.node); a[2]=double(c.face); a[3]=double(l.status);
                        if(bounded) a[4]=lower[j];
                        a[5]=l.raw; if(ok) { a[6]=c.gap; if(query.entry) a[7]=dot3_fresh(c.normal,*query.entry); }
                        a[8]=lanes[j].rejected && ok ? 1. : 0.; a[9]=l.was_flagged ? 1. : 0.; a[10]=ok && shared_feature(c.weights) ? 1. : 0.;
                        if(ok && c.xieta) { a[11]=(*c.xieta)[0]; a[12]=(*c.xieta)[1]; }
                        if(l.has_blocker) { a[13]=l.blocker.other2; a[14]=witness->dead_blocker(l.blocker.patch) ? 1. : 0.; }
                        else a[14]=-1.;
                        witness->lane.insert(witness->lane.end(),a.begin(),a.end());
                    }
                    r[58]=double(written>WITNESS_LANES_PER_EVENT ? written-WITNESS_LANES_PER_EVENT : 0);
                    witness->select.insert(witness->select.end(),r.begin(),r.end());
                }
                if(fin) { witness->sel.push_back(double(query.node)); witness->sel.push_back(double(final_face)); witness->sel.push_back(fin->d2); }
            }
            if(result) out.candidates.push_back(std::move(result->candidate));
        }
    }
    return out;
}
} // namespace ck
