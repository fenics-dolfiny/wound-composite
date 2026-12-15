// Native transaction composition. Inputs, history and outputs are native;
// geometry/transport frontends can supply an already tracked compact view.
#pragma once
#include <cstdint>
#include "selection.hpp"
#include "preparation.hpp"
#include "reverse.hpp"
#include <chrono>
#include <cstring>
#include <string>
#include <memory>

namespace ck {
struct OperatorDirection {
    ContactDirection law;
    std::optional<ForwardSearchInput> search;
    const ForwardSelection* tracked=nullptr;
    std::optional<ForwardOwnerInput> owner=std::nullopt;
    std::optional<ForwardCertificateInput> certificate=std::nullopt;
    std::optional<ReverseInput> reverse;
    std::shared_ptr<const FeatureTopology> feature_topology;
    std::vector<Node> feature_indices;
    std::vector<Node> selected_of;               // physical feature face -> selected index (-1: not selected)
    FeatureEvidence features;
    std::optional<MembershipIndex> membership;   // the master's live cells; kept for the law's record
};
struct OperatorResult {
    ContactResult law;
    std::vector<std::pair<Node,V3>> exposed_requests;
    std::vector<Node> exposed_active;
    bool searched=false;
    std::array<Node,8> forward_counts{};
    CpStats passive_search;
    bool recall_warned=false;
    std::vector<std::pair<std::string,std::string>> warnings;
    std::optional<ForwardOwnerEvidence> forward_owner;
    std::optional<ContactDampingWork> endpoint;
    std::optional<ForwardOwnerEvidence> reverse_owner;
    std::array<Node,3> reverse_filter{};
    Node reverse_active=0;
    std::optional<std::array<Node,2>> membership;   // the grazing candidates tested, those admitted
    std::optional<std::array<Node,8>> inside_nearest;   // the inside-nearest rule's counters
    // the certified classification's counters of the evaluation: INSIDE / OUTSIDE / INDETERMINATE answers, the
    // INDETERMINATE ones by cause (invalid cell, band, budget), invalid cells, the most boxes of one cell query
    std::optional<std::array<std::int64_t,9>> membership_classified;
    // record rows of a live witness call: 'select', 'lane',
    // 'motion' (its floor-cell column filled by the Python wrapper) and 'sel'
    std::vector<double> witness_select,witness_lane,witness_motion,witness_sel,witness_active,witness_query;
    // the forward query decision: searched, outside the envelope without history, kept only by history, searched
    // below the reference world-z cutoff
    std::array<Node,4> forward_query{};
    // the reason-1 shadow faces (masked by validity while live: selected face indices) of each physical pass and
    // the cells the reverse membership evaluated (row, valid): operator.py computes the live invalid cells and the preparation cache
    std::vector<std::int64_t> rim_masked_forward,rim_masked_reverse;
};
// Scratch has no physical authority and is not copied by snapshots. Every
// geometry row is overwritten before use, including after topology changes.
struct OperatorWorkspace {
    std::unique_ptr<double[]> centers,normals,edges;
    std::unique_ptr<bool[]> eroded,inverted,footprint;
    size_t capacity=0,allocations=0;
    CertificateCache certificates;   // verdict reuse across evaluations of one immutable table set
    LazyCertificate certifier;       // certificates on demand within one evaluation
    // Stage clocks (seconds, accumulated): preparation, owner (geometry + certificate), search, law,
    // endpoint; then the owner's parts: geometry, cell verdicts (with reuse checks), face verdicts.
    std::array<double,12> clocks{};   // 8: path/expire, 9: bookkeeping, 10: cell loop
    ForwardOwnerOutput owner_fields(size_t faces) {
        if(faces>capacity) {
            centers.reset(new double[3*faces]); normals.reset(new double[3*faces]); edges.reset(new double[faces]);
            eroded.reset(new bool[faces]); inverted.reset(new bool[faces]); footprint.reset(new bool[faces]);
            capacity=faces; ++allocations;
        }
        return {centers.get(),normals.get(),edges.get(),eroded.get(),inverted.get(),footprint.get()};
    }
};
template<bool local_balance=true>
inline OperatorResult evaluate_operator(ContactHistory& history,const ContactParameters& parameters,
        const double* coordinates,const double* velocity,const double* displacement,const double* mass,
        size_t nodes,std::vector<OperatorDirection>& directions,OperatorWorkspace* workspace=nullptr,
        const ContactPreparationInputs* preparation=nullptr,const MaterialRemovalView* removed_material=nullptr,
        EndpointCoordinates previous_coordinates={}) {
    if(!previous_coordinates.data && preparation && preparation->endpoint && history.previous_coordinates &&
       history.previous_coordinates->size()!=3*nodes)
        throw std::invalid_argument("incompatible completed contact endpoint");
    OperatorResult out;
    OperatorWorkspace temporary;
    LazyCertificate* lazy=nullptr;
    CpStats physical_search;
    std::optional<ContactEndpointFields> prepared;
    auto tick=[]{ return std::chrono::steady_clock::now(); };
    auto charge=[&](int slot,std::chrono::steady_clock::time_point since) {
        if(workspace) workspace->clocks[slot]+=std::chrono::duration<double>(tick()-since).count();
    };
    auto mark=tick();
    if(preparation) {
        prepared=prepare_contact(*preparation,history,nodes);
        coordinates=prepared->coordinates.data(); displacement=prepared->increment.data();
        for(auto& direction:directions) {
            if(direction.search) {
                direction.search->coordinates=coordinates;
                if(preparation->mutable_cells) {
                    direction.search->activity=prepared->activity.data(); direction.search->na=nodes;
                }
            }
            if(direction.owner) {
                direction.owner->coordinates=coordinates;
                direction.owner->bounds=prepared->bounds.data();
                if(preparation->mutable_cells) {
                    direction.owner->activity=prepared->activity.data(); direction.owner->activity_size=nodes;
                    direction.owner->has_activity=direction.owner->has_face_activity=true;
                    direction.owner->face_activity=prepared->plate_activity.data();
                    if(prepared->plate_activity.size()!=direction.owner->faces)
                        throw std::invalid_argument("contact owner activity and geometry disagree");
                }
            }
            if(direction.reverse) {
                auto& owner=direction.reverse->owner;
                owner.coordinates=coordinates;
                if(preparation->mutable_cells) {
                    owner.activity=prepared->activity.data(); owner.activity_size=nodes;
                    owner.has_activity=owner.has_face_activity=true;
                    owner.face_activity=prepared->bullet_activity.data();
                    if(prepared->bullet_activity.size()!=owner.faces) throw std::invalid_argument("reverse owner activity and geometry disagree");
                    direction.law.activity=prepared->activity;
                }
            }
            if(preparation->mutable_cells) direction.law.measures(direction.law.reverse ? prepared->plate_area : prepared->bullet_area);
            {   // the slave body's entry table and, with mutable cells, its participation
                // this step (the node measure's own set) and the retained orphans' scalar A_last.
                // the preparation's table overrides a request-borne one only when it carries normals; a request-borne
                // table has no participation and is refused with mutable cells
                auto& law=direction.law;
                const SlaveFaceShares& table=preparation->shares(law.reverse);
                if(preparation->mutable_cells && law.entries_present)
                    throw std::invalid_argument("contact: a request-borne entry table carries no participation; it is "
                                                "refused with mutable cells");
                if(table.normals_present) {
                    law.entries_present=true;
                    law.entry_shares=table.values.data(); law.entry_normals=table.normals.data();
                    law.entry_oriented=table.oriented.data(); law.entry_ptr=table.node_ptr.data();
                    law.entry_index=table.node_entries.data(); law.entry_count=table.values.size();
                    law.entry_nodes=table.node_ptr.empty() ? 0 : table.node_ptr.size()-1;
                    // (objective pair measure) a face table: current normals from its loops; else delivered rows
                    law.delivered_normals=!table.loops_present;
                    law.entry_vertices=table.vertices.data(); law.entry_faces=table.faces.data();
                    law.entry_loop_ptr=table.loops_present ? table.loop_ptr.data() : nullptr;
                    law.entry_signs=table.loops_present ? table.signs.data() : nullptr;
                    law.entry_loop_faces=table.loops_present ? table.loop_ptr.size()-1 : 0;
                }
                if(preparation->mutable_cells) {
                    const auto& part=law.reverse ? prepared->plate_part : prepared->bullet_part;
                    if(law.entries_present && part.size()!=law.entry_count)
                        throw std::invalid_argument("contact entry participation and entry table disagree");
                    law.participation=part.data(); law.participation_size=part.size();
                    const auto& kept=law.reverse ? prepared->plate_retained_area : prepared->bullet_retained_area;
                    law.retained_area=kept.data(); law.retained_size=kept.size();
                }
            }
        }
    }
    for(auto& direction:directions) {
        direction.features.coordinates=coordinates; direction.features.nv=nodes;
        if(!direction.feature_topology) continue;
        const auto& topology=*direction.feature_topology;
        const auto geometry=topology.geometry(coordinates,nodes);
        const auto star_sets=borrow_feature_star_sets(topology,direction.feature_indices);   // one lock
        direction.features.shared_stars=star_sets.first;
        direction.features.coordinates=coordinates; direction.features.nv=nodes;
        for(auto index:direction.feature_indices) {
            if(index<0 || size_t(index)>=geometry.size()) throw std::invalid_argument("invalid selected feature face");
            direction.features.loops.push_back(topology.faces[index]); direction.features.fields.push_back(geometry[index]);
        }
        // (one geometric body) the exclusion's inputs; its predicate is set once the lanes are known (the reverse
        // owner precompute, the forward certifier) -- features.py FeatureBinding.evidence(lanes) the same
        direction.features.topology=&topology; direction.features.physical=direction.feature_indices;
        direction.features.star_physical=star_sets.second;
        direction.selected_of.assign(topology.faces.size(),-1);
        for(size_t i=0;i<direction.feature_indices.size();++i) direction.selected_of[size_t(direction.feature_indices[i])]=Node(i);
    }
    // Resolve every direction before committing any pair's history, matching
    // the Python search-before-law boundary.
    for(auto& direction:directions) if(direction.search) {
        if(out.searched) throw std::invalid_argument("one forward search is allowed per contact evaluation");
        CpStats stats;
        auto input=*direction.search;
        input.features=direction.features.fields.empty() ? nullptr : &direction.features;
        if(input.features && input.feature_h!=parameters.h)
            throw std::invalid_argument("contact search and law feature radii disagree");
        input.feature_h=parameters.h;
        if(input.nv!=nodes || (nodes && std::memcmp(input.coordinates,coordinates,3*nodes*sizeof(double))!=0))
            throw std::invalid_argument("forward search and law must use the same coordinate endpoint");
        if(direction.owner) {
            // Owner reference-cell corner CSR for volume-derived birth stiffness.
            direction.law.owner_offsets=direction.owner->owner_offsets;
            direction.law.owner_vertices=direction.owner->owner_vertices;
            direction.law.owner_faces=direction.owner->faces;
            if(!direction.certificate || direction.owner->faces!=input.nf || direction.owner->vertices!=nodes)
                throw std::invalid_argument("forward geometry and search topology disagree");
            auto& scratch=workspace ? *workspace : temporary;
            auto fields=scratch.owner_fields(input.nf);
            charge(0,mark); mark=tick();
            // Complete geometry now; certificates on demand from the search and the law,
            // evidence after both (see LazyCertificate).
            lazy=&scratch.certifier;
            lazy->prepare(*direction.owner,*direction.certificate,fields,parameters.threads,
                                           workspace ? &workspace->certificates : nullptr);
            charge(1,mark); mark=tick();
            input.centers=fields.centers; input.normals=fields.normals; input.edges=fields.edges; input.eroded=fields.eroded;
            input.certifier=lazy;
            if(parameters.one_body && !direction.features.fields.empty() && direction.feature_topology) {
                if(direction.feature_indices.size()!=input.nf)
                    throw std::invalid_argument("forward feature faces and search faces disagree");
                // a selected plate face is a lane iff not eroded and not masked by its certificate (certified on
                // demand, as the search does; nts.py master_eroded |= the eager certificate, the same verdicts)
                const auto* selected_of=&direction.selected_of;
                direction.features.excluded=[selected_of,certifier=lazy](size_t g) {
                    const auto i=(*selected_of)[g];
                    return i>=0 && certifier->masked(i);             // eroded or certified invalid
                };
                // (rim rule) the shadow: every physical face that is not a lane, in physical order -- every selected
                // face certified here, as the Python lane's eager certificate (nts.py masked_out: validity on a face
                // live by activity, reason 1; eroded, reason 0); unselected physical faces, reason 2
                direction.features.shadow.clear();
                direction.features.any_excluded=false;
                direction.law.validity_masked.assign(input.nf,0);     // the carriers' validity mask
                for(size_t g=0;g<direction.selected_of.size();++g) {
                    const auto i=direction.selected_of[g];
                    if(i<0) direction.features.shadow.push_back({g,2});
                    else if(lazy->masked(i)) {      // reasons 0 / 1: exactly the faces `excluded` holds
                        direction.features.any_excluded=true;
                        direction.features.shadow.push_back({g,fields.eroded[size_t(i)] ? 0 : 1});
                        if(!fields.eroded[size_t(i)] && direction.law.carries_force) out.rim_masked_forward.push_back(std::int64_t(i));
                        if(!fields.eroded[size_t(i)] && size_t(i)<input.nf) direction.law.validity_masked[size_t(i)]=1;
                    }
                }
                direction.law.features=&direction.features;
            }
            direction.law.eroded.clear();
            direction.law.masked_face=[certifier=lazy](Node face) { return certifier->masked(face); };
            direction.law.masked_faces=input.nf;
        }
        charge(0,mark); mark=tick();
        // (nodal penalty reference) the conservative box index of the certified search: every face's CURRENT box,
        // inflated per axis by R0 = sqrt(2) h plus a scale-aware rounding margin, built at this endpoint (after any
        // deformation or rebuild); a face whose distance can beat a winner certified within R0 lies within R0 of x, so
        // its inflated box holds x. Excluded faces are filtered by `masked` and covered by the rim test (the shadow)
        std::optional<contact_spatial::AABBIndex> nodal_index;
        {
            if(direction.tracked) throw std::invalid_argument("nodal contact: no prescribed forward selection");
            const double R0=std::sqrt(2.)*parameters.h,eps=std::numeric_limits<double>::epsilon();
            std::vector<double> lo(3*input.nf),hi(3*input.nf);
            for(size_t f=0;f<input.nf;++f) {
                for(int k=0;k<3;++k) { lo[3*f+k]=INFINITY; hi[3*f+k]=-INFINITY; }
                for(auto j=input.face_offsets[f];j<input.face_offsets[f+1];++j) {
                    const auto v=input.vertices[j];
                    for(int k=0;k<3;++k) {
                        const double q=input.coordinates[3*size_t(v)+k];
                        lo[3*f+k]=std::min(lo[3*f+k],q); hi[3*f+k]=std::max(hi[3*f+k],q);
                    }
                }
                for(int k=0;k<3;++k) {
                    lo[3*f+k]-=R0+2.*eps*(std::abs(lo[3*f+k])+R0);
                    hi[3*f+k]+=R0+2.*eps*(std::abs(hi[3*f+k])+R0);
                }
            }
            nodal_index.emplace(lo.data(),hi.data(),std::int64_t(input.nf));
            input.nodal=true; input.nodal_index=&*nodal_index;
        }
        auto tracked=direction.tracked ? *direction.tracked : forward_tracked(input,stats,parameters.threads);
        auto selected=forward_fallback(input,tracked,stats,parameters.threads);
        charge(2,mark); mark=tick();
        out.forward_counts=selected.counts; out.searched=true;
        out.forward_query={Node(tracked.nodes.size()),tracked.query[0],tracked.query[1],tracked.query[2]};
        direction.law.candidates=selection_candidates(selected);
        direction.law.fw_track_reset=double(selected.counts[1]);     // the census identities' counters
        direction.law.fw_global_path=double(selected.counts[7]);
        direction.law.fw_witness=input.witness;                       // the rows only where the selection witnessed
        direction.law.fw_capture=input.capture;                       // the captured nodes' rows kept
        if(parameters.record && !parameters.speculative && direction.law.carries_force) {
            // the record's forward prepass exclusions, in the selection's own
            // order and predicates (selection.hpp forward_tracked: the activity floor, then forward_query_kept)
            auto& law=direction.law; law.record_prepass=true; law.record_slaves=input.ns;
            law.record_eroded=law.record_skipped=0; law.record_excluded.clear();
            for(size_t i=0;i<input.ns;++i) {
                const auto node=input.slaves[i];
                if(input.activity && size_t(node)<input.na && input.activity[node]<input.active_min) {
                    ++law.record_eroded; law.record_excluded.push_back({node,7});
                } else if(!forward_query_kept(input,node).kept) {     // the selection's own predicate
                    ++law.record_skipped; if(history.active_step.contains(node)) law.record_excluded.push_back({node,8});
                }
            }
        }
        if(direction.law.carries_force) for(auto& c:direction.law.candidates)
            if(const auto previous=history.face.find(c.node); previous && contact_in_grace(history,parameters,c.node)) {
                nodal_forward_custody(input,c,*previous,stats);
            }
        std::vector<Node> complete_faces;
        bool complete_faces_ready=false;
        std::optional<std::set<Node>> tangent_loaded;
        const auto loaded=[&](Node node) {
            if(!history.nodal_stiffness.contains(node)) return false;
            if(history.energy.get(node)>0. || history.force.get(node)>0.) return true;
            if(!tangent_loaded) {
                tangent_loaded.emplace();
                for(const auto& row:history.tangent_energy.rows)
                    if(row.live && row.value>0.) tangent_loaded->insert(row.key.first);
                for(const auto& row:history.tangent_force.rows) if(row.live)
                    for(const auto& entry:row.value)
                        if(entry.force[0]!=0. || entry.force[1]!=0. || entry.force[2]!=0.) {
                            tangent_loaded->insert(row.key.first); break;
                        }
            }
            return tangent_loaded->count(node)!=0;
        };
        for(auto& c:direction.law.candidates) {
            // (nodal; nts.py the same order: right after custody) a minimum not certified within R0 is not certified
            // the nearest: no selection
            if(c.node<0 || size_t(c.node)>=nodes) throw std::invalid_argument("invalid slave node");
            const V3 x{coordinates[3*c.node],coordinates[3*c.node+1],coordinates[3*c.node+2]};
            std::vector<V3> pts;
            for(double v:c.vertices) {
                const auto id=size_t(v);
                if(!(v>=0.) || id>=nodes) { pts.clear(); break; }
                pts.push_back({coordinates[3*id],coordinates[3*id+1],coordinates[3*id+2]});
            }
            if(c.face>=0 && !pts.empty() && nodal_certified(c.d2,x,pts,std::sqrt(2.)*parameters.h)) continue;
            c.face=-1;
            if(!direction.law.carries_force || history.closed.contains(c.node) ||
               !std::isfinite(parameters.h) || !(parameters.h>0.) ||
               !std::isfinite(history.nodal_stiffness.get(c.node)) || !(history.nodal_stiffness.get(c.node)>0.) ||
               !contact_in_grace(history,parameters,c.node) || !loaded(c.node)) continue;
            if(!complete_faces_ready) {
                for(size_t f=0;f<input.nf;++f) if(!input.masked(Node(f))) complete_faces.push_back(Node(f));
                complete_faces_ready=true;
            }
            ForwardSelection work;
            const Node node=c.node; const bool reset=c.reset;
            c=forward_select_node(input,node,complete_faces,false,work,stats,true);
            c.reset=reset; c.fw_fallback=true; c.full_nearest=c.face>=0;
            for(size_t j=0;j<out.forward_counts.size();++j) out.forward_counts[j]+=work.counts[j];
            if(const auto previous=history.face.find(node); previous && c.face>=0)
                nodal_forward_custody(input,c,*previous,stats);
        }
        if(!direction.features.fields.empty()) for(auto& c:direction.law.candidates) if(c.face>=0) {
            if(c.node<0 || size_t(c.node)>=nodes) throw std::invalid_argument("invalid slave node");
            V3 cp,normal; std::vector<std::int64_t> vertices;
            const bool valid=c.well_formed && pair_material_point(c.weights,c.vertices,coordinates,nodes,cp,vertices) &&
                candidate_normal(c.normal,std::initializer_list<double>{c.d2,c.gap,c.dip},normal);
            if(!valid) { c.well_formed=false; continue; }
            {
                const V3 position{coordinates[3*c.node],coordinates[3*c.node+1],coordinates[3*c.node+2]};
                if(!direction.features.shadow.empty()) {
                    // (rim rule; nts.py the same) the forward pass has no plate membership: a rim is undecided,
                    // its classification skipped (the law decides)
                    if(const auto rim=direction.features.rim_test(position,c.d2,stats)) {
                        c.rim=2; c.rim_reason=rim->second; c.rim_width=std::sqrt(c.d2)-std::sqrt(rim->first);
                        continue;
                    }
                }
                direction.features.classify(c.face,c.vertices,c.weights,
                    neg(pair_residual(vertices,c.weights,coordinates,position)),c.d2,c.gap,c.dip);
            }
        }
        merge_cp_statistics(direction.law.carries_force ? physical_search : out.passive_search,stats);
    }
    for(auto& direction:directions) if(direction.reverse) {
        auto& in=*direction.reverse;
        in.features=direction.features.fields.empty() ? nullptr : &direction.features;
        // Owner reference-cell corner CSR for volume-derived birth stiffness.
        direction.law.owner_offsets=in.owner.owner_offsets;
        direction.law.owner_vertices=in.owner.owner_vertices;
        direction.law.owner_faces=in.owner.faces;
        double bullet_top=-INF;
        const auto check=[&](Node n) { if(n<0 || size_t(n)>=nodes) throw std::invalid_argument("invalid reverse body node"); };
        for(auto n:in.slaves) check(n);
        for(auto n:in.bullet_vertices) { check(n); bullet_top=pyfloat::npmax(bullet_top,coordinates[3*n+2]); }
        auto geometry=reverse_owner_precompute(in,bullet_top,parameters.threads);
        if(parameters.one_body && in.features && direction.feature_topology) {
            // (one geometric body) the bullet faces that are not lanes (eroded or masked by validity) are no
            // blockers and no feature-normal contributors (nts.py fast_reverse_search: evidence(lanes=active) the same)
            std::vector<unsigned char> lane(direction.feature_indices.size(),0),invalid(direction.feature_indices.size(),0);
            for(auto a:geometry.active) lane.at(size_t(a))=1;
            for(auto f:geometry.masked) invalid.at(size_t(f))=1;
            // (rim rule) the shadow: every physical face that is not a lane, in physical order (nts.py the same)
            direction.features.shadow.clear();
            direction.features.any_excluded=false;
            for(size_t g=0;g<direction.selected_of.size();++g) {
                const auto i=direction.selected_of[g];
                if(i<0) direction.features.shadow.push_back({g,2});
                else if(!lane[size_t(i)]) {          // reasons 0 / 1: exactly the faces `excluded` holds
                    direction.features.any_excluded=true;
                    direction.features.shadow.push_back({g,invalid[size_t(i)] ? 1 : 0});
                }
            }
            if(direction.law.carries_force && !geometry.active.empty())   // nts.py _rev_masked (with lanes: n_bactive)
                for(auto f:geometry.masked) out.rim_masked_reverse.push_back(std::int64_t(f));
            direction.law.validity_masked.clear();                 // the carriers' validity mask (nts.py _rev_masked)
            for(auto f:geometry.masked) {
                if(f<0) continue;
                if(size_t(f)>=direction.law.validity_masked.size()) direction.law.validity_masked.resize(size_t(f)+1,0);
                direction.law.validity_masked[size_t(f)]=1;
            }
            direction.law.features=&direction.features;
            direction.features.excluded=[lane=std::move(lane),selected_of=direction.selected_of](size_t g) {
                const auto i=selected_of[g];
                return i>=0 && !lane[size_t(i)];
            };
        }
        out.reverse_owner=geometry.evidence; out.reverse_active=Node(geometry.active.size());
        direction.law.master_active=out.reverse_active; direction.law.z_threshold=geometry.zthreshold;
        direction.law.bounds_min=geometry.minimum; direction.law.bounds_max=geometry.maximum;
        std::vector<ReverseQuery> queries;
        for(auto n:in.slaves) {
            V3 point{coordinates[3*n],coordinates[3*n+1],coordinates[3*n+2]};
            // the forward query's predicate: !(z > threshold), !(x < lo) && !(x > hi) (a NaN kept)
            bool nearby=!(point[2]>geometry.zthreshold);
            for(int d=0;d<3;++d) nearby&=!(point[d]<geometry.minimum[d]) && !(point[d]>geometry.maximum[d]);
            bool keep=!(in.owner.has_activity && size_t(n)<in.owner.activity_size && in.owner.activity[n]<in.owner.threshold) &&
                (nearby || history.reverse_face.contains(n));
            if(!keep) continue;
            ReverseQuery q{n,point,std::nullopt,-1};
            for(const auto& choice:parameters.exposed_faces) if(choice.node==n) {
                if(choice.point!=point) throw std::invalid_argument("exposed boundary witness has a stale slave endpoint");
                q.exposed_face=choice.face; q.exposed_upper=choice.upper;
            }
            if(auto value=history.reverse_face.find(n)) q.previous=*value;
            if(auto value=history.reverse_normal.find(n)) q.entry=*value;
            if(auto face=history.face.find(n)) {
                q.physical_custody=q.previous>=0 && *face==q.previous && contact_in_grace(history,parameters,n);
                q.engaged=true;
            }
            queries.push_back(q);
        }
        // the master body's live cells: the body-membership admission inside the selection;
        // held by the direction so that the law's record reads the same index (its inside flag)
        auto& membership=direction.membership;
        membership.reset();
        if(in.membership) membership.emplace(*in.membership,coordinates,nodes);
        // (selection witness) live calls of a witness run only, the physical direction: rows, no decision
        std::optional<ReverseWitness> witness;
        if(parameters.record && !parameters.speculative && direction.law.carries_force) {
            witness.emplace(); witness->step=double(parameters.step);
            witness->previous=history.previous_coordinates ? &*history.previous_coordinates : nullptr;
        }
        in.policy.nodal=true;      // (nodal penalty reference) the nearest lane, reverse.hpp
        CpStats stats; auto selection=reverse_select(geometry,queries,in.policy,stats,false,in.reset,membership ? &*membership : nullptr,
                                                     witness ? &*witness : nullptr);
        for(const auto& c:selection.candidates)
            if(c.face>=0 && c.flipped && tangent_detail::strict_interior_chart(c.weights,c.xieta)) {
                if(parameters.exposed_retry) throw std::runtime_error("certified exposed boundary still contradicts its material side");
                out.exposed_requests.emplace_back(c.node,V3{coordinates[3*c.node],coordinates[3*c.node+1],coordinates[3*c.node+2]});
            }
        if(!out.exposed_requests.empty()) out.exposed_active=geometry.active;
        if(witness) {
            double moved=NAN;
            if(witness->previous && witness->previous->size()==3*nodes) {
                moved=-INF;
                for(const auto& loop:geometry.vertices) for(auto v:loop) {
                    const double dx=coordinates[3*v]-(*witness->previous)[3*size_t(v)];
                    const double dy=coordinates[3*v+1]-(*witness->previous)[3*size_t(v)+1];
                    const double dz=coordinates[3*v+2]-(*witness->previous)[3*size_t(v)+2];
                    moved=pyfloat::npmax(moved,std::sqrt(dx*dx+dy*dy+dz*dz));
                }
                if(geometry.vertices.empty()) moved=NAN;
            }
            const std::array<double,WITNESS_MOTION> row{double(parameters.step),1.,moved,double(geometry.active.size()),NAN,
                                                        double(witness->dead),witness_signature(geometry.vertices)};
            out.witness_motion.insert(out.witness_motion.end(),row.begin(),row.end());
            out.witness_select=std::move(witness->select); out.witness_lane=std::move(witness->lane);
            out.witness_sel=std::move(witness->sel); out.witness_query=std::move(witness->query);
            for(auto f:geometry.active) out.witness_active.push_back(double(f));   // the active master faces (replay)
        }
        if(membership) { out.membership=selection.membership; out.inside_nearest=selection.inside; }
        direction.law.membership=membership ? &*membership : nullptr;
        // Law observes every plate slave, including erosion exclusions, just
        // as the Python reference. Search exclusions are represented by absent faces.
        std::map<Node,ContactCandidate> selected;
        for(auto& c:selection.candidates) selected.emplace(c.node,std::move(c));
        direction.law.candidates.clear();
        for(auto n:in.slaves) { auto at=selected.find(n); if(at!=selected.end()) direction.law.candidates.push_back(std::move(at->second));
            else { ContactCandidate c; c.node=n; direction.law.candidates.push_back(c); } }
        out.reverse_filter=in.filter;
        for(size_t i=0;i<3;++i) out.reverse_filter[i]+=selection.filter[i];
        merge_cp_statistics(direction.law.carries_force ? physical_search : out.passive_search,stats);
    }
    if(!out.exposed_requests.empty()) return out; // No law, force, endpoint or history publication.
    charge(0,mark); mark=tick();
    if(!previous_coordinates.data && preparation && preparation->endpoint) {
        if(history.previous_coordinates) {
            previous_coordinates={history.previous_coordinates->data(),3};
        } else previous_coordinates={coordinates,3};
    }
    ContactExecution engine(history,parameters,coordinates,velocity,displacement,mass,nodes,false,previous_coordinates);
    if(removed_material) engine.material_removal(*removed_material);
    if(preparation && preparation->deletion && preparation->cells) {     // the deletion lane's cells
        DeletionView view; view.valid=true; view.n_el=preparation->cell_count;
        view.offsets=preparation->deletion_offsets.data(); view.vertices=preparation->deletion_vertices.data();
        view.body=preparation->deletion_body.data(); view.node_body=preparation->deletion_node_body.data();
        view.activity=preparation->cells;
        view.deleted.assign(view.n_el,0);
        for(auto c:preparation->deletion_deleted) view.deleted[size_t(c)]=1;
        engine.deletion_view(std::move(view));
    }
    for(const auto& direction:directions) engine.direction(direction.law);
    out.law=engine.finish<local_balance>();
    for(const auto& direction:directions) if(direction.membership) {
        const auto& m=*direction.membership;
        out.membership_classified=std::array<std::int64_t,9>{m.classified[0],m.classified[1],m.classified[2],m.indeterminate_cause[0],
            m.indeterminate_cause[1],m.indeterminate_cause[2],m.invalid_cells,m.boxes_max,m.boxes_total};
    }
    if(lazy) out.forward_owner=lazy->evidence();
    charge(3,mark); mark=tick();
    if(preparation && preparation->endpoint)
        out.endpoint=finish_contact_endpoint(history,*preparation,*prepared,out.law.force,out.law.history_force,parameters.reduction_block);
    charge(4,mark);
    merge_cp_statistics(out.law.cp,physical_search);
    out.recall_warned=parameters.recall_warned;
    if(parameters.check_recall && parameters.previous_step==parameters.step && !parameters.recall_warned) {
        out.recall_warned=true;
        out.warnings.emplace_back("CONTACT_REPEAT_EVALUATION",
            "WARNING: compute_node_to_segment_contact called twice in one step — "
            "engagement, slip and energy transfers are per-call and will double-advance.");
    }
    return out;
}
} // namespace ck
