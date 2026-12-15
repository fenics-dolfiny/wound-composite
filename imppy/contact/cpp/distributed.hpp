// Native distributed contact controller. MPI runtime/publication adapters are
// separate; all intermediate support, numbering, geometry and law state here
// stays in C++. Configuration is supplied explicitly by the contact owner.
#pragma once
#include "search_protocol.hpp"
#include "operator.hpp"
#include "distributed_accounting.hpp"
#include "reverse_protocol.hpp"
#include "distributed_volume.hpp"
#include "nodal_domain.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <unordered_set>

namespace ck {
struct DistributedContactPolicy {
    double active_min=0.,quad_epsilon=0.;
    int query_batch=256,peer_window=4;
    bool mutable_surface=false;
    bool reverse=false;
    ReversePolicy reverse_policy;
    double feature_h=0.;
};
struct DistributedContactInputs {
    Ids mesh_nodes,mesh_hosts,plate_rows,bullet_rows,slave_nodes,slave_hosts;
    std::vector<unsigned char> owned;
    std::vector<double> reference,slave_reference,slave_areas;
    std::vector<ContactFaceRecord> faces;
    Ids feature_nodes,feature_hosts;
    std::vector<double> feature_reference;
    std::vector<FeatureLoop> feature_loops;
    Ids feature_faces,feature_face_hosts;
    Ids feature_owner_of;                            // (owner-paired topology) parallel to feature_loops, or empty
    bool has_features=false;
    Node generation=1;
    std::shared_ptr<const DistributedNodalVolume> nodal_volume;
    std::shared_ptr<const NodalDomainTopology> nodal_domain;
    // Generation-local physical owners, including BOTH bodies. The master
    // domain below governs side queries, not proof of a slave-only deletion.
    Ids material_cells;
    std::vector<unsigned char> material_live;
    // the slaves' entry tables in slave_nodes order: CSR
    // Entry CSR: reference shares, normals (3 each), orientation kinds and
    // loop/frame support. Missing tables cannot establish nodal support.
    bool has_entries=false;
    Ids slave_entry_offsets{0};
    std::vector<double> slave_entry_shares,slave_entry_normals;
    std::vector<unsigned char> slave_entry_oriented;
    Ids slave_entry_faces,slave_loop_offsets{0},slave_loop_vertices,slave_support_nodes,slave_support_hosts;
    std::vector<signed char> slave_entry_signs;
    std::vector<double> slave_support_reference;
};
// An in-place controller update replaces only the named groups below. The
// mesh group (nodes, hosts, ownership, reference, body rows, material cells)
// stays fixed on that path; a changed mesh requires a full rebuild.
struct ControllerUpdateGroups {
    bool faces=false,slaves=false,entries=false,features=false,volume=false,domain=false,live=false;
};
struct NativeCompactView {
    Ids nodes,hosts,face_offsets{0},vertices,ring_offsets{0},ring_faces,slaves;
    IndexMap node_of,face_of;
    std::vector<ContactFaceRecord> faces;
    std::vector<double> reference,areas,activity;
    // the slaves' entry tables per VIEW row (CSR over every view node; non-slave rows empty)
    bool has_entries=false;
    Ids entry_ptr,entry_index;
    std::vector<double> entry_shares;
    std::vector<unsigned char> entry_oriented;
    Ids entry_faces,entry_loop_offsets{0},entry_loop_vertices;
    std::vector<signed char> entry_signs;
    Ids neighbor_offsets{0},neighbor_indices;
    std::map<Node,ContactNodeRecord> metadata;
    std::shared_ptr<const CompactNodalVolume> volume;
    // Views are immutable once built and reused by content: the generation identifies
    // one built view across evaluations, so a caller that already holds its nodes, faces
    // and metadata is not sent them again (a process-wide counter, never reused).
    uint64_t generation=0;
    static std::shared_ptr<NativeCompactView> build(const NativeSearchResult& support,
            const std::map<Node,ContactNodeRecord>& metadata,const DistributedContactInputs& inputs,bool mutable_surface) {
        static std::atomic<uint64_t> generations{0};
        auto view=std::make_shared<NativeCompactView>();
        view->generation=++generations;
        view->faces=support.faces; view->metadata=metadata;
        for(size_t i=0;i<inputs.slave_support_nodes.size();++i) {
            const auto at=metadata.find(inputs.slave_support_nodes[i]);
            if(at==metadata.end() || at->second.host!=inputs.slave_support_hosts[i] ||
               std::memcmp(at->second.reference.data(),inputs.slave_support_reference.data()+3*i,3*sizeof(double)))
                throw std::invalid_argument("contact slave face support conflicts with canonical vertex ownership/reference");
        }
        for(const auto& node:metadata) {
            view->node_of.emplace(node.first,Node(view->nodes.size()));
            view->nodes.push_back(node.first); view->hosts.push_back(node.second.host);
            view->reference.insert(view->reference.end(),node.second.reference.begin(),node.second.reference.end());
        }
        for(size_t i=0;i<view->faces.size();++i)
            if(!view->face_of.emplace(view->faces[i].number,Node(i)).second)
                throw std::invalid_argument("duplicate face identity in compact contact support");
        for(size_t i=0;i<view->faces.size();++i) {
            const auto& face=view->faces[i];
            for(auto node:face.vertices) view->vertices.push_back(view->node_of.at(node));
            view->face_offsets.push_back(Node(view->vertices.size()));
            std::set<Node> neighbors;
            for(auto number:face.neighbors) {
                auto at=view->face_of.find(number); if(at!=view->face_of.end()) neighbors.insert(at->second);
            }
            view->neighbor_indices.insert(view->neighbor_indices.end(),neighbors.begin(),neighbors.end());
            view->neighbor_offsets.push_back(Node(view->neighbor_indices.size()));
            view->ring_faces.push_back(Node(i));
            view->ring_faces.insert(view->ring_faces.end(),neighbors.begin(),neighbors.end());
            view->ring_offsets.push_back(Node(view->ring_faces.size()));
        }
        view->areas.assign(view->nodes.size(),0.);
        if(mutable_surface) view->activity.assign(view->nodes.size(),0.);
        for(size_t i=0;i<inputs.slave_nodes.size();++i) {
            const auto row=view->node_of.at(inputs.slave_nodes[i]); view->slaves.push_back(row);
            view->areas[row]=inputs.slave_areas[i];
            if(mutable_surface) view->activity[row]=double(inputs.slave_areas[i]>0.);
        }
        view->has_entries=inputs.has_entries;
        if(inputs.has_entries) {   // re-index the slaves' entries by view row, each row's entries in order
            if(inputs.slave_entry_offsets.size()!=inputs.slave_nodes.size()+1)
                throw std::invalid_argument("contact slave entry table and slaves disagree");
            // Unique face loops are immutable and projected only on a new view.
            for(size_t f=0;f+1<inputs.slave_loop_offsets.size();++f) {
                for(Node j=inputs.slave_loop_offsets[f];j<inputs.slave_loop_offsets[f+1];++j)
                    view->entry_loop_vertices.push_back(view->node_of.at(inputs.slave_loop_vertices.at(size_t(j))));
                view->entry_loop_offsets.push_back(Node(view->entry_loop_vertices.size()));
            }
            std::vector<Node> slave_of(view->nodes.size(),-1);
            for(size_t i=0;i<inputs.slave_nodes.size();++i) slave_of[size_t(view->node_of.at(inputs.slave_nodes[i]))]=Node(i);
            view->entry_ptr.assign(view->nodes.size()+1,0);
            for(size_t row=0;row<view->nodes.size();++row) {
                view->entry_ptr[row+1]=view->entry_ptr[row];
                const auto i=slave_of[row];
                if(i<0) continue;
                for(auto k=inputs.slave_entry_offsets[size_t(i)];k<inputs.slave_entry_offsets[size_t(i)+1];++k) {
                    view->entry_index.push_back(Node(view->entry_shares.size()));
                    view->entry_shares.push_back(inputs.slave_entry_shares.at(size_t(k)));
                    view->entry_oriented.push_back(inputs.slave_entry_oriented.at(size_t(k)));
                    view->entry_faces.push_back(inputs.slave_entry_faces.at(size_t(k)));
                    view->entry_signs.push_back(inputs.slave_entry_signs.at(size_t(k)));
                    ++view->entry_ptr[row+1];
                }
            }
        }
        if(inputs.nodal_volume) view->volume=CompactNodalVolume::build(inputs.nodal_volume,view->nodes,view->faces,view->node_of);
        return view;
    }
    // the view's entry table into a law direction (no participation: the custodian delivered the
    // participating entries; retained orphans are unoriented entries)
    void entries_into(ContactDirection& law,const std::vector<double>& current_normals) const {
        law.entries_present=has_entries;
        if(!has_entries) return;
        if(!volume && current_normals.size()!=3*entry_shares.size())
            throw std::invalid_argument("contact current slave normals were not prepared for this compact endpoint");
        law.entry_shares=entry_shares.data(); law.entry_normals=volume ? nullptr : current_normals.data();
        law.entry_oriented=entry_oriented.data();
        law.entry_ptr=entry_ptr.data(); law.entry_index=entry_index.data();
        law.entry_nodes=entry_ptr.empty() ? 0 : entry_ptr.size()-1; law.entry_count=entry_shares.size();
        // Nodal volume contact uses the original loop/frame and share rows
        // below; it does not consume projected entry-normal rows.
        law.delivered_normals=!volume;  // a no-volume consumer still receives current normals
        law.entry_faces=entry_faces.data(); law.entry_signs=entry_signs.data();
        law.entry_loop_ptr=entry_loop_offsets.data(); law.entry_vertices=entry_loop_vertices.data();
        law.entry_loop_faces=entry_loop_offsets.size()-1;
    }
    bool matches(const NativeSearchResult& support,const std::map<Node,ContactNodeRecord>& next,
                 const std::shared_ptr<const DistributedNodalVolume>& source) const {
        if(bool(volume)!=bool(source) || (volume && volume->source!=source)) return false;
        if(faces.size()!=support.faces.size() || metadata.size()!=next.size()) return false;
        for(size_t i=0;i<faces.size();++i) if(!same_contact_face(faces[i],support.faces[i])) return false;
        auto old=metadata.begin();
        for(const auto& node:next) {
            if(old->first!=node.first || old->second.host!=node.second.host ||
               std::memcmp(old->second.reference.data(),node.second.reference.data(),3*sizeof(double))) return false;
            ++old;
        }
        return true;
    }
};
struct NativeCompactFields {
    std::vector<double> rows,coordinates,velocity,increment,mass;
    std::vector<double> entry_normals;
    std::vector<V3> entry_face_normals,entry_loop_scratch;
    bool entry_normals_ready=false;
    void prepare(const NativeCompactView& view,const NativeSearchResult& support,bool feature_mode,
                 bool reply_geometry=true) {
        const auto n=view.nodes.size();
        if(rows.size()!=10*n) throw std::invalid_argument("incompatible native compact endpoint fields");
        coordinates.resize(3*n); velocity.resize(3*n); increment.resize(3*n); mass.resize(n);
        for(size_t i=0;i<n;++i) {
            mass[i]=rows[10*i+6];
            for(size_t d=0;d<3;++d) {
                coordinates[3*i+d]=view.reference[3*i+d]+rows[10*i+d];
                velocity[d*n+i]=rows[10*i+3+d];
                increment[3*i+d]=coordinates[3*i+d]-rows[10*i+7+d];
                if(!std::isfinite(increment[3*i+d])) throw NonfiniteContactDisplacement();
            }
        }
        // Nodal volume contact consumes the original slave loops directly,
        // without an entry-normal projected measure. Keep the
        // current-normal producer for the no-volume compact consumer.
        // prepare can run again after a fallback expands the same endpoint's
        // master support. Slave loops and their physical coordinates are the
        // same, so their normal rows are computed only once in this call.
        if(!view.volume && !entry_normals_ready) {
        entry_face_normals.resize(view.entry_loop_offsets.size()-1);
        entry_loop_scratch.reserve(4);
        for(size_t f=0;f<entry_face_normals.size();++f) {
            entry_loop_scratch.clear();
            for(Node j=view.entry_loop_offsets[f];j<view.entry_loop_offsets[f+1];++j) {
                const Node v=view.entry_loop_vertices.at(size_t(j));
                entry_loop_scratch.push_back({coordinates[3*size_t(v)],coordinates[3*size_t(v)+1],coordinates[3*size_t(v)+2]});
            }
            // Collapsed oriented faces scatter ZERO, preserving their kind.
            if(!polygon_normal_newell_checked(entry_loop_scratch,entry_face_normals[f])) entry_face_normals[f]={0.,0.,0.};
        }
        entry_normals.assign(3*view.entry_shares.size(),0.);
        for(size_t e=0;e<view.entry_shares.size();++e) if(view.entry_oriented[e]) {
            const auto face=view.entry_faces.at(e);
            if(face<0 || size_t(face)>=entry_face_normals.size())
                throw std::invalid_argument("oriented contact slave entry has no current face support");
            auto normal=entry_face_normals[size_t(face)];
            if(view.entry_signs[e]<0) normal=neg(normal);
            std::copy(normal.begin(),normal.end(),entry_normals.begin()+3*e);
        }
        entry_normals_ready=true;
        }
        // Selection is complete on the physical owners. Validate its compact
        // support without rebuilding the unused requester-side search fields.
        for(const auto& face:view.faces) {
            if(reply_geometry) {
                const auto& g=support.geometry.at(face.number);
                if(g.has_features!=feature_mode) throw std::invalid_argument("incomplete compact feature evidence");
            }
            if(feature_mode) {
                for(auto node:face.vertices) (void)view.node_of.at(node);
                for(const auto& patch:face.feature_support)
                    for(auto node:patch) (void)view.node_of.at(node);
            }
        }
        for(auto node:view.nodes) {
            auto found=support.candidates.find(node);
            if(found!=support.candidates.end()) for(auto face:found->second) (void)view.face_of.at(face);
        }
    }
};
struct NativeHistoryNeed { std::set<Node> faces,nodes,mandatory; };
inline NativeHistoryNeed distributed_history_need(const ContactHistory& history,const NativeCompactView* view) {
    auto support=history_support(history);
    auto tracked=tracked_pairs(history);
    if(!view) {
        if(!support.first.empty() || !support.second.empty() || !tracked.empty())
            throw std::invalid_argument("native contact history has no distributed numbering");
        return {};
    }
    NativeHistoryNeed result;
    for(const auto& pair:tracked) {
        support.first.insert(pair.second); support.second.insert(pair.first);
        const auto& face=view->faces.at(size_t(pair.second));
        result.faces.insert(face.neighbors.begin(),face.neighbors.end());
    }
    if(history.previous_damping) {
        if(history.previous_damping->size()!=3*view->nodes.size())
            throw std::invalid_argument("native contact damper support layout differs");
        const auto damped=damped_support(history);
        support.second.insert(damped.begin(),damped.end());
    }
    for(auto f:support.first) result.mandatory.insert(view->faces.at(size_t(f)).number);
    result.faces.insert(result.mandatory.begin(),result.mandatory.end());
    for(auto n:support.second) result.nodes.insert(view->nodes.at(size_t(n)));
    return result;
}
struct NativeDistributedCounters {
    Node calls=0,tracked_calls=0,fallback_calls=0,history_refreshes=0,history_geometry_bytes=0;
    Node compact_builds=0,compact_reuses=0,compact_field_prepares=0,ghost_faces_peak=0,ghost_vertices_peak=0,active_peak=0,local_active=0;
    double search_seconds=0.,exchange_seconds=0.,law_seconds=0.,assembly_seconds=0.;
    // compute-only seconds of this rank's own work, charged around
    // the two local kernels alone -- the tracked selection and the law -- with no
    // collective inside: the stage seconds above end in exchanges and phase
    // agreements, so they are wall time that every rank reports alike; these two
    // tell which rank the critical path belongs to.
    double tracked_compute_seconds=0.,law_compute_seconds=0.;
    // the other local work of the transaction, per rank, no collective inside:
    double precompute_seconds=0.,compact_seconds=0.,fields_seconds=0.,retain_seconds=0.;
    // the rest of the owner-geometry phase, per rank, no collective inside: the owner features
    // (forward and reverse), the retained history support with its route decision, the slave field buffers
    double features_seconds=0.,history_prepare_seconds=0.,slave_prepare_seconds=0.;
    // candidates handed to the law engine (summed over evaluations); the engine's own
    // stage seconds live in the operator workspace's clocks (selection/features, engine, endpoint)
    Node law_candidates=0;
};
inline double elapsed_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
}
struct ContactPhaseClock {
    using Clock=std::chrono::steady_clock;
    Clock::time_point previous=Clock::now();
    void charge(double& seconds) {
        const auto now=Clock::now(); seconds+=std::chrono::duration<double>(now-previous).count(); previous=now;
    }
};
struct NativeDistributedResult {
    bool needs_exposed_boundary=false;
    std::vector<std::pair<Node,V3>> exposed_requests;
    OperatorResult local;
    ForwardOwnerEvidence owner;
    Ids owner_rows;
    std::vector<double> owner_values;
    size_t width=9;
    std::shared_ptr<const NativeCompactView> view;
    DistributedContactEvidence evidence;
    ContactAccountingHistory accounting;
    std::vector<double> next_coordinates;
    std::shared_ptr<const std::vector<double>> completed_coordinates;
};
class NativeDistributedContact {
    std::shared_ptr<ContactCommunication> comm;
    std::shared_ptr<const DistributedContactInputs> inputs;
    // Functional membership only; exact original body rows remain in inputs
    // for lifecycle custody. Share one derived index across speculative forks.
    std::shared_ptr<const Ids> bullet_membership;
    DistributedContactPolicy policy;
    std::shared_ptr<const IndexMap> local_of,face_of;
    std::shared_ptr<const std::vector<unsigned char>> owned,face_owned;
    std::map<Node,ContactNodeRecord> owner_metadata;
    std::vector<ContactFaceRecord> owner_faces;
    // the owner faces and metadata exactly as construction leaves them. The working copies above are
    // rewritten by every evaluation (compute_owner_features), so an update copies these, never the working ones.
    struct OwnerTables { std::vector<ContactFaceRecord> faces; std::map<Node,ContactNodeRecord> metadata; };
    std::shared_ptr<const OwnerTables> owner_tables;
    // the nodes with a non-zero damping force at the last completed evaluation (global ids), captured
    // before previous_damping is reset (MPI damping lives in the owner endpoint): part of the held support, as
    // state.py history_support's damping channel in serial and in the Python distributed layer
    std::set<Node> damped_held;
    void capture_damped(const ContactHistory& history,const NativeCompactView& v) {
        damped_held.clear();
        if(!history.previous_damping) return;
        if(history.previous_damping->size()!=3*v.nodes.size())
            throw std::invalid_argument("native contact damper support layout differs");
        for(auto i:damped_support(history)) damped_held.insert(v.nodes.at(size_t(i)));
    }
    NativePeerExchange reverse_peers;
    NativePeerExchange domain_peers;
    ReverseSearchCache reverse_cache;
    ReverseSearchWorkspace reverse_workspace;
    NodalDomainFields nodal_fields;
    std::unique_ptr<NativeOwnerExchange> slave_exchange,history_exchange,ghost_exchange,face_exchange,return_exchange;
    std::unique_ptr<NativeOwnerExchange> feature_exchange;
    std::unique_ptr<NativeOwnerExchange> feature_face_exchange;
    std::vector<double> feature_flags;
    std::shared_ptr<const std::vector<std::vector<size_t>>> feature_star_indices;
    std::shared_ptr<const FeatureTopology> feature_topology;
    std::vector<FeatureFields> feature_rows;                  // geometry_into's rows, reused per step
    FeatureTopology::GeometryScratch feature_scratch;         // its corners and angles
    std::vector<ContactFaceFields> owner_geometry_buffer;     // the owner-geometry phase's records, reused per step
    std::vector<double> geometry_rows_buffer;                 // and their packed rows
    std::vector<size_t> feature_indices;
    std::vector<FeatureLoop> feature_targets;
    std::shared_ptr<const FeatureStars> feature_support;
    // the per-face reorder of the topology's feature rows into the owner
    // face's vertex order, resolved once at the feature build, the owner faces' local loops,
    // and the evidence object itself: its loops, anchors and stars are set once, only its fields
    // and coordinates change per step.
    struct FeatureReorder { size_t k=0,kprev=0; bool reversed=false; };
    std::vector<std::array<FeatureReorder,4>> feature_reorder;
    std::vector<FeatureLoop> feature_local_loops;
    FeatureEvidence feature_evidence;
    OperatorWorkspace owner_workspace;
    std::vector<std::shared_ptr<const NativeCompactView>> views;
    std::shared_ptr<const NativeCompactView> current;
    std::shared_ptr<const std::vector<double>> previous_coordinates;
    struct RemovedDomain {
        std::shared_ptr<const DistributedContactInputs> before;
        bool compatible=false,removed=false,master_removed=false;
    };
    // A rebound exists only inside the boundary's staged evaluation. Keep its
    // immutable old owned cells until accepted publication, not in pair history.
    std::optional<RemovedDomain> removed_domain;
    static RemovedDomain removal_transition(const std::shared_ptr<const DistributedContactInputs>& before,
            const std::shared_ptr<const DistributedContactInputs>& after,bool same_role) {
        RemovedDomain event{before};
        if(!same_role || !before->nodal_domain || !after->nodal_domain ||
           before->mesh_nodes!=after->mesh_nodes || before->mesh_hosts!=after->mesh_hosts ||
           before->owned!=after->owned || before->reference!=after->reference ||
           before->plate_rows!=after->plate_rows || before->bullet_rows!=after->bullet_rows ||
           before->material_cells!=after->material_cells) return event;
        for(size_t e=0;e<before->material_live.size();++e) {
            if(after->material_live[e]>before->material_live[e]) return event;
            event.removed=event.removed || before->material_live[e]>after->material_live[e];
        }
        const auto& old=*before->nodal_domain; const auto& next=*after->nodal_domain;
        if(old.cell_ids!=next.cell_ids || old.element_rows!=next.element_rows ||
           old.cells.nvert!=next.cells.nvert || old.cells.vertices!=next.cells.vertices ||
           old.cells.refs!=next.cells.refs || old.live.size()!=next.live.size()) return event;
        for(size_t e=0;e<old.live.size();++e) {
            if(next.live[e]>old.live[e]) return event;
            event.master_removed=event.master_removed || old.live[e]>next.live[e];
        }
        event.compatible=true;
        return event;
    }
    ContactAccountingHistory accounting;
    std::map<Node,ContactNodeRecord> support_metadata(const NativeSearchResult& support,const NativeHistoryNeed& need) const {
        auto metadata=support.metadata;
        for(auto node:need.nodes) if(!metadata.count(node)) {
            if(!current) throw std::invalid_argument("native contact history node has no metadata");
            metadata[node]=current->metadata.at(node);
        }
        for(size_t i=0;i<inputs->slave_nodes.size();++i) {
            V3 reference; std::copy_n(inputs->slave_reference.data()+3*i,3,reference.data());
            metadata[inputs->slave_nodes[i]]={inputs->slave_hosts[i],reference};
        }
        for(size_t i=0;i<inputs->slave_support_nodes.size();++i) {
            V3 reference; std::copy_n(inputs->slave_support_reference.data()+3*i,3,reference.data());
            metadata.emplace(inputs->slave_support_nodes[i],ContactNodeRecord{inputs->slave_support_hosts[i],reference});
        }
        return metadata;
    }
    std::shared_ptr<const NativeCompactView> compact(const NativeSearchResult& support,const NativeHistoryNeed& need,
            ContactHistory& history,std::shared_ptr<const NativeCompactView>& numbering,ForwardSelection* tracked=nullptr) {
        const auto metadata=support_metadata(support,need);
        std::shared_ptr<const NativeCompactView> view;
        for(const auto& previous:views) if(previous->matches(support,metadata,inputs->nodal_volume)) { view=previous; break; }
        if(view) ++counters.compact_reuses;
        else { view=NativeCompactView::build(support,metadata,*inputs,policy.mutable_surface); ++counters.compact_builds; }
        const bool changed=!numbering || numbering->nodes!=view->nodes || numbering->face_of!=view->face_of;
        if(changed || !history.has_tracker) {
            IndexMap nodes,faces;
            if(numbering) {
                for(size_t i=0;i<numbering->nodes.size();++i) {
                    auto at=view->node_of.find(numbering->nodes[i]); if(at!=view->node_of.end()) nodes.emplace(Node(i),at->second);
                }
                for(size_t i=0;i<numbering->faces.size();++i) {
                    auto at=view->face_of.find(numbering->faces[i].number); if(at!=view->face_of.end()) faces.emplace(Node(i),at->second);
                }
            }
            if(tracked) *tracked=tracked->remap(nodes,faces);
            remap_history(history,nodes,faces); remap_trackers(history,nodes,faces,view->nodes.size());
        }
        numbering=view;
        views.erase(std::remove(views.begin(),views.end(),view),views.end()); views.insert(views.begin(),view);
        if(views.size()>2) views.resize(2);
        return view;
    }
    static void put_fields(std::vector<double>& target,const NativeCompactView& view,const Ids& nodes,const std::vector<double>& fields) {
        if(fields.size()!=10*nodes.size()) throw std::invalid_argument("native fetched contact fields have wrong width");
        for(size_t i=0;i<nodes.size();++i) std::copy_n(fields.data()+10*i,10,target.data()+10*view.node_of.at(nodes[i]));
    }
    static std::pair<Ids,Ids> remaining(const NativeCompactView& view,const Ids& have) {
        const std::set<Node> present(have.begin(),have.end());
        Ids nodes,hosts;
        for(size_t i=0;i<view.nodes.size();++i) if(!present.count(view.nodes[i])) { nodes.push_back(view.nodes[i]); hosts.push_back(view.hosts[i]); }
        return {std::move(nodes),std::move(hosts)};
    }
    const std::vector<double>& fetch(NativeOwnerExchange& exchange,const Ids& nodes,const Ids& hosts,
                                    const std::vector<MatrixView>& fields,std::optional<bool> rebuild=std::nullopt) {
        exchange.ensure_route(nodes,hosts,transport,rebuild); return exchange.fetch(fields,transport);
    }
    // The feature halo's route decision (route_changed: no route yet, or
    // another node set) is evaluated by every rank INSIDE the endpoint-preparation phase and rides
    // that phase's agreement as a MAX lane, the way the slave route decision rides the sums: the
    // fetch then takes the agreed flag instead of agreeing again. It has to be agreed -- the native
    // objects' lifetimes are not uniform across ranks (a rank rebuilds its object when ITS surface
    // changes), so a rank-local "has a route" hung the first engaged step.
    // The feature geometry is computed by the caller INSIDE the owner-geometry phase: one agreement
    // covers the geometry computation and halo fetch together.
    const std::vector<double>& fetch_feature_halo(MatrixView displacement,bool rebuild) {
        return fetch(*feature_exchange,inputs->feature_nodes,inputs->feature_hosts,{displacement},rebuild);
    }
    double feature_route_changed() const {
        return double(feature_exchange->route_changed(inputs->feature_nodes,inputs->feature_hosts));
    }
    void compute_owner_features(const std::vector<double>& u) {
        auto& out=feature_evidence;
        out.fields_filtered=false;
        {
            if(!inputs->has_features) return;
            const auto _t0=std::chrono::steady_clock::now();
            auto coords=inputs->feature_reference;
            if(coords.size()!=u.size()) throw std::invalid_argument("feature halo field layout differs");
            for(size_t i=0;i<coords.size();++i) coords[i]+=u[i];
            // into this controller's buffers, reused from step to step (the same rows as geometry())
            feature_topology->geometry_into(coords.data(),inputs->feature_nodes.size(),feature_rows,feature_scratch);
            if(inputs->nodal_domain) {
                if(feature_flags.size()!=inputs->feature_loops.size())
                    throw std::invalid_argument("nodal feature owner flags are incomplete");
                const auto excluded=[&](size_t f) { return feature_flags.at(f)==0. || feature_flags.at(f)==1.; };
                out.any_excluded=std::any_of(feature_flags.begin(),feature_flags.end(),[](double f) {return f==0. || f==1.;});
                // With no excluded halo face, geometry_into has already written these
                // exact rows. Otherwise retain canonical filtering of incident members
                // and edge shares, using the corners/angles from this same endpoint.
                if(out.any_excluded) for(auto f:feature_indices)
                    feature_rows[f]=feature_topology->face_fields_prepared(f,feature_scratch,excluded);
                out.excluded=[this](size_t f) { return feature_flags.at(f)==0. || feature_flags.at(f)==1.; };
                out.topology=feature_topology.get();
                out.physical.assign(feature_indices.begin(),feature_indices.end());
                out.star_physical=feature_star_indices;
            }
            const auto& rows=feature_rows;
            out.coordinate_owner=std::make_shared<const std::vector<double>>(std::move(coords));
            out.coordinates=out.coordinate_owner->data(); out.nv=inputs->feature_nodes.size();
            // the rows reordered by the precomputed permutation: the same copies
            // reorder_feature_fields made, without its sets and searches; rows beyond the loop stay NaN
            // (Only those are filled -- a row within the loop is written in all 16 columns, the
            // plain copy and the reversed one alike)
            const double nan=std::numeric_limits<double>::quiet_NaN();
            bool changed_support=false;
            for(size_t f=0;f<inputs->faces.size();++f) {
                const auto& src=rows[feature_indices[f]]; auto& dst=out.fields[f];
                const size_t n=feature_targets[f].size();
                for(size_t j=n;j<dst.size();++j) dst[j].fill(nan);
                for(size_t j=0;j<n;++j) {
                    const auto& r=feature_reorder[f][j];
                    if(!r.reversed) { dst[j]=src[r.k]; continue; }
                    std::copy_n(src[r.k].begin(),3,dst[j].begin());
                    const auto& row=src[r.kprev]; dst[j][15]=row[15];
                    for(size_t side=0;side<2;++side) {
                        std::copy_n(row.begin()+6+6*side,3,dst[j].begin()+3+6*side);
                        std::copy_n(row.begin()+3+6*side,3,dst[j].begin()+6+6*side);
                    }
                }
                if(inputs->nodal_domain) {
                    auto& support=owner_faces[f].feature_support;
                    size_t kept=0;
                    for(size_t k=0;k<(*feature_support)[f].size();++k) {
                        if(feature_flags.at((*feature_star_indices)[f][k])==0. ||
                           feature_flags.at((*feature_star_indices)[f][k])==1.) continue;
                        const auto& patch=(*feature_support)[f][k];
                        if(kept==support.size()) { support.emplace_back(); changed_support=true; }
                        auto& global=support[kept++];
                        changed_support=changed_support || global.size()!=patch.size(); global.resize(patch.size());
                        for(size_t j=0;j<patch.size();++j) {
                            const Node node=inputs->feature_nodes.at(patch[j]);
                            changed_support=changed_support || global[j]!=node; global[j]=node;
                        }
                    }
                    changed_support=changed_support || support.size()!=kept;
                    support.resize(kept);
                }
            }
            if(changed_support) reverse_cache.invalidate_owner();
            out.fields_filtered=bool(inputs->nodal_domain);
            counters.features_seconds+=elapsed_since(_t0);
        }
    }
    template<class Law>
    void finish_evaluation(NativeDistributedResult& result,const std::shared_ptr<const NativeCompactView>& view,
            std::vector<double>& coords,MatrixView mass,const ContactParameters& parameters,ContactPhaseClock& clock,Law&& local_law) {
        std::vector<double> returned;
        comm->phase("contact compact law and return preparation",[&] {
            const auto nn=view->nodes.size();
            { const auto t0=std::chrono::steady_clock::now(); local_law(); counters.law_compute_seconds+=elapsed_since(t0); }
            const auto& law=result.local.law;
            result.width=parameters.viz ? 14 : 9; returned.assign(result.width*nn,0.);
            for(size_t i=0;i<nn;++i) {
                auto* row=returned.data()+result.width*i;
                for(size_t d=0;d<3;++d) { row[d]=law.force[d*nn+i]; row[d+3]=law.history_force[d*nn+i]; }
                row[6]=law.stiffness[i]; row[7]=law.damping[i]; row[8]=0.;
                if(parameters.viz) {
                    row[9]=law.viz_pen[i]; row[10]=law.viz_mask[i];
                    for(size_t d=0;d<3;++d) row[d+11]=law.viz_reaction[d*nn+i];
                }
            }
            return_exchange->prepare_return({returned.data(),nn,result.width,ptrdiff_t(result.width),1},transport);
            counters.local_active=law.active; counters.active_peak=std::max(counters.active_peak,law.active);
            counters.ghost_faces_peak=std::max(counters.ghost_faces_peak,Node(view->faces.size()));
            counters.ghost_vertices_peak=std::max(counters.ghost_vertices_peak,Node(nn));
        });
        clock.charge(counters.law_seconds);
        return_exchange->transfer(false,transport);
        ContactAccountingHistory next_accounting;
        result.evidence=reduce_contact_evidence(*comm,result.local,result.owner,result.owner_rows,result.owner_values,result.width,
            coords,previous_coordinates ? &*previous_coordinates : nullptr,mass,*bullet_membership,parameters,next_accounting,[&] {
                const auto assembled=return_exchange->consume_return();
                result.owner_rows=assembled.rows; result.owner_values=assembled.values;
                next_accounting=accounting;
            });
        result.view=view;
        result.accounting=std::move(next_accounting); result.next_coordinates=std::move(coords);
        clock.charge(counters.assembly_seconds);
    }
    // Physical endpoints/counters are detached. Immutable numbering and routes
    // may be shared; mutable payloads and owner-geometry workspace never are.
    NativeDistributedContact(const NativeDistributedContact& other)
        :comm(other.comm),inputs(other.inputs),bullet_membership(other.bullet_membership),policy(other.policy),local_of(other.local_of),face_of(other.face_of),
         owned(other.owned),face_owned(other.face_owned),owner_metadata(other.owner_metadata),owner_faces(other.owner_faces),
         owner_tables(other.owner_tables),reverse_peers(other.reverse_peers),domain_peers(other.domain_peers),reverse_cache(other.reverse_cache),
         slave_exchange(std::make_unique<NativeOwnerExchange>(other.slave_exchange->fork())),
         history_exchange(std::make_unique<NativeOwnerExchange>(other.history_exchange->fork())),
         ghost_exchange(std::make_unique<NativeOwnerExchange>(other.ghost_exchange->fork())),
         face_exchange(std::make_unique<NativeOwnerExchange>(other.face_exchange->fork())),
         return_exchange(std::make_unique<NativeOwnerExchange>(other.return_exchange->fork())),
         feature_exchange(std::make_unique<NativeOwnerExchange>(other.feature_exchange->fork())),
         feature_face_exchange(other.feature_face_exchange ? std::make_unique<NativeOwnerExchange>(other.feature_face_exchange->fork()) : nullptr),
         feature_star_indices(other.feature_star_indices),
         feature_topology(other.feature_topology),feature_indices(other.feature_indices),feature_targets(other.feature_targets),
         feature_support(other.feature_support),feature_reorder(other.feature_reorder),
         feature_local_loops(other.feature_local_loops),feature_evidence(other.feature_evidence),
         views(other.views),current(other.current),previous_coordinates(other.previous_coordinates),
         removed_domain(other.removed_domain),accounting(other.accounting),
         transport(other.transport),counters(other.counters) {
        // Observation totals survive a fork without sharing mutable geometry
        // workspace or its current-owner preparation authority.
        owner_workspace.clocks=other.owner_workspace.clocks;
        // The copied exclusion callback is rebound by the next owner endpoint.
        // Until then, copied fields carry no current-owner preparation authority.
        feature_evidence.fields_filtered=false;
    }
public:
    const CertificateCache& certificates() const { return owner_workspace.certificates; }
    const std::array<double,12>& operator_clocks() const { return owner_workspace.clocks; }
    const std::shared_ptr<const NativeCompactView>& committed_view() const { return current; }   // for view_records()
    TransportStats transport;
    NativeDistributedCounters counters;
    std::unique_ptr<NativeDistributedContact> fork() const {
        return std::unique_ptr<NativeDistributedContact>(new NativeDistributedContact(*this));
    }
    // The joint motion/removal token carries the interval work separately.
    // Only its following actual material deletion may use this zero-X marker;
    // the ordinary removal evaluation still verifies that deletion's inputs.
    void joint_removal_endpoint(std::vector<double> coordinates) {
        if(!previous_coordinates || coordinates.size()!=3*inputs->mesh_nodes.size() ||
           previous_coordinates->size()!=coordinates.size())
            throw std::invalid_argument("joint removal needs a completed left endpoint");
        for(double q:coordinates) if(!std::isfinite(q))
            throw std::invalid_argument("joint removal needs finite endpoint coordinates");
        previous_coordinates=std::make_shared<const std::vector<double>>(std::move(coordinates));
    }
    // Explicit lifecycle input: the caller has already relabelled its staged
    // histories. Adopt exactly that numbering, never reinterpret old slots.
    // The physical-owner endpoint is independent of contact task ownership.
    std::unique_ptr<NativeDistributedContact> reconfigured(std::shared_ptr<const DistributedContactInputs> data,
            DistributedContactPolicy next_policy,const Ids& nodes,const NativeSearchResult& support,
            const std::map<Node,ContactNodeRecord>& metadata) const {
        auto next=std::make_unique<NativeDistributedContact>(comm,std::move(data),next_policy);
        carry_replacement_state(*next,next_policy,nodes,support,metadata);
        return next;
    }
    NativeDistributedContact(std::shared_ptr<ContactCommunication> c,std::shared_ptr<const DistributedContactInputs> data,
                             DistributedContactPolicy p)
        :comm(c),inputs(std::move(data)),policy(p),reverse_peers(c,p.peer_window),domain_peers(c,p.peer_window) {
        auto lookup=std::make_shared<IndexMap>(),face_lookup=std::make_shared<IndexMap>();
        auto ownership=std::make_shared<std::vector<unsigned char>>(inputs->owned);
        auto faces_owned=std::make_shared<std::vector<unsigned char>>(inputs->faces.size(),1);
        owner_faces=inputs->faces;
        // Build derived groups through validation and indexing helpers in dependency order.
        // The replacement constructor below rebuilds only the changed groups.
        validate_face_order();
        if(inputs->nodal_domain) validate_presence();
        validate_layout();
        index_mesh(*lookup);
        validate_slave_support();
        index_owner_faces(*face_lookup,*lookup);
        local_of=std::move(lookup); face_of=std::move(face_lookup); owned=std::move(ownership); face_owned=std::move(faces_owned);
        create_exchanges();
        if(inputs->has_features) build_features();
        index_membership();
        owner_tables=std::make_shared<const OwnerTables>(OwnerTables{owner_faces,owner_metadata});
    }
private:
    // Replacement controllers start with fresh routes/workspaces. Transfer only
    // the accepted endpoint, numbering, accumulated accounts and reusable owner
    // certificates common to full reconfiguration and partial input updates.
    void carry_replacement_state(NativeDistributedContact& next,
            const DistributedContactPolicy& next_policy,const Ids& nodes,
            const NativeSearchResult& support,const std::map<Node,ContactNodeRecord>& metadata) const {
        if(next_policy.peer_window!=policy.peer_window)
            throw std::invalid_argument("contact peer-window changes require a collective controller restart");
        next.removed_domain=removal_transition(inputs,next.inputs,next_policy.reverse==policy.reverse);
        // A task migration can change workers while leaving the coordinator
        // unchanged. Preserve their uniform transport epoch: a new first-use
        // agreement on just the changed subset would be an unmatched collective.
        next.reverse_peers=reverse_peers;
        next.domain_peers=domain_peers;
        DistributedContactInputs numbering;
        auto view=NativeCompactView::build(support,metadata,numbering,next_policy.mutable_surface);
        if(view->nodes!=nodes) throw std::invalid_argument("native lifecycle history numbering disagrees with metadata");
        next.current=std::move(view);
        next.previous_coordinates=previous_coordinates;
        next.accounting=accounting; next.transport=transport; next.counters=counters;
        next.owner_workspace.certificates=owner_workspace.certificates;
        next.owner_workspace.clocks=owner_workspace.clocks;
    }
    // Constructor validation and indexing, in dependency order.
    void validate_face_order() const {
        // Local lane argmin and cross-peer distance/order ties must agree.
        // Validate without reordering the parallel owner/certificate tables.
        Node previous_order=-1;
        for(const auto& face:owner_faces) {
            if(face.order<0 || face.order<=previous_order)
                throw std::invalid_argument("contact faces require strictly increasing canonical face order");
            previous_order=face.order;
        }
    }
    void validate_presence() const {
            if(inputs->material_cells.size()!=inputs->material_live.size())
                throw std::invalid_argument("owned material presence layout differs");
            std::set<Node> cells;
            for(size_t e=0;e<inputs->material_cells.size();++e)
                if(inputs->material_cells[e]<0 || inputs->material_live[e]>1 ||
                   !cells.insert(inputs->material_cells[e]).second)
                    throw std::invalid_argument("invalid owned material presence identity or flag");
            const auto& domain=*inputs->nodal_domain;
            for(size_t e=0;e<domain.cell_ids.size();++e) {
                const auto row=size_t(domain.element_rows[e]);
                if(row>=inputs->material_cells.size() || inputs->material_cells[row]!=domain.cell_ids[e] ||
                   inputs->material_live[row]!=domain.live[e])
                    throw std::invalid_argument("owned material presence disagrees with master domain");
            }
    }
    void validate_layout() const {
        const auto n=inputs->mesh_nodes.size(),ns=inputs->slave_nodes.size();
        if(!std::isfinite(policy.feature_h) || policy.feature_h<0. || (inputs->has_features && policy.feature_h==0.))
            throw std::invalid_argument("invalid contact feature radius");
        if(inputs->reference.size()!=3*n || inputs->mesh_hosts.size()!=n || inputs->owned.size()!=n ||
           inputs->slave_reference.size()!=3*ns || inputs->slave_hosts.size()!=ns || inputs->slave_areas.size()!=ns ||
           (!std::is_sorted(inputs->slave_nodes.begin(),inputs->slave_nodes.end()) ||
            std::adjacent_find(inputs->slave_nodes.begin(),inputs->slave_nodes.end())!=inputs->slave_nodes.end()))
            throw std::invalid_argument("native distributed contact input layout disagrees");
    }
    void index_mesh(IndexMap& lookup) const {
        const auto n=inputs->mesh_nodes.size();
        for(size_t i=0;i<n;++i) {
            if(!lookup.emplace(inputs->mesh_nodes[i],Node(i)).second) throw std::invalid_argument("duplicate native contact mesh node");
            if(inputs->mesh_hosts[i]<0 || inputs->mesh_hosts[i]>=comm->size || inputs->owned[i]>1)
                throw std::invalid_argument("invalid native contact mesh ownership");
        }
    }
    void validate_slave_support() const {
        if(!std::is_sorted(inputs->slave_support_nodes.begin(),inputs->slave_support_nodes.end()) ||
           std::adjacent_find(inputs->slave_support_nodes.begin(),inputs->slave_support_nodes.end())!=inputs->slave_support_nodes.end())
            throw std::invalid_argument("duplicate or unordered contact slave face support");
        for(size_t i=0;i<inputs->slave_support_nodes.size();++i) {
            if(inputs->slave_support_nodes[i]<0 || inputs->slave_support_hosts[i]<0 || inputs->slave_support_hosts[i]>=comm->size)
                throw std::invalid_argument("invalid contact slave face ownership");
            for(int d=0;d<3;++d) if(!std::isfinite(inputs->slave_support_reference[3*i+d]))
                throw std::invalid_argument("nonfinite contact slave reference face");
        }
        for(auto node:inputs->slave_loop_vertices)
            if(!std::binary_search(inputs->slave_support_nodes.begin(),inputs->slave_support_nodes.end(),node))
                throw std::invalid_argument("contact slave face vertex has no field owner/reference");
    }
    void index_owner_faces(IndexMap& face_lookup,const IndexMap& lookup) {
        std::set<Node> face_nodes;
        for(size_t i=0;i<inputs->faces.size();++i)
            if(!face_lookup.emplace(inputs->faces[i].number,Node(i)).second) throw std::invalid_argument("duplicate native owner face");
        for(const auto& face:inputs->faces) {
            face_nodes.insert(face.vertices.begin(),face.vertices.end());
            face_nodes.insert(face.owner_vertices.begin(),face.owner_vertices.end());
        }
        for(auto node:face_nodes) {
            const auto row=lookup.at(node); V3 reference;
            std::copy_n(inputs->reference.data()+3*row,3,reference.data());
            owner_metadata.emplace(node,ContactNodeRecord{inputs->mesh_hosts[row],reference});
        }
    }
    void create_exchanges() {
        slave_exchange=std::make_unique<NativeOwnerExchange>(comm,local_of,owned);
        history_exchange=std::make_unique<NativeOwnerExchange>(comm,local_of,owned);
        ghost_exchange=std::make_unique<NativeOwnerExchange>(comm,local_of,owned);
        return_exchange=std::make_unique<NativeOwnerExchange>(comm,local_of,owned);
        face_exchange=std::make_unique<NativeOwnerExchange>(comm,face_of,face_owned);
        feature_exchange=std::make_unique<NativeOwnerExchange>(comm,local_of,owned);
        if(inputs->nodal_domain) {
            auto ownership=std::make_shared<const std::vector<unsigned char>>(inputs->nodal_domain->faces.size(),1);
            feature_face_exchange=std::make_unique<NativeOwnerExchange>(comm,inputs->nodal_domain->face_of,std::move(ownership));
            if(!inputs->nodal_volume || !inputs->has_features || inputs->feature_faces.size()!=inputs->feature_loops.size() ||
               inputs->feature_face_hosts.size()!=inputs->feature_loops.size())
                throw std::invalid_argument("nodal distributed material, volume and physical feature custody disagree");
        }
    }
    void reset_feature_evidence() {
            feature_evidence=FeatureEvidence{};
            feature_evidence.loops=feature_local_loops; feature_evidence.anchors=feature_targets;
            feature_evidence.shared_stars=feature_support; feature_evidence.nv=inputs->feature_nodes.size();
            feature_evidence.fields.resize(inputs->faces.size());
    }
    void build_features() {
            if(inputs->feature_hosts.size()!=inputs->feature_nodes.size() || inputs->feature_reference.size()!=3*inputs->feature_nodes.size())
                throw std::invalid_argument("feature halo input layout differs");
            // (owner-paired topology) Owners pair the sides of a contested edge. The rule mirrors
            // _owner_input in imppy/contact/distributed/features.py exactly: an unknown owner
            // cannot pair and must not be grouped with another unknown, so the halo is taken
            // only when every entry is a real element. Anything else keeps the shared-feature classification verdict.
            if(!inputs->feature_owner_of.empty() && inputs->feature_owner_of.size()!=inputs->feature_loops.size())
                throw std::invalid_argument("feature owner halo input layout differs");
            const bool owned=!inputs->feature_owner_of.empty() &&
                std::all_of(inputs->feature_owner_of.begin(),inputs->feature_owner_of.end(),
                            [](FeatureId e){return e>=0;});
            feature_topology=std::make_shared<FeatureTopology>(inputs->feature_loops,true,
                owned?inputs->feature_owner_of:Ids{});
            IndexMap node_of; for(size_t j=0;j<inputs->feature_nodes.size();++j)
                if(!node_of.emplace(inputs->feature_nodes[j],Node(j)).second) throw std::invalid_argument("duplicate feature halo node");
            std::map<FeatureLoop,size_t> face_of;
            for(size_t f=0;f<inputs->feature_loops.size();++f) {
                auto key=inputs->feature_loops[f]; std::sort(key.begin(),key.end());
                if(!face_of.emplace(key,f).second)
                    throw std::invalid_argument("duplicate feature halo face");
            }
            for(const auto& face:inputs->faces) {
                FeatureLoop loop; for(auto n:face.vertices) loop.push_back(node_of.at(n));
                auto key=loop; std::sort(key.begin(),key.end()); feature_indices.push_back(face_of.at(key));
                feature_targets.push_back(std::move(loop));
            }
            feature_support=borrow_feature_stars(*feature_topology,std::vector<Node>(feature_indices.begin(),feature_indices.end()));
            if(inputs->nodal_domain) {
                auto indices=std::make_shared<std::vector<std::vector<size_t>>>();
                for(const auto& star:*feature_support) {
                    indices->emplace_back();
                    for(const auto& patch:star) {
                        auto key=patch; std::sort(key.begin(),key.end());
                        indices->back().push_back(face_of.at(key));
                    }
                }
                feature_star_indices=std::move(indices);
            }
            // the reorder permutation per owner face, the same rule as reorder_feature_fields
            feature_reorder.assign(inputs->faces.size(),{}); feature_local_loops.clear();
            for(size_t f=0;f<inputs->faces.size();++f) {
                const auto& source=inputs->feature_loops[feature_indices[f]]; const auto& target=feature_targets[f];
                if(source.size()!=target.size() || source.size()>4
                   || std::set<FeatureId>(source.begin(),source.end())!=std::set<FeatureId>(target.begin(),target.end()))
                    throw std::invalid_argument("feature loop mismatch");
                const size_t n=source.size();
                for(size_t j=0;j<n;++j) {
                    const auto a=target[j],b=target[(j+1)%n];
                    const size_t k=size_t(std::find(source.begin(),source.end(),a)-source.begin());
                    auto& entry=feature_reorder[f][j]; entry.k=k;
                    if(source[(k+1)%n]==b) entry.reversed=false;
                    else if(source[(k+n-1)%n]==b) { entry.reversed=true; entry.kprev=(k+n-1)%n; }
                    else throw std::invalid_argument("feature loop is not a cyclic permutation");
                }
                FeatureLoop loop; for(auto g:inputs->faces[f].vertices) loop.push_back(local_of->at(g));
                feature_local_loops.push_back(std::move(loop));
            }
            reset_feature_evidence();
            for(size_t f=0;f<owner_faces.size();++f) {
                owner_faces[f].feature_support.clear();
                for(const auto& patch:(*feature_support)[f]) {
                    FeatureLoop global;
                    for(auto v:patch) {
                        const auto node=inputs->feature_nodes.at(v); global.push_back(node);
                        V3 reference; std::copy_n(inputs->feature_reference.data()+3*v,3,reference.data());
                        owner_metadata[node]={inputs->feature_hosts.at(v),reference};
                    }
                    owner_faces[f].feature_support.push_back(std::move(global));
                }
            }
    }
    void index_membership() {
        // Construct after all existing validation, covered by the caller's
        // constructor/input agreement. No original payload is normalized.
        auto membership=std::make_shared<Ids>(inputs->bullet_rows);
        std::sort(membership->begin(),membership->end());
        membership->erase(std::unique(membership->begin(),membership->end()),membership->end());
        bullet_membership=std::move(membership);
    }
    // Replacement construction retains the bound mesh index and membership.
    // Rebuild changed derived groups; share immutable unchanged data or copy
    // it from the construction-time OwnerTables. Communication owners, nodal
    // fields, views, scratch buffers and reverse-search workspace start fresh
    // with the same initialization as a complete reconfiguration.
    struct UpdateTag {};
    NativeDistributedContact(UpdateTag,const NativeDistributedContact& old,std::shared_ptr<const DistributedContactInputs> data,
                             DistributedContactPolicy p,const ControllerUpdateGroups& changed)
        :comm(old.comm),inputs(std::move(data)),bullet_membership(old.bullet_membership),policy(p),local_of(old.local_of),
         owned(old.owned),reverse_peers(old.comm,p.peer_window),domain_peers(old.comm,p.peer_window) {
        if(bool(inputs->nodal_domain)!=bool(old.inputs->nodal_domain) || bool(inputs->nodal_volume)!=bool(old.inputs->nodal_volume) ||
           inputs->has_features!=old.inputs->has_features || inputs->has_entries!=old.inputs->has_entries)
            throw std::invalid_argument("a controller update cannot change which input groups are present");
        const bool owner=changed.faces || changed.features;
        if(owner) { owner_faces=inputs->faces; validate_face_order(); }
        if(inputs->nodal_domain && (changed.live || changed.domain)) validate_presence();
        validate_layout();
        if(changed.slaves || changed.entries) validate_slave_support();
        if(owner) {
            auto face_lookup=std::make_shared<IndexMap>();
            index_owner_faces(*face_lookup,*local_of);
            face_of=std::move(face_lookup);
            face_owned=std::make_shared<std::vector<unsigned char>>(inputs->faces.size(),1);
        } else {
            face_of=old.face_of; face_owned=old.face_owned;
            owner_faces=old.owner_tables->faces; owner_metadata=old.owner_tables->metadata;
        }
        create_exchanges();   // fresh exchanges
        if(inputs->has_features) {
            if(owner) build_features();
            else {
                feature_topology=old.feature_topology; feature_indices=old.feature_indices; feature_targets=old.feature_targets;
                feature_support=old.feature_support; feature_star_indices=old.feature_star_indices;
                feature_reorder=old.feature_reorder; feature_local_loops=old.feature_local_loops;
                reset_feature_evidence();
            }
        }
        owner_tables=owner ? std::make_shared<const OwnerTables>(OwnerTables{owner_faces,owner_metadata}) : old.owner_tables;
    }
public:
    // the bound inputs (the update copies them) and the mesh index (the domain import's local map)
    const std::shared_ptr<const DistributedContactInputs>& current_inputs() const { return inputs; }
    const IndexMap& local_index() const { return *local_of; }
    // Optional debug access to reverse-cache ownership/retained peer records
    // and the current working owner faces; ordinary force evaluation does not use it.
    const ReverseSearchCache& reverse_cache_state() const { return reverse_cache; }
    const std::vector<ContactFaceRecord>& owner_face_records() const { return owner_faces; }
    // Construct a replacement from copied inputs with changed groups re-imported.
    // The bound controller is untouched; removed_domain keeps its inputs alive
    // until commit. Apply complete-reconfiguration operations in their normal
    // order, then hand over the eligible nodal certificate memo.
    std::unique_ptr<NativeDistributedContact> updated(std::shared_ptr<const DistributedContactInputs> data,
            DistributedContactPolicy next_policy,const Ids& nodes,const NativeSearchResult& support,
            const std::map<Node,ContactNodeRecord>& metadata,const ControllerUpdateGroups& changed) const {
        std::unique_ptr<NativeDistributedContact> next(new NativeDistributedContact(UpdateTag{},*this,std::move(data),next_policy,changed));
        carry_replacement_state(*next,next_policy,nodes,support,metadata);
        // Carry only the same immutable domain object's memo. A new domain
        // keeps its fresh cache without allocating obsolete entries. bind()
        // still checks counts/policy; every use rechecks the original radius.
        if(inputs->nodal_domain==next->inputs->nodal_domain)
            next->nodal_fields.workspace.certificates=nodal_fields.workspace.certificates;
        return next;
    }

    NativeDistributedResult evaluate_nodal(ContactHistory& history,const ContactParameters& parameters,
            MatrixView displacement,MatrixView velocity,MatrixView mass,const double* cell_activity,size_t activity_count) {
        ContactPhaseClock clock; NativeDistributedResult result;
        const size_t n=inputs->mesh_nodes.size();
        std::vector<double> coords(3*n),routes(6,0.),active(policy.reverse ? 1 : 0,0.);
        NativeHistoryNeed need;
        bool has_body_handoff=false;
        comm->phase("nodal contact endpoint preparation",[&] {
            if(!inputs->nodal_domain || !inputs->nodal_volume || !inputs->has_features ||
               policy.feature_h!=parameters.h)
                throw std::invalid_argument("nodal distributed contact lacks its material, volume or history carrier");
            for(const auto& field:{displacement,velocity,mass})
                if(field.rows!=n || field.columns!=3) throw std::invalid_argument("nodal contact FEM field layout differs");
            for(size_t i=0;i<n;++i) for(size_t d=0;d<3;++d) coords[3*i+d]=inputs->reference[3*i+d]+displacement(i,d);
            nodal_fields.prepare(*inputs->nodal_domain,coords.data(),n,cell_activity,activity_count,
                                 policy.active_min,policy.quad_epsilon,parameters.threads);
            need=distributed_history_need(history,current.get());
            has_body_handoff=std::any_of(history.face.rows.begin(),history.face.rows.end(),
                [](const auto& row) { return row.live && row.value==-1; });
            if(has_body_handoff && (!previous_coordinates || previous_coordinates->size()!=coords.size() ||
                           !std::equal(coords.begin(),coords.end(),previous_coordinates->begin())))
                throw std::invalid_argument("body episode handoff needs the same physical endpoint");
            routes[0]=slave_exchange->route_changed(inputs->slave_nodes,inputs->slave_hosts);
            routes[1]=feature_route_changed();
            routes[2]=feature_face_exchange->route_changed(inputs->feature_faces,inputs->feature_face_hosts);
            routes[3]=removed_domain && removed_domain->removed;
            routes[4]=removed_domain && !removed_domain->compatible;
            routes[5]=removed_domain && removed_domain->master_removed;
            if(parameters.removal_event) {
                // Bind the event proof to the actual FEM activity supplied at
                // this endpoint. Ordinary steps incur no all-cell scan.
                if(activity_count!=inputs->material_live.size() || (activity_count && !cell_activity))
                    throw std::invalid_argument("material removal transfer lacks owned activity");
                for(size_t e=0;e<activity_count;++e)
                    if(!std::isfinite(cell_activity[e]) || cell_activity[e]<0. ||
                       bool(cell_activity[e]>0.)!=bool(inputs->material_live[e]))
                        throw std::invalid_argument("material removal transfer has stale owned activity");
            }
            if(parameters.removal_event && (routes[4]!=0. || !previous_coordinates ||
                    previous_coordinates->size()!=coords.size() ||
                    !std::equal(coords.begin(),coords.end(),previous_coordinates->begin())))
                throw std::invalid_argument("material removal transfer needs compatible material at the same completed endpoint");
        },&routes);
        if(parameters.removal_event && !(routes[3]!=0. && routes[4]==0.))
            throw std::invalid_argument("material removal transfer lacks an actual positive-material removal");
        bool removal_event=routes[5]!=0. && routes[4]==0.;
        const auto& previous=previous_coordinates ? *previous_coordinates : coords;
        // Contact inertia is scalar: every compact law/tangent consumes the
        // first physical mass column. Keep the public n-by-3 view/accounting.
        const std::vector<MatrixView> fields{displacement,velocity,
            {mass.data,n,1,mass.row_stride,mass.column_stride},{previous.data(),n,3,3,1}};
        const auto& slave_fields=fetch(*slave_exchange,inputs->slave_nodes,inputs->slave_hosts,fields,bool(routes[0]));
        const auto& feature_halo=fetch_feature_halo(displacement,bool(routes[1]));
        feature_evidence.fields_filtered=false;
        feature_flags=fetch(*feature_face_exchange,inputs->feature_faces,inputs->feature_face_hosts,
            {{nodal_fields.flags.data(),nodal_fields.flags.size(),1,1,1}},bool(routes[2]));
        ReverseGeometry geometry;
        Bytes local_directory,gathered;
        std::vector<double> removal_unavailable(1,0.);
        std::unique_ptr<NodalDomainFields> old_domain_fields;
        comm->phase("nodal contact owner geometry",[&] {
            if(removal_event) {
                // Without the exact completed physical endpoint, deletion is
                // not the only change. Retain the existing accounting instead.
                if(!previous_coordinates || previous_coordinates->size()!=coords.size() ||
                   !std::equal(coords.begin(),coords.end(),previous_coordinates->begin())) removal_unavailable[0]=1.;
                else {
                    const auto& old=*(removed_domain ? removed_domain->before : inputs)->nodal_domain;
                    size_t count=0;
                    for(Node row:old.element_rows) count=std::max(count,size_t(row)+1);
                    std::vector<double> activity(count,0.);
                    for(size_t e=0;e<old.live.size();++e) activity[size_t(old.element_rows[e])]=double(old.live[e]);
                    old_domain_fields=std::make_unique<NodalDomainFields>();
                    // Binary activity reconstructs membership only. Cell
                    // validity uses corners/reference, never floor/selection.
                    old_domain_fields->prepare(old,coords.data(),n,activity.data(),activity.size(),
                        policy.active_min,policy.quad_epsilon,parameters.threads);
                }
            }
            compute_owner_features(feature_halo);
            geometry.features=&feature_evidence;
            std::array<double,6> box{INF,INF,INF,-INF,-INF,-INF};
            const double R0=std::sqrt(2.)*parameters.h,eps=std::numeric_limits<double>::epsilon();
            for(size_t f=0;f<owner_faces.size();++f) {
                ContactFaceFields g; nodal_fields.geometry(owner_faces[f].number,g);
                if(g.invalid) continue;
                geometry.active.push_back(Node(f)); geometry.centers.push_back(g.center); geometry.normals.push_back(g.normal);
                geometry.degenerate.push_back(0); geometry.vertices.emplace_back(); geometry.points.emplace_back();
                V3 lo{INF,INF,INF},hi{-INF,-INF,-INF};
                for(Node global:owner_faces[f].vertices) {
                    const Node v=local_of->at(global); geometry.vertices.back().push_back(v);
                    V3 p{coords[3*size_t(v)],coords[3*size_t(v)+1],coords[3*size_t(v)+2]};
                    geometry.points.back().push_back(p);
                    for(int d=0;d<3;++d) { lo[d]=std::min(lo[d],p[d]); hi[d]=std::max(hi[d],p[d]); }
                }
                geometry.quad.push_back(owner_faces[f].vertices.size()==4);
                geometry.lower.push_back(lo); geometry.upper.push_back(hi);
                for(int d=0;d<3;++d) {
                    box[d]=std::min(box[d],lo[d]-R0-2.*eps*(std::abs(lo[d])+R0));
                    box[d+3]=std::max(box[d+3],hi[d]+R0+2.*eps*(std::abs(hi[d])+R0));
                }
            }
            result.owner=nodal_fields.certifier.evidence();
            result.owner.eroded=0;
            for(const auto& f:owner_faces) result.owner.eroded+=nodal_fields.activity_of(f.number)<policy.active_min;
            if(policy.reverse) active[0]=double(geometry.active.size());
            ContactPacketWriter out; for(double x:box) out.number(x); local_directory=std::move(out.bytes);
            gathered.resize(local_directory.size()*size_t(comm->size));
        },&removal_unavailable);
        removal_event=removal_event && removal_unavailable[0]==0.;
        if(policy.reverse) comm->sum(active);
        std::vector<std::array<double,6>> directory;
        comm->directory(local_directory,gathered);
        transport.received_bytes+=Node(comm->size-1)*48;
        comm->phase("nodal owner directory",[&] {
            ContactPacketReader in(gathered); directory.resize(size_t(comm->size));
            for(auto& box:directory) for(auto& x:box) x=in.number();
            in.end();
        });
        std::vector<ReverseQuery> queries;
        comm->phase("nodal nearest query preparation",[&] {
            for(size_t i=0;i<inputs->slave_nodes.size();++i) {
                ReverseQuery q; q.node=inputs->slave_nodes[i];
                for(int d=0;d<3;++d) q.point[d]=inputs->slave_reference[3*i+d]+slave_fields[10*i+d];
                for(const auto& choice:parameters.exposed_faces) if(choice.node==q.node) {
                    if(std::memcmp(choice.point.data(),q.point.data(),3*sizeof(double)))
                        throw std::invalid_argument("exposed boundary witness has a stale slave endpoint");
                    q.exposed_face=choice.face; q.exposed_upper=choice.upper;
                }
                bool episode=false;
                if(current) {
                    const auto at=current->node_of.find(q.node);
                    if(at!=current->node_of.end()) {
                        episode=history.active_step.contains(at->second) || history.nodal_stiffness.contains(at->second) ||
                                history.reverse_face.contains(at->second);
                        Node face=-1;
                        if(policy.reverse) { if(const auto old=history.reverse_face.find(at->second)) face=*old; }
                        else if(size_t(at->second)<history.tracker.size()) face=history.tracker[size_t(at->second)];
                        if(const auto physical=history.face.find(at->second); physical && contact_in_grace(history,parameters,at->second)) face=*physical;
                        if(face>=0 && size_t(face)<current->faces.size()) q.previous=current->faces[size_t(face)].number;
                    }
                }
                if(policy.reverse && !episode) {
                    // No owner box holds the point: no peer would receive this query.
                    bool routed=false;
                    for(size_t peer=1;peer<directory.size() && !routed;++peer) {
                        const auto& box=directory[peer]; bool keep=true;
                        for(int d=0;d<3;++d) keep=keep && !(q.point[d]<box[d]) && !(q.point[d]>box[d+3]);
                        routed=keep;
                    }
                    if(!routed) continue;
                }
                queries.push_back(q);
            }
        });
        // Cache tangential load by physical node identity, so compact-history
        // relabeling below cannot invalidate it or require another scan.
        std::optional<std::unordered_set<Node>> tangent_loaded;
        auto loaded=[&](Node node,const NativeCompactView& numbering) {
            if(!history.nodal_stiffness.contains(node)) return false;
            if(history.energy.get(node)>0. || history.force.get(node)>0.) return true;
            if(!tangent_loaded) {
                tangent_loaded.emplace();
                for(const auto& row:history.tangent_energy.rows)
                    if(row.live && row.value>0.) tangent_loaded->insert(numbering.nodes.at(size_t(row.key.first)));
                for(const auto& row:history.tangent_force.rows) if(row.live)
                    for(const auto& entry:row.value)
                        if(entry.force[0]!=0. || entry.force[1]!=0. || entry.force[2]!=0.) {
                            tangent_loaded->insert(numbering.nodes.at(size_t(row.key.first))); break;
                        }
            }
            return tangent_loaded->count(numbering.nodes.at(size_t(node)))!=0;
        };
        std::vector<ReverseQuery> full_queries;
        std::set<Node> full_query_nodes;
        std::vector<double> full_needed(1,0.);
        CpStats stats; auto nearest_policy=policy.reverse_policy; nearest_policy.nodal=true;
        if(!policy.reverse) nearest_policy.topk=std::max(nearest_policy.topk,16);
        const double nearest_radius=std::sqrt(2.)*parameters.h;
        auto selected=distributed_reverse_search(*comm,reverse_peers,owner_faces,owner_metadata,inputs->mesh_nodes,
            geometry,queries,need.faces,need.mandatory,nearest_policy,policy.query_batch,false,transport,stats,
            &directory,nearest_radius*nearest_radius,
            [&](const NativeReverseSearchResult& bounded) {
                if(!current || !std::isfinite(parameters.h) || !(parameters.h>0.)) return;
                // The existing inflated owner directory bounds every current
                // selected-face corner. Its maximum magnitude supplies a
                // conservative pre-compact version of nodal_certified: it may
                // request a full proof in the rounding band, never miss one.
                double geometry_radius=0.;
                for(const auto& box:directory) {
                    bool empty=false;
                    for(int d=0;d<3;++d) empty=empty || box[d]>box[d+3];
                    if(empty) continue;
                    for(double value:box) geometry_radius=std::max(geometry_radius,std::abs(value));
                }
                for(const auto& q:queries) {
                    const auto found=bounded.selected.find(q.node);
                    if(found!=bounded.selected.end()) {
                        const double d2=found->second.candidate.d2;
                        if(std::isfinite(d2) && d2>=0.) {
                            const double rho=std::max({geometry_radius,std::abs(q.point[0]),std::abs(q.point[1]),std::abs(q.point[2])});
                            const double eps=std::numeric_limits<double>::epsilon();
                            const double allowance=256.*eps*((d2+std::sqrt(d2)*rho)+eps*rho*rho);
                            if(d2<=nearest_radius*nearest_radius-allowance) continue;
                        }
                    }
                    const auto at=current->node_of.find(q.node);
                    if(at==current->node_of.end()) continue;
                    const Node node=at->second;
                    if(policy.reverse) {
                        // Every node with an episode record keeps its complete
                        // answer: deep continuation can admit a closed or
                        // unloaded node in grace, and a loaded node needs a lane.
                        if(!history.active_step.contains(node) && !history.nodal_stiffness.contains(node) &&
                           !history.reverse_face.contains(node)) continue;
                    } else if(history.closed.contains(node) || !contact_in_grace(history,parameters,node) ||
                       !std::isfinite(history.nodal_stiffness.get(node)) || !(history.nodal_stiffness.get(node)>0.) ||
                       !loaded(node,*current)) continue;
                    full_queries.push_back(q); full_query_nodes.insert(q.node);
                }
                full_needed[0]=!full_queries.empty();
            },&full_needed,&reverse_cache,&reverse_workspace,&full_query_nodes);
        if(full_needed[0]!=0.) {
            // EVERY rank enters this owner query, including those with no
            // exceptional local node. Exhaustive topk=0 visits every owner face;
            // it retains nodal unfiltered/exact-tie semantics without extending
            // the optimized radius-limited pruning proof beyond R0. Reverse
            // repeats its unbounded search, without the forward proof and
            // side requirements.
            auto complete_policy=nearest_policy; if(!policy.reverse) complete_policy.topk=0;
            const auto unverified_before=stats.unverified,failed_before=stats.cert_fail;
            auto complete=distributed_reverse_search(*comm,reverse_peers,owner_faces,owner_metadata,inputs->mesh_nodes,
                geometry,full_queries,need.faces,need.mandatory,complete_policy,policy.query_batch,false,transport,stats,
                nullptr,INF,{},nullptr,&reverse_cache,&reverse_workspace);
            comm->phase("nodal complete nearest support",[&] {
                // Every competitor must be proved, including a finite failed
                // projection that could otherwise be skipped by the minimum.
                if(!policy.reverse && (stats.unverified!=unverified_before || stats.cert_fail!=failed_before))
                    throw std::runtime_error("complete nearest proof has an uncertified face projection");
                for(const auto& q:full_queries) {
                    selected.selected.erase(q.node);
                    const auto winner=complete.selected.find(q.node);
                    if(winner!=complete.selected.end()) {
                        auto value=winner->second; value.candidate.full_nearest=!policy.reverse;
                        selected.selected.emplace(q.node,std::move(value));
                    }
                }
                std::map<Node,ContactFaceRecord> faces;
                for(const auto& face:selected.support.faces) faces.emplace(face.number,face);
                for(const auto& face:complete.support.faces) {
                    const auto entry=faces.emplace(face.number,face);
                    if(!entry.second && !same_contact_face(entry.first->second,face))
                        throw std::invalid_argument("complete nearest proof changed current face topology");
                }
                for(const auto& row:complete.support.metadata) {
                    const auto entry=selected.support.metadata.emplace(row);
                    if(!entry.second && (entry.first->second.host!=row.second.host ||
                       std::memcmp(entry.first->second.reference.data(),row.second.reference.data(),3*sizeof(double))))
                        throw std::invalid_argument("complete nearest proof changed current node ownership/reference");
                }
                std::set<Node> retained=need.faces,nodes;
                for(const auto& row:selected.selected) retained.insert(row.second.candidate.face);
                selected.support.faces.clear();
                for(const auto& row:faces) if(retained.count(row.first)) {
                    selected.support.faces.push_back(row.second);
                    const auto support=contact_face_nodes(row.second); nodes.insert(support.begin(),support.end());
                }
                std::sort(selected.support.faces.begin(),selected.support.faces.end(),
                    [](const auto& a,const auto& b) { return a.order<b.order; });
                for(auto it=selected.support.metadata.begin();it!=selected.support.metadata.end();)
                    if(!nodes.count(it->first)) it=selected.support.metadata.erase(it); else ++it;
            });
        }
        auto& support=selected.support;
        NativeCompactFields compact_fields; std::shared_ptr<const NativeCompactView> numbering=current,view;
        Ids ghost_nodes,ghost_hosts;
        comm->phase("nodal contact compact preparation",[&] {
            view=compact(support,need,history,numbering);
            compact_fields.rows.resize(10*view->nodes.size()); put_fields(compact_fields.rows,*view,inputs->slave_nodes,slave_fields);
            std::tie(ghost_nodes,ghost_hosts)=remaining(*view,inputs->slave_nodes);
        });
        const auto& fetched=fetch(*ghost_exchange,ghost_nodes,ghost_hosts,fields);
        std::vector<ContactCandidate> candidates; std::vector<NodalDomainQuery> domain_queries,old_domain_queries;
        std::vector<unsigned char> removed_nodes;
        // Both lanes are agreed by this phase: old-domain removal work and
        // whether any rank has an excluded face or needs membership evidence.
        std::vector<double> material_lanes(2,0.);
        comm->phase("nodal nearest endpoint evidence preparation",[&] {
            put_fields(compact_fields.rows,*view,ghost_nodes,fetched);
            return_exchange->compose_routes(view->nodes,view->hosts,{slave_exchange->route,ghost_exchange->route},transport);
            compact_fields.prepare(*view,support,true,false); ++counters.compact_field_prepares;
            if(removal_event) removed_nodes.assign(view->nodes.size(),0);
            for(Node node:view->slaves) {
                ContactCandidate c; c.node=node;
                const auto at=selected.selected.find(view->nodes[size_t(node)]);
                if(at!=selected.selected.end()) {
                    c=at->second.candidate; c.node=node; c.face=view->face_of.at(c.face);
                    for(Node v:at->second.vertices) c.vertices.push_back(double(view->node_of.at(v)));
                    if(!full_query_nodes.count(view->nodes[size_t(node)])) {
                        std::vector<V3> points; for(double v:c.vertices) points.push_back({compact_fields.coordinates[3*size_t(v)],
                            compact_fields.coordinates[3*size_t(v)+1],compact_fields.coordinates[3*size_t(v)+2]});
                        const V3 x{compact_fields.coordinates[3*size_t(node)],compact_fields.coordinates[3*size_t(node)+1],compact_fields.coordinates[3*size_t(node)+2]};
                        if(!nodal_certified(c.d2,x,points,std::sqrt(2.)*parameters.h)) c.face=-1;
                    }
                }
                c.full_nearest=c.full_nearest || (!policy.reverse && full_query_nodes.count(view->nodes[size_t(node)])!=0);
                const V3 x{compact_fields.coordinates[3*size_t(node)],compact_fields.coordinates[3*size_t(node)+1],compact_fields.coordinates[3*size_t(node)+2]};
                // Opening/no-lane candidates can actually reach the closure
                // sweep. Deep loaded lanes additionally need current material
                // side evidence; their fixed spring is not a new admission.
                const bool episode=removal_event && (c.face<0 || c.gap>=0.) &&
                    history.active_step.contains(node) && !history.closed.contains(node);
                const bool body_handoff=history.face.get(node,-2)==-1;
                const bool loaded_deep=c.face>=0 && std::isfinite(parameters.h) && parameters.h>0. &&
                    c.gap< -parameters.h && c.dip<=-c.gap &&
                    !history.closed.contains(node) && contact_in_grace(history,parameters,node) && loaded(node,*view);
                domain_queries.push_back({view->nodes[size_t(node)],x,c.face>=0 ? c.d2 : 0.,c.face>=0,
                                          policy.reverse || episode || body_handoff || loaded_deep || c.full_nearest});
                if(episode) old_domain_queries.push_back({view->nodes[size_t(node)],x,0.,false,true});
                candidates.push_back(std::move(c));
            }
            if(has_body_handoff) {
                // History support can outlive the current searchable slave
                // set. Its closure still needs the actual live-cell predicate,
                // never an inference from an empty eligible-face inventory.
                std::set<Node> queried;
                for(const auto& q:domain_queries) queried.insert(q.node);
                for(const auto& row:history.face.rows) if(row.live && row.value==-1) {
                    const Node global=view->nodes.at(size_t(row.key));
                    if(queried.insert(global).second) {
                        const auto i=size_t(row.key);
                        const V3 x{compact_fields.coordinates[3*i],compact_fields.coordinates[3*i+1],compact_fields.coordinates[3*i+2]};
                        domain_queries.push_back({global,x,0.,false,true});
                    }
                }
            }
            validate_nodal_domain_queries(domain_queries,policy.query_batch);
            material_lanes[0]=!old_domain_queries.empty();
            material_lanes[1]=nodal_fields.has_excluded() || std::any_of(domain_queries.begin(),domain_queries.end(),
                [](const NodalDomainQuery& q) { return q.membership; });
        },&material_lanes);
        removal_event=removal_event && material_lanes[0]!=0.;
        const auto evidence=material_lanes[1]!=0. ?
            query_nodal_domain(*comm,domain_peers,nodal_fields,domain_queries,policy.query_batch,transport,stats) :
            default_nodal_domain_answers(domain_queries);
        std::optional<std::map<Node,NodalDomainAnswer>> old_evidence;
        if(removal_event) old_evidence.emplace(query_nodal_domain(*comm,domain_peers,*old_domain_fields,
            old_domain_queries,policy.query_batch,transport,stats));
        if(policy.reverse) {
          std::vector<double> boundary_needed(1,0.);
          comm->phase("nodal exposed boundary admission",[&] {
            for(const auto& choice:parameters.exposed_faces) {
                const auto at=std::find_if(candidates.begin(),candidates.end(),[&](const auto& c) {
                    return view->nodes.at(size_t(c.node))==choice.node;
                });
                if(at==candidates.end() || at->face<0 || view->faces.at(size_t(at->face)).number!=choice.face ||
                   at->gap>=0. || !tangent_detail::strict_interior_chart(at->weights,at->xieta))
                    throw std::invalid_argument("exposed boundary witness did not produce its admitted interior facet");
            }
            for(const auto& c:candidates) {
                const Node global=view->nodes.at(size_t(c.node));
                if(c.face>=0 && c.gap>=0. && evidence.at(global).side==MEMBERSHIP_INSIDE &&
                   tangent_detail::strict_interior_chart(c.weights,c.xieta)) {
                    if(parameters.exposed_retry)
                        throw std::runtime_error("certified exposed boundary still contradicts its material side");
                    V3 point;std::copy_n(compact_fields.coordinates.data()+3*size_t(c.node),3,point.data());
                    result.exposed_requests.emplace_back(global,point);boundary_needed[0]=1.;
                }
            }
          },&boundary_needed);
          if(boundary_needed[0]!=0.) { result.needs_exposed_boundary=true; return result; }
        }
        std::vector<int> side(view->nodes.size(),MEMBERSHIP_INDETERMINATE);
        clock.charge(counters.search_seconds);
        finish_evaluation(result,view,coords,mass,parameters,clock,[&] {
            if(removal_event) for(const auto& q:old_domain_queries)
                if(old_evidence->at(q.node).side==MEMBERSHIP_INSIDE && evidence.at(q.node).side==MEMBERSHIP_OUTSIDE)
                    removed_nodes[size_t(view->node_of.at(q.node))]=1;
            OperatorDirection direction; auto& law=direction.law;
            law.reverse=policy.reverse; law.carries_force=!view->slaves.empty(); law.master_active=policy.reverse ? Node(active[0]) : 0;
            law.z_threshold=INF; law.bounds_min={-INF,-INF,-INF}; law.bounds_max={INF,INF,INF};
            law.measures(view->areas); view->entries_into(law,compact_fields.entry_normals);
            law.neighbor_offsets=view->neighbor_offsets.data(); law.neighbor_indices=view->neighbor_indices.data();
            law.neighbor_faces=view->faces.size();
            if(!view->volume) throw std::invalid_argument("nodal compact view has no reference volume carrier");
            view->volume->attach(law,view->reference.data(),view->nodes.size());
            for(auto& c:candidates) {
                const auto& answer=evidence.at(view->nodes[size_t(c.node)]); side[size_t(c.node)]=answer.side;
                if(c.face>=0) {
                    if(policy.reverse && answer.side==MEMBERSHIP_INSIDE && c.gap>=0.) {
                        c.flip_gap=c.gap; c.flip_dip=c.dip; c.flipped=true; c.membership=true;
                        c.gap=-std::sqrt(c.d2); c.dip=0.;
                    }
                    if(answer.rim) {
                        c.rim=!policy.reverse ? 2 : answer.side==MEMBERSHIP_INSIDE ? 0 : answer.side==MEMBERSHIP_OUTSIDE ? 1 : 2;
                        if(policy.reverse && answer.side==MEMBERSHIP_OUTSIDE) { c.gap=std::sqrt(c.d2); c.dip=0.; }
                        c.rim_reason=answer.rim->second; c.rim_width=std::sqrt(c.d2)-std::sqrt(answer.rim->first);
                    }
                }
                law.candidates.push_back(std::move(c));
            }
            if(has_body_handoff) for(const auto& row:history.face.rows)
                if(row.live && row.value==-1)
                    side.at(size_t(row.key))=evidence.at(view->nodes.at(size_t(row.key))).side;
            law.material_side=side.data(); law.material_side_size=side.size();
            std::vector<OperatorDirection> directions{std::move(direction)};
            const MaterialRemovalView removed{removed_nodes.data(),removed_nodes.size()};
            result.local=evaluate_operator<false>(history,parameters,compact_fields.coordinates.data(),compact_fields.velocity.data(),
                compact_fields.increment.data(),compact_fields.mass.data(),view->nodes.size(),directions,&owner_workspace,
                nullptr,removal_event ? &removed : nullptr,
                view->nodes.empty() ? EndpointCoordinates{} : EndpointCoordinates{compact_fields.rows.data()+7,10});
            merge_cp_statistics(result.local.law.cp,stats); counters.law_candidates+=Node(directions[0].law.candidates.size());
            if(!policy.reverse) { result.local.searched=true; result.local.forward_counts[7]=Node(queries.size()); }
            capture_damped(history,*view); history.previous_coordinates=compact_fields.coordinates; history.previous_damping.reset();
        });
        if(policy.reverse) { result.evidence.values["n_bmaster_eroded"]=result.evidence.values.at("n_master_eroded"); result.evidence.values["n_master_eroded"]=0.; }
        return result;
    }
    NativeDistributedResult evaluate(ContactHistory& history,const ContactParameters& parameters,
                                     MatrixView displacement,MatrixView velocity,MatrixView mass,
                                     const double* cell_activity=nullptr,size_t activity_count=0) {
        comm->require_main_thread();
        return evaluate_nodal(history,parameters,displacement,velocity,mass,cell_activity,activity_count);
    }
    void commit(NativeDistributedResult& result) noexcept {
        accounting=std::move(result.accounting);
        current=result.view; previous_coordinates=std::move(result.completed_coordinates); ++counters.calls;
        removed_domain.reset();
    }
};
} // namespace ck
