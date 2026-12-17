// Complete local selected-candidate transaction. No Python or MPI callbacks.
#pragma once
#include <cstdint>
#include <cstdio>
#include "state.hpp"
#include "law.hpp"
#include "tangent.hpp"
#include "geometry_fd.hpp"
#include "membership.hpp"
#include "features.hpp"
#include "force_work.hpp"
#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <tuple>

namespace ck {
// an entry table's per-node CSR, validated once where it is parsed: the offsets start at
// 0, never decrease and end at the entry count; the entry indices (when given) are a permutation of the entries, so
// the pair measure's reads stay inside the table
inline void validate_entry_csr(const Node* ptr,size_t offsets,const Node* index,size_t count) {
    if(offsets<1 || ptr[0]!=0 || ptr[offsets-1]<0 || size_t(ptr[offsets-1])!=count)
        throw std::invalid_argument("invalid contact entry table: the node offsets must run from 0 to the entry count");
    for(size_t i=1;i<offsets;++i)
        if(ptr[i]<ptr[i-1]) throw std::invalid_argument("invalid contact entry table: decreasing node offsets");
    if(!index) return;
    std::vector<unsigned char> seen(count,0);
    for(size_t k=0;k<count;++k) {
        const Node e=index[k];
        if(e<0 || size_t(e)>=count || seen[size_t(e)])
            throw std::invalid_argument("invalid contact entry table: the node entries must be a permutation of the entries");
        seen[size_t(e)]=1;
    }
}
// (objective pair measure) a face table's loops: face offsets from 0 to the entry count, each face's entries naming
// that face, orientation signs +1 / -1 (surface.py face_share_arrays). Every offset is checked before any entry is
// read (validate_entry_csr's order): non-decreasing from 0 to the count keeps every face range inside the entries
inline void validate_entry_loops(const Node* ptr,size_t offsets,const Node* faces,const signed char* signs,size_t count) {
    if(offsets<1 || ptr[0]!=0 || ptr[offsets-1]<0 || size_t(ptr[offsets-1])!=count)
        throw std::invalid_argument("invalid contact entry loops: the face offsets must run from 0 to the entry count");
    for(size_t i=1;i<offsets;++i)
        if(ptr[i]<ptr[i-1]) throw std::invalid_argument("invalid contact entry loops: decreasing face offsets");
    for(size_t f=0;f+1<offsets;++f)
        for(Node k=ptr[f];k<ptr[f+1];++k)
            if(faces[k]!=Node(f)) throw std::invalid_argument("invalid contact entry loops: an entry outside its face's loop");
    for(size_t k=0;k<count;++k)
        if(signs[k]!=1 && signs[k]!=-1) throw std::invalid_argument("invalid contact entry loops: signs must be +1 or -1");
}
// upper is an outward squared-distance bound [m^2].
struct ExposedFaceChoice { Node node=-1,face=-1; V3 point{}; double upper=0.; };
struct ContactParameters {
    double kn=0, cn=0, kt=0, cap=0, mu=0, tau=0, dt=0, time=0, grace=0, h=0;
    double pen_warn=0, cbrt_eps=0;
    Node step=0;
    Node previous_step=-1;
    bool check_recall=false,recall_warned=false;
    int threads=1, reduction_block=8192;
    bool use_tau=false, spring_only=false, speculative=false, geometry=false;
    bool fric_debug=false, viz=false, dump=false;
    bool reverse_reset=false;
    std::array<Node,3> reverse_filter{};
    bool overlap_offset=true;
    bool removal_event=false; // execution-owner zero-X material transition, never a configuration option
    std::vector<ExposedFaceChoice> exposed_faces; // evaluation-local, geometrically certified selection only
    bool exposed_retry=false;
    int kn_mode=3;                    // public native model tag; only the nodal equation is admitted
    double penalty_multiplier=0;                // beta times the owning-pass weight
    bool record=false;   // output.contact_diagnostics: the per-birth record's rows (imppy/contact/record.py), live calls only
    bool one_body=true;  // Closed-body eligibility: excluded faces neither block nor supply normals;
                         // the rim rule decides shared features. False uses face-wise eligibility.
                         // Supplied by ContactTopology.one_body.
};
// The per-birth record: fixed-width rows of doubles, appended
// in the transaction's own order by the producers below and mirrored row for row by imppy/contact/record.py. Integers are
// exact in a double. -1 pads a face's vertex slots; previous_face -2 = no record, -1 = transferred.
constexpr size_t RECORD_ADMIT=33, RECORD_RELEASE=14, RECORD_REJECT=14, RECORD_FLIP=10, RECORD_PAIR=14, RECORD_COUNT=16;
// Forward witness: fselect / fcensus / frelease widths and FW_* bits mirror record.py.
constexpr size_t RECORD_FSELECT=33, RECORD_FCENSUS=12, RECORD_FRELEASE=20;
constexpr std::int64_t FW_FACE_SWITCH=1, FW_GRAZING_LOADED=2, FW_HYST=4, FW_FAR=8, FW_ELIG=16, FW_FAR_FAIL=32, FW_FALLBACK=64;
constexpr std::int64_t FW_TRIGGERS=FW_FACE_SWITCH|FW_GRAZING_LOADED|FW_HYST|FW_FAR|FW_ELIG|FW_FAR_FAIL;
constexpr std::int64_t FW_CAPTURED=128;     // (capture) a captured node's query: kept, a qualifier (no trigger, no census column)
struct ContactCandidate {
    bool full_nearest=false; // Evaluation-local proof from a complete current all-owner/all-face search.
    Node node=-1, face=-1;
    double d2=0, gap=0, dip=0;
    std::vector<double> vertices, weights;
    V3 normal{};
    std::optional<V2> xieta;
    bool reset=false, well_formed=true;
    bool membership=false;      // admitted by the body-membership rule of the reverse selection
    // the membership rule's evidence: the candidate's gap and dip before the flip, the query's candidate-set
    // size, whether the unfiltered nearest replaced the winner, whether the sign was forced
    double flip_gap=NAN, flip_dip=NAN;
    Node flip_lanes=0;
    bool flip_replaced=false, flipped=false;
    // the forward selection's evidence:
    // hyst_kept / far_nearer levels (0-3, tracked phase), far_fail (0 / 1), elig_fail (0 / 1, -1 when the far reset fired
    // first: eligibility not called), the fallback's eligibility rejections, whether the query reached the fallback
    std::int64_t fw_hyst=0, fw_far=0;
    int fw_far_fail=0, fw_elig_fail=0, fw_elig_rejects=0;
    bool fw_fallback=false;
    // the selected lane is not nearer than every shadow face: -1 certified (no
    // rim), 0 inside, 1 outside (sides from the certified membership), 2 undecided (the law admits nothing new);
    // rim_width = d_sel - d_shadow, rim_reason the nearest shadow face's (0 eroded / floor, 1 validity, 2 noncontact)
    int rim=-1, rim_reason=-1;
    double rim_width=NAN;
};
struct NodalContinuationCells {
    MembershipCells cells;
    std::vector<Node> elements;
};
inline bool contact_in_grace(const ContactHistory& history,const ContactParameters& p,Node node) {
    const auto step=history.active_step.find(node); const auto t=history.active_time.find(node);
    if(!step || *step<0 || !t || !std::isfinite(p.grace) || p.grace<0) return false;
    const double elapsed=p.time-*t;
    return p.step>=*step && std::isfinite(elapsed) && elapsed>=0 &&
        (p.step-*step<=2 || elapsed<=p.grace);
}
// As in state.py, scale only if squaring near the quarter-length limit
// risks overflow or subnormal rounding. Both callers validate h first.
inline bool within_continuity_limit(V3 delta,double h) {
    if(h<4*std::sqrt(std::numeric_limits<double>::min()) ||
       h>std::sqrt(std::numeric_limits<double>::max())) {
        int exponent;
        h=std::frexp(h,&exponent);
        for(double& component:delta) component=std::ldexp(component,-exponent);
    }
    return norm3_fresh(delta)<=.25*h;
}
// selection.py nodal_certified uses the same operations: whether a forward
// winner's squared distance d2 is certified the NEAREST of the whole current boundary: d2 <= R0^2 - allowance, R0 =
// sqrt(2) h_contact (every face's screen / box radius exceeds it), the allowance rim_test's / the eligibility's
// 256 eps ((d2 + sqrt(d2) rho) + eps rho^2), rho the largest coordinate magnitude of x and the winner's face
inline bool nodal_certified(double d2,const V3& x,const std::vector<V3>& pts,double R0) {
    const double eps=std::numeric_limits<double>::epsilon();
    double radius=pyfloat::npmax(pyfloat::npmax(std::abs(x[0]),std::abs(x[1])),std::abs(x[2]));
    double face=-INFINITY;
    for(const auto& q:pts) for(int k=0;k<3;++k) face=pyfloat::npmax(face,std::abs(q[k]));
    radius=pyfloat::pymax(radius,face);
    const double allowance=256.*eps*((d2+std::sqrt(d2)*radius)+eps*radius*radius);
    return d2<=R0*R0-allowance;
}
// law.damping_norm_bound: normal damping also changes a total-force Coulomb limit on a sliding branch.
inline double damping_norm_bound(double coefficient,double mu,bool sliding,bool spring_only) {
    if(spring_only || !sliding) return coefficient;
    return coefficient*std::hypot(1.,mu);
}
// Stable integer tags at the diagnostic/probe boundary.
enum ReleaseOutcome : int {
    RELEASE_CLEAR=0, RELEASE_OVERLAP=1, RELEASE_WITHIN_OFFSET=2,
    RELEASE_UNCLASSIFIED=3, RELEASE_TRANSFERRED_LOADED=4, RELEASE_REMOVED_MATERIAL=5
};
enum ReleaseSupport : int {
    SUPPORT_NOT_APPLICABLE=0, SUPPORT_DELAYED=1, SUPPORT_UNDECIDED=2,
    SUPPORT_RETAINED=3, SUPPORT_UNEVALUATED=4
};
struct ContactDirection {
    bool reverse=false, carries_force=true;
    std::vector<ContactCandidate> candidates;
    // (forward witness) the selection's own counters of this evaluation, for the census identities: tracked-phase
    // resets and fallback queries (selection.hpp counts[1] / counts[7]); -1 when not a forward selection
    double fw_track_reset=-1., fw_global_path=-1.;
    bool fw_witness=false;     // the selection's witness flag: serial only (MPI: off)
    std::vector<std::int64_t> fw_capture;   // (capture) the captured node ids, sorted (empty: none)
    // One-body feature topology, shared geometry and selected-face evidence
    // used by this direction's rim rule (nullptr: no one-body evidence).
    const FeatureEvidence* features=nullptr;
    // the carriers' validity mask per law face (validity-masked, live by activity: nts.py _fwd_masked / _rev_masked):
    // owner-validity classification -- a live pair whose carrier is masked follows the selection (selection is silent: no masked face evaluated
    // nearer by the tie margin).
    std::vector<unsigned char> validity_masked;
    // Reference owner-cell corner CSR for the master volume-derived birth stiffness.
    const Node *owner_offsets=nullptr,*owner_vertices=nullptr;
    size_t owner_faces=0;
    // Read-only views; the input adapter or immutable compact topology owns
    // these buffers until the complete transaction has returned.
    const Node *neighbor_offsets=nullptr,*neighbor_indices=nullptr;
    size_t neighbor_faces=0;
    const double* areas=nullptr;
    size_t areas_size=0;
    // Reference all-face layer stiffness per unit area for the retained-orphan support path.
    const double* face_stiffness=nullptr;
    size_t face_stiffness_size=0;
    // (nodal penalty reference, kn_mode 3) the slave side's per node nodal layer stiffness K_s [N/m], reference tributary
    // A_s [m^2] and damping time constant tau [s] (surface.LayerStiffness *_K / *_A / *_tau); the master side's per face
    // layer stiffness per unit area M / h [Pa/m] is face_stiffness
    const double *node_K=nullptr,*node_A=nullptr,*node_tau=nullptr;
    size_t node_K_size=0,node_A_size=0,node_tau_size=0;
    // (nodal) unique reference volume elements and the node's active assembled elastic diagonal block. The binding
    // retains these read-only arrays for the whole transaction; element / node CSR order is surface.ElementBlocks'.
    const Node *volume_ptr=nullptr,*volume_vertices=nullptr,*volume_entry_element=nullptr;
    const Node *node_volume_ptr=nullptr,*node_volume_entries=nullptr,*master_elements=nullptr;
    const double *volume_values=nullptr,*volume_mean_block=nullptr,*node_block=nullptr,*node_block_max=nullptr;
    const double *reference_coordinates=nullptr,*volume_activity=nullptr;
    size_t volume_cells=0,volume_entries=0,volume_nodes=0,master_elements_size=0,reference_nodes=0;
    // MPI volume corners are immutable reference-only data, without current
    // field ghosts. Master owner data follows compact face order separately.
    const double *volume_corner_coordinates=nullptr,*master_volume_scale=nullptr;
    size_t volume_corner_rows=0,master_volume_faces=0;
    const MembershipIndex* membership=nullptr;   // the master's live cells: the record's inside flag (reverse)
    // Complete immutable target-body topology; activity and coordinates stay
    // current. Its live index is constructed only for a rejected loaded deep
    // continuation, independently of selectable boundary-face custody.
    std::shared_ptr<const NodalContinuationCells> continuation_membership;
    // Distributed nodal custody receives the same union verdict from the physical cell owners.
    const int* material_side=nullptr;
    size_t material_side_size=0;
    // Serial event-only sides are sparse; they must not replace reverse membership.
    const int* body_side=nullptr;
    size_t body_side_size=0;
    // the forward search's prepass exclusions for the record: the slave-set size,
    // the eroded and z-skipped counts, the excluded rows (eroded: every node; z-skipped: those holding a pair record)
    bool record_prepass=false;
    size_t record_slaves=0,record_eroded=0,record_skipped=0;
    std::vector<std::pair<Node,int>> record_excluded;
    void measures(const std::vector<double>& values) { areas=values.data(); areas_size=values.size(); }
    // Slave-body reference shares, outward normals (3 per entry), orientation
    // kinds and per-node CSR; optional participation masks and retained orphan
    // areas complete the support table. areas above is the nodal reporting
    // measure, independently of the volume-based episode stiffness.
    bool entries_present=false;
    const double *entry_shares=nullptr,*entry_normals=nullptr;
    const unsigned char* entry_oriented=nullptr;
    const Node *entry_ptr=nullptr,*entry_index=nullptr;
    size_t entry_nodes=0,entry_count=0;
    const unsigned char* participation=nullptr;
    size_t participation_size=0;
    const double* retained_area=nullptr;
    size_t retained_size=0;
    // the frame of the entries' normals: a FACE table's
    // loops (entry_loop_ptr: faces + 1 offsets into entry_vertices) and orientation signs give each entry's face normal
    // at current coordinates; delivered_normals marks loopless entry rows.
    const Node *entry_vertices=nullptr,*entry_faces=nullptr,*entry_loop_ptr=nullptr;
    const signed char* entry_signs=nullptr;
    size_t entry_loop_faces=0;
    bool delivered_normals=false;
    bool retained_node(Node node) const {
        return retained_area && node>=0 && size_t(node)<retained_size && !std::isnan(retained_area[node]);
    }
    // law.nodal_contact_scale, evaluated at BIRTH only. The objective frame uses the slave's first share-table face;
    // the opposing frame uses the actual selected face. No projected surface area enters this numerical scale.
    std::array<double,3> nodal_contact_scale(Node node,const V3& nc,const std::vector<int64_t>& master_loop,
                                            Node master_face,const double* coords,size_t nv) const {
        if(!entries_present || !entry_ptr || !entry_index || !entry_faces || !entry_loop_ptr || !entry_vertices
           || node<0 || size_t(node)>=entry_nodes || size_t(node)>=volume_nodes)
            throw std::invalid_argument("nodal contact: missing slave face / volume contact frame");
        const Node lo=entry_ptr[node],hi=entry_ptr[node+1];
        if(lo==hi) throw std::invalid_argument("nodal contact: slave node has no surface face for its contact frame");
        const Node entry=entry_index[lo];
        if(entry<0 || size_t(entry)>=entry_count) throw std::invalid_argument("invalid nodal contact frame entry");
        const Node face=entry_faces[entry];
        if(face<0 || size_t(face)>=entry_loop_faces) throw std::invalid_argument("invalid nodal contact frame face");
        std::vector<int64_t> slave_loop;
        for(Node k=entry_loop_ptr[face];k<entry_loop_ptr[face+1];++k) slave_loop.push_back(entry_vertices[k]);
        const V3 ns=rotate_material(nc,material_frame(slave_loop,coords,nv),
                                   material_frame(slave_loop,reference_coordinates,reference_nodes));
        auto quadratic=[](const double* b,const V3& n) {
            const double bx=(b[0]*n[0]+b[3]*n[1])+b[5]*n[2];
            const double by=(b[3]*n[0]+b[1]*n[1])+b[4]*n[2];
            const double bz=(b[5]*n[0]+b[4]*n[1])+b[2]*n[2];
            return (n[0]*bx+n[1]*by)+n[2]*bz;
        };
        auto extent=[&](Node e,const V3& n) {
            if(e<0 || size_t(e)>=volume_cells) throw std::invalid_argument("invalid nodal contact volume element");
            auto reference_row=[&](Node k) {
                if(volume_corner_coordinates) {
                    if(k<0 || size_t(k)>=volume_corner_rows) throw std::invalid_argument("invalid nodal reference-only corner");
                    return V3{volume_corner_coordinates[3*k],volume_corner_coordinates[3*k+1],volume_corner_coordinates[3*k+2]};
                }
                const Node v=volume_vertices[k];
                return V3{reference_coordinates[3*v],reference_coordinates[3*v+1],reference_coordinates[3*v+2]};
            };
            double low=0.,high=0.;
            const V3 anchor=reference_row(volume_ptr[e]);
            for(Node k=volume_ptr[e];k<volume_ptr[e+1];++k) {
                const V3 x=sub(reference_row(k),anchor);
                const double value=(x[0]*n[0]+x[1]*n[1])+x[2]*n[2];
                if(value<low) low=value;
                if(value>high) high=value;
            }
            const double width=high-low;
            if(!std::isfinite(width) || !(width>0.)) throw std::invalid_argument("invalid nodal contact element extent");
            return width;
        };
        const double Ks=quadratic(node_block+6*size_t(node),ns);
        double As=0.;
        for(Node k=node_volume_ptr[node];k<node_volume_ptr[node+1];++k) {
            const Node e=volume_entry_element[node_volume_entries[k]];
            if(volume_activity && !std::isfinite(volume_activity[e]))
                throw std::invalid_argument("nonfinite nodal volume activity");
            if(!volume_activity || volume_activity[e]>0.) As+=volume_values[e]/extent(e,ns);
        }
        if(master_volume_scale) {
            if(master_face<0 || size_t(master_face)>=master_volume_faces || !owner_offsets || !owner_vertices)
                throw std::invalid_argument("invalid distributed nodal master owner");
            const V3 nm=rotate_material(nc,material_frame(master_loop,coords,nv),
                                       material_frame(master_loop,reference_coordinates,reference_nodes));
            auto reference_row=[&](Node v) {
                if(v<0 || size_t(v)>=reference_nodes) throw std::invalid_argument("invalid distributed nodal master corner");
                return V3{reference_coordinates[3*v],reference_coordinates[3*v+1],reference_coordinates[3*v+2]};
            };
            const Node first=owner_offsets[master_face],last=owner_offsets[master_face+1];
            if(first==last) throw std::invalid_argument("empty distributed nodal master owner");
            const V3 anchor=reference_row(owner_vertices[first]);
            double low=0.,high=0.;
            for(Node k=first;k<last;++k) {
                const V3 x=sub(reference_row(owner_vertices[k]),anchor);
                const double value=(x[0]*nm[0]+x[1]*nm[1])+x[2]*nm[2];
                if(value<low) low=value;
                if(value>high) high=value;
            }
            const double width=high-low;
            if(!std::isfinite(width) || !(width>0.)) throw std::invalid_argument("invalid distributed nodal master extent");
            const double* scale=master_volume_scale+8*size_t(master_face);
            const double master_stiffness_per_area=quadratic(scale+1,nm)/(scale[0]/width);
            return {Ks,As,master_stiffness_per_area};
        }
        if(master_face<0 || size_t(master_face)>=master_elements_size)
            throw std::invalid_argument("invalid nodal contact master face owner");
        const Node master=master_elements[master_face];
        if(master<0 || size_t(master)>=volume_cells) throw std::invalid_argument("invalid nodal contact master element");
        const V3 nm=rotate_material(nc,material_frame(master_loop,coords,nv),
                                   material_frame(master_loop,reference_coordinates,reference_nodes));
        const double master_stiffness_per_area=quadratic(volume_mean_block+6*size_t(master),nm)
                                               /(volume_values[master]/extent(master,nm));
        return {Ks,As,master_stiffness_per_area};
    }
    bool neighbor_of(Node face,Node candidate) const {
        if(face<0 || size_t(face)>=neighbor_faces) return false;
        for(auto k=neighbor_offsets[face];k<neighbor_offsets[face+1];++k)
            if(neighbor_indices[k]==candidate) return true;
        return false;
    }
    bool rigid_master=false;
    std::vector<double> activity;
    std::vector<bool> eroded;
    std::function<bool(Node)> masked_face;   // certificates on demand; eroded is the complete mask otherwise
    size_t masked_faces=0;
    V3 bounds_min{},bounds_max{};
    double z_threshold=INF,activity_threshold=0;
    Node master_active=1;
};
// accounting.py _evidence_max: the first nonfinite sample stays; finite samples take Python max(a, b)
inline double evidence_max(double a,double b) {
    return !std::isfinite(a) ? a : !std::isfinite(b) ? b : pyfloat::pymax(a,b);
}
// Work increments and event counts for a contact evaluation or topology change.
// The channel names and SUM/MAX reduction order are shared with state.py.
struct ContactStepAccum {
    double released_E=0, released_Et=0, overlap_accepted=0, overlap_accepted_max=0;
    double area_remark=0, weight_remark=0, onset_weight=0, weight_remark_n=0, weight_remark_t=0;
    double slip_kink=0, transport_loss=0, regrace_Et=0, sep_E=0;
    double weight_gross=0, weight_gross_n=0, weight_gross_t=0, area_gross=0, onset_gross=0;
    double onset_weight_n=0, onset_weight_t=0;       // (PASSIVE split) the onset channel's normal / tangential shares
    Node overlap_accepted_n=0, transport_fallback_n=0, regrace_n=0, sep_events=0;
    double trunc_abs=0;   // sum of endpoint-rule indicators 1/2 |dF . du| over pair-steps [J]
    // pairs released at the sweep while still penetrating (raw - g0 > 0), inside the erased offset
    // (0 < raw <= g0), or without a stored normal (or point, unloaded) (deactivation_lane)
    Node deact_overlap_n=0, deact_overlap_passive_n=0, deact_unclassified_n=0;
    Node deact_transfer_loaded_n=0;      // ... transferred pairs (no stored point) still loaded (fn > 0)
    // sweep releases (lanes 1 / 4) whose master material the deletion removed (lane 5); the stored energy deletion
    // released [J] (the sweep: lane 5's energy + released tangent energy; a rebuild: the transfers' released tangent
    // energy); the lane-1 releases with no not-excluded holder of x_{n-1}
    // (delayed), those blocked only by undecided holders (undecided) and the rest (firm: certified live-material support) -- the partition
    // of the evaluated unbooked lane-1 releases -- and the reverse pass's shares
    Node deact_deletion_n=0, deact_delayed_n=0, deact_undecided_n=0, deact_firm_n=0;
    Node deact_overlap_rev_n=0, deact_delayed_rev_n=0, deact_undecided_rev_n=0, deact_firm_rev_n=0;
    Node deact_unevaluated_n=0;     // eligible releases the context could not evaluate (deletion_measured False)
    double deletion_E=0;
};
// Lifecycle mixed-reduction order; callbacks receive a name, typed reference
// and MAX flag. Other channels use SUM. Keep the independent Python rule in
// state.py MAXIMUM_FIELDS in agreement.
template<class Function> void visit_contact_step_accum(ContactStepAccum& a,Function&& f) {
#define CHANNEL(n) f(#n,a.n,false)
    CHANNEL(released_E); CHANNEL(released_Et); CHANNEL(overlap_accepted); CHANNEL(overlap_accepted_n);
    f("overlap_accepted_max",a.overlap_accepted_max,true);
    CHANNEL(area_remark); CHANNEL(weight_remark); CHANNEL(onset_weight);
    CHANNEL(weight_remark_n); CHANNEL(weight_remark_t); CHANNEL(slip_kink); CHANNEL(transport_loss);
    CHANNEL(transport_fallback_n); CHANNEL(regrace_n); CHANNEL(regrace_Et); CHANNEL(sep_events); CHANNEL(sep_E);
    CHANNEL(weight_gross); CHANNEL(weight_gross_n); CHANNEL(weight_gross_t); CHANNEL(area_gross); CHANNEL(onset_gross);
    CHANNEL(onset_weight_n); CHANNEL(onset_weight_t);
    CHANNEL(trunc_abs); CHANNEL(deact_overlap_n); CHANNEL(deact_overlap_passive_n); CHANNEL(deact_unclassified_n);
    CHANNEL(deact_transfer_loaded_n);
    CHANNEL(deact_deletion_n); CHANNEL(deletion_E); CHANNEL(deact_delayed_n); CHANNEL(deact_undecided_n);
    CHANNEL(deact_firm_n); CHANNEL(deact_overlap_rev_n); CHANNEL(deact_delayed_rev_n);
    CHANNEL(deact_undecided_rev_n); CHANNEL(deact_firm_rev_n); CHANNEL(deact_unevaluated_n);
#undef CHANNEL
}
// (nts.py DeletionContext the same) the end-of-step sweep's view for the deletion lane: every cell of the adjacency
// (CSR corner rows, body), each node's body (1 bullet, 0 plate: a release's master body is 1 - its slave's), the
// activity at n, the cells the rebuild preceding n deleted; valid only when supplied
struct DeletionView {
    bool valid=false;
    size_t n_el=0;
    const Node *offsets=nullptr,*vertices=nullptr,*body=nullptr,*node_body=nullptr;
    const double* activity=nullptr;
    std::vector<unsigned char> deleted;
};
// Event-only owner-domain proof: the same point was INSIDE the complete old
// material union and is OUTSIDE its fixed-coordinate, deletion-only subset.
// The controller owns the mask for this one evaluation; it is not history.
struct MaterialRemovalView {
    const unsigned char* nodes=nullptr;
    size_t size=0;
};
struct ContactResult {
    ContactStepAccum acc;
    bool deletion_measured=false;     // the deletion lane evaluated (its cells supplied: nts.py 'deletion_measured')
    double total_area=0,max_pen=0,max_traction=0,fric_power=0,fric_dD=0,damp_power=0;
    // Current node measure over admitted pairs; births without positive nodal
    // material support are counted per pass [forward, reverse].
    double total_area_node=0;
    std::array<std::int64_t,2> rejected_no_support{};
    double deep_tracked_max=0,deep_skip_max=0,geom_fd_row_max=0,switch_residue=0,onset_tau_sum=0;
    double dt_pair=1e9,stored=0,phantom=0,opp_max=0;
    double offset_max=0;   // (PASSIVE) the largest g0 among the admitted pairs [m]
    // Unused packed-row slots are zero; public fields select current side/shadow evidence only.
    std::array<double,23> rim_forward{},rim_reverse{};
    double balance_force=0,balance_moment=0,balance_normal=0,balance_tangent=0;
    Node active=0,capped=0,pen_warn=0,onset_hist=0,onset_nohist=0,switches=0,geom_fail=0;
    int64_t frame_fallback=0;   // live face changes whose old face was degenerate: raw s_old
    std::array<int64_t,3> membership_outcome{};   // membership-admitted candidates: admitted, deep, other
    double membership_flip_max=0;                 // their largest forced depth |x - x_c|
    Node candidate_invalid=0,opp_invalid=0,opp_deep=0,opp_n=0,deep_tracked=0,deep_skip=0;
    Node reverse_rejected=0,forward_rejected_engaged=0,reverse_rejected_engaged=0,plate_eroded=0;
    std::array<Node,3> rejected_by{};
    V3 moment_n{},moment_t{};
    std::vector<double> force,history_force,stiffness,damping,slip_magnitudes;
    std::vector<double> viz_pen,viz_mask,viz_reaction;
    struct PairRecord { ContactCandidate candidate; double pen=0,area=0; V3 force{}; };
    std::vector<PairRecord> forward_pairs,reverse_pairs;
    struct DumpRecord {
        bool reverse=false,fresh=false,reset=false;
        Node node=0,face=0,old_face=0,previous_size=0;
        std::vector<double> values,forward_values;
        std::optional<bool> old_eroded,neighbor;
    };
    std::vector<DumpRecord> dump;
    // the per-birth record (ContactParameters::record): admissions at a face change, sweep releases,
    // rejections, membership flips, admitted pairs, one completeness row per direction
    std::vector<double> record_admit,record_release,record_reject,record_flip,record_pair,record_count;
    std::vector<double> record_fselect,record_fcensus,record_frelease;     // the forward witness
    CpStats cp;
    FdStats fd;
};
// One forward direction's reporting state. History and geometry stay with
// pair_eligibility. It borrows capture/output buffers and copies query operands into its row.
class ForwardSelectionRecord {
    Node step;
    const std::vector<std::int64_t>& capture;
    std::vector<double>& selected;
    std::vector<double>& summaries;
    std::array<double,RECORD_FSELECT> values{};
    std::array<double,8> counts{};
    bool pending=false;
public:
    ForwardSelectionRecord(Node at,const std::vector<std::int64_t>& captured,
                           std::vector<double>& rows,std::vector<double>& census)
        :step(at),capture(captured),selected(rows),summaries(census) {}
    bool has_query() const { return pending; }
    void emit() {
        if(!pending) return;
        const std::int64_t bits=std::int64_t(values[3]);
        counts[0]+=1.;
        const std::int64_t flags[7]={FW_FACE_SWITCH,FW_GRAZING_LOADED,FW_HYST,FW_FAR,FW_ELIG,FW_FAR_FAIL,FW_FALLBACK};
        for(size_t k=0;k<7;++k) counts[1+k]+=(bits & flags[k]) ? 1. : 0.;
        // A captured query keeps its row, triggered or not (record.emit_forward_selection mirrors this).
        const bool captured=std::binary_search(capture.begin(),capture.end(),std::int64_t(values[1]));
        if(captured) values[3]=double(bits|FW_CAPTURED);
        if((bits & FW_TRIGGERS) || captured) selected.insert(selected.end(),values.begin(),values.end());
        pending=false;
    }
    void open(const ContactCandidate& c,Node previous_face,const std::vector<Node>* vertices,double previous_force) {
        // Compare packet indices as integer history IDs, preserving multiplicity.
        const bool switched=c.face>=0 && vertices &&
            !std::is_permutation(c.vertices.begin(),c.vertices.end(),vertices->begin(),vertices->end(),
                [](auto a,auto b) { return Node(a)==Node(b); });
        double nw=0.;
        if(c.face>=0) for(double wv:c.weights) nw+=wv>0. ? 1. : 0.;
        const std::int64_t bits=(switched ? FW_FACE_SWITCH : 0)|(c.fw_hyst>=1 ? FW_HYST : 0)|(c.fw_far>=1 ? FW_FAR : 0)|
            (c.fw_elig_fail==1 ? FW_ELIG : 0)|(c.fw_far_fail==1 ? FW_FAR_FAIL : 0)|(c.fw_fallback ? FW_FALLBACK : 0);
        values.fill(NAN);
        values[0]=double(step); values[1]=double(c.node); values[2]=0.; values[3]=double(bits);
        values[4]=double(c.fw_hyst); values[5]=double(c.fw_far); values[6]=double(c.fw_far_fail);
        values[7]=double(c.fw_elig_fail); values[8]=double(c.fw_elig_rejects); values[9]=c.fw_fallback ? 1. : 0.;
        values[10]=double(c.face);
        for(size_t k=0;k<4;++k) values[11+k]=c.face>=0 && k<c.vertices.size() ? c.vertices[k] : -1.;
        values[15]=c.face>=0 ? c.d2 : NAN;
        values[18]=nw; values[19]=double(previous_face);
        for(size_t k=0;k<4;++k) values[20+k]=vertices && k<vertices->size() ? double((*vertices)[k]) : -1.;
        values[24]=previous_force; values[25]=-1.; values[32]=-1.;
        pending=true;
    }
    void decision(const ContactCandidate& c,int reason) {
        values[16]=c.gap; values[17]=c.dip; values[25]=double(reason);
        if(reason==0 && values[24]>0.) values[3]=double(std::int64_t(values[3])|FW_GRAZING_LOADED);
    }
    void previous_geometry(const V3& point,const V3& normal,bool valid) {
        for(size_t k=0;k<3;++k) { values[26+k]=point[k]; values[29+k]=normal[k]; }
        values[32]=valid ? 0. : 1.;
    }
    void finish(double track_reset,double global_path) {
        emit();
        const std::array<double,RECORD_FCENSUS> census{double(step),0.,counts[0],counts[1],counts[2],
            counts[3],counts[4],counts[5],counts[6],counts[7],track_reset,global_path};
        summaries.insert(summaries.end(),census.begin(),census.end());
    }
};
class ContactExecution {
    ContactHistory& s;
    const ContactParameters& p;
    const double *coords,*velocity,*du,*mass;
    EndpointCoordinates previous_coordinates,work_coordinates;
    size_t nv;
    bool lifecycle_mode;
    ContactResult r;
    // A physical step may contain old-boundary motion and a zero-X event.
    // Persistent activity clocks retain chronology/grace, not call identity.
    std::vector<unsigned char> admitted_nodes;
    std::set<Node> body_pending,body_outside; // event-local, never physical history
    bool admitted(Node node) const {
        return node>=0 && size_t(node)<admitted_nodes.size() && admitted_nodes[size_t(node)]!=0;
    }
    std::unordered_map<Node,std::vector<Pair>> pair_index;
    std::map<std::vector<int64_t>,FrameSpin> spin_cache;  // current anchors only, one evaluation, both roles
    std::map<std::vector<Node>,tangent_detail::FrameEnvelope> tangent_frames;
    std::map<std::pair<Node,std::vector<Node>>,tangent_detail::ChartData> tangent_charts;
    std::map<std::pair<Node,std::vector<Node>>,tangent_detail::ChartNorms> tangent_differentials;
    struct RejectedState {
        std::optional<Node> face,step,tracker;
        std::optional<double> time;
        size_t force_identity=0,observation_identity=0;
        std::vector<Pair> slip_keys;
        bool operator==(const RejectedState& other) const {
            return std::tie(face,step,tracker,time,force_identity,observation_identity,slip_keys)==
                std::tie(other.face,other.step,other.tracker,other.time,other.force_identity,other.observation_identity,other.slip_keys);
        }
    };
    struct Rejected { Node node; bool reverse; RejectedState before; };
    std::vector<Rejected> rejected;
    DeletionView deletion;     // the deletion lane's cells (deletion_view; invalid: the lane not evaluated)
    bool deletion_event=false; // evaluation-only: an empty measured census is an ordinary interval
    MaterialRemovalView removed_material;
    bool removal_certified(Node node) const {
        return removed_material.nodes && node>=0 && size_t(node)<removed_material.size &&
               removed_material.nodes[size_t(node)]!=0;
    }
    template<class T> static std::optional<T> existing(const NodeHistory<T>& channel,Node node) {
        auto value=channel.find(node); return value ? std::optional<T>(*value) : std::nullopt;
    }
    RejectedState rejection_state(Node node,bool reverse) const {
        auto slip=keys(node); std::sort(slip.begin(),slip.end());
        auto tracker=reverse ? existing(s.reverse_face,node) :
            std::optional<Node>(size_t(node)<s.tracker.size() ? s.tracker[node] : -1);
        return {existing(s.face,node),existing(s.active_step,node),tracker,existing(s.active_time,node),
                s.normal_force.identity(node),s.onset.identity(node),std::move(slip)};
    }
    V3 row(const double* a,Node n) const { return {a[3*n],a[3*n+1],a[3*n+2]}; }
    V3 vel(Node n) const { return {velocity[n],velocity[n+nv],velocity[n+2*nv]}; }
    bool original_work() const { return work_coordinates.data && previous_coordinates.data; }
    double original_force_work(const ForceMap& a,int sign,int exponent,
            const ForceMap* b=nullptr,int other_sign=1) const {
        return accurate_endpoint_work([&](auto&& scalar) {
            visit_endpoint_force_work(a,work_coordinates,previous_coordinates,sign,exponent,scalar);
            if(b)visit_endpoint_force_work(*b,work_coordinates,previous_coordinates,other_sign,exponent,scalar);
        });
    }
    double force_half_work(const ForceMap& forces) const {
        return original_work() ? original_force_work(forces,-1,-1) : -.5*nodal_work(forces,du);
    }
    bool grace(Node n) const {
        return contact_in_grace(s,p,n);
    }
    bool point(const std::vector<double>& w,const std::vector<Node>& v,V3& x) const {
        return pair_material_point(w,v,coords,nv,x);
    }
    bool deep(Node node,Node face,const ContactDirection& d,const V3& relative_new,const V3& normal) const {
        if(!(std::isfinite(p.h) && p.h>0 && grace(node))) return false;
        auto old=s.face.find(node); auto w=s.weights.find(node); auto v=s.vertices.find(node);
        if(!old || !w || !v || *old<0 || size_t(*old)>=d.neighbor_faces || face<0 || size_t(face)>=d.neighbor_faces) return false;
        if(face!=*old && !d.neighbor_of(*old,face)) return false;
        V3 previous; if(!point(*w,*v,previous)) return false;
        const auto relative_old=pair_residual(*v,*w,coords,row(coords,node));
        if(!within_continuity_limit(sub(relative_new,relative_old),p.h)) return false;
        std::vector<V3> face_points; for(auto n:*v) face_points.push_back(row(coords,n));
        V3 n0;
        if(!polygon_normal_newell_checked(face_points,n0)) return false;
        double a=norm3_scaled(n0),b=norm3_scaled(normal);
        if(!std::isfinite(a) || !std::isfinite(b) || a<=0 || b<=0) return false;
        double cosine=dot3_fresh(divs(n0,a),divs(normal,b));
        return std::isfinite(cosine) && cosine>0;
    }
    std::optional<double> onset(const std::optional<OnsetRecord>& obs,Node face,
                                const V3& relative_new,const V3& query) const {
        if(!obs || p.step<=0 || obs->step!=p.step-1 || face<0 || obs->face!=face || !std::isfinite(obs->gap) ||
           !std::isfinite(p.h) || p.h<=0) return {};
        V3 old;
        if(!point(obs->weights,obs->vertices,old)) return {};
        const auto relative_old=pair_residual(obs->vertices,obs->weights,coords,query);
        if(!within_continuity_limit(sub(relative_new,relative_old),p.h)) return {};
        return obs->gap;
    }
    std::vector<Pair> keys(Node node) const {
        std::vector<Pair> out; auto it=pair_index.find(node);
        if(it!=pair_index.end()) for(auto k:it->second) if(s.slip.contains(k)) out.push_back(k);
        return out;
    }
    void set_slip(Pair k,V3 value) {
        if(!s.slip.contains(k)) {
            auto& rows=pair_index[k.first];
            rows.erase(std::remove(rows.begin(),rows.end(),k),rows.end()); rows.push_back(k);
        }
        s.slip.set(k,value);
    }
    void tangent_residue(double work) {
        r.acc.weight_remark+=work; r.acc.weight_remark_t+=work;
        r.acc.weight_gross+=std::abs(work); r.acc.weight_gross_t+=std::abs(work);
    }
    double drop(Pair key,bool work_first=false,double* half_work=nullptr,bool price_removal=true) {
        const double energy=s.tangent_energy.get(key);
        const bool removed=p.removal_event && price_removal;
        if(removed && (!std::isfinite(energy) || energy<0.))
            throw std::invalid_argument("invalid removed tangential storage");
        // Finish the old endpoint before discarding the spring and its force map.
        const auto* force=s.tangent_force.find(key);
        const double work=force ? force_half_work(*force) : force_half_work(ForceMap{});
        if(half_work) *half_work+=work;
        r.acc.trunc_abs+=std::abs(work);
        if(work_first) tangent_residue(work);
        s.slip.erase(key); s.tangent_energy.erase(key); s.tangent_force.erase(key);
        s.normal.erase(key); s.frame.erase(key);
        if(removed) r.acc.deletion_E+=energy;
        r.acc.released_Et+=energy;
        if(!work_first) tangent_residue(work);
        return energy;
    }
    void transfer(Node node,Node old,Node face) {
        const Pair from{node,old},to{node,face};
        if((old<0 && !(old==-1 && body_pending.count(node))) || old==face || !s.slip.contains(from)) return;
        // An occupied destination keeps its spring. Only the incoming spring closes.
        if(s.slip.contains(to)) {
            drop(from);
            return;
        }
        set_slip(to,s.slip.pop(from));
        s.tangent_energy.set(to,s.tangent_energy.pop(from));
        if(s.normal.contains(from)) s.normal.set(to,s.normal.pop(from));
        if(s.tangent_force.contains(from)) s.tangent_force.set(to,s.tangent_force.pop(from));
        if(s.frame.contains(from)) s.frame.set(to,s.frame.pop(from));
    }
    Node recover(Node old,const std::vector<Pair>& initial) {
        if(old>=0 || initial.empty()) return old;
        auto primary=initial.front();
        if(body_pending.count(primary.first)) {
            primary={primary.first,-1};
            if(std::find(initial.begin(),initial.end(),primary)==initial.end())
                throw std::runtime_error("body episode handoff lost its selected tangential history");
        } else for(auto k:initial) if(s.tangent_energy.get(k)>s.tangent_energy.get(primary)) primary=k;
        for(auto k:initial) if(k!=primary) drop(k);
        return primary.second;
    }
    void observe(const ContactCandidate& c,double gap,const std::vector<Node>& vertices) {
        s.onset.set(c.node,{p.step,c.face,gap,c.weights,vertices});
    }
    void track(const ContactCandidate& c) {
        if(size_t(c.node)<s.tracker.size()) s.tracker[c.node]=c.face;
        if(c.xieta && size_t(c.node)<s.xieta.size()) s.xieta[c.node]=*c.xieta;
    }
    // Contact-pair eligibility for one direction. Reads the current staged history
    // without mutating it; only the lazy live-material index is owned here.
    // Keep this context alive across candidates: its cells must outlive the
    // index, and history reads must see earlier candidates' preparation.
    struct DirectionPairEligibility {
        const ContactExecution& execution;
        const ContactDirection& direction;
        std::optional<MembershipCells> continuation_cells;
        std::optional<MembershipIndex> continuation_index;
        DirectionPairEligibility(const ContactExecution& e,const ContactDirection& d):execution(e),direction(d) {}
        DirectionPairEligibility(const DirectionPairEligibility&)=delete;
        DirectionPairEligibility& operator=(const DirectionPairEligibility&)=delete;
        // Python counterpart: selection.ContactPairEligibility and state.nodal_episode_loaded.
        // A loaded pair has a live K_n episode with spring storage or endpoint force;
        // a memoryless damper alone does not establish a loaded episode.
        bool loaded(Node node) const {
            const auto& s=execution.s;
            if(!direction.carries_force || !s.nodal_stiffness.contains(node)) return false;
            if(s.energy.get(node)>0. || s.force.get(node)>0.) return true;
            // A total-normal-force Coulomb radius can retain tangential load
            // with zero normal spring load. Endpoint force also protects the
            // case in which its squared stored energy rounds to zero.
            auto found=execution.pair_index.find(node);
            if(found!=execution.pair_index.end()) for(const auto& key:found->second) {
                if(s.tangent_energy.get(key)>0.) return true;
                const auto* force=s.tangent_force.find(key);
                if(force) for(const auto& entry:*force)
                    if(entry.force[0]!=0. || entry.force[1]!=0. || entry.force[2]!=0.) return true;
            }
            return false;
        }
        // An unresolved loaded query refuses before this node's history is
        // changed; the caller discards the whole staged evaluation on failure.
        void require_resolved_loaded_pair(Node node,const std::string& why) const {
            if(!loaded(node)) return;
            throw std::runtime_error("nodal contact: the loaded pair of "+std::string(direction.reverse ? "plate" : "bullet")+
                " slave node "+std::to_string(node)+" has an unresolved query ("+why+") -- the reference candidate refuses "
                "an uncertified loaded gap");
        }
        int current_side(Node node) {
            const auto& d=direction;
            const auto query=execution.row(execution.coords,node);
            if(d.material_side && node>=0 && size_t(node)<d.material_side_size)
                return d.material_side[node];
            if(d.membership) return d.membership->classify(query.data(),false);
            if(!d.continuation_membership) return int(MEMBERSHIP_INDETERMINATE);
            if(!continuation_index) {
                const auto& source=*d.continuation_membership;
                continuation_cells.emplace();
                for(size_t i=0;i<source.elements.size();++i) {
                    const auto element=source.elements[i];
                    if(element<0 || size_t(element)>=d.volume_cells)
                        throw std::invalid_argument("invalid deep-continuation material element");
                    if(d.volume_activity) {
                        const double activity=d.volume_activity[element];
                        if(!std::isfinite(activity))
                            throw std::invalid_argument("nonfinite deep-continuation material activity");
                        if(!(activity>0.)) continue;
                    }
                    continuation_cells->nvert.push_back(source.cells.nvert[i]);
                    continuation_cells->refs.push_back(source.cells.refs[i]);
                    continuation_cells->vertices.insert(continuation_cells->vertices.end(),
                        source.cells.vertices.begin()+8*i,source.cells.vertices.begin()+8*(i+1));
                }
                continuation_index.emplace(*continuation_cells,execution.coords,execution.nv);
            }
            return continuation_index->classify(query.data(),false);
        }
        bool deep_continuation(Node node) {
            const auto& s=execution.s; const auto& p=execution.p;
            return loaded(node) && !s.closed.contains(node) && execution.grace(node) &&
                std::isfinite(p.h) && p.h>0. &&
                std::isfinite(s.nodal_stiffness.get(node)) && s.nodal_stiffness.get(node)>0. &&
                current_side(node)==MEMBERSHIP_INSIDE;
        }
        // Both admission gates use ORIGINAL selected-patch authority, never a
        // rounded weighted residual, to certify exact geometric coincidence.
        bool selected_patch_coincident(const ContactCandidate& c,const std::vector<Node>& vertices) const {
            std::array<V3,4> patch{};
            if(vertices.size()<=patch.size())for(size_t i=0;i<vertices.size();++i)
                patch[i]=execution.row(execution.coords,vertices[i]);
            return selected_patch_contains_exact(patch,vertices.size(),execution.row(execution.coords,c.node),c.weights,c.xieta);
        }
    };
    using AdmissionRow=std::array<double,RECORD_ADMIT>;
    static constexpr size_t no_admission=std::numeric_limits<size_t>::max();
    struct PreparedContactPoint {
        ContactCandidate candidate;
        std::vector<Node> vertices;
        V3 normal{},x{},position{},relative_du{},relative_v{},slip{};
        std::optional<V3> previous_normal;
        std::optional<OnsetRecord> previous_observation;
        double pen=0,normal_stiffness=0,tau=0,old_gap=0;
        bool fresh=false,previous_cap=false;
        std::optional<Node> previous_face;
        Node previous_tracker=-1;
        MaterialFrame frame;
        double raw_pen=0;   // (PASSIVE) the detected (geometric) overlap; pen is the law's (p_eff under the offset)
        size_t admission=no_admission; // optional pre-law row, stored separately from numerical inputs
        double area_node=0;                        // the node's current NODE measure
        // The packed law receives c_n/normal_stiffness [s]. area_report is the
        // reference tributary area A_s [m^2], separate from frozen K_n [N/m].
        double damping_time_factor=0,area_report=0; // c_n/K_n [s], A_s [m^2]
        std::optional<tangent_detail::FrictionIncrementData> history;
    };
    struct Response {
        std::array<double,contact_scalar_count> scalars;
        std::array<double,3*contact_vector_count> vectors;
        double scalar(ContactScalar field) const { return scalars[size_t(field)]; }
        V3 vector(ContactVector field) const {
            const size_t start=3*size_t(field);
            return {vectors[start],vectors[start+1],vectors[start+2]};
        }
    };
    tangent_detail::Bounds dual_bounds(const PreparedContactPoint& q,const FrameSpin& spin,
            const V3& friction,const V3& stable_relative,double kn,double kt,double damping,bool coupled,double spring,double damped_load) {
        const bool active=std::any_of(friction.begin(),friction.end(),[](double v) { return v!=0.; });
        const bool finite_history=p.mu>0. && kt>0.;
        if(finite_history&&!q.history)throw std::logic_error("friction pair lost completed-interval kinematics");
        const tangent_detail::FrameEnvelope* frame=nullptr;
        const tangent_detail::ChartData* chart=nullptr;
        auto chart_at=tangent_charts.end();
        if(active) {
            auto at=tangent_frames.find(q.frame.vertices);
            if(at==tangent_frames.end()) at=tangent_frames.emplace(q.frame.vertices,
                tangent_detail::frame_envelope(q.frame.vertices,coords,nv)).first;
            frame=&at->second;
        }
        if(active||finite_history||damping>0.||tangent_detail::strict_interior_chart(q.candidate.weights,q.candidate.xieta)) {
            const auto key=std::make_pair(q.candidate.node,q.vertices);
            chart_at=tangent_charts.find(key);
            if(chart_at==tangent_charts.end()) chart_at=tangent_charts.emplace(key,
                tangent_detail::prepare_chart(q.vertices,q.candidate.weights,coords,nv,q.candidate.node,q.candidate.xieta)).first;
            chart=&chart_at->second;
        }
        const FrameSpin* old_spin=nullptr;
        if(finite_history&&!q.history->anchors.empty()&&q.slip!=V3{}) {
            auto old=spin_cache.find(q.history->anchors);
            if(old==spin_cache.end()) old=spin_cache.emplace(q.history->anchors,
                material_spin_jacobian(q.history->anchors,coords,nv,material_frame(q.history->anchors,coords,nv))).first;
            old_spin=&old->second;
        }
        std::optional<tangent_detail::FrictionIncrementView> history;
        if(finite_history) history.emplace(tangent_detail::FrictionIncrementView{*q.history,q.frame.basis,
            coords,du,q.relative_du,q.slip,q.previous_normal,old_spin,previous_coordinates});
        std::optional<tangent_detail::DampingPositionView> damping_position;
        if(damping>0.) {
            // Damping took the chart branch above; reuse its stable stored key.
            const auto found=tangent_differentials.find(chart_at->first);
            if(found==tangent_differentials.end())throw std::logic_error("damped contact lost its preflight chart differential");
            damping_position.emplace(tangent_detail::DampingPositionView{velocity,q.relative_v,damped_load,&found->second});
        }
        double onset_coupling=0.;
        if(q.fresh&&q.tau>0.&&p.mu>0.&&kt>0.) {
            if(damping>0.&&!p.spring_only)
                throw std::invalid_argument("friction onset bound requires spring-only load with contact damping");
            if(!q.previous_observation)throw std::logic_error("friction onset derivative lost its positive gap observation");
            if(onset_fraction(q.previous_observation->gap,q.raw_pen)!=q.tau)
                throw std::invalid_argument("friction onset derivative has inconsistent gap and fraction evidence");
            onset_coupling=tangent_detail::onset_fraction_coupling(q.relative_du,q.normal,
                kt,q.previous_observation->gap,q.raw_pen);
        }
        return tangent_detail::complete_bounds(q.vertices,q.candidate.weights,q.candidate.node,q.position,q.x,
            q.normal,friction,spin,mass,nv,kn,kt,damping,p.mu,coupled,p.spring_only,
            frame,chart,spring,q.pen,history?&*history:nullptr,damping_position?&*damping_position:nullptr,
            &stable_relative,onset_coupling);
    }
    Response response(const PreparedContactPoint& q) const {
        Response out;
        double fields[4]={q.pen,q.normal_stiffness,q.fresh ? 1.-q.tau : 1.,double(q.previous_cap)};
        const auto law_drive=q.history&&!q.history->old_weights.empty()
            ? normal_averaged_drive(q.relative_du,q.previous_normal,q.normal) : q.relative_du;
        contact_law(q.normal,q.relative_v,law_drive,q.slip,q.previous_normal,fields,
                    p.kn,q.damping_time_factor,p.kt,
                    p.cap,p.mu,p.tau,p.use_tau,p.spring_only,out.scalars.data(),out.vectors.data());
        return out;
    }
    void commit(const PreparedContactPoint& q,const ContactDirection& direction,const Response& result,
                const std::vector<AdmissionRow>& admission_rows) {
        const bool reverse=direction.reverse;
        const auto relative=neg(pair_residual(q.vertices,q.candidate.weights,coords,q.position));
        Node n=q.candidate.node; Pair key{n,q.candidate.face};
        const double kn=p.kn,kt=p.kt;
        const auto tangential_increment=result.vector(ContactVector::tangential_increment);
        const auto transported_slip=result.vector(ContactVector::transported_slip);
        const auto returned_slip=result.vector(ContactVector::returned_slip);
        const auto friction=result.vector(ContactVector::friction_force);
        const auto force=result.vector(ContactVector::total_force);
        const auto history_force=result.vector(ContactVector::history_force);
        double fn=result.scalar(ContactScalar::spring_force);
        double cn=result.scalar(ContactScalar::damping_coefficient);
        double vn=result.scalar(ContactScalar::normal_velocity);
        double fdamp=result.scalar(ContactScalar::damping_force);
        double total=result.scalar(ContactScalar::total_normal_force);
        bool capped=result.scalar(ContactScalar::capped)!=0;
        bool potential=result.scalar(ContactScalar::potential_used)!=0;
        bool sliding=result.scalar(ContactScalar::sliding)!=0;
        const bool bound_coupled=friction_bound_coupled(friction,sliding,fn,total,q.normal_stiffness,p.mu,p.tau,
                                                       p.use_tau,p.spring_only,p.speculative);
        double diss=result.scalar(ContactScalar::friction_dissipation);
        double s0n2=result.scalar(ContactScalar::initial_slip_squared);
        double strn2=result.scalar(ContactScalar::transported_slip_squared);
        double et=result.scalar(ContactScalar::tangential_energy);
        const PairForceStencil force_stencil(n,q.vertices,q.candidate.weights);
        auto normal_map=force_stencil.forces(scl(fn,q.normal));
        double old_energy=s.energy.get(n),new_energy=potential ? result.scalar(ContactScalar::normal_potential) : (.5*fn)*q.pen;
        const ForceMap no_forces;
        const auto* old_normal=s.normal_force.find(n);
        const auto& previous_normal=old_normal ? *old_normal : no_forces;
        double normal_work,normal_change;
        if(original_work()) {
            const auto work=endpoint_force_work_pair(previous_normal,normal_map,work_coordinates,previous_coordinates);
            normal_work=work.mean;normal_change=work.change;
        } else {
            // Explicit-DU internals retain their original arithmetic grouping.
            const double old=-.5*nodal_work(previous_normal,du),now=-.5*nodal_work(normal_map,du);
            normal_work=old+now;normal_change=now-old;
        }
        r.acc.trunc_abs+=std::abs(normal_change);   // the normal trapezoid's 1/2 |dF . du|
        double fn_prev=s.force.get(n),scalar_work=(.5*(fn_prev+fn))*(q.pen-q.old_gap);
        if(!std::isfinite(scalar_work)) scalar_work=accurate_endpoint_work([&](auto&& scalar) {
            scalar(fn_prev,q.pen,q.old_gap,1,-1);
            scalar(fn,q.pen,q.old_gap,1,-1);
        });
        double rw=normal_work-scalar_work;
        double rs=potential ? (new_energy-old_energy)-scalar_work : .5*(fn*q.old_gap-fn_prev*q.pen);
        if(!potential && !std::isfinite(rs)) rs=accurate_endpoint_work([&](auto&& scalar) {
            scalar(fn,q.old_gap,0.,1,-1);
            scalar(fn_prev,q.pen,0.,-1,-1);
        });
        if(p.dump) {
            // Individual rounded half-works are readbacks, never the mean authority.
            const double absorb_old=force_half_work(previous_normal),absorb_new=force_half_work(normal_map);
            ContactResult::DumpRecord record;
            record.reverse=reverse; record.node=n; record.face=q.candidate.face;
            record.old_face=q.previous_tracker; record.fresh=q.fresh; record.reset=q.candidate.reset;
            record.previous_size=previous_normal.size();
            const auto& normal_drive=q.history && !q.history->old_weights.empty()
                ? q.history->current_displacement : q.relative_du;
            record.values={rw,absorb_old,absorb_new,scalar_work,fn_prev,fn,q.old_gap,q.pen,
                           norm3_fresh(normal_drive),-dot3_fresh(q.normal,normal_drive),1.};
            if(!reverse) {
                double previous_d2=q.previous_observation ? pyfloat::sq(q.previous_observation->gap) : NAN;
                record.forward_values={NAN,q.candidate.dip,std::isfinite(previous_d2) ? std::sqrt(previous_d2) : NAN,
                                       std::sqrt(q.candidate.d2)};
                if(q.previous_tracker>=0 && size_t(q.previous_tracker)<(direction.masked_face ? direction.masked_faces : direction.eroded.size()))
                    record.old_eroded=direction.masked_face ? direction.masked_face(q.previous_tracker) : bool(direction.eroded[q.previous_tracker]);
                if(q.previous_tracker>=0 && size_t(q.previous_tracker)<direction.neighbor_faces)
                    record.neighbor=direction.neighbor_of(q.previous_tracker,q.candidate.face);
            }
            r.dump.push_back(std::move(record));
        }
        s.energy.set(n,new_energy); s.force.set(n,fn);
        // scaled_force_map(...,1.0): retain elementwise multiplication semantics.
        for(auto& f:normal_map) f.force=scl(1.,f.force);
        s.normal_force.set(n,std::move(normal_map)); s.cap.set(n,capped);
        if(capped) ++r.capped;
        const double normal_loss=p.removal_event && !q.fresh ? std::max(0.,old_energy-new_energy) : 0.;
        if(p.removal_event && (!std::isfinite(old_energy)||old_energy<0.||!std::isfinite(new_energy)||new_energy<0.))
            throw std::invalid_argument("material removal needs finite nonnegative normal storage");
        if(p.removal_event) r.acc.deletion_E+=normal_loss;
        if(q.fresh) { r.acc.onset_weight+=rw; r.acc.onset_gross+=std::abs(rw); r.acc.onset_weight_n+=rw; }
        else { r.acc.weight_remark+=rw; r.acc.weight_remark_n+=rw;
            const double gross=p.removal_event ? std::abs(rw-normal_loss)+std::abs(rs) : std::abs(rw);
            r.acc.weight_gross+=gross; r.acc.weight_gross_n+=gross; }
        r.acc.area_remark+=rs; r.acc.area_gross+=std::abs(rs);
        if(!q.fresh && q.previous_face && *q.previous_face!=q.candidate.face) { ++r.switches; r.switch_residue+=rw; }
        set_slip(key,returned_slip);
        if(strn2<s0n2*(1.-1e-10)) { ++r.acc.transport_fallback_n; r.acc.transport_loss+=((.5*kt)*q.normal_stiffness)*(s0n2-strn2); }
        const FrameSpin* spin=nullptr;
        if(p.mu>0.) {
            auto at=spin_cache.find(q.frame.vertices);
            if(at==spin_cache.end()) at=spin_cache.emplace(q.frame.vertices,
                material_spin_jacobian(q.frame.vertices,coords,nv,q.frame.basis)).first;
            spin=&at->second;
        }
        auto ft=force_stencil.forces(friction);
        if(spin) {
            const auto moment=cross(relative,friction);
            for(size_t j=0;j<spin->vertices.size();++j) {
                auto at=std::find_if(ft.begin(),ft.end(),[&](const auto& entry) { return entry.node==spin->vertices[j]; });
                if(at==ft.end()) throw std::invalid_argument("contact tangent map lost a frame anchor");
                at->force=add(at->force,spin_adjoint(spin->matrix[j],moment));
            }
        }
        const auto* old_tangent_map=s.tangent_force.find(key);
        const auto& previous_tangent=old_tangent_map ? *old_tangent_map : no_forces;
        double w,tangent_change;
        if(original_work()) {
            const auto work=endpoint_force_work_pair(previous_tangent,ft,work_coordinates,previous_coordinates);
            w=work.mean;tangent_change=work.change;
        } else {
            const double old=nodal_work(previous_tangent,du),now=nodal_work(ft,du);
            w=-.5*(old+now);tangent_change=.5*(now-old);
        }
        r.acc.trunc_abs+=std::abs(tangent_change);   // tangential endpoint-rule difference, same two works
        const double old_tangent=s.tangent_energy.get(key);
        const double tangent_loss=p.removal_event ? std::max(0.,old_tangent-et) : 0.;
        if(p.removal_event && (!std::isfinite(old_tangent)||old_tangent<0.||!std::isfinite(et)||et<0.))
            throw std::invalid_argument("material removal needs finite nonnegative tangential storage");
        // The new normal load can shrink the Coulomb disk at zero motion.
        // Its return is topology loss, never physical sliding work.
        const double booked_diss=p.removal_event ? 0. : diss;
        if(p.removal_event) r.acc.deletion_E+=tangent_loss;
        double rt=(w-(et-old_tangent))-booked_diss;
        if(q.fresh) { r.acc.onset_weight+=rt; r.acc.onset_gross+=std::abs(rt); r.acc.onset_weight_t+=rt; }
        else {
            if(p.removal_event) {
                r.acc.weight_remark+=rt; r.acc.weight_remark_t+=rt;
                const double gross=std::abs(rt-tangent_loss);
                r.acc.weight_gross+=gross; r.acc.weight_gross_t+=gross;
            } else tangent_residue(rt);
            double work=-.5*dot3_fresh(add(scl(-(kt*q.normal_stiffness),transported_slip),friction),tangential_increment);
            const double radial_loss=p.removal_event ? std::max(0.,((.5*kt)*q.normal_stiffness)*strn2-et) : 0.;
            r.acc.slip_kink+=(work-(et-((.5*kt)*q.normal_stiffness)*strn2))-booked_diss-radial_loss;
        }
        s.tangent_energy.set(key,et); s.normal.set(key,q.normal);
        s.frame.set(key,q.frame);
        r.fric_power+=booked_diss/p.dt; r.fric_dD+=booked_diss;
        if(p.fric_debug) r.slip_magnitudes.push_back(sliding ? result.scalar(ContactScalar::returned_slip_length) : result.scalar(ContactScalar::trial_slip_length));
        r.moment_n=add(r.moment_n,cross(relative,scl(total,q.normal)));
        if(spin) {
            const auto normal=scl(total,q.normal),normal_history=scl(fn,q.normal);
            for(const auto& entry:ft) {
                r.moment_t=add(r.moment_t,cross(sub(row(coords,entry.node),q.position),entry.force));
                double coefficient=entry.node==n ? 1. : 0.;
                for(size_t j=0;j<q.vertices.size();++j) if(q.vertices[j]==entry.node) coefficient-=q.candidate.weights[j];
                const auto force=add(scl(coefficient,normal),entry.force),history=add(scl(coefficient,normal_history),entry.force);
                for(size_t c=0;c<3;++c) { r.force[entry.node+c*nv]+=force[c]; r.history_force[entry.node+c*nv]+=history[c]; }
            }
        } else {
            r.moment_t=add(r.moment_t,cross(relative,friction));
            for(size_t c=0;c<3;++c) { r.force[n+c*nv]+=force[c]; r.history_force[n+c*nv]+=history_force[c]; }
        }
        if(!spin) for(size_t j=0;j<q.vertices.size();++j) {
            auto node=q.vertices[j]; double weight=q.candidate.weights[j];
            for(size_t c=0;c<3;++c) { r.force[node+c*nv]-=weight*force[c]; r.history_force[node+c*nv]-=weight*history_force[c]; }
        }
        s.tangent_force.set(key,std::move(ft));
        if(spin||cn>0.||tangent_detail::strict_interior_chart(q.candidate.weights,q.candidate.xieta)) {
            FrameSpin normal_only;
            double bound_kn=kn*q.normal_stiffness,bound_kt=kt*q.normal_stiffness;
            if(!spin) {
                double tangent_multiplier=pyfloat::npmax(kt,kn*(bound_coupled?std::hypot(1.,p.mu):1.));
                bound_kn=tangent_multiplier*q.normal_stiffness;bound_kt=0.;
            }
            const auto bound=dual_bounds(q,spin?*spin:normal_only,friction,relative,bound_kn,bound_kt,cn,bound_coupled,fn,fdamp);
            r.dt_pair=pyfloat::pymin(r.dt_pair,bound.step);
            for(size_t j=0;j<bound.nodes.size();++j) {
                r.stiffness[bound.nodes[j]]+=bound.stiffness[j]; r.damping[bound.nodes[j]]+=bound.damping[j];
            }
        } else {
            double tangent_multiplier=pyfloat::npmax(kt,kn*(bound_coupled ? std::hypot(1.,p.mu) : 1.));
            double k=tangent_multiplier*q.normal_stiffness;
            const double c=damping_norm_bound(cn,p.mu,bound_coupled,p.spring_only);
            double absolute_weights=0.;
            for(double weight:q.candidate.weights) absolute_weights+=std::abs(weight);
            const double row_factor=1.+absolute_weights;
            r.dt_pair=pyfloat::pymin(r.dt_pair,pair_oscillator_step(n,q.vertices,q.candidate.weights,mass,k,c));
            r.stiffness[n]+=row_factor*k; r.damping[n]+=row_factor*c;
            for(size_t j=0;j<q.vertices.size();++j) {
                r.stiffness[q.vertices[j]]+=(row_factor*std::abs(q.candidate.weights[j]))*k;
                r.damping[q.vertices[j]]+=(row_factor*std::abs(q.candidate.weights[j]))*c;
            }
        }
        if(p.geometry) {
            // Normal/closest-point proxy: it does not differentiate the nodal spin adjoint.
            std::vector<V3> points; for(auto node:q.vertices) points.push_back(row(coords,node));
            std::vector<double> rows;
            double normal_force=dot3_fresh(force,q.normal);
            auto xi=q.candidate.xieta;
            if(xi && (!std::isfinite((*xi)[0]) || !std::isfinite((*xi)[1]))) xi.reset();
            bool ok=q.normal_stiffness>1e-30 && geometry_fd_rows(q.position,points,q.normal,normal_force,
                sub(force,scl(normal_force,q.normal)),xi,p.cbrt_eps,rows,r.cp,r.fd);
            if(!ok) ++r.geom_fail;
            else {
                for(double value:rows) r.geom_fd_row_max=pyfloat::pymax(r.geom_fd_row_max,value);
                r.stiffness[n]+=rows[0];
                for(size_t j=0;j<q.vertices.size();++j) r.stiffness[q.vertices[j]]+=rows[j+1];
            }
        }
        if(q.admission!=no_admission) { // the law's spring fn and total, the booked residue
            auto a=admission_rows[q.admission];
            a[20]=fn_prev; a[21]=fn; a[22]=total; a[23]=rw;
            // Commit-time frame diagnostic: r_frame = 1/2 (fn_prev e_old + fn e),
            // with e = s_raw - s and e_old = s_old_raw - s_old;
            // the e_old term is omitted when no previous force entered the approach (fn_prev = 0 or no s_old)
            const double e=a[13]-a[12];
            const bool old_term=fn_prev>0. && std::isfinite(a[14]) && std::isfinite(a[15]);
            a[24]=old_term ? .5*(fn_prev*(a[15]-a[14])+fn*e) : .5*(fn*e);
            for(int k=0;k<3;++k) a[29+k]=q.previous_normal ? (*q.previous_normal)[k] : NAN;
            r.record_admit.insert(r.record_admit.end(),a.begin(),a.end());
        }
        if(p.record && !p.speculative) {     // every admitted pair: the load-concentration lane's row
            std::array<double,RECORD_PAIR> f{};
            f[0]=double(p.step); f[1]=double(n); f[2]=reverse ? 1. : 0.; f[3]=double(q.candidate.face);
            for(size_t k=0;k<4;++k) f[4+k]=k<q.vertices.size() ? double(q.vertices[k]) : -1.;
            f[8]=q.raw_pen; f[9]=q.pen; f[10]=fn; f[11]=total; f[12]=q.area_report; f[13]=norm3_fresh(friction);
            r.record_pair.insert(r.record_pair.end(),f.begin(),f.end());
        }
        const double area_report=q.area_report;   // (nodal) A_s, not the coefficient carrier
        r.total_area+=area_report; r.total_area_node+=q.area_node;
        r.max_pen=evidence_max(r.max_pen,q.raw_pen);
        r.max_traction=pyfloat::pymax(r.max_traction,total/pyfloat::pymax(area_report,1e-30));

        admitted_nodes[size_t(n)]=1;   // prepared source IDs are validated against nv
        ++r.active; r.damp_power+=fdamp*std::abs(vn);
        if(p.viz) (reverse ? r.reverse_pairs : r.forward_pairs).push_back({q.candidate,q.raw_pen,area_report,force});   // (PASSIVE) the raw overlap, as the Python records
    }
    void commit_responses(const std::vector<PreparedContactPoint>& prepared,const ContactDirection& d,
                          const std::vector<AdmissionRow>& admission_rows) {
        constexpr size_t batch_size=1024;
        const bool parallel=p.threads>1 && prepared.size()>=batch_size;
        std::vector<Response> responses(parallel ? batch_size : 0);
        for(size_t start=0;start<prepared.size();start+=batch_size) {
            const auto count=std::int64_t(std::min(batch_size,prepared.size()-start));
            if(!parallel || size_t(count)<batch_size) {
                // response() reads only this immutable PreparedContactPoint and p; it
                // neither reads nor publishes the histories changed by commit.
                for(std::int64_t i=0;i<count;++i)
                    commit(prepared[start+i],d,response(prepared[start+i]),admission_rows);
            } else {
                // Fixed-size, nonallocating law only. A future throwing
                // response must capture/rethrow its failure after the join.
                #pragma omp parallel for num_threads(p.threads)
                for(std::int64_t i=0;i<count;++i) responses[i]=response(prepared[start+i]);
                for(std::int64_t i=0;i<count;++i) commit(prepared[start+i],d,responses[i],admission_rows);
            }
        }
    }
    // Is a pair the sweep releases still penetrating
    // in the law's variables? raw = sum_j w_j (x_j - x_s) dot n_c at the current coordinates, from stored weights and
    // vertices, n_c the stored pair normal of the last commit.
    // The tests, in this order: (1) no stored material point (face -1 after a transfer): 4 (transfer,
    // loaded) when fn > 0, else 3 (unclassified); (2) no stored normal: 3; (3) 1: raw - g0 > 0; 2: 0 < raw <= g0 (the
    // offset close() erases); 0: not penetrating. Returns {lane, excess}: excess the computed raw - g0 for lane 1, 0
    // otherwise. The ONE place of the test; mirrors imppy/contact/nts.py deactivation_operands.
    // the ONE source of the test, with its operands:
    // x_m / n_c / raw NaN where the test stops before them; source 0 none, 1 the stored normal
    struct DeactivationOperands { ReleaseOutcome outcome=RELEASE_UNCLASSIFIED; double excess=0.,raw=NAN; V3 x_m{NAN,NAN,NAN},x_s{},n_c{NAN,NAN,NAN}; int source=0; };
    DeactivationOperands deactivation_operands(Node node) const {
        DeactivationOperands o; o.x_s=row(coords,node);
        const auto* w=s.weights.find(node); const auto* v=s.vertices.find(node); const auto* face=s.face.find(node);
        V3 x{},nc{};
        const bool loaded=s.force.get(node)>0.;
        if(!w || !v || !point(*w,*v,x)) { o.outcome=loaded ? RELEASE_TRANSFERRED_LOADED : RELEASE_UNCLASSIFIED; return o; }
        o.x_m=x;
        int source=1;

            const auto* stored=face ? s.normal.find(Pair{node,*face}) : nullptr;
            if(!stored) { o.outcome=RELEASE_UNCLASSIFIED; return o; }
            nc=*stored;

        o.n_c=nc; o.source=source;
        const double raw=dot3_fresh(pair_residual(*v,*w,coords,o.x_s),nc),excess=raw-s.offset.get(node);
        if(!std::isfinite(raw))return o;
        o.raw=raw;
        if(excess>0.) { o.outcome=RELEASE_OVERLAP; o.excess=excess; return o; }
        o.outcome=raw>0. ? RELEASE_WITHIN_OFFSET : RELEASE_CLEAR;
        return o;
    }
    std::pair<int,double> deactivation_lane(Node node) const {
        const auto o=deactivation_operands(node);
        return {o.outcome,o.excess};
    }
    // (nts.py DeletionContext.holders the same) cell k's CLOSED corner box at X holds p (a NaN corner: never)
    bool deletion_box_holds(size_t k,const double* X,const V3& p) const {
        V3 lo{INFINITY,INFINITY,INFINITY},hi{-INFINITY,-INFINITY,-INFINITY};
        for(Node j=deletion.offsets[k];j<deletion.offsets[k+1];++j) {
            const V3 q=row(X,deletion.vertices[j]);
            for(int d=0;d<3;++d) {
                if(std::isnan(q[d])) return false;
                if(q[d]<lo[d]) lo[d]=q[d];
                if(q[d]>hi[d]) hi[d]=q[d];
            }
        }
        for(int d=0;d<3;++d) if(!(lo[d]<=p[d] && p[d]<=hi[d])) return false;
        return true;
    }
    // (nts.py DeletionContext.classify the same) classify_cell of p in cell k at X: 0 certified OUTSIDE (code
    // OUTSIDE, cause 0), 1 INSIDE, 2 undecided (anything else)
    int deletion_classify(size_t k,const double* X,const V3& p) const {
        std::vector<MV3> world;
        for(Node j=deletion.offsets[k];j<deletion.offsets[k+1];++j) {
            const V3 q=row(X,deletion.vertices[j]); world.push_back(MV3{q[0],q[1],q[2]});
        }
        const auto answer=membership_classify_cell(p.data(),world);
        return (answer.code==MEMBERSHIP_OUTSIDE && answer.cause==0) ? 0 : answer.code==MEMBERSHIP_INSIDE ? 1 : 2;
    }
    // release classified 1 (overlap), or 4 (transfer_loaded) with the transfer mark (face -1), becomes 5 (deletion) iff
    // the deletion removed its master material (the master body: 1 - the slave node's): now_ok -- every cell of the
    // master body live at n whose closed box at n holds x_n certified-excluded at n --; lane 1 also prev_ok -- the
    // not-excluded holders of x_{n-1} among the cells live at n - 1 (live at n or deleted) non-empty and all deleted.
    // `part` classifies an evaluated lane-1 release left unbooked, each class POSITIVE : 1 delayed
    // (now_ok, no not-excluded holder of x_{n-1}), 3 firm (a live holder INSIDE x_n, or a holder alive at n INSIDE
    // x_{n-1}: certified live-material support), 2 undecided (a live undecided holder blocks, at n or at n - 1), 4 unevaluated (an
    // eligible release without x_{n-1} or with a non-finite coordinate: deletion_measured False); 0 otherwise (booked,
    // another lane, no context; the classes are exhaustive, the final 0 an unreachable guard)
    int deletion_release(Node node,int outcome,int& part) const {
        part=SUPPORT_NOT_APPLICABLE;
        if(removal_certified(node) && (outcome==RELEASE_OVERLAP || (outcome==RELEASE_TRANSFERRED_LOADED && s.face.get(node,-2)==-1))) return RELEASE_REMOVED_MATERIAL;
        if(!deletion.valid || (outcome!=RELEASE_OVERLAP && outcome!=RELEASE_TRANSFERRED_LOADED)) return outcome;
        if(outcome==RELEASE_TRANSFERRED_LOADED) { const auto* face=s.face.find(node); if(!face || *face!=-1) return outcome; }
        const double* previous=s.previous_coordinates && s.previous_coordinates->size()==3*nv ? s.previous_coordinates->data() : nullptr;
        if(!previous) { part=SUPPORT_UNEVALUATED; return outcome; }
        const V3 x_now=row(coords,node),x_prev=row(previous,node);
        for(int d=0;d<3;++d) if(!std::isfinite(x_now[d]) || !std::isfinite(x_prev[d])) { part=SUPPORT_UNEVALUATED; return outcome; }
        const Node body=1-deletion.node_body[size_t(node)];
        bool now_in=false,now_undecided=false;
        for(size_t k=0;k<deletion.n_el;++k) {
            if(deletion.body[k]!=body || !(deletion.activity[k]>0.) || !deletion_box_holds(k,coords,x_now)) continue;
            const int verdict=deletion_classify(k,coords,x_now);
            now_in=now_in || verdict==1; now_undecided=now_undecided || verdict==2;
        }
        const bool now_ok=!(now_in || now_undecided);
        if(outcome==RELEASE_TRANSFERRED_LOADED) return now_ok ? RELEASE_REMOVED_MATERIAL : outcome;
        bool removed=false,prev_in=false,prev_undecided=false;
        for(size_t k=0;k<deletion.n_el;++k) {
            if(deletion.body[k]!=body || !(deletion.activity[k]>0. || deletion.deleted[k])) continue;
            if(!deletion_box_holds(k,previous,x_prev)) continue;
            const int verdict=deletion_classify(k,previous,x_prev);
            if(verdict==0) continue;
            // A live holder blocks removal even if the deletion list also names it.
            if(deletion.activity[k]>0.) {
                prev_in=prev_in || verdict==1; prev_undecided=prev_undecided || verdict==2;
            } else {
                removed=true;
            }
        }
        if(now_in || prev_in) part=SUPPORT_RETAINED;
        else if(now_undecided || prev_undecided) part=SUPPORT_UNDECIDED;
        else if(removed) return RELEASE_REMOVED_MATERIAL;
        else part=SUPPORT_DELAYED;
        return outcome;
    }
    // Both deletion paths validate the same pre-closure storage in history
    // order, before either path can erase an endpoint or book released energy.
    double checked_deletion_energy(Node node) const {
        double removed=0.;
        const auto add_energy=[&](double energy) {
            if(!std::isfinite(energy) || energy<0.)
                throw std::invalid_argument("contact deletion closure needs finite nonnegative stored energies");
            removed+=energy;
        };
        add_energy(s.energy.get(node));
        for(auto key:keys(node)) add_energy(s.tangent_energy.get(key));
        if(!std::isfinite(removed)) throw std::invalid_argument("non-finite contact deletion closure energy");
        return removed;
    }
    void close(Node node,double* closure_n=nullptr,double* closure_t=nullptr,bool material_removed=false,bool classify=true) {
        // the sweep's FIRST closure of a pair (finish(): coordinates; the lifecycle's closures have none), read
        // before the offset, the force map and the slip normal are erased below
        int booked_outcome=-1;     // the lane of this closure's classification (-1: not classified)
        if(classify && coords && !lifecycle_mode && !s.closed.contains(node)) {
            const auto ops=deactivation_operands(node);
            int support=0;
            const int outcome=deletion_release(node,ops.outcome,support); const double excess=ops.excess;   // lane 5
            if(outcome==RELEASE_REMOVED_MATERIAL && removal_certified(node)) (void)checked_deletion_energy(node);
            const bool rev=s.reverse_face.contains(node);    // the partition per pass (nts.py the same)
            switch(support) {
                case SUPPORT_DELAYED: ++r.acc.deact_delayed_n; if(rev) ++r.acc.deact_delayed_rev_n; break;
                case SUPPORT_UNDECIDED: ++r.acc.deact_undecided_n; if(rev) ++r.acc.deact_undecided_rev_n; break;
                case SUPPORT_RETAINED: ++r.acc.deact_firm_n; if(rev) ++r.acc.deact_firm_rev_n; break;
                case SUPPORT_UNEVALUATED: ++r.acc.deact_unevaluated_n; break;     // its evaluation's deletion_measured False
                default: break;
            }
            booked_outcome=outcome;
            if(p.record && !p.speculative && !s.reverse_face.contains(node)) {
                // (nts.py _contact_close_pair the same) the deactivation-lane operands of every pass-0 release row
                std::array<double,RECORD_FRELEASE> f{};
                const auto* vo=s.vertices.find(node); const auto* g0o=s.offset.find(node);
                f[0]=double(p.step); f[1]=double(node); f[2]=0.; f[3]=double(outcome); f[4]=excess; f[5]=ops.raw;
                f[6]=g0o ? *g0o : NAN;
                for(int k=0;k<3;++k) { f[7+k]=ops.x_m[k]; f[10+k]=ops.x_s[k]; f[13+k]=ops.n_c[k]; f[17+k]=NAN; }
                f[16]=double(ops.source);
                if(vo) {
                    std::vector<V3> pts; bool in_range=true;
                    for(auto vv:*vo) { if(vv<0 || size_t(vv)>=nv) { in_range=false; break; } pts.push_back(row(coords,vv)); }
                    V3 n_old;
                    if(in_range && polygon_normal_newell_checked(pts,n_old)) for(int k=0;k<3;++k) f[17+k]=n_old[k];
                }
                r.record_frelease.insert(r.record_frelease.end(),f.begin(),f.end());
            }
            if(p.record && !p.speculative) {     // the release row, read before the closure erases the pair
                std::array<double,RECORD_RELEASE> b{};
                const auto* face=s.face.find(node); const auto* vertices=s.vertices.find(node); const auto* offset=s.offset.find(node);
                b[0]=double(p.step); b[1]=double(node); b[2]=s.reverse_face.contains(node) ? 1. : 0.;
                b[3]=face ? double(*face) : -2.;
                for(size_t k=0;k<4;++k) b[4+k]=vertices && k<vertices->size() ? double((*vertices)[k]) : -1.;
                b[8]=s.gap.get(node); b[9]=offset ? *offset : NAN; b[10]=s.force.get(node);
                b[11]=double(outcome); b[12]=excess; b[13]=double(s.active_step.get(node,-1));
                r.record_release.insert(r.record_release.end(),b.begin(),b.end());
            }
            switch(outcome) {
                case RELEASE_OVERLAP: ++r.acc.deact_overlap_n; if(rev) ++r.acc.deact_overlap_rev_n; break;
                case RELEASE_WITHIN_OFFSET: ++r.acc.deact_overlap_passive_n; break;
                case RELEASE_UNCLASSIFIED: ++r.acc.deact_unclassified_n; break;
                case RELEASE_TRANSFERRED_LOADED: ++r.acc.deact_transfer_loaded_n; break;
                case RELEASE_REMOVED_MATERIAL: ++r.acc.deact_deletion_n; break;
                default: break;
            }
        }
        double energy=s.energy.get(node),fn=s.force.get(node),gap=s.gap.get(node);
        s.offset.erase(node);   // (PASSIVE) the next admission is a birth
        s.nodal_stiffness.erase(node);    // (nodal penalty reference) the episode ends
        auto previous=s.normal_force.pop(node); double rw=0,rs=0,work=0;
        if(energy!=0 || fn!=0 || gap!=0 || !previous.empty()) {
            work=force_half_work(previous); const double scalar=(.5*fn)*(0.-gap);
            r.acc.trunc_abs+=std::abs(work);   // unloading endpoint-rule indicator 1/2 |F_prev . du|
            if(closure_n && !previous.empty()) *closure_n=work;     // nts.py: 0 without a force map
            rw=work-scalar; rs=(0.-energy)-scalar;
            s.energy.set(node,0.); s.force.set(node,0.); s.gap.set(node,0.); s.cap.erase(node);
        }
        // Raw RW=W-S and RS=-E-S still book the identical closure. Explicit
        // removal prices E separately in removed_contact_energy; its residual is
        // RW-E=W+RS. Bound that by |W|+|RS| so neither closure work nor an
        // inconsistent energy/force history can cancel against the release.
        const double gross=(material_removed || booked_outcome==RELEASE_REMOVED_MATERIAL) ? std::abs(work)+std::abs(rs) : std::abs(rw);
        r.acc.weight_remark+=rw; r.acc.weight_gross+=gross;
        r.acc.weight_remark_n+=rw; r.acc.weight_gross_n+=gross;
        r.acc.area_remark+=rs; r.acc.area_gross+=std::abs(rs);
        if(energy>0 || rw!=0) { ++r.acc.sep_events; r.acc.sep_E+=energy; }
        double released=0; for(auto key:keys(node)) released+=drop(key,true,closure_t,false);
        if(booked_outcome==RELEASE_REMOVED_MATERIAL) r.acc.deletion_E+=energy+released;   // the closure's own stored energy (nts.py the same)
        if(!s.closed.contains(node)) s.closed.set(node,{p.step,released});
    }
    // Forget episode storage after its work and closure have been accounted for.
    void erase_engagement(Node node) {
        s.gap.erase(node); s.face.erase(node); s.energy.erase(node); s.force.erase(node);
        s.active_step.erase(node); s.active_time.erase(node); s.cap.erase(node);
        s.weights.erase(node); s.vertices.erase(node); s.closed.erase(node);
        s.offset.erase(node); s.nodal_stiffness.erase(node);
    }
public:
    // Topology changes use exactly the law's completed-interval closure.
    bool close_removed(Node node,bool deletion=false) {
        const bool active=s.active_step.contains(node);
        double removed=0.;
        if(active && deletion) removed=checked_deletion_energy(node);
        if(active) close(node,nullptr,nullptr,deletion,false);
        if(active && deletion) r.acc.deletion_E+=removed;
        erase_engagement(node);
        s.normal_force.erase(node); s.onset.erase(node);
        auto found=pair_index.find(node);
        if(found!=pair_index.end()) for(const auto& key:found->second) {
            s.slip.erase(key); s.normal.erase(key); s.frame.erase(key); s.tangent_energy.erase(key); s.tangent_force.erase(key);
        }
        return active;
    }
    const ContactStepAccum& closure_accum() const { return r.acc; }
    void released_orphan(double energy,bool deletion=false) {
        if(deletion && (!std::isfinite(energy) || energy<0.))
            throw std::invalid_argument("contact deletion closure needs finite nonnegative stored energies");
        r.acc.released_Et+=energy;
        if(deletion) r.acc.deletion_E+=energy;
    }
    void refresh_pair_index(bool include_orphans=false) {
        pair_index.clear();
        if(!include_orphans) {
            for(const auto& row:s.slip.rows) if(row.live) pair_index[row.key.first].push_back(row.key);
            // Loaded-query custody must also see independently stored energy
            // or force channels. Ordinary complete pairs already have slip;
            // append only missing keys, once per evaluation, not per query.
            for(const auto& row:s.tangent_energy.rows) if(row.live && !s.slip.contains(row.key))
                pair_index[row.key.first].push_back(row.key);
            for(const auto& row:s.tangent_force.rows)
                if(row.live && !s.slip.contains(row.key) && !s.tangent_energy.contains(row.key))
                    pair_index[row.key.first].push_back(row.key);
            return;
        }
        std::set<Pair> seen;
        auto append=[&](const auto& channel) { for(const auto& row:channel.rows)
            if(row.live && seen.insert(row.key).second) pair_index[row.key.first].push_back(row.key); };
        append(s.slip); append(s.normal); append(s.frame); append(s.tangent_energy); append(s.tangent_force);
    }
    ContactExecution(ContactHistory& state,const ContactParameters& parameters,
                     const double* x,const double* v,const double* displacement,const double* masses,size_t count,
                     bool lifecycle=false,EndpointCoordinates previous={},EndpointCoordinates current_work={})
        :s(state),p(parameters),coords(x),velocity(v),du(displacement),mass(masses),
         previous_coordinates(previous),work_coordinates(current_work.data ? current_work : EndpointCoordinates{x,3}),
         nv(count),lifecycle_mode(lifecycle) {
        if((previous.data && previous.stride<3)||(work_coordinates.data && work_coordinates.stride<3))
            throw std::invalid_argument("invalid completed contact endpoint stride");
        if(previous.data && !work_coordinates.data && count)
            throw std::invalid_argument("original endpoint work requires both coordinate views");
        if(current_work.data && !previous.data && count)
            throw std::invalid_argument("original endpoint work requires both coordinate views");
        if(!lifecycle && (p.kn_mode!=3 || !p.overlap_offset || p.use_tau || p.cap!=INF
                         || p.kn!=1. || p.cn!=0.))
            throw std::invalid_argument("contact law requires volume-based nodal stiffness");
        if(!lifecycle) {
            r.force.resize(3*nv); r.history_force.resize(3*nv); r.stiffness.resize(nv); r.damping.resize(nv);
            admitted_nodes.resize(nv);
            if(p.removal_event) {
                if(nv && !displacement) throw std::invalid_argument("material removal transfer lacks displacement storage");
                for(size_t i=0;i<3*nv;++i)
                    if(displacement[i]!=0.) throw std::invalid_argument("material removal transfer needs a zero-displacement endpoint");
            }
        }
        refresh_pair_index(lifecycle);
        // History force maps are already physical endpoints: never index an unchecked node.
        auto check=[count](const ForceMap& f) { for(const auto& e:f) if(e.node<0 || size_t(e.node)>=count)
            throw std::invalid_argument("contact force history has an invalid node"); };
        for(const auto& row:s.normal_force.rows) if(row.live) check(row.value);
        for(const auto& row:s.tangent_force.rows) if(row.live) check(row.value);
        if(!lifecycle) for(const auto& row:s.face.rows) if(row.live && row.value==-1) {
            if(!s.active_step.contains(row.key) || s.closed.contains(row.key) ||
               !std::isfinite(s.nodal_stiffness.get(row.key)) || !(s.nodal_stiffness.get(row.key)>0.) ||
               !std::isfinite(s.offset.get(row.key)) || s.offset.get(row.key)<0.)
                throw std::invalid_argument("invalid body episode handoff history");
            body_pending.insert(row.key);
        }
        if(!body_pending.empty()) for(size_t i=0;i<3*nv;++i) if(du[i]!=0.)
            throw std::invalid_argument("body episode handoff needs a zero-displacement endpoint");
    }
    // the deletion lane's cells (operator.hpp: from the preparation; absent: the lane not evaluated)
    // the cells supplied; the evaluation is measured when also no eligible release was left unevaluated (the export:
    // deletion_measured && deact_unevaluated_n == 0; nts.py 'deletion_measured' the same)
    void deletion_view(DeletionView view) {
        deletion_event=std::any_of(view.deleted.begin(),view.deleted.end(),[](unsigned char v){return v!=0;});
        deletion=std::move(view); r.deletion_measured=deletion.valid;
    }
    void material_removal(MaterialRemovalView view) {
        if(view.size!=nv || (view.size && !view.nodes))
            throw std::invalid_argument("invalid contact material-removal certificate layout");
        for(size_t i=0;i<view.size;++i) if(view.nodes[i]>1)
            throw std::invalid_argument("invalid contact material-removal certificate");
        removed_material=view;
    }
    // the criterion alone, for the known answers (local_bindings deletion_release_probe; nts.py deletion_release)
    int deletion_probe(Node node,int lane,int& part) const { return deletion_release(node,lane,part); }
    void direction(const ContactDirection& d) {
        // A certified body-side event can close the last episode after its
        // search/force direction becomes empty. Missing or uncertain evidence
        // still refuses; an INSIDE episode still needs an admitted boundary.
        if(d.carries_force || d.body_side || d.material_side) for(Node node:body_pending) {
            if(body_outside.count(node)) continue;
            const auto* sides=d.body_side ? d.body_side : d.material_side;
            const auto size=d.body_side ? d.body_side_size : d.material_side_size;
            if(!sides || node<0 || size_t(node)>=size)
                throw std::runtime_error("body episode handoff has no certified current material side");
            const int side=sides[node];
            if(d.body_side && side==-2) continue; // this serial direction's other source body
            if(side==MEMBERSHIP_OUTSIDE) {
                if(p.record && !p.speculative) {
                    // The earlier rebuild deferred this closure. Record its
                    // stored endpoint now, without querying the removed facet.
                    std::array<double,RECORD_RELEASE> row{};
                    const auto* vertices=s.vertices.find(node);
                    row[0]=double(p.step); row[1]=double(node); row[2]=d.reverse ? 1. : 0.; row[3]=-1.;
                    for(size_t k=0;k<4;++k) row[4+k]=vertices && k<vertices->size() ? double((*vertices)[k]) : -1.;
                    row[8]=s.gap.get(node); row[9]=s.offset.get(node,NAN); row[10]=s.force.get(node);
                    row[11]=5.; row[12]=s.gap.get(node); row[13]=double(s.active_step.get(node,-1));
                    r.record_release.insert(r.record_release.end(),row.begin(),row.end());
                    if(!d.reverse) {
                        std::array<double,RECORD_FRELEASE> f; f.fill(NAN);
                        f[0]=double(p.step); f[1]=double(node); f[2]=0.; f[3]=5.;
                        f[4]=s.gap.get(node); f[6]=s.offset.get(node,NAN); f[16]=0.;
                        for(int k=0;k<3;++k) f[10+k]=coords[3*size_t(node)+size_t(k)];
                        r.record_frelease.insert(r.record_frelease.end(),f.begin(),f.end());
                    }
                }
                close_removed(node,true); s.reverse_face.erase(node); s.reverse_normal.erase(node);
                body_outside.insert(node);
            } else if(side!=MEMBERSHIP_INSIDE)
                throw std::runtime_error("body episode handoff has unresolved current material membership");
        }
        std::vector<PreparedContactPoint> prepared;
        std::vector<AdmissionRow> admission_rows;
        // the record of this direction (the physical one, live calls): every candidate not admitted gets a
        // rejection row (reason 0 grazing, 1 cone, 2 deep, 3 hull, 4 no candidate in reach, 5 invalid, 6 no measure,
        // 7 eroded, 8 outside the query set -- the last only for nodes holding a pair record --, 9-10 the rim rule
        // and 12 no positive nodal material support at birth). The completeness row
        // counts every candidate once: [step, pass, candidates, eroded, outside, master inactive, nocand, invalid,
        // grazing, cone, deep, hull, no measure (reasons 6 and 12), admitted, admitted deep, membership]. Mirrors
        // imppy/contact/nts.py.
        const bool rec=p.record && !p.speculative && d.carries_force;
        DirectionPairEligibility pair_eligibility(*this,d);
        if(d.carries_force && (!d.node_K || !d.node_A || !d.node_tau || !d.face_stiffness || !d.node_block
                                  || !d.node_block_max || !d.volume_ptr || !d.node_volume_ptr || !d.reference_coordinates))
            throw std::invalid_argument("nodal contact needs the direction's volume-element scale, carried "
                                        "K / A / tau and the master faces' layer stiffness per unit area");
        std::array<double,RECORD_COUNT> count{};
        count[0]=double(p.step); count[1]=d.reverse ? 1. : 0.; count[2]=double(d.candidates.size());
        auto reject=[&](const ContactCandidate& c,int reason,double distance,int inside) {
            std::array<double,RECORD_REJECT> out_row{};
            out_row[0]=double(p.step); out_row[1]=double(c.node); out_row[2]=d.reverse ? 1. : 0.; out_row[3]=double(reason);
            out_row[4]=double(c.face);
            for(size_t k=0;k<4;++k) out_row[5+k]=c.face>=0 && k<c.vertices.size() ? c.vertices[k] : -1.;
            out_row[9]=distance; out_row[10]=c.face>=0 ? c.gap : NAN; out_row[11]=c.face>=0 ? c.dip : NAN;
            out_row[12]=double(inside); out_row[13]=s.active_step.contains(c.node) ? 1. : 0.;
            r.record_reject.insert(r.record_reject.end(),out_row.begin(),out_row.end());
        };
        auto inside_of=[&](Node node) {
            if(!d.reverse) return -1;
            if(d.material_side && node>=0 && size_t(node)<d.material_side_size) {
                const int code=d.material_side[node];
                return code==MEMBERSHIP_INSIDE ? 1 : code==MEMBERSHIP_OUTSIDE ? 0 : 2;
            }
            if(!d.membership) return -1;
            // the certified answer: 1 INSIDE, 0 OUTSIDE, 2 INDETERMINATE (imppy/contact/nts.py the same)
            const auto point=row(coords,node); const int code=d.membership->classify(point.data(),false);   // uncounted
            return code==MEMBERSHIP_INSIDE ? 1 : code==MEMBERSHIP_OUTSIDE ? 0 : 2;
        };
        auto distance_of=[&](const ContactCandidate& c) {
            return d.reverse ? std::sqrt(c.gap*c.gap+c.dip*c.dip) : std::sqrt(pyfloat::pymax(c.d2,0.));
        };
        if(rec && d.record_prepass) {     // the forward prepass's exclusions: the slave set is the population counted
            count[2]=double(d.record_slaves); count[3]+=double(d.record_eroded); count[4]+=double(d.record_skipped);
            for(const auto& [node,reason]:d.record_excluded) { ContactCandidate c; c.node=node; reject(c,reason,NAN,-1); }
        }
        if(d.features && d.carries_force && (!d.reverse || d.master_active>0)) {   // the excluded faces of this
            // evaluation by reason (floor, validity), physical pass only (nts.py the same: no lane, no evidence)
            double floor=0.,validity=0.;
            for(const auto& entry:d.features->shadow) { if(entry.second==0) floor+=1.; else if(entry.second==1) validity+=1.; }
            auto& rc=d.reverse ? r.rim_reverse : r.rim_forward;
            rc[18]=floor; rc[19]=validity;
        }
        // Open at the query, complete at the decision, and flush early exits
        // at the next query or direction end. The recorder owns no history.
        const bool fw=rec && !d.reverse && d.fw_witness;     // serial: the selection's own witness flag (MPI off)
        ForwardSelectionRecord witness(p.step,d.fw_capture,r.record_fselect,r.record_fcensus);
        for(size_t index=0;index<d.candidates.size();++index) {
            ContactCandidate c=d.candidates[index];       // mutable local copy for selected-patch admission
            if(c.node<0 || size_t(c.node)>=nv) throw std::invalid_argument("invalid slave node");
            if(body_outside.count(c.node)) continue;
            if(fw) {
                witness.emit();
                const auto* face=grace(c.node) ? s.face.find(c.node) : nullptr;
                const Node previous_face=face ? *face : -1;
                const auto* vertices=previous_face>=0 ? s.vertices.find(c.node) : nullptr;
                witness.open(c,previous_face,vertices,s.force.get(c.node));
            }
            if(d.reverse) {
                if(d.master_active==0) {
                    if(d.carries_force) {
                        // (nodal penalty reference; selection.py ContactPairEligibility::require_reverse_boundary) zero admissible lanes is no
                        // deletion: every LOADED reverse episode whose own slave is live is refused before the sweep can
                        // close it, unless the master body's live cells (activity > 0, validity-masked ones included)
                        // certify the node OUTSIDE -- an opening, or no live material at all: an actual deletion
                        for(const auto& q:d.candidates) {
                            const Node node=q.node;
                            if(node<0 || size_t(node)>=nv || !pair_eligibility.loaded(node)) continue;
                            if(size_t(node)<d.activity.size() && d.activity[node]<d.activity_threshold) continue;
                            const auto point=row(coords,node);
                            const int code=d.material_side && size_t(node)<d.material_side_size ? d.material_side[node] :
                                d.membership ? d.membership->classify(point.data(),false) : -2;
                            if(code!=MEMBERSHIP_OUTSIDE)
                                pair_eligibility.require_resolved_loaded_pair(node,std::string("no boundary lane: every master face is excluded while the "
                                    "master body retains material (side membership ")+(code==-2 ? "unavailable" :
                                    code==MEMBERSHIP_INSIDE ? "INSIDE" : "INDETERMINATE")+")");
                        }
                    }
                    count[5]+=double(d.candidates.size()-index); break;
                }
                if(size_t(c.node)<d.activity.size() && d.activity[c.node]<d.activity_threshold) {
                    ++r.plate_eroded;
                    if(rec) { ++count[3]; reject(c,7,NAN,-1); }
                    continue;
                }
                auto position=row(coords,c.node);
                bool outside=!s.reverse_face.contains(c.node) && position[2]>d.z_threshold;
                if(outside) pair_eligibility.require_resolved_loaded_pair(c.node,"the plate-top cutoff skipped an untracked loaded node");
                if(!outside) {
                    for(int j=0;j<3;++j) outside|=position[j]<d.bounds_min[j] || position[j]>d.bounds_max[j];
                    outside=outside && !s.reverse_face.contains(c.node);
                }
                if(outside) {
                    if(rec) { ++count[4]; if(s.active_step.contains(c.node)) reject(c,8,NAN,-1); }
                    continue;
                }
            }
            if(c.face<0) {
                if(pair_eligibility.loaded(c.node)) {   // the text is formed only for the refusal, which then throws
                    char r0[64]; std::snprintf(r0,sizeof r0,"%.6g",std::sqrt(2.)*p.h);
                    pair_eligibility.require_resolved_loaded_pair(c.node,d.reverse ? std::string("no boundary lane")
                                                  : "no boundary face certified nearest within R0 = "+std::string(r0)+" m");
                }
                if(rec) { ++count[6]; reject(c,4,NAN,inside_of(c.node)); }
                continue;
            }
            V3 x,normal; std::vector<Node> ids;
            bool valid=c.well_formed && pair_material_point(c.weights,c.vertices,coords,nv,x,ids) &&
                candidate_normal(c.normal,d.reverse ? std::initializer_list<double>{c.gap,c.dip} : std::initializer_list<double>{c.d2,c.gap,c.dip},normal);
            if(!valid) {
                pair_eligibility.require_resolved_loaded_pair(c.node,"invalid candidate geometry");
                if(d.carries_force) ++r.candidate_invalid; else ++r.opp_invalid;
                if(rec) { ++count[7]; reject(c,5,NAN,-1); }
                continue;
            }
            // Rim outcomes are counted per physical pass. Only certified
            // OUTSIDE opens a pair; an undecided/non-opening rim rejects a
            // fresh candidate and refuses a loaded pair before history changes.
            if(c.rim>=0 && !d.carries_force) {
                if(c.rim==2) continue;   // the diagnostic pass: a plain reject -- no counter, no state
            } else if(c.rim>=0) {
                auto& rc=d.reverse ? r.rim_reverse : r.rim_forward;
                // (nodal penalty reference; nts.py the same) the distance authority includes the shadow: a retained
                // excluded face (floor, validity or noncontact) nearer than the lane, or not excluded from beating it,
                // leaves the lane's distance uncertified -- irrespective of an INSIDE side or of continuation custody.
                // A certified OUTSIDE is an opening and proceeds; a loaded pair is refused; any other admits nothing
                const bool nodal_rim=c.rim!=1;
                if(nodal_rim) pair_eligibility.require_resolved_loaded_pair(c.node,"a retained excluded face (shadow reason "+std::to_string(c.rim_reason)+
                                           ") nearer than the lane, or not excluded from beating it");
                const int kind=nodal_rim ? 2 : c.rim;      // the record keeps the certified side (inside_of)
                rc[size_t(kind)]+=1.;
                rc[9+3*size_t(kind)+size_t(c.rim_reason)]+=1.;
                rc[3]=pyfloat::pymax(rc[3],c.rim_width);
                if(kind==2) {
                    const Node node=c.node;
                    const double d2_sel=d.reverse ? c.gap*c.gap+c.dip*c.dip : c.d2;
                    rc[20]=pyfloat::pymax(rc[20],std::sqrt(d2_sel));
                    if(rec) { ++count[8]; reject(c,10,distance_of(c),inside_of(node)); }
                    continue;
                }
            }
            Node node=c.node; auto old=s.onset.find(node);
            std::optional<OnsetRecord> observation=old ? std::optional<OnsetRecord>(*old) : std::nullopt;
            // Admission order: grazing, support cone, then deep continuation.
            int reason=c.gap>=0 ? 0 : c.dip>-c.gap ? 1 : !std::isfinite(p.h)||-c.gap>p.h ? 2 : 3;
            if(c.full_nearest && d.carries_force) {
                const int side=pair_eligibility.current_side(node);
                if((reason==0 && side!=MEMBERSHIP_OUTSIDE) || (reason!=0 && side!=MEMBERSHIP_INSIDE))
                    pair_eligibility.require_resolved_loaded_pair(node,"global nearest query lacks a certified current material side");
            }
            if(d.carries_force && (reason==1||reason==2) && pair_eligibility.loaded(node)) {
                // Validity and retained-exclusion guards already passed.
                // Only ORIGINAL selected-patch coincidence can turn a
                // rejected rounded residual into zero unilateral energy.
                if(pair_eligibility.selected_patch_coincident(c,ids)) {
                    c.gap=c.dip=c.d2=0.;reason=0;
                }
            }
            if(fw && witness.has_query()) {
                // the admission decision's operands (a forward HOLD left before this point in nts.py: its row
                // stays as it stands); the law's x_adv / n_prev at the stored weights, the checked form's verdict
                witness.decision(c,reason);
                const auto* wp=s.weights.find(c.node); const auto* vp=s.vertices.find(c.node);
                V3 xadv;
                if(wp && vp && point(*wp,*vp,xadv)) {
                    std::vector<V3> pts; for(auto v:*vp) pts.push_back(row(coords,v));
                    V3 nprev;
                    const bool normal_valid=polygon_normal_newell_checked(pts,nprev);
                    if(!normal_valid) nprev={0.,0.,1.};
                    witness.previous_geometry(xadv,nprev,normal_valid);
                }
                witness.emit();
            }
            if(d.reverse && reason==0 && pair_eligibility.loaded(node)) {
                // Geometric coincidence requires ORIGINAL-patch authority;
                // a rounded weighted residual can be nonzero at exact touch,
                // or falsely zero after cancellation/underflow.
                // (nodal; nts.py the same) an opening is certified by the nearest lane's gap >= 0 with a side membership
                // does not contradict (INSIDE) or leave open (INDETERMINATE); checked before the onset observation, for
                // a loaded pair only (the only one it can require_resolved_loaded_pair)
                const int code=inside_of(node);
                if(code==1 || code==2) {
                    if(!pair_eligibility.selected_patch_coincident(c,ids))
                        pair_eligibility.require_resolved_loaded_pair(node,std::string("a non-negative nearest gap whose side membership is ")+(code==1 ? "INSIDE" : "INDETERMINATE"));
                }
            }
            if(reason==0 && d.carries_force) observe(c,d.reverse ? std::sqrt(c.gap*c.gap+c.dip*c.dip) : std::sqrt(pyfloat::pymax(c.d2,0.)),ids);
            if(d.reverse && reason==0) {
                if(d.carries_force) { ++r.reverse_rejected; ++r.rejected_by[0]; }
                // (rim rule) a rim whose certified side is outside is recorded under its own reason (9)
                if(rec) { ++count[8]; reject(c,c.rim==1 ? 9 : 0,distance_of(c),inside_of(node)); }
                continue;
            }
            V3 position=row(coords,node);
            // Current live-cell membership is authoritative for the rigid
            // body's present pose; neither a boundary nor an unresolved side
            // is an OUTSIDE certificate. Other admission guards are unchanged.
            if(d.reverse && d.rigid_master && inside_of(node)==0) {
                if(rec) { ++count[11]; reject(c,3,distance_of(c),0); }
                continue;
            }
            bool admit=reason==3 || (reason==2 && deep(node,c.face,d,
                pair_residual(ids,c.weights,coords,position),normal));
            // A certified current-nearest branch can continue an established
            // body spring even if the facet-neighbour/material-point proof fails.
            // No birth, cone, exclusion or unknown-side gate is relaxed.
            if(!admit && reason==2 && pair_eligibility.deep_continuation(node)) admit=true;
            if(d.reverse && d.carries_force && c.membership) {
                ++r.membership_outcome[admit ? 0 : reason==2 ? 1 : 2];
                r.membership_flip_max=pyfloat::pymax(r.membership_flip_max,-c.gap);
                if(rec) {     // the flip row: [step, node, face, gap0, dip0, depth, lanes, replaced, flipped, outcome]
                    ++count[15];
                    const std::array<double,RECORD_FLIP> f{double(p.step),double(node),double(c.face),c.flip_gap,c.flip_dip,-c.gap,
                        double(c.flip_lanes),c.flip_replaced ? 1. : 0.,c.flipped ? 1. : 0.,admit ? 0. : reason==2 ? 1. : 2.};
                    r.record_flip.insert(r.record_flip.end(),f.begin(),f.end());
                }
            }
            if(!d.carries_force) { if(reason==2) ++r.opp_deep; if(!admit) continue; }
            else if(reason==2 && admit) { ++r.deep_tracked; r.deep_tracked_max=pyfloat::pymax(r.deep_tracked_max,-c.gap); }
            if(!admit) {
                if(reason!=0) pair_eligibility.require_resolved_loaded_pair(node,std::string("the '")+(reason==1 ? "cone" : "deep")+"' admission rejection");
                if(rec) { ++count[8+reason]; reject(c,reason,distance_of(c),inside_of(node)); }
                if(d.reverse && d.carries_force) {
                    ++r.reverse_rejected; ++r.rejected_by[reason];
                    rejected.push_back({node,true,rejection_state(node,true)});
                }
                if(!d.reverse) {
                    if(reason==2) { ++r.deep_skip; r.deep_skip_max=pyfloat::pymax(r.deep_skip_max,-c.gap); }
                    if(d.carries_force && reason!=0) {
                        // Keep the old physical maps, but permit this selected
                        // face to seed the next search without engagement.
                        auto before=rejection_state(node,false);
                        before.tracker=size_t(node)<s.tracker.size() ? c.face : -1;
                        rejected.push_back({node,false,std::move(before)});
                    }
                    track(c);
                }
                continue;
            }
            V3 nc=normal;
            if(!d.reverse) {
                double length=norm3_fresh(nc);
                if(!std::isfinite(length)||length<=1e-14) throw std::logic_error("validated contact normal lost its unit-vector contract");
                nc=divs(nc,length);
            }
            V3 delta=pair_residual(ids,c.weights,coords,position); double distance=norm3_scaled(delta),pen=-c.gap;
            if(distance>0.) { nc=divs(delta,distance); pen=distance; }
            if(!d.carries_force) { ++r.opp_n; r.opp_max=pyfloat::pymax(r.opp_max,pen); continue; }
            if(size_t(node)>=d.areas_size) throw std::invalid_argument("missing slave reference measure");
            // An admitted slave needs positive reference support; loaded refusal was checked before this point.
            if(!(d.areas[node]>0.)) {
                if(rec) { ++count[12]; reject(c,6,distance_of(c),-1); }
                continue;
            }
            if(size_t(node)>=d.node_K_size || size_t(node)>=d.volume_nodes)
                throw std::invalid_argument("nodal contact: a slave node outside the volume support");
            const double support=d.retained_node(node) ? d.node_K[node] : d.node_block_max[node];
            if(!(support>0.) && (!grace(node) || s.closed.find(node) || !s.nodal_stiffness.contains(node))) {
                ++r.rejected_no_support[d.reverse ? 1 : 0];
                if(rec) { ++count[12]; reject(c,12,distance_of(c),-1); }
                continue;
            }
            if(rec) { ++count[13]; if(reason==2) ++count[14]; }
            auto initial=keys(node);
            // Cheap chart preflight precedes this pair's history/transfer updates.
            // Dense preload is lazy until Ft is nonzero.
            const bool damped_chart=d.node_tau&&size_t(node)<d.node_tau_size&&d.node_tau[node]>0.;
            if(p.removal_event && damped_chart)
                throw std::invalid_argument("material removal transfer needs the existing zero-damping event contract");
            const bool interior_chart=tangent_detail::strict_interior_chart(c.weights,c.xieta);
            if(interior_chart||(p.mu>0. && p.kt>0. && pen>0.)||damped_chart) {
                const auto key=std::make_pair(node,ids);
                auto chart=tangent_charts.find(key);
                if(chart==tangent_charts.end()) chart=tangent_charts.emplace(key,
                    tangent_detail::prepare_chart(ids,c.weights,coords,nv,node,c.xieta)).first;
                if(interior_chart) {
                    const auto geometry=tangent_detail::regular_interior_geometry(chart->second,normal);
                    if(!geometry)throw std::logic_error("strict-interior contact lost its regular surface chart");
                    if(geometry->penetration<0.)throw std::invalid_argument("strict-interior normal depth contradicts admitted contact side");
                    nc=geometry->normal;pen=geometry->penetration;

                }
                if(damped_chart&&!tangent_differentials.count(key))tangent_differentials.emplace(key,
                    tangent_detail::differentiate_chart(chart->second));
            }
            Node old_tracker=-1;
            if(!d.reverse) {
                old_tracker=size_t(node)<s.tracker.size() ? s.tracker[node] : -1;
                old_tracker=recover(old_tracker,initial); transfer(node,old_tracker,c.face);
                observe(c,std::copysign(std::sqrt(pyfloat::pymax(c.d2,0.)),c.gap),ids); track(c);
            }
            V3 vm{},dm{};
            for(size_t j=0;j<ids.size();++j) {
                vm=add(vm,scl(c.weights[j],vel(ids[j])));
                if(!previous_coordinates.data) dm=add(dm,scl(c.weights[j],row(du,ids[j])));
            }
            std::optional<V3> old_relative;
            if(previous_coordinates.data) old_relative=neg(pair_residual(ids,c.weights,
                previous_coordinates.data,previous_coordinates.at(node),previous_coordinates.stride));
            const auto relative_du=old_relative ? sub(neg(delta),*old_relative) : sub(row(du,node),dm);
            bool fresh=!grace(node);
            if(fresh) {
                s.normal_force.erase(node); for(auto key:keys(node)) drop(key);
                if(d.reverse) { s.reverse_face.erase(node); s.reverse_normal.erase(node); }
            }
            auto closed=s.closed.find(node);
            const double closed_step=closed ? double(closed->first) : -1.;   // read before the erase below
            if(closed && !fresh) { ++r.acc.regrace_n; r.acc.regrace_Et+=closed->second; }
            // Tracking grace must not charge pre-impact motion to a spring
            // that the separation sweep already unloaded and removed.
            const bool crossing=fresh || closed;
            s.closed.erase(node);
            auto old_face=s.face.find(node); std::optional<Node> previous_face=old_face ? std::optional<Node>(*old_face) : std::nullopt;
            std::vector<double> previous_weights;
            const auto* accepted_frame=s.frame.find({node,c.face});
            const Node prior_tracker=d.reverse ? s.reverse_face.get(node,-1) : old_tracker;
            if(!crossing && p.mu>0. && p.kt>0. && !c.reset && !(d.reverse&&p.reverse_reset)
                    && previous_face && *previous_face==c.face && prior_tracker==c.face
                    && !deletion_event && !removed_material.size && body_pending.empty()
                    && accepted_frame && accepted_frame->vertices.size()==ids.size()
                    && std::is_permutation(ids.begin(),ids.end(),accepted_frame->vertices.begin())) {
                const auto* old_ids=s.vertices.find(node);const auto* old_weights=s.weights.find(node);
                if(!old_ids||!old_weights)throw std::invalid_argument("same-facet friction lost accepted weight authority");
                previous_weights=aligned_history_weights(ids,*old_ids,*old_weights);
            }
            // (kind-2 group) THE face change of the pair, evaluated once: the offset branch and the frozen measure read it
            // Expired storage is released separately. The new spring starts unloaded.
            const double old_gap=crossing ? 0. : s.gap.get(node);
            double tau=0;
            if(crossing) {
                auto gap=onset(observation,c.face,delta,position);
                if(gap && std::isfinite(pen) && *gap>0 && pen>0) { tau=onset_fraction(*gap,pen); ++r.onset_hist; r.onset_tau_sum+=tau; }
                else ++r.onset_nohist;
            }
            if(p.mu>0.&&tau>=1.)
                throw std::invalid_argument("friction onset fraction cannot resolve a positive contact interval");
            if(fresh) {
                const double released=s.energy.get(node);
                if(p.removal_event) {
                    if(!std::isfinite(released)||released<0.) throw std::invalid_argument("invalid removed normal storage");
                    r.acc.deletion_E+=released;
                }
                r.acc.released_E+=released;
                if(pen>0) { r.acc.overlap_accepted+=pen; ++r.acc.overlap_accepted_n; }
                r.acc.overlap_accepted_max=evidence_max(r.acc.overlap_accepted_max,pen);   // outside the guard: NaN fails it
                s.energy.set(node,0.); s.force.set(node,0.);
            }
            // Fixed episode offset: a numerical face reassignment never absorbs loaded depth.
            double law_pen=pen;
            const bool admit_record=rec && (crossing || !previous_face || *previous_face!=c.face);
            // the record's approaches: s (objective), s_raw, s_old as used, s_old_raw, the fallback flag
            double rec_s=NAN,rec_s_raw=NAN,rec_s_old=NAN,rec_s_old_raw=NAN,rec_fallback=0.;
            const auto* rec_offset=admit_record ? s.offset.find(node) : nullptr;
            const double rec_g0_old=rec_offset ? *rec_offset : NAN;
            if(p.overlap_offset) {
                const double geometric=pyfloat::pymax(pen,0.);
                // the OBJECTIVE approach in the face's corotated frame
                // Established episodes retain g0 directly. Recompute the
                // two swept material frames only for a birth or a requested
                // admission row; friction transport below remains independent.
                if(crossing || admit_record) {
                    rec_s=objective_swept(nc,ids,coords,du,nv,
                                         neg(delta),relative_du,previous_coordinates,old_relative ? &*old_relative : nullptr);
                    if(!std::isfinite(rec_s)) throw std::invalid_argument("(PASSIVE) the overlap offset needs a finite swept approach");
                    if(admit_record) rec_s_raw=-dot3_fresh(nc,relative_du);
                }
                double effective,offset_now;
                if(crossing) {
                    effective=pyfloat::pymin(pyfloat::pymax(rec_s,0.),geometric);
                    offset_now=geometric-effective;
                } else if(p.removal_event) {
                    offset_now=s.offset.get(node);
                    if(!std::isfinite(geometric)||!std::isfinite(offset_now)||offset_now<0.||!std::isfinite(old_gap)||old_gap<0.)
                        throw std::invalid_argument("material removal needs a finite nonnegative spring state");
                    effective=pyfloat::pymax(geometric-offset_now,0.);
                    if(effective>old_gap) {
                        // Advance only if the computed offset rounded down and would load the spring.
                        offset_now=std::max(offset_now,geometric-old_gap);
                        effective=geometric-offset_now;
                        if(effective>old_gap) {
                            offset_now=std::nextafter(offset_now,geometric);
                            effective=geometric-offset_now;
                        }
                    }
                    if(!std::isfinite(offset_now)||effective>old_gap)
                        throw std::invalid_argument("passive material removal offset exceeds its finite compression bound");
                } else {
                    // Keep the loaded offset directly; the second subtraction
                    // geometric-(geometric-g0) can erase a smaller positive g0.
                    offset_now=pyfloat::pymin(s.offset.get(node),geometric);
                    effective=geometric-offset_now;
                }
                s.offset.set(node,offset_now);
                r.offset_max=evidence_max(r.offset_max,offset_now);
                law_pen=effective;
            }
            // Nodal stiffness is read only at episode birth, never at a numerical master-face change.
            if((crossing || !s.nodal_stiffness.contains(node))) {
                if(c.face<0 || size_t(c.face)>=d.face_stiffness_size || size_t(node)>=d.node_A_size)
                    throw std::invalid_argument("nodal contact needs the layer stiffness of the pair's node and face");
                double Kn;
                if(d.retained_node(node)) {     // preserved orphan path: the last carried surface-layer support
                    const double Ks=d.node_K[node],master_stiffness_per_area=d.face_stiffness[c.face],As=d.node_A[node];
                    if(!std::isfinite(Ks) || !(Ks>0.) || !std::isfinite(As) || !(As>0.)
                       || !std::isfinite(master_stiffness_per_area) || !(master_stiffness_per_area>0.))
                        throw std::invalid_argument("nodal contact: the admitted pair has no finite positive stiffness");
                    Kn=nodal_series_stiffness(Ks,master_stiffness_per_area,As,p.penalty_multiplier,true);
                } else {
                    const auto scale=d.nodal_contact_scale(node,nc,ids,c.face,coords,nv);
                    const double Ks=scale[0],As=scale[1],master_stiffness_per_area=scale[2];
                    if(!std::isfinite(Ks) || !(Ks>0.) || !std::isfinite(As) || !(As>0.)
                       || !std::isfinite(master_stiffness_per_area) || !(master_stiffness_per_area>0.))
                        throw std::invalid_argument("nodal contact: the admitted pair needs finite positive volume-element support");
                    Kn=nodal_series_stiffness(Ks,master_stiffness_per_area,As,p.penalty_multiplier);
                }
                if(!std::isfinite(Kn) || !(Kn>0.))
                    throw std::invalid_argument("nodal contact: the admitted pair has no finite positive stiffness");
                s.nodal_stiffness.set(node,Kn);
            }
            s.gap.set(node,law_pen); s.face.set(node,c.face);
            s.weights.set(node,c.weights); s.vertices.set(node,ids);
            s.active_step.set(node,p.step); s.active_time.set(node,p.time);
            if(pen>p.pen_warn*p.h) ++r.pen_warn;
            if(d.reverse) {
                observe(c,-pen,ids);
                old_tracker=s.reverse_face.get(node,-1);
                Node recovered=recover(old_tracker,initial); transfer(node,recovered,c.face);
                s.reverse_face.set(node,c.face); s.reverse_normal.set(node,nc);
                if(!s.slip.contains({node,c.face})) set_slip({node,c.face},V3{});
            }
            Pair key{node,c.face}; auto prior=s.normal.find(key);
            auto candidate=c; candidate.normal=normal;
            double normal_stiffness=0.;
            double damping_time_factor=0.,area_report=0.;
            {     // (nodal; nts.py the same) alpha = K_n / kn, c_n = tau K_n per point, reference area reported
                if(size_t(node)>=d.node_tau_size) throw std::invalid_argument("nodal contact: a slave node outside the damping table");
                const double Kn=s.nodal_stiffness.get(node);
                normal_stiffness=Kn/p.kn;
                const double damping=d.node_tau[node]*Kn;
                damping_time_factor=normal_stiffness!=0. ? damping/normal_stiffness : 0.;
                area_report=d.node_A[node];     // cached reference tributary: a diagnostic, not the coefficient carrier
            }
            prepared.push_back({std::move(candidate),{},nc,x,position,relative_du,sub(vel(node),vm),s.slip.get(key),
                prior ? std::optional<V3>(*prior) : std::nullopt,std::move(observation),law_pen,normal_stiffness,tau,old_gap,crossing,s.cap.get(node),previous_face,old_tracker,{}});
            auto& q=prepared.back();
            q.raw_pen=pen;
            q.area_node=d.areas[node];                 // contact_area_node
            q.damping_time_factor=damping_time_factor; q.area_report=area_report;   // (nodal)
            if(admit_record) {
                // the face-change admission's row (kind: 0 fresh, 1 re-birth after a sweep closure in
                // grace, 2 live switch, 3 re-admission with previous face -1;
                // precedence fresh, crossing, transfer, switch):
                // [step, node, pass, kind, face, previous face, closed step, 4 vertex ids, pen, s, s_raw, s_old,
                // s_old_raw, p_eff_old, p_eff, g0_old, g0, fn_prev, fn, total, r_weight, r_frame, fallback, n_c (3),
                // n0 (3: the law's stored slip normal of the new key), membership]; the commit fills fn_prev through r_frame and n0
                q.admission=admission_rows.size();
                admission_rows.emplace_back(); auto& a=admission_rows.back();
                a[0]=double(p.step); a[1]=double(node); a[2]=d.reverse ? 1. : 0.;
                a[3]=fresh ? 0. : crossing ? 1. : (previous_face && *previous_face==-1) ? 3. : 2.;
                a[4]=double(c.face); a[5]=previous_face ? double(*previous_face) : -2.; a[6]=closed_step;
                for(size_t k=0;k<4;++k) a[7+k]=k<ids.size() ? double(ids[k]) : -1.;
                a[11]=pen; a[12]=rec_s; a[13]=rec_s_raw; a[14]=rec_s_old; a[15]=rec_s_old_raw; a[16]=old_gap; a[17]=law_pen;
                a[18]=rec_g0_old; a[19]=p.overlap_offset ? s.offset.get(node) : NAN; a[25]=rec_fallback;
                for(int k=0;k<3;++k) a[26+k]=nc[k];
                a[32]=c.membership ? 1. : 0.;
            }
            const auto frame=s.frame.find(key);
            const auto& anchors=(frame && frame->vertices.size()==ids.size() &&
                std::is_permutation(ids.begin(),ids.end(),frame->vertices.begin())) ? frame->vertices : ids;
            auto current=material_frame(anchors,coords,nv);
            auto previous=previous_coordinates.data
                ? material_frame(anchors,previous_coordinates.data,nv,nullptr,previous_coordinates.stride)
                : material_frame(anchors,coords,nv,du);
            if(p.mu>0.&&p.kt>0.) {
                q.history.emplace();q.history->previous_frame=previous;
                if(frame&&frame->vertices!=anchors)q.history->anchors=frame->vertices;
            }
            if(previous!=current) {
                auto relative=neg(delta);
                q.relative_du=sub(relative,rotate_material(old_relative ? *old_relative : sub(relative,q.relative_du),previous,current));
            }
            if(!previous_weights.empty()) {
                if(!q.history || !frame || frame->vertices!=anchors)
                    throw std::invalid_argument("same-facet friction lost its accepted material frame");
                q.history->old_weights=std::move(previous_weights);
                q.history->current_displacement=q.relative_du;
                q.relative_du=averaged_corotated_drive(ids,q.history->old_weights,c.weights,anchors,
                    previous,current,coords,du,nv,q.relative_du,previous_coordinates);
            }
            if(frame) {
                auto end=frame->vertices==anchors ? current : material_frame(frame->vertices,coords,nv);
                q.slip=rotate_material(q.slip,frame->basis,end);
                if(q.previous_normal) q.previous_normal=rotate_material(*q.previous_normal,frame->basis,end);
            } else if(q.slip!=V3{}) throw std::invalid_argument("nonzero contact slip history requires its material frame");
            q.frame={anchors,current};
            q.vertices=std::move(ids);
        }
        if(fw) witness.finish(d.fw_track_reset,d.fw_global_path);
        if(rec) r.record_count.insert(r.record_count.end(),count.begin(),count.end());
        commit_responses(prepared,d,admission_rows);
    }
    template<bool local_balance=true> ContactResult finish() {
        if(lifecycle_mode) throw std::logic_error("cannot finish a contact lifecycle transaction");
        for(Node node:body_pending) if(!body_outside.count(node) && !admitted(node))
            throw std::runtime_error("body episode handoff lacks an admitted current nearest boundary");
        // Run the same rejection guard before closure/pruning can unload maps.
        for(const auto& entry:rejected) if(!(entry.before==rejection_state(entry.node,entry.reverse))) {
            if(entry.reverse) ++r.reverse_rejected_engaged;
            else ++r.forward_rejected_engaged;
        }
        // These stages only erase from the channel they traverse: no callback
        // appends or compacts its rows. Preserve the separate accounting order.
        for(const auto& row:s.active_step.rows) if(row.live && !admitted(row.key)) {
            close(row.key);
        }
        for(const auto& row:s.active_step.rows) if(row.live && !grace(row.key)) {
            r.acc.released_E+=s.energy.get(row.key);
            erase_engagement(row.key);
        }
        for(const auto& row:s.normal_force.rows) if(row.live && !s.active_step.contains(row.key))
            s.normal_force.erase(row.key);
        for(const auto& row:s.slip.rows) if(row.live && !s.active_step.contains(row.key.first)) drop(row.key);
        for(const auto& row:s.reverse_face.rows) if(row.live && !s.active_step.contains(row.key)) {
            s.reverse_face.erase(row.key); s.reverse_normal.erase(row.key);
        }
        for(size_t n=0;n<nv;++n) if((r.stiffness[n]>0. || r.damping[n]>0.) && mass[n]>0.)
            r.dt_pair=pyfloat::pymin(r.dt_pair,oscillator_step(r.stiffness[n],r.damping[n],mass[n]));
        double en=0,et=0,pn=0,pt=0;
        for(const auto& row:s.energy.rows) if(row.live) { en+=row.value; if(!admitted(row.key)) pn+=row.value; }
        for(const auto& row:s.tangent_energy.rows) if(row.live) { et+=row.value; if(!admitted(row.key.first)) pt+=row.value; }
        r.stored=en+et; r.phantom=pn+pt;
        // Compact task-local forces are not a physical-owner assembly. MPI
        // computes these ratios after owner publication instead; its result
        // layout does not export the four task-local values below.
        if constexpr(local_balance) {
            // NumPy axis-0 reductions of the (node,3) force/cross-product arrays
            // accumulate in node order; only the flattened absolute sum is pairwise.
            V3 force_sum{},moment_sum{};
            std::vector<double> absolute(3*nv);
            for(size_t n=0;n<nv;++n) {
                V3 force{r.force[n],r.force[n+nv],r.force[n+2*nv]};
                force_sum=add(force_sum,force); moment_sum=add(moment_sum,cross(row(coords,n),force));
                for(size_t c=0;c<3;++c) absolute[3*n+c]=std::abs(force[c]);
            }
            // NumPy's outer reduction iterator chunks even contiguous arrays at
            // its runtime buffer size. Preserve BOTH levels of addition ordering.
            const double scale=contact_array_sum(absolute,p.reduction_block);
            r.balance_force=norm3_fresh(force_sum)/pyfloat::pymax(scale,1e-300);
            r.balance_moment=norm3_fresh(moment_sum)/pyfloat::pymax(scale*p.h,1e-300);
            r.balance_normal=norm3_fresh(r.moment_n)/pyfloat::pymax(scale*p.h,1e-300);
            r.balance_tangent=norm3_fresh(r.moment_t)/pyfloat::pymax(scale*p.h,1e-300);
        }
        if(p.viz) {
            r.viz_pen.resize(nv); r.viz_mask.resize(nv); r.viz_reaction.resize(3*nv);
            for(const auto& record:r.forward_pairs) {
                auto node=record.candidate.node;
                r.viz_pen[node]=record.pen; r.viz_mask[node]=1.;
                for(size_t c=0;c<3;++c) r.viz_reaction[node+c*nv]=record.force[c];
                for(size_t j=0;j<record.candidate.vertices.size();++j)
                    if(record.candidate.weights[j]>1e-10) r.viz_mask[Node(record.candidate.vertices[j])]=1.;
            }
            for(const auto& record:r.reverse_pairs) {
                auto node=record.candidate.node;
                r.viz_pen[node]=pyfloat::pymax(r.viz_pen[node],record.pen); r.viz_mask[node]=1.;
                for(size_t c=0;c<3;++c) r.viz_reaction[node+c*nv]+=record.force[c];
                for(auto v:record.candidate.vertices) r.viz_mask[Node(v)]=1.;
            }
        }
        return std::move(r);
    }
};
} // namespace ck
