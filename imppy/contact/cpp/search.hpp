// Owner-local contact search: centroid ranking, ordering and hybrid selection.
// No Python objects or MPI calls. Preserve candidate order and scalar reroutes.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <optional>
#include <memory>
#include <thread>
#include <vector>
#include "kernels.hpp"
#include "validity.hpp"
#include "membership.hpp"
#include "pairs.hpp"
#include "features.hpp"

namespace ck {
struct ScreenedCandidates {
    std::vector<int64_t> nodes, offsets{0}, faces;
};
inline ScreenedCandidates screen_forward_candidates(const int64_t* queries,size_t nq,
        const double* coordinates,const double* centers,const double* normals,
        const double* thresholds,const bool* active,size_t nf,
        const int64_t* offsets,const int64_t* faces,bool sparse,int threads) {
    auto accept=[&](int64_t node,int64_t f) {
            V3 rel{coordinates[3*node]-centers[3*f], coordinates[3*node+1]-centers[3*f+1],
                   coordinates[3*node+2]-centers[3*f+2]};
            V3 n{normals[3*f],normals[3*f+1],normals[3*f+2]};
            double gap=dot3_red(rel,n);
            V3 dip{rel[0]-gap*n[0],rel[1]-gap*n[1],rel[2]-gap*n[2]};
            return norm3_red(dip)<=thresholds[f] && active[f];
    };
    // Cache packed predicates in bounded query windows. Scratch is at most 1 MiB
    // or one query's packed span, plus O(nq) offsets; no allocation in OMP.
    constexpr size_t mask_budget=1024*1024/sizeof(uint64_t);
    std::vector<uint64_t> mask;
    std::vector<size_t> mask_offsets{0},output_offsets;
    std::vector<int64_t> counts;
    ScreenedCandidates out;
    for(size_t first=0;first<nq;) {
        mask_offsets.resize(1); mask_offsets[0]=0;
        size_t last=first;
        while(last<nq) {
            auto node=queries[last];
            const size_t entries=sparse ? size_t(offsets[node+1]-offsets[node]) : nf;
            const size_t span=entries/64+(entries%64!=0);
            if(last>first && (span>mask_budget || mask_offsets.back()>mask_budget-span)) break;
            mask_offsets.push_back(mask_offsets.back()+span); ++last;
        }
        const size_t count=last-first;
        mask.resize(mask_offsets.back()); counts.assign(count,0); output_offsets.resize(count+1);
        #pragma omp parallel for schedule(static) num_threads(threads) if(nq>=1024)
        for(size_t q=0;q<count;++q) {
            const auto node=queries[first+q]; const auto begin=sparse ? offsets[node] : 0;
            const size_t span=sparse ? size_t(offsets[node+1]-begin) : nf;
            uint64_t word=0;
            for(size_t j=0;j<span;++j) {
                const auto f=sparse ? faces[begin+j] : int64_t(j);
                const bool keep=accept(node,f);
                word |= uint64_t(keep)<<(j%64); counts[q]+=keep;
                if(j%64==63 || j+1==span) { mask[mask_offsets[q]+j/64]=word; word=0; }
            }
        }
        output_offsets[0]=out.faces.size();
        for(size_t q=0;q<count;++q) {
            output_offsets[q+1]=output_offsets[q]+size_t(counts[q]);
            if(counts[q]) { out.nodes.push_back(queries[first+q]); out.offsets.push_back(output_offsets[q+1]); }
        }
        out.faces.resize(output_offsets[count]);
        #pragma omp parallel for schedule(static) num_threads(threads) if(nq>=1024)
        for(size_t q=0;q<count;++q) if(counts[q]) {
            const auto node=queries[first+q]; const auto begin=sparse ? offsets[node] : 0;
            auto at=output_offsets[q];
            for(size_t word_index=0;word_index<mask_offsets[q+1]-mask_offsets[q];++word_index) {
                auto word=mask[mask_offsets[q]+word_index];
                while(word) {
                    const auto j=64*word_index+size_t(__builtin_ctzll(word));
                    out.faces[at++]=sparse ? faces[begin+j] : int64_t(j);
                    word &= word-1;
                }
            }
        }
        first=last;
    }
    return out;
}

// One triangle/quad's Newell geometry. Match NumPy reductions from +0.0;
// winding/orientation and validity remain decisions of the caller.
inline void face_group_geometry(const double* p, int m, double* centroid,
                                double* unit, double& edge, double& norm) {
    V3 c{0.,0.,0.}, raw{0.,0.,0.};
    double maxe2=0.;
    for (int j=0; j<m; ++j) {
        const double *a=p+3*j, *b=p+3*((j+1)%m);
        for (int d=0; d<3; ++d) c[d]+=a[d];
        V3 local_a{a[0]-p[0],a[1]-p[1],a[2]-p[2]};
        V3 local_b{b[0]-p[0],b[1]-p[1],b[2]-p[2]};
        raw[0]+=(local_a[1]-local_b[1])*(local_a[2]+local_b[2]);
        raw[1]+=(local_a[2]-local_b[2])*(local_a[0]+local_b[0]);
        raw[2]+=(local_a[0]-local_b[0])*(local_a[1]+local_b[1]);
        V3 delta{b[0]-a[0],b[1]-a[1],b[2]-a[2]};
        double e2=dot3_red(delta,delta);
        maxe2=j ? pyfloat::npmax(maxe2,e2) : e2;
    }
    norm=newell_area_norm(raw,norm3_red(raw));
    edge=std::sqrt(maxe2);
    bool bad=!std::isfinite(norm) || norm<=GUARD_EPS*maxe2;
    for (int d=0; d<3; ++d) {
        centroid[d]=c[d]/m;
        unit[d]=bad ? (d==2 ? 1. : 0.) : raw[d]/norm;
    }
}

struct ForwardOwnerInput {
    const double *coordinates, *activity, *face_activity, *bounds;
    const int64_t *face_offsets, *face_vertices, *owner_offsets, *owner_vertices;
    size_t vertices, faces, face_entries, owner_entries, activity_size;
    bool has_activity, has_face_activity;
    double threshold, dip_factor, h_contact;
    bool validated=false; // only immutable, construction-validated connectivity
};
struct ForwardOwnerOutput {
    double *centers, *normals, *edges;
    bool *eroded, *inverted, *footprint;
    bool *masked=nullptr;   // (rim rule) optional: the faces live by activity but masked by validity (nts.py masked_out)
};

inline void validate_owner_connectivity(const ForwardOwnerInput& in) {
    for(int group=0;group<2;++group) {
        const auto off=group ? in.owner_offsets : in.face_offsets;
        const auto ids=group ? in.owner_vertices : in.face_vertices;
        const auto entries=group ? in.owner_entries : in.face_entries;
        if(off[0]!=0 || off[in.faces]<0 || size_t(off[in.faces])!=entries
                || !std::is_sorted(off,off+in.faces+1))
            throw std::invalid_argument("invalid forward owner geometry offsets");
        for(size_t j=0;j<entries;++j)
            if(ids[j]<0 || size_t(ids[j])>=in.vertices)
                throw std::invalid_argument("invalid forward owner geometry vertex");
    }
}

// Preserve the complete geometry/search contract. In particular, the validity
// footprint cannot cull the infinite normal prism or a retained history face.
// Gather directly from local coordinates; no expanded face/owner point arrays.
inline void forward_owner_geometry(const ForwardOwnerInput& in,
                                     const ForwardOwnerOutput& out, int threads) {
    if(!in.validated) validate_owner_connectivity(in);
    if(in.has_activity && in.activity_size!=in.vertices)
        throw std::invalid_argument("invalid forward owner nodal activity");
    #pragma omp parallel for schedule(static) num_threads(threads) if(in.faces>=1024)
    for(size_t f=0;f<in.faces;++f) {
        double *c=out.centers+3*f, *n=out.normals+3*f;
        c[0]=c[1]=c[2]=n[0]=n[1]=n[2]=out.edges[f]=0.;
        out.eroded[f]=in.has_face_activity && in.face_activity[f]<in.threshold;
        out.inverted[f]=out.footprint[f]=false;
        const auto begin=in.face_offsets[f], width=in.face_offsets[f+1]-begin;
        if(width!=3 && width!=4) continue; // caller retains its scalar polygon path
        double points[12];
        for(int j=0;j<width;++j) {
            const auto v=in.face_vertices[begin+j];
            for(int d=0;d<3;++d) points[3*j+d]=in.coordinates[3*v+d];
            if(!in.has_face_activity && in.has_activity
                    && in.activity[v]<in.threshold) out.eroded[f]=true;
        }
        double raw_norm;
        face_group_geometry(points,int(width),c,n,out.edges[f],raw_norm);
        V3 unit{n[0],n[1],n[2]}, delta{};
        V3 owner{0.,0.,0.};
        const auto ob=in.owner_offsets[f], oe=in.owner_offsets[f+1];
        for(auto j=ob;j<oe;++j)
            for(int d=0;d<3;++d) owner[d]+=in.coordinates[3*in.owner_vertices[j]+d];
        for(int d=0;d<3;++d) delta[d]=c[d]-owner[d]/std::max<int64_t>(oe-ob,1);
        out.inverted[f]=!out.eroded[f] && dot3_red(unit,delta)<0.;
        const double margin=(1.+in.dip_factor)*out.edges[f]+2.*in.h_contact;
        bool inside=true;
        for(int d=0;d<3;++d)
            inside=inside && c[d]>=in.bounds[d]-margin && c[d]<=in.bounds[3+d]+margin;
        out.footprint[f]=inside;
    }
}
inline void polygon_owner_geometry(const ForwardOwnerInput& in,const ForwardOwnerOutput& out) {
    // Polygons use the Python reference's scalar norms; they do not enter its gross
    // owner-centroid inversion diagnostic. Allocation stays outside OpenMP.
    for(size_t f=0;f<in.faces;++f) {
        const auto begin=in.face_offsets[f],width=in.face_offsets[f+1]-begin;
        if(width==3 || width==4) continue;
        if(width<3) throw std::invalid_argument("contact face needs at least three vertices");
        std::vector<V3> points(size_t(width),V3{});
        for(int64_t j=0;j<width;++j) {
            auto v=in.face_vertices[begin+j];
            std::copy_n(in.coordinates+3*v,3,points[j].data());
            if(!in.has_face_activity && in.has_activity && in.activity[v]<in.threshold)
                out.eroded[f]=true;
        }
        const auto c=mean_rows(points),n=polygon_normal_newell(points);
        std::copy(c.begin(),c.end(),out.centers+3*f); std::copy(n.begin(),n.end(),out.normals+3*f);
        for(int64_t j=0;j<width;++j) out.edges[f]=std::max(out.edges[f],norm3_fresh(sub(points[(j+1)%width],points[j])));
        const auto margin=(1.+in.dip_factor)*out.edges[f]+2.*in.h_contact;
        out.footprint[f]=true;
        for(int d=0;d<3;++d) out.footprint[f]&=c[d]>=in.bounds[d]-margin && c[d]<=in.bounds[3+d]+margin;
    }
}

struct ForwardCertificateInput {
    const int64_t *face_elements, *first_face;
    const double* reference;
    size_t elements;
    double quad_epsilon;
    uint64_t identity=0;   // the immutable tables' identity; zero means no certificate reuse
};
// One identity per immutable owner/certificate table set, never reused in a process.
inline uint64_t next_certificate_identity() { static std::atomic<uint64_t> counter{0}; return ++counter; }
// Optional certificate audit: re-verify reused verdicts and refuse disagreement.
inline std::atomic<bool>& certificate_audit_flag() { static std::atomic<bool> flag{false}; return flag; }
// Verdicts of the footprint's owner cells with a rigorous reuse margin: a cell is
// re-verified only when its vertices moved, relative to each other since its
// certification, beyond the bound under which its verdict provably cannot change
// (hex_certificate_one). The counters remain those of a complete certification at every call.
struct CertificateCache {
    // Verdicts with a reuse radius: the vertices' coordinates at certification are
    // kept, and every footprint entry is checked at every call against the largest
    // deviation of any of its vertices from the mean displacement of the entry's
    // vertices since then. The certificate quantities (Jacobian rows, face edges
    // and normals) are differences of vertex coordinates, so a rigid translation of
    // the entry costs nothing; the bounds in validity.hpp hold with that deviation
    // in place of the largest single-vertex motion because every bound came from
    // sums of shape gradients that vanish. The check is exact for each entry.
    // tau / bmin: the reserve of the certification the verdict comes from, written
    // with it (reserve: written); a reused verdict reports them -- hex_certificate_one's tau / bmin do not depend on its
    // reuse-bounds flag, so on unmoved coordinates they equal a recomputation bitwise
    struct Entry { double at[8][3]; double radius=0., tau=0., bmin=0.; std::int64_t verdict=0; bool reusable=false,valid=false,reserve=false; };
    struct FaceEntry { double at[4][3]; double radius=0.; std::int64_t verdict=0; bool reusable=false,valid=false; };
    std::vector<Entry> entries;
    std::vector<FaceEntry> faces;
    std::vector<uint32_t> cell_work,face_work;   // entries verified in the current call (2*index+audit flag)
    uint64_t identity=0; size_t elements=0,face_count=0;
    double quad_epsilon=-1.;
    size_t reused=0,recertified=0,nonreusable=0,faces_reused=0,faces_recertified=0,resets=0,last_owners=0,last_footprint=0;
    void bind(const ForwardCertificateInput& cert,size_t nf) {
        if(cert.identity!=identity || cert.elements!=elements || nf!=face_count || cert.quad_epsilon!=quad_epsilon) {
            entries.assign(cert.elements,Entry{}); faces.assign(nf,FaceEntry{});
            identity=cert.identity; elements=cert.elements; face_count=nf;
            quad_epsilon=cert.quad_epsilon; ++resets;
        }
    }
    // A valid reusable verdict whose vertices deviate, from their mean displacement
    // since certification, by less than its radius.
    template<class E> static bool within(const E& entry,const double* coordinates,const int64_t* vertices,int count) {
        if(!entry.valid || !entry.reusable) return false;
        return cell_certificate_within(entry.at,count,entry.radius,
            [&](int a) { return coordinates+3*vertices[a]; });
    }
};
struct ForwardOwnerEvidence {
    int64_t eroded=0, gross_flip=0;
    // inverted, undecided, degenerate_el, folded, degenerate, disagreement (owner-centroid flips of
    // verdict-1 / uncertified owners only)
    std::array<int64_t,6> validity{};
    // the certificate-reserve
    // block: largest raw tau / EPS_J over ADMITTED cells (verdict1/2/3).
    // An exact-completed cell retains its attempted floating tau, not an exact
    // proof margin. A reused floating verdict retains its original tau (lowest
    // cell on ties, first NaN wins). Also the owner-centroid flips of verdict-2 owners
    // -- a REPORT, not a disagreement -- with their first rows (face, owner cell, bmin, tau)
    double tau_ratio_max=0.; int64_t tau_cell=-1, flip_v2=0;
    std::vector<std::array<double,4>> flip_rows;
};
// Per-cell results with the raw floating proposal tau/bmin. UNKNOWN may be
// completed by an exact original-map proof; its raw values remain descriptive
// and it has no floating reuse radius. Reused records remain floating proofs.
struct CellRecords {
    std::vector<signed char> verdict; std::vector<double> tau, bmin;
    void reset(size_t n) { verdict.assign(n,9); tau.assign(n,0.); bmin.assign(n,0.); }
    void put(size_t e,std::int64_t v,double t,double b) { verdict[e]=(signed char)v; tau[e]=t; bmin[e]=b; }
    static constexpr size_t kRows=16;
    // Largest raw tau / EPS_J over ADMITTED cells, with the proof/proposal
    // distinction stated above, as numpy's argmax in cell order; a cell
    // without a record this call keeps verdict 9 and is not admitted
    void reserve_into(ForwardOwnerEvidence& result) const {
        double best=0.; int64_t cell=-1;
        for(size_t e=0;e<verdict.size();++e) {
            if(!contact_cell_positive(verdict[e])) continue;
            const double r=tau[e]/EPS_J;
            if(cell<0 || (!std::isnan(best) && (std::isnan(r) || r>best))) { best=r; cell=int64_t(e); }
        }
        result.tau_ratio_max=cell<0 ? 0. : best; result.tau_cell=cell;
    }
    // Exact-positive verdict3 retains the gross flip report but supplies no
    // false verdict2 low-point row. The full-floor cross-check also applies.
    bool flip(ForwardOwnerEvidence& result,size_t f,size_t e) const {
        if(verdict[e]==CONTACT_CELL_POSITIVE_UNCLASSIFIED) return true;
        if(verdict[e]!=2) return false;
        ++result.flip_v2;
        if(result.flip_rows.size()<kRows) result.flip_rows.push_back({double(f),double(e),bmin[e],tau[e]});
        return true;
    }
};

inline void validate_certificate_tables(const ForwardOwnerInput& in,const ForwardCertificateInput& cert) {
    for(size_t e=0;e<cert.elements;++e) {
        const auto f=cert.first_face[e];
        if(f<0 || size_t(f)>=in.faces || cert.face_elements[f]!=int64_t(e))
            throw std::invalid_argument("invalid contact certificate representative");
        const auto width=in.owner_offsets[f+1]-in.owner_offsets[f];
        if(width!=4 && width!=6 && width!=8)
            throw std::invalid_argument("unsupported contact certificate owner width");
    }
    for(size_t f=0;f<in.faces;++f) {
        const auto e=cert.face_elements[f], width=in.face_offsets[f+1]-in.face_offsets[f];
        if(e<0 || size_t(e)>=cert.elements || width<3)
            throw std::invalid_argument("invalid contact certificate face/owner");
        const auto representative=cert.first_face[e];
        const auto begin=in.owner_offsets[f], end=in.owner_offsets[f+1];
        const auto rb=in.owner_offsets[representative], re=in.owner_offsets[representative+1];
        if(end-begin!=re-rb || !std::equal(in.owner_vertices+begin,in.owner_vertices+end,in.owner_vertices+rb))
            throw std::invalid_argument("contact certificate owner connectivity disagrees");
    }
}

// Verification lists shorter than this run on the calling thread: a parallel
// region costs more than a few dozen certificates.
constexpr size_t kParallelCertificates=64;

// One native entry, with dependency-ordered geometry, unique-cell certificate
// and final face publication passes. Never certify once per incident face.
inline ForwardOwnerEvidence contact_owner_certificate(const ForwardOwnerInput& in,
        const ForwardCertificateInput& cert,const ForwardOwnerOutput& out,int threads,
        CertificateCache* cache=nullptr,double* clocks=nullptr) {
    ForwardOwnerEvidence result;
    auto tick=[]{ return std::chrono::steady_clock::now(); };
    auto mark=tick();
    auto charge=[&](int slot) { if(clocks) { auto now=tick(); clocks[slot]+=std::chrono::duration<double>(now-mark).count(); mark=now; } };
    if(!in.validated) validate_certificate_tables(in,cert);
    const bool caching=cache && cert.identity!=0;
    if(caching) cache->bind(cert,in.faces);
    charge(3);
    const bool audit=caching && certificate_audit_flag().load();
    std::vector<unsigned char> bad(cert.elements,0);
    CellRecords records; records.reset(cert.elements);
    for(size_t f=0;f<in.faces;++f) {
        result.eroded+=out.eroded[f];
        result.gross_flip+=out.inverted[f];
    }
    // Cells verified this call: every selected cell without a reusable verdict within its
    // radius (all of them without a cache; under audit the reusable ones too, compared
    // instead of replaced). Reused verdicts are tallied here, on the calling thread.
    std::vector<uint32_t> local_cells;
    std::vector<uint32_t>& cell_work=caching ? cache->cell_work : local_cells;
    cell_work.clear();
    int64_t inverted=0, undecided=0, degenerate_el=0;
    size_t reused_count=0,recertified_count=0,nonreusable_count=0,mismatches=0,unreserved=0,owners=0;
    for(size_t e=0;e<cert.elements;++e) {
        ++owners;
        if(caching) {
            const auto f=size_t(cert.first_face[e]);
            const auto begin=in.owner_offsets[f]; const int width=int(in.owner_offsets[f+1]-begin);
            const auto& entry=cache->entries[e];
            if(CertificateCache::within(entry,in.coordinates,in.owner_vertices+begin,width)) {
                if(audit) { cell_work.push_back(uint32_t(2*e+1)); continue; }
                const std::int64_t verdict=entry.verdict; ++reused_count;
                inverted+=verdict==-1; undecided+=verdict==0; degenerate_el+=verdict==2;
                bad[e]=!contact_cell_positive(verdict);
                // Reused: never an exact completion or verdict2. The stored
                // floating reserve accompanies the actual floating proof.
                unreserved+=!entry.reserve;
                records.put(e,verdict,entry.tau,entry.bmin);
                continue;
            }
        }
        cell_work.push_back(uint32_t(2*e));
    }
    if(caching) {
        cache->last_owners=owners; cache->last_footprint=0;
        for(size_t f=0;f<in.faces;++f) cache->last_footprint+=out.footprint[f];
    }
    charge(4);
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads) if(cell_work.size()>=kParallelCertificates) reduction(+:inverted,undecided,degenerate_el,reused_count,recertified_count,nonreusable_count,mismatches)
    for(size_t i=0;i<cell_work.size();++i) {
        const size_t e=cell_work[i]>>1; const bool compare=(cell_work[i]&1u)!=0;
        const auto f=size_t(cert.first_face[e]);
        const auto begin=in.owner_offsets[f], width=in.owner_offsets[f+1]-begin;
        double X[8][3], minimum, tau=0., bmin=0., level=0.; std::int64_t verdict; HexReuse hex;
        for(int a=0;a<width;++a)
            for(int d=0;d<3;++d) X[a][d]=in.coordinates[3*in.owner_vertices[begin+a]+d];
        if(width==8) hex=hex_certificate_one(X,cert.reference[e],3,caching && !compare,verdict,minimum,&tau,&bmin);
        else if(width==6) wedge_validity_one(X,cert.reference[e],3,verdict,minimum,EPS_J,&tau,&bmin,&level);
        else { tet_validity_one(X,cert.reference[e],verdict,minimum,EPS_J,&tau); bmin=minimum; }
        const bool exact_completed=verdict==0;
        if(exact_completed)verdict=complete_contact_cell_verdict(X,int(width),cert.reference[e],verdict);
        records.put(e,verdict,tau,bmin);
        if(compare) { mismatches+=verdict!=cache->entries[e].verdict; ++reused_count; }
        else {
            ++recertified_count;
            if(caching) {
                auto& entry=cache->entries[e];
                entry.radius=exact_completed ? 0. : width==8 ? hex_reuse_radius(hex)
                            : width==6 ? wedge_reuse_radius(X,cert.reference[e],verdict,tau,bmin,minimum,level)
                            : tet_reuse_radius(X,cert.reference[e],verdict,tau,minimum);
                entry.reusable=entry.radius>0.; entry.verdict=verdict; entry.valid=true;
                entry.tau=tau; entry.bmin=bmin; entry.reserve=true;   // the vouching certificate's reserve
                nonreusable_count+=!entry.reusable;
                for(int a=0;a<8;++a) for(int k=0;k<3;++k) entry.at[a][k]=a<width ? X[a][k] : 0.;
            }
        }
        inverted+=verdict==-1; undecided+=verdict==0; degenerate_el+=verdict==2;
        bad[e]=!contact_cell_positive(verdict);
    }
    charge(5);
    if(mismatches) throw std::logic_error("contact certificate reuse disagrees with re-verification");
    if(unreserved) throw std::logic_error("contact certificate reuse without its certification's reserve");
    if(caching) { cache->reused+=reused_count; cache->recertified+=recertified_count; cache->nonreusable+=nonreusable_count; }
    charge(1);
    // Every searchable quad: reuse or verify, including retained deep history outside the footprint.
    std::vector<int8_t> face_verdict(in.faces,1);
    std::vector<uint32_t> local_faces;
    std::vector<uint32_t>& face_work=caching ? cache->face_work : local_faces;
    face_work.clear();
    int64_t folded=0, degenerate=0, disagreement=0;
    size_t faces_reused_count=0,faces_recertified_count=0,face_mismatches=0;
    for(size_t f=0;f<in.faces;++f) {
        const auto begin=in.face_offsets[f], width=in.face_offsets[f+1]-begin;
        if(width==3) {   // the quads' inequality for triangles (validity.hpp triangle_face_validity_one), no reuse
            double points[3][3];
            for(int a=0;a<3;++a)
                for(int d=0;d<3;++d) points[a][d]=in.coordinates[3*in.face_vertices[begin+a]+d];
            const std::int64_t verdict=triangle_face_validity_one(points,cert.quad_epsilon);
            degenerate+=verdict==0; face_verdict[f]=int8_t(verdict);
            continue;
        }
        if(width!=4) continue;
        if(caching) {
            const auto& entry=cache->faces[f];
            if(CertificateCache::within(entry,in.coordinates,in.face_vertices+begin,4)) {
                if(audit) { face_work.push_back(uint32_t(2*f+1)); continue; }
                const std::int64_t verdict=entry.verdict; ++faces_reused_count;
                folded+=verdict==-1; degenerate+=verdict==0; face_verdict[f]=int8_t(verdict);
                continue;
            }
        }
        face_work.push_back(uint32_t(2*f));
    }
    #pragma omp parallel for schedule(dynamic,8) num_threads(threads) if(face_work.size()>=kParallelCertificates) reduction(+:folded,degenerate,faces_reused_count,faces_recertified_count,face_mismatches)
    for(size_t i=0;i<face_work.size();++i) {
        const size_t f=face_work[i]>>1; const bool compare=(face_work[i]&1u)!=0;
        const auto begin=in.face_offsets[f];
        double points[4][3];
        for(int a=0;a<4;++a)
            for(int d=0;d<3;++d) points[a][d]=in.coordinates[3*in.face_vertices[begin+a]+d];
        const auto proof=quad_certificate(points,cert.quad_epsilon);
        const std::int64_t verdict=proof.verdict;
        if(compare) { face_mismatches+=verdict!=cache->faces[f].verdict; ++faces_reused_count; }
        else {
            ++faces_recertified_count;
            if(caching) {
                auto& entry=cache->faces[f];
                entry.radius=quad_reuse_radius(proof,cert.quad_epsilon); entry.reusable=entry.radius>0.;
                entry.verdict=verdict; entry.valid=true;
                for(int a=0;a<4;++a) for(int k=0;k<3;++k) entry.at[a][k]=points[a][k];
            }
        }
        folded+=verdict==-1; degenerate+=verdict==0; face_verdict[f]=int8_t(verdict);
    }
    if(face_mismatches) throw std::logic_error("contact face certificate reuse disagrees with re-verification");
    if(caching) { cache->faces_reused+=faces_reused_count; cache->faces_recertified+=faces_recertified_count; }
    // Invalid selected cells mask ALL their faces, including faces outside
    // the footprint. Gross-flip disagreement excludes neither distant
    // faces nor duplicate face incidences and precedes erosion publication.
    for(size_t f=0;f<in.faces;++f) {
        const bool invalid=bad[cert.face_elements[f]] || face_verdict[f]!=1;
        if(out.inverted[f] && !invalid && !records.flip(result,f,size_t(cert.face_elements[f]))) ++disagreement;
        if(out.masked) out.masked[f]=invalid && !out.eroded[f];   // (rim rule) the shadow's reason 1
        out.eroded[f]=out.eroded[f] || invalid;
    }
    result.validity={inverted,undecided,degenerate_el,folded,degenerate,disagreement};
    records.reserve_into(result);
    charge(2);
    return result;
}

inline ForwardOwnerEvidence forward_owner_precompute(const ForwardOwnerInput& in,
        const ForwardCertificateInput& cert,const ForwardOwnerOutput& out,int threads,CertificateCache* cache=nullptr,
        double* clocks=nullptr) {
    const auto start=std::chrono::steady_clock::now();
    forward_owner_geometry(in,out,threads); polygon_owner_geometry(in,out);
    if(clocks) clocks[0]+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return contact_owner_certificate(in,cert,out,threads,cache,clocks);
}

// Certificates on demand (the serial operator): every encountered owner cell and
// quad is certified, or its cached verdict reused, the first time the search or the law
// examines one of its faces; a face never examined costs nothing, and the counters
// describe the examined subset. Verdicts are pure functions of the coordinates: one
// thread claims each entry, publishes it, and any other thread asking meanwhile waits
// for that publication (microseconds; faces depend on cells, cells on nothing).
struct LazyCertificate {
    const ForwardOwnerInput* in=nullptr; const ForwardCertificateInput* cert=nullptr; ForwardOwnerOutput out{};
    CertificateCache* cache=nullptr; bool caching=false,audit=false;
    std::unique_ptr<std::atomic<signed char>[]> cell_state,face_state;   // 0 unknown, 1 claimed, 2 valid, 3 invalid
    size_t cell_capacity=0,face_capacity=0;
    std::atomic<int64_t> inverted{0},undecided{0},degenerate_el{0},folded{0},degenerate{0};
    std::atomic<size_t> reused{0},recertified{0},nonreusable{0},faces_reused{0},faces_recertified{0},mismatches{0},owners{0};
    std::atomic<size_t> unreserved{0};   // reused entries without their certificate's reserve (defensive)
    int64_t eroded=0,gross_flip=0;
    CellRecords records;   // one writer per cell (its claimant), published by the Claim's release store
    static void reset(std::unique_ptr<std::atomic<signed char>[]>& storage,size_t& capacity,size_t count) {
        if(count>capacity) { storage.reset(new std::atomic<signed char>[count]); capacity=count; }
        for(size_t i=0;i<count;++i) storage[i].store(0,std::memory_order_relaxed);
    }
    // The complete geometry pass of every face; certificates follow on demand.
    void prepare(const ForwardOwnerInput& input,const ForwardCertificateInput& certificate,
                    const ForwardOwnerOutput& fields,int threads,CertificateCache* reuse) {
        in=&input; cert=&certificate; out=fields; cache=reuse;
        forward_owner_geometry(input,fields,threads); polygon_owner_geometry(input,fields);
        if(!input.validated) validate_certificate_tables(input,certificate);
        caching=cache && certificate.identity!=0;
        if(caching) cache->bind(certificate,input.faces);
        audit=caching && certificate_audit_flag().load();
        reset(cell_state,cell_capacity,certificate.elements); reset(face_state,face_capacity,input.faces);
        records.reset(certificate.elements);
        eroded=gross_flip=0;
        size_t footprint=0;
        for(size_t f=0;f<input.faces;++f) {
            footprint+=fields.footprint[f];
            eroded+=fields.eroded[f]; gross_flip+=fields.inverted[f];
        }
        if(caching) { cache->last_footprint=footprint; cache->last_owners=0; }
        inverted=undecided=degenerate_el=folded=degenerate=0;
        reused=recertified=nonreusable=faces_reused=faces_recertified=mismatches=owners=unreserved=0;
    }
    static signed char wait(std::atomic<signed char>& state) {
        signed char s;
        while((s=state.load(std::memory_order_acquire))<2) std::this_thread::yield();
        return s;
    }
    // A claimant must publish even if a future certificate implementation
    // throws. The enclosing query batch still propagates the original error.
    struct Claim {
        std::atomic<signed char>& state;
        signed char verdict=3;
        explicit Claim(std::atomic<signed char>& value) noexcept : state(value) {}
        Claim(const Claim&)=delete;
        ~Claim() { state.store(verdict,std::memory_order_release); }
    };
    bool cell_bad(size_t e) {
        auto& state=cell_state[e];
        const signed char seen=state.load(std::memory_order_acquire);
        if(seen>=2) return seen==3;
        signed char expected=0;
        if(!state.compare_exchange_strong(expected,1,std::memory_order_acq_rel)) return wait(state)==3;
        Claim publication(state);
        ++owners;
        const auto f=size_t(cert->first_face[e]);
        const auto begin=in->owner_offsets[f]; const int width=int(in->owner_offsets[f+1]-begin);
        std::int64_t verdict=0;
        CertificateCache::Entry* entry=caching ? &cache->entries[e] : nullptr;
        const bool within=entry && CertificateCache::within(*entry,in->coordinates,in->owner_vertices+begin,width);
        if(within && !audit) {          // reused: the original certificate's rounding reserve
            verdict=entry->verdict; ++reused; unreserved+=!entry->reserve;
            records.put(e,verdict,entry->tau,entry->bmin);
        }
        else {
            double X[8][3], minimum, tau=0., bmin=0., level=0.; HexReuse hex;
            for(int a=0;a<width;++a)
                for(int d=0;d<3;++d) X[a][d]=in->coordinates[3*in->owner_vertices[begin+a]+d];
            if(width==8) hex=hex_certificate_one(X,cert->reference[e],3,caching && !within,verdict,minimum,&tau,&bmin);
            else if(width==6) wedge_validity_one(X,cert->reference[e],3,verdict,minimum,EPS_J,&tau,&bmin,&level);
            else { tet_validity_one(X,cert->reference[e],verdict,minimum,EPS_J,&tau); bmin=minimum; }
            const bool exact_completed=verdict==0;
            if(exact_completed)verdict=complete_contact_cell_verdict(X,width,cert->reference[e],verdict);
            records.put(e,verdict,tau,bmin);
            if(within) { mismatches+=verdict!=entry->verdict; ++reused; }
            else {
                ++recertified;
                if(entry) {
                    entry->radius=exact_completed ? 0. : width==8 ? hex_reuse_radius(hex)
                                : width==6 ? wedge_reuse_radius(X,cert->reference[e],verdict,tau,bmin,minimum,level)
                                : tet_reuse_radius(X,cert->reference[e],verdict,tau,minimum);
                    entry->reusable=entry->radius>0.; entry->verdict=verdict; entry->valid=true;
                    entry->tau=tau; entry->bmin=bmin; entry->reserve=true;   // the vouching reserve
                    nonreusable+=!entry->reusable;
                    for(int a=0;a<8;++a) for(int k=0;k<3;++k) entry->at[a][k]=a<width ? X[a][k] : 0.;
                }
            }
        }
        if(verdict==-1) ++inverted; else if(verdict==0) ++undecided; else if(verdict==2) ++degenerate_el;
        const bool admissible=contact_cell_positive(verdict);
        publication.verdict=admissible ? 2 : 3;
        return !admissible;
    }
    // An invalid selected owner masks every one of its faces, in or out of the footprint.
    bool face_invalid(size_t f) {
        auto& state=face_state[f];
        const signed char seen=state.load(std::memory_order_acquire);
        if(seen>=2) return seen==3;
        signed char expected=0;
        if(!state.compare_exchange_strong(expected,1,std::memory_order_acq_rel)) return wait(state)==3;
        Claim publication(state);
        bool invalid=cell_bad(size_t(cert->face_elements[f]));
        const auto begin=in->face_offsets[f]; const auto width=in->face_offsets[f+1]-begin;
        if(width==4) {
            std::int64_t verdict;
            CertificateCache::FaceEntry* entry=caching ? &cache->faces[f] : nullptr;
            const bool within=entry && CertificateCache::within(*entry,in->coordinates,in->face_vertices+begin,4);
            if(within && !audit) { verdict=entry->verdict; ++faces_reused; }
            else {
                double points[4][3];
                for(int a=0;a<4;++a)
                    for(int d=0;d<3;++d) points[a][d]=in->coordinates[3*in->face_vertices[begin+a]+d];
                const auto proof=quad_certificate(points,cert->quad_epsilon);
                verdict=proof.verdict;
                if(within) { mismatches+=verdict!=entry->verdict; ++faces_reused; }
                else {
                    ++faces_recertified;
                    if(entry) {
                        entry->radius=quad_reuse_radius(proof,cert->quad_epsilon); entry->reusable=entry->radius>0.;
                        entry->verdict=verdict; entry->valid=true;
                        for(int a=0;a<4;++a) for(int k=0;k<3;++k) entry->at[a][k]=points[a][k];
                    }
                }
            }
            if(verdict==-1) ++folded; else if(verdict==0) ++degenerate;
            invalid=invalid || verdict!=1;
        } else if(width==3) {   // the quads' inequality for triangles
            double points[3][3];
            for(int a=0;a<3;++a)
                for(int d=0;d<3;++d) points[a][d]=in->coordinates[3*in->face_vertices[begin+a]+d];
            const std::int64_t verdict=triangle_face_validity_one(points,cert->quad_epsilon);
            if(verdict==0) ++degenerate;
            invalid=invalid || verdict!=1;
        }
        publication.verdict=invalid ? 3 : 2;
        return invalid;
    }
    bool masked(int64_t f) { return out.eroded[f] || face_invalid(size_t(f)); }
    // After the search and the law: the examined subset's counters, disagreement over the
    // inverted faces (certified here when not examined), reuse counters into the cache.
    ForwardOwnerEvidence evidence() {
        int64_t disagreement=0;
        ForwardOwnerEvidence result;
        for(size_t f=0;f<in->faces;++f)
            if(out.inverted[f] && !face_invalid(f) && !records.flip(result,f,size_t(cert->face_elements[f]))) ++disagreement;
        if(mismatches) throw std::logic_error("contact certificate reuse disagrees with re-verification");
        if(unreserved) throw std::logic_error("contact certificate reuse without its certification's reserve");
        if(caching) {
            cache->reused+=reused; cache->recertified+=recertified; cache->nonreusable+=nonreusable;
            cache->faces_reused+=faces_reused; cache->faces_recertified+=faces_recertified; cache->last_owners=owners;
        }
        result.eroded=eroded; result.gross_flip=gross_flip;
        result.validity={inverted.load(),undecided.load(),degenerate_el.load(),folded.load(),degenerate.load(),disagreement};
        records.reserve_into(result);
        return result;
    }
};

struct CentroidCandidate {
    double distance;
    int64_t order, index;
};

inline bool centroid_less(const CentroidCandidate& a, const CentroidCandidate& b) {
    if (a.distance != b.distance) return a.distance < b.distance;
    if (a.order != b.order) return a.order < b.order;
    return a.index < b.index;
}

// Match the original gap^2 + ||rel-gap*n||^2, including sqrt then square.
// Replacing this by Euclidean distance can change a cutoff tie in roundoff.
// These three-term sums omit red3's leading +0. Any differing signed-zero
// gap is squared or subtracted identically here; squared dip terms are >=0.
inline double centroid_distance(const double* x, const double* c, const double* n) {
    double r0=x[0]-c[0], r1=x[1]-c[1], r2=x[2]-c[2];
    double gap=(r0*n[0]+r1*n[1])+r2*n[2];
    double d0=r0-gap*n[0], d1=r1-gap*n[1], d2=r2-gap*n[2];
    double dip=std::sqrt((d0*d0+d1*d1)+d2*d2);
    return gap*gap+dip*dip;
}

// Caller supplies k entries of scratch. A worst-first heap admits the same
// cutoff ties as nearest_centroids; results leave in canonical face order.
inline bool centroid_row(const double* x, const double* c, const double* n,
                         const int64_t* order, int64_t nf, int64_t k,
                         CentroidCandidate* heap, int64_t* indices, double* distances) {
    if(k<0 || nf<0 || k>nf) return false;
    if(k==0) return true;
    int64_t size=0;
    for (int64_t f=0; f<nf; ++f) {
        CentroidCandidate item{centroid_distance(x,c+3*f,n+3*f),order[f],f};
        if (std::isnan(item.distance)) return false;
        if (size<k) {
            heap[size++]=item;
            std::push_heap(heap,heap+size,centroid_less);
        } else if (centroid_less(item,heap[0])) {
            std::pop_heap(heap,heap+k,centroid_less);
            heap[k-1]=item;
            std::push_heap(heap,heap+k,centroid_less);
        }
    }
    std::sort(heap,heap+k,[](const auto& a,const auto& b) {
        return a.order!=b.order ? a.order<b.order : a.index<b.index;
    });
    for (int64_t j=0; j<k; ++j) {
        indices[j]=heap[j].index;
        distances[j]=heap[j].distance;
    }
    return true;
}

// Validated read-only CSR candidate and query views.
struct HybridCandidates {
    const double *points, *normals, *distance2, *uncertainty, *max_edge;
    const std::int64_t *point_offsets, *node_offsets, *faces;
    const bool* enabled=nullptr;  // Optional retry mask over the original geometry rows.
    const double* lower=nullptr;  // fallback only: a rigorous lower bound of dist2 per lane-less candidate (NaN = none)
};
struct HybridQueries {
    const double *points, *initial_coordinates;
    const std::int64_t* previous_face;
    const bool* has_initial_coordinates;
    size_t count;
};
struct HybridOutput {
    std::int64_t *position, *weight_offsets, *counts;
    double *distance2, *normal, *gap, *dip, *coordinates;
    bool *has_coordinates, *has_result;
    // (forward witness) per node (hyst_kept, far_nearer) evidence levels; nullptr: nothing computed
    std::int64_t* evidence=nullptr;
};
// Original-input enclosures for forward pruning. Proposal lanes never carry
// exclusion authority; unsupported range retains the face for scalar work.
inline double hybrid_box_lower(const double* points,std::int64_t begin,std::int64_t end,const V3& query) {
    if(!quad_support::supported_arithmetic()) return 0.;
    if(begin==end || !finite3(query)) return 0.;
    V3 lo{INF,INF,INF},hi{-INF,-INF,-INF};
    for(std::int64_t r=begin;r<end;++r) {
        const V3 p{points[3*r],points[3*r+1],points[3*r+2]};
        if(!finite3(p)) return 0.;
        for(int d=0;d<3;++d) { lo[d]=std::min(lo[d],p[d]); hi[d]=std::max(hi[d],p[d]); }
    }
    double result=0.;
    for(int d=0;d<3;++d) {
        const double near=std::max({lo[d]-query[d],query[d]-hi[d],0.});
        if(!std::isfinite(near)) return 0.;
        const double gap=std::nextafter(near,0.),square=gap*gap;
        if(!std::isfinite(square)) return 0.;
        const double total=result+std::nextafter(square,0.);
        if(!std::isfinite(total)) return 0.;
        result=std::nextafter(total,0.);
    }
    return result;
}
inline double hybrid_feasible_upper(const std::vector<V3>& points,const V3& query,const FaceResult& result) {
    if(!quad_support::supported_arithmetic()) return INF;
    if(points.size()==4 && result.has_xieta) {
        const P4 patch{points[0],points[1],points[2],points[3]};
        const auto value=quad_feasible_value(patch,query,result.xieta[0],result.xieta[1],result.dist2);
        if(value.valid) return value.hi;
    }
    // Any original vertex is feasible for TRI, QUAD and polygon-fan faces.
    double upper=INF;
    for(const auto& vertex:points) {
        double total=0.;
        for(int d=0;d<3;++d) {
            const double delta=vertex[d]-query[d];
            if(!std::isfinite(delta)) { total=INF; break; }
            const double magnitude=std::nextafter(std::abs(delta),INF),square=magnitude*magnitude;
            if(!std::isfinite(square)) { total=INF; break; }
            total=std::nextafter(total+std::nextafter(square,INF),INF);
        }
        upper=std::min(upper,total);
    }
    return upper;
}
inline void select_hybrid(const HybridCandidates& candidates,const HybridQueries& queries,
                          bool tracked,double hyst,const HybridOutput& output,
                          std::vector<double>& w_all,CpStats& st) {
    // Fallback selection is an unbiased minimum, even when the caller retains
    // a previous-face hint. Match select_hybrid_batched_reference centrally.
    if(!tracked) hyst=0.;
    const auto pp=candidates.points, pn=candidates.normals, pd2=candidates.distance2;
    const auto pdl=candidates.uncertainty, pme=candidates.max_edge;
    const auto pco=candidates.point_offsets, pno=candidates.node_offsets, pc=candidates.faces;
    const auto pX=queries.points, pxe=queries.initial_coordinates;
    const auto phf=queries.previous_face;
    const auto phx=queries.has_initial_coordinates;
    const auto n_nodes=queries.count;
    const auto pbp=output.position, pwo=output.weight_offsets, pst=output.counts;
    const auto pbd=output.distance2, pnu=output.normal, pg=output.gap, pdp=output.dip, pxo=output.coordinates;
    const auto phxo=output.has_coordinates, phr=output.has_result;
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<ck::V3> rows;  // Reuse capacity across exact candidate solves.
    std::vector<std::int64_t> order;   // the fallback's visiting order, reused across nodes
    std::vector<double> bounds;
    pwo[0] = 0;
    for (size_t k = 0; k < n_nodes; k++) {
        const ck::V3 x{pX[3 * k], pX[3 * k + 1], pX[3 * k + 2]};
        const std::int64_t hf = phf[k];
        std::int64_t bpos = -1; double bd2 = INF,best_upper=INF; ck::FaceResult best; bool have_best = false;
        std::int64_t s_scalar = 0, s_batched = 0, s_amb = 0, s_far = 0, s_viol = 0;
        const bool wit=output.evidence!=nullptr;
        double h_ex=INF,f_ex=INF,f_lo=INF;
        // Cache geometric bounds once, before expensive projection. Packed
        // production calls need no Newton proposals to schedule scalar work.
        const std::int64_t first=pno[k],last=pno[k+1];
        bounds.resize(size_t(last-first)); order.clear();
        for(std::int64_t c=first;c<last;++c) {
            order.push_back(c);
            bounds[size_t(c-first)]=candidates.enabled && !candidates.enabled[c]
                ? 0. : hybrid_box_lower(pp,pco[c],pco[c+1],x);
        }
        if(!tracked) std::stable_sort(order.begin(),order.end(),[&](std::int64_t a,std::int64_t b) {
            const double ka=bounds[size_t(a-first)],kb=bounds[size_t(b-first)];
            return ka!=kb ? ka<kb : a<b;
        });
        for (std::int64_t c : order) {
            if(candidates.enabled && !candidates.enabled[c]) continue;
            const std::int64_t i = c - pno[k];
            const double lower=bounds[size_t(c-first)];
            if(!tracked && lower>best_upper) { ++s_batched; continue; }
            const double ft=tracked ? pyfloat::sq(4.*pme[c]+1e-12) : INF;
            if(tracked && lower>ft) { ++s_far; ++s_batched; if(wit) f_lo=std::min(f_lo,lower); continue; }
            rows.clear(); rows.reserve(size_t(pco[c+1]-pco[c]));
            for(std::int64_t r=pco[c];r<pco[c+1];++r) rows.push_back({pp[3*r],pp[3*r+1],pp[3*r+2]});
            const bool lead=bpos>=0 && pc[pno[k]+bpos]==hf && pc[c]!=hf;
            const double thr=lead ? bd2*(1.-hyst) : bd2;
            const bool approximate=pd2 && std::isfinite(pd2[c]);
            const bool certain_better=approximate && pdl && std::isfinite(pdl[c]) && pd2[c]+pdl[c]<thr;
            const V3 nrm{pn[3*c],pn[3*c+1],pn[3*c+2]};
            std::optional<V2> xe;
            if(phx[k] && pc[c]==hf) xe=V2{pxe[2*k],pxe[2*k+1]};
            const auto res=face_closest_eval(rows,nrm,x,xe,feature_distance_hint(best_upper,rows,x),false,st);
            const double dist2=res.dist2;
            ++s_scalar;
            if(approximate && !certain_better) ++s_amb;
            if(tracked && std::isfinite(dist2) && dist2>ft) { ++s_far; if(wit) f_ex=std::min(f_ex,dist2); continue; }
            if(!std::isfinite(dist2)) { if(certain_better) ++s_viol; continue; }
            if(certain_better && !(dist2<thr)) ++s_viol;
            if(dist2<thr || (bpos>=0 && dist2==bd2 && i<bpos)) {
                bpos=i; bd2=dist2; best=res; have_best=true;
                const double upper=hybrid_feasible_upper(rows,x,res);
                best_upper=std::isfinite(upper) && upper>=0. ? upper : INF;
                if(wit) h_ex=INF;
            } else if(wit && lead) h_ex=std::min(h_ex,dist2);
        }

        if(wit) {
            const bool tr=tracked && bpos>=0;
            output.evidence[2*k]=(tr && pc[pno[k]+bpos]==hf && h_ex<bd2) ? std::int64_t(3) : std::int64_t(0);
            output.evidence[2*k+1]=tr ? (f_ex<bd2 ? std::int64_t(3) : f_lo<bd2 ? std::int64_t(1) : std::int64_t(0)) : std::int64_t(0);
        }
        pbp[k] = bpos; pbd[k] = bd2; phr[k] = have_best;
        pst[5 * k] = s_scalar; pst[5 * k + 1] = s_batched; pst[5 * k + 2] = s_amb; pst[5 * k + 3] = s_far; pst[5 * k + 4] = s_viol;
        if (have_best) {
            for (double wv : best.w) w_all.push_back(wv);
            for (int j = 0; j < 3; j++) pnu[3 * k + j] = best.n_use[j];
            pg[k] = best.gap_signed; pdp[k] = best.dip; phxo[k] = best.has_xieta;
            pxo[2 * k] = best.has_xieta ? best.xieta[0] : 0.0; pxo[2 * k + 1] = best.has_xieta ? best.xieta[1] : 0.0;
        } else {
            for (int j = 0; j < 3; j++) pnu[3 * k + j] = 0.0;
            pg[k] = 0.0; pdp[k] = 0.0; phxo[k] = false; pxo[2 * k] = 0.0; pxo[2 * k + 1] = 0.0;
        }
        pwo[k + 1] = std::int64_t(w_all.size());
    }
}
} // namespace ck
