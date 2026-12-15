// Contact input preparation and endpoint accounting; no Python/FEM objects.
#pragma once
#include "state.hpp"
#include "force_work.hpp"
#include <memory>

namespace ck {
struct NonfiniteContactDisplacement : std::runtime_error {
    NonfiniteContactDisplacement():std::runtime_error("non-finite completed-interval contact displacement") {}
};
// A native numerical backend function, resolved once at module initialization.
// Matching the installed double dot implementation preserves the Python reference's BLAS
// grouping without a Python callback or a second, potentially different BLAS.
using NativeDot = void (*)(void*,intptr_t,void*,intptr_t,void*,intptr_t,void*);
// Reference tributary-area contributions from slave faces to their nodes.
struct SlaveFaceShares {
    std::vector<Node> vertices, faces;
    std::vector<double> values;
    // Unit outward reference normals (3 per entry, row-major), orientation
    // kinds (1 oriented,0 unoriented) and per-node CSR. normals_present=false
    // means the producer supplied no orientation authority.
    std::vector<double> normals;
    std::vector<unsigned char> oriented;
    std::vector<Node> node_ptr, node_entries;
    bool normals_present=false;
    // Immutable face grouping (faces+1 offsets: each face loop in entry
    // order) and orientation signs against its Newell normal, for current
    // per-entry face normals and slave material/contact frames. Loopless tables retain delivered rows.
    std::vector<Node> loop_ptr;
    std::vector<signed char> signs;
    bool loops_present=false;
};
// Borrowed geometry/activity inputs and immutable surface tables for one evaluation.
struct ContactPreparationInputs {
    const double *reference=nullptr,*displacement=nullptr,*coordinates=nullptr,*increment=nullptr;
    std::vector<Node> bullet_vertices;
    std::array<double,6> bounds{};
    bool supplied_bounds=false,endpoint=false,book_damping=true,mutable_cells=false;
    const double* cells=nullptr;
    size_t cell_count=0;
    std::vector<Node> plate_owners,bullet_owners,surface_owners;
    SlaveFaceShares plate_shares,bullet_shares;
    std::shared_ptr<const SlaveFaceShares> immutable_plate_shares,immutable_bullet_shares;
    const SlaveFaceShares& shares(bool plate) const {
        const auto& fixed=plate ? immutable_plate_shares : immutable_bullet_shares;
        return fixed ? *fixed : (plate ? plate_shares : bullet_shares);
    }
    // the retained orphan slaves (every cell deleted, the mass retained): one share per node, face index = its
    // position, owner activity 1 -- the Python mirror is imppy/contact/surface.py slave_measure(retained=...)
    SlaveFaceShares plate_retained,bullet_retained;
    // limits.orphan_node_policy 'retain': a slave's support is its retained mass, so every face of the active
    // surface participates at activity 1 (the erosion floor does not decide it); the masters' activities are untouched
    double activity_threshold=0.,min_work=0.,injection_energy=0.;
    Node injection_events=0;
    NativeDot dot=nullptr;
    // the deletion lane's cells (operator.py _deletion_inputs: every cell of the adjacency as a CSR of corner rows,
    // its body, the cells the rebuild preceding this evaluation deleted); absent: the lane is not evaluated
    bool deletion=false;
    std::vector<Node> deletion_offsets,deletion_vertices,deletion_body,deletion_node_body,deletion_deleted;
};
// Prepared nodal coordinates, completed-interval increments, activity and areas.
// coordinates/increment use xyz per node; increment_major is component-major.
struct ContactEndpointFields {
    std::vector<double> coordinates,increment,plate_activity,bullet_activity,activity,plate_area,bullet_area;
    // the entries' participation this step (the node measure's own set), mutable cells only;
    // the retained orphans' scalar A_last per node (NaN: not retained)
    std::vector<unsigned char> plate_part,bullet_part;
    std::vector<double> plate_retained_area,bullet_retained_area;
    std::vector<double> increment_major;   // the increment component-major, as the damping maps
    std::array<double,6> bounds{};
};
inline std::vector<double> owner_activity(const ContactPreparationInputs& in,const std::vector<Node>& owners) {
    std::vector<double> result; result.reserve(owners.size());
    for(auto owner:owners) {
        if(owner<0 || size_t(owner)>=in.cell_count) throw std::invalid_argument("invalid contact face owner element");
        result.push_back(in.cells[owner]);
    }
    return result;
}
inline void eligible_measure(const SlaveFaceShares& shares,const std::vector<double>& owners,double threshold,
        std::vector<double>& area,std::vector<double>& activity,std::vector<unsigned char>* part=nullptr) {
    if(shares.vertices.size()!=shares.faces.size() || shares.vertices.size()!=shares.values.size())
        throw std::invalid_argument("invalid contact face-share layout");
    if(part) part->assign(shares.vertices.size(),0);
    for(size_t i=0;i<shares.vertices.size();++i) {
        const auto n=shares.vertices[i],f=shares.faces[i];
        if(n<0 || size_t(n)>=area.size() || f<0 || size_t(f)>=owners.size())
            throw std::invalid_argument("invalid contact face-share index");
        const auto a=owners[f];
        if(a>=threshold) { area[n]+=shares.values[i]; activity[n]=pyfloat::npmax(activity[n],a); if(part) (*part)[i]=1; }
    }
}
inline ContactEndpointFields prepare_contact(const ContactPreparationInputs& in,const ContactHistory& h,size_t nodes) {
    ContactEndpointFields out;
    out.coordinates.resize(3*nodes); out.increment.resize(3*nodes); out.increment_major.resize(3*nodes);
    if(!in.increment && h.previous_coordinates && h.previous_coordinates->size()!=3*nodes)
        throw std::invalid_argument("previous contact coordinates have wrong shape");
    // Each destination is a private allocation. Hoist evaluation-wide choices
    // out of the streaming passes; SIMD does not create worker threads.
    int nonfinite=0;
    if(!in.coordinates && !in.increment && h.previous_coordinates) {
        // The usual completed interval: fuse streams to avoid extra full-field
        // traffic at large node counts, without an exception branch per entry.
        #pragma omp simd reduction(|:nonfinite)
        for(size_t n=0;n<nodes;++n) {
            const auto x=in.reference[3*n]+in.displacement[n];
            const auto y=in.reference[3*n+1]+in.displacement[nodes+n];
            const auto z=in.reference[3*n+2]+in.displacement[2*nodes+n];
            const auto dx=x-(*h.previous_coordinates)[3*n];
            const auto dy=y-(*h.previous_coordinates)[3*n+1];
            const auto dz=z-(*h.previous_coordinates)[3*n+2];
            out.coordinates[3*n]=x; out.coordinates[3*n+1]=y; out.coordinates[3*n+2]=z;
            out.increment[3*n]=dx; out.increment[3*n+1]=dy; out.increment[3*n+2]=dz;
            out.increment_major[n]=dx; out.increment_major[nodes+n]=dy; out.increment_major[2*nodes+n]=dz;
            nonfinite|=!(std::isfinite(dx) && std::isfinite(dy) && std::isfinite(dz));
        }
    } else {
        if(in.coordinates) std::copy_n(in.coordinates,3*nodes,out.coordinates.data());
        else {
            #pragma omp simd
            for(size_t n=0;n<nodes;++n) {
                out.coordinates[3*n]=in.reference[3*n]+in.displacement[n];
                out.coordinates[3*n+1]=in.reference[3*n+1]+in.displacement[nodes+n];
                out.coordinates[3*n+2]=in.reference[3*n+2]+in.displacement[2*nodes+n];
            }
        }
        if(in.increment) std::copy_n(in.increment,3*nodes,out.increment.data());
        else if(h.previous_coordinates) {
            #pragma omp simd
            for(size_t i=0;i<3*nodes;++i) out.increment[i]=out.coordinates[i]-(*h.previous_coordinates)[i];
        }
        if(!in.increment && h.previous_coordinates) {
            // A finite difference against the accepted finite endpoint also
            // certifies the current coordinates; do not repeat their scan.
            #pragma omp simd reduction(|:nonfinite)
            for(size_t i=0;i<3*nodes;++i) nonfinite|=!std::isfinite(out.increment[i]);
        } else {
            // On the first endpoint the increment is exactly zero, and an
            // explicit increment need not expose a nonfinite current field.
            #pragma omp simd reduction(|:nonfinite)
            for(size_t i=0;i<3*nodes;++i)
                nonfinite|=!(std::isfinite(out.coordinates[i]) && std::isfinite(out.increment[i]));
        }
        for(size_t n=0;n<nodes;++n) {
            out.increment_major[n]=out.increment[3*n]; out.increment_major[nodes+n]=out.increment[3*n+1];
            out.increment_major[2*nodes+n]=out.increment[3*n+2];
        }
    }
    if(nonfinite) throw NonfiniteContactDisplacement();
    const auto check=[&](Node n) {
        if(n<0 || size_t(n)>=nodes) throw std::invalid_argument("invalid contact body vertex");
    };
    out.bounds=in.bounds;
    if(!in.supplied_bounds) {
        out.bounds={INF,INF,INF,-INF,-INF,-INF};
        for(auto n:in.bullet_vertices) { check(n); for(size_t d=0;d<3;++d) {
            out.bounds[d]=pyfloat::npmin(out.bounds[d],out.coordinates[3*n+d]);
            out.bounds[3+d]=pyfloat::npmax(out.bounds[3+d],out.coordinates[3*n+d]);
        }}
    }
    if(in.mutable_cells) {
        out.plate_activity=owner_activity(in,in.plate_owners);
        out.bullet_activity=owner_activity(in,in.bullet_owners);
        auto surface=owner_activity(in,in.surface_owners);
        out.activity.assign(nodes,0.); out.plate_area.assign(nodes,0.); out.bullet_area.assign(nodes,0.);
        const auto support=[&](std::vector<double> a) {    // nodal slave presence >0; raw master eligibility stays separate
            for(auto& x:a) x=x>0. ? 1. : 0.;
            return a;
        };
        eligible_measure(in.shares(true),support(out.plate_activity),in.activity_threshold,out.plate_area,out.activity,
                         &out.plate_part);
        eligible_measure(in.shares(false),support(surface),in.activity_threshold,out.bullet_area,out.activity,
                         &out.bullet_part);
        eligible_measure(in.plate_retained,std::vector<double>(in.plate_retained.vertices.size(),1.),
                         in.activity_threshold,out.plate_area,out.activity);
        eligible_measure(in.bullet_retained,std::vector<double>(in.bullet_retained.vertices.size(),1.),
                         in.activity_threshold,out.bullet_area,out.activity);
        // the retained orphans' scalar A_last, unprojected at the pair site (nts.py
        // topo.retained_slaves: the same values)
        const auto retained_area=[&](const SlaveFaceShares& r) {
            if(r.vertices.empty()) return std::vector<double>{};   // validated above; every lookup already guards size
            std::vector<double> a(nodes,NAN);
            for(size_t i=0;i<r.vertices.size();++i) if(r.vertices[i]>=0 && size_t(r.vertices[i])<nodes) a[r.vertices[i]]=r.values[i];
            return a;
        };
        out.plate_retained_area=retained_area(in.plate_retained);
        out.bullet_retained_area=retained_area(in.bullet_retained);
    }
    return out;
}
// Absorbed damping work and absolute work scale [J], with cumulative injection counters.
struct ContactDampingWork {
    double work=0.,scale=0.,min_work=0.,injection_energy=0.;
    Node injection_events=0;
};
inline ContactDampingWork finish_contact_endpoint(ContactHistory& h,const ContactPreparationInputs& in,
        const ContactEndpointFields& prepared,const std::vector<double>& force,const std::vector<double>& history_force,
        int reduction_block) {
    ContactDampingWork out{0.,0.,in.min_work,in.injection_energy,in.injection_events};
    const size_t size=force.size(),nodes=prepared.coordinates.size()/3;
    if(size!=3*nodes || history_force.size()!=size) throw std::invalid_argument("invalid contact endpoint force layout");
    if(in.book_damping) {
        std::vector<double> current(size);
        for(size_t i=0;i<size;++i) {
            current[i]=force[i]-history_force[i];
            if(in.endpoint&&!force_work_finite(current[i]))throw std::invalid_argument("nonfinite contact damping endpoint");
        }
        if(h.previous_damping) {
            if(h.previous_damping->size()!=size || !in.dot) throw std::invalid_argument("invalid contact damping endpoint");
            if(in.endpoint) {
                if(!h.previous_coordinates||h.previous_coordinates->size()!=prepared.coordinates.size())
                    throw std::invalid_argument("contact damping history has no original endpoint");
                const auto evidence=original_damping_work([&](auto&& scalar) {
                    for(size_t d=0;d<3;++d)for(size_t n=0;n<nodes;++n) {
                        const size_t i=d*nodes+n;
                        scalar((*h.previous_damping)[i],current[i],prepared.coordinates[3*n+d],(*h.previous_coordinates)[3*n+d]);
                    }
                });
                out.work=evidence.first;out.scale=evidence.second;
            } else {
            // Explicit-DU callers evaluate -sum(0.5*(F_previous+F_current)*du) as one in.dot over the
            // component-major 3N arrays, as the explicit-increment branch of contact.work.damper_work.
            std::vector<double> mid(size),du_storage;
            const double* previous=h.previous_damping->data();
            {
                double* __restrict m=mid.data(); const double* __restrict p=previous; const double* __restrict c=current.data();
                for(size_t i=0;i<size;++i) m[i]=0.5*(p[i]+c[i]);
            }
            const double* du=prepared.increment_major.size()==size ? prepared.increment_major.data() : nullptr;
            if(!du) {
                du_storage.resize(size);
                for(size_t d=0;d<3;++d) for(size_t n=0;n<nodes;++n) du_storage[d*nodes+n]=prepared.increment[3*n+d];
                du=du_storage.data();
            }
            in.dot(mid.data(),sizeof(double),const_cast<double*>(du),sizeof(double),&out.work,intptr_t(size),nullptr);
            out.work=-out.work;
            const size_t block=size_t(reduction_block);
            std::vector<double> absolute(std::min(block,size));
            out.scale=contact_buffered_sum(size,reduction_block,[&](size_t start,size_t count) {
                for(size_t k=0;k<count;++k) absolute[k]=std::abs(mid[start+k]*du[start+k]);
                return absolute.data();
            });
            }
        }
        out.min_work=std::min(out.min_work,out.work);
        if(out.work < -128.*EPS*std::max(out.scale,1.)) { ++out.injection_events; out.injection_energy+=-out.work; }
        h.previous_damping=std::move(current);
    } else h.previous_damping.reset();
    h.previous_coordinates=prepared.coordinates;
    return out;
}
} // namespace ck
