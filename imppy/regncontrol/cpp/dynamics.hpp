// Local velocity integration and mass-metric unilateral projection.
// Arrays use component-major nodal DOFs. No Python, FEM or MPI ownership.
// Preserve row/reduction order; the caller exchanges shared velocities.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "../../cpp/numerics_cpp/array_math.hpp"

namespace mk {
using numerics::nsum;
// Local grain, not global DOFs. A lower grain wins in isolation but regresses
// under hybrid MPI/OpenMP contention; keep small worker partitions serial.
constexpr size_t velocity_omp_min_dofs = 32768;
inline void velocity_kick(double* velocity, const double* acceleration,
                          const bool* free, size_t count, double factor, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if (count >= velocity_omp_min_dofs)
    for (size_t i=0;i<count;++i) {
        if (free[i]) velocity[i]+=factor*acceleration[i];
        else velocity[i]=0.;
    }
}

struct ImpulseRows {
    const int64_t *off, *verts;
    const double *grad, *diag, *target;
    size_t n, nv;
    // Fixed parent supports let the compiler unroll the same slot arithmetic
    // and reduction. Other CSR widths keep their generic stack/overflow path.
    template<size_t Width>
    double dot_fixed(int64_t first, const double* vel) const {
        std::array<double,Width> terms;
        for(size_t slot=0;slot<Width;++slot) {
            const int64_t a=first+slot;
            terms[slot]=(grad[3*a]*vel[verts[a]]+grad[3*a+1]*vel[verts[a]+nv])+grad[3*a+2]*vel[verts[a]+2*nv];
        }
        return nsum(terms.data(),Width);
    }
    double dot(size_t k, const double* vel) const {
        const size_t width=off[k+1]-off[k];
        if(width==8) return dot_fixed<8>(off[k],vel);
        if(width==6) return dot_fixed<6>(off[k],vel);
        std::array<double,8> local;
        std::vector<double> overflow(width>local.size()?width:0);
        double* terms=width>local.size()?overflow.data():local.data();
        for(int64_t a=off[k];a<off[k+1];++a)
            terms[a-off[k]]=(grad[3*a]*vel[verts[a]]+grad[3*a+1]*vel[verts[a]+nv])+grad[3*a+2]*vel[verts[a]+2*nv];
        return nsum(terms,width);
    }
};

inline void impulse_sweep(const ImpulseRows& r, const int64_t* ids, size_t ng,
                          double* v, const double* mi, double* l, double relaxation=1.) {
    for(size_t j=0;j<ng;++j) {
        auto k=ids[j]; double next=std::max(0.,l[k]+relaxation*((r.target[k]-r.dot(k,v))/r.diag[k]));
        double dl=next-l[k]; if(dl==0.) continue; l[k]=next;
        for(int c=0;c<3;++c) for(int64_t a=r.off[k];a<r.off[k+1];++a)
            v[r.verts[a]+c*r.nv] += (dl*r.grad[3*a+c])*mi[r.verts[a]+c*r.nv];
    }
}

// Immutable mass-Gram data for one fixed active set. Preserve the original
// support and arithmetic order when preparing it; do not approximate rho.
struct ImpulsePair {
    size_t i,j;
    double cross,si,sj,rho;
    bool valid;
};
inline ImpulsePair impulse_pair(const ImpulseRows& r,size_t i,size_t j,const double* mi,
                                bool correlated_only=true) {
        double cross=0.;
        for(int64_t a=r.off[i];a<r.off[i+1];++a) for(int64_t b=r.off[j];b<r.off[j+1];++b)
            if(r.verts[a]==r.verts[b]) for(int c=0;c<3;++c)
                cross+=(r.grad[3*a+c]*r.grad[3*b+c])*mi[r.verts[a]+c*r.nv];
        const double si=std::sqrt(r.diag[i]),sj=std::sqrt(r.diag[j]);
        double rho=(cross/si)/sj;
        if(!std::isfinite(rho) || (correlated_only ? std::abs(rho)<.9 : cross==0.) ||
           std::abs(rho)>1.+64.*std::numeric_limits<double>::epsilon()) return {i,j,cross,si,sj,rho,false};
        // The exact mass Gram matrix is PSD; resolve norm/dot roundoff at
        // its semidefinite limit. Actual rows and final KKT are unchanged.
        rho=std::max(-1.,std::min(1.,rho));
        return {i,j,cross,si,sj,rho,true};
}

// One exact two-coordinate update of the same nonnegative dual QP.
inline bool impulse_pair_update(const ImpulseRows& r,const ImpulsePair& pair,
                                double* v,const double* mi,double* l) {
        if(!pair.valid) return false;
        const auto i=pair.i,j=pair.j;
        const double cross=pair.cross,si=pair.si,sj=pair.sj,rho=pair.rho;
        const double bi=((r.dot(i,v)-r.target[i])-r.diag[i]*l[i]-cross*l[j])/si;
        const double bj=((r.dot(j,v)-r.target[j])-r.diag[j]*l[j]-cross*l[i])/sj;
        auto objective=[&](double x,double y) {return .5*((x*x+2.*rho*x*y)+y*y)+(bi*x+bj*y);};
        double x=si*l[i],y=sj*l[j],best=objective(x,y);
        auto consider=[&](double a,double b) {
            const double value=objective(a,b);
            if(a>=0. && b>=0. && std::isfinite(value) && value<best) {x=a;y=b;best=value;}
        };
        consider(0.,0.); consider(std::max(0.,-bi),0.); consider(0.,std::max(0.,-bj));
        const double determinant=(1.-rho)*(1.+rho);
        if(determinant>0.) consider((rho*bj-bi)/determinant,(rho*bi-bj)/determinant);
        const size_t rows[2]={i,j}; const double z[2]={x,y},scale[2]={si,sj};
        for(int q=0;q<2;++q) {
            const size_t k=rows[q]; const double next=z[q]/scale[q],delta=next-l[k]; l[k]=next;
            for(int c=0;c<3;++c) for(int64_t a=r.off[k];a<r.off[k+1];++a)
                v[r.verts[a]+c*r.nv]+=(delta*r.grad[3*a+c])*mi[r.verts[a]+c*r.nv];
        }

    return true;
}
inline bool impulse_pair_update(const ImpulseRows& r,size_t i,size_t j,
                                double* v,const double* mi,double* l) {
    return impulse_pair_update(r,impulse_pair(r,i,j,mi),v,mi,l);
}

// Within-colour geometric blocks retain their defined traversal order.
inline size_t impulse_pair_sweep(const ImpulseRows& r,const int64_t* ids,size_t ng,
                                const int64_t* owners,size_t base_count,
                                double* v,const double* mi,double* l) {
    size_t applied=0;
    for(size_t jj=0;jj<ng;++jj) {
        const size_t j=ids[jj];
        if(j<base_count) continue;
        for(size_t ii=0;ii<ng;++ii) {
            const size_t i=ids[ii];
            if(owners[i]!=owners[j] || (i>=base_count && ii>=jj)) continue;
            applied+=impulse_pair_update(r,i,j,v,mi,l);
        }
    }
    return applied;
}

// Rare stalled-solve fallback over this worker's rows. Sparse incidence
// enumerates only overlapping supports, never the all-row Cartesian product.
// The caller serializes physical owners and publishes each patch increment.
class ImpulsePatchIncidence {
    std::vector<std::pair<int64_t,size_t>> incident_;
public:
    explicit ImpulsePatchIncidence(const ImpulseRows& r) {
        incident_.reserve(r.off[r.n]);
        for(size_t i=0;i<r.n;++i)for(int64_t a=r.off[i];a<r.off[i+1];++a)
            incident_.emplace_back(r.verts[a],i);
        std::sort(incident_.begin(),incident_.end());
    }
    // The sorted/unique pair sequence, streamed one first-row at a time.
    // A duplicate support slot also preserves the diagonal (i,i) pair.
    template<class Emit>bool visit(const ImpulseRows& r,Emit&& emit) const {
        std::vector<unsigned char> marked(r.n,0);
        std::vector<size_t> neighbors;std::vector<int64_t> vertices;
        for(size_t i=0;i<r.n;++i){
            vertices.clear();if(r.off[i]<r.off[i+1])vertices.assign(r.verts+r.off[i],r.verts+r.off[i+1]);
            std::sort(vertices.begin(),vertices.end());vertices.erase(std::unique(vertices.begin(),vertices.end()),vertices.end());
            auto retain=[&](size_t j){if(!marked[j]){marked[j]=1;neighbors.push_back(j);}};
            for(auto vertex:vertices){
                auto first=std::lower_bound(incident_.begin(),incident_.end(),std::make_pair(vertex,i));
                auto last=std::upper_bound(first,incident_.end(),std::make_pair(vertex,std::numeric_limits<size_t>::max()));
                bool self=false;
                for(auto at=first;at!=last;++at){const auto j=at->second;
                    if(j>i)retain(j);else if(j==i){if(self)retain(i);self=true;}}
            }
            std::sort(neighbors.begin(),neighbors.end());
            for(auto j:neighbors)if(!emit(i,j))return false;
            for(auto j:neighbors)marked[j]=0;
            neighbors.clear();
        }
        return true;
    }
};
inline size_t impulse_patch_sweep(const ImpulseRows& r,double* v,const double* mi,double* l) {
    ImpulsePatchIncidence incidence(r);size_t applied=0;
    // Stagnation need not involve nearly parallel rows. Minimize every
    // nonzero shared mass coupling here; ordinary colour blocks keep 0.9.
    incidence.visit(r,[&](size_t i,size_t j){applied+=impulse_pair_update(r,impulse_pair(r,i,j,mi,false),v,mi,l);return true;});
    return applied;
}
struct ImpulseCheck {
    bool good=true;
    double primal=0., comp=0., residual=0.;
};
inline ImpulseCheck impulse_check(const ImpulseRows& r, const double* v, const double* l,
                                  const double* a, const double* b, double rtol) {
    ImpulseCheck result;
    auto& good=result.good;
    auto& primal=result.primal;
    auto& comp=result.comp;
    auto& residual=result.residual;
        for(size_t k=0;k<r.n;++k) {
            double phi=r.dot(k,v)-r.target[k], R=std::numeric_limits<double>::infinity();
            bool ok=false;
            if(std::isfinite(l[k]) && std::isfinite(phi) && std::isfinite(r.diag[k]) && r.diag[k]>0 && std::isfinite(a[k]) && std::isfinite(b[k])) {
                double step=phi/r.diag[k];
                if(std::isfinite(step)) {
                    double proj=std::max(0.,l[k]-step); R=std::abs(l[k]-proj);
                    double bound=a[k]+rtol*std::max(std::abs(l[k]),std::abs(proj));
                    double L=std::abs(l[k]), P=std::abs(phi);
                    bool complement=L==0. || P==0. || a[k]>=L || b[k]>=P;
                    if(!complement) { double aa=a[k]/L,bb=b[k]/P; complement=std::isfinite(aa)&&std::isfinite(bb)&&(aa+bb+aa*bb>=1.); }
                    ok=std::isfinite(R)&&std::isfinite(bound)&&R<=bound&&phi>=-b[k]&&complement;
                }
            }
            good=good&&ok; residual=std::max(residual,R);
            if(std::isfinite(phi)) { primal=std::max(primal,-phi); comp=std::max(comp,std::abs(l[k]*phi)); }
        }

    return result;
}

struct ImpulsePreflight {
    bool good=true;
    std::vector<double> ap, al;
};
inline ImpulsePreflight impulse_preflight(const ImpulseRows& r, const double* v,
                                          double dt, double stretch_atol,
                                          double fe_factor, double eps) {
    ImpulsePreflight result;
    auto& good=result.good;
    auto& ap=result.ap;
    auto& al=result.al;
        for(size_t k=0;k<r.n;++k) {
            if(!(r.diag[k]>0.) || !std::isfinite(r.diag[k]) || !std::isfinite(r.target[k]) || !std::isfinite(r.dot(k,v))) {
                good=false; break;
            }
            std::vector<double> terms(r.off[k+1]-r.off[k]);
            for(int64_t a=r.off[k];a<r.off[k+1];++a)
                terms[a-r.off[k]]=(std::abs(r.grad[3*a]*v[r.verts[a]])
                                  +std::abs(r.grad[3*a+1]*v[r.verts[a]+r.nv]))
                                  +std::abs(r.grad[3*a+2]*v[r.verts[a]+2*r.nv]);
            double fe=(fe_factor*eps)*nsum(terms.data(),terms.size());
            double bound=stretch_atol/std::max(dt,1e-300)+fe;
            ap.push_back(bound); al.push_back(bound/r.diag[k]);
        }

    return result;
}

// Own immutable data for exactly one active-set pass. No borrowed pointers,
// MPI state, or physical history; a changed row set/mass needs a new instance.
class PreparedImpulse {
    std::vector<int64_t> offsets_,vertices_;
    std::vector<double> gradients_,diagonal_,targets_,inverse_,al_,ap_;
    std::vector<std::vector<int64_t>> groups_;
    std::vector<std::vector<ImpulsePair>> blocks_;
    std::vector<ImpulsePair> patch_;
    std::vector<int64_t> owners_;
    std::unique_ptr<ImpulsePatchIncidence> patch_incidence_;
    // Computational storage only: overflow changes representation, never pairs.
    static constexpr size_t pair_cache_bytes=8*1024*1024;
    size_t pair_cache_used_=0,base_;
    size_t nv_;
    double rtol_;
    bool blocks_cached_=true;
    enum class PatchStorage { unbuilt,cached,streaming };
    PatchStorage patch_storage_=PatchStorage::unbuilt;
    bool cache_pair(std::vector<ImpulsePair>& cache,const ImpulsePair& pair) {
        if(cache.size()==cache.capacity()){
            const auto available=(pair_cache_bytes-pair_cache_used_)/sizeof(ImpulsePair);
            if(!available)return false;
            const auto old=cache.capacity(),growth=std::min(available,std::max(size_t(8),old));
            try{cache.reserve(old+growth);}catch(const std::bad_alloc&){return false;}
            pair_cache_used_+=(cache.capacity()-old)*sizeof(ImpulsePair);
            if(pair_cache_used_>pair_cache_bytes)return false;
        }
        cache.push_back(pair);return true;
    }
    ImpulseRows rows() const {
        return {offsets_.data(),vertices_.data(),gradients_.data(),diagonal_.data(),
                targets_.data(),diagonal_.size(),nv_};
    }
public:
    PreparedImpulse(const ImpulseRows& r,const double* mi,const int64_t* owners,
                    size_t base,std::vector<std::vector<int64_t>> groups,
                    const double* al,const double* ap,double rtol)
        : offsets_(r.off,r.off+r.n+1),vertices_(r.verts,r.verts+r.off[r.n]),
          gradients_(r.grad,r.grad+3*r.off[r.n]),diagonal_(r.diag,r.diag+r.n),
          targets_(r.target,r.target+r.n),inverse_(mi,mi+3*r.nv),
          al_(al,al+r.n),ap_(ap,ap+r.n),groups_(std::move(groups)),
          blocks_(groups_.size()),base_(base),nv_(r.nv),rtol_(rtol) {
        for(size_t g=0;g<groups_.size();++g) {
            const auto& ids=groups_[g];
            for(size_t jj=0;jj<ids.size();++jj) {
                const size_t j=ids[jj];
                if(j<base) continue;
                for(size_t ii=0;ii<ids.size();++ii) {
                    const size_t i=ids[ii];
                    if(owners[i]!=owners[j] || (i>=base && ii>=jj)) continue;
                    auto pair=impulse_pair(r,i,j,mi);
                    if(pair.valid&&!cache_pair(blocks_[g],pair)){
                        for(auto& block:blocks_)std::vector<ImpulsePair>().swap(block);
                        pair_cache_used_=0;owners_.assign(owners,owners+r.n);blocks_cached_=false;return;
                    }
                }
            }
        }
    }
    size_t size() const { return diagonal_.size(); }
    size_t dofs() const { return 3*nv_; }
    size_t groups() const { return groups_.size(); }
    void global_scales(std::vector<double>& scales) const {
        scales.resize(size());
        for(size_t k=0;k<size();++k) scales[k]=std::sqrt(diagonal_[k]);
    }
    void row_product(const double* velocity,double* output) const {
        const auto r=rows();
        for(size_t k=0;k<size();++k) output[k]=r.dot(k,velocity);
    }
    void gradient(const double* velocity,double* output) const {
        const auto r=rows();
        for(size_t k=0;k<size();++k) output[k]=r.dot(k,velocity)-targets_[k];
    }
    void transpose(const double* values,double* output) const {
        std::fill(output,output+dofs(),0.);
        // Read each support once for all components. Every nodal sum
        // still visits rows/slots in order, including repeated vertices.
        for(size_t k=0;k<size();++k) {
            const double weight=values[k];
            for(int64_t a=offsets_[k];a<offsets_[k+1];++a) {
                const auto vertex=vertices_[a];
                const auto* gradient=gradients_.data()+3*a;
                output[vertex]+=weight*gradient[0];
                output[vertex+nv_]+=weight*gradient[1];
                output[vertex+2*nv_]+=weight*gradient[2];
            }
        }
    }
    void sweep(size_t group,double* velocity,double* lam,double relaxation) const {
        const auto r=rows(); const auto& ids=groups_[group];
        impulse_sweep(r,ids.data(),ids.size(),velocity,inverse_.data(),lam,relaxation);
        if(blocks_cached_){for(const auto& pair:blocks_[group])impulse_pair_update(r,pair,velocity,inverse_.data(),lam);}
        else impulse_pair_sweep(r,ids.data(),ids.size(),owners_.data(),base_,velocity,inverse_.data(),lam);
    }
    void patch(double* velocity,double* lam) {
        const auto r=rows();
        if(patch_storage_==PatchStorage::unbuilt){
            patch_incidence_=std::make_unique<ImpulsePatchIncidence>(r);
            const bool complete=patch_incidence_->visit(r,[&](size_t i,size_t j){
                auto pair=impulse_pair(r,i,j,inverse_.data(),false);
                return !pair.valid||cache_pair(patch_,pair);
            });
            if(complete){patch_storage_=PatchStorage::cached;patch_incidence_.reset();}
            else{pair_cache_used_-=patch_.capacity()*sizeof(ImpulsePair);std::vector<ImpulsePair>().swap(patch_);patch_storage_=PatchStorage::streaming;}
        }
        if(patch_storage_==PatchStorage::cached){for(const auto& pair:patch_)impulse_pair_update(r,pair,velocity,inverse_.data(),lam);}
        else patch_incidence_->visit(r,[&](size_t i,size_t j){impulse_pair_update(r,impulse_pair(r,i,j,inverse_.data(),false),velocity,inverse_.data(),lam);return true;});
    }
    ImpulseCheck check(const double* velocity,const double* lam) const {
        return impulse_check(rows(),velocity,lam,al_.data(),ap_.data(),rtol_);
    }
};
} // namespace mk
