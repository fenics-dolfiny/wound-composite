#pragma once
// Four independent symmetric eigensystems. Ordinary pairs use AVX2; any
// exceptional lane restarts with the portable scalar algorithm. No lane's
// stopping decision depends on another lane's convergence.
#include "sym3.hpp"

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx2")
namespace sym3 {
namespace eigh_detail {
inline __m256d absolute(__m256d x) { return _mm256_andnot_pd(_mm256_set1_pd(-0.),x); }
inline void rotate(__m256d* a,int p,int q,__m256d c,__m256d s,__m256d mask,bool rows=false) {
    for(int k=0;k<3;++k) {
        const int i=rows ? 3*p+k : 3*k+p, j=rows ? 3*q+k : 3*k+q;
        const auto x=a[i],y=a[j];
        a[i]=_mm256_blendv_pd(x,_mm256_sub_pd(_mm256_mul_pd(c,x),_mm256_mul_pd(s,y)),mask);
        a[j]=_mm256_blendv_pd(y,_mm256_add_pd(_mm256_mul_pd(s,x),_mm256_mul_pd(c,y)),mask);
    }
}
} // namespace eigh_detail

inline unsigned eigh4_avx2(const double input[4][9],int sweeps,double w[4][3],double V[4][9]) noexcept {
    using namespace eigh_detail;
    __m256d a[9],v[9];
    const auto zero=_mm256_setzero_pd(),one=_mm256_set1_pd(1.),two=_mm256_set1_pd(2.);
    const auto all=_mm256_cmp_pd(zero,zero,_CMP_EQ_OQ);
    const auto limit=_mm256_set1_pd(0x1p511);
    const auto eps=_mm256_set1_pd(std::numeric_limits<double>::epsilon());
    auto live=all,exceptional=zero;
    for(int k=0;k<9;++k) {
        a[k]=_mm256_setr_pd(input[0][k],input[1][k],input[2][k],input[3][k]);
        v[k]=k%4==0 ? one : zero;
        // Keep the scaled-angle and exceptional-range arithmetic in scalar
        // jacobi_cs, including a large off-diagonal in an indefinite matrix.
        exceptional=_mm256_or_pd(exceptional,_mm256_cmp_pd(absolute(a[k]),limit,_CMP_NLE_UQ));
    }
    live=_mm256_andnot_pd(exceptional,live);
    static const int pairs[3][2]={{0,1},{0,2},{1,2}};
    for(int sw=0;sw<sweeps && _mm256_movemask_pd(live);++sw) {
        auto rotated=zero;
        for(auto& pair:pairs) {
            const int p=pair[0],q=pair[1];
            const auto app=absolute(a[3*p+p]),aqq=absolute(a[3*q+q]),apq=a[3*p+q];
            auto ordinary=_mm256_and_pd(_mm256_cmp_pd(app,_mm256_set1_pd(0x1p-511),_CMP_GE_OQ),
                                       _mm256_cmp_pd(app,_mm256_set1_pd(0x1p511),_CMP_LE_OQ));
            ordinary=_mm256_and_pd(ordinary,_mm256_and_pd(
                _mm256_cmp_pd(aqq,_mm256_set1_pd(0x1p-511),_CMP_GE_OQ),
                _mm256_cmp_pd(aqq,_mm256_set1_pd(0x1p511),_CMP_LE_OQ)));
            exceptional=_mm256_or_pd(exceptional,_mm256_andnot_pd(ordinary,live));
            live=_mm256_and_pd(live,ordinary);
            const auto threshold=_mm256_mul_pd(eps,_mm256_sqrt_pd(_mm256_mul_pd(app,aqq)));
            const auto mask=_mm256_and_pd(live,_mm256_cmp_pd(absolute(apq),threshold,_CMP_NLE_UQ));
            if(!_mm256_movemask_pd(mask)) continue;
            const auto theta=_mm256_div_pd(_mm256_sub_pd(a[3*q+q],a[3*p+p]),_mm256_mul_pd(two,apq));
            const auto magnitude=absolute(theta);
            const auto sign=_mm256_blendv_pd(_mm256_set1_pd(-1.),one,_mm256_cmp_pd(theta,zero,_CMP_GT_OQ));
            auto t=_mm256_div_pd(sign,_mm256_add_pd(magnitude,_mm256_sqrt_pd(
                _mm256_add_pd(_mm256_mul_pd(theta,theta),one))));
            t=_mm256_blendv_pd(t,_mm256_div_pd(_mm256_set1_pd(.5),theta),
                _mm256_cmp_pd(magnitude,_mm256_set1_pd(std::sqrt(std::numeric_limits<double>::max())),_CMP_GT_OQ));
            t=_mm256_blendv_pd(t,one,_mm256_cmp_pd(theta,zero,_CMP_EQ_OQ));
            const auto c=_mm256_div_pd(one,_mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(t,t),one)));
            const auto s=_mm256_mul_pd(t,c);
            rotate(a,p,q,c,s,mask);rotate(a,p,q,c,s,mask,true);rotate(v,p,q,c,s,mask);
            rotated=_mm256_or_pd(rotated,mask);
        }
        live=_mm256_and_pd(live,rotated);
    }
    double matrices[4][9];
    for(int k=0;k<9;++k) {
        double values[4];_mm256_storeu_pd(values,a[k]);
        for(int lane=0;lane<4;++lane) matrices[lane][k]=values[lane];
        _mm256_storeu_pd(values,v[k]);
        for(int lane=0;lane<4;++lane) V[lane][k]=values[lane];
    }
    const int fallback=_mm256_movemask_pd(exceptional);
    unsigned converged=0;
    for(int lane=0;lane<4;++lane) {
        const bool ok=fallback&(1<<lane) ? eigh(input[lane],sweeps,w[lane],V[lane])
                                      : finish_eigh(matrices[lane],w[lane],V[lane]);
        if(ok) converged|=1u<<lane;
    }
    return converged;
}
} // namespace sym3
#pragma GCC pop_options
#endif

namespace sym3 {
inline unsigned eigh4(const double input[4][9],int sweeps,double w[4][3],double V[4][9]) noexcept {
    // Axis-aligned states need no rotations or SIMD transition. Sorting and
    // finite checks still apply, including nonfinite diagonal entries.
    bool diagonal=true;
    for(int lane=0;lane<4;++lane) diagonal=diagonal && is_diagonal(input[lane]);
    if(diagonal) {
        unsigned converged=0;
        for(int lane=0;lane<4;++lane) {
            for(int k=0;k<9;++k) V[lane][k]=k%4==0 ? 1. : 0.;
            if(finish_eigh(input[lane],w[lane],V[lane])) converged|=1u<<lane;
        }
        return converged;
    }
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(IMPPY_EIGH_SCALAR_ONLY)
    if(__builtin_cpu_supports("avx2")) return eigh4_avx2(input,sweeps,w,V);
#endif
    unsigned converged=0;
    for(int lane=0;lane<4;++lane)
        if(eigh(input[lane],sweeps,w[lane],V[lane])) converged|=1u<<lane;
    return converged;
}
} // namespace sym3
