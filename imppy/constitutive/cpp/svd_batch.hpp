#pragma once
// Four independent Jacobi SVDs: vectorize across points, never across a
// point's contractions. Inactive lanes retain their exact previous bits.
#include "sym3.hpp"

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx2")
namespace sym3 {
namespace batch_detail {
inline __m256d dot(const __m256d* a, int p, int q) {
    return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a[p], a[q]),
                                     _mm256_mul_pd(a[3+p], a[3+q])),
                                     _mm256_mul_pd(a[6+p], a[6+q]));
}
inline __m256d absolute(__m256d a) {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.), a);
}
inline void rotate(__m256d* a, int p, int q, __m256d c, __m256d s, __m256d mask) {
    for (int k=0; k<3; ++k) {
        const auto x=a[3*k+p], y=a[3*k+q];
        a[3*k+p]=_mm256_blendv_pd(x, _mm256_sub_pd(_mm256_mul_pd(c,x), _mm256_mul_pd(s,y)), mask);
        a[3*k+q]=_mm256_blendv_pd(y, _mm256_add_pd(_mm256_mul_pd(s,x), _mm256_mul_pd(c,y)), mask);
    }
}
} // namespace batch_detail

// Vt0 (optional, 4 x 9): a start per lane from a previous decomposition (sym3::warm_start); a lane whose rows are
// not usable, or whose F the identity start already converges (sym3::identity_converged), starts from the identity,
// as every lane does without Vt0; a block of four such lanes never forms the starts.
inline unsigned svd4_avx2(const double* F, int sweeps, double U[4][9], double S[4][3], double V[4][9],
                      const double* Vt0 = nullptr) noexcept {
    using namespace batch_detail;
    __m256d u[9], v[9];
    const auto zero=_mm256_setzero_pd(), one=_mm256_set1_pd(1.), two=_mm256_set1_pd(2.);
    const auto eps=_mm256_set1_pd(std::numeric_limits<double>::epsilon());
    auto largest=zero, finite=_mm256_cmp_pd(zero,zero,_CMP_EQ_OQ);
    const auto infinity=_mm256_set1_pd(std::numeric_limits<double>::infinity());
    for (int k=0; k<9; ++k) {
        u[k]=_mm256_setr_pd(F[k],F[9+k],F[18+k],F[27+k]);
        v[k]=k%4==0 ? one : zero;
        const auto magnitude=absolute(u[k]);
        largest=_mm256_max_pd(largest,magnitude);
        finite=_mm256_and_pd(finite,_mm256_cmp_pd(magnitude,infinity,_CMP_LT_OQ));
    }
    double maxima[4];
    _mm256_storeu_pd(maxima,largest);
    const int finite_mask=_mm256_movemask_pd(finite);
    int exponents[4];
    bool rescale=false;
    for (int lane=0; lane<4; ++lane) {
        exponents[lane]=(finite_mask&(1<<lane)) ? svd_scale_exponent(maxima[lane]) : 0;
        rescale=rescale || exponents[lane]!=0;
    }
    if (rescale) {
        // Reuse loaded lanes; ordinary/invalid lanes retain all their bits.
        for (int k=0; k<9; ++k) {
            double values[4];
            _mm256_storeu_pd(values,u[k]);
            for (int lane=0; lane<4; ++lane)
                if (exponents[lane]) values[lane]=std::scalbn(values[lane],-exponents[lane]);
            u[k]=_mm256_loadu_pd(values);
        }
    }
    // the lanes that take a start: !sym3::identity_converged(F) -- some pair of F's columns with
    // !(g*g <= 1e-28 a b), unordered included
    auto sheared=zero;
    if (Vt0 != nullptr) {
        const auto tau2=_mm256_set1_pd(1e-28);
        const auto a0=dot(u,0,0), a1=dot(u,1,1), a2=dot(u,2,2), g01=dot(u,0,1), g02=dot(u,0,2), g12=dot(u,1,2);
        sheared=_mm256_or_pd(_mm256_or_pd(
                    _mm256_cmp_pd(_mm256_mul_pd(g01,g01),_mm256_mul_pd(tau2,_mm256_mul_pd(a0,a1)),_CMP_NLE_UQ),
                    _mm256_cmp_pd(_mm256_mul_pd(g02,g02),_mm256_mul_pd(tau2,_mm256_mul_pd(a0,a2)),_CMP_NLE_UQ)),
                    _mm256_cmp_pd(_mm256_mul_pd(g12,g12),_mm256_mul_pd(tau2,_mm256_mul_pd(a1,a2)),_CMP_NLE_UQ));
    }
    if (_mm256_movemask_pd(sheared)) {
        // sym3::warm_start and sym3::right_multiply on the four lanes, the same operations in the same order
        const auto half=_mm256_set1_pd(0.5);
        __m256d f[9], c0[3], c1[3], c2[3];
        for (int k=0; k<9; ++k) f[k]=u[k];
        for (int k=0; k<3; ++k) {
            c0[k]=_mm256_setr_pd(Vt0[k],Vt0[9+k],Vt0[18+k],Vt0[27+k]);
            c1[k]=_mm256_setr_pd(Vt0[3+k],Vt0[12+k],Vt0[21+k],Vt0[30+k]);
        }
        const auto n0=_mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(c0[0],c0[0]),_mm256_mul_pd(c0[1],c0[1])),
                                                   _mm256_mul_pd(c0[2],c0[2])));
        const auto i0=_mm256_div_pd(one,n0);
        for (int k=0; k<3; ++k) c0[k]=_mm256_mul_pd(c0[k],i0);
        const auto d=_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(c0[0],c1[0]),_mm256_mul_pd(c0[1],c1[1])),
                                   _mm256_mul_pd(c0[2],c1[2]));
        for (int k=0; k<3; ++k) c1[k]=_mm256_sub_pd(c1[k],_mm256_mul_pd(d,c0[k]));
        const auto n1=_mm256_sqrt_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(c1[0],c1[0]),_mm256_mul_pd(c1[1],c1[1])),
                                                   _mm256_mul_pd(c1[2],c1[2])));
        const auto i1=_mm256_div_pd(one,n1);
        for (int k=0; k<3; ++k) c1[k]=_mm256_mul_pd(c1[k],i1);
        c2[0]=_mm256_sub_pd(_mm256_mul_pd(c0[1],c1[2]),_mm256_mul_pd(c0[2],c1[1]));
        c2[1]=_mm256_sub_pd(_mm256_mul_pd(c0[2],c1[0]),_mm256_mul_pd(c0[0],c1[2]));
        c2[2]=_mm256_sub_pd(_mm256_mul_pd(c0[0],c1[1]),_mm256_mul_pd(c0[1],c1[0]));
        // (n0 > 1/2 && n0 < 2) && (n1 > 1/2 && n1 < 2), ordered: false on NaN; and not identity-converged
        const auto ok=_mm256_and_pd(sheared,
                      _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(n0,half,_CMP_GT_OQ),_mm256_cmp_pd(n0,two,_CMP_LT_OQ)),
                                    _mm256_and_pd(_mm256_cmp_pd(n1,half,_CMP_GT_OQ),_mm256_cmp_pd(n1,two,_CMP_LT_OQ))));
        const __m256d* col[3]={c0,c1,c2};                    // V0[3r+c] = col[c][r]
        for (int r=0; r<3; ++r) for (int c=0; c<3; ++c) {
            auto acc=_mm256_mul_pd(f[3*r],col[c][0]);
            acc=_mm256_add_pd(acc,_mm256_mul_pd(f[3*r+1],col[c][1]));
            acc=_mm256_add_pd(acc,_mm256_mul_pd(f[3*r+2],col[c][2]));
            u[3*r+c]=_mm256_blendv_pd(f[3*r+c],acc,ok);
            v[3*r+c]=_mm256_blendv_pd((3*r+c)%4==0 ? one : zero,col[c][r],ok);
        }
    }
    auto live=_mm256_cmp_pd(zero,zero,_CMP_EQ_OQ);
    static const int pairs[3][2]={{0,1},{0,2},{1,2}};
    for (int sweep=0; sweep<sweeps; ++sweep) {
        auto rotated=zero;
        for (const auto& pair:pairs) {
            const int p=pair[0], q=pair[1];
            const auto a=dot(u,p,p), b=dot(u,q,q), g=dot(u,p,q);
            const auto threshold=_mm256_mul_pd(eps,_mm256_sqrt_pd(_mm256_mul_pd(a,b)));
            // !(abs(g) <= threshold), including the scalar unordered case.
            const auto mask=_mm256_and_pd(live,_mm256_cmp_pd(absolute(g),threshold,_CMP_NLE_UQ));
            if (!_mm256_movemask_pd(mask)) continue;
            rotated=_mm256_or_pd(rotated,mask);
            // Safe dummy operands for completed/nonrotating lanes.
            const auto numerator=_mm256_blendv_pd(zero,_mm256_sub_pd(b,a),mask);
            const auto denominator=_mm256_blendv_pd(one,_mm256_mul_pd(two,g),mask);
            const auto zeta=_mm256_div_pd(numerator,denominator);
            const auto sign=_mm256_blendv_pd(_mm256_set1_pd(-1.),one,_mm256_cmp_pd(zeta,zero,_CMP_GT_OQ));
            auto t=_mm256_div_pd(sign,_mm256_add_pd(absolute(zeta),
                         _mm256_sqrt_pd(_mm256_add_pd(one,_mm256_mul_pd(zeta,zeta)))));
            t=_mm256_blendv_pd(t,one,_mm256_cmp_pd(zeta,zero,_CMP_EQ_OQ));
            const auto c=_mm256_div_pd(one,_mm256_sqrt_pd(_mm256_add_pd(one,_mm256_mul_pd(t,t))));
            const auto s=_mm256_mul_pd(c,t);
            rotate(u,p,q,c,s,mask);
            rotate(v,p,q,c,s,mask);
        }
        live=_mm256_and_pd(live,rotated);
        if (!_mm256_movemask_pd(live)) break;
    }
    for (int k=0; k<9; ++k) {
        double tmp[4];
        _mm256_storeu_pd(tmp,u[k]);
        for (int lane=0; lane<4; ++lane) U[lane][k]=tmp[lane];
        _mm256_storeu_pd(tmp,v[k]);
        for (int lane=0; lane<4; ++lane) V[lane][k]=tmp[lane];
    }
    const int exhausted=_mm256_movemask_pd(live);
    unsigned converged_mask=0;
    for (int lane=0; lane<4; ++lane) {
        bool converged=(finite_mask&(1<<lane)) &&
            (!(exhausted&(1<<lane)) || exhausted_svd_converged(U[lane]));
        finish_svd(U[lane],S[lane],V[lane]);
        if (exponents[lane]) for (int j=0; j<3; ++j) {
            S[lane][j]=std::scalbn(S[lane][j],exponents[lane]);
            converged=converged && std::isfinite(S[lane][j]);
        }
        if(converged) converged_mask|=1u<<lane;
    }
    return converged_mask;
}
} // namespace sym3
#pragma GCC pop_options
#endif

namespace sym3 {
inline bool batch_available() noexcept {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    // Dispatch itself is compiled for the baseline ISA, not AVX2.
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

inline unsigned svd4(const double* F, int sweeps, double U[4][9], double S[4][3], double V[4][9],
                 const double* Vt0 = nullptr) noexcept {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    if (batch_available()) {
        return svd4_avx2(F,sweeps,U,S,V,Vt0);
    }
#endif
    unsigned converged_mask=0;
    for (int lane=0; lane<4; ++lane)
        if(svd(F+9*lane,sweeps,U[lane],S[lane],V[lane],Vt0 ? Vt0+9*lane : nullptr))
            converged_mask|=1u<<lane;
    return converged_mask;
}
} // namespace sym3
