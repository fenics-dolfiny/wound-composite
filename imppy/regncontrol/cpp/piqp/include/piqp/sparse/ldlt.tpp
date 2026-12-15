// This file is part of PIQP.
//
// Copyright (c) 2024 EPFL
// Copyright (c) 2005-2022 by Timothy A. Davis.
//
// This source code is licensed under the BSD 2-Clause License found in the
// LICENSE file in the root directory of this source tree.

#ifndef PIQP_SPARSE_LDLT_TPP
#define PIQP_SPARSE_LDLT_TPP

#include "piqp/sparse/ldlt.hpp"
#include "piqp/utils/tracy.hpp"

namespace piqp
{

namespace sparse
{

template<typename T, typename I>
void LDLt<T, I>::factorize_symbolic_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_symbolic in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_symbolic_upper_triangular");

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(A.rows() == A.cols() && "A has to be quadratic!");

    const isize n = A.rows();
    const Eigen::Map<const Vec<I>> Ap(A.outerIndexPtr(), A.outerSize() + 1);
    const Eigen::Map<const Vec<I>> Ai(A.innerIndexPtr(), A.nonZeros());

    row_reach.reset();

    etree.resize(n);
    L_cols.resize(n + 1);
    L_nnz.resize(n);

    D.resize(n);
    D_inv.resize(n);

    work.flag.resize(n);
    work.pattern.resize(n);
    work.y.resize(n);

    for (isize k = 0; k < n; k++)
    {
        /* L(k,:) pattern: all nodes reachable in etree from nz in A(0:k-1,k) */
        etree[k] = -1;                   /* parent of k is not yet known */
        work.flag[k] = I(k);              /* mark node k as visited */
        L_nnz[k] = 0;                    /* count of nonzeros in column k of L */
        isize p2 = Ap[k + 1];
        for (isize p = Ap[k]; p < p2; p++)
        {
            /* A (i,k) is nonzero (original or permuted A) */
            isize i = Ai[p];
            /* follow path from i to root of etree, stop at flagged node */
            for (; work.flag[i] != k; i = etree[i])
            {
                /* find parent of i if not yet determined */
                if (etree[i] == -1) etree[i] = I(k);
                L_nnz[i]++;         /* L (k,i) is nonzero */
                work.flag[i] = I(k); /* mark i as visited */
            }
        }
    }
    /* construct Lp index array from Lnz column counts */
    L_cols[0] = 0;
    for (isize k = 0; k < n; k++)
    {
        L_cols[k + 1] = L_cols[k] + L_nnz[k];
    }

    L_ind.resize(L_cols[n]);
    L_vals.resize(L_cols[n]);
}

template<typename T, typename I>
isize LDLt<T, I>::factorize_numeric_upper_triangular(const SparseMat<T, I>& A)
{
    // reimplementation of LDL_numeric in
    // https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/stable/LDL/Source/ldl.c
    // see LDL_License.txt for license
    // we assume A has only the upper triangular part stored which simplifies the code from the original
    // additionally we assume that there are no duplicate entries present

    PIQP_TRACY_ZoneScopedN("piqp::LDLt::factorize_numeric_upper_triangular");

    const isize n = A.rows();
    const Eigen::Map<const Vec<I>> Ap(A.outerIndexPtr(), A.outerSize() + 1);
    const Eigen::Map<const Vec<I>> Ai(A.innerIndexPtr(), A.nonZeros());
    const Eigen::Map<const Vec<T>> Ax(A.valuePtr(), A.nonZeros());

    static_assert(!SparseMat<T, I>::IsRowMajor, "A has to be column major!");
    eigen_assert(n == L_cols.rows() - 1 && "symbolic factorization does not match!");

    // Allocate optional recording buffers before any numeric work. Failure
    // releases every partial allocation and leaves the original path intact.
    const bool reuse_reach = row_reach.rows.size() == static_cast<std::size_t>(n + 1);
    std::vector<I> pending_rows, pending_indices;
    bool record_reach = false;
    if (!reuse_reach && !row_reach.attempted) {
        row_reach.attempted = true;
        try {
            pending_rows.resize(static_cast<std::size_t>(n + 1));
            pending_indices.resize(static_cast<std::size_t>(L_ind.size()));
            record_reach = true;
        } catch (const std::bad_alloc&) {
            std::vector<I>().swap(pending_rows);
            std::vector<I>().swap(pending_indices);
        } catch (const std::length_error&) {
            std::vector<I>().swap(pending_rows);
            std::vector<I>().swap(pending_indices);
        }
    }
    std::size_t recorded = 0;

    for (isize k = 0 ; k < n; k++)
    {
        /* compute nonzero Pattern of kth row of L, in topological order */
        work.y[k] = 0.0;                   /* Y(0:k) is now all zero */
        isize top = n;                     /* stack for pattern is empty */
        L_nnz[k] = 0;                      /* count of nonzeros in column k of L */
        isize p2 = Ap[k + 1];
        const I* row_pattern;
        isize pattern_size;
        if (reuse_reach) {
            // Original floating scatter order is unchanged.
            for (isize p = Ap[k]; p < p2; p++) work.y[Ai[p]] = Ax[p];
            const auto begin = static_cast<std::size_t>(row_reach.rows[k]);
            pattern_size = static_cast<isize>(row_reach.rows[k + 1] - row_reach.rows[k]);
            row_pattern = row_reach.indices.data();
            if (pattern_size) row_pattern += begin;
        } else {
            work.flag[k] = I(k);                /* mark node k as visited */
            for (isize p = Ap[k]; p < p2; p++)
            {
                isize i = Ai[p]; /* get A(i,k) */
                work.y[i] = Ax[p];  /* scatter A(i,k) into Y */
                isize len;
                for (len = 0; work.flag[i] != k; i = etree[i])
                {
                    work.pattern[len++] = I(i); /* L(k,i) is nonzero */
                    work.flag[i] = I(k);         /* mark i as visited */
                }
                while (len > 0) work.pattern[--top] = work.pattern[--len];
            }
            row_pattern = work.pattern.data() + top;
            pattern_size = n - top;
            if (record_reach) {
                const auto count = static_cast<std::size_t>(pattern_size);
                if (count > pending_indices.size() - recorded) {
                    record_reach = false;
                    std::vector<I>().swap(pending_rows);
                    std::vector<I>().swap(pending_indices);
                } else {
                    pending_rows[k] = static_cast<I>(recorded);
                    for (std::size_t j = 0; j < count; ++j) pending_indices[recorded++] = row_pattern[j];
                }
            }
        }
        /* compute numerical values kth row of L (a sparse triangular solve) */
        D[k] = work.y[k]; /* get D(k,k) and clear Y(k) */
        work.y[k] = 0.0;
        for (isize pattern_at = 0; pattern_at < pattern_size; ++pattern_at)
        {
            isize i = row_pattern[pattern_at]; /* same literal topological order */
            T yi = work.y[i];            /* get and clear Y(i) */
            work.y[i] = 0.0;
            p2 = L_cols[i] + L_nnz[i];
            isize p;
            const isize first = L_cols[i], count = p2 - first;
            // Strictly increasing row indices make this endpoint test exact.
            // A contiguous prefix permits vector updates without an index load
            // per coefficient; scattered prefixes retain the original loop.
            if (count >= 8 && L_ind[p2-1] - L_ind[first] == count-1) {
                T* destination = work.y.data() + L_ind[first];
                const T* source = L_vals.data() + first;
                for (isize j = 0; j < count; ++j) {
                    T tmp = source[j] * yi;
                    destination[j] -= tmp;
                }
                p = p2;
            } else {
                for (p = first; p < p2; ++p) {
                    T tmp = L_vals[p] * yi;
                    work.y[L_ind[p]] -= tmp;
                }
            }
            T l_ki = yi / D[i]; /* the nonzero entry L(k,i) */
            // force compiler to not use fma instruction
            T tmp = l_ki * yi;
            D[k] -= tmp;
            if (!reuse_reach) L_ind[p] = I(k); /* structural slots from first complete factor */
            L_vals[p] = l_ki;
            L_nnz[i]++;         /* increment count of nonzeros in col i */
        }
        if (D[k] == 0.0) return k;     /* failure, D(k,k) is zero */
    }

    D_inv.array() = D.array().inverse();

    // No partial or zero-pivot factor publishes a schedule. Vector swaps do
    // not allocate; original numeric result is already complete at this point.
    if (record_reach && recorded == static_cast<std::size_t>(L_ind.size())) {
        pending_rows[n] = static_cast<I>(recorded);
        row_reach.rows.swap(pending_rows);
        row_reach.indices.swap(pending_indices);
    }

    return n; /* success, diagonal of D is all nonzero */
}

template<typename T, typename I>
void LDLt<T, I>::lsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::lsolve");

    isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    for (isize j = 0; j < n; j++)
    {
        isize p2 = L_cols[j + 1];
        for (isize p = L_cols[j]; p < p2; p++)
        {
            x[L_ind[p]] -= L_vals[p] * x[j];
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::dsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::dsolve");

    PIQP_MAYBE_UNUSED isize n = x.rows();
    eigen_assert(n == D_inv.rows() && "vector dimension missmatch!");
    x.array() *= D_inv.array();
}

template<typename T, typename I>
void LDLt<T, I>::ltsolve(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::ltsolve");

    isize n = x.rows();
    eigen_assert(n == L_cols.rows() - 1 && "vector dimension missmatch!");
    for (isize j = n - 1; j >= 0; j--)
    {
        isize p2 = L_cols[j + 1];
        for (isize p = L_cols[j]; p < p2; p++)
        {
            x[j] -= L_vals[p] * x[L_ind[p]];
        }
    }
}

template<typename T, typename I>
void LDLt<T, I>::solve_inplace(Vec<T>& x)
{
    PIQP_TRACY_ZoneScopedN("piqp::LDLt::solve_inplace");
    lsolve(x);
    dsolve(x);
    ltsolve(x);
}

} // namespace sparse

} // namespace piqp

#endif //PIQP_SPARSE_LDLT_TPP
