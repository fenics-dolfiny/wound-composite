// Internal force on the padded tables of imppy/fem/operators.py, one
// serial pass over the cells: f[i nv + v] += sum_g w_g a_e sum_j P_ij gradN_g,a,j
// over the cells with activity a_e > 0. Other cells are never read. Every cell
// has the padded width; padded slots carry zero gradients and add exact zeros
// because a live P is finite. A cell accumulates its local force fe[3][Width]
// and scatters it once into the component-major f.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstddef>
#include "../../cpp/numerics_cpp/pyfloat.hpp"

namespace tf {

enum Status : int { OK = 0, NONFINITE_PIOLA = 1, DAMAGE_RANGE = 2, NONFINITE_FORCE = 3 };

// The shared cell loop and scatter. piola(g, P) renders the point's first Piola stress.
template<int Width, class Piola>
inline int scatter_cells(size_t ne, std::int64_t nv, const std::int64_t* elverts, const std::int64_t* offsets, const double* gradN,
                         const double* weights, const double* activity, const Piola& piola, double* f) {
    for (size_t e = 0; e < ne; ++e) {
        const double a = activity[e];
        if (!(a > 0.)) continue;
        double fe[3][Width] = {};
        for (std::int64_t g = offsets[e]; g < offsets[e+1]; ++g) {
            double P[9];
            const int status = piola(g, P);
            if (status != OK) return status;
            for (int k = 0; k < 9; ++k) if (!std::isfinite(P[k])) return NONFINITE_PIOLA;
            const double c = weights[g]*a;
            const double* G = gradN + size_t(3*Width)*size_t(g);
            for (int v = 0; v < Width; ++v)
                for (int i = 0; i < 3; ++i)
                    fe[i][v] += c*((P[3*i]*G[3*v] + P[3*i+1]*G[3*v+1]) + P[3*i+2]*G[3*v+2]);
        }
        const std::int64_t* ids = elverts + size_t(Width)*e;
        for (int i = 0; i < 3; ++i)
            for (int v = 0; v < Width; ++v) f[size_t(i)*size_t(nv) + size_t(ids[v])] += fe[i][v];
    }
    return OK;
}

// the given first Piola stress P (ngp, 3, 3).
template<int Width>
inline int piola_scatter(size_t ne, std::int64_t nv, const std::int64_t* elverts, const std::int64_t* offsets, const double* gradN,
                         const double* weights, const double* activity, const double* piola, double* f) {
    return scatter_cells<Width>(ne, nv, elverts, offsets, gradN, weights, activity,
        [piola](std::int64_t g, double* P) {
            for (int k = 0; k < 9; ++k) P[k] = piola[9*g + k];
            return int(OK);
        }, f);
}

// sigma = d s + (dbar p+ + p-) I + q I with d = 1 - D, p+ = max(p, 0) and p- = p - p+,
// summed as ((d s_ii + p~) + q) on the diagonal; P = sigma Cof as (A0 B0 + A1 B1) + A2 B2.
// The caller recomputes dbar from current damage and reference integration weights.
// Without damage d = 1 and p~ = p; without bulk pressure q is not added.
template<int Width>
inline int internal_force(size_t ne, std::int64_t nv, const std::int64_t* elverts, const std::int64_t* offsets, const double* gradN,
                          const double* weights, const double* activity, const double* cofactor,
                          const double* const* s, const double* p, const double* D, const double* dbar,
                          const double* q, double* f) {
    return scatter_cells<Width>(ne, nv, elverts, offsets, gradN, weights, activity,
        [&](std::int64_t g, double* P) {
            double sigma[9] = {s[0][g], s[3][g], s[5][g], s[3][g], s[1][g], s[4][g], s[5][g], s[4][g], s[2][g]};
            double pressure = p[g];
            if (D) {
                if (!(D[g] >= 0. && D[g] <= 1.)) return int(DAMAGE_RANGE);
                const double d = 1. - D[g];
                for (int k = 0; k < 9; ++k) sigma[k] = d*sigma[k];
                const double plus = pyfloat::npmax(pressure, 0.);
                pressure = dbar[g]*plus + (pressure - plus);
            }
            for (int i = 0; i < 3; ++i) {
                sigma[4*i] = sigma[4*i] + pressure;
                if (q) sigma[4*i] = sigma[4*i] + q[g];
            }
            const double* C = cofactor + 9*g;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    P[3*i+j] = (sigma[3*i]*C[j] + sigma[3*i+1]*C[3+j]) + sigma[3*i+2]*C[6+j];
            return int(OK);
        }, f);
}

inline int finite_force(const double* f, size_t n) {
    for (size_t k = 0; k < n; ++k) if (!std::isfinite(f[k])) return NONFINITE_FORCE;
    return OK;
}

}  // namespace tf
