// Small symmetric eigensolvers and one-sided Jacobi SVD.
// The rotation schedule and coupling threshold are deterministic functions
// of each input. Tiny couplings are skipped to avoid accumulating noise
// rotations near repeated eigenvalues or singular values.
// Eigenvalues are ascending with eigenvectors in columns; singular values
// are descending. The SVD convention is F = U diag(S) V^T.
#pragma once
#include <cmath>
#include <algorithm>
#include <limits>

namespace sym3 {

inline void rot_cols(double M[9], int p, int q, double c, double s) {   // M <- M J  (columns p, q)
    for (int k = 0; k < 3; k++) {
        double mkp = M[3 * k + p], mkq = M[3 * k + q];
        M[3 * k + p] = c * mkp - s * mkq;
        M[3 * k + q] = s * mkp + c * mkq;
    }
}
inline void rot_rows(double M[9], int p, int q, double c, double s) {   // M <- J^T M  (rows p, q)
    for (int k = 0; k < 3; k++) {
        double mpk = M[3 * p + k], mqk = M[3 * q + k];
        M[3 * p + k] = c * mpk - s * mqk;
        M[3 * q + k] = s * mpk + c * mqk;
    }
}

// The Jacobi angle for the (p, q) plane of a symmetric matrix: theta = (aqq - app) / (2 apq),
// t = sign(theta) / (|theta| + sqrt(theta^2 + 1)) (t = 1 at theta = 0), c = 1 / sqrt(t^2 + 1), s = t c.
inline void jacobi_cs(double app, double aqq, double apq, double& c, double& s) {
    double theta;
    const double scale=std::max({std::abs(app),std::abs(aqq),std::abs(apq)});
    if(scale>std::numeric_limits<double>::max()/4.)
        theta=((aqq/scale)-(app/scale))/(2.0*(apq/scale));
    else theta=(aqq-app)/(2.0*apq);
    double t;
    if (theta == 0.0) t = 1.0;
    else if(std::abs(theta)>std::sqrt(std::numeric_limits<double>::max())) t=0.5/theta;
    else t = ((theta > 0.0) ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
    c = 1.0 / std::sqrt(t * t + 1.0);
    s = t * c;
}

// Shared by the scalar and batched Jacobi paths. The sweep budget does not
// imply convergence: sorting is followed by the finite off-diagonal verdict.
inline bool finish_eigh(const double A[9], double w[3], double V[9]) noexcept {
    double d[3] = {A[0], A[4], A[8]};
    int ord[3] = {0, 1, 2};
    // a stable sort of three values, ascending
    if (d[ord[1]] < d[ord[0]]) std::swap(ord[0], ord[1]);
    if (d[ord[2]] < d[ord[1]]) { std::swap(ord[1], ord[2]); if (d[ord[1]] < d[ord[0]]) std::swap(ord[0], ord[1]); }
    double Vs[9];
    for (int j = 0; j < 3; j++) { w[j] = d[ord[j]]; for (int k = 0; k < 3; k++) Vs[3 * k + j] = V[3 * k + ord[j]]; }
    for (int i = 0; i < 9; i++) V[i] = Vs[i];
    double scale=0.,off=0.;
    for(int i=0;i<9;++i) {
        if(!std::isfinite(A[i]) || !std::isfinite(V[i])) return false;
        scale=std::max(scale,std::abs(A[i]));
        if(i%4) off=std::max(off,std::abs(A[i]));
    }
    return scale==0. || off/scale<=64.*std::numeric_limits<double>::epsilon();
}

inline bool is_diagonal(const double A[9]) noexcept {
    return A[1]==0. && A[2]==0. && A[3]==0. && A[5]==0. && A[6]==0. && A[7]==0.;
}

// A symmetric (row-major, both triangles); w ascending, V columns.
inline bool eigh(const double A_in[9], int sweeps, double w[3], double V[9]) noexcept {
    double A[9];
    for (int i = 0; i < 9; i++) A[i] = A_in[i];
    for (int i = 0; i < 9; i++) V[i] = (i % 4 == 0) ? 1.0 : 0.0;
    if(is_diagonal(A)) return finish_eigh(A,w,V);
    static const int PQ[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < sweeps; sw++) {
        bool rotated = false;
        for (int r = 0; r < 3; r++) {
            int p = PQ[r][0], q = PQ[r][1];
            double apq = A[3 * p + q];
            // Rutishauser's coupling threshold, including an exact zero.
            const double app=std::abs(A[3*p+p]),aqq=std::abs(A[3*q+q]);
            const bool ordinary=app>=0x1p-511 && app<=0x1p511 && aqq>=0x1p-511 && aqq<=0x1p511;
            const double geometric=ordinary ? std::sqrt(app*aqq) : std::sqrt(app)*std::sqrt(aqq);
            if(std::abs(apq)<=std::numeric_limits<double>::epsilon()*geometric) continue;
            double c, s;
            jacobi_cs(A[3 * p + p], A[3 * q + q], apq, c, s);
            rot_cols(A, p, q, c, s);
            rot_rows(A, p, q, c, s);
            rot_cols(V, p, q, c, s);
            rotated = true;
        }
        // No arithmetic changed A or V: every later sweep would do the same.
        if (!rotated) break;
    }
    return finish_eigh(A,w,V);
}

inline double col_dot(const double M[9], int p, int q) {
    return M[p] * M[q] + M[3 + p] * M[3 + q] + M[6 + p] * M[6 + q];
}
inline void cross_col(const double M[9], int a, int b, double out[3]) {
    double ax = M[a], ay = M[3 + a], az = M[6 + a], bx = M[b], by = M[3 + b], bz = M[6 + b];
    out[0] = ay * bz - az * by; out[1] = az * bx - ax * bz; out[2] = ax * by - ay * bx;
}

// svd: one-sided Jacobi on the columns of F, at most the requested sweeps. F = U diag(S) V^T,
// S descending, U and V orthogonal; a zero singular value's U column is completed orthonormally.
inline void finish_svd(double U[9], double S[3], double V[9]) noexcept;

// A start for the one-sided Jacobi from a previous decomposition's Vt: V's columns are Vt's
// rows, made orthonormal here (Gram-Schmidt, the third the cross product) so no drift can accumulate from step to
// step. Any orthogonal start is admissible -- the sweeps converge to the SVD from it; a start close to the answer
// (the previous step's V for this point) leaves small off-diagonal products and converges in fewer sweeps. False
// when the rows are not usable (non-finite, off-norm or parallel): the caller then starts from the identity.
// svd4_avx2 evaluates the same operations in the same order on four lanes (batch = scalar, bit for bit).
inline bool warm_start(const double Vt0[9], double V0[9]) noexcept {
    double c0[3] = {Vt0[0], Vt0[1], Vt0[2]}, c1[3] = {Vt0[3], Vt0[4], Vt0[5]};
    const double n0 = std::sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]);
    const double i0 = 1.0 / n0;
    for (double& x : c0) x = x * i0;
    const double d = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2];
    for (int k = 0; k < 3; k++) c1[k] = c1[k] - d * c0[k];
    const double n1 = std::sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    const double i1 = 1.0 / n1;
    for (double& x : c1) x = x * i1;
    const double c2[3] = {c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]};
    for (int r = 0; r < 3; r++) { V0[3 * r] = c0[r]; V0[3 * r + 1] = c1[r]; V0[3 * r + 2] = c2[r]; }
    return (n0 > 0.5 && n0 < 2.0) && (n1 > 0.5 && n1 < 2.0);   // false on NaN
}

// The identity start's own convergence measure: the columns of F orthogonal to 1e-14 in every pair (cosines; undeformed
// material, a sanitized deleted lane, a stretch along the axes, a point the wave barely reached). There the identity
// start converges in its first sweep -- measured on production inputs: 1.00-1.01
// rotating sweeps below 1e-14 against 1.6-3.0 above -- and is exact on F = I; a start from a previous decomposition
// would only add its own cost, so it is not taken. svd4_avx2 decides the same way on each lane.
inline bool identity_converged(const double F[9]) noexcept {
    constexpr double tau2 = 1e-28;
    const double a0 = col_dot(F, 0, 0), a1 = col_dot(F, 1, 1), a2 = col_dot(F, 2, 2);
    const double g01 = col_dot(F, 0, 1), g02 = col_dot(F, 0, 2), g12 = col_dot(F, 1, 2);
    return g01 * g01 <= tau2 * (a0 * a1) && g02 * g02 <= tau2 * (a0 * a2) && g12 * g12 <= tau2 * (a1 * a2);
}

// A fully nonrotating sweep already proves convergence. If the finite sweep
// budget is exhausted, check column angles before finish_svd normalizes them.
// Columns below its existing relative rank floor carry no retained direction.
// The three-term dot and norm evaluations have O(eps) absolute cosine error;
// 64eps admits their rounding neighborhood, not finite unresolved directions.
// svd_scale_exponent keeps retained products in the ordinary exponent range.
inline bool exhausted_svd_converged(const double U[9]) noexcept {
    double norms[3];
    for(int j=0;j<3;++j) {
        norms[j]=std::sqrt(col_dot(U,j,j));
        if(!std::isfinite(norms[j])) return false;
    }
    const double floor=8.*std::numeric_limits<double>::epsilon()*
        std::max({norms[0],norms[1],norms[2]});
    for(int p=0;p<3;++p) for(int q=p+1;q<3;++q)
        if(norms[p]>floor && norms[q]>floor &&
           std::abs(col_dot(U,p,q))>64.*std::numeric_limits<double>::epsilon()*norms[p]*norms[q]) return false;
    return true;
}

// U = F V0 (row-major), the fixed three-term order
inline void right_multiply(const double F[9], const double V0[9], double U[9]) noexcept {
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
        double acc = F[3 * r] * V0[c];
        acc = acc + F[3 * r + 1] * V0[3 + c];
        acc = acc + F[3 * r + 2] * V0[6 + c];
        U[3 * r + c] = acc;
    }
}

// Global powers of two leave singular vectors unchanged. Keep the ordinary
// range's exact arithmetic; only recover scale when squared column norms,
// their products or the warm-start squared correlations can lose range.
// With |F| <= 2^150 these fourth-order products stay below 9*2^600.
// At |F|max >= 2^-150, directions above the existing 8*eps relative rank
// floor also keep norm products and the 1e-28 warm threshold normal.
inline int svd_scale_exponent(double largest) noexcept {
    if (!std::isfinite(largest) || largest == 0.0
            || (largest >= 0x1p-150 && largest <= 0x1p150)) return 0;
    int exponent;
    std::frexp(largest, &exponent);
    return exponent;
}

inline bool svd(const double F[9], int sweeps, double U[9], double S[3], double V[9], const double* Vt0 = nullptr) noexcept {
    double largest = 0.0;
    for (int k=0; k<9; ++k) {
        if (!std::isfinite(F[k])) { largest=std::numeric_limits<double>::quiet_NaN(); break; }
        largest=std::max(largest,std::abs(F[k]));
    }
    const int exponent=svd_scale_exponent(largest);
    double scaled[9];
    const double* input=F;
    if (exponent) {
        for (int k=0; k<9; ++k) scaled[k]=std::scalbn(F[k],-exponent);
        input=scaled;
    }
    double V0[9];
    if (Vt0 != nullptr && !identity_converged(input) && warm_start(Vt0, V0)) {
        right_multiply(input, V0, U);
        for (int i = 0; i < 9; i++) V[i] = V0[i];
    } else {
        for (int i = 0; i < 9; i++) U[i] = input[i];
        for (int i = 0; i < 9; i++) V[i] = (i % 4 == 0) ? 1.0 : 0.0;
    }
    static const int PQ[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    bool no_rotation=false;
    for (int sw = 0; sw < sweeps; sw++) {
        bool rotated = false;
        for (int r = 0; r < 3; r++) {
            int p = PQ[r][0], q = PQ[r][1];
            double a = col_dot(U, p, p), b = col_dot(U, q, q), g = col_dot(U, p, q);
            // converged pair: |u_p · u_q| <= eps |u_p| |u_q| (de Rijk / Demmel-Veselic); an exact zero included
            if (std::fabs(g) <= std::numeric_limits<double>::epsilon() * std::sqrt(a * b)) continue;
            rotated = true;
            double zeta = (b - a) / (2.0 * g);
            double t;
            if (zeta == 0.0) t = 1.0;
            else t = ((zeta > 0.0) ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
            double c = 1.0 / std::sqrt(1.0 + t * t), s = c * t;
            rot_cols(U, p, q, c, s);
            rot_cols(V, p, q, c, s);
        }
        // Only a complete no-rotation sweep proves that all subsequent
        // sweeps see the same operands and leave the state unchanged.
        if (!rotated) { no_rotation=true; break; }
    }
    bool converged=std::isfinite(largest) && (no_rotation || exhausted_svd_converged(U));
    finish_svd(U, S, V);
    // An unrepresentable true singular value remains nonfinite evidence.
    if (exponent) for (int j=0; j<3; ++j) {
        S[j]=std::scalbn(S[j],exponent);
        converged=converged && std::isfinite(S[j]);
    }
    return converged;
}

// Shared scalar finishing arithmetic for scalar and point-batched sweeps.
inline void finish_svd(double U[9], double S[3], double V[9]) noexcept {
    double sv[3];
    for (int j = 0; j < 3; j++) sv[j] = std::sqrt(col_dot(U, j, j));
    int ord[3] = {0, 1, 2};                                 // descending, stable
    if (sv[ord[1]] > sv[ord[0]]) std::swap(ord[0], ord[1]);
    if (sv[ord[2]] > sv[ord[1]]) { std::swap(ord[1], ord[2]); if (sv[ord[1]] > sv[ord[0]]) std::swap(ord[0], ord[1]); }
    double Us[9], Vs[9];
    for (int j = 0; j < 3; j++) {
        S[j] = sv[ord[j]];
        for (int k = 0; k < 3; k++) { Us[3 * k + j] = U[3 * k + ord[j]]; Vs[3 * k + j] = V[3 * k + ord[j]]; }
    }
    for (int j = 0; j < 3; j++) {
        if (S[j] > 0.0) { for (int k = 0; k < 3; k++) Us[3 * k + j] /= S[j]; }
    }
    // complete the columns of a rank-deficient U orthonormally: a filled column is one
    // with a positive singular value OR one completed just before, so the second
    // completion of a rank-1 F is orthogonal to both others (right-handed, cyclic)
    // RELATIVE rank decision : a column whose norm is at the decomposition's own noise floor
    // (8 eps of the largest singular value) carries no resolved direction.
    // Such columns are completed like exact zeros
    // (LAPACK's U is orthonormal there too, with an arbitrary direction); its singular value reads 0.
    const double s_floor = 8.0 * std::numeric_limits<double>::epsilon() * S[0];
    bool filled[3] = {S[0] > 0.0, S[1] > s_floor, S[2] > s_floor};
    for (int j = 0; j < 3; j++) {
        if (filled[j]) continue;
        int a = (j + 1) % 3, b = (j + 2) % 3;
        double cvec[3];
        if (filled[a] && filled[b]) {
            cross_col(Us, a, b, cvec);                 // e_j = e_{j+1} x e_{j+2}
        } else if (filled[a] || filled[b]) {           // one column: any unit vector orthogonal to it
            int o = filled[a] ? a : b;
            double ox = Us[o], oy = Us[3 + o], oz = Us[6 + o];
            if (std::fabs(ox) < 0.9) { cvec[0] = 0.0; cvec[1] = -oz; cvec[2] = oy; } else { cvec[0] = -oy; cvec[1] = ox; cvec[2] = 0.0; }
        } else {
            cvec[0] = (j == 0) ? 1.0 : 0.0; cvec[1] = (j == 1) ? 1.0 : 0.0; cvec[2] = (j == 2) ? 1.0 : 0.0;
        }
        double nrm = std::sqrt(cvec[0] * cvec[0] + cvec[1] * cvec[1] + cvec[2] * cvec[2]);
        for (int k = 0; k < 3; k++) Us[3 * k + j] = cvec[k] / nrm;
        S[j] = 0.0;
        filled[j] = true;
    }
    for (int i = 0; i < 9; i++) { U[i] = Us[i]; V[i] = Vs[i]; }
}
}  // namespace sym3
