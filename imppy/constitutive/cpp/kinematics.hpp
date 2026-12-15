// Gauss-point kinematics: fixed-order mirrors of imppy/fem/kinematics.py.
// Every 3x3 is row-major double[9]; the polar batch vectorizes across points.
// The contraction orders are the module's: the vertex loop of the gradients in
// vertex order with the first term unadded, the three-term matrix products as
// (A0 B0 + A1 B1) + A2 B2, the nine-term Frobenius sums row-major and
// sequential, the trace as (a00 + a11) + a22, the identity added or subtracted
// on all nine entries (so the signs of zeros agree). -ffp-contract=off keeps
// every product and sum a separate rounding, as numpy's ufuncs round them.
#pragma once
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "mult.hpp"
#include "sym3.hpp"
#include "svd_batch.hpp"
#include "../../cpp/numerics_cpp/array_math.hpp"
#include "../../cpp/numerics_cpp/stress_norm.hpp"

namespace kin {

static const double I3[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

// C = A B
inline void mm(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = (A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j]) + A[3 * i + 2] * B[6 + j];
}

// C = A B^T
inline void mmT(const double* A, const double* B, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[3 * i + j] = (A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1]) + A[3 * i + 2] * B[3 * j + 2];
}

// GN rotation increment, mirroring the original contiguous NumPy einsum.
// Its length-three contraction pairs terms 0 and 2 before adding term 1,
// unlike mmT's fixed (0+1)+2 order. The loader checks a product-error
// envelope, not this association order or universal NumPy bit agreement.
inline void rotation_increment(const double* a, const double* b, double* out) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const auto x = a + 3*i, y = b + 3*j;
            // einsum's positive-zero accumulator also fixes an all-negative
            // zero result (including underflow); retain that IEEE detail.
            out[3*i + j] = ((x[0]*y[0] + x[2]*y[2]) + x[1]*y[1]) + 0.0;
        }
}

inline double frob2(const double* A) {
    double s = A[0] * A[0];
    for (int k = 1; k < 9; k++) s = s + A[k] * A[k];
    return s;
}


inline double trace3(const double* A) { return (A[0] + A[4]) + A[8]; }

inline void sym(const double* S, double* out) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) out[3 * i + j] = 0.5 * (S[3 * i + j] + S[3 * j + i]);
}

// G = sum over the element's vertices of a_v (x) gradN_v: a is component-major over nv vertices,
// ev the element's maxn vertex numbers (zero-padded, with zero gradients at the padding), gN the
// point's maxn x 3 gradients.
inline void gradient(const double* a, std::int64_t nv, const std::int64_t* ev, int maxn, const double* gN, double* G) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double g = a[i * nv + ev[0]] * gN[j];
            for (int v = 1; v < maxn; v++) g = g + a[i * nv + ev[v]] * gN[3 * v + j];
            G[3 * i + j] = g;
        }
}

// Dispatch outside the point loop so both stencil length and table strides
// are compile-time constants for the usual eight-slot reference cache.
// Keep all padded terms: dropping zero gradients can change IEEE results.
template<int Width, class Evaluate>
inline void gradient_points_width(size_t n, int maxn, const std::int64_t* elverts,
                                  const std::int64_t* gp2el, const double* gradN,
                                  int threads, std::int64_t parallel_min, const Evaluate& evaluate) {
    #pragma omp parallel for schedule(static) num_threads(threads) if (std::int64_t(n) >= parallel_min)
    for (size_t g = 0; g < n; ++g) {
        const int width = Width ? Width : maxn;
        evaluate(g, elverts + gp2el[g]*width, width, gradN + size_t(3*width)*g);
    }
}

template<class Evaluate>
inline void gradient_points(size_t n, int maxn, const std::int64_t* elverts,
                            const std::int64_t* gp2el, const double* gradN,
                            int threads, std::int64_t parallel_min, const Evaluate& evaluate) {
    if (maxn == 8)
        gradient_points_width<8>(n, maxn, elverts, gp2el, gradN, threads, parallel_min, evaluate);
    else
        gradient_points_width<0>(n, maxn, elverts, gp2el, gradN, threads, parallel_min, evaluate);
}

// The cofactor matrix in the closed form of imppy/fem/kinematics.py:cofactor3.
inline void cofactor(const double* M, double* C) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const int r0 = (i == 0) ? 1 : 0, r1 = (i == 2) ? 1 : 2;
            const int c0 = (j == 0) ? 1 : 0, c1 = (j == 2) ? 1 : 2;
            const double v = M[3 * r0 + c0] * M[3 * r1 + c1] - M[3 * r0 + c1] * M[3 * r1 + c0];
            C[3 * i + j] = ((i + j) & 1) ? -v : v;
        }
}

// F = I + grad u, J = det F (closed form), Finv = (sign(J) Cof(F) / max(|J|, j_inv_min))^T
inline void deformation(const double* Gu, double j_inv_min, double* F, double& J, double* Finv) {
    for (int k = 0; k < 9; k++) F[k] = Gu[k] + I3[k];
    J = mult::det3_closed_m(F);
    const double Jreg = pyfloat::npmax(std::fabs(J), j_inv_min);
    const double sgn = (J >= 0.0) ? 1.0 : -1.0;
    double C[9];
    cofactor(F, C);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Finv[3 * j + i] = sgn * C[3 * i + j] / Jreg;
}

// L = grad v F^-1, D = sym L, trD, D_dev = D - (trD / 3) I
inline void spatial_rates(const double* Gv, const double* Finv, double* L, double* D, double& trD, double* Ddev) {
    mm(Gv, Finv, L);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) D[3 * i + j] = 0.5 * (L[3 * i + j] + L[3 * j + i]);
    trD = trace3(D);
    const double c = trD / 3.0;
    for (int k = 0; k < 9; k++) Ddev[k] = D[k] - c * I3[k];
}

// Green-Naghdi: sym(dR S dR^T + dt 2 mu D_dev)
inline void trial_gn(const double* dR, const double* S_old, const double* Ddev, double mu, double dt, double* out) {
    double T[9], U[9], S[9];
    mm(dR, S_old, T);
    mmT(T, dR, U);
    const double c = dt * (2.0 * mu);
    for (int k = 0; k < 9; k++) S[k] = U[k] + c * Ddev[k];
    sym(S, out);
}

// R = exp(dt W) by Rodrigues, the Python reference's arithmetic verbatim (imppy/fem/kinematics.spin_increment):
// K = dt W, phi = |axial K|, R = (I + a K) + b K^2, series below 1e-4
inline void spin_increment(const double* W, double dt, double* R) {
    double K[9], KK[9];
    for (int k = 0; k < 9; k++) K[k] = dt * W[k];
    const double w0 = K[7], w1 = K[2], w2 = K[3];
    const double phi2 = w0 * w0 + w1 * w1 + w2 * w2;
    const double phi = std::sqrt(phi2);
    double a, b;
    if (phi < 1e-4) {
        a = 1.0 - phi2 / 6.0;
        b = 0.5 - phi2 / 24.0;
    } else {
        a = std::sin(phi) / phi;
        b = (1.0 - std::cos(phi)) / (phi * phi);
    }
    mm(K, K, KK);
    for (int k = 0; k < 9; k++) R[k] = (I3[k] + a * K[k]) + b * KK[k];
}

// Jaumann, exact in the spin: trial_gn with R = exp(dt W), W = skew L
inline void trial_jaumann(const double* L, const double* S_old, const double* Ddev, double mu, double dt,
                          double* out) {
    double W[9], R[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) W[3 * i + j] = 0.5 * (L[3 * i + j] - L[3 * j + i]);
    spin_increment(W, dt, R);
    trial_gn(R, S_old, Ddev, mu, dt, out);
}

inline void deviatoric(const double* S, double* out) {
    const double c = trace3(S) / 3.0;
    for (int k = 0; k < 9; k++) out[k] = S[k] - c * I3[k];
}

inline double von_mises(const double* S) {
    return numerics::von_mises_from_square(S,1.5*frob2(S));
}

// Fused storage only: the original lane operations and their rounding order
// remain the oracle. No tensor-sized gradient/intermediate leaves this lane.
inline void gradient_deformation(const double* a, std::int64_t nv, const std::int64_t* ev, int maxn,
                                 const double* grad, double floor, double* F, double* inverse) {
    double G[9], J;
    gradient(a, nv, ev, maxn, grad, G);
    deformation(G, floor, F, J, inverse);
}

inline void gradient_rates(const double* a, std::int64_t nv, const std::int64_t* ev, int maxn,
                           const double* grad, const double* inverse, double* Lout,
                           double& trD, double* Ddev) {
    double G[9], L[9], D[9];
    gradient(a, nv, ev, maxn, grad, G);
    spatial_rates(G, inverse, L, D, trD, Ddev);
    if (Lout) for (int k = 0; k < 9; ++k) Lout[k] = L[k];
}

inline void prepared_point(const double* Gu, const double* Gv, double floor,
                           double* F, double* inverse, double* Lout, double& trace,
                           double* dev, double* C, double& J, double* force_diagonal) {
    for (int k=0; k<9; ++k) F[k]=Gu[k]+I3[k];
    J=mult::det3_closed_m(F);
    cofactor(F,C);
    const double regular=pyfloat::npmax(std::fabs(J),floor), sign=J>=0. ? 1. : -1.;
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
        inverse[3*j+i]=sign*C[3*i+j]/regular;
    double L[9], D[9];
    spatial_rates(Gv,inverse,L,D,trace,dev);
    if (Lout) for (int k=0; k<9; ++k) Lout[k]=L[k];
    if (force_diagonal) {
        // Bulk-force regularization differs at zero/NaN determinant.
        const double absj=J>0. ? J : -J;
        const double reciprocal=1./(absj-floor>0. ? absj : floor), force_sign=J>0. ? 1. : -1.;
        for (int i=0; i<3; ++i) {
            const double a=reciprocal*(force_sign*C[3*i]), b=reciprocal*(force_sign*C[3*i+1]);
            const double c=reciprocal*(force_sign*C[3*i+2]);
            const double diagonal=(Gv[3*i]*a+Gv[3*i+1]*b)+Gv[3*i+2]*c;
            // Lockstep with fem/kinematics.py: retain add-then-scale overflow.
            force_diagonal[i]=.5*(diagonal+diagonal);
        }
    }
}

template<int Width>
inline void prepared_elements(size_t ne, size_t n, int maxn, const double* u, const double* v,
                              std::int64_t nv, const std::int64_t* vertices, const std::int64_t* offsets, const double* gradients,
                              double floor, int threads, std::int64_t parallel_min, double* F, double* inverse,
                              double* L, double* trace, double* dev, double* C, double* J, double* diagonal) {
    #pragma omp parallel for schedule(static) num_threads(threads) if (std::int64_t(n)>=parallel_min)
    for (size_t e=0; e<ne; ++e) {
        const int width=Width ? Width : maxn;
        const std::int64_t* ids=vertices+e*width;
        double ue[3][Width ? Width : 1], ve[3][Width ? Width : 1];
        if constexpr (Width) {
            for (int i=0; i<3; ++i) for (int a=0; a<Width; ++a) {
                ue[i][a]=u[i*nv+ids[a]]; ve[i][a]=v[i*nv+ids[a]];
            }
        }
        for (std::int64_t q=offsets[e]; q<offsets[e+1]; ++q) {
            const double* g=gradients+size_t(3*width)*q;
            double Gu[9], Gv[9];
            if constexpr (Width) {
                for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) {
                    double a=ue[i][0]*g[j], b=ve[i][0]*g[j];
                    for (int k=1; k<Width; ++k) {
                        a=a+ue[i][k]*g[3*k+j]; b=b+ve[i][k]*g[3*k+j];
                    }
                    Gu[3*i+j]=a; Gv[3*i+j]=b;
                }
            } else {
                gradient(u,nv,ids,width,g,Gu); gradient(v,nv,ids,width,g,Gv);
            }
            prepared_point(Gu,Gv,floor,F+9*q,inverse+9*q,L ? L+9*q : nullptr,trace[q],
                           dev+9*q,C+9*q,J[q],diagonal ? diagonal+3*q : nullptr);
        }
    }
}

inline void trial_stress(size_t g, size_t n, const double* const* components,
                         const double* Ddev, double mu, double dt, double activity,
                         int rate, const double* rotation, const double* L,
                         double* out, double& equivalent) {
    const double old[9] = {components[0][g], components[3][g], components[5][g],
                           components[3][g], components[1][g], components[4][g],
                           components[5][g], components[4][g], components[2][g]};
    double trial[9], dev[9];
    if (rate == 0) trial_gn(rotation ? rotation : I3, old, Ddev, mu, dt, trial);
    else if (rate == 1) trial_jaumann(L, old, Ddev, mu, dt, trial);
    else throw std::invalid_argument("unknown objective stress rate");
    deviatoric(trial, dev);
    const double exists = activity > 0.0 ? 1.0 : 0.0;
    equivalent = von_mises(dev) * exists;
    const int slots[6] = {0, 4, 8, 1, 5, 2};
    for (int k = 0; k < 6; ++k) out[size_t(k)*n + g] = dev[slots[k]] * exists;
}

inline double det3_lu(const double* A) {
    double M[3][3];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) M[r][c] = A[3 * r + c];
    return numerics::det3_numpy(M);
}

// Proper polar rotation; retain the raw SVD factors before handedness correction.  Both
// determinants are the closed form (mult::det3_closed_m, the expansion of multiplicative.determinant3): det R only
// decides a sign (the closed form where |det R| >= 1/2, the LU otherwise: the sign decision on each lane), and J = det F uses the same
// closed form as the kinematics' J (deformation/inverse).
inline void finish_polar3(const double* F,double* U,const double* V,double* R,double& J,double* Uo,double* Vto) {
    for (int k = 0; k < 9; k++) Uo[k] = U[k];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Vto[3 * r + c] = V[3 * c + r];
    double Rm[9];
    auto form = [&]() { for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
        double acc = U[3 * r + 0] * V[3 * c + 0]; acc = acc + U[3 * r + 1] * V[3 * c + 1]; acc = acc + U[3 * r + 2] * V[3 * c + 2];
        Rm[3 * r + c] = acc; } };
    form();
    // |det R| is 1 on a converged decomposition, where the closed form's sign is the LU's; an unconverged or
    // degenerate lane (|det R| far from 1, e.g. a rank-deficient F at one sweep) takes the LU, which uses the same decision predicate
    const double dR = mult::det3_closed_m(Rm);
    const bool flip = (std::fabs(dR) >= 0.5) ? (dR < 0.0) : (det3_lu(Rm) < 0.0);
    if (flip) { for (int r = 0; r < 3; r++) U[3 * r + 2] = -U[3 * r + 2]; form(); }
    for (int k = 0; k < 9; k++) R[k] = Rm[k];
    J = mult::det3_closed_m(F);
}

// Vt0 (optional): the previous decomposition's Vt per point, a start for the Jacobi sweeps (sym3::warm_start)
inline bool polar3(const double* F,int sweeps,double* R,double* S,double& J,double* Uo,double* Vto,const double* Vt0=nullptr) {
    double U[9], V[9];
    if(!sym3::svd(F,sweeps,U,S,V,Vt0)) return false;
    finish_polar3(F,U,V,R,J,Uo,Vto);
    return true;
}

inline unsigned polar_block(const double* F,size_t n,int sweeps,double* R,double* S,double* J,double* Uo,double* Vto,
                        const double* Vt0=nullptr) {
    if (n==4 && sym3::batch_available()) {
        double U[4][9], values[4][3], V[4][9];
        const auto converged=sym3::svd4(F,sweeps,U,values,V,Vt0);
        unsigned failed=0;
        for (int lane=0; lane<4; ++lane) {
            if(!(converged&(1u<<lane))) { ++failed; continue; }
            for (int k=0; k<3; ++k) S[3*lane+k]=values[lane][k];
            finish_polar3(F+9*lane,U[lane],V[lane],R+9*lane,J[lane],Uo+9*lane,Vto+9*lane);
        }
        return failed;
    } else {
        unsigned failed=0;
        for (size_t lane=0; lane<n; ++lane)
            if(!polar3(F+9*lane,sweeps,R+9*lane,S+3*lane,J[lane],Uo+9*lane,Vto+9*lane,Vt0 ? Vt0+9*lane : nullptr)) ++failed;
        return failed;
    }
}
// Objective material increments, kept dimensionless until the stress update.
// Stack-local groups reuse the checked four-point SVD without publishing its
// unused factors. Endpoint inverses here are true inverses, not the regularized
// inverse used by instantaneous force/viscosity rates.
inline unsigned material_increment_block(const double* current, const double* previous,
        const bool* enabled, size_t n, const double* total_rotation, bool gn,
        double* dev, double* rotation, double* j0, double* j1) {
    if (n==0) return 0;
    if (n>4) return 2;
    constexpr double eye[9]={1.,0.,0.,0.,1.,0.,0.,0.,1.};
    double old[36], next[36], relative[36];
    for (size_t q=0;q<n;++q) {
        for (int k=0;k<9;++k) {
            old[9*q+k]=enabled[q] && previous ? previous[9*q+k] : eye[k];
            next[9*q+k]=enabled[q] ? current[9*q+k] : eye[k];
            if (!std::isfinite(old[9*q+k]) || !std::isfinite(next[9*q+k])) return 1;
        }
        j0[q]=mult::det3_closed_m(old+9*q); j1[q]=mult::det3_closed_m(next+9*q);
        if (!(std::isfinite(j0[q]) && j0[q]>0. && std::isfinite(j1[q]) && j1[q]>0.)) return 1;
        double cof[9], inverse[9]; cofactor(old+9*q,cof);
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) inverse[3*r+c]=cof[3*c+r]/j0[q];
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            double value=0.;
            for (int k=0;k<3;++k) value+=next[9*q+3*r+k]*inverse[3*k+c];
            relative[9*q+3*r+c]=value;
            if (!std::isfinite(value)) return 2;
        }
    }
    double R[36], S[12], J[4], U[36], Vt[36];
    if (polar_block(relative,n,10,R,S,J,U,Vt)) return 2;
    for (size_t q=0;q<n;++q) {
        if (!(std::isfinite(J[q]) && J[q]>0.)) return 2;
        double log_s[3], strain[9];
        for (int k=0;k<3;++k) {
            if (!(std::isfinite(S[3*q+k]) && S[3*q+k]>0.)) return 2;
            log_s[k]=std::log(S[3*q+k]);
        }
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            double value=0.;
            for (int k=0;k<3;++k) value+=(U[9*q+3*r+k]*log_s[k])*U[9*q+3*c+k];
            strain[3*r+c]=value;
        }
        const double mean=(strain[0]+strain[4]+strain[8])/3.;
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            const double value=.5*(strain[3*r+c]+strain[3*c+r])-(r==c ? mean : 0.);
            if (!std::isfinite(value)) return 8;
            dev[9*q+3*r+c]=enabled[q] ? value : 0.;
        }
        double r_new[9], r_old[9];
        if (gn && !total_rotation && enabled[q]) {
            double values[3], determinant, left[9], right[9];
            if (!polar3(next+9*q,10,r_new,values,determinant,left,right)
                    || !polar3(old+9*q,10,r_old,values,determinant,left,right)) return 2;
        }
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            double value=eye[3*r+c];
            if (enabled[q]) {
                if (!gn) value=R[9*q+3*r+c];
                else if (total_rotation) value=total_rotation[9*q+3*r+c];
                else {
                    value=0.;
                    for (int k=0;k<3;++k) value+=r_new[3*r+k]*r_old[3*c+k];
                }
            }
            if (!std::isfinite(value)) return 4;
            rotation[9*q+3*r+c]=value;
        }
    }
    return 0;
}
}  // namespace kin
