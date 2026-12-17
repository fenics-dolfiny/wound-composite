#pragma once
// Mean-dilatation thermodynamic law. Numerical counterpart of thermoelastic.py;
// independent cells, no Python objects, MPI, field publication or hidden history.
#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "mult.hpp"

namespace thermoelastic {
using Vec = std::vector<double>;
// Output order: temperature, then the fields of Python's ThermoelasticResponse.
enum ResponseColumn : int {
    TEMPERATURE,
    EXPANSION,
    PRESSURE,
    ENERGY,
    POSITIVE_ENERGY,
    NEGATIVE_ENERGY,
    ENTROPY,
    THERMAL_ENERGY,
    ENTROPY_DIAGONAL,
    ENTROPY_RANK,
    EXPANSION_SLOPE,
    VOLUME_CROSS,
    BULK_ISOTHERMAL,
    BULK_ADIABATIC,
    OUTPUT_COUNT
};
constexpr int OUTPUTS = OUTPUT_COUNT;
using Values = std::array<Vec, OUTPUTS>;

inline void hypo_volume(double k, double J, double H, double floor, double& p, double& energy) {
    if (!(std::isfinite(k) && k>0. && std::isfinite(J) && J>0.
          && std::isfinite(H) && H>0.))
        throw std::invalid_argument("invalid hypo thermal volume inputs");
    double x=J/H, ln=std::log(x), z=x-1.;
    if (ln<=std::log(floor)/floor)
        throw std::invalid_argument("HYPO_THERMAL_PRESSURE_FLOOR: rate-clamp continuation is unsupported");
    double u=std::abs(z)<1.e-3
        ? z*z*(.5+z*(-1./6.+z*(1./12.+z*(-1./20.+z*(1./30.+z*(-1./42.+z/56.))))))
        : x*ln-z;
    p=k*ln; energy=k*H*u;
    if (std::isfinite(u) && (!std::isfinite(energy) || (std::abs(energy)<std::numeric_limits<double>::min()
                                                    && k!=0. && H!=0. && u!=0.)))
        energy=mult::range_product(1.,k,H,u);
    if (!std::isfinite(p) || !std::isfinite(energy))
        throw std::runtime_error("nonfinite hypo thermal volume");
}

inline void hypo_volume_batch(std::int64_t n, const double* k, const double* J, const double* H,
                              double floor, double* p, double* energy) {
    // Cheap scalar pass; no exceptions cross a parallel region. The coupled
    // entropy solve below is the threaded operation over independent cells.
    for (std::int64_t i=0;i<n;++i) hypo_volume(k[i],J[i],H[i],floor,p[i],energy[i]);
}

struct Cell {
    std::int64_t n;
    const double *room, *capacity, *alpha, *kappa;
    double floor;
    bool hypo;
    Vec f;
    Cell(std::int64_t count, const double* r, const double* c, const double* a,
         const double* k, const double* w, double jc, bool is_hypo)
        : n(count), room(r), capacity(c), alpha(a), kappa(k), floor(jc), hypo(is_hypo), f(count) {
        double V=0.;
        for (std::int64_t i=0;i<n;++i) {
            if (!(std::isfinite(r[i]) && r[i]>0. && std::isfinite(c[i]) && c[i]>0.
                  && std::isfinite(a[i]) && a[i]>=0. && std::isfinite(k[i]) && k[i]>0.
                  && k[i]==k[0] && std::isfinite(w[i]) && w[i]>0.))
                throw std::invalid_argument("invalid thermoelastic material cell");
            V+=w[i];
        }
        if (!std::isfinite(V) || V<=0.) throw std::invalid_argument("invalid thermoelastic cell volume");
        for (std::int64_t i=0;i<n;++i) f[i]=w[i]/V;
    }
    double mean(const Vec& a) const {
        double v=0.; for (std::int64_t i=0;i<n;++i) v+=f[i]*a[i]; return v;
    }
    Vec solve_rank_addition(const Values& v, const Vec& rhs, const Vec& extra) const {
        // A negative rank is a positive rank-one addition. It can repair one
        // nonpositive diagonal; eliminate the positive block and test its Schur complement.
        const double rank=-v[ENTROPY_RANK][0];
        if (!std::isfinite(rank) || rank<=0.)
            throw std::invalid_argument("THERMAL_CAPACITY_INVALID: entropy diagonal");
        Vec diagonal(n), result(n); std::int64_t bad=-1; double moment=0., source=0.;
        for (std::int64_t i=0;i<n;++i) {
            diagonal[i]=v[ENTROPY_DIAGONAL][i]+extra[i];
            if (!std::isfinite(diagonal[i]) || !std::isfinite(rhs[i]))
                throw std::invalid_argument("THERMAL_CAPACITY_INVALID: entropy diagonal");
            if (diagonal[i]<=0.) {
                if (bad>=0) throw std::invalid_argument("THERMAL_CAPACITY_INVALID: coupled heat capacity");
                bad=i;
            } else {
                moment+=f[i]*v[EXPANSION_SLOPE][i]*(v[EXPANSION_SLOPE][i]/diagonal[i]);
                source+=f[i]*v[EXPANSION_SLOPE][i]*(rhs[i]/diagonal[i]);
            }
        }
        const double den=1.+rank*moment;
        if (bad<0 || !std::isfinite(den) || den<=0.)
            throw std::invalid_argument("THERMAL_CAPACITY_INVALID: coupled heat capacity");
        const double gain=rank/den;
        const double schur=diagonal[bad]+gain*f[bad]*v[EXPANSION_SLOPE][bad]*v[EXPANSION_SLOPE][bad];
        if (!std::isfinite(schur) || schur<=0.)
            throw std::invalid_argument("THERMAL_CAPACITY_INVALID: coupled heat capacity");
        result[bad]=(rhs[bad]-gain*v[EXPANSION_SLOPE][bad]*source)/schur;
        const double coupled=source+f[bad]*v[EXPANSION_SLOPE][bad]*result[bad];
        for (std::int64_t i=0;i<n;++i) {
            if (i!=bad) result[i]=(rhs[i]-gain*v[EXPANSION_SLOPE][i]*coupled)/diagonal[i];
            if (!std::isfinite(result[i]))
                throw std::invalid_argument("THERMAL_CAPACITY_INVALID: nonfinite entropy solve");
        }
        return result;
    }
    Vec solve(const Values& v, const Vec& rhs, const Vec& extra) const {
        Vec direct(n), b(n); double moment=0., source=0.;
        for (std::int64_t i=0;i<n;++i) {
            double diag=v[ENTROPY_DIAGONAL][i]+extra[i];
            if (!std::isfinite(diag))
                throw std::invalid_argument("THERMAL_CAPACITY_INVALID: entropy diagonal");
            if (diag<=0.) return solve_rank_addition(v,rhs,extra);
            b[i]=v[EXPANSION_SLOPE][i]/diag; direct[i]=rhs[i]/diag;
            moment+=f[i]*v[EXPANSION_SLOPE][i]*b[i]; source+=f[i]*v[EXPANSION_SLOPE][i]*direct[i];
        }
        double den=1.-v[ENTROPY_RANK][0]*moment;
        if (!std::isfinite(den) || den<=0.)
            throw std::invalid_argument("THERMAL_CAPACITY_INVALID: coupled heat capacity");
        for (std::int64_t i=0;i<n;++i) direct[i]+=b[i]*(v[ENTROPY_RANK][i]*source/den);
        return direct;
    }
    Values evaluate(const Vec& T, const double* J, const double* d) const {
        Values v; for (auto& x:v) x.resize(n);
        Vec h(n), hp(n), hpp(n); double j=0., db=0.;
        for (std::int64_t i=0;i<n;++i) {
            double a=1.+alpha[i]*(T[i]-room[i]);
            if (!std::isfinite(T[i]) || T[i]<=0. || !std::isfinite(a) || a<=0.
                || !std::isfinite(J[i]) || J[i]<=0. || !std::isfinite(d[i]) || d[i]<0. || d[i]>1.)
                throw std::invalid_argument("invalid thermoelastic temperature, Jacobian or degradation");
            h[i]=std::pow(a,3.); hp[i]=3.*alpha[i]*(a*a); hpp[i]=6.*(alpha[i]*alpha[i])*a;
            j+=f[i]*J[i]; db+=f[i]*d[i];
        }
        double H=mean(h), x=j/H, fact=x>1.?db:1.;
        double p, U, A, B, cross, bulk;
        if (hypo) {
            hypo_volume(kappa[0],j,H,floor,p,U);
            A=fact*kappa[0]*(x-1.);
            B=fact*kappa[0]*x/H; cross=fact*kappa[0]/H;
            bulk=fact*kappa[0]/(x*H);
        } else {
            double jc=std::max(x,floor), ln=std::log(jc);
            bool below;
            mult::volumetric(kappa[0],x,floor,p,U,below);
            double u2=below?0.:kappa[0]*(1.-ln)/(jc*jc);
            A=fact*x*p/H; B=fact*(2.*x*p+x*x*u2)/(H*H);
            cross=fact*(p+x*u2)/(H*H); bulk=fact*u2/(H*H);
            p=p/H;
        }
        for (std::int64_t i=0;i<n;++i) {
            double b=-A*hp[i];
            v[TEMPERATURE][i]=T[i];
            v[EXPANSION][i]=H;
            v[PRESSURE][i]=p;
            v[ENERGY][i]=U;
            v[POSITIVE_ENERGY][i]=x>1.?U:0.;
            v[NEGATIVE_ENERGY][i]=U-v[POSITIVE_ENERGY][i];
            v[ENTROPY][i]=capacity[i]*std::log(T[i]/room[i])-b;
            v[THERMAL_ENERGY][i]=capacity[i]*(T[i]-room[i])-T[i]*b;
            v[ENTROPY_DIAGONAL][i]=capacity[i]/T[i]+A*hpp[i];
            v[ENTROPY_RANK][i]=B;
            v[EXPANSION_SLOPE][i]=hp[i];
            v[VOLUME_CROSS][i]=cross;
            v[BULK_ISOTHERMAL][i]=bulk;
        }
        Vec inverse=solve(v,hp,Vec(n,0.));
        const double tiny=std::numeric_limits<double>::min();
        for (std::int64_t i=0;i<n;++i) {
            const double product=inverse[i]*hp[i];
            if (inverse[i]!=0. && hp[i]!=0. && (product==0. || !std::isfinite(product)))
                throw std::runtime_error("THERMAL_RANGE_UNSUPPORTED: lost entropy inverse product");
            inverse[i]=product;
        }
        const double moment=mean(inverse),square=cross*cross;
        double coupling=square*moment;
        if (std::isfinite(cross) && std::isfinite(moment) && (!std::isfinite(square) || !std::isfinite(coupling)
            || (cross!=0. && std::abs(square)<tiny)
            || (cross!=0. && moment!=0. && std::abs(coupling)<tiny)))
            coupling=mult::range_product(1.,cross,cross,moment);
        for (std::int64_t i=0;i<n;++i) v[BULK_ADIABATIC][i]=coupling;
        for (auto& col:v) for (double val:col)
            if (!std::isfinite(val)) throw std::runtime_error("nonfinite thermoelastic response");
        return v;
    }
    static std::pair<double,double> inverse_log_mean(double old, double now) {
        double z=(now-old)/old, a, b;
        // For separated temperatures, scale the derivative before dividing
        // by now. Neither the squared ratio nor 1/now needs to fit.
        if (z < -.5 || z > 1.) {
            const double ratio = now / old;
            const double log_ratio = std::isnormal(ratio)
                ? std::log(ratio) : std::log(now) - std::log(old);
            const double delta = now - old;
            const double scaled = log_ratio * (now / delta);
            return {log_ratio / delta, ((1. - scaled) / delta) / now};
        }
        if (std::abs(z)<1.e-4) {
            a=1.+z*(-.5+z*(1./3.+z*(-.25+z*.2)));
            b=-.5+z*(2./3.+z*(-.75+z*.8));
        } else {
            a=std::log1p(z)/z;
            b=(z/(1.+z)-std::log1p(z))/(z*z);
        }
        return {a/old, (b/old)/old};
    }
    Values advance(const double* T0, const double* J0, const double* d0,
                   const double* J, const double* d, const double* Q) const {
        Vec T(T0,T0+n), scale(n), residual(n), extra(n), trial(n);
        auto old=evaluate(T,J0,d0);
        for (std::int64_t i=0;i<n;++i) {
            if (!std::isfinite(Q[i]) || Q[i]<0.) throw std::invalid_argument("invalid irreversible heat");
            T[i]+=Q[i]/capacity[i];
            scale[i]=capacity[i]+std::abs(old[ENTROPY][i])+Q[i]/T0[i];
            if (!std::isfinite(scale[i]) || scale[i]<=0.)
                throw std::runtime_error("THERMAL_SOLVE_FAILED: nonfinite entropy scale");
        }
        auto response=evaluate(T,J,d);
        // Retain accepted responses only within this cell correction. Source
        // derivatives are still checked at the next Newton boundary.
        for (int iteration=0;iteration<32;++iteration) {
            double norm=0.;
            for (std::int64_t i=0;i<n;++i) {
                residual[i]=response[ENTROPY][i]-old[ENTROPY][i]; extra[i]=0.;
                if (Q[i]!=0.) {
                    auto lm=inverse_log_mean(T0[i],T[i]);
                    residual[i]-=Q[i]*lm.first; extra[i]=-Q[i]*lm.second;
                }
                const double ratio=std::abs(residual[i])/scale[i];
                if (!std::isfinite(residual[i]) || !std::isfinite(extra[i]) || !std::isfinite(ratio))
                    throw std::runtime_error("THERMAL_SOLVE_FAILED: nonfinite entropy residual");
                norm=std::max(norm,ratio);
            }
            if (norm<=64.*std::numeric_limits<double>::epsilon()) return response;
            auto step=solve(response,residual,extra); bool accepted=false;
            for (double value:step) if (!std::isfinite(value))
                throw std::runtime_error("THERMAL_SOLVE_FAILED: nonfinite entropy step");
            for (int bt=0;bt<24;++bt) {
                double norm_trial=0., fraction=std::ldexp(1.,-bt);
                for (std::int64_t i=0;i<n;++i) trial[i]=T[i]-fraction*step[i];
                try {
                    auto trial_response=evaluate(trial,J,d);
                    for (std::int64_t i=0;i<n;++i) {
                        double r=trial_response[ENTROPY][i]-old[ENTROPY][i];
                        if (Q[i]!=0.) r-=Q[i]*inverse_log_mean(T0[i],trial[i]).first;
                        const double ratio=std::abs(r)/scale[i];
                        if (!std::isfinite(r) || !std::isfinite(ratio))
                            throw std::runtime_error("THERMAL_SOLVE_FAILED: nonfinite entropy trial");
                        norm_trial=std::max(norm_trial,ratio);
                    }
                    accepted=norm_trial<norm;
                    if (accepted) response=std::move(trial_response);
                } catch (const std::exception&) { accepted=false; }
                if (accepted) { T.swap(trial); break; }
            }
            if (!accepted) throw std::runtime_error("THERMAL_SOLVE_FAILED: no entropy descent");
        }
        throw std::runtime_error("THERMAL_SOLVE_FAILED: iteration budget exhausted");
    }
};

inline void advance_batch(std::int64_t elements, const std::int64_t* offsets,
        const double* room, const double* capacity, const double* alpha,
        const double* kappa, const double* weights, const double* T0,
        const double* J0, const double* d0, const double* J,
        const double* d, const double* heat, double floor, bool hypo, int threads, double* out) {
    std::vector<std::string> errors(elements);
    #pragma omp parallel for schedule(static) num_threads(threads) if (offsets[elements]>=1024)
    for (std::int64_t e=0;e<elements;++e) {
        std::int64_t q=offsets[e], n=offsets[e+1]-q;
        try {
            Cell cell(n,room+q,capacity+q,alpha+q,kappa+q,weights+q,floor,hypo);
            auto v=cell.advance(T0+q,J0+q,d0+q,J+q,d+q,heat+q);
            for (std::int64_t i=0;i<n;++i) for (int j=0;j<OUTPUTS;++j)
                out[(q+i)*OUTPUTS+j]=v[j][i];
        } catch (const std::exception& exc) { errors[e]=exc.what(); }
    }
    // No exception crosses OpenMP and the first element is deterministic.
    for (std::int64_t e=0;e<elements;++e) if (!errors[e].empty())
        throw std::runtime_error("thermal cell "+std::to_string(e)+": "+errors[e]);
}
} // namespace thermoelastic
