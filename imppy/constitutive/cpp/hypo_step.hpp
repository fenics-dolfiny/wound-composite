// The fused hypo constitutive step : the admitted path of
// imppy/constitutive/runtime.py's ConstitutiveRuntime._update_plasticity_local (hypo, athermal, no material-hourglass hg_material, no
// debug path, no rigid bullet or Taylor anvil, constant bulk modulus) as three serial passes over one rank's
// points. The lane arithmetic is the existing inline functions, called verbatim and compiled in the same unit with
// the same flags: hypo::volumetric_mean, hypo::volumetric_lane, kin::trial_stress, hypo::lane_return,
// hypo::lane_finish, dmg::state_bits, dmg::lane, jc::ln_rate. The ordinary runtime supplies dimensionless
// objective increments, including one log-volume increment per cell. Existing low-level rate inputs retain
// their B-bar projection. Work uses (((mgp * Jw) * activity) * (1 - D)) * work, with a NaN-preserving maximum.

// Evidence is recorded per check (its first lane in lane order and its count); the Python owner offers the checks
// to "first evidence wins" in the reference owner's order and formats the reference owner's messages. Work totals
// use compensated body sums, combined in range order. Point integrands remain available for transactions and output;
// low-level callers may instead request the original body arrays. Two of the reference owner's checks are data
// dependent and are reported, not thrown, so the owner can apply the evidence that preceded them: an element mean
// that positive_mean refuses (status 1 ValueError / 2 OverflowError, nothing written, as the reference hypo_volumetric
// forms every mean before any output), and a failed J2 residual check (status 3, after the pressure, the trial
// equivalent stress and the dead-lane zeros are written, before the plastic strain and the stress, as in the reference owner
// hypo_return throws before lane_finish). The serial driver here has no OpenMP
// region. The companion team dispatcher can run the same range passes with a
// local OpenMP team or a lending team. Rank-local arrays only; no communication.

// The update first prepares volumetric means, then predicts stress and solves
// the J2 return, and finally stores trial stress/history, damage and work.
// Serial, local OpenMP and lending execution share return_stress_range and
// finish_material_range. Their ReturnRangeDiagnostics and WorkRangeDiagnostics
// are combined in range order into the step's Evidence. Every
// order-dependent item is recombined to the serial loop's lane-order value: the first lanes (the first non-negative
// record in range order), the first-five lists (concatenated in range order, truncated at five, counts summed), the
// radial-return ordinal radial_j (the earlier ranges' flowing lanes plus the range's own local ordinal), the strict
// '>' max_dep seeded +0.0 (equal values have equal bits except +-0.0, and -0.0 never replaces the +0.0 seed), and the
// lane-order compactions (the damage lanes and optional body integrands), written at the exclusive prefix
// offsets of earlier ranges' counts. Counts and ORs are exact in any order. Evidence and output arrays retain
// point order; compensated work totals can differ in low bits between range partitions.
// run_serial_step uses one complete element range; the companion dispatcher selects it when
// neither the local-team nor lending-team conditions hold.
#pragma once
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../cpp/numerics_cpp/pyfloat.hpp"
#include "damage.hpp"
#include "hypo.hpp"
#include "jc.hpp"
#include "kinematics.hpp"

namespace hstep {

// The resolved damage record of the run (imppy/constitutive/damage.ResolvedDamage) with the committed state.
struct Damage {
    const bool* lanes;                  // the damage lanes (a body with a complete fracture model)
    const double *omega, *D;            // committed initiation index and degradation
    const double *D1, *D2, *D3, *D4, *D5, *eps0;
    const std::int64_t* law;
    const double *g_f, *h_e, *A, *B, *n, *C, *m, *cap;
    bool deletion;
};

struct Inputs {
    size_t n, n_el;
    const std::int64_t* off;                    // element e owns the points [off[e], off[e + 1])
    double dt;
    const double *trace, *deviator;     // rates unless cell_increment supplies dimensionless increments (trace then unused)
    const double *L, *rotation;         // low-level rate data; production: L=null, selected objective rotation
    int rate;                           // low-level 0 gn / 1 jaumann; production uses 0 with supplied GN/Jaumann transport
    const double* cell_activity;        // per element (activity can change), or null
    const double* point_activity;       // per point (the immutable all-ones weight), or null
    const double *mgp, *J;              // reference weights; the sanitised det F or null
    double j_min;
    const double *kappa, *mu, *p_bound;
    const bool* excluded;               // the lanes staged for collapse deletion, or null
    hypo::Card card;                    // A, B, n, C, cap, epsdot0, m; theta null
    bool use_rate;
    const int* mat_idx;                 // 0 = plate
    const Damage* damage;               // null without a damage record (no points, or damage off)
    const double* D_work;               // the committed D of the work integrand's (1 - D), null when damage is off
    const double* cell_increment = nullptr; // log(V1/V0) per cell; deviator is then dimensionless too
};

struct History { double *p, *seq, *eqp; double* s[6]; };

struct Scratch {                        // persistent per-runtime rows, every one written before it is read
    double* s_tr;                       // (6, n): the trial deviator, then s_new in place (lane_finish)
    double *seq_tr, *seq_o, *eqp_o, *scale, *scale_pre, *dep, *yield_el;
    bool *mask, *allow, *active;
    std::int64_t* ev;                           // (n, 2): hypo::Out's evidence words
    std::int64_t* d_idx;                        // the step's flowing damage lanes and their inputs (m <= n)
    double *d_dep, *d_ep, *d_q, *d_p, *d_J, *d_ln;
};

struct Outputs {
    double *work, *pdi, *pdi_plate, *pdi_bullet;
    double *omega, *D, *dD, *trunc;     // the damage trial, null without a damage record
    bool* bad;
};

// Neumaier accumulation preserves small positive work increments alongside
// large ones. Explicit nonfinite arithmetic keeps NaN/Inf visible to the
// existing work checks; compensation must not turn them into finite totals.
struct WorkSum {
    double sum=0., correction=0.;
    void add(double value) noexcept {
        const double next=sum+value;
        if (std::isfinite(sum) && std::isfinite(value) && std::isfinite(next))
            correction+=std::fabs(sum)>=std::fabs(value) ? (sum-next)+value : (value-next)+sum;
        else correction=0.;
        sum=next;
    }
    void combine(const WorkSum& other) noexcept { add(other.sum); add(other.correction); }
    double value() const noexcept { return sum+correction; }
};

struct WorkTotals {
    WorkSum body[2];
    void add(bool plate,double value) noexcept { body[plate ? 0 : 1].add(value); }
    void combine(const WorkTotals& other) noexcept {
        body[0].combine(other.body[0]); body[1].combine(other.body[1]);
    }
};

struct Evidence {
    WorkTotals work;
    int status = 0;                     // 0 ok, 1 ValueError, 2 OverflowError (an element mean), 3 J2 failure
    std::string message;
    std::int64_t n_fail = 0;
    std::int64_t trd_count = 0, trd_first = -1;                 // non-finite tr(D) dt on active lanes
    std::int64_t n_clamp = 0;                                   // compressive clamps on lanes not staged
    std::int64_t incr_count = 0, incr_idx[5] = {0, 0, 0, 0, 0}; // non-finite K tr(D) dt: count, first five lanes
    double incr_K[5] = {0, 0, 0, 0, 0}, incr_trd[5] = {0, 0, 0, 0, 0};
    std::int64_t p_count = 0, p_idx[5] = {0, 0, 0, 0, 0};       // non-finite pressure after the volumetric step
    double p_before[5] = {0, 0, 0, 0, 0}, p_trd[5] = {0, 0, 0, 0, 0}, p_K[5] = {0, 0, 0, 0, 0};
    std::int64_t s_first[6] = {-1, -1, -1, -1, -1, -1};         // per trial component, its first bad lane not dead/staged
    std::int64_t seq_first = -1, mean_first = -1;
    bool any_bad_trial = false;
    std::int64_t n_flow = 0;
    double max_dep = 0.0;
    bool dep_nan = false;
    std::int64_t radial_count = 0, radial_j = -1, radial_lane = -1;
    double radial_seq = 0.0;
    std::int64_t scale_count = 0, scale_first = -1, eqp_count = 0, eqp_first = -1;
    std::int64_t m = 0;                         // flowing damage lanes
    bool damage_bits = false;           // some lane carries a state or an increment bit
    std::int64_t n_plate = 0, n_bullet = 0;
};

inline double activity_of(const Inputs& in, size_t e, std::int64_t q) noexcept {
    return in.cell_activity ? in.cell_activity[e] : in.point_activity[q];
}

// The objective increment is already uniform within each material cell. Do
// not divide by dt, re-expand, and project it a second time. Still validate
// the weights and existence mask that the old projection admitted.
inline bool direct_means(const Inputs& in, Evidence& ev, std::vector<double>& means) {
    means.resize(in.n_el);
    for (size_t e=0;e<in.n_el;++e) {
        const auto lo=in.off[e],hi=in.off[e+1];
        const bool live=activity_of(in,e,lo)>0. && !(in.excluded && in.excluded[lo]);
        bool invalid=false;
        const double total=elem::reduce_block_values<1>(lo,hi,[&](std::int64_t q) {
            const double w=in.J ? in.mgp[q]*pyfloat::npmax(in.J[q],in.j_min) : in.mgp[q];
            const bool point_live=activity_of(in,e,q)>0. && !(in.excluded && in.excluded[q]);
            invalid=invalid || !std::isfinite(w) || w<0. || point_live!=live;
            return std::array<double,1>{w};
        })[0];
        const double increment=in.cell_increment[e];
        if (invalid || !std::isfinite(total) || total<=0. || !std::isfinite(increment) || (!live && increment!=0.)) {
            ev.status=1; ev.message="objective material increment: invalid cell weights, existence or increment";
            return false;
        }
        means[e]=increment;
    }
    return true;
}

// Range-local stress-return checks: counts, first point (-1: none), first-five
// samples and flags. max_dep starts at +0.0; radial_j counts earlier flowing
// points within this range. Flow, damage and body counts locate the output
// compactions in finish_material_range.
struct ReturnRangeDiagnostics {
    std::int64_t n_fail = 0, n_clamp = 0;
    std::int64_t incr_count = 0, incr_idx[5] = {0, 0, 0, 0, 0};
    double incr_K[5] = {0, 0, 0, 0, 0}, incr_trd[5] = {0, 0, 0, 0, 0};
    std::int64_t p_count = 0, p_idx[5] = {0, 0, 0, 0, 0};
    double p_before[5] = {0, 0, 0, 0, 0}, p_trd[5] = {0, 0, 0, 0, 0}, p_K[5] = {0, 0, 0, 0, 0};
    std::int64_t s_first[6] = {-1, -1, -1, -1, -1, -1};
    std::int64_t seq_first = -1, mean_first = -1;
    bool any_bad_trial = false;
    std::int64_t n_flow = 0;
    double max_dep = 0.0;
    bool dep_nan = false;
    std::int64_t radial_count = 0, radial_j = -1, radial_lane = -1;
    double radial_seq = 0.0;
    std::int64_t m = 0, n_plate = 0, n_bullet = 0;
};
// Work, damage and final-return checks for one element range.
struct WorkRangeDiagnostics {
    WorkTotals work;
    std::int64_t scale_count = 0, scale_first = -1, eqp_count = 0, eqp_first = -1;
    bool damage_bits = false;
};

// Prepare volumetric means: sanitize tr(D) dt on every point, then form every element mean (the
// first refused mean is recorded and no later mean is formed). false: a refused mean (status 1/2), nothing written.
inline bool prepare_volumetric_means(const Inputs& in, Evidence& ev, std::vector<double>& means,
                                    std::vector<double>* stored_t=nullptr, std::vector<double>* stored_w=nullptr) {
    if (in.cell_increment) return direct_means(in,ev,means);
    std::int64_t widest = 0;
    for (size_t e = 0; e < in.n_el; ++e) widest = std::max(widest, in.off[e + 1] - in.off[e]);
    means.assign(in.n_el, 0.0);
    std::vector<double> local_t, local_w;
    auto& tbuf=stored_t ? *stored_t : local_t;
    auto& wbuf=stored_w ? *stored_w : local_w;
    tbuf.resize(static_cast<size_t>(widest)); wbuf.resize(static_cast<size_t>(widest));
    for (size_t e = 0; e < in.n_el; ++e) {
        const std::int64_t lo = in.off[e], hi = in.off[e + 1];
        for (std::int64_t q = lo; q < hi; ++q) {
            const bool active = activity_of(in, e, q) > 0.0;
            // Staged geometry is discarded; incoming history is checked later
            // with the unchanged material-existence mask.
            const bool rate_live = active && !(in.excluded && in.excluded[q]);
            double t = (in.trace[q] * (rate_live ? 1.0 : 0.0)) * in.dt;
            if (!std::isfinite(t)) {
                if (rate_live) { if (ev.trd_first < 0) ev.trd_first = q; ++ev.trd_count; }
                t = 0.0;
            }
            tbuf[size_t(q - lo)] = t;
            wbuf[size_t(q - lo)] = in.J ? in.mgp[q] * pyfloat::npmax(in.J[q], in.j_min) : in.mgp[q];
        }
        if (ev.status == 0) {
            try {
                means[e] = hypo::volumetric_mean(tbuf.data(), wbuf.data(), 0, hi - lo);
            } catch (const std::invalid_argument& x) {
                ev.status = 1; ev.message = x.what();
            } catch (const std::overflow_error& x) {
                ev.status = 2; ev.message = x.what();
            }
        }
    }
    return ev.status == 0;
}

// Trial stress and return on elements [e_lo, e_hi); evidence stays local to r.
inline void return_stress_range(const Inputs& in, History& h, Scratch& s, Outputs& o, const double* means,
                                size_t e_lo, size_t e_hi, ReturnRangeDiagnostics& r) noexcept {
    const size_t n = in.n;
    const double* old_stress[6] = {h.s[0], h.s[1], h.s[2], h.s[3], h.s[4], h.s[5]};
    hypo::Out out{s.seq_o, s.eqp_o, s.scale, s.scale_pre, s.dep, o.work, s.yield_el, s.s_tr, s.mask, s.ev};
    for (size_t e = e_lo; e < e_hi; ++e) {
        const double mean = means[e];
        for (std::int64_t q = in.off[e]; q < in.off[e + 1]; ++q) {
            const double ca = activity_of(in, e, q);
            const bool active = ca > 0.0, dead = ca <= 0.0;
            const bool staged = in.excluded != nullptr && in.excluded[q];
            const bool dead_trial = dead || staged;
            const double p_old = h.p[q];
            double K = 0.0, incr = 0.0;
            const bool clamped = hypo::volumetric_lane(0, in.kappa + q, h.p + q, in.p_bound + q, &mean, &K, &incr,
                                                       h.p + q);
            if (clamped && !staged) ++r.n_clamp;
            if (!std::isfinite(incr)) {
                if (r.incr_count < 5) {
                    r.incr_idx[r.incr_count] = q; r.incr_K[r.incr_count] = K; r.incr_trd[r.incr_count] = mean;
                }
                ++r.incr_count;
            }
            if (!std::isfinite(h.p[q])) {
                if (r.p_count < 5) {
                    r.p_idx[r.p_count] = q; r.p_before[r.p_count] = p_old; r.p_trd[r.p_count] = mean;
                    r.p_K[r.p_count] = K;
                }
                ++r.p_count;
            }
            double equivalent = 0.0;
            kin::trial_stress(size_t(q), n, old_stress, in.deviator + 9 * q, in.mu[q], in.cell_increment ? 1. : in.dt, ca, in.rate,
                              in.rotation ? in.rotation + 9 * q : nullptr, in.L ? in.L + 9 * q : nullptr,
                              s.s_tr, equivalent);
            double seq_t = equivalent;
            if (dead_trial) for (int k = 0; k < 6; ++k) s.s_tr[size_t(k) * n + size_t(q)] = 0.0;
            if (dead) { seq_t = 0.0; h.p[q] = 0.0; }
            // the six components, then seq, then the mean: each keeps its own first lane not dead or staged
            for (int k = 0; k < 6; ++k) {
                double& v = s.s_tr[size_t(k) * n + size_t(q)];
                if (!std::isfinite(v)) {
                    r.any_bad_trial = true;
                    if (!dead_trial && r.s_first[k] < 0) r.s_first[k] = q;
                    v = 0.0;
                }
            }
            if (!std::isfinite(seq_t)) {
                if (!dead_trial && r.seq_first < 0) r.seq_first = q;
                seq_t = 0.0;
            }
            if (!std::isfinite(h.p[q])) {
                if (!dead_trial && r.mean_first < 0) r.mean_first = q;
                h.p[q] = 0.0;
            }
            s.seq_tr[q] = seq_t; s.allow[q] = !staged; s.active[q] = active;
            bool failed = false; double dep_q = 0.0;
            hypo::lane_return(size_t(q), s.seq_tr, h.eqp, in.mu, s.allow, in.card, in.dt, in.use_rate, out, failed, dep_q);
            if (failed) ++r.n_fail;
            if (std::isnan(dep_q)) r.dep_nan = true;
            else if (dep_q > r.max_dep) r.max_dep = dep_q;
            if (s.mask[q]) {
                if (s.ev[2 * q] == 1) {
                    if (r.radial_count == 0) { r.radial_j = r.n_flow; r.radial_lane = q; r.radial_seq = s.seq_o[q]; }
                    ++r.radial_count;
                }
                ++r.n_flow;
                if (in.damage && in.damage->lanes[q]) ++r.m;
            }
            if (in.mat_idx[q] == 0) ++r.n_plate; else ++r.n_bullet;
        }
    }
}

// Combine stress-return diagnostics in range order, preserving point-order evidence.
inline void combine_return_diagnostics(Evidence& ev, const ReturnRangeDiagnostics& r) noexcept {
    ev.n_fail += r.n_fail;
    ev.n_clamp += r.n_clamp;
    for (std::int64_t j = 0; j < r.incr_count && j < 5; ++j)
        if (ev.incr_count + j < 5) {
            ev.incr_idx[ev.incr_count + j] = r.incr_idx[j]; ev.incr_K[ev.incr_count + j] = r.incr_K[j];
            ev.incr_trd[ev.incr_count + j] = r.incr_trd[j];
        }
    ev.incr_count += r.incr_count;
    for (std::int64_t j = 0; j < r.p_count && j < 5; ++j)
        if (ev.p_count + j < 5) {
            ev.p_idx[ev.p_count + j] = r.p_idx[j]; ev.p_before[ev.p_count + j] = r.p_before[j];
            ev.p_trd[ev.p_count + j] = r.p_trd[j]; ev.p_K[ev.p_count + j] = r.p_K[j];
        }
    ev.p_count += r.p_count;
    for (int k = 0; k < 6; ++k) if (ev.s_first[k] < 0 && r.s_first[k] >= 0) ev.s_first[k] = r.s_first[k];
    if (ev.seq_first < 0 && r.seq_first >= 0) ev.seq_first = r.seq_first;
    if (ev.mean_first < 0 && r.mean_first >= 0) ev.mean_first = r.mean_first;
    if (r.any_bad_trial) ev.any_bad_trial = true;
    if (r.dep_nan) ev.dep_nan = true;
    if (r.max_dep > ev.max_dep) ev.max_dep = r.max_dep;
    if (r.radial_count) {
        if (ev.radial_count == 0) {
            ev.radial_j = ev.n_flow + r.radial_j; ev.radial_lane = r.radial_lane; ev.radial_seq = r.radial_seq;
        }
        ev.radial_count += r.radial_count;
    }
    ev.n_flow += r.n_flow;
}

// Store the intermediate failure state after all stress-return ranges finish.
// No returned plastic history is published; outer step rollback owns recovery.
inline void store_failed_return_state(const Inputs& in, History& h, Scratch& s, Evidence& ev) {
    const size_t n = in.n;
    for (size_t q = 0; q < n; ++q) h.seq[q] = s.seq_tr[q];
    for (size_t e = 0; e < in.n_el; ++e)
        for (std::int64_t q = in.off[e]; q < in.off[e + 1]; ++q)
            if (activity_of(in, e, q) <= 0.0) for (int k = 0; k < 6; ++k) h.s[k][q] = 0.0;
    ev.status = 3;
    ev.message = j2::failure_message(ev.n_fail);
}

// Finish, damage and work on elements [e_lo, e_hi); write compactions from
// the supplied offsets, which count matching points in all earlier ranges.
inline void finish_material_range(const Inputs& in, History& h, Scratch& s, Outputs& o, size_t e_lo, size_t e_hi,
                                  std::int64_t m_at, std::int64_t plate_at, std::int64_t bullet_at,
                                  WorkRangeDiagnostics& r) noexcept {
    const size_t n = in.n;
    hypo::Out out{s.seq_o, s.eqp_o, s.scale, s.scale_pre, s.dep, o.work, s.yield_el, s.s_tr, s.mask, s.ev};
    for (size_t e = e_lo; e < e_hi; ++e) {
        for (std::int64_t q = in.off[e]; q < in.off[e + 1]; ++q) {
            const double ca = activity_of(in, e, q);
            hypo::lane_finish(size_t(q), n, s.s_tr, s.active, out);
            const std::int64_t bits = s.ev[2 * q + 1];
            if (bits & 1) { if (r.scale_count == 0) r.scale_first = q; ++r.scale_count; }
            if (bits & 2) { if (r.eqp_count == 0) r.eqp_first = q; ++r.eqp_count; }
            const double ep_old = h.eqp[q];
            h.seq[q] = s.seq_o[q];
            h.eqp[q] = s.eqp_o[q];
            for (int k = 0; k < 6; ++k) h.s[k][q] = s.s_tr[size_t(k) * n + size_t(q)];
            if (in.damage) {
                const Damage& d = *in.damage;
                const std::int64_t st = dmg::state_bits(d.omega[q], d.D[q], d.deletion);
                double om = d.omega[q], Dq = d.D[q], dD = 0.0, trunc = 0.0;
                std::int64_t code = 0;
                if (s.mask[q] && d.lanes[q]) {
                    const double dep_q = s.dep[q], q_q = s.scale[q] * s.seq_o[q], p_q = h.p[q];
                    const double J_q = in.J ? in.J[q] : 1.0;
                    const double ln_q = in.use_rate ? jc::ln_rate(dep_q, in.dt, in.card.epsdot0[q]) : 0.0;
                    dmg::LaneOut lane_out;
                    dmg::lane(d.omega[q], d.D[q], st != 0, dep_q, ep_old, q_q, p_q, J_q, in.use_rate, ln_q, in.dt,
                              d.deletion, d.D1[q], d.D2[q], d.D3[q], d.D4[q], d.D5[q], d.eps0[q], d.law[q], d.g_f[q],
                              d.h_e[q], d.A[q], d.B[q], d.n[q], d.C[q], d.cap[q], false, 0.0, d.m[q], lane_out);
                    om = lane_out.omega; Dq = lane_out.D; dD = lane_out.dD; trunc = lane_out.trunc; code = lane_out.code;
                    const std::int64_t j = m_at++;
                    s.d_idx[j] = q; s.d_dep[j] = dep_q; s.d_ep[j] = ep_old; s.d_q[j] = q_q; s.d_p[j] = p_q;
                    s.d_J[j] = J_q; s.d_ln[j] = ln_q;
                }
                o.omega[q] = om; o.D[q] = Dq; o.dD[q] = dD; o.trunc[q] = trunc;
                const bool bad = st != 0 || code != 0;
                o.bad[q] = bad;
                if (bad) r.damage_bits = true;
            }
            double w = in.mgp[q] * (in.J ? pyfloat::npmax(in.J[q], in.j_min) : 1.0);
            w = w * ca;
            w = w * (in.D_work ? 1.0 - in.D_work[q] : 1.0);
            w = w * o.work[q];
            o.pdi[q] = w;
            if (o.pdi_plate) {
                if (in.mat_idx[q] == 0) o.pdi_plate[plate_at++] = w;
                else o.pdi_bullet[bullet_at++] = w;
            } else r.work.add(in.mat_idx[q]==0,w);
        }
    }
}

// Combine work and final-return diagnostics in range order.
inline void combine_work_diagnostics(Evidence& ev, const WorkRangeDiagnostics& r) noexcept {
    ev.work.combine(r.work);
    if (r.scale_count) { if (ev.scale_count == 0) ev.scale_first = r.scale_first; ev.scale_count += r.scale_count; }
    if (r.eqp_count) { if (ev.eqp_count == 0) ev.eqp_first = r.eqp_first; ev.eqp_count += r.eqp_count; }
    if (r.damage_bits) ev.damage_bits = true;
}

// Serial execution uses the same stages as both parallel arms, over one
// complete range. Optional storage belongs to the calling thread, not to
// history or returned arrays. Standalone callers can retain local storage.
inline void run_serial_step(const Inputs& in, History& h, Scratch& s, Outputs& o, Evidence& ev,
                          std::vector<double>* stored_means=nullptr,
                          std::vector<double>* stored_t=nullptr, std::vector<double>* stored_w=nullptr) {
    std::vector<double> local_means;
    auto& means=stored_means ? *stored_means : local_means;
    if (!prepare_volumetric_means(in,ev,means,stored_t,stored_w)) return;
    ReturnRangeDiagnostics b;
    return_stress_range(in,h,s,o,means.data(),0,in.n_el,b);
    combine_return_diagnostics(ev,b);
    if (ev.n_fail) { store_failed_return_state(in,h,s,ev); return; }
    if (ev.dep_nan) ev.max_dep=NAN;
    WorkRangeDiagnostics c;
    finish_material_range(in,h,s,o,0,in.n_el,0,0,0,c);
    combine_work_diagnostics(ev,c);
    ev.m=b.m;
    // The serial envelope reports body-array lengths only when those arrays
    // were requested. Reduced totals have no body-array compaction.
    if (o.pdi_plate) { ev.n_plate=b.n_plate; ev.n_bullet=b.n_bullet; }
}

// check_finite_fields(report=False): the first array (in list order) holding a non-finite value, and its first lane.
struct FirstBad { std::int64_t array, lane; };
inline FirstBad first_nonfinite(const std::vector<const double*>& data, const std::vector<size_t>& sizes) noexcept {
    for (size_t a = 0; a < data.size(); ++a)
        for (size_t i = 0; i < sizes[a]; ++i)
            if (!std::isfinite(data[a][i])) return {std::int64_t(a), std::int64_t(i)};
    return {-1, -1};
}

// eqp_crossing: the first existing lane (activity > 0 per element, or the immutable per-point mask) whose plastic
// strain exceeds its calibration limit, or -1.
inline std::int64_t eqp_crossing(const double* eqp, const double* calib, size_t n, const double* cells, const bool* mask,
                         const std::int64_t* off, size_t n_el) noexcept {
    if (cells) {
        for (size_t e = 0; e < n_el; ++e)
            if (cells[e] > 0.0)
                for (std::int64_t q = off[e]; q < off[e + 1]; ++q)
                    if (eqp[q] > calib[q]) return q;
        return -1;
    }
    for (size_t q = 0; q < n; ++q)
        if (mask[q] && eqp[q] > calib[q]) return std::int64_t(q);
    return -1;
}

}  // namespace hstep
