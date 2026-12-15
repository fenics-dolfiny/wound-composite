// Fused hypoelastic update with three execution arms: a bound lending team
// when flowing-lane demand reaches its threshold; local OpenMP when services
// are unbound, local_threads>1 and n>=1024; otherwise run_serial_step.
// Workers own disjoint element ranges and combine in range order. Scratch
// is private; history writes are trial writes until the enclosing step accepts.
#pragma once
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <vector>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#else
#include <condition_variable>
#include <mutex>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "hypo_step.hpp"

namespace hteam {

constexpr uint32_t SERVICES_MAGIC = 0x49364331u;   // stable borrower-services ABI tag: "I6C1"
constexpr uint32_t SERVICES_VERSION = 1u;
extern "C" {
// The borrower services of the constitutive lending window (the contact extension implements them on the constitutive window's own lines;
// every entry runs on the master thread except enter / join / item / leave, which run inside the region on their own
// thread). begin: open the ask (want = team - 1, demand) and park the members home; 1 = the region may fork, 0 = no
// lending now (no ask opened). end: after the region's barrier, the accounting and the release of every inbox lender
// (before any MPI call); fork_ns is the steady clock before the ask (begin), master_work_ns the master's range work.
struct ServicesV1 {
    uint32_t magic, version, size;
    int32_t team;
    void* ctx;
    int (*begin)(void* ctx, uint32_t demand);
    void (*enter)(void* ctx, int thread);
    int (*join)(void* ctx, int thread);
    void (*item)(void* ctx, int thread);
    void (*leave)(void* ctx, int thread, int answered);
    void (*close)(void* ctx);
    void (*end)(void* ctx, int64_t fork_ns, int64_t master_work_ns, int64_t gap_ns, int64_t gap_waits);
};
}
static_assert(offsetof(ServicesV1, ctx) == 16 && offsetof(ServicesV1, begin) == 24 && offsetof(ServicesV1, end) == 72 &&
              sizeof(ServicesV1) == 80, "the services table's ABI (imppy/contact/cpp/core_lending.hpp CkHypoServicesV1)");

inline int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
#if !defined(__linux__)
inline std::mutex& park_mutex() { static std::mutex value;return value; }
inline std::condition_variable& park_condition() { static std::condition_variable value;return value; }
#endif
inline std::int64_t futex_wait(std::atomic<uint32_t>* w, uint32_t expected, int64_t timeout_ns) noexcept {
    static_assert(std::atomic<uint32_t>::is_always_lock_free && sizeof(*w)==sizeof(expected));
#if defined(__linux__)
    timespec t{time_t(timeout_ns / 1000000000), std::int64_t(timeout_ns % 1000000000)};
    return syscall(SYS_futex, w, FUTEX_WAIT_PRIVATE, expected, &t, nullptr, 0);
#else
    std::unique_lock<std::mutex> lock(park_mutex());
    auto changed=[&] {return w->load(std::memory_order_acquire)!=expected;};
    if(changed()) {errno=EAGAIN;return -1;}
    if(!park_condition().wait_for(lock,std::chrono::nanoseconds(std::max<int64_t>(0,timeout_ns)),changed)) {
        errno=ETIMEDOUT;return -1;
    }
    return 0;
#endif
}
inline void futex_wake(std::atomic<uint32_t>* w) noexcept {
#if defined(__linux__)
    syscall(SYS_futex, w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#else
    (void)w;std::lock_guard<std::mutex> lock(park_mutex());park_condition().notify_all();
#endif
}

// The ranges: starts[c] .. starts[c + 1] are range c's elements; the last start is n_el.
inline void ranges(const hstep::Inputs& in, std::int64_t chunk_lanes, std::vector<size_t>& starts) {
    starts.clear();
    if (in.n_el == 0) { starts.push_back(0); return; }
    const std::int64_t step = chunk_lanes < 1 ? 1 : chunk_lanes;
    starts.push_back(0);
    std::int64_t next = step;
    for (size_t e = 0; e < in.n_el; ++e) {
        if (in.off[e + 1] >= next && e + 1 < in.n_el) {
            starts.push_back(e + 1);
            while (next <= in.off[e + 1]) next += step;
        }
    }
    starts.push_back(in.n_el);
}

// The per-process counts of the dispatch and the chunked path (exported by the binding; the lending counters are the
// services'). Distinct events : an ASK is an opened ask line (begin() == 1), a FORK an
// entered team-T region (counted by the master inside it). forks == asks on every rank; chunked = asks +
// refused + unlent_refusal; refused and unlent_refusal are 0 in a completed run (unlent_refusal is a gate at 0).
struct Stats {
    int64_t updates = 0;         // hypo_step calls
    int64_t serial = 0;          // calls dispatched to run_serial_step
    int64_t local_parallel = 0;  // unbound calls using the authorized local team, without a lending ask
    int64_t chunked = 0;         // calls the predicate sent to the chunked path
    int64_t asks = 0;            // chunked calls whose begin() opened the ask
    int64_t forks = 0;           // team-T regions entered
    int64_t refused = 0;         // chunked calls rejected by volumetric preparation (status 1 / 2) before
                                 // any ask or region (an abort path of the run)
    int64_t unlent_refusal = 0;  // chunked calls whose begin() opened no ask (the window detached at exit): they run
                                 // run_serial_step
    int64_t ranges_last = 0;     // the last forked call's range count
    int64_t gap_waits = 0;       // futex waits at the phase boundary (master and members)
};

// Private working storage only: no output, history, borrowed input or lease
// escapes through it. Different Python calling threads have separate arenas.
struct Workspace {
    struct Preflight {
        std::vector<double> t,w;
        std::int64_t count=0,first=-1;
        size_t error_element=std::numeric_limits<size_t>::max();
        std::exception_ptr error;
    };
    std::vector<double> means, tbuf, wbuf;
    std::vector<Preflight> preflight;
    std::vector<size_t> starts;
    std::vector<hstep::ReturnRangeDiagnostics> return_diagnostics;
    std::vector<hstep::WorkRangeDiagnostics> work_diagnostics;
    std::vector<std::int64_t> m_at, plate_at, bullet_at;
    void ranges_for(const hstep::Inputs& in,std::int64_t chunk_lanes) {
        ranges(in,chunk_lanes,starts);
        const size_t K=starts.size()-1;
        return_diagnostics.assign(K,hstep::ReturnRangeDiagnostics{}); work_diagnostics.assign(K,hstep::WorkRangeDiagnostics{});
        m_at.resize(K); plate_at.resize(K); bullet_at.resize(K);
    }
};

inline Workspace& workspace() {
    static thread_local Workspace storage;
    return storage;
}

inline bool local_means(const hstep::Inputs& in,hstep::Evidence& ev,Workspace& w,int threads) {
    if (in.cell_increment) return hstep::direct_means(in,ev,w.means);
    if (threads<=1) return hstep::prepare_volumetric_means(in,ev,w.means,&w.tbuf,&w.wbuf);
    std::int64_t widest=0;
    for (size_t e=0;e<in.n_el;++e) widest=std::max(widest,in.off[e+1]-in.off[e]);
    w.means.assign(in.n_el,0.);
    w.preflight.resize(size_t(threads));
    for (auto& r:w.preflight) {
        r.t.resize(size_t(widest)); r.w.resize(size_t(widest));
        r.count=0; r.first=-1; r.error_element=std::numeric_limits<size_t>::max(); r.error=nullptr;
    }
    #pragma omp parallel num_threads(threads)
    {
        int tid=0;
#ifdef _OPENMP
        tid=omp_get_thread_num();
#endif
        auto& r=w.preflight[size_t(tid)];
        #pragma omp for schedule(static)
        for (size_t e=0;e<in.n_el;++e) {
            const std::int64_t lo=in.off[e],hi=in.off[e+1];
            for (std::int64_t q=lo;q<hi;++q) {
                const bool active=hstep::activity_of(in,e,q)>0.;
                const bool rate_live=active && !(in.excluded && in.excluded[q]);
                double t=(in.trace[q]*(rate_live ? 1. : 0.))*in.dt;
                if (!std::isfinite(t)) {
                    if (rate_live) { if(r.first<0)r.first=q; ++r.count; }
                    t=0.;
                }
                r.t[size_t(q-lo)]=t;
                r.w[size_t(q-lo)]=in.J ? in.mgp[q]*pyfloat::npmax(in.J[q],in.j_min) : in.mgp[q];
            }
            if (!r.error) {
                try { w.means[e]=hypo::volumetric_mean(r.t.data(),r.w.data(),0,hi-lo); }
                catch (...) { r.error_element=e; r.error=std::current_exception(); }
            }
        }
    }
    size_t first_error=std::numeric_limits<size_t>::max();
    std::exception_ptr error;
    for (const auto& r:w.preflight) {
        ev.trd_count+=r.count;
        if(r.first>=0 && (ev.trd_first<0 || r.first<ev.trd_first))ev.trd_first=r.first;
        if(r.error_element<first_error) { first_error=r.error_element; error=r.error; }
    }
    if (error) {
        try { std::rethrow_exception(error); }
        catch(const std::invalid_argument& x) { ev.status=1; ev.message=x.what(); }
        catch(const std::overflow_error& x) { ev.status=2; ev.message=x.what(); }
    }
    return ev.status==0;
}

// Independent element/range work uses only the process's configured local
// cores. It never opens a borrower ask or enters the MPI lending protocol.
inline void run_local(const hstep::Inputs& in,hstep::History& h,hstep::Scratch& s,hstep::Outputs& o,
                      hstep::Evidence& ev,int threads,std::int64_t chunk_lanes) {
    auto& w=workspace();
    if(!local_means(in,ev,w,threads))return;
    w.ranges_for(in,chunk_lanes);
    const std::int64_t K=std::int64_t(w.starts.size())-1;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(std::int64_t c=0;c<K;++c)
        hstep::return_stress_range(in,h,s,o,w.means.data(),w.starts[size_t(c)],w.starts[size_t(c)+1],w.return_diagnostics[size_t(c)]);
    std::int64_t m_total=0,plate_total=0,bullet_total=0;
    for(std::int64_t c=0;c<K;++c) {
        hstep::combine_return_diagnostics(ev,w.return_diagnostics[size_t(c)]);
        w.m_at[size_t(c)]=m_total; w.plate_at[size_t(c)]=plate_total; w.bullet_at[size_t(c)]=bullet_total;
        m_total+=w.return_diagnostics[size_t(c)].m; plate_total+=w.return_diagnostics[size_t(c)].n_plate; bullet_total+=w.return_diagnostics[size_t(c)].n_bullet;
    }
    if(ev.n_fail) { hstep::store_failed_return_state(in,h,s,ev); return; }
    if(ev.dep_nan)ev.max_dep=NAN;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(std::int64_t c=0;c<K;++c)
        hstep::finish_material_range(in,h,s,o,w.starts[size_t(c)],w.starts[size_t(c)+1],w.m_at[size_t(c)],
                      w.plate_at[size_t(c)],w.bullet_at[size_t(c)],w.work_diagnostics[size_t(c)]);
    for(std::int64_t c=0;c<K;++c)hstep::combine_work_diagnostics(ev,w.work_diagnostics[size_t(c)]);
    ev.m=m_total; ev.n_plate=plate_total; ev.n_bullet=bullet_total;
}

// Wait until *w reaches `target` (a counter the last writer wakes) or, with until_change, while *w == `target`.
inline void phase_wait(std::atomic<uint32_t>* w, uint32_t target, bool until_change, int64_t& waits) noexcept {
    const int64_t t0 = now_ns();
    for (;;) {
        const uint32_t v = w->load(std::memory_order_acquire);
        if (until_change ? v != target : v >= target) return;
        if (now_ns() - t0 < 3000) { cpu_relax(); continue; }
        ++waits;
        futex_wait(w, v, 1000000000);   // the value read: a change in between returns at once; the bound re-checks
    }
}

// Lending path: prepare volume means, reserve the team, run element ranges,
// then combine diagnostics in range order.
inline void run(const hstep::Inputs& in, hstep::History& h, hstep::Scratch& s, hstep::Outputs& o, hstep::Evidence& ev,
                const ServicesV1& svc, uint32_t demand, std::int64_t chunk_lanes, Stats& stats) {
    auto& w=workspace();
    if (!hstep::prepare_volumetric_means(in, ev, w.means,&w.tbuf,&w.wbuf)) { ++stats.refused; return; }   // status 1 / 2, nothing written, no ask
    // F_z keeps the complete pre-region setup in its interval: range/buffer
    // preparation, the ask and park, the region, and its close. Prepare all
    // throwing C++ storage before begin publishes an ask. An allocation failure
    // can then propagate without leaving lenders reserved.
    const int64_t fork_ns = now_ns();
    w.ranges_for(in,chunk_lanes);
    auto& starts=w.starts;
    const std::int64_t K = std::int64_t(starts.size()) - 1;
    auto& return_diagnostics=w.return_diagnostics; auto& work_diagnostics=w.work_diagnostics;
    auto& m_at=w.m_at; auto& plate_at=w.plate_at; auto& bullet_at=w.bullet_at;
    if (svc.begin(svc.ctx, demand) == 0) {
        // A begin() that opened no ask (admissible only once the contact window is detached at exit) falls back to the serial fused step's
        // code, never to the chunked path at one thread: volumetric preparation wrote only the
        // Evidence (nothing to history, scratch or outputs), so the Evidence is reset and the call runs run_serial_step
        // whole. Counted (unlent_refusal, gate 0).
        ++stats.unlent_refusal;
        ev = hstep::Evidence{};
        hstep::run_serial_step(in, h, s, o, ev, &w.means, &w.tbuf, &w.wbuf);
        return;
    }
    ++stats.asks;
    stats.ranges_last = K;
    std::int64_t m_total = 0, plate_total = 0, bullet_total = 0;
    bool failed = false;
    std::atomic<std::int64_t> next_return_range{0}, next_finish_range{0};
    std::atomic<uint32_t> returned_ranges{0}, phase{0}; // 0: stress return; 1: finish allowed; 2: return failed
    int64_t master_work = 0, gap_ns = 0;
    std::atomic<int64_t> gap_waits{0};
    const int team = svc.team;
    #pragma omp parallel num_threads(team)
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        if (t == 0) ++stats.forks;                    // the team-T region entered (the master's count only)
        svc.enter(svc.ctx, t);
        const bool answers = t == 0 || svc.join(svc.ctx, t) != 0;
        int64_t waits = 0;
        if (answers) {
            const int64_t w0 = t == 0 ? now_ns() : 0;
            for (std::int64_t c; (c = next_return_range.fetch_add(1, std::memory_order_relaxed)) < K;) {
                svc.item(svc.ctx, t);
                hstep::return_stress_range(in, h, s, o, w.means.data(), starts[size_t(c)], starts[size_t(c) + 1], return_diagnostics[size_t(c)]);
                if (returned_ranges.fetch_add(1u, std::memory_order_acq_rel)+1u == uint32_t(K)) futex_wake(&returned_ranges);
            }
            if (t == 0) {
                master_work += now_ns() - w0;
                const int64_t g0 = now_ns();
                phase_wait(&returned_ranges, uint32_t(K), false, waits);    // every stress-return range done
                gap_ns = now_ns() - g0;
                for (std::int64_t c = 0; c < K; ++c) hstep::combine_return_diagnostics(ev, return_diagnostics[size_t(c)]);
                failed = ev.n_fail != 0;
                if (!failed)
                    for (std::int64_t c = 0; c < K; ++c) {                 // the exclusive prefix offsets, in range order
                        m_at[size_t(c)] = m_total; plate_at[size_t(c)] = plate_total; bullet_at[size_t(c)] = bullet_total;
                        m_total += return_diagnostics[size_t(c)].m; plate_total += return_diagnostics[size_t(c)].n_plate;
                        bullet_total += return_diagnostics[size_t(c)].n_bullet;
                    }
                phase.store(failed ? 2u : 1u, std::memory_order_release);
                futex_wake(&phase);
            } else {
                phase_wait(&phase, 0u, true, waits);                // the master's combine published
            }
            if (phase.load(std::memory_order_acquire) == 1u) {
                const int64_t w1 = t == 0 ? now_ns() : 0;
                for (std::int64_t c; (c = next_finish_range.fetch_add(1, std::memory_order_relaxed)) < K;) {
                    svc.item(svc.ctx, t);
                    hstep::finish_material_range(in, h, s, o, starts[size_t(c)], starts[size_t(c) + 1], m_at[size_t(c)],
                                  plate_at[size_t(c)], bullet_at[size_t(c)], work_diagnostics[size_t(c)]);
                }
                if (t == 0) master_work += now_ns() - w1;
            }
        }
        if (waits) gap_waits.fetch_add(waits, std::memory_order_relaxed);
        svc.leave(svc.ctx, t, answers ? 1 : 0);
        if (t == 0) svc.close(svc.ctx);
    }
    stats.gap_waits += gap_waits;
    svc.end(svc.ctx, fork_ns, master_work, gap_ns, gap_waits);   // the release, before any MPI call
    if (failed) { hstep::store_failed_return_state(in, h, s, ev); return; }
    if (ev.dep_nan) ev.max_dep = NAN;
    for (std::int64_t c = 0; c < K; ++c) hstep::combine_work_diagnostics(ev, work_diagnostics[size_t(c)]);
    ev.m = m_total; ev.n_plate = plate_total; ev.n_bullet = bullet_total;
}

// Lending dispatch remains demand-gated. Only an unbound call may use the
// caller's separately authorized local team above the existing lane threshold.
inline void step(const hstep::Inputs& in, hstep::History& h, hstep::Scratch& s, hstep::Outputs& o, hstep::Evidence& ev,
                 const ServicesV1* svc, uint32_t demand, std::int64_t demand_min, std::int64_t chunk_lanes, Stats& stats,
                 int local_threads=1) {
    ++stats.updates;
    if (svc != nullptr && std::int64_t(demand) >= demand_min) {
        ++stats.chunked;
        run(in, h, s, o, ev, *svc, demand, chunk_lanes, stats);
    } else if(svc==nullptr && local_threads>1 && in.n>=1024) {
        ++stats.local_parallel;
        run_local(in,h,s,o,ev,local_threads,chunk_lanes);
    } else {
        ++stats.serial;
        auto& w=workspace();
        hstep::run_serial_step(in, h, s, o, ev, &w.means, &w.tbuf, &w.wbuf);
    }
}

}  // namespace hteam
