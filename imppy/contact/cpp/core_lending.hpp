// Node-local core lending for native contact replies and constitutive work.
// Ranks waiting in a lending window can lend their bound cores to borrower
// teams and sleep on shared futexes. The caller agrees the window's decision
// before entry. This header has no MPI calls: setup allocates the node-shared
// window, and these services use lock-free atomics and shared futexes.
// Every borrower releases its lenders before the caller resumes MPI work.
#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#endif
#include <time.h>
#include <unistd.h>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ck {
using LendThreadId=pid_t;
inline LendThreadId lend_thread_id() noexcept {
#if defined(__linux__)
    return pid_t(syscall(SYS_gettid));
#else
    return -1;
#endif
}
inline int lend_current_cpu() noexcept {
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}
inline int64_t lend_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Lending needs OMP_WAIT_POLICY=PASSIVE: an idle reply-team thread must sleep at
// once, never spin on a lent or parked core (a spinning idle thread breaks lend-only's "no extra active core"). A set
// GOMP_SPINCOUNT overrides PASSIVE's zero spin in libgomp, so it must be unset, blank or 0. policy / spincount: the
// variables as the process sees them (null: unset; libgomp reads the policy case-insensitively). "" when admitted;
// the same text as imppy/mpi/execution.py lend_wait_policy_error.
inline std::string lend_trimmed(const char* value) {
    if(!value) return "";
    const std::string raw(value);
    const size_t first=raw.find_first_not_of(" \t"),last=raw.find_last_not_of(" \t");
    return first==std::string::npos ? std::string() : raw.substr(first,last-first+1);
}
inline std::string lend_wait_policy_error(const char* policy,const char* spincount=nullptr) {
    std::string upper;
    for(char c:lend_trimmed(policy)) upper.push_back(char(std::toupper(static_cast<unsigned char>(c))));
    if(!policy || upper!="PASSIVE")
        return "core lending needs OMP_WAIT_POLICY=PASSIVE (an idle reply-team thread must sleep at once, never spin "
               "on a lent or parked core); found "+(policy ? "'"+std::string(policy)+"'" : std::string("it unset"));
    const std::string spin=lend_trimmed(spincount);
    if(!spin.empty() && spin!="0")
        return "core lending needs GOMP_SPINCOUNT unset or 0 (a set spin count overrides OMP_WAIT_POLICY=PASSIVE in "
               "libgomp); found '"+std::string(spincount)+"'";
    return "";
}
// The calling thread's CPU time (a worker's CPU time over its busy wall shows whether it had its core alone).
inline int64_t lend_thread_cpu_ns() noexcept {
    timespec t{}; if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)!=0) return 0;
    return int64_t(t.tv_sec)*1000000000+int64_t(t.tv_nsec);
}
inline void lend_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
// The floating-point environment of the thread that owns the answer: the SSE control bits of MXCSR (rounding, FTZ,
// DAZ, exception masks; not the sticky status flags) and the C rounding mode.
struct FpEnv {
    static constexpr unsigned MXCSR_CONTROL=0xFFC0u;
    unsigned mxcsr=0;
    int rounding=0;
    static FpEnv capture() noexcept {
        FpEnv e;
#if defined(__SSE__)
        e.mxcsr=_mm_getcsr()&MXCSR_CONTROL;
#endif
        e.rounding=std::fegetround();
        return e;
    }
    bool same(const FpEnv& other) const noexcept { return mxcsr==other.mxcsr && rounding==other.rounding; }
    void apply() const noexcept {
        std::fesetround(rounding);
#if defined(__SSE__)
        _mm_setcsr((_mm_getcsr()&~MXCSR_CONTROL)|mxcsr);
#endif
    }
};
constexpr int LEND_HOLDERS=256; // existing 8-bit node-rank field
constexpr int LEND_TEAM_CAPACITY=LEND_HOLDERS;
constexpr int LEND_INBOX=LEND_TEAM_CAPACITY-1;
// One cache-aligned record per node rank. Capacity follows the existing
// node-rank representation on every platform.
// Plain data is accessed through atomics in shared, unconstructed storage.
// The first cache line is the lender's (the lender word -- the lender's futex word: sequence << 10 | holder << 2 | state --
// home core, node and world rank) plus push_ns, the lender's last push time (reporting only: a joined member's start
// delay is measured from it; no protocol role). The second holds the rank's ask as a borrower: the ask word
// {sequence 24, want 8, demand 32}, the join futex word {appended bits 0-7, written bits 8-15, CLOSED bit 31}, the
// node's epoch (node rank 0's line only) and the inbox (lender node rank + 1, 0 = empty, in push order).
struct alignas(64) LendLine {
    uint32_t word;
    int32_t home_cpu;      // the rank's own logical CPU, written once at setup
    int32_t node_rank;
    int32_t world_rank;
    int64_t push_ns;       // this rank's last push as a lender, steady clock (CLOCK_MONOTONIC)
    char padding[40];
    uint64_t ask;          // {sequence 24 bits, want 8 bits, demand 32 bits: us of work, saturating}
    uint32_t join;         // the join futex word: appended | written << 8 | CLOSED << 31
    uint32_t epoch;        // node rank 0's line only: +1 at every ask opening
    uint16_t inbox[LEND_INBOX]; // lender node rank + 1, 0 = empty, in push order
};
static_assert(sizeof(LendLine)%64==0,"whole cache lines per node rank");
static_assert(offsetof(LendLine,push_ns)==16 && offsetof(LendLine,ask)==64,"the ask opens the second cache line");
static_assert(offsetof(LendLine,join)==72 && offsetof(LendLine,epoch)==76 && offsetof(LendLine,inbox)==80,
              "the second cache line's layout");
// The node window: rank 0 allocates one line per node rank plus LEND_WINDOW_SPARE bytes, and every rank aligns rank
// 0's segment base up to a 64-byte boundary (MPI_Win_allocate_shared does not promise one). A shared
// segment is mapped page-granular, so the base's offset within a page, and with it the padding, is the same in every
// process; setup_broker verifies the layout (every line carries the node rank that wrote it).
constexpr size_t LEND_WINDOW_SPARE=64;
inline size_t lend_window_bytes(int node_size) noexcept { return sizeof(LendLine)*size_t(node_size)+LEND_WINDOW_SPARE; }
inline LendLine* lend_lines_in(void* base,size_t bytes,int node_size,int* pad=nullptr) noexcept {
    const uintptr_t address=reinterpret_cast<uintptr_t>(base),shift=(64u-address%64u)%64u;
    if(pad) *pad=int(shift);
    if(!base || node_size<1 || bytes<shift+sizeof(LendLine)*size_t(node_size)) return nullptr;
    return reinterpret_cast<LendLine*>(address+shift);
}
enum : uint32_t { LEND_OWNED=0u, LEND_LENT=1u, LEND_GRANTED=2u };
constexpr int LEND_CLASSES=4;              // same CCX (shared L3), same NUMA domain, same socket, other socket
constexpr int LEND_BINS=64;                // quarter-octave microsecond bins (lend_bin)
constexpr uint32_t LEND_SEQUENCE_MASK=0x3FFFFFu;   // the lender word's 22-bit sequence, the narrower of the two fields
// Tags identify adjacent active windows, not the number of updates in a run.
// Every borrower closes and releases before posting the full completion
// horizon; a paused lender prevents that horizon's successor from completing.
// Consequently an observer cannot survive a whole tag cycle (including a
// cached reservation CAS or futex waiter). Sequence reuse follows this bounded participation horizon.
inline uint32_t lend_next_sequence(uint32_t sequence) noexcept {
    return (sequence+1u)&LEND_SEQUENCE_MASK;
}
inline uint32_t lend_state(uint32_t w) noexcept { return w&3u; }
inline uint32_t lend_holder(uint32_t w) noexcept { return (w>>2)&0xFFu; }
inline uint32_t lend_sequence(uint32_t w) noexcept { return w>>10; }
inline uint32_t lend_word(uint32_t sequence,uint32_t holder,uint32_t state) noexcept {
    return ((sequence&LEND_SEQUENCE_MASK)<<10)|((holder&0xFFu)<<2)|(state&3u);
}
inline uint32_t lend_load(const uint32_t* w) noexcept { return __atomic_load_n(w,__ATOMIC_ACQUIRE); }
inline void lend_store(uint32_t* w,uint32_t v) noexcept { __atomic_store_n(w,v,__ATOMIC_RELEASE); }
inline bool lend_cas(uint32_t* w,uint32_t& expected,uint32_t desired) noexcept {
    return __atomic_compare_exchange_n(w,&expected,desired,false,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE);
}
inline uint32_t lend_fetch_add(uint32_t* w,uint32_t v) noexcept { return __atomic_fetch_add(w,v,__ATOMIC_ACQ_REL); }
inline uint32_t lend_fetch_or(uint32_t* w,uint32_t v) noexcept { return __atomic_fetch_or(w,v,__ATOMIC_ACQ_REL); }
inline uint64_t lend_load64(const uint64_t* w) noexcept { return __atomic_load_n(w,__ATOMIC_ACQUIRE); }
inline void lend_store64(uint64_t* w,uint64_t v) noexcept { __atomic_store_n(w,v,__ATOMIC_RELEASE); }
inline bool lend_cas64(uint64_t* w,uint64_t& expected,uint64_t desired) noexcept {
    return __atomic_compare_exchange_n(w,&expected,desired,false,__ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE);
}
inline uint64_t lend_exchange64(uint64_t* w,uint64_t v) noexcept { return __atomic_exchange_n(w,v,__ATOMIC_ACQ_REL); }
inline uint16_t lend_load16(const uint16_t* w) noexcept { return __atomic_load_n(w,__ATOMIC_ACQUIRE); }
inline void lend_store16(uint16_t* w,uint16_t v) noexcept { __atomic_store_n(w,v,__ATOMIC_RELEASE); }
// the ask word: want = 0 means no open ask; a closed ask is {sequence, 0, 0}
constexpr uint32_t ASK_SEQUENCE_MASK=0xFFFFFFu;
constexpr uint64_t ASK_ONE_WANT=uint64_t(1)<<32;
inline uint64_t ask_word(uint32_t sequence,uint32_t want,uint32_t demand) noexcept {
    return (uint64_t(sequence&ASK_SEQUENCE_MASK)<<40)|(uint64_t(want&0xFFu)<<32)|uint64_t(demand);
}
inline uint32_t ask_sequence(uint64_t a) noexcept { return uint32_t(a>>40)&ASK_SEQUENCE_MASK; }
inline uint32_t ask_want(uint64_t a) noexcept { return uint32_t(a>>32)&0xFFu; }
inline uint32_t ask_demand(uint64_t a) noexcept { return uint32_t(a&0xFFFFFFFFu); }
// the join word
constexpr uint32_t JOIN_CLOSED=1u<<31;
constexpr uint32_t JOIN_WRITTEN_ONE=1u<<8;
inline uint32_t join_appended(uint32_t j) noexcept { return j&0xFFu; }
inline uint32_t join_written(uint32_t j) noexcept { return (j>>8)&0xFFu; }
// Bit zero serves the borrower. Linux's remaining 31 notification bits can
// serve several members each: every wake broadcasts to that bit's waiters,
// and each member rechecks its own inbox slot. The expected-value futex wait
// prevents a missed notification between checking the slot and sleeping.
inline uint32_t lend_member_mask(int member) noexcept {
    return uint32_t(1) << (1u+(unsigned(member)-1u)%31u);
}
// Shared (not private) futex operations: the words live in a mapping shared between processes.
inline std::int64_t lend_futex_wait(uint32_t* w,uint32_t expected,int64_t timeout_ns) noexcept {
#if defined(__linux__)
    timespec t{time_t(timeout_ns/1000000000),std::int64_t(timeout_ns%1000000000)};
    return syscall(SYS_futex,w,FUTEX_WAIT,expected,&t,nullptr,0);
#else
    (void)w;(void)expected;(void)timeout_ns;errno=ENOTSUP;return -1;
#endif
}
inline void lend_futex_wake(uint32_t* w) noexcept {
#if defined(__linux__)
    syscall(SYS_futex,w,FUTEX_WAKE,1,nullptr,nullptr,0);
#else
    (void)w;
#endif
}
// FUTEX_WAIT_BITSET sleeps only while *w == expected and wakes only for a FUTEX_WAKE_BITSET whose bits meet its
// own; its timeout is ABSOLUTE on CLOCK_MONOTONIC.
inline std::int64_t lend_join_wait(uint32_t* w,uint32_t expected,int member,int64_t timeout_ns) noexcept {
#if defined(__linux__)
    const uint32_t bits=member ? lend_member_mask(member) : 1u;
    timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);
    const int64_t end=int64_t(t.tv_sec)*1000000000+int64_t(t.tv_nsec)+timeout_ns;
    t.tv_sec=time_t(end/1000000000); t.tv_nsec=std::int64_t(end%1000000000);
    return syscall(SYS_futex,w,FUTEX_WAIT_BITSET,expected,&t,nullptr,bits);
#else
    (void)w;(void)expected;(void)member;(void)timeout_ns;errno=ENOTSUP;return -1;
#endif
}
inline void lend_join_wake(uint32_t* w,int member) noexcept {
#if defined(__linux__)
    const uint32_t bits=member ? lend_member_mask(member)|1u : 1u;
    syscall(SYS_futex,w,FUTEX_WAKE_BITSET,INT_MAX,nullptr,nullptr,bits);
#else
    (void)w;(void)member;
#endif
}
inline void lend_join_close(uint32_t* w) noexcept {
#if defined(__linux__)
    syscall(SYS_futex,w,FUTEX_WAKE_BITSET,INT_MAX,nullptr,nullptr,~1u);
#else
    (void)w;
#endif
}
// Bin 4e+f holds whole microseconds in [2^e (1+f/4), 2^e (1+(f+1)/4)) (e >= 2; below 4 us the integer
// microseconds 1, 2, 3 fall in bins 0, 4, 6), bin 0 also below 1 us; bin 63
// holds everything from 1.75*2^15 us (57.344 ms). Quantiles within ordinary
// bins are resolved to a factor of at most 1.25; the last bin is open-ended.
inline int lend_bin(int64_t ns) noexcept {
    const uint64_t us=ns>0 ? uint64_t(ns/1000) : 0u;
    if(us<1) return 0;
    const int e=63-__builtin_clzll(us);
    const int f=e>=2 ? int((us>>(e-2))&3u) : e==1 ? int((us&1u)<<1) : 0;
    return std::min(LEND_BINS-1,4*e+f);
}
// Cumulative per-process counters, exported beside (never inside) the compared MPI call counts.
struct LendCounters {
    // lender side (every rank of a lending window)
    int64_t lend_windows=0;          // lending reply-count exchanges this rank entered
    int64_t tests=0;                 // MPI_Test calls of those exchanges
    int64_t lent_windows=0;          // windows in which this rank's core was granted at least once
    int64_t sleeps=0,sleep_ns=0;     // futex waits while granted, and their time
    int64_t sleep_timeouts=0;        // safety timeouts of those waits (the core still granted)
    int64_t reclaim_violations=0;    // the exchange completed while the core was still granted (gate 0)
    int64_t offer_anomalies=0;       // the word was not OWNED at the offer (gate 0)
    int64_t sequence_wraps=0;        // observed cyclic tag rollovers; not a protocol anomaly
    int64_t scans=0;                 // scans of the open asks (an epoch change or a release)
    int64_t stale_skips=0;           // open asks of another window sequence met by a scan (never reserved)
    int64_t pushes=0,raced=0;        // successful reservations; reservation CASes that lost
    int64_t appends=0;               // completed appends (slot, entry, written increment, wake)
    int64_t inbox_overflow=0;        // an append beyond the participant storage
    // borrower side (the asking rank)
    int64_t requests=0;              // asks opened (one region each)
    int64_t requested=0;             // the wants asked (team - 1 per ask)
    int64_t regions=0;               // asked regions completed
    int64_t regions_joined=0;        // regions with at least one joined member (peak team >= 2)
    int64_t regions_full=0;          // regions in which every member joined (peak team = team)
    int64_t regions_short=0;         // regions whose reservations at the close were fewer than the want
    int64_t reserved=0;              // reservations made before the closes (sum of R)
    int64_t granted=0;               // members that joined (the peak grants' sum)
    int64_t released=0;              // inbox lenders released (gate: = reserved, summed over the node)
    int64_t joins_declined_at_close=0;   // members assigned but not joined when the region closed
    int64_t zero_item_joins=0;       // joined members that ran no item (a grant / release, no work)
    int64_t zero_slots_taken=0;      // a member that proceeded with an empty or invalid entry (gate 0)
    int64_t slot_spins=0;            // members that met a transient zero entry and waited it out (reported)
    int64_t join_wait_timeouts_lost=0;   // a join wait's safety re-check found its condition true (gate 0)
    int64_t join_wait_timeouts_slow=0;   // ... found it still false: a slow event (reported)
    int64_t close_waits_long=0;      // close waits that left the spin (reported)
    int64_t zero_at_release=0;       // an entry below R still 0 at the release (gate 0)
    int64_t late_appends=0;          // the join word or the inbox found dirty at an ask opening (gate 0)
    int64_t stale_pushes=0;          // a released lender whose word carried another window's sequence (gate 0)
    int64_t grants_by_class[LEND_CLASSES]={};   // joined members by the locality class of their lender
    int64_t release_anomalies=0;     // a release found the word not granted to this rank (gate 0)
    int64_t pin_calls=0,pin_failures=0;
    int64_t master_pins=0,master_pin_failures=0;   // the master's migrations of joining members (reported;
                                                    // a failed one leaves the member's self-pin, which pin_failures gates)
    int64_t items=0,items_ungranted=0;            // items answered in asked regions; by a member beyond R (gate 0)
    int64_t granted_entries=0,ungranted_entries=0;  // member entries that joined / never joined
    int64_t cpu_mismatch=0;          // a joined member's first item not on its lender's core (gate 0)
    int64_t wake_off_home=0;         // a member found off the borrower's core at its region entry and not on the
                                     // core the master had migrated it to (gate 0)
    int64_t wake_on_target=0;        // a member entering on its lender's core: migrated before its entry (reported)
    int64_t tid_mismatch=0;          // a worker thread that is not the recorded pool thread (pool re-created)
    int64_t fp_mismatch=0;           // a worker floating-point environment differing from the master's (gate 0)
    int64_t region_ns=0;             // asked regions' wall, construct to the end of the team
    // Joined members: busy wall and CPU time from join to the end of their item loop.
    int64_t worker_busy_ns=0,worker_cpu_ns=0;
    int64_t main_off_core=0;         // a main thread found off its own core (after a region, after a reclaim; gate 0)
    int64_t work_ns=0,work_windows=0;    // the lending windows' summed item work (the demand) and their count
    int64_t start_count[LEND_CLASSES]={},start_ns_sum[LEND_CLASSES]={},start_ns_max[LEND_CLASSES]={};
    int64_t start_regions[LEND_CLASSES]={};          // regions with at least one joined member of the class
    int64_t start_bins[LEND_CLASSES][LEND_BINS]={};   // joined members' start delay, their lender's push to first item
    int64_t ramp_first_bins[LEND_BINS]={};   // the ask to the first joined member's first item, per joined region
    int64_t ramp_full_bins[LEND_BINS]={};    // the ask to the last member's first item, per full region (r)
    // this mechanism offered or asked while the rank's word of the other mechanism was not OWNED (gate 0); kept
    // out of scalars() so contact lending's exported record keeps its keys (exported by the constitutive lending record only)
    int64_t cross_mechanism_anomalies=0;
    std::vector<std::pair<std::string,int64_t>> scalars() const {
        std::vector<std::pair<std::string,int64_t>> out{
            {"lend_windows",lend_windows},{"tests",tests},{"lent_windows",lent_windows},{"sleeps",sleeps},
            {"sleep_ns",sleep_ns},{"sleep_timeouts",sleep_timeouts},{"reclaim_violations",reclaim_violations},
            {"offer_anomalies",offer_anomalies},{"sequence_wraps",sequence_wraps},{"scans",scans},
            {"stale_skips",stale_skips},{"pushes",pushes},{"raced",raced},{"appends",appends},
            {"inbox_overflow",inbox_overflow},{"requests",requests},{"requested",requested},{"regions",regions},
            {"regions_joined",regions_joined},{"regions_full",regions_full},{"regions_short",regions_short},
            {"reserved",reserved},{"granted",granted},{"released",released},
            {"joins_declined_at_close",joins_declined_at_close},{"zero_item_joins",zero_item_joins},
            {"zero_slots_taken",zero_slots_taken},{"slot_spins",slot_spins},
            {"join_wait_timeouts_lost",join_wait_timeouts_lost},{"join_wait_timeouts_slow",join_wait_timeouts_slow},
            {"close_waits_long",close_waits_long},{"zero_at_release",zero_at_release},{"late_appends",late_appends},
            {"stale_pushes",stale_pushes},{"release_anomalies",release_anomalies},{"pin_calls",pin_calls},
            {"pin_failures",pin_failures},{"master_pins",master_pins},{"master_pin_failures",master_pin_failures},{"items",items},{"items_ungranted",items_ungranted},
            {"granted_entries",granted_entries},{"ungranted_entries",ungranted_entries},{"cpu_mismatch",cpu_mismatch},
            {"wake_off_home",wake_off_home},{"wake_on_target",wake_on_target},{"tid_mismatch",tid_mismatch},{"fp_mismatch",fp_mismatch},
            {"region_ns",region_ns},{"worker_busy_ns",worker_busy_ns},{"worker_cpu_ns",worker_cpu_ns},
            {"main_off_core",main_off_core},{"work_ns",work_ns},{"work_windows",work_windows}};
        return out;
    }
};
// A started nonblocking count exchange (the adapter's MPI_Ialltoall): test() is MPI_Test.
struct PendingCounts {
    virtual ~PendingCounts()=default;
    virtual bool test()=0;
};
// The lending services the reply protocol uses. Every method runs on the main thread except the worker hooks,
// which run inside the region and touch only their own thread's slot. None throws.
class CoreLending {
public:
    virtual ~CoreLending()=default;
    virtual int team_max() const noexcept=0;
    // borrower, before the construct: open this window's ask and park every member on the own core
    virtual void open_ask() noexcept=0;
    virtual void prepare_team() noexcept=0;
    // inside the region: every thread at entry; a member's join (true: joined, pinned onto its lender's core); every
    // item; the end of a thread's item loop (answered: it ran its loop); the master's close after its items
    virtual void worker_enter(int thread,const FpEnv& fp,int64_t fork_ns) noexcept=0;
    virtual bool member_join(int thread) noexcept=0;
    virtual void worker_item(int thread) noexcept=0;
    virtual void worker_leave(int thread,bool answered) noexcept=0;
    virtual void close_ask() noexcept=0;
    // after every region of a lending-enabled reply (serial or parallel): the window's work (the next demand) and,
    // for an asked region, its accounting; then, for an asked region, the release before any MPI call
    virtual void region_done(bool lend_window,bool parallel,int64_t fork_ns) noexcept=0;
    virtual void release() noexcept=0;
    virtual void lend(PendingCounts& pending) noexcept=0;            // every rank of a lending window
    LendCounters counters;
};

// The CPU topology classes of the node (sysfs; missing entries give the farthest class).
struct CpuPlace { int l3=-1,numa=-1,package=-1; };
inline int lend_read_int(const std::string& path) {
    std::ifstream in(path); std::int64_t value=-1; if(!(in>>value)) return -1; return int(value);
}
inline int lend_first_cpu(const std::string& path) {
    std::ifstream in(path); std::string text; if(!std::getline(in,text)) return -1;
    int value=-1; if(std::sscanf(text.c_str(),"%d",&value)!=1) return -1; return value;
}
inline CpuPlace lend_cpu_place(int cpu) {
    CpuPlace p;
    const std::string base="/sys/devices/system/cpu/cpu"+std::to_string(cpu);
    for(int index=0;index<8;++index) {
        const std::string cache=base+"/cache/index"+std::to_string(index);
        if(lend_read_int(cache+"/level")==3) { p.l3=lend_first_cpu(cache+"/shared_cpu_list"); break; }
    }
    p.package=lend_read_int(base+"/topology/physical_package_id");
    if(DIR* d=opendir(base.c_str())) {
        while(dirent* e=readdir(d)) {
            int node=-1; char tail=0;
            if(std::sscanf(e->d_name,"node%d%c",&node,&tail)==1) { p.numa=node; break; }
        }
        closedir(d);
    }
    return p;
}
inline int lend_locality(const CpuPlace& a,const CpuPlace& b) noexcept {
    if(a.l3>=0 && a.l3==b.l3 && a.package==b.package) return 0;
    if(a.numa>=0 && a.numa==b.numa) return 1;
    if(a.package>=0 && a.package==b.package) return 2;
    return LEND_CLASSES-1;
}

// The node-shared broker over the lines plus this process's fixed libgomp team.
class NodeLending final:public CoreLending {
public:
    struct alignas(64) Slot {
        int64_t entry_ns=-1;          // region entry (the fork's wake)
        int64_t wall0=0,cpu0=0;       // busy from here: the master's entry, a member's join
        int64_t busy_ns=0,cpu_ns=0;   // its item loop's wall and CPU time
        int64_t first_ns=-1;          // its first item (steady clock)
        int64_t push_ns=-1;           // its lender's push (steady clock)
        int entry_cpu=-1,first_cpu=-1,lender=-1;
        LendThreadId tid=0;
        int items=0,fp=0,entered=0,joined=0,declined=0,zero_slot=0,spun=0,lost=0,slow=0,pins=0,pin_failures=0;
        int target=-1;                //  the core the master migrated this member to (atomic, stored before the call)
    };
private:
    LendLine* lines=nullptr;
    int rank=-1,size=0,home=-1,team=1;
    int64_t sleep_timeout_ns=50000000;     // a safety bound on one lender futex wait; the wait resumes while granted
    int64_t join_wait_bound_ns=1000000000; //  a join wait's safety bound: 1 s, it only re-checks
    int64_t close_spin_ns=3000;            // the close's spin before its futex wait
    int slot_spin_limit=200;               // a member's pauses on a zero entry before its futex wait
    std::vector<int> order,klass;          // other node ranks by locality from the home core; class per node rank
    // The pool record: the pool thread of each team index (0: the master) and where each member is pinned (inside a
    // region the master and the member both write it, the same value: __atomic accesses, pinned_of / pin_as).
    // SHARED by every NodeLending of the process (share_team): contact lending's and the constitutive window's drive the same libgomp
    // pool threads, so there is ONE pin record per thread and either one's prepare_team re-pins a member the other
    // left on a lender's core.
    struct TeamPins { std::vector<LendThreadId> tids; std::vector<int> pinned; };
    std::shared_ptr<TeamPins> pins=std::make_shared<TeamPins>();
    const LendLine* sibling=nullptr;       // the other mechanism's lines: this rank's word there must be OWNED
    int migrated_upto=0;                   //  the last slot the master has looked at in this region (master only)
    std::vector<Slot> slots;
    // this window's ask (the borrower's process-local state)
    bool asked=false,closed=false;
    uint32_t ask_seq=0;
    int reserved_now=0;
    int64_t ask_ns=0;
    uint32_t prev_work_us=0;               // the previous lending window's summed item work: the next demand
    static bool pin(LendThreadId tid,int cpu) noexcept {
#if defined(__linux__)
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu,&set);
        return sched_setaffinity(tid,sizeof(set),&set)==0;
#else
        (void)tid;(void)cpu;return false;
#endif
    }
    int pinned_of(int t) const noexcept { return __atomic_load_n(&pins->pinned[size_t(t)],__ATOMIC_RELAXED); }
    void pin_as(int t,int cpu) noexcept { __atomic_store_n(&pins->pinned[size_t(t)],cpu,__ATOMIC_RELAXED); }
    // the other mechanism's word of this rank, which must be OWNED whenever this mechanism offers or asks (the
    // contact and the constitutive windows never overlap in time); a violation is counted, gate 0
    void check_sibling() noexcept {
        if(sibling && lend_state(lend_load(&sibling[rank].word))!=LEND_OWNED) ++counters.cross_mechanism_anomalies;
    }
public:
    NodeLending(LendLine* shared,int node_rank,int node_size,int team_max)
        :lines(shared),rank(node_rank),size(node_size),team(team_max) {}
    int team_max() const noexcept override { return team; }
    int home_cpu() const noexcept { return home; }
    int node_rank() const noexcept { return rank; }
    int node_size() const noexcept { return size; }
    LendLine* line(int r) const noexcept { return lines && r>=0 && r<size ? &lines[r] : nullptr; }
    const std::vector<int>& lender_order() const noexcept { return order; }
    int locality_of(int node) const noexcept { return node>=0 && size_t(node)<klass.size() ? klass[size_t(node)] : LEND_CLASSES-1; }
    void set_sleep_timeout(int64_t ns) noexcept { sleep_timeout_ns=ns; }
    void set_join_wait_bound(int64_t ns) noexcept { join_wait_bound_ns=ns; }
    void set_close_spin(int64_t ns) noexcept { close_spin_ns=ns; }
    void set_slot_spins(int n) noexcept { slot_spin_limit=n; }
    void detach() noexcept { lines=nullptr; }
    // (witnesses) the recorded pool threads, the members' current cores, the last region's slots, this window's ask
    const std::vector<LendThreadId>& team_tids() const noexcept { return pins->tids; }
    const std::vector<int>& pinned_cores() const noexcept { return pins->pinned; }
    // Share another NodeLending's pool record (its setup_team recorded the pool threads): call after this one's
    // setup_broker. The two must drive the same team. Returns a refusal reason or "".
    std::string share_team(const NodeLending& other) {
        if(other.team!=team) return "core lending: the constitutive window's team differs from the contact team";
        if(other.pins->tids.size()!=size_t(team)) return "core lending: the contact team's pool record is not set up";
        pins=other.pins;
        return "";
    }
    // After share_team, on the thread that runs the regions: one setup region of the team
    // records the pool threads per team index; they must equal the shared record (the contact team's setup_team), else
    // a refusal reason. No pinning, no MPI.
    std::string verify_team() {
#ifdef _OPENMP
        std::vector<LendThreadId> seen(size_t(team),0);
        int observed=0;
        #pragma omp parallel num_threads(team)
        {
            const int t=omp_get_thread_num();
            if(t==0) observed=omp_get_num_threads();
            if(t<team) seen[size_t(t)]=lend_thread_id();
        }
        if(observed!=team) return "core lending: the constitutive window's setup region got a team of "+
                                  std::to_string(observed)+", not "+std::to_string(team);
        for(int t=0;t<team;++t)
            if(seen[size_t(t)]!=pins->tids[size_t(t)])
                return "core lending: the constitutive window's pool thread "+std::to_string(t)+
                       " is not the contact team's (pool re-created between the two setups)";
        return "";
#else
        return "core lending needs OpenMP";
#endif
    }
    // the process's thread count (/proc/self/task entries): the docked pool witness, at setup and at the record
    static int process_threads() noexcept {
        int count=0;
        if(DIR* d=opendir("/proc/self/task")) {
            while(dirent* e=readdir(d)) if(e->d_name[0]!='.') ++count;
            closedir(d);
        }
        return count;
    }
    void set_sibling(const LendLine* other_lines) noexcept { sibling=other_lines; }
    const std::vector<Slot>& region_slots() const noexcept { return slots; }
    bool ask_open() const noexcept { return asked; }
    uint32_t ask_sequence_now() const noexcept { return ask_seq; }
    int reservations() const noexcept { return reserved_now; }
    uint32_t demand_us() const noexcept { return prev_work_us; }
    // Every rank, after its own line was published and a node barrier: the topology order of the lenders and the
    // fixed team (a warm-up region of team_max threads records the pool threads, which are then pinned home).
    // Returns a refusal reason or "".
    std::string setup() {
        auto reason=setup_broker();
        return reason.empty() ? setup_team() : reason;
    }
    // The broker half: the lines' validity and the lenders' locality order (no thread, no pinning).
    std::string setup_broker() {
#if !defined(__linux__)
        return "core lending requires Linux CPU affinity; select parallel.lending.contact=off";
#endif
        if(!lines || rank<0 || rank>=size) return "core lending: invalid node window";
        if(size>LEND_HOLDERS) return "core lending: "+std::to_string(size)+" node ranks exceed the holder field ("+std::to_string(LEND_HOLDERS)+")";
        if(team<2) return "core lending needs parallel.contact_reply_threads >= 2";
        if(team>LEND_TEAM_CAPACITY) return "core lending: reply team exceeds the supported participant capacity ("+
                                           std::to_string(LEND_TEAM_CAPACITY)+")";
        for(int r=0;r<size;++r) (void)lend_load(&lines[r].word);   // acquire: the setup barrier published the lines
        home=lines[rank].home_cpu;
        if(home<0) return "core lending: rank "+std::to_string(rank)+" has no single home logical CPU";
        std::vector<CpuPlace> places(static_cast<size_t>(size));
        for(int r=0;r<size;++r) {
            if(lines[r].node_rank!=r)
                return "core lending: node rank "+std::to_string(r)+"'s line is not where its rank wrote it (window layout)";
            if(lines[r].home_cpu<0) return "core lending: node rank "+std::to_string(r)+" is not bound to one logical CPU";
            for(int q=0;q<r;++q) if(lines[q].home_cpu==lines[r].home_cpu)
                return "core lending: node ranks "+std::to_string(q)+" and "+std::to_string(r)+" share logical CPU "+std::to_string(lines[r].home_cpu);
            places[size_t(r)]=lend_cpu_place(lines[r].home_cpu);
        }
        klass.assign(size_t(size),LEND_CLASSES-1);
        for(int r=0;r<size;++r) klass[size_t(r)]=lend_locality(places[size_t(rank)],places[size_t(r)]);
        order.clear();
        for(int r=0;r<size;++r) if(r!=rank) order.push_back(r);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
            const int da=std::abs(lines[a].home_cpu-home),db=std::abs(lines[b].home_cpu-home);
            return klass[size_t(a)]!=klass[size_t(b)] ? klass[size_t(a)]<klass[size_t(b)] : da!=db ? da<db : a<b;
        });
        pins->tids.assign(size_t(team),0); pins->pinned.assign(size_t(team),-1);
        slots.assign(size_t(team),Slot{});
        return "";
    }
    // The team half: called on the thread that runs the reply regions (the main thread).
    std::string setup_team() {
        auto& tids=pins->tids;
#ifdef _OPENMP
        int observed=0;
        #pragma omp parallel num_threads(team)
        {
            const int t=omp_get_thread_num();
            if(t==0) observed=omp_get_num_threads();
            if(t<team) tids[size_t(t)]=lend_thread_id();
        }
        if(observed!=team) return "core lending: the OpenMP runtime gave a team of "+std::to_string(observed)+", not "+std::to_string(team);
#else
        return "core lending needs OpenMP";
#endif
        for(int t=0;t<team;++t) {
            if(!tids[size_t(t)]) return "core lending: a pool thread did not report";
            for(int q=0;q<t;++q) if(tids[size_t(q)]==tids[size_t(t)]) return "core lending: pool threads are not distinct";
        }
        for(int t=1;t<team;++t) {
            if(!pin(tids[size_t(t)],home)) return "core lending: cannot pin pool thread "+std::to_string(t)+" to core "+std::to_string(home);
            pin_as(t,home);
        }
        return "";
    }
    // ---- borrower
    // Open this window's ask. Fail-closed hygiene first: the join word and the inbox are clean between
    // windows (a late append shows here, is counted and its core given back). The window sequence is the own offer
    // count + 1: every rank enters every lending window's exchange once, so it equals the sequence each lender sets at
    // its offer of this window. demand_us: the previous lending window's work (open_ask() passes it).
    void open_ask() noexcept override { open_ask_with(prev_work_us); }
    void open_ask_with(uint32_t demand_us) noexcept {
        if(!lines) return;
        LendLine& own=lines[rank];
        bool dirty=lend_load(&own.join)!=0u;
        for(int s=0;s<team-1;++s) {
            const uint16_t e=lend_load16(&own.inbox[s]);
            if(e==0) continue;
            dirty=true;
            release_lender(int(e)-1,false);
            lend_store16(&own.inbox[s],uint16_t(0));
        }
        if(dirty) { ++counters.late_appends; lend_store(&own.join,0u); }
        check_sibling();
        ask_seq=lend_next_sequence(lend_sequence(lend_load(&own.word)));
        asked=true; closed=false; reserved_now=0; migrated_upto=0;
        ++counters.requests; counters.requested+=team-1;
        ask_ns=lend_now_ns();
        lend_store64(&own.ask,ask_word(ask_seq,uint32_t(team-1),demand_us));
        lend_fetch_add(&lines[0].epoch,1u);
    }
    // Before the fork every member is parked home, pin-once (a member that joined a lender in the
    // previous region is re-pinned here).
    void prepare_team() noexcept override {
        for(int t=0;t<team;++t) slots[size_t(t)]=Slot{};
        for(int t=1;t<team;++t) {
            if(pinned_of(t)==home) continue;
            if(pin(pins->tids[size_t(t)],home)) { pin_as(t,home); ++counters.pin_calls; }
            else { pin_as(t,-1); ++counters.pin_failures; }
        }
    }
    void worker_enter(int t,const FpEnv& fp,int64_t) noexcept override {
        if(t<0 || t>=team) return;
        Slot& s=slots[size_t(t)];
        if(t==0) { s=Slot{}; s.wall0=lend_now_ns(); return; }    // the master answers at once: busy from here
        s.entry_ns=lend_now_ns();
        s.entry_cpu=lend_current_cpu();
        s.tid=lend_thread_id();
        s.entered=1;
        if(s.tid!=pins->tids[size_t(t)] && pin(s.tid,home)) pin_as(t,home);   // a re-created pool thread parks itself
        if(!FpEnv::capture().same(fp)) { fp.apply(); ++s.fp; }
    }
    // A member waits inside the region until a lender's push assigns it slot t or the region closes.
    // Returns true when joined: pinned onto that lender's core, its busy clocks started. Composed of the member
    // primitives below, sharing the same atomic word protocol.
    bool member_join(int t) noexcept override {
        if(!lines || t<1 || t>=team || !asked) return false;
        int spins=0,lender=-1;
        for(;;) {
            uint32_t v=0;
            const int found=member_poll(t,v,lender);
            if(found==MEMBER_ENTRY) return member_attach(t,lender);
            if(found==MEMBER_EXIT) return false;
            if(found==MEMBER_TRANSIENT && spins<slot_spin_limit) { ++spins; lend_pause(); continue; }
            member_sleep(t,v);              //  the awaited event changes the word first: no lost wake-up
        }
    }
    // One look at the join word: MEMBER_ENTRY (slot t's entry is stored: lender set), MEMBER_TRANSIENT (slot t is
    // taken, its entry not yet stored: a transient 0, waited out), MEMBER_WAIT (not assigned yet), MEMBER_EXIT (the
    // region closed before this member joined). v: the word read, the expected value of a following member_sleep.
    enum : int { MEMBER_EXIT=-1, MEMBER_WAIT=0, MEMBER_ENTRY=1, MEMBER_TRANSIENT=2 };
    int member_poll(int t,uint32_t& v,int& lender) noexcept {
        Slot& s=slots[size_t(t)];
        LendLine& own=lines[rank];
        v=lend_load(&own.join);
        if(int(join_appended(v))>=t) {                      // slot t is taken: its entry is, or will be, stored
            const uint16_t e=lend_load16(&own.inbox[t-1]);
            if(e!=0) { lender=int(e)-1; return MEMBER_ENTRY; }
            if(v&JOIN_CLOSED) { s.declined=1; return MEMBER_EXIT; }   // assigned but closed before it joined
            s.spun=1;                                        // a transient 0, waited out: not a zero slot taken
            return MEMBER_TRANSIENT;
        }
        return (v&JOIN_CLOSED) ? MEMBER_EXIT : MEMBER_WAIT;  // never assigned / not yet
    }
    // the member's futex wait: the value it read as the expected value (a stale value returns at once); the
    // safety bound's re-check counted by its finding (lost: the awaited condition already true; slow: still false).
    void member_sleep(int t,uint32_t v) noexcept {
        Slot& s=slots[size_t(t)];
        LendLine& own=lines[rank];
        const std::int64_t rc=lend_join_wait(&own.join,v,t,join_wait_bound_ns);
        if(rc!=0 && errno==ETIMEDOUT) {
            const uint32_t now=lend_load(&own.join);
            const bool met=(now&JOIN_CLOSED)!=0u || (int(join_appended(now))>=t && lend_load16(&own.inbox[t-1])!=0);
            if(met) ++s.lost; else ++s.slow;
        }
    }
    // The join: a valid entry, the region still open (a member that wakes to a closed region does not pin), the
    // member pinned onto its lender's core, its clocks started. false: did not join.
    bool member_attach(int t,int lender) noexcept {
        Slot& s=slots[size_t(t)];
        LendLine& own=lines[rank];
        if(lender<0 || lender>=size || lender==rank) { s.zero_slot=1; return false; }   // an invalid entry (gate 0)
        if(lend_load(&own.join)&JOIN_CLOSED) { s.declined=1; return false; }
        const int core=lines[lender].home_cpu;
        // the master has usually moved this member already; the self-pin is the idempotent fallback (its own
        // slot's counts): only when it is not running on its target core
        if(lend_current_cpu()!=core) {
            if(pin(0,core)) { pin_as(t,core); ++s.pins; }
            else { pin_as(t,-1); ++s.pin_failures; }
        } else pin_as(t,core);
        s.lender=lender; __atomic_store_n(&s.joined,1,__ATOMIC_RELEASE);   // publish completed join to the lender
        s.push_ns=__atomic_load_n(&lines[lender].push_ns,__ATOMIC_RELAXED);
        s.wall0=lend_now_ns(); s.cpu0=lend_thread_cpu_ns();
        return true;
    }
    // Every item claim: the master first moves the joining members, then the item is recorded.
    void worker_item(int t) noexcept override {
        if(t==0) migrate_joiners();
        record_item(t);
    }
    void record_item(int t) noexcept {
        if(t<0 || t>=team) return;
        Slot& s=slots[size_t(t)];
        if(s.items++==0 && t>0) { s.first_ns=lend_now_ns(); s.first_cpu=lend_current_cpu(); }
    }
    //   The master, at an item claim of an open ask: for every slot appended since its last look
    // whose entry is stored, the member's affinity set to its lender's core (one call per joining member, a thread of
    // this process). A transient 0 (the lender between its slot and its entry) is looked at again at the next claim.
    void migrate_joiners() noexcept {
        if(!lines || !asked || closed) return;
        LendLine& own=lines[rank];
        const int appended=std::min(int(join_appended(lend_load(&own.join))),std::min(team-1,LEND_INBOX));
        while(migrated_upto<appended) {
            const int i=migrated_upto+1;
            const uint16_t e=lend_load16(&own.inbox[i-1]);
            if(e==0) break;
            migrated_upto=i;
            const int lender=int(e)-1;
            if(lender<0 || lender>=size || lender==rank) continue;   // an invalid entry: the member counts it
            const int core=lines[lender].home_cpu;
            __atomic_store_n(&slots[size_t(i)].target,core,__ATOMIC_RELEASE);   // before the call: the entry check
            if(pin(pins->tids[size_t(i)],core)) { pin_as(i,core); ++counters.master_pins; }
            else ++counters.master_pin_failures;                      // the member's self-pin remains
        }
    }
    void worker_leave(int t,bool answered) noexcept override {
        if(t<0 || t>=team || !answered) return;
        Slot& s=slots[size_t(t)];
        s.busy_ns=lend_now_ns()-s.wall0;
        if(t>0) s.cpu_ns=lend_thread_cpu_ns()-s.cpu0;
    }
    // The master, inside the region after its own items: one exchange closes the ask and learns the R
    // reservations made; CLOSED in the join word, every member woken; then the wait until written >= R. Outside a
    // region (an exit before it) release() calls it too. A second call is a no-op.
    void close_ask() noexcept override {
        if(!lines || !asked || closed) return;
        close_wait(close_exchange());
    }
    // One exchange closes the ask and learns the R reservations made;  CLOSED in the join word (the close changes
    // the futex word before its wake), every member woken. Returns R.
    int close_exchange() noexcept {
        LendLine& own=lines[rank];
        const uint64_t old=lend_exchange64(&own.ask,ask_word(ask_seq,0u,0u));
        reserved_now=(team-1)-int(ask_want(old));
        closed=true;
        lend_fetch_or(&own.join,JOIN_CLOSED);
        lend_join_close(&own.join);                        // every member
        return reserved_now;
    }
    // until every reservation made before the close has taken its slot AND stored its entry: written >= R
    // (each written increment follows its own entry's release store, and written <= appended <= R after the close).
    // Never proceeds on a timeout: a timed wait only re-checks, counted by what the re-check finds.
    void close_wait(int R) noexcept {
        const int64_t t0=lend_now_ns();
        bool long_wait=false;
        for(;;) {
            uint32_t v=0;
            if(close_ready(R,v)) break;
            if(lend_now_ns()-t0<close_spin_ns) { lend_pause(); continue; }
            long_wait=true;
            close_sleep(R,v);
        }
        if(long_wait) ++counters.close_waits_long;
    }
    bool close_ready(int R,uint32_t& v) const noexcept {
        v=lend_load(&lines[rank].join);
        return int(join_written(v))>=R;
    }
    void close_sleep(int R,uint32_t v) noexcept {
        LendLine& own=lines[rank];
        const std::int64_t rc=lend_join_wait(&own.join,v,0,join_wait_bound_ns);
        if(rc!=0 && errno==ETIMEDOUT) {
            if(int(join_written(lend_load(&own.join)))>=R) ++counters.join_wait_timeouts_lost;
            else ++counters.join_wait_timeouts_slow;
        }
    }
    void region_done(bool lend_window,bool parallel,int64_t fork_ns) noexcept override {
        const int64_t now=lend_now_ns();
        int64_t work=slots[0].busy_ns;
        if(parallel) for(int t=1;t<team;++t) if(slots[size_t(t)].joined) work+=slots[size_t(t)].busy_ns;
        if(lend_window) {   //  the next ask's demand: this lending window's summed item work, us, saturating
            prev_work_us=uint32_t(std::min<int64_t>(std::max<int64_t>(work,0)/1000,int64_t(UINT32_MAX)));
            counters.work_ns+=work; ++counters.work_windows;
        }
        if(home>=0 && lend_current_cpu()!=home) ++counters.main_off_core;
        if(!asked) return;
        ++counters.regions; counters.region_ns+=now-fork_ns;
        counters.reserved+=reserved_now;
        if(reserved_now<team-1) ++counters.regions_short;
        counters.items+=slots[0].items;
        int joined=0;
        int64_t first=INT64_MAX,last=-1;
        bool classes_seen[LEND_CLASSES]={};
        if(parallel) for(int t=1;t<team;++t) {
            Slot& s=slots[size_t(t)];
            counters.items+=s.items; counters.fp_mismatch+=s.fp;
            counters.pin_calls+=s.pins; counters.pin_failures+=s.pin_failures;
            counters.slot_spins+=s.spun; counters.zero_slots_taken+=s.zero_slot;
            counters.join_wait_timeouts_lost+=s.lost; counters.join_wait_timeouts_slow+=s.slow;
            counters.joins_declined_at_close+=s.declined;
            if(!s.entered) continue;
            if(s.entry_cpu!=home) {   //  a member migrated before its entry legitimately enters on its target
                if(s.entry_cpu==__atomic_load_n(&s.target,__ATOMIC_ACQUIRE)) ++counters.wake_on_target;
                else ++counters.wake_off_home;
            }
            if(s.tid!=pins->tids[size_t(t)]) { ++counters.tid_mismatch; pins->tids[size_t(t)]=s.tid; }
            if(!s.joined) { ++counters.ungranted_entries; continue; }
            ++joined; ++counters.granted_entries;
            const int c=std::max(0,std::min(LEND_CLASSES-1,locality_of(s.lender)));
            ++counters.grants_by_class[c];
            if(s.items==0) { ++counters.zero_item_joins; continue; }
            if(t>reserved_now) counters.items_ungranted+=s.items;
            if(s.first_cpu!=lines[s.lender].home_cpu) ++counters.cpu_mismatch;
            counters.worker_busy_ns+=s.busy_ns; counters.worker_cpu_ns+=s.cpu_ns;
            if(s.push_ns>0 && s.first_ns>=s.push_ns) {
                const int64_t start=s.first_ns-s.push_ns;
                ++counters.start_count[c]; counters.start_ns_sum[c]+=start;
                counters.start_ns_max[c]=std::max(counters.start_ns_max[c],start);
                ++counters.start_bins[c][lend_bin(start)];
                classes_seen[c]=true;
            }
            first=std::min(first,s.first_ns); last=std::max(last,s.first_ns);
        }
        counters.granted+=joined;
        for(int c=0;c<LEND_CLASSES;++c) if(classes_seen[c]) ++counters.start_regions[c];
        if(joined>0) { ++counters.regions_joined; if(first!=INT64_MAX) ++counters.ramp_first_bins[lend_bin(first-ask_ns)]; }
        if(joined==team-1) { ++counters.regions_full; if(last>=0) ++counters.ramp_full_bins[lend_bin(last-ask_ns)]; }
    }
    // After the region's barrier, before any MPI call: every inbox lender released (GRANTED -> LENT,
    // woken), the join word and the inbox reset. An ask still open (an exit before its region) is closed and waited
    // out first, so no reservation is ever left in flight.
    void release() noexcept override {
        if(!lines || !asked) return;
        if(!closed) close_ask();
        LendLine& own=lines[rank];
        const uint32_t j=lend_load(&own.join);
        const int entries=std::min(LEND_INBOX,std::max(reserved_now,int(join_appended(j))));
        for(int s=0;s<entries;++s) {
            const uint16_t e=lend_load16(&own.inbox[s]);
            if(e==0) { if(s<reserved_now) ++counters.zero_at_release; continue; }
            release_lender(int(e)-1,true);
        }
        for(int s=0;s<team-1;++s) lend_store16(&own.inbox[s],uint16_t(0));
        lend_store(&own.join,0u);
        asked=false;
    }
    void release_lender(int lender,bool count) noexcept {
        if(lender<0 || lender>=size || lender==rank) { ++counters.release_anomalies; return; }
        uint32_t* w=&lines[lender].word;
        const uint32_t v=lend_load(w);
        if(lend_state(v)!=LEND_GRANTED || lend_holder(v)!=uint32_t(rank)) { ++counters.release_anomalies; return; }
        if(count && lend_sequence(v)!=(ask_seq&LEND_SEQUENCE_MASK)) ++counters.stale_pushes;
        lend_store(w,lend_word(lend_sequence(v),0u,LEND_LENT));
        lend_futex_wake(w);
        if(count) ++counters.released;
    }
    // ---- lender: offer the own core, push it to the open ask of the largest demand, test the exchange until done
    // (asleep while granted), reclaim
    // The open ask of this window's sequence with the largest demand; a tie keeps the earlier ask of the
    // locality order (the scan order: nearest first, then rank). -1: none.
    int pick(uint32_t seq,uint64_t& chosen) noexcept {
        int best=-1; uint64_t best_ask=0;
        for(int q:order) {
            const uint64_t a=lend_load64(&lines[q].ask);
            if(ask_want(a)==0) continue;
            if(ask_sequence(a)!=(seq&ASK_SEQUENCE_MASK)) { ++counters.stale_skips; continue; }
            if(best<0 || ask_demand(a)>ask_demand(best_ask)) { best=q; best_ask=a; }
        }
        chosen=best_ask;
        return best;
    }
    // The slot, the entry (release), the written increment, one wake of member i and the master's close (bit 0).
    void append(int b) noexcept {
        const int i=append_slot(b);
        if(i>0) append_entry(b,i);
    }
    // The slot: i = appended + 1 (a fetch_add). Beyond the participant capacity (impossible without a reservation beyond the
    // want) the append is counted, the written count advanced and the close woken so it keeps moving: returns 0.
    int append_slot(int b) noexcept {
        LendLine& B=lines[b];
        const int i=int(join_appended(lend_fetch_add(&B.join,1u)))+1;
        if(i>LEND_INBOX) {
            ++counters.inbox_overflow;
            lend_fetch_add(&B.join,JOIN_WRITTEN_ONE);
            lend_join_wake(&B.join,0);
            return 0;
        }
        return i;
    }
    // the entry after the slot, a release store; the written increment changes the futex word before the wake.
    void append_entry(int b,int i) noexcept {
        LendLine& B=lines[b];
        lend_store16(&B.inbox[i-1],uint16_t(rank+1));
        lend_fetch_add(&B.join,JOIN_WRITTEN_ONE);
        lend_join_wake(&B.join,i);
        ++counters.appends;
    }
    // A reservation won: the lender records its push time (reporting) and moves its own word LENT -> GRANTED (holder
    // b; only the lender does), then appends itself to b's inbox.
    void push(int b,uint32_t seq) noexcept {
        push_word(b,seq);
        append(b);
    }
    void push_word(int b,uint32_t seq) noexcept {
        __atomic_store_n(&lines[rank].push_ns,lend_now_ns(),__ATOMIC_RELAXED);
        lend_store(&lines[rank].word,lend_word(seq,uint32_t(b),LEND_GRANTED));
        ++counters.pushes;
    }
    // The reservation: a compare-and-swap of b's ask from the value the scan read, want -> want - 1.
    bool reserve(int b,uint64_t ask) noexcept {
        uint64_t expected=ask;
        if(lend_cas64(&lines[b].ask,expected,ask-ASK_ONE_WANT)) return true;
        ++counters.raced;
        return false;
    }
    // 0: no open ask of this window; 1: pushed; 2: raced (the reservation CAS lost)
    int try_push(uint32_t seq) noexcept {
        ++counters.scans;
        uint64_t a=0;
        const int b=pick(seq,a);
        if(b<0) return 0;
        if(!reserve(b,a)) return 2;
        push(b,seq);
        return 1;
    }
    // Current offered-word sequence and the lender's individual loop operations.
    uint32_t offered_sequence() const noexcept { return lines ? lend_sequence(lend_load(&lines[rank].word)) : 0u; }
    void lend(PendingCounts& pending) noexcept override {
        if(!lines) {
            for(;;) { ++counters.tests; bool done=true; try { done=pending.test(); } catch(...) {} if(done) return; }
        }
        ++counters.lend_windows;
        uint32_t* w=&lines[rank].word;
        uint32_t v=lend_load(w);
        if(lend_state(v)!=LEND_OWNED) ++counters.offer_anomalies;
        check_sibling();
        const uint32_t seq=lend_next_sequence(lend_sequence(v));
        if(seq==0) ++counters.sequence_wraps;
        lend_store(w,lend_word(seq,0u,LEND_LENT));
        bool lent=false,rescan=true;
        uint32_t last_epoch=0;
        for(;;) {
            ++counters.tests;
            bool done=false;
            try { done=pending.test(); } catch(...) { done=true; }
            if(done) break;
            v=lend_load(w);
            if(lend_state(v)==LEND_GRANTED) {
                lent=true;
                const int64_t t0=lend_now_ns();
                const std::int64_t rc=lend_futex_wait(w,v,sleep_timeout_ns);
                const int failure=errno;
                ++counters.sleeps; counters.sleep_ns+=lend_now_ns()-t0;
                if(rc!=0 && failure==ETIMEDOUT) ++counters.sleep_timeouts;
                rescan=true;           // released (or a bounded wake): the asks may have changed
                continue;
            }
            const uint32_t e=lend_load(&lines[0].epoch);
            if(rescan || e!=last_epoch) {
                last_epoch=e; rescan=false;
                if(try_push(seq)!=0) rescan=true;   // pushed (the next test finds GRANTED) or raced (rescan at once)
            }
        }
        if(lent) ++counters.lent_windows;
        bool violation=false;
        for(;;) {
            v=lend_load(w);
            if(lend_state(v)==LEND_GRANTED) { violation=true; lend_futex_wait(w,v,sleep_timeout_ns); continue; }
            if(lend_cas(w,v,lend_word(lend_sequence(v),0u,LEND_OWNED))) break;
        }
        if(violation) ++counters.reclaim_violations;
        if(home>=0 && lend_current_cpu()!=home) ++counters.main_off_core;
    }
};

// ---- Constitutive lending window --------------------------------------------
// The constitutive window has its own LendLine records (the second array in
// the same node window, protocol_bindings.cpp) with its own
// sequence (one window per constitutive update: every rank posts the window's MPI_Ibarrier before the unchanged
// completion SUM), driven by contact lending's NodeLending unchanged in protocol: lend() is the window's lender loop, and the
// borrower services below wrap open_ask_with / prepare_team / worker_enter / member_join / worker_item /
// worker_leave / close_ask / region_done / release for the constitutive extension's region (hypo_step_team.hpp),
// through a plain C table (no Python on the per-update path; one source and one build stamp).
// The table's layout is mirrored in imppy/constitutive/cpp/hypo_step_team.hpp (hteam::ServicesV1), checked there.
extern "C" {
struct CkHypoServicesV1 {
    uint32_t magic,version,size;
    int32_t team;
    void* ctx;
    int (*begin)(void* ctx,uint32_t demand);
    void (*enter)(void* ctx,int thread);
    int (*join)(void* ctx,int thread);
    void (*item)(void* ctx,int thread);
    void (*leave)(void* ctx,int thread,int answered);
    void (*close)(void* ctx);
    void (*end)(void* ctx,int64_t fork_ns,int64_t master_work_ns,int64_t gap_ns,int64_t gap_waits);
};
}
static_assert(offsetof(CkHypoServicesV1,ctx)==16 && offsetof(CkHypoServicesV1,begin)==24 &&
              offsetof(CkHypoServicesV1,end)==72 && sizeof(CkHypoServicesV1)==80,
              "the services table's ABI (imppy/constitutive/cpp/hypo_step_team.hpp hteam::ServicesV1)");
constexpr uint32_t CK_HYPO_SERVICES_MAGIC=0x49364331u;   // "I6C1"
constexpr uint32_t CK_HYPO_SERVICES_VERSION=1u;
constexpr int HYPO_FZ_BINS=257;                          // F_z per fork: 4-us bins over [0, 1024) us, the last beyond
// The constitutive window's own records (beside the constitutive lending NodeLending's LendCounters).
struct HypoCounters {
    int64_t begins=0;                // asks opened through the services (an ask line opened)
    int64_t forks=0;                 // team-T regions entered (the master's entry; forks == begins)
    int64_t ends=0;                  // regions ended (accounted and released)
    int64_t fz_ns_sum=0,fz_ns_max=0; // F_z per fork: from before the ask to after the region's barrier, minus the
    int64_t fz_bins[HYPO_FZ_BINS]={};// master's range work (the fork, the park, the close, the barrier; net of harvest)
    int64_t fz_nojoin_regions=0;     //  the forks no member joined: the clean F_z samples, histogram beside
    int64_t fz_nojoin_bins[HYPO_FZ_BINS]={};
    int64_t master_work_ns=0,region_wall_ns=0;
    int64_t gap_ns=0,gap_waits=0;    // the master's wait at the phase boundary; futex waits there (master and members)
    int64_t windows=0;               // window posts (MPI_Ibarrier): one per constitutive update on every rank
    int64_t windows_unlent=0;        // posts without constitutive lending lines (an Ibarrier waited out, no lending)
    int64_t window_ns=0;             // post to completion, summed
    int64_t window_bins[LEND_BINS]={};
};
class HypoLending {
public:
    std::shared_ptr<NodeLending> lending;
    FpEnv fp;
    HypoCounters hc;
    CkHypoServicesV1 table{};
    int threads_setup=0;             // the process's thread count after the setup regions (the docked pool witness)
    explicit HypoLending(std::shared_ptr<NodeLending> l):lending(std::move(l)) {
        table.magic=CK_HYPO_SERVICES_MAGIC; table.version=CK_HYPO_SERVICES_VERSION;
        table.size=uint32_t(sizeof(CkHypoServicesV1)); table.team=int32_t(lending->team_max()); table.ctx=this;
        table.begin=&s_begin; table.enter=&s_enter; table.join=&s_join; table.item=&s_item; table.leave=&s_leave;
        table.close=&s_close; table.end=&s_end;
    }
    static HypoLending* self(void* c) noexcept { return static_cast<HypoLending*>(c); }
    // the master, before the fork: the ask (want = team - 1, the demand), the members parked home, the fp environment
    static int s_begin(void* c,uint32_t demand) noexcept {
        HypoLending* h=self(c);
        if(!h->lending || !h->lending->line(h->lending->node_rank())) return 0;   // detached: no lending, no fork
        h->fp=FpEnv::capture();
        h->lending->open_ask_with(demand);
        h->lending->prepare_team();
        ++h->hc.begins;
        return 1;
    }
    static void s_enter(void* c,int t) noexcept {
        HypoLending* h=self(c);
        if(t==0) ++h->hc.forks;
        h->lending->worker_enter(t,h->fp,0);
    }
    static int s_join(void* c,int t) noexcept { return self(c)->lending->member_join(t) ? 1 : 0; }
    static void s_item(void* c,int t) noexcept { self(c)->lending->worker_item(t); }
    static void s_leave(void* c,int t,int answered) noexcept { self(c)->lending->worker_leave(t,answered!=0); }
    static void s_close(void* c) noexcept { self(c)->lending->close_ask(); }
    // the master, after the region's barrier: the region's accounting, F_z, then every inbox lender released (before
    // any MPI call)
    static void s_end(void* c,int64_t fork_ns,int64_t master_work_ns,int64_t gap_ns,int64_t gap_waits) noexcept {
        HypoLending* h=self(c);
        const int64_t wall=lend_now_ns()-fork_ns;
        h->lending->region_done(false,true,fork_ns);
        const int64_t fz=std::max<int64_t>(0,wall-master_work_ns);
        ++h->hc.ends;
        h->hc.fz_ns_sum+=fz; h->hc.fz_ns_max=std::max(h->hc.fz_ns_max,fz);
        const int64_t bin=std::min<int64_t>(HYPO_FZ_BINS-1,fz/4000);
        ++h->hc.fz_bins[bin];
        int joined=0;
        for(const auto& s:h->lending->region_slots()) joined+=s.joined;
        if(joined==0) { ++h->hc.fz_nojoin_regions; ++h->hc.fz_nojoin_bins[bin]; }
        h->hc.master_work_ns+=master_work_ns; h->hc.region_wall_ns+=wall;
        h->hc.gap_ns+=gap_ns; h->hc.gap_waits+=gap_waits;
        h->lending->release();
    }
    // the window: every rank, every constitutive update, before the unchanged completion SUM (the adapter posts the
    // Ibarrier; pending.test() is its MPI_Test)
    void window(PendingCounts& pending) noexcept {
        const int64_t t0=lend_now_ns();
        ++hc.windows;
        if(lending) lending->lend(pending);
        else { ++hc.windows_unlent; while(!pending.test()) {} }
        const int64_t dt=lend_now_ns()-t0;
        hc.window_ns+=dt; ++hc.window_bins[lend_bin(dt)];
    }
};
}  // namespace ck
