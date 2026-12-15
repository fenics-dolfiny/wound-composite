// Fixed private protocol for the bounded, standalone sparse proposer.
#pragma once
#include <cstdint>
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace mk { namespace sparse_wire {
constexpr std::uint64_t input_magic=0x494d505953505131ULL;
constexpr std::uint64_t output_magic=0x494d505953505232ULL;
constexpr std::uint64_t version=3;
constexpr std::uint64_t memory_limit=64ULL*1024*1024;
// The unchanged input/retained admission is separate from bounded child workspace.
constexpr std::uint64_t workspace_ceiling=512ULL*1024*1024;
constexpr std::uint64_t max_outer=100,max_inner=1500,max_refine=10;
constexpr unsigned cpu_seconds=120,wall_seconds=125;
constexpr std::uint64_t stack_bytes=1024*1024;
struct Input {
    std::uint64_t magic,version,n,m,nnz,outer,bytes;
    char source_sha256[65];
};
struct Output {
    std::uint64_t magic,version,m,proper,outer,inner,bytes;
    char source_sha256[65];
};
static_assert(sizeof(Input)==128 && sizeof(Output)==128,"unexpected sparse wire layout");
// Cold V1 remains literal. V2 admits mixed cold/primal/paired V3 bodies,
// distinguished by their exact existing input byte extents.
constexpr std::uint64_t batch_input_magic=0x494d505942415431ULL;
constexpr std::uint64_t batch_output_magic=0x494d505942415432ULL;
constexpr std::uint64_t batch_version=1;
constexpr std::uint64_t warm_batch_version=2;
constexpr std::uint64_t batch_max_units=max_outer*max_inner;
struct BatchInput {
    std::uint64_t magic,version,components,all_rows,bytes,output_bytes,max_units;
    char source_sha256[65];
};
struct BatchOutput {
    std::uint64_t magic,version,components,proper,outer,total,bytes;
    char source_sha256[65];
};
struct BatchComponent {
    std::uint64_t input_offset,input_bytes,output_offset,output_bytes,n,m,nnz,ordinal;
};
static_assert(sizeof(BatchInput)==128 && sizeof(BatchOutput)==128
              && sizeof(BatchComponent)==64,"unexpected component batch layout");
// Opt-in distortion.impulse.speed.coarse_persistent_worker reuses a bounded worker.
// Linux transport and resource limits follow.
// On Linux, requests use a SOCK_SEQPACKET socket (worker fd 3); each
// request passes the SAME two sealed memfds as the one-shot route (SCM_RIGHTS)
// and the worker runs the unchanged one-shot body on them. The bootstrap sets
// HARD RLIMIT_AS = the request's admitted workspace (`total`) and HARD
// RLIMIT_CPU = serve_cpu_seconds; per request the worker sets SOFT RLIMIT_AS =
// the one-shot limit (`expected`) and SOFT RLIMIT_CPU = floor(used) +
// cpu_seconds, and asks to be recycled (before any work) when the CPU cap
// would be passed. After exec it sends a hello (status 0, or
// serve_status_incapable when its build cannot serve: packet alignment above
// the malloc alignment, or SIGXCPU not deliverable). Replies carry only
// functional status, without diagnostic VM counters. A failure of a worker
// that already served may be re-executed once in a fresh worker by the parent.
constexpr std::uint64_t serve_request_magic=0x494d505953525131ULL;
constexpr std::uint64_t serve_reply_magic=0x494d505953525232ULL;
constexpr std::uint64_t serve_version=3;
constexpr std::uint64_t serve_mode_plain=0,serve_mode_extended=1;
constexpr std::uint64_t serve_status_recycle=200,serve_status_incapable=201;
// Hard CPU lifetime cap: K = 2, the smallest multiple of the per-call bound
// that serves more than one call.
constexpr unsigned serve_cpu_seconds=2*cpu_seconds;
struct ServeRequest {
    std::uint64_t magic,version,mode,flags,total,retained,expected;
    char source_sha256[65];
};
struct ServeReply {
    std::uint64_t magic,status;
};
static_assert(sizeof(ServeRequest)==128 && sizeof(ServeReply)==16,"unexpected serve layout");
inline std::uint64_t add(std::uint64_t a,std::uint64_t b) {
    if(b>std::numeric_limits<std::uint64_t>::max()-a)throw std::overflow_error("sparse wire length overflow");
    return a+b;
}
inline std::uint64_t mul(std::uint64_t a,std::uint64_t b) {
    if(a && b>std::numeric_limits<std::uint64_t>::max()/a)throw std::overflow_error("sparse wire length overflow");
    return a*b;
}
inline std::uint64_t page_bytes(std::uint64_t n,std::uint64_t page) {
    if(!page)throw std::invalid_argument("invalid sparse page size");
    return mul(add(n,page-1)/page,page);
}
inline std::uint64_t input_bytes(std::uint64_t m,std::uint64_t z,std::uint64_t primal_columns=0,
                                 std::uint64_t dual_rows=0) {
    return add(sizeof(Input),mul(8,add(add(add(add(mul(4,m),mul(2,z)),1),primal_columns),dual_rows)));
}
inline std::uint64_t output_bytes(std::uint64_t m) {return add(sizeof(Output),mul(8,m));}
// Parent/worker admission share exactly one charge for shared input/output mappings, returned
// multipliers and finite process bootstrap state. Retained host arrays remain
// charged even when an optional seed is dropped before invoking the worker.
inline std::uint64_t reserved_bytes(std::uint64_t retained,std::uint64_t m,std::uint64_t z,
                                    std::uint64_t n,bool primal,std::uint64_t page,bool dual=false) {
    return add(add(add(retained,page_bytes(input_bytes(m,z,primal ? n : 0,dual ? m : 0),page)),
                   page_bytes(output_bytes(m),page)),add(64*1024,mul(8,m)));
}
} }

namespace mk { namespace sparse_wire {
inline std::uint64_t batch_reserved_bytes(std::uint64_t retained,std::uint64_t input,
                                          std::uint64_t output,std::uint64_t all_rows,
                                          std::uint64_t page) {
    return add(add(add(retained,page_bytes(input,page)),page_bytes(output,page)),
               add(64*1024,mul(8,all_rows)));
}
} }
