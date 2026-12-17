// Pure-array pinned PIQP proposal. The bootstrap loads this executable only
// after enforcing its complete-VM budget. Never export a private primal state.
#include <cmath>
#include <cerrno>
#include <cstdlib>
#include <climits>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <exception>
#include <malloc.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/uio.h>
#include <fcntl.h>
#include <unistd.h>
#include "sparse_coarse_protocol.hpp"
static_assert(sizeof(REGNCONTROL_CPP_SOURCE_SHA256)==65,"invalid source stamp");
#include <memory>
#include "sparse_coarse_math.hpp"
namespace wire=mk::sparse_wire;
struct Mapping {
    void* p=MAP_FAILED;std::size_t size=0;
    Mapping(int fd,std::size_t n,int prot,int sharing):size(n) {p=mmap(nullptr,n,prot,sharing,fd,0);}
    ~Mapping(){if(p!=MAP_FAILED)munmap(p,size);}
};
static bool integer(const char* s,std::uint64_t& value) {
    char* end=nullptr;errno=0;const auto parsed=std::strtoull(s,&end,10);
    if(!s[0] || s[0]=='-' || errno || !end || *end)return false;
    value=parsed;return true;
}
// Validate the OS input contract before entering the shared numerical body.
static int run_request(int input_fd,int output_fd,bool extended,std::uint64_t total,
                       std::uint64_t retained,std::uint64_t expected) {
    struct stat si{},so{};
    constexpr int seals=F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL;
    if(fstat(input_fd,&si) || fstat(output_fd,&so) || si.st_size<static_cast<off_t>(sizeof(wire::Input))
            || fcntl(input_fd,F_GET_SEALS)<0 || (fcntl(input_fd,F_GET_SEALS)&seals)!=seals
            || (extended && static_cast<std::uint64_t>(si.st_size)>wire::memory_limit))return 65;
    Mapping input(input_fd,static_cast<std::size_t>(si.st_size),PROT_READ,MAP_PRIVATE);
    if(input.p==MAP_FAILED)return 66;
    std::unique_ptr<Mapping> output;
    auto map_output=[&](std::uint64_t bytes)->void* {
        output=std::make_unique<Mapping>(output_fd,static_cast<std::size_t>(bytes),PROT_READ|PROT_WRITE,MAP_SHARED);
        return output->p==MAP_FAILED ? nullptr : output->p;
    };
    const long page=sysconf(_SC_PAGESIZE);
    return mk::sparse_worker::run_request_bytes(input.p,static_cast<std::uint64_t>(si.st_size),
        static_cast<std::uint64_t>(so.st_size),extended,total,retained,expected,page>0 ? page : 0,map_output);
}
// Current virtual size in pages (first /proc/self/statm field).
static bool vm_pages(std::uint64_t& pages) {
    char text[129];const int fd=open("/proc/self/statm",O_RDONLY|O_CLOEXEC);
    if(fd<0)return false;
    ssize_t length;do {length=read(fd,text,sizeof(text)-1);} while(length<0 && errno==EINTR);
    close(fd);
    if(length<=0)return false;
    text[length]='\0';char* end=std::strchr(text,' ');if(!end)return false;*end='\0';
    return integer(text,pages) && pages;
}
// Whole CPU seconds used so far, rounded DOWN, so a fresh worker's first
// request gets exactly the one-shot cpu_seconds.
static bool used_cpu_seconds(std::uint64_t& seconds) {
    rusage u{};if(getrusage(RUSAGE_SELF,&u))return false;
    const auto micro=static_cast<std::uint64_t>(u.ru_utime.tv_sec+u.ru_stime.tv_sec)*1000000ULL
                    +static_cast<std::uint64_t>(u.ru_utime.tv_usec+u.ru_stime.tv_usec);
    seconds=micro/1000000ULL;return true;
}
static bool reply(int socket,std::uint64_t status) {
    const wire::ServeReply r{wire::serve_reply_magic,status};ssize_t sent;
    do {sent=send(socket,&r,sizeof(r),MSG_NOSIGNAL);} while(sent<0 && errno==EINTR);
    return sent==static_cast<ssize_t>(sizeof(r));
}
// Persistent bounded worker on fd 3 (SOCK_SEQPACKET). Each request
// brings the one-shot memfds; the worker re-imposes the one-shot per-call
// limits as SOFT limits under the bootstrap's hard caps (hard AS = the
// admitted workspace, hard CPU = serve_cpu_seconds), asks to be recycled
// (before any work) only when the CPU cap would be passed, runs the unchanged
// body, resets the process context and replies its one-shot status. A
// nonzero status ends the process. No allocator tuning: the heap
// behaves as in the one-shot child.
static int serve() {
    constexpr int socket_fd=3;
    rlimit memory{},cpu{},stack{},core{};
    if(getrlimit(RLIMIT_AS,&memory) || getrlimit(RLIMIT_CPU,&cpu)
            || getrlimit(RLIMIT_STACK,&stack) || getrlimit(RLIMIT_CORE,&core)
            || memory.rlim_max==RLIM_INFINITY || memory.rlim_max<wire::memory_limit
            || memory.rlim_max>wire::workspace_ceiling
            || cpu.rlim_max!=static_cast<rlim_t>(wire::serve_cpu_seconds)
            || !stack.rlim_cur || stack.rlim_cur>wire::stack_bytes
            || !stack.rlim_max || stack.rlim_max>wire::stack_bytes
            || core.rlim_cur || core.rlim_max)return 64;
    const long page=sysconf(_SC_PAGESIZE);if(page<=0)return 69;
    // Capability : Eigen packets no wider than the
    // malloc alignment, so results cannot depend on block addresses; SIGXCPU
    // at its default action and unblocked, so the soft CPU limit terminates.
    bool capable=EIGEN_MAX_ALIGN_BYTES<=16;
    struct sigaction action{};sigset_t mask;
    if(sigaction(SIGXCPU,nullptr,&action) || action.sa_handler!=SIG_DFL
            || sigprocmask(SIG_BLOCK,nullptr,&mask) || sigismember(&mask,SIGXCPU))capable=false;
    if(!reply(socket_fd,capable ? 0 : wire::serve_status_incapable))return 1;
    if(!capable)return 0;
    for(;;) {
        wire::ServeRequest q{};int fds[2]={-1,-1};
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(fds))];
        iovec io{&q,sizeof(q)};
        msghdr msg{};msg.msg_iov=&io;msg.msg_iovlen=1;msg.msg_control=control;msg.msg_controllen=sizeof(control);
        ssize_t got;do {got=recvmsg(socket_fd,&msg,MSG_CMSG_CLOEXEC);} while(got<0 && errno==EINTR);
        if(got==0)return 0; // the parent closed its end: orderly exit
        if(got<0)return 1;
        bool passed=false;
        for(cmsghdr* c=CMSG_FIRSTHDR(&msg);c;c=CMSG_NXTHDR(&msg,c))
            if(c->cmsg_level==SOL_SOCKET && c->cmsg_type==SCM_RIGHTS && c->cmsg_len==CMSG_LEN(sizeof(fds))) {
                std::memcpy(fds,CMSG_DATA(c),sizeof(fds));passed=true;
            }
        struct Close {int* f;~Close(){for(int k=0;k<2;++k)if(f[k]>=0)close(f[k]);}} close_guard{fds};
        const bool extended=q.mode==wire::serve_mode_extended;
        if(got!=static_cast<ssize_t>(sizeof(q)) || (msg.msg_flags&(MSG_TRUNC|MSG_CTRUNC)) || !passed
                || q.magic!=wire::serve_request_magic || q.version!=wire::serve_version
                || std::memcmp(q.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65)!=0
                || (q.mode!=wire::serve_mode_plain && !extended)
                || q.flags!=0
                || q.total!=static_cast<std::uint64_t>(memory.rlim_max)
                || !q.expected || q.expected>q.total
                || (extended ? (q.total<wire::memory_limit || q.total>wire::workspace_ceiling
                                || q.retained>=wire::memory_limit)
                             : (q.total!=wire::memory_limit || q.retained))) {
            reply(socket_fd,64);return 64;
        }
        std::uint64_t pages=0,used=0;
        if(!vm_pages(pages) || !used_cpu_seconds(used)){reply(socket_fd,69);return 69;}
        if(used+wire::cpu_seconds>cpu.rlim_max) {
            reply(socket_fd,wire::serve_status_recycle);return 0;
        }
        // The one-shot bootstrap refuses an image larger than the limit.
        if(pages>q.expected/static_cast<std::uint64_t>(page)){reply(socket_fd,69);return 69;}
        const rlimit per_memory{static_cast<rlim_t>(q.expected),memory.rlim_max};
        const rlimit per_cpu{static_cast<rlim_t>(used+wire::cpu_seconds),cpu.rlim_max};
        rlimit now_memory{},now_cpu{};
        if(setrlimit(RLIMIT_AS,&per_memory) || setrlimit(RLIMIT_CPU,&per_cpu)
                || getrlimit(RLIMIT_AS,&now_memory) || getrlimit(RLIMIT_CPU,&now_cpu)
                || now_memory.rlim_cur!=static_cast<rlim_t>(q.expected)
                || now_cpu.rlim_cur!=static_cast<rlim_t>(used+wire::cpu_seconds)) {
            reply(socket_fd,66);return 66;
        }
        const int status=run_request(fds[0],fds[1],extended,q.total,q.retained,q.expected);
        mk::qp_proposal::budget={};
        mk::qp_proposal::row_gate=mk::qp_proposal::RowGate{};
        mk::qp_proposal::batch_counts=nullptr;
        mk::qp_proposal::full_interior_worker_armed=false;
        malloc_trim(0);
        if(!reply(socket_fd,static_cast<std::uint64_t>(status)))return 1;
        if(status)return status;
    }
}
int main(int argc,char** argv) {
    if(argc==2 && std::strcmp(argv[1],"--source-sha256")==0) {
        std::puts(REGNCONTROL_CPP_SOURCE_SHA256);return 0;
    }
    if(argc==2 && std::strcmp(argv[1],"--serve")==0)return serve();
    if(argc!=1 && argc!=4)return 64;
    std::uint64_t total=wire::memory_limit,retained=0,expected=0;
    if(argc==4 && (!integer(argv[1],total) || !integer(argv[2],retained)
            || !integer(argv[3],expected) || total<wire::memory_limit
            || total>wire::workspace_ceiling || retained>=wire::memory_limit
            || !expected || expected>total))return 64;
    rlimit memory{},cpu{},stack{},core{};
    if(getrlimit(RLIMIT_AS,&memory) || getrlimit(RLIMIT_CPU,&cpu)
            || getrlimit(RLIMIT_STACK,&stack) || getrlimit(RLIMIT_CORE,&core)
            || !memory.rlim_cur || memory.rlim_cur>total
            || !memory.rlim_max || memory.rlim_max>total
            || (argc==4 && (memory.rlim_cur!=expected || memory.rlim_max!=expected))
            || !cpu.rlim_cur || cpu.rlim_cur>wire::cpu_seconds
            || !cpu.rlim_max || cpu.rlim_max>wire::cpu_seconds
            || !stack.rlim_cur || stack.rlim_cur>wire::stack_bytes
            || !stack.rlim_max || stack.rlim_max>wire::stack_bytes
            || core.rlim_cur || core.rlim_max)return 64;
    return run_request(3,4,argc==4,total,retained,expected);
}
