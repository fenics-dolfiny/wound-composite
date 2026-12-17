#if defined(__linux__)
// Bounded one-shot process contains third-party allocator termination and all
// sparse fill. Parent process contains no PIQP sparse-optimizer state.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <mutex>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <spawn.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "coarse_qp.hpp"
#include "sparse_coarse_protocol.hpp"
static_assert(sizeof(REGNCONTROL_CPP_SOURCE_SHA256)==65,"invalid source stamp");
namespace mk {
namespace {
namespace wire=sparse_wire;
struct Fd {
    int value=-1;
    bool adopt(int raw) {
        // Parent descriptors must not alias the worker's fixed slots.
        value=raw<0 ? -1 : fcntl(raw,F_DUPFD_CLOEXEC,5);
        if(raw>=0)close(raw);
        return value>=0;
    }
    ~Fd(){if(value>=0)close(value);}
    bool create(const char* name) {
        const int raw=memfd_create(name,MFD_CLOEXEC|MFD_ALLOW_SEALING);
        if(raw<0)return false;
        value=fcntl(raw,F_DUPFD_CLOEXEC,5);close(raw);return value>=0;
    }
};
struct Mapping {
    void* value=MAP_FAILED;std::size_t size=0;
    ~Mapping(){if(value!=MAP_FAILED)munmap(value,size);}
};
bool write_at(int fd,const void* source,std::uint64_t bytes,std::uint64_t& position) {
    const auto* p=static_cast<const char*>(source);
    while(bytes) {
        const ssize_t written=pwrite(fd,p,static_cast<std::size_t>(bytes),static_cast<off_t>(position));
        if(written<0 && errno==EINTR)continue;
        if(written<=0)return false;
        p+=written;bytes-=written;position+=written;
    }
    return true;
}
bool read_at(int fd,void* target,std::uint64_t bytes,std::uint64_t offset) {
    auto* p=static_cast<char*>(target);
    std::uint64_t done=0;
    while(done<bytes) {
        const ssize_t got=pread(fd,p+done,static_cast<std::size_t>(bytes-done),static_cast<off_t>(offset+done));
        if(got<0 && errno==EINTR)continue;
        if(got<=0)return false;
        done+=static_cast<std::uint64_t>(got);
    }
    return true;
}
bool seconds(double& value) {
    timespec t{};if(clock_gettime(CLOCK_MONOTONIC,&t))return false;
    value=double(t.tv_sec)+1.e-9*t.tv_nsec;return true;
}
struct Child {
    pid_t pid=-1;
    ~Child(){stop();}
    void stop() {
        if(pid<0)return;
        kill(pid,SIGKILL);
        int status=0;
        while(waitpid(pid,&status,0)<0 && errno==EINTR){}
        pid=-1;
    }
};
// Persistent output classification: a fault is a
// malformed/foreign header or invalid multipliers under proper=1; a result is a
// valid header with proper=0 (a bounded failed proposal, never re-run).
enum class Verdict {accept,result,fault};
// (opt-in persistent worker) One persistent bounded worker per calling process. See
// sparse_coarse_protocol.hpp for the per-request contract.
struct Worker {
    pid_t pid=-1,owner=-1;int socket=-1;
    std::uint64_t hard=0,served_here=0;
    bool capable=true;
    ~Worker(){finish();}
    bool mine() const {return owner==getpid();} // never act from a forked copy
    void kill_now() {
        if(socket>=0){close(socket);socket=-1;}
        if(pid>0 && mine()) {
            kill(pid,SIGKILL);int s=0;
            while(waitpid(pid,&s,0)<0 && errno==EINTR){}
        }
        pid=-1;served_here=0;
    }
    void finish() {
        // Orderly end: EOF on its socket makes the worker return 0. Bounded
        // reap (100 ms), then the one-shot kill/reap.
        if(socket>=0){close(socket);socket=-1;}
        if(pid>0 && mine()) {
            for(int k=0;k<100;++k) {
                int s=0;const pid_t d=waitpid(pid,&s,WNOHANG);
                if(d==pid || (d<0 && errno!=EINTR)){pid=-1;served_here=0;return;}
                const timespec p{0,1000000};nanosleep(&p,nullptr);
            }
        }
        kill_now();
    }
    bool alive() {
        if(pid<0 || socket<0 || !mine()){kill_now();return false;}
        int s=0;const pid_t d=waitpid(pid,&s,WNOHANG);
        if(d==pid){pid=-1;kill_now();return false;}
        if(d<0){if(errno==ECHILD)pid=-1;kill_now();return false;}
        pollfd p{socket,POLLIN,0};
        if(poll(&p,1,0)!=0){kill_now();return false;} // hang-up, error or an unsolicited reply
        return true;
    }
};
Worker& worker_state(){static Worker w;return w;}
std::mutex& worker_lock(){static std::mutex m;return m;}
bool receive_reply(int socket,double deadline,wire::ServeReply& r,bool& timed_out) {
    timed_out=false;
    for(;;) {
        double time=0.;
        if(!seconds(time) || time>=deadline){timed_out=true;return false;}
        pollfd p{socket,POLLIN,0};
        const int ready=poll(&p,1,std::max(1,static_cast<int>(std::ceil(std::min(deadline-time,1.)*1000.))));
        if(ready<0){if(errno==EINTR)continue;return false;}
        if(!ready)continue;
        ssize_t got;
        do {got=recv(socket,&r,sizeof(r),MSG_TRUNC);} while(got<0 && errno==EINTR);
        return got==static_cast<ssize_t>(sizeof(r)) && r.magic==wire::serve_reply_magic;
    }
}
enum class Spawn {ready,incapable,failed};
// Spawn with the request's admitted workspace as the hard address-space limit,
// fd 4 on /dev/null, SIGXCPU at its default action and
// an empty signal mask, then read the worker's capability hello.
Spawn spawn_worker(Worker& w,const std::string& bootstrap,const std::string& worker,char** environment,
                   std::uint64_t hard,double deadline) {
    int pair[2];
    if(socketpair(AF_UNIX,SOCK_SEQPACKET|SOCK_CLOEXEC,0,pair))return Spawn::failed;
    Fd parent_end,child_end;
    const bool a=parent_end.adopt(pair[0]),b=child_end.adopt(pair[1]);
    if(!a || !b)return Spawn::failed;
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions))return Spawn::failed;
    int error=posix_spawn_file_actions_adddup2(&actions,child_end.value,3);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,0,"/dev/null",O_RDONLY,0);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,1,"/dev/null",O_WRONLY,0);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,2,"/dev/null",O_WRONLY,0);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,4,"/dev/null",O_RDONLY,0);
    posix_spawnattr_t attributes;
    if(posix_spawnattr_init(&attributes)){posix_spawn_file_actions_destroy(&actions);return Spawn::failed;}
    sigset_t defaults,mask;sigemptyset(&defaults);sigaddset(&defaults,SIGXCPU);sigemptyset(&mask);
    if(!error)error=posix_spawnattr_setsigdefault(&attributes,&defaults);
    if(!error)error=posix_spawnattr_setsigmask(&attributes,&mask);
    if(!error)error=posix_spawnattr_setflags(&attributes,POSIX_SPAWN_SETSIGDEF|POSIX_SPAWN_SETSIGMASK);
    char serve[]="--serve";std::string limit=std::to_string(hard);
    char* arguments[]={const_cast<char*>(bootstrap.c_str()),const_cast<char*>(worker.c_str()),serve,limit.data(),nullptr};
    pid_t pid=-1;
    if(!error)error=posix_spawn(&pid,bootstrap.c_str(),&actions,&attributes,arguments,environment);
    posix_spawn_file_actions_destroy(&actions);posix_spawnattr_destroy(&attributes);
    if(error)return Spawn::failed;
    // Only the worker may retain this socket endpoint. A parent's duplicate
    // would hide EOF when the bootstrap/loader exits before the hello.
    close(child_end.value);child_end.value=-1;
    w.pid=pid;w.owner=getpid();w.socket=parent_end.value;parent_end.value=-1;w.hard=hard;w.served_here=0;
    wire::ServeReply hello{};bool timed_out=false;
    if(!receive_reply(w.socket,deadline,hello,timed_out)){w.kill_now();return Spawn::failed;}
    if(hello.status==wire::serve_status_incapable){w.finish();return Spawn::incapable;}
    if(hello.status!=0){w.kill_now();return Spawn::failed;}
    return Spawn::ready;
}
enum class Exchange {served,recycle,lost,timeout,status,death};
Exchange exchange(Worker& w,int input,int output,const wire::ServeRequest& q,double deadline,wire::ServeReply& r) {
    int fds[2]={input,output};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(fds))];std::memset(control,0,sizeof(control));
    iovec io{const_cast<wire::ServeRequest*>(&q),sizeof(q)};
    msghdr msg{};msg.msg_iov=&io;msg.msg_iovlen=1;msg.msg_control=control;msg.msg_controllen=sizeof(control);
    cmsghdr* c=CMSG_FIRSTHDR(&msg);
    c->cmsg_level=SOL_SOCKET;c->cmsg_type=SCM_RIGHTS;c->cmsg_len=CMSG_LEN(sizeof(fds));
    std::memcpy(CMSG_DATA(c),fds,sizeof(fds));
    ssize_t sent;
    do {sent=sendmsg(w.socket,&msg,MSG_NOSIGNAL);} while(sent<0 && errno==EINTR);
    // A peer that is gone before the request was delivered did no work.
    if(sent<0 && (errno==EPIPE || errno==ECONNRESET || errno==ENOTCONN))return Exchange::lost;
    if(sent!=static_cast<ssize_t>(sizeof(q)))return Exchange::death;
    bool timed_out=false;
    if(!receive_reply(w.socket,deadline,r,timed_out))return timed_out ? Exchange::timeout : Exchange::death;
    if(r.status==wire::serve_status_recycle)return Exchange::recycle;
    return r.status==0 ? Exchange::served : Exchange::status;
}
bool zero_output(int fd,std::uint64_t bytes) {
    // Static zero page: no parent allocation outside the workspace envelope.
    static const char zeros[4096]={};
    std::uint64_t position=0;
    while(position<bytes) {
        const auto n=std::min<std::uint64_t>(sizeof(zeros),bytes-position);
        std::uint64_t at=position;
        if(!write_at(fd,zeros,n,at))return false;
        position+=n;
    }
    return true;
}
enum class Route {accepted,declined,one_shot};
// Per-request soft limits match one-shot admission. Only a failure of a
// previously successful worker may be re-executed once in a fresh worker.
// A valid negative result or timeout is final; all attempts share a deadline.
template<class Check>
Route run_persistent(const std::string& bootstrap,const std::string& worker,char** environment,
                     int input,int output,std::uint64_t output_size,bool extended,std::uint64_t total,
                     std::uint64_t retained,std::uint64_t expected,double deadline,Check&& check) {
    std::lock_guard<std::mutex> lock(worker_lock());
    auto& w=worker_state();
    if(!w.capable)return Route::one_shot;
    wire::ServeRequest q{wire::serve_request_magic,wire::serve_version,
                         extended ? wire::serve_mode_extended : wire::serve_mode_plain,
                         0,total,retained,expected,{}};
    std::memcpy(q.source_sha256,REGNCONTROL_CPP_SOURCE_SHA256,65);
    bool reran=false;int replaced=0;
    for(;;) {
        if(!w.alive() || w.hard!=total) {
            w.finish();
            const auto s=spawn_worker(w,bootstrap,worker,environment,total,deadline);
            if(s==Spawn::incapable){w.capable=false;return Route::one_shot;}
            if(s==Spawn::failed) {
                // No request was delivered. Keep the bounded one-shot route
                // available without repeating a deterministic serve failure.
                // The caller retains this request's original wall deadline.
                w.capable=false;
                double time=0.;
                if(!seconds(time) || time>=deadline)return Route::declined;
                return Route::one_shot;
            }
        }
        const bool fresh=w.served_here==0;
        wire::ServeReply r{};
        const auto e=exchange(w,input,output,q,deadline,r);
        if(e==Exchange::lost || e==Exchange::recycle) {
            w.finish();
            if(++replaced>2)return Route::declined;
            continue;
        }
        if(e==Exchange::timeout){w.kill_now();return Route::declined;}
        if(e==Exchange::served) {
            ++w.served_here;
            const Verdict v=check(output);
            if(v==Verdict::accept)return Route::accepted;
            if(v==Verdict::result)return Route::declined;
        }
        w.kill_now();
        if(!fresh && !reran && zero_output(output,output_size)){reran=true;continue;}
        return Route::declined;
    }
}
}
void coarse_worker_shutdown() {
    std::lock_guard<std::mutex> lock(worker_lock());
    auto& w=worker_state();
    if(w.pid>0)w.finish();
}
namespace {
using Descriptor=int;
std::uint64_t page_size() {const auto page=sysconf(_SC_PAGESIZE);return page>0 ? page : 0;}
bool create_and_resize(Fd& file,const char* name,std::uint64_t bytes) {
    return file.create(name) && ftruncate(file.value,static_cast<off_t>(bytes))==0;
}
bool seal_input_output(Fd& input,Fd& output) {
    return fcntl(input.value,F_ADD_SEALS,F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL)==0
        && fcntl(output.value,F_ADD_SEALS,F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL)==0;
}
template<class Check>
bool execute_job(int input,int output,std::uint64_t,std::uint64_t output_size,std::uint64_t total,
                 std::uint64_t retained,std::uint64_t expected,bool extended,bool persistent,
                 double deadline,Check& check) {
    Dl_info info{};char full[PATH_MAX];
    if(!dladdr(reinterpret_cast<void*>(&coarse_qp_proposal),&info)
            || !info.dli_fname || !realpath(info.dli_fname,full))return false;
    char* slash=std::strrchr(full,'/');if(!slash)return false;*slash='\0';
    const std::string directory(full),worker=directory+"/_imppy_sparse_coarse_worker";
    const std::string bootstrap=directory+"/_imppy_limit_exec",limit=std::to_string(expected);
    std::string admitted=std::to_string(total),retained_arg=std::to_string(retained);
    if(worker.size()>=PATH_MAX || bootstrap.size()>=PATH_MAX)return false;
    const char* libraries=std::getenv("LD_LIBRARY_PATH");
    std::string library_env="LD_LIBRARY_PATH=";if(libraries)library_env+=libraries;
    char locale[]="LC_ALL=C",language[]="LANG=C";
    char* environment[]={locale,language,library_env.data(),nullptr};
    if(persistent) {
        const auto route=run_persistent(bootstrap,worker,environment,input,output,output_size,
                                        extended,total,extended ? retained : 0,expected,deadline,check);
        if(route==Route::accepted)return true;
        if(route==Route::declined)return false;
    }
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions))return false;
    int error=posix_spawn_file_actions_adddup2(&actions,input,3);
    if(!error)error=posix_spawn_file_actions_adddup2(&actions,output,4);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,0,"/dev/null",O_RDONLY,0);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,1,"/dev/null",O_WRONLY,0);
    if(!error)error=posix_spawn_file_actions_addopen(&actions,2,"/dev/null",O_WRONLY,0);
    Child child;
    char* arguments[]={const_cast<char*>(bootstrap.c_str()),const_cast<char*>(worker.c_str()),
                       const_cast<char*>(limit.c_str()),nullptr,nullptr,nullptr};
    if(extended){arguments[3]=admitted.data();arguments[4]=retained_arg.data();}
    double time=0.;if(!seconds(time) || time>=deadline)error=ETIMEDOUT;
    if(!error)error=posix_spawn(&child.pid,bootstrap.c_str(),&actions,nullptr,arguments,environment);
    posix_spawn_file_actions_destroy(&actions);
    if(error){child.pid=-1;return false;}
    int status=0;
    for(;;) {
        const pid_t done=waitpid(child.pid,&status,WNOHANG);
        if(done==child.pid){child.pid=-1;break;}
        if(done<0 && errno!=EINTR){if(errno==ECHILD)child.pid=-1;return false;}
        if(!seconds(time) || time>=deadline)return false;
        const timespec pause{0,1000000};nanosleep(&pause,nullptr);
    }
    return WIFEXITED(status) && WEXITSTATUS(status)==0 && check(output)==Verdict::accept;
}
}
}
#include "coarse_qp_parent.hpp"

#else
// Linux supplies the sealed memfds and enforceable hard address-space limit.
// Without that containment contract, decline the optional proposal. The caller
// retains its original projected solver, limits and acceptance checks.
#include <algorithm>
#include "coarse_qp.hpp"
namespace mk {
void coarse_worker_shutdown() {}
bool coarse_qp_proposal(const std::int64_t*,const std::int64_t*,const double*,
        int m,int,std::uint64_t,const double*,const double*,const double*,
        std::uint64_t,std::uint64_t& outer,double* output,const double*,const double*,
        std::uint64_t,bool) {
    outer=0;std::fill(output,output+m,0.);return false;
}
bool coarse_qp_batch(std::vector<CoarseBatchComponent>& components,
        std::uint64_t,std::uint64_t,bool) {
    for(auto& c:components) {c.outer=0;std::fill(c.output,c.output+c.m,0.);}
    return false;
}
}
#endif
