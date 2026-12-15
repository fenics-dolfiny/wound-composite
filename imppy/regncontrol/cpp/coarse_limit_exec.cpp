// Set hard resource limits before loading the numerical executable. No MPI,
// OpenMP, Python or numerical library is initialized in this bootstrap.
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>
#include "sparse_coarse_protocol.hpp"
static_assert(sizeof(REGNCONTROL_CPP_SOURCE_SHA256)==65,"invalid source stamp");
extern char** environ;
static bool integer(const char* s,unsigned long long& value) {
    char* end=nullptr;errno=0;value=std::strtoull(s,&end,10);
    return s[0] && s[0]!='-' && !errno && end && !*end;
}
int main(int argc,char** argv) {
    if(argc==2 && std::strcmp(argv[1],"--source-sha256")==0) {
        std::puts(REGNCONTROL_CPP_SOURCE_SHA256);return 0;
    }
    unsigned long long bytes=0,total=mk::sparse_wire::memory_limit,retained=0;
    // --serve <admitted workspace>: one persistent worker; HARD AS =
    // the admitted workspace of its requests and HARD CPU = the lifetime cap.
    // The worker lowers the SOFT limits to each request's one-shot values.
    const bool serve=argc==4 && std::strcmp(argv[2],"--serve")==0;
    if(serve) {
        const long serve_page=sysconf(_SC_PAGESIZE);
        if(!integer(argv[3],total) || total<mk::sparse_wire::memory_limit
                || total>mk::sparse_wire::workspace_ceiling || serve_page<=0
                || total%static_cast<unsigned long long>(serve_page))return 64;
        bytes=total;
    }
    else if((argc!=3 && argc!=5) || !integer(argv[2],bytes) || !bytes)return 64;
    if(argc==5 && (!integer(argv[3],total) || !integer(argv[4],retained)
            || total<mk::sparse_wire::memory_limit || total>mk::sparse_wire::workspace_ceiling
            || retained>=mk::sparse_wire::memory_limit))return 64;
    const long budget_page=sysconf(_SC_PAGESIZE);
    if(bytes>total || (argc==5 && (budget_page<=0
            || total%static_cast<unsigned long long>(budget_page))))return 64;
    const pid_t parent=getppid();
    if(parent==1 || prctl(PR_SET_PDEATHSIG,SIGKILL)!=0 || getppid()!=parent)return 65;
    const rlimit core{0,0},stack{mk::sparse_wire::stack_bytes,mk::sparse_wire::stack_bytes};
    const rlim_t cpu_cap=serve ? mk::sparse_wire::serve_cpu_seconds : mk::sparse_wire::cpu_seconds;
    const rlimit cpu{cpu_cap,cpu_cap};
    const rlimit memory{static_cast<rlim_t>(bytes),static_cast<rlim_t>(bytes)};
    if(setrlimit(RLIMIT_CORE,&core) || setrlimit(RLIMIT_STACK,&stack)
            || setrlimit(RLIMIT_CPU,&cpu) || setrlimit(RLIMIT_AS,&memory))return 66;
    // This startup image was loaded before main. Validate its finite current
    // baseline before numerical exec; the earlier OS loader transient is not
    // a numerical workspace claim. The solver itself starts under hard AS.
    char status[129];const int status_fd=open("/proc/self/statm",O_RDONLY|O_CLOEXEC);
    if(status_fd<0)return 69;
    ssize_t length;do {length=read(status_fd,status,sizeof(status)-1);}while(length<0 && errno==EINTR);
    close(status_fd);
    if(length<=0)return 69;
    status[length]='\0';
    char* end=std::strchr(status,' ');if(!end)return 69;*end='\0';
    unsigned long long pages=0;const long page_size=sysconf(_SC_PAGESIZE);
    if(page_size<=0 || !integer(status,pages) || !pages
            || pages>bytes/static_cast<unsigned long long>(page_size))return 69;
    // Keep descriptors 0-4: standard streams and either the two passed
    // memfds or the serve socket and /dev/null. No MPI descriptors survive exec.
    DIR* directory=opendir("/proc/self/fd");
    if(!directory)return 67;
    const int own=dirfd(directory);
    while(dirent* entry=readdir(directory)) {
        unsigned long long fd=0;
        if(integer(entry->d_name,fd) && fd>4 && fd!=static_cast<unsigned>(own)
                && fd<=INT_MAX)close(static_cast<int>(fd));
    }
    closedir(directory);
    char* args[]={argv[1],nullptr,nullptr,nullptr,nullptr};
    if(serve)args[1]=argv[2];
    else if(argc==5) {args[1]=argv[3];args[2]=argv[4];args[3]=argv[2];}
    execve(argv[1],args,environ);
    return 68;
}
