// MPI and Python data adapters; protocol ordering/packing stays in protocol.hpp.
#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <limits>
#include "protocol_bindings.h"
#include "array_bindings.h"
#include <mpi.h>
#include "../../cpp/numerics_cpp/mpi_check.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;
namespace contact_bridge {
namespace {
// Fixed pair datatype keeps SUM/MAX roles aligned even if MPI chunks a message.
// No Python callback, allocation or timing instrumentation runs in the collective.
void combine_mixed_pairs(void* source,void* destination,int* count,MPI_Datatype*) noexcept {
    const auto* a=static_cast<const ck::ContactReductionPair*>(source);
    auto* b=static_cast<ck::ContactReductionPair*>(destination);
    for(int i=0;i<*count;++i) {
        b[i].sum=a[i].sum+b[i].sum;
        // NaN on either side survives every combine order; -inf stays the identity.
        // Paired SUM/MAX plans only; maxima-only plans and maximum() use MPI_MAX.
        b[i].maximum=(std::isnan(a[i].maximum)||a[i].maximum>b[i].maximum) ? a[i].maximum : b[i].maximum;
    }
}

class MixedReduction final {
    using Pair=ck::ContactReductionPair;
    static_assert(sizeof(Pair)==2*sizeof(double));
    static_assert(offsetof(Pair,sum)==0 && offsetof(Pair,maximum)==sizeof(double));
    MPI_Comm comm=MPI_COMM_NULL;
    MPI_Datatype datatype=MPI_DATATYPE_NULL;
    MPI_Op operation=MPI_OP_NULL;
    py::object communicator;
    std::vector<Pair> input,output;
    static size_t checked_width(int width) {
        if(width<1) throw py::value_error("mixed reduction width must be positive");
        return size_t(width);
    }
    void require_main_thread() const {
        int initialized=0,finalized=0,main=0;
        ballistic_mpi::check(MPI_Initialized(&initialized),comm,"MPI_Initialized");
        if(initialized) ballistic_mpi::check(MPI_Finalized(&finalized),comm,"MPI_Finalized");
        if(!initialized || finalized) throw std::runtime_error("mixed reduction requires live MPI");
        ballistic_mpi::check(MPI_Is_thread_main(&main),comm,"MPI_Is_thread_main");
        if(!main) throw std::runtime_error("mixed reduction requires the initializing thread");
    }
    py::array_t<double> view(std::vector<Pair>& values) {
        return py::array_t<double>(
            {py::ssize_t(values.size()),py::ssize_t(2)},
            {py::ssize_t(sizeof(Pair)),py::ssize_t(sizeof(double))},
            &values.front().sum,py::cast(this));
    }
public:
    MixedReduction(py::object owner,int width):communicator(std::move(owner)),
        input(checked_width(width)),output(size_t(width)) {
        comm=MPI_Comm_f2c(communicator.attr("py2f")().cast<MPI_Fint>());
        if(comm==MPI_COMM_NULL) throw py::value_error("mixed reduction requires a communicator");
        require_main_thread();
        for(auto& pair:input) { pair.sum=0.;pair.maximum=-std::numeric_limits<double>::infinity(); }
        ballistic_mpi::check(MPI_Type_contiguous(2,MPI_DOUBLE,&datatype),comm,"MPI_Type_contiguous");
        ballistic_mpi::check(MPI_Type_commit(&datatype),comm,"MPI_Type_commit");
        ballistic_mpi::check(MPI_Op_create(&combine_mixed_pairs,1,&operation),comm,"MPI_Op_create");
    }
    ~MixedReduction() {
        int finalized=0;
        ballistic_mpi::check(MPI_Finalized(&finalized),comm,"MPI_Finalized");
        if(!finalized) {
            if(operation!=MPI_OP_NULL) ballistic_mpi::check(MPI_Op_free(&operation),comm,"MPI_Op_free");
            if(datatype!=MPI_DATATYPE_NULL) ballistic_mpi::check(MPI_Type_free(&datatype),comm,"MPI_Type_free");
        }
    }
    MixedReduction(const MixedReduction&)=delete;
    MixedReduction& operator=(const MixedReduction&)=delete;
    py::array_t<double> inputs() { return view(input); }
    py::array_t<double> results() { return view(output); }
    void reduce() {
        require_main_thread();
        ballistic_mpi::check(MPI_Allreduce(input.data(),output.data(),int(input.size()),datatype,operation,comm),
                             comm,"MPI_Allreduce mixed SUM/MAX");
    }
};

class MpiCommunication final : public ck::ContactCommunication {
    MPI_Comm comm=MPI_COMM_NULL;
    MPI_Datatype mixed_type=MPI_DATATYPE_NULL;
    MPI_Op mixed_op=MPI_OP_NULL;
    std::array<std::vector<int>,4> integer_work;
    std::vector<MPI_Request> peer_count_requests;
    void reduce(std::vector<double>& values,MPI_Op operation) {
        require_main_thread();
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Allreduce(MPI_IN_PLACE,values.data(),int(values.size()),MPI_DOUBLE,operation,comm),comm,"MPI_Allreduce");
            ++calls.allreduce;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
    }
public:
    explicit MpiCommunication(int handle) {
        require_main_thread(); identity=handle; comm=MPI_Comm_f2c(MPI_Fint(handle));
        if(comm==MPI_COMM_NULL) throw std::invalid_argument("contact communication requires a communicator");
        ballistic_mpi::check(MPI_Comm_rank(comm,&rank),comm,"MPI_Comm_rank"); ballistic_mpi::check(MPI_Comm_size(comm,&size),comm,"MPI_Comm_size");
        for(auto& buffer:integer_work) buffer.resize(size+1);
        peer_count_requests.resize(size_t(size)*2,MPI_REQUEST_NULL);
        ballistic_mpi::check(MPI_Type_contiguous(2,MPI_DOUBLE,&mixed_type),comm,"MPI_Type_contiguous"); ballistic_mpi::check(MPI_Type_commit(&mixed_type),comm,"MPI_Type_commit");
        ballistic_mpi::check(MPI_Op_create(&combine_mixed_pairs,1,&mixed_op),comm,"MPI_Op_create");
    }
    ~MpiCommunication() override {
        int finalized=0; ballistic_mpi::check(MPI_Finalized(&finalized),comm,"MPI_Finalized");
        if(!finalized) {
            if(mixed_op!=MPI_OP_NULL) ballistic_mpi::check(MPI_Op_free(&mixed_op),comm,"MPI_Op_free");
            if(mixed_type!=MPI_DATATYPE_NULL) ballistic_mpi::check(MPI_Type_free(&mixed_type),comm,"MPI_Type_free");
        }
    }
    void require_main_thread() const override {
        int initialized=0,finalized=0,main=0;
        ballistic_mpi::check(MPI_Initialized(&initialized),comm,"MPI_Initialized"); if(initialized) ballistic_mpi::check(MPI_Finalized(&finalized),comm,"MPI_Finalized");
        if(!initialized || finalized) throw std::runtime_error("contact communication requires live MPI");
        ballistic_mpi::check(MPI_Is_thread_main(&main),comm,"MPI_Is_thread_main");
        if(!main) throw std::runtime_error("contact MPI must run on the initializing thread");
    }
    void maximum(std::vector<double>& values) override { reduce(values,MPI_MAX); }
    void minimum(std::vector<double>& values) override { reduce(values,MPI_MIN); }
    void sum(std::vector<double>& values) override { reduce(values,MPI_SUM); }
    void mixed(std::vector<ck::ContactReductionPair>& values) override {
        require_main_thread();
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Allreduce(MPI_IN_PLACE,values.data(),int(values.size()),mixed_type,mixed_op,comm),comm,"MPI_Allreduce");
            ++calls.allreduce;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
    }
    void counts(const ck::Ids& send,ck::Ids& receive) override {
        require_main_thread();
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Alltoall(send.data(),1,MPI_INT64_T,receive.data(),1,MPI_INT64_T,comm),comm,"MPI_Alltoall");
            ++calls.alltoall;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
    }
    // a lending window's reply counts: the same exchange as counts(), nonblocking. Its time is booked by
    // agreed_counts (the whole wait); a request never left incomplete is waited out before its buffers go.
    struct PendingAlltoall final : ck::PendingCounts {
        MPI_Comm comm=MPI_COMM_NULL;
        MPI_Request request=MPI_REQUEST_NULL;
        bool test() override {
            int done=0; ballistic_mpi::check(MPI_Test(&request,&done,MPI_STATUS_IGNORE),comm,"MPI_Test"); return done!=0;
        }
        ~PendingAlltoall() override { if(request!=MPI_REQUEST_NULL) ballistic_mpi::check(MPI_Wait(&request,MPI_STATUS_IGNORE),comm,"MPI_Wait"); }
    };
    std::unique_ptr<ck::PendingCounts> start_counts(const ck::Ids& send,ck::Ids& receive) override {
        require_main_thread();
        auto pending=std::make_unique<PendingAlltoall>(); pending->comm=comm;
        ballistic_mpi::check(MPI_Ialltoall(send.data(),1,MPI_INT64_T,receive.data(),1,MPI_INT64_T,comm,&pending->request),comm,"MPI_Ialltoall");
        ++calls.ialltoall;
        return pending;
    }
    ck::Node peer_counts(const ck::Ids& send,ck::Ids& receive,int begin,int end,bool replies,bool lend) override {
        require_main_thread();
        // A lending reply window keeps every rank available until every
        // borrower has finished. Unrelated sparse partners could otherwise
        // finish early and withdraw their cores before a late borrower asks.
        // The request's existing global MAX already chose this path.
        if(lend) return ck::ContactCommunication::peer_counts(send,receive,begin,end,replies,true);
        // All storage was prepared before this exchange: rank-sized count
        // arrays in the peer protocol's execution agreement, request slots in
        // this adapter's construction. Nothing allocates after a peer posts.
        const auto started=std::chrono::steady_clock::now();
        int used=0,words=0;
        for(int shift=begin;shift<end;++shift) {
            const int peer=(rank+(replies ? shift : size-shift))%size;
            if(peer==rank) continue;
            ballistic_mpi::check(MPI_Irecv(&receive[size_t(peer)],1,MPI_INT64_T,peer,311,comm,
                                          &peer_count_requests[size_t(used++)]),comm,"MPI_Irecv peer count");
            ++words; ++calls.irecv;
        }
        for(int shift=begin;shift<end;++shift) {
            const int peer=(rank+(replies ? size-shift : shift))%size;
            if(peer==rank) continue;
            ballistic_mpi::check(MPI_Isend(&send[size_t(peer)],1,MPI_INT64_T,peer,311,comm,
                                          &peer_count_requests[size_t(used++)]),comm,"MPI_Isend peer count");
            ++calls.isend;
        }
        struct Pending final:ck::PendingCounts {
            MPI_Comm comm; MPI_Request* requests; int count; bool complete=false;
            Pending(MPI_Comm c,MPI_Request* r,int n):comm(c),requests(r),count(n) {}
            bool test() override {
                int done=0;
                ballistic_mpi::check(MPI_Testall(count,requests,&done,MPI_STATUSES_IGNORE),comm,"MPI_Testall peer counts");
                return complete=done!=0;
            }
        } pending(comm,peer_count_requests.data(),used);
        // All sends and receives are posted before lending. Each lender keeps
        // MPI progress on its initializing thread and returns borrowed cores
        // before the following global allocation/error agreement.
        if(lend && lending) lending->lend(pending);
        if(!pending.complete) {
            ballistic_mpi::check(MPI_Waitall(used,peer_count_requests.data(),MPI_STATUSES_IGNORE),comm,"MPI_Waitall peer counts");
            ++calls.waitall;
        }
        calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        return words;
    }
    void ids(const ck::Ids& send,const ck::Ids& sc,const ck::Ids& so,ck::Ids& receive,const ck::Ids& rc,const ck::Ids& ro) override {
        require_main_thread();
        std::copy(sc.begin(),sc.end(),integer_work[0].begin()); std::copy(so.begin(),so.end(),integer_work[1].begin());
        std::copy(rc.begin(),rc.end(),integer_work[2].begin()); std::copy(ro.begin(),ro.end(),integer_work[3].begin());
        { const auto _t0=std::chrono::steady_clock::now(); ballistic_mpi::check(MPI_Alltoallv(send.data(),integer_work[0].data(),integer_work[1].data(),MPI_INT64_T,
                      receive.data(),integer_work[2].data(),integer_work[3].data(),MPI_INT64_T,comm),comm,"MPI_Alltoallv"); ++calls.alltoallv; calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count(); }
    }
    void values(const std::vector<double>& send,const ck::Ids& sc,const ck::Ids& so,
                std::vector<double>& receive,const ck::Ids& rc,const ck::Ids& ro) override {
        require_main_thread();
        std::copy(sc.begin(),sc.end(),integer_work[0].begin()); std::copy(so.begin(),so.end(),integer_work[1].begin());
        std::copy(rc.begin(),rc.end(),integer_work[2].begin()); std::copy(ro.begin(),ro.end(),integer_work[3].begin());
        { const auto _t0=std::chrono::steady_clock::now(); ballistic_mpi::check(MPI_Alltoallv(send.data(),integer_work[0].data(),integer_work[1].data(),MPI_DOUBLE,
                      receive.data(),integer_work[2].data(),integer_work[3].data(),MPI_DOUBLE,comm),comm,"MPI_Alltoallv"); ++calls.alltoallv; calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count(); }
    }
    struct Prepared final : ck::PreparedPackets {
        MpiCommunication& runtime;
        const ck::Packets& send;
        ck::Packets& receive;
        std::vector<MPI_Request> requests;
        Prepared(MpiCommunication& r,const ck::Packets& s,ck::Packets& v)
            :runtime(r),send(s),receive(v),requests(s.size()+v.size(),MPI_REQUEST_NULL) {}
        void transfer() override {
            runtime.require_main_thread(); size_t next=0;
            for(auto& packet:receive)
                ballistic_mpi::check(MPI_Irecv(packet.second.data(),int(packet.second.size()),MPI_BYTE,packet.first,310,runtime.comm,&requests[next++]),runtime.comm,"MPI_Irecv");
            for(const auto& packet:send)
                ballistic_mpi::check(MPI_Isend(packet.second.data(),int(packet.second.size()),MPI_BYTE,packet.first,310,runtime.comm,&requests[next++]),runtime.comm,"MPI_Isend");
            { const auto _t0=std::chrono::steady_clock::now(); ballistic_mpi::check(MPI_Waitall(int(requests.size()),requests.data(),MPI_STATUSES_IGNORE),runtime.comm,"MPI_Waitall"); runtime.calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count(); }
            runtime.calls.irecv+=ck::Node(receive.size()); runtime.calls.isend+=ck::Node(send.size()); ++runtime.calls.waitall;
        }
    };
    std::unique_ptr<ck::PreparedPackets> prepare_packets(const ck::Packets& send,ck::Packets& receive) override {
        return std::make_unique<Prepared>(*this,send,receive);
    }
    void directory(const ck::Bytes& send,ck::Bytes& receive) override {
        require_main_thread();
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Allgather(send.data(),int(send.size()),MPI_BYTE,receive.data(),int(send.size()),MPI_BYTE,comm),comm,"MPI_Allgather");
            ++calls.allgather;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
    }
    std::vector<std::string> messages(const std::string& message) override {
        require_main_thread();
        const auto local=message.substr(0,4096);
        const int count=int(local.size());
        std::vector<int> counts(size),offsets(size+1,0);
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,comm),comm,"MPI_Allgather");
            ++calls.allgather;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
        auto wide_offsets=ck::prefix_offsets(ck::Ids(counts.begin(),counts.end()));
        if(wide_offsets.back()>std::numeric_limits<int>::max()) throw std::runtime_error("contact error payload exceeds MPI count limit");
        std::copy(wide_offsets.begin(),wide_offsets.end(),offsets.begin());
        std::string all(size_t(offsets.back()),'\0');
        {
            const auto _t0=std::chrono::steady_clock::now();
            ballistic_mpi::check(MPI_Allgatherv(local.data(),count,MPI_CHAR,all.data(),counts.data(),offsets.data(),MPI_CHAR,comm),comm,"MPI_Allgatherv");
            ++calls.allgatherv;
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
        std::vector<std::string> result; result.reserve(size);
        for(int peer=0;peer<size;++peer) result.emplace_back(all.data()+offsets[peer],size_t(counts[peer]));
        return result;
    }
};
// The node-shared lines of lend-only core lending: ONE MPI_Win_allocate_shared window per process, a
// setup-time collective over the shared-memory node communicator (MPI_Comm_split_type, the window, one
// MPI_Barrier) entered by every rank at the first lending controller's construction and reused by later ones. The
// step loop makes no window or one-sided call: core_lending.hpp reads and writes the lines with atomics and futexes.
// The setup calls are counted (node_lending_setup_calls, added to the communication record by the Python owner).
// Released collectively by release_node_lending (the driver's exit handler), else by MPI_Finalize.
// With the constitutive window (hypo), the SAME allocation holds a second array of lines after contact lending's
// -- the constitutive window's own lines and sequence  -- so the setup calls stay the same
// three; the constitutive lending NodeLending shares contact lending's pool record (one pin record per pool thread) and each checks the other's word.
struct NodeLendingWindow {
    MPI_Win window=MPI_WIN_NULL;
    std::shared_ptr<ck::NodeLending> lending;
    std::shared_ptr<ck::HypoLending> hypo;   // the constitutive window over the second line array, or null
    int identity=0,team_max=0,pad=-1;   // pad: bytes from rank 0's segment base up to the 64-byte-aligned lines
    bool with_hypo=false;
    std::string error;
    std::int64_t split_type=0,win_allocate_shared=0,barrier=0,win_free=0;
    ck::Node setup_allreduce=0,setup_allgather=0,setup_allgatherv=0;
    std::int64_t ibarrier=0;                    // the constitutive windows' MPI_Ibarrier posts (one per update)
};
NodeLendingWindow& node_lending_window() { static NodeLendingWindow window; return window; }
py::dict lending_record(const ck::LendCounters& c,bool maxima) {
    py::dict out;
    for(const auto& [name,value]:c.scalars()) out[py::str(name)]=value;
    out["grants_by_class"]=py::make_tuple(c.grants_by_class[0],c.grants_by_class[1],c.grants_by_class[2],c.grants_by_class[3]);
    py::list counts,sums,maxima_values,regions,bins;
    for(int k=0;k<ck::LEND_CLASSES;++k) {
        counts.append(c.start_count[k]); sums.append(c.start_ns_sum[k]); regions.append(c.start_regions[k]);
        if(maxima) maxima_values.append(c.start_ns_max[k]);
        py::list row; for(int b=0;b<ck::LEND_BINS;++b) row.append(c.start_bins[k][b]); bins.append(row);
    }
    out["start_count"]=counts; out["start_ns_sum"]=sums;
    if(maxima) out["start_ns_max"]=maxima_values;
    out["start_bins"]=bins; out["start_regions"]=regions;
    py::list first,full;
    for(int b=0;b<ck::LEND_BINS;++b) { first.append(c.ramp_first_bins[b]); full.append(c.ramp_full_bins[b]); }
    out["ramp_first_bins"]=first; out["ramp_full_bins"]=full;
    return out;
}
// the constitutive window's started MPI_Ibarrier: test() is MPI_Test; a request never left incomplete
struct PendingBarrier final : ck::PendingCounts {
    MPI_Comm comm=MPI_COMM_NULL;
    MPI_Request request=MPI_REQUEST_NULL;
    bool test() override { int done=0; ballistic_mpi::check(MPI_Test(&request,&done,MPI_STATUS_IGNORE),comm,"MPI_Test"); return done!=0; }
    ~PendingBarrier() override { if(request!=MPI_REQUEST_NULL) ballistic_mpi::check(MPI_Wait(&request,MPI_STATUS_IGNORE),comm,"MPI_Wait"); }
};
}  // namespace
std::shared_ptr<ck::CoreLending> contact_node_lending(int handle,int team_max,std::string& error,bool hypo) {
    auto& w=node_lending_window();
    if(w.lending) {
        error=w.identity!=handle || w.team_max!=team_max
            ? "core lending was set up for another communicator or reply team"
            : w.with_hypo!=hypo ? "core lending was set up with another constitutive lending window" : w.error;
        return w.lending;
    }
    const int arrays=hypo ? 2 : 1;
    MPI_Comm comm=MPI_Comm_f2c(MPI_Fint(handle));
    int world=0; ballistic_mpi::check(MPI_Comm_rank(comm,&world),comm,"MPI_Comm_rank");
    MPI_Comm node=MPI_COMM_NULL;
    ballistic_mpi::check(MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,world,MPI_INFO_NULL,&node),comm,"MPI_Comm_split_type"); ++w.split_type;
    int node_rank=0,node_size=1; ballistic_mpi::check(MPI_Comm_rank(node,&node_rank),comm,"MPI_Comm_rank"); ballistic_mpi::check(MPI_Comm_size(node,&node_size),comm,"MPI_Comm_size");
    void* base=nullptr;
    // One cache-aligned LendLine record per node rank plus alignment space.
    // Every rank aligns rank zero's allocation to 64 bytes (core_lending.hpp).
    // and, with the constitutive window, a second array of node_size lines after it in the same allocation
    ballistic_mpi::check(MPI_Win_allocate_shared(node_rank==0 ? MPI_Aint(ck::lend_window_bytes(arrays*node_size)) : MPI_Aint(0),1,MPI_INFO_NULL,
                            node,&base,&w.window),comm,"MPI_Win_allocate_shared"); ++w.win_allocate_shared;
    MPI_Aint bytes=0; int unit=0;
    ballistic_mpi::check(MPI_Win_shared_query(w.window,0,&bytes,&unit,&base),comm,"MPI_Win_shared_query");
    auto* lines=ck::lend_lines_in(base,size_t(std::max<MPI_Aint>(bytes,0)),arrays*node_size,&w.pad);
    std::string local;
    int home=-1;
#if defined(__linux__)
    cpu_set_t mask; CPU_ZERO(&mask);
    if(sched_getaffinity(0,sizeof(mask),&mask)==0 && CPU_COUNT(&mask)==1)
        for(int cpu=0;cpu<CPU_SETSIZE;++cpu) if(CPU_ISSET(cpu,&mask)) home=cpu;
#endif
    if(home<0) local="core lending needs every rank bound to exactly one logical CPU (hardware thread); use mpirun --map-by core:HWTCPUS --bind-to hwthread";
    if(local.empty())   // fail-closed, local: the idle team must sleep at once
        local=ck::lend_wait_policy_error(std::getenv("OMP_WAIT_POLICY"),std::getenv("GOMP_SPINCOUNT"));
    if(!lines) {
        if(local.empty()) local="core lending: the node window holds "+std::to_string(std::int64_t(bytes))+" bytes, fewer than "+
            std::to_string(ck::lend_window_bytes(arrays*node_size))+" for "+std::to_string(arrays)+
            " record(s) of "+std::to_string(sizeof(ck::LendLine))+" bytes (64-byte aligned) per node rank";
    } else {
        for(int a=0;a<arrays;++a) {   // this rank's line in each array: contact lending's, then the constitutive window's
            ck::LendLine& own=lines[a*node_size+node_rank];
            std::memset(&own,0,sizeof(own));
            own.home_cpu=home; own.node_rank=node_rank; own.world_rank=world;
            ck::lend_store(&own.word,ck::lend_word(0u,0u,ck::LEND_OWNED));
        }
    }
    ballistic_mpi::check(MPI_Barrier(node),comm,"MPI_Barrier"); ++w.barrier;    // every line is published before any rank reads its neighbours'
    ballistic_mpi::check(MPI_Comm_free(&node),comm,"MPI_Comm_free");
    w.lending=std::make_shared<ck::NodeLending>(lines,node_rank,node_size,team_max);
    if(local.empty()) local=w.lending->setup();
    if(hypo && lines) {
        // the constitutive window: its own lines and sequence, contact lending's pool record, the cross-mechanism witness
        auto own=std::make_shared<ck::NodeLending>(lines+node_size,node_rank,node_size,team_max);
        if(local.empty()) local=own->setup_broker();
        if(local.empty()) local=own->share_team(*w.lending);
        if(local.empty()) local=own->verify_team();   // the pool threads equal the contact team's, else refused
        own->set_sibling(lines);
        w.lending->set_sibling(lines+node_size);
        w.hypo=std::make_shared<ck::HypoLending>(own);
        w.hypo->threads_setup=ck::NodeLending::process_threads();
    }
    // (the construction agreement prefixes the rank)
    w.identity=handle; w.team_max=team_max; w.with_hypo=hypo; w.error=local; error=local;
    return w.lending;
}
void release_contact_node_lending() {
    auto& w=node_lending_window();
    if(w.lending) w.lending->detach();   // later lending calls only test their exchange
    if(w.hypo && w.hypo->lending) w.hypo->lending->detach();   // later windows only wait out their Ibarrier
    int finalized=0; ballistic_mpi::check(MPI_Finalized(&finalized),MPI_COMM_WORLD,"MPI_Finalized");
    if(!finalized && w.window!=MPI_WIN_NULL) { ballistic_mpi::check(MPI_Win_free(&w.window),MPI_COMM_WORLD,"MPI_Win_free"); ++w.win_free; }
    w.window=MPI_WIN_NULL;
}
py::dict contact_lending_record() {
    const auto& w=node_lending_window();
    if(!w.lending) return py::dict();
    auto out=lending_record(w.lending->counters,true);
    auto hypo=contact_hypo_lending_record();
    if(hypo.size()) out["i6c"]=hypo;
    return out;
}
// Optional MPI/transport inspection; the CLI does not publish this probe.
// Production peer lending
// posts bounded counts directly outside lending windows. Lending replies
// retain the admitted libnbc all-to-all posting behavior and global horizon.
py::dict mpi_runtime_selection() {
    py::dict out;
    char version[MPI_MAX_LIBRARY_VERSION_STRING]; int length=0;
    if(MPI_Get_library_version(version,&length)!=MPI_SUCCESS) throw std::runtime_error("MPI library-version metadata is unavailable");
    out["library_version"]=std::string(version,size_t(std::max(length,0)));
    py::dict variables;
    int provided=0;
    if(MPI_T_init_thread(MPI_THREAD_SINGLE,&provided)==MPI_SUCCESS) {
        int count=0;
        if(MPI_T_cvar_get_num(&count)!=MPI_SUCCESS) count=0; // optional metadata, never a transport buffer
        for(int index=0;index<count;++index) {
            char name[256]; int name_length=sizeof(name); char text[256]; int text_length=sizeof(text);
            int verbosity=0,bind=0,scope=0; MPI_Datatype type=MPI_DATATYPE_NULL; MPI_T_enum enumeration;
            if(MPI_T_cvar_get_info(index,name,&name_length,&verbosity,&type,&enumeration,text,&text_length,&bind,&scope)!=MPI_SUCCESS)
                continue;
            const std::string key(name);
            const bool wanted=key=="coll" || key=="coll_tuned_use_dynamic_rules" ||
                key.rfind("coll_tuned_alltoall",0)==0 || key.rfind("coll_libnbc_",0)==0 ||
                (key.rfind("coll_",0)==0 && key.size()>9 && key.compare(key.size()-9,9,"_priority")==0);
            if(!wanted || bind!=MPI_T_BIND_NO_OBJECT) continue;
            MPI_T_cvar_handle cvar; int elements=0;
            if(MPI_T_cvar_handle_alloc(index,nullptr,&cvar,&elements)!=MPI_SUCCESS) continue;
            if(type==MPI_CHAR) {
                std::vector<char> buffer(size_t(std::max(elements,1))+1,0);
                if(MPI_T_cvar_read(cvar,buffer.data())==MPI_SUCCESS) variables[py::str(key)]=std::string(buffer.data());
            } else if(elements==1 && (type==MPI_INT || type==MPI_UNSIGNED)) {
                int value=0; if(MPI_T_cvar_read(cvar,&value)==MPI_SUCCESS) variables[py::str(key)]=value;
            } else if(elements==1 && (type==MPI_UNSIGNED_LONG || type==MPI_UNSIGNED_LONG_LONG)) {
                unsigned long long value=0; if(MPI_T_cvar_read(cvar,&value)==MPI_SUCCESS) variables[py::str(key)]=value;
            } else if(elements==1 && type==MPI_DOUBLE) {
                double value=0.; if(MPI_T_cvar_read(cvar,&value)==MPI_SUCCESS) variables[py::str(key)]=value;
            }
            MPI_T_cvar_handle_free(&cvar);
        }
        MPI_T_finalize();
    }
    out["coll_variables"]=variables;
    return out;
}
namespace {
using Doubles=py::array_t<double,py::array::forcecast>;
ck::Ids identities(py::handle object) {
    auto raw=py::array::ensure(object);
    if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u'))
        throw py::value_error("contact identities must be a one-dimensional integer array");
    if(raw.dtype().kind()=='u') {
        auto values=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
        if(!values) throw py::value_error("cannot convert unsigned contact identities");
        for(py::ssize_t i=0;i<values.size();++i) {
            uint64_t value;
            std::memcpy(&value,reinterpret_cast<const char*>(values.data())+i*sizeof(value),sizeof(value));
            if(value>uint64_t(std::numeric_limits<ck::Node>::max()))
                throw py::value_error("contact identity exceeds signed int64");
        }
    }
    auto values=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>::ensure(raw);
    if(!values) throw py::value_error("cannot convert signed contact identities");
    ck::Ids result(size_t(values.size()));
    if(!result.empty()) std::memcpy(result.data(),values.data(),result.size()*sizeof(ck::Node));
    return result;
}
ck::MatrixView matrix(Doubles& array) {
    if(array.ndim()!=2) throw py::value_error("contact fields must be two-dimensional");
    // NumPy can describe unaligned doubles and byte strides which are not
    // multiples of sizeof(double). MatrixView uses typed element strides;
    // normalize only those exceptional read-only inputs before borrowing them.
    if(reinterpret_cast<std::uintptr_t>(array.data())%alignof(double)
            || array.strides(0)%ptrdiff_t(sizeof(double))
            || array.strides(1)%ptrdiff_t(sizeof(double))) {
        py::array_t<double> aligned({array.shape(0),array.shape(1)});
        const auto* bytes=reinterpret_cast<const char*>(array.data());
        for(py::ssize_t i=0;i<array.shape(0);++i)
            for(py::ssize_t j=0;j<array.shape(1);++j)
                std::memcpy(aligned.mutable_data(i,j),bytes+i*array.strides(0)+j*array.strides(1),sizeof(double));
        array=std::move(aligned);
    }
    return {array.data(),size_t(array.shape(0)),size_t(array.shape(1)),
            array.strides(0)/ptrdiff_t(sizeof(double)),array.strides(1)/ptrdiff_t(sizeof(double))};
}
struct ExchangeBoundary {
    std::shared_ptr<ck::ContactCommunication> comm;
    std::unique_ptr<ck::NativeOwnerExchange> native;
    ck::TransportStats stats;
    bool busy=false;
    ExchangeBoundary(std::shared_ptr<ck::ContactCommunication> communicator,std::unique_ptr<ck::NativeOwnerExchange> exchange)
        :comm(std::move(communicator)),native(std::move(exchange)) {}
    void idle() const { if(busy) throw std::runtime_error("native contact exchange is already active"); }
    struct Lease {
        ExchangeBoundary& owner;
        explicit Lease(ExchangeBoundary& x):owner(x) { x.idle(); x.comm->require_main_thread(); x.busy=true; }
        ~Lease() { owner.busy=false; }
    };
    ExchangeBoundary(int handle,py::handle numbers,py::handle ownership):comm(contact_communicator(handle)) {
        auto lookup=std::make_shared<ck::IndexMap>();
        auto owned=std::make_shared<std::vector<unsigned char>>();
        comm->phase("contact native ownership inputs",[&] {
            const auto ids=identities(numbers);
            auto mask=py::array_t<bool,py::array::c_style | py::array::forcecast>::ensure(ownership);
            if(!mask || mask.ndim()!=1 || size_t(mask.size())!=ids.size()) throw py::value_error("contact ownership layout disagrees");
            owned->assign(mask.data(),mask.data()+mask.size());
            for(size_t i=0;i<ids.size();++i) if(!lookup->emplace(ids[i],ck::Node(i)).second)
                throw py::value_error("duplicate contact local identity");
        });
        native=std::make_unique<ck::NativeOwnerExchange>(comm,lookup,owned);
    }
    void build(py::handle numbers,py::handle owners) {
        Lease lease(*this);
        ck::Ids ids,hosts; std::string error;
        try { ids=identities(numbers); hosts=identities(owners); }
        catch(const std::exception& exception) { error=exception.what(); }
        py::gil_scoped_release release; native->build_route(ids,hosts,stats,{},error);
    }
    py::array fetch(py::list fields) {
        Lease lease(*this);
        std::vector<Doubles> arrays;
        std::vector<ck::MatrixView> blocks; std::string error;
        try { for(auto field:fields) { arrays.push_back(py::cast<Doubles>(field)); blocks.push_back(matrix(arrays.back())); } }
        catch(const std::exception& exception) { error=exception.what(); }
        const std::vector<double>* result;
        { py::gil_scoped_release release; result=&native->fetch(blocks,stats,error); }
        auto out=copied_array(*result);
        out.resize({py::ssize_t(native->route->nodes.size()),py::ssize_t(native->width())});
        return out;
    }
    py::tuple assemble(py::handle field) {
        Lease lease(*this);
        Doubles array; ck::MatrixView view; std::string error;
        try { array=py::cast<Doubles>(field); view=matrix(array); }
        catch(const std::exception& exception) { error=exception.what(); }
        std::optional<ck::NativeOwnerAssembly> result;
        {
            py::gil_scoped_release release;
            comm->phase("contact return payload preparation",[&] {
                if(!error.empty()) throw std::invalid_argument(error);
                native->prepare_return(view,stats);
            });
            native->transfer(false,stats); result.emplace(native->consume_return());
        }
        auto values=copied_array(result->values);
        values.resize({py::ssize_t(result->rows.size()),py::ssize_t(result->width)});
        return py::make_tuple(copied_array(result->rows),values);
    }
    py::dict route() const {
        idle(); py::dict out;
        if(!native->route) return out;
        const auto& r=*native->route;
#define FIELD(name) out[#name]=copied_array(r.name)
        FIELD(nodes); FIELD(hosts); FIELD(order); FIELD(request_counts); FIELD(owner_counts);
        FIELD(request_offsets); FIELD(owner_offsets); FIELD(local_rows); FIELD(owner_nodes);
#undef FIELD
        return out;
    }
    py::dict counters() const {
        idle(); py::dict out;
#define FIELD(name) out[#name]=stats.name
        FIELD(received_bytes); FIELD(routing_bytes); FIELD(field_bytes); FIELD(plan_builds); FIELD(plan_reuses); FIELD(buffer_allocations);
#undef FIELD
        const auto& c=comm->calls;
        out["Allreduce"]=c.allreduce; out["Alltoall"]=c.alltoall; out["Alltoallv"]=c.alltoallv;
        out["Allgather"]=c.allgather; out["Allgatherv"]=c.allgatherv;
        return out;
    }
};
} // namespace
std::shared_ptr<ck::ContactCommunication> contact_communicator(int handle) { return std::make_shared<MpiCommunication>(handle); }
void bind_protocol(py::module_& module) {
    py::class_<MixedReduction>(module,"NativeMixedReduction")
        .def(py::init<py::object,int>())
        .def_property_readonly("input",&MixedReduction::inputs)
        .def_property_readonly("output",&MixedReduction::results)
        .def("reduce",&MixedReduction::reduce,py::call_guard<py::gil_scoped_release>());
    py::class_<ExchangeBoundary>(module,"NativeOwnerExchange")
        .def(py::init<int,py::handle,py::handle>())
        .def("build",&ExchangeBoundary::build)
        .def("fetch",&ExchangeBoundary::fetch)
        .def("assemble",&ExchangeBoundary::assemble)
        .def_property_readonly("route",&ExchangeBoundary::route)
        .def_property_readonly("counters",&ExchangeBoundary::counters)
        .def("fork",[](ExchangeBoundary& source) {
            source.idle();
            return std::make_unique<ExchangeBoundary>(source.comm,std::make_unique<ck::NativeOwnerExchange>(source.native->fork()));
        })
        .def("compose",[](ExchangeBoundary& target,py::handle nodes,py::handle hosts,py::list sources) {
            ExchangeBoundary::Lease lease(target);
            auto numbers=identities(nodes),owners=identities(hosts);
            std::vector<std::shared_ptr<const ck::NativeOwnerRoute>> routes;
            for(auto object:sources) {
                auto& source=object.cast<ExchangeBoundary&>(); source.idle();
                if(source.comm->identity!=target.comm->identity) throw py::value_error("contact route communicators disagree");
                routes.push_back(source.native->route);
            }
            py::gil_scoped_release release; target.native->compose_routes(numbers,owners,routes,target.stats);
        });
    // the lending window's collective release (every rank, at exit), its setup-call counts, this process's
    // cumulative lending counters (read only; empty before the first lending controller), and the optional runtime probe
    module.def("release_node_lending",&release_contact_node_lending);
    module.def("node_lending_setup_calls",[] {
        const auto& w=node_lending_window(); py::dict out;
        out["Comm_split_type"]=w.split_type; out["Win_allocate_shared"]=w.win_allocate_shared; out["Barrier"]=w.barrier;
        out["Win_free"]=w.win_free;
        out["Allreduce"]=w.setup_allreduce; out["Allgather"]=w.setup_allgather; out["Allgatherv"]=w.setup_allgatherv;
        return out;
    });
    module.def("node_lending_counters",[] {
        const auto& w=node_lending_window(); py::dict out;
        if(w.lending) {
            out=lending_record(w.lending->counters,false);
            out["window_pad"]=w.pad;
        }
        return out;
    });
    module.def("contact_lending_counters",&contact_lending_record);
    module.def("mpi_runtime_selection",&mpi_runtime_selection);
    // the constitutive lending window: the
    // borrower services table's address for the constitutive extension (0: no constitutive window set up), the
    // window itself (every rank, every constitutive update, immediately before the unchanged completion SUM: ONE
    // MPI_Ibarrier on that SUM's communicator, the lender loop on the constitutive window's lines while it is pending, the core reclaimed),
    // and the window's record (also in the contact metrics as lending['i6c'])
    // the node lending window created at SETUP, before the first constitutive
    // update, when the constitutive window is configured: contact_node_lending, the same setup-time collective of
    // every rank (Comm_split_type, Win_allocate_shared, Barrier) that the contact controller's construction would make
    // at its first evaluation; that construction then reuses it (communicator, team and constitutive window checked)
    // after this boundary agrees setup inputs and failures collectively. Returns "" on success; every rank raises
    // on refusal before a caller can bind the constitutive services.
    module.def("setup_node_lending",[](int handle,int team,bool hypo) {
        auto comm=contact_communicator(handle);
        std::string error;
        auto book=[&] {
            auto& w=node_lending_window();
            w.setup_allreduce+=comm->calls.allreduce;
            w.setup_allgather+=comm->calls.allgather;
            w.setup_allgatherv+=comm->calls.allgatherv;
        };
        try {
            py::gil_scoped_release release;
            std::vector<double> descriptor{double(team),-double(team),double(hypo),-double(hypo)};
            comm->phase("core lending setup inputs",[&] {
                if(team<2 || team>ck::LEND_TEAM_CAPACITY)
                    throw std::invalid_argument("core lending reply team must be between 2 and "+
                                                std::to_string(ck::LEND_TEAM_CAPACITY));
            },&descriptor);
            comm->phase("core lending setup agreement",[&] {
                if(descriptor[0]!=-descriptor[1] || descriptor[2]!=-descriptor[3])
                    throw std::invalid_argument("core lending configuration differs across ranks");
            });
            contact_node_lending(handle,team,error,hypo);
            comm->phase("core lending setup",[&] {
                if(!error.empty()) throw std::invalid_argument(error);
            });
        } catch(...) { book(); throw; }
        book();
        return error;
    },py::arg("handle"),py::arg("team"),py::arg("hypo"));
    // the services' address: 0 without a constitutive window or when its setup was refused (no lending then)
    module.def("constitutive_lending_services",[] {
        const auto& w=node_lending_window();
        return py::int_(w.hypo && w.error.empty() ? reinterpret_cast<std::uintptr_t>(&w.hypo->table) : std::uintptr_t(0));
    });
    module.def("constitutive_lend_window",[](int handle) {
        auto& w=node_lending_window();
        MPI_Comm comm=MPI_Comm_f2c(MPI_Fint(handle));
        if(comm==MPI_COMM_NULL) throw py::value_error("constitutive lending window: no communicator");
        py::gil_scoped_release release;
        PendingBarrier pending; pending.comm=comm;
        ballistic_mpi::check(MPI_Ibarrier(comm,&pending.request),comm,"MPI_Ibarrier"); ++w.ibarrier;
        if(w.hypo && w.error.empty()) w.hypo->window(pending);
        else { ballistic_mpi::check(MPI_Wait(&pending.request,MPI_STATUS_IGNORE),comm,"MPI_Wait"); pending.request=MPI_REQUEST_NULL; }
    },py::arg("handle"));
    module.def("constitutive_lending_counters",&contact_hypo_lending_record);
}
// the constitutive window's record: the constitutive lending NodeLending's counters (contact lending's scalars and its start / ramp bins), the
// window's own records (asks = forks, F_z per fork, the phase boundary, the posts) and both mechanisms' witnesses
py::dict contact_hypo_lending_record() {
    const auto& w=node_lending_window();
    py::dict out;
    if(!w.hypo || !w.hypo->lending) return out;
    const auto& h=*w.hypo;
    const auto& c=h.lending->counters;
    for(const auto& [name,value]:c.scalars()) out[py::str(name)]=value;
    out["cross_mechanism_anomalies"]=c.cross_mechanism_anomalies;
    out["cross_mechanism_anomalies_contact"]=w.lending ? w.lending->counters.cross_mechanism_anomalies : int64_t(0);
    py::list counts,sums,maxima,regions,bins;
    for(int k=0;k<ck::LEND_CLASSES;++k) {
        counts.append(c.start_count[k]); sums.append(c.start_ns_sum[k]); maxima.append(c.start_ns_max[k]);
        regions.append(c.start_regions[k]);
        py::list row; for(int b=0;b<ck::LEND_BINS;++b) row.append(c.start_bins[k][b]); bins.append(row);
    }
    out["grants_by_class"]=py::make_tuple(c.grants_by_class[0],c.grants_by_class[1],c.grants_by_class[2],c.grants_by_class[3]);
    out["start_count"]=counts; out["start_ns_sum"]=sums; out["start_ns_max"]=maxima; out["start_bins"]=bins;
    out["start_regions"]=regions;
    py::list first,full;
    for(int b=0;b<ck::LEND_BINS;++b) { first.append(c.ramp_first_bins[b]); full.append(c.ramp_full_bins[b]); }
    out["ramp_first_bins"]=first; out["ramp_full_bins"]=full;
    const auto& hc=h.hc;
    out["begins"]=hc.begins; out["forks"]=hc.forks; out["ends"]=hc.ends;
    out["fz_ns_sum"]=hc.fz_ns_sum; out["fz_ns_max"]=hc.fz_ns_max;
    py::list fz; for(int b=0;b<ck::HYPO_FZ_BINS;++b) fz.append(hc.fz_bins[b]); out["fz_bins_4us"]=fz;
    py::list fzn; for(int b=0;b<ck::HYPO_FZ_BINS;++b) fzn.append(hc.fz_nojoin_bins[b]); out["fz_nojoin_bins_4us"]=fzn;
    out["fz_nojoin_regions"]=hc.fz_nojoin_regions;
    // pool threads re-created at a team index, by mechanism (contact lending's tid_mismatch on each line set), and the
    // process's thread count at the setup and now (a docked pool keeps it)
    out["pool_recreated"]=c.tid_mismatch;
    out["pool_recreated_contact"]=w.lending ? w.lending->counters.tid_mismatch : int64_t(0);
    out["threads_setup"]=h.threads_setup; out["threads_now"]=ck::NodeLending::process_threads();
    out["master_work_ns"]=hc.master_work_ns; out["region_wall_ns"]=hc.region_wall_ns;
    out["gap_ns"]=hc.gap_ns; out["gap_waits"]=hc.gap_waits;
    out["windows"]=hc.windows; out["windows_unlent"]=hc.windows_unlent; out["window_ns"]=hc.window_ns;
    py::list wb; for(int b=0;b<ck::LEND_BINS;++b) wb.append(hc.window_bins[b]); out["window_bins"]=wb;
    out["ibarrier"]=w.ibarrier;
    out["window_pad"]=w.pad;
    return out;
}
} // namespace contact_bridge
