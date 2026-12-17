// Native sparse-contact protocol. Runtime-specific MPI calls are supplied by
// a C++ communicator adapter, never by Python callbacks. The serial numerical
// headers remain usable without MPI headers.
#pragma once
#include <atomic>
#include <chrono>
#include "state.hpp"
#include "core_lending.hpp"
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <map>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ck {
using Ids=std::vector<Node>;
using Bytes=std::vector<unsigned char>;
using Packets=std::map<int,Bytes>;
struct PreparedPackets {
    virtual ~PreparedPackets()=default;
    virtual void transfer()=0;
};
struct ProtocolCounters {
    Node allreduce=0,alltoall=0,alltoallv=0,allgather=0,allgatherv=0,isend=0,irecv=0,waitall=0;
    Node ialltoall=0;   // globally agreed lending replies retain the full lender-service horizon
    double seconds=0.;   // wall seconds this rank spent inside its MPI calls: the wait and the transfer
    double phase_work_seconds=0.;   // wall seconds of this rank's own work inside phase lambdas (before their agreement)
    std::map<std::string,double> phase_work_by_label;   // the same, per phase label
};
struct ContactReductionPair { double sum=0.,maximum=-INF; };
static_assert(sizeof(ContactReductionPair)==2*sizeof(double));
struct ContactCommunication {
    int rank=0,size=1,identity=0;
    ProtocolCounters calls;
    virtual ~ContactCommunication()=default;
    virtual void require_main_thread() const=0;
    virtual void maximum(std::vector<double>& values)=0;
    virtual void minimum(std::vector<double>& values)=0;
    virtual void sum(std::vector<double>& values)=0;
    virtual void mixed(std::vector<ContactReductionPair>&) {
        throw std::logic_error("contact mixed reduction is not installed");
    }
    virtual void counts(const Ids& send,Ids& receive)=0;
    virtual void ids(const Ids& send,const Ids& sc,const Ids& so,Ids& receive,const Ids& rc,const Ids& ro)=0;
    virtual void values(const std::vector<double>& send,const Ids& sc,const Ids& so,
                        std::vector<double>& receive,const Ids& rc,const Ids& ro)=0;
    virtual std::vector<std::string> messages(const std::string& message)=0;
    virtual std::unique_ptr<PreparedPackets> prepare_packets(const Packets&,Packets&) {
        throw std::logic_error("contact packet transport is not installed");
    }
    virtual void directory(const Bytes&,Bytes&) {
        throw std::logic_error("contact directory transport is not installed");
    }
    // core lending: the process's lending services (null: none) and the adapter's nonblocking count exchange
    // (null: not installed). The reply protocol enters a lending window only when both exist (execution contract).
    std::shared_ptr<CoreLending> lending;
    virtual std::unique_ptr<PendingCounts> start_counts(const Ids&,Ids&) { return nullptr; }
    // Known cyclic partners permit a bounded count handshake instead of a
    // dense all-to-all. Adapters without it retain the reference collective.
    // Return the number of nonself count words actually received.
    virtual Node peer_counts(const Ids& send,Ids& receive,int,int,bool,bool lend) {
        if(!lend) counts(send,receive);
        else {
            const auto started=std::chrono::steady_clock::now();
            auto pending=start_counts(send,receive);
            if(!pending) throw std::logic_error("contact nonblocking counts are not installed");
            if(lending) lending->lend(*pending);
            else while(!pending->test()) {}
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        }
        return size-1;
    }

    [[noreturn]] void fail(const std::string& error,const std::string& label) {
        std::string combined=label+": ";
        for(const auto& part:messages(error)) if(!part.empty()) { combined+=part; combined+="; "; }
        throw std::runtime_error(combined);
    }
    template<class Work> void phase(const std::string& label,Work&& work,std::vector<double>* evidence=nullptr,
                                   const std::string& prior_error={}) {
        require_main_thread();
        std::string error=prior_error;
        const auto _w0=std::chrono::steady_clock::now();
        try { if(error.empty()) work(); }
        catch(const std::exception& exception) { error="rank "+std::to_string(rank)+": "+exception.what(); }
        catch(...) { error="rank "+std::to_string(rank)+": unknown native contact failure"; }
        { const double _w=std::chrono::duration<double>(std::chrono::steady_clock::now()-_w0).count();
          calls.phase_work_seconds+=_w; calls.phase_work_by_label[label]+=_w; }
        std::vector<double> agreement(1+(evidence ? evidence->size() : 0),0.);
        agreement[0]=!error.empty();
        if(evidence) std::copy(evidence->begin(),evidence->end(),agreement.begin()+1);
        maximum(agreement);
        if(agreement[0]) fail(error,label);
        if(evidence) std::copy(agreement.begin()+1,agreement.end(),evidence->begin());
    }
    // lend : a lending window's reply counts -- the same counts and error sentinels through the adapter's
    // nonblocking exchange, entered by EVERY rank of the window (the choice is agreed upstream), during which this
    // rank lends its core (asleep while it is granted). That whole wait counts as MPI time; its MPI_Test calls are
    // counted apart, never among the compared call counts.
    Ids agreed_counts(Ids send,const std::string& error,const std::string& label,bool lend=false) {
        require_main_thread();
        if(!error.empty()) std::fill(send.begin(),send.end(),-1);
        Ids receive(size);
        if(!lend) counts(send,receive);
        else {
            const auto _t0=std::chrono::steady_clock::now();
            auto pending=start_counts(send,receive);
            if(!pending) throw std::logic_error("contact nonblocking counts are not installed");
            if(lending) lending->lend(*pending);
            else while(!pending->test()) {}
            calls.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count();
        }
        if(std::any_of(receive.begin(),receive.end(),[](Node n) { return n<0; })) fail(error,label);
        return receive;
    }
};
struct TransportStats {
    double reply_seconds=0.;   // this rank's time answering peers' search queries (local, no collective)
    double reply_consume_seconds=0.;   // decoding and merging the replies received (local, outside the phases)
    Node received_bytes=0,routing_bytes=0,field_bytes=0,plan_builds=0,plan_reuses=0,buffer_allocations=0;
    Node peer_messages=0,search_windows=0,search_count_exchanges=0;
    Node search_payloads_sent=0,search_payloads_received=0,search_bytes_sent=0,search_bytes_received=0;
    Node search_buffer_bytes_peak=0,search_peers_peak=0,query_points_peak=0,fallback_queries=0;
    // owner-reply answer regions run by roundtrip_slots with more than one requested thread: the
    // regions, the largest observed OpenMP team, and regions whose team was smaller than requested (a runtime clamp)
    Node reply_regions=0,reply_team_peak=0,reply_team_short=0;
    // reply-region workers whose floating-point environment differed from the master's (set to it; gate 0), and
    // the agreed lending windows (W_lend, equal on every rank); the production adapter posts all peer counts before lending
    Node reply_fp_mismatch=0,lend_windows=0;
};

// The answer region of roundtrip_slots: a FIXED team of `team` threads when `parallel` (otherwise if(false): the
// calling thread alone, the libgomp pool untouched). Items are claimed one at a time from a shared counter
// (schedule(dynamic,1)'s rule). Without lending services every member claims items (pool mode), checked for its
// floating-point environment (fp_bad[t]).  With lending services the master answers at once; a member answers
// only once a lender's push has joined it (member_join: pinned onto that lender's core), and returns otherwise when
// the region closes; the master closes the ask INSIDE the region after its own items (the members wait in it), and
// that close waits out every reservation in flight. The hooks check each worker's thread and floating-point
// environment and time each thread's item loop (the window's work, the next ask's demand). item(k, t) must not
// throw. Returns the team the runtime gave.
template<class Item>
inline int reply_region(CoreLending* lender,int team,bool parallel,size_t n,Item&& item,
                        std::vector<int>& fp_bad,int64_t fork_ns) {
    const FpEnv fp=FpEnv::capture();
    std::atomic<size_t> next{0};
    int observed=1;
    #pragma omp parallel num_threads(team) if(parallel)
    {
        int t=0;
#ifdef _OPENMP
        t=omp_get_thread_num();
        if(t==0) observed=omp_get_num_threads();
#endif
        if(lender) lender->worker_enter(t,fp,fork_ns);
        else if(t>0 && size_t(t)<fp_bad.size() && !FpEnv::capture().same(fp)) { fp.apply(); fp_bad[size_t(t)]=1; }
        const bool answers=!lender || t==0 || lender->member_join(t);
        if(answers) for(size_t k;(k=next.fetch_add(1,std::memory_order_relaxed))<n;) {
            if(lender) lender->worker_item(t);
            item(k,t);
        }
        if(lender) {
            lender->worker_leave(t,answers);
            if(t==0) lender->close_ask();     // no-op without an open ask (a serial window)
        }
    }
    return observed;
}

// All callbacks here are C++ work composed by the contact controller. A local
// failure uses the next mandatory count exchange; consumption is agreed before
// returning to the law. No callback can enter Python or another collective.
struct UnsplitReplies {
    template<class Reply> using Partial=Reply;
};
class NativePeerExchange {
    std::shared_ptr<ContactCommunication> comm;
    int window;
    bool validated=false;
    Ids send_counts,receive_counts; // prepared in the existing execution agreement, reused by every window
    // the lending decision of a window: this rank's request work bytes against B_lend, MAX-agreed as one
    // extra evidence lane of the request exchange's existing receive-buffers agreement (exact for a 0/1 lane; no new
    // collective). Deterministic: request byte counts depend on the run's state only, never on timing.
    struct LendLane { Node threshold=0,own_bytes=0,local_bytes=0; bool agreed=false; };
    Packets exchange(const Packets& packets,const std::string& error,const std::string& label,TransportStats& stats,
                     int begin,bool replies,LendLane* lane=nullptr,bool lend=false) {
        std::fill(send_counts.begin(),send_counts.end(),0);
        std::fill(receive_counts.begin(),receive_counts.end(),0);
        std::string local_error=error;
        if(local_error.empty()) for(const auto& packet:packets) {
            if(packet.first<0 || packet.first>=comm->size) {
                local_error="rank "+std::to_string(comm->rank)+": contact peer identity is out of range";
                std::fill(send_counts.begin(),send_counts.end(),0);
                break;
            }
            send_counts[size_t(packet.first)]=Node(packet.second.size());
        }
        const Node words=comm->peer_counts(send_counts,receive_counts,begin,std::min(begin+window,comm->size),replies,lend);
        const auto& received=receive_counts;
        ++stats.search_count_exchanges; stats.received_bytes+=words*8;
        Packets incoming;
        std::unique_ptr<PreparedPackets> prepared;
        std::vector<double> evidence;
        if(lane) {
            lane->own_bytes=lane->local_bytes;
            for(auto bytes:received) if(bytes>0)
                lane->own_bytes=bytes>std::numeric_limits<Node>::max()-lane->own_bytes
                    ? std::numeric_limits<Node>::max() : lane->own_bytes+bytes;
            evidence.assign(1,lane->own_bytes>=lane->threshold ? 1. : 0.);
        }
        comm->phase(label+" receive buffers",[&] {
            for(int peer=0;peer<comm->size;++peer) {
                if(received[peer]<0) throw std::invalid_argument("contact peer count is negative");
                if(received[peer]>std::numeric_limits<int>::max())
                    throw std::invalid_argument("contact peer packet exceeds MPI count limit");
                if(received[peer]) incoming.emplace(peer,Bytes(size_t(received[peer])));
            }
            prepared=comm->prepare_packets(packets,incoming);
        },lane ? &evidence : nullptr,local_error);
        if(lane) lane->agreed=evidence[0]!=0.;
        prepared->transfer();
        Node sent_bytes=0,received_bytes=0;
        for(const auto& packet:packets) sent_bytes+=Node(packet.second.size());
        for(const auto& packet:incoming) received_bytes+=Node(packet.second.size());
        stats.received_bytes+=received_bytes; stats.peer_messages+=Node(incoming.size());
        stats.search_payloads_sent+=Node(packets.size()); stats.search_payloads_received+=Node(incoming.size());
        stats.search_bytes_sent+=sent_bytes; stats.search_bytes_received+=received_bytes;
        stats.search_buffer_bytes_peak=std::max(stats.search_buffer_bytes_peak,sent_bytes+received_bytes);
        stats.search_peers_peak=std::max({stats.search_peers_peak,Node(packets.size()),Node(incoming.size())});
        return incoming;
    }
    static Bytes checked(Bytes packet) {
        if(packet.empty() || packet.size()>size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("contact packet must be nonempty and MPI-count representable");
        return packet;
    }
    template<class Work>
    void attempt_packet(std::string& error,Work&& work) {
        try { if(!error.empty()) throw std::runtime_error(error); work(); }
        catch(const std::exception& e) { error="rank "+std::to_string(comm->rank)+": "+e.what(); }
        catch(...) { error="rank "+std::to_string(comm->rank)+": unknown contact packet failure"; }
    }
    // Preserve cyclic peer order and the distinct local-query path. The caller
    // retains each stage's error agreement and any sliced-reply lending setup.
    template<class Query,class Make,class EncodeQ>
    void prepare_requests(int begin,Make& request,EncodeQ& encode_query,
            std::vector<int>& peers,Packets& outgoing,std::optional<Query>& local_query) {
        for(int shift=begin;shift<std::min(begin+window,comm->size);++shift) {
            const int peer=(comm->rank+shift)%comm->size;
            peers.push_back(peer);
            auto value=request(peer);
            if(peer==comm->rank) local_query=std::move(value);
            else if(value) outgoing.emplace(peer,checked(encode_query(*value)));
        }
    }
    template<class Reply,class Consume,class DecodeR>
    void consume_replies(const std::vector<int>& peers,std::optional<Reply>& local_reply,
            Packets& incoming,Consume& consume,DecodeR& decode_reply,
            std::string& error,TransportStats& stats) {
        const auto start=std::chrono::steady_clock::now();
        attempt_packet(error,[&] {
            for(int peer:peers) {
                if(peer==comm->rank) { if(local_reply) consume(*local_reply); }
                else {
                    auto found=incoming.find(peer);
                    if(found!=incoming.end()) consume(decode_reply(found->second));
                }
            }
        });
        stats.reply_consume_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    }
public:
    NativePeerExchange(std::shared_ptr<ContactCommunication> c,int w):comm(std::move(c)),window(w) {}
    template<class Query,class Reply,class Make,class Answer,class Consume,class EncodeQ,class DecodeQ,class EncodeR,class DecodeR,class Finish>
    void roundtrip(Make&& request,Answer&& answer,Consume&& consume,EncodeQ&& encode_query,DecodeQ&& decode_query,
                   EncodeR&& encode_reply,DecodeR&& decode_reply,Finish&& finish,TransportStats& stats,
                   const std::string& label="contact search") {
        comm->require_main_thread();
        if(!validated) {
            comm->phase(label+" execution contract",[&] {
                if(window<1) throw std::invalid_argument("contact peer window must be positive");
                send_counts.assign(comm->size,0); receive_counts.assign(comm->size,0);
            });
            validated=true;
        }
        std::string error;
        for(int begin=0;begin<comm->size;begin+=window) {
            std::vector<int> peers;
            Packets outgoing;
            std::optional<Query> local_query;
            std::optional<Reply> local_reply;
            attempt_packet(error,[&] {
                prepare_requests(begin,request,encode_query,peers,outgoing,local_query);
            });
            auto incoming=exchange(outgoing,error,label+" requests",stats,begin,false);
            outgoing.clear();
            attempt_packet(error,[&] {
                if(local_query) local_reply=answer(*local_query);
                for(const auto& packet:incoming) {
                    auto value=answer(decode_query(packet.second));
                    if(value) outgoing.emplace(packet.first,checked(encode_reply(*value)));
                }
            });
            incoming=exchange(outgoing,error,label+" replies",stats,begin,true);
            consume_replies(peers,local_reply,incoming,consume,decode_reply,error,stats);
            ++stats.search_windows;
        }
        comm->phase(label+" consumption",[&] {
            if(!error.empty()) throw std::runtime_error(error);
            finish();
        });
    }
    // roundtrip with the answers of one window on up to `threads` OpenMP threads, one task per item
    // (the local request first, then the incoming packets in peer order -- roundtrip's serial order). Items are
    // decoded first, in that order (pure); answer(query, slot) and encode then run one task per item, the answer
    // confining its side effects to its slot. A window whose summed weight(query) is below min_work answers on the
    // calling thread alone: a region wakes threads on every rank of the node at once. After the answers, in the
    // serial order, merge(slot) folds each item's side effects and its reply is queued, up to the first item that
    // failed (decoding or answering), whose exception is rethrown into attempt_packet(): queued replies, merged side
    // effects (the failing item's partial ones included) and the agreed error text equal roundtrip's. Everything
    // else -- requests, windows, exchanges, consumption and their agreements -- is roundtrip's, verbatim.
    // Items are claimed one at a time from a shared counter by the members of the team (schedule(dynamic,1)'s rule).
    // lend_bytes > 0: lend-only core lending. Each window's request exchange agrees one MAX lane: some rank
    // receives >= lend_bytes request bytes. Only then (a lending window) does every rank use the nonblocking
    // reply-count exchange (during which it lends its core).  A rank that itself received >= lend_bytes opens an
    // ask at region entry (demand: its previous lending window's work) and runs the FIXED threads-member libgomp team
    // at once: the master answers, members join as lenders push their cores (core_lending.hpp); the master closes the
    // ask inside the region after its items. The ask's lenders are released right after the region, before any MPI
    // call. Every other window answers serially (if(false): the libgomp pool is untouched), its work timed.
    // An optional native-only slice policy supplies Partial<Reply>, count(query,threads),
    // local_bytes(query), and join(query,partial_slots,begin,end). Its answer callback
    // takes (query,slot,part,parts). Ranges share this ONE team and fold canonically
    // inside each original packet before its reply or any later packet's effects.
    // Local logical bytes join the existing lending MAX; transport counters still
    // count only transferred bytes. UnsplitReplies retains the original path.
    template<class Query,class Reply,class Make,class Prepare,class Weight,class Answer,class Merge,class Consume,
             class EncodeQ,class DecodeQ,class EncodeR,class DecodeR,class Finish,class Slices=UnsplitReplies>
    void roundtrip_slots(Make&& request,Prepare&& prepare,Weight&& weight,Answer&& answer,Merge&& merge,Consume&& consume,
                         EncodeQ&& encode_query,DecodeQ&& decode_query,EncodeR&& encode_reply,DecodeR&& decode_reply,
                         Finish&& finish,TransportStats& stats,int threads,size_t min_work,
                         const std::string& label="contact search",Node lend_bytes=0,Slices slices={}) {
        constexpr bool sliced=!std::is_same_v<std::decay_t<Slices>,UnsplitReplies>;
        using Partial=typename Slices::template Partial<Reply>;
        comm->require_main_thread();
        if(!validated) {
            comm->phase(label+" execution contract",[&] {
                if(window<1) throw std::invalid_argument("contact peer window must be positive");
                send_counts.assign(comm->size,0); receive_counts.assign(comm->size,0);
                if(lend_bytes>0 && (!comm->lending || comm->lending->team_max()!=threads))
                    throw std::invalid_argument("contact core lending is not installed for this reply team");
            });
            validated=true;
        }
        if(threads<1) throw std::invalid_argument("contact reply threads must be positive");
        CoreLending* const lender=lend_bytes>0 ? comm->lending.get() : nullptr;
        const Node lend=lender ? lend_bytes : 0;   // the contract refuses lend_bytes > 0 without lending services
        std::string error;
        for(int begin=0;begin<comm->size;begin+=window) {
            std::vector<int> peers;
            Packets outgoing;
            std::optional<Query> local_query;
            std::optional<Reply> local_reply;
            Node local_bytes=0;
            attempt_packet(error,[&] {
                prepare_requests(begin,request,encode_query,peers,outgoing,local_query);
                if constexpr(sliced) if(lender && local_query) {
                    local_bytes=slices.local_bytes(*local_query);
                    if(local_bytes<0) throw std::invalid_argument("invalid local contact work size");
                }
            });
            LendLane lane{lend,0,local_bytes};
            auto incoming=exchange(outgoing,error,label+" requests",stats,begin,false,lend>0 ? &lane : nullptr);
            outgoing.clear();
            const bool lend_window=lend>0 && lane.agreed;                  // agreed: the same on every rank
            const bool borrower=lend_window && lane.own_bytes>=lend;       // this rank asks for workers
            if(lend_window) ++stats.lend_windows;
            attempt_packet(error,[&] {
                std::vector<std::pair<int,const Bytes*>> items;     // roundtrip's serial order
                if(local_query) items.emplace_back(comm->rank,nullptr);
                for(const auto& packet:incoming) items.emplace_back(packet.first,&packet.second);
                const size_t n=items.size();
                if constexpr(!sliced) prepare(n);
                std::vector<std::optional<Query>> queries(n);
                std::vector<std::optional<Reply>> replies(n);
                std::vector<Bytes> encoded(n);
                std::vector<std::exception_ptr> errors(n);
                size_t work=local_query ? size_t(weight(*local_query)) : 0;
                for(size_t k=0;k<n;++k) if(items[k].second) {
                    try { queries[k]=decode_query(*items[k].second); work+=size_t(weight(*queries[k])); }
                    catch(...) { errors[k]=std::current_exception(); }
                }
                struct Job { size_t packet,part,parts; };
                std::vector<Job> jobs;
                std::vector<size_t> offsets;
                std::vector<std::optional<Partial>> partials;
                size_t job_count=n;
                if constexpr(sliced) {
                    offsets.push_back(0);
                    for(size_t k=0;k<n;++k) {
                        const auto& q=items[k].second ? queries[k] : local_query;
                        const size_t parts=errors[k] ? 1 : slices.count(*q,threads);
                        if(parts<1 || parts>size_t(threads) || parts>jobs.max_size()-jobs.size())
                            throw std::invalid_argument("invalid contact reply slice count");
                        for(size_t part=0;part<parts;++part) jobs.push_back({k,part,parts});
                        offsets.push_back(jobs.size());
                    }
                    job_count=jobs.size();
                    auto decode_errors=std::move(errors); errors.resize(job_count);
                    for(size_t k=0;k<job_count;++k) errors[k]=decode_errors[jobs[k].packet];
                    partials.resize(job_count);
                    prepare(job_count);
                }
                // An ask opened here is closed (its reservations in flight waited out) and its lenders released
                // on every exit of this attempt, normal or not, and always before the reply exchange (the lending
                // window argument).
                struct GiveBack {
                    CoreLending* lender; bool asked=false;
                    ~GiveBack() { if(lender && asked) lender->release(); }
                } give_back{lender};
                bool parallel=false;
                if(lender) {
                    // every borrower opens its ask and starts the fixed team at once: the master answers, the
                    // members join as lenders push their cores
                    if(borrower && job_count>1 && threads>1) {
                        lender->open_ask(); give_back.asked=true;
                        lender->prepare_team();
                        parallel=true;
                    }
                } else parallel=threads>1 && job_count>1 && work>=min_work;
                const int team=parallel ? threads : 1;
                std::vector<int> fp_bad(size_t(team),0);
                const int64_t fork_ns=lend_now_ns();
                const int observed=reply_region(lender,team,parallel,job_count,[&](size_t k,int) {
                    if(errors[k]) return;   // this item failed to decode
                    try {
                        if constexpr(sliced) {
                            const auto& job=jobs[k]; const size_t packet=job.packet;
                            const auto& q=items[packet].second ? *queries[packet] : *local_query;
                            partials[k]=answer(q,k,job.part,job.parts);
                            if(job.parts==1) {
                                replies[packet]=slices.join(q,partials,k,k+1);
                                if(items[packet].second && replies[packet]) encoded[packet]=checked(encode_reply(*replies[packet]));
                            }
                        } else {
                            auto value=items[k].second ? answer(*queries[k],k) : answer(*local_query,k);
                            if(items[k].second && value) encoded[k]=checked(encode_reply(*value));
                            replies[k]=std::move(value);
                        }
                    } catch(...) { errors[k]=std::current_exception(); }
                },fp_bad,fork_ns);
                if(lender) {
                    lender->region_done(lend_window,parallel,fork_ns);   // every window: its work, the next demand
                    if(give_back.asked) { lender->release(); give_back.asked=false; }
                }
                if(parallel) {
                    ++stats.reply_regions;
                    stats.reply_team_peak=std::max(stats.reply_team_peak,Node(observed));
                    if(observed<threads) ++stats.reply_team_short;
                    for(int bad:fp_bad) stats.reply_fp_mismatch+=bad;
                }
                for(size_t k=0;k<n;++k) {
                    if constexpr(sliced) {
                        for(size_t j=offsets[k];j<offsets[k+1];++j) {
                            merge(j);
                            if(errors[j]) std::rethrow_exception(errors[j]);
                        }
                        if(offsets[k+1]-offsets[k]>1) {
                            const auto& q=items[k].second ? *queries[k] : *local_query;
                            replies[k]=slices.join(q,partials,offsets[k],offsets[k+1]);
                            if(items[k].second && replies[k]) encoded[k]=checked(encode_reply(*replies[k]));
                        }
                    } else {
                        merge(k);
                        if(errors[k]) std::rethrow_exception(errors[k]);
                    }
                    if(!items[k].second) local_reply=std::move(replies[k]);
                    else if(replies[k]) outgoing.emplace(items[k].first,std::move(encoded[k]));
                }
            });
            incoming=exchange(outgoing,error,label+" replies",stats,begin,true,nullptr,lend_window);
            consume_replies(peers,local_reply,incoming,consume,decode_reply,error,stats);
            ++stats.search_windows;
        }
        comm->phase(label+" consumption",[&] {
            if(!error.empty()) throw std::runtime_error(error);
            finish();
        });
    }
};
inline Ids prefix_offsets(const Ids& counts) {
    Ids result(counts.size()+1,0);
    for(size_t i=0;i<counts.size();++i) {
        if(counts[i]<0 || counts[i]>std::numeric_limits<Node>::max()-result[i])
            throw std::invalid_argument("invalid contact route counts");
        result[i+1]=result[i]+counts[i];
    }
    return result;
}
struct NativeOwnerRoute {
    Ids nodes,hosts,order,request_counts,owner_counts,request_offsets,owner_offsets,local_rows,owner_nodes;
};
struct MatrixView {
    const double* data=nullptr;
    size_t rows=0,columns=0;
    ptrdiff_t row_stride=0,column_stride=0;
    double operator()(size_t row,size_t column) const {
        return data[ptrdiff_t(row)*row_stride+ptrdiff_t(column)*column_stride];
    }
};
struct NativePayload {
    std::vector<double> requester,owner,result;
    Ids request_counts,owner_counts,request_offsets,owner_offsets;
    size_t width=0,result_rows=0;
};
struct NativeOwnerAssembly {
    const Ids& rows;
    std::vector<double>& values;
    size_t width=0;
};
class NativeOwnerExchange {
    std::shared_ptr<ContactCommunication> comm;
    std::shared_ptr<const IndexMap> local_of;
    std::shared_ptr<const std::vector<unsigned char>> owned;
    std::vector<std::shared_ptr<const NativeOwnerRoute>> composed;
    NativePayload buffers;
    Ids assembly_rows,assembly_slots;
    void invalidate_buffers() { buffers={}; assembly_rows.clear(); assembly_slots.clear(); }
    static Ids scaled(const Ids& source,size_t width,bool offsets=false) {
        Ids result(source.size()-(offsets ? 1 : 0));
        for(size_t i=0;i<result.size();++i) {
            if(width && uint64_t(source[i])>uint64_t(std::numeric_limits<int>::max())/width)
                throw std::invalid_argument("contact payload exceeds MPI count limit");
            result[i]=source[i]*Node(width);
        }
        return result;
    }
public:
    std::shared_ptr<const NativeOwnerRoute> route;
    size_t width() const { return buffers.width; }
    NativeOwnerExchange(std::shared_ptr<ContactCommunication> c,std::shared_ptr<const IndexMap> local,
                        std::shared_ptr<const std::vector<unsigned char>> ownership)
        :comm(std::move(c)),local_of(std::move(local)),owned(std::move(ownership)) {}
    NativeOwnerExchange fork() const {
        NativeOwnerExchange result(comm,local_of,owned);
        result.route=route; result.composed=composed;
        result.assembly_rows=assembly_rows; result.assembly_slots=assembly_slots;
        return result;
    }
    bool route_changed(const Ids& nodes,const Ids& hosts) const {
        return !route || route->nodes!=nodes || route->hosts!=hosts;
    }
    void build_route(const Ids& nodes,const Ids& hosts,TransportStats& stats,
                     const std::function<void(const NativeOwnerRoute&)>& prepare={},const std::string& input_error={}) {
        auto next=std::make_shared<NativeOwnerRoute>();
        next->request_counts.assign(comm->size,0);
        std::string error;
        try {
            if(!input_error.empty()) throw std::invalid_argument(input_error);
            if(nodes.size()!=hosts.size()) throw std::invalid_argument("contact route host/node layout disagrees");
            next->nodes=nodes; next->hosts=hosts; next->order.resize(nodes.size());
            std::iota(next->order.begin(),next->order.end(),Node(0));
            for(auto host:hosts) {
                if(host<0 || host>=comm->size) throw std::invalid_argument("invalid contact physical owner");
                ++next->request_counts[host];
            }
            std::stable_sort(next->order.begin(),next->order.end(),[&](Node a,Node b) { return hosts[a]<hosts[b]; });
        } catch(const std::exception& e) { error="rank "+std::to_string(comm->rank)+": "+e.what(); }
        next->owner_counts=comm->agreed_counts(next->request_counts,error,"contact route requests");
        Ids send;
        comm->phase("contact route receive buffers",[&] {
            next->request_offsets=prefix_offsets(next->request_counts); next->owner_offsets=prefix_offsets(next->owner_counts);
            send.resize(nodes.size()); next->owner_nodes.resize(next->owner_offsets.back());
            for(size_t i=0;i<nodes.size();++i) send[i]=nodes[next->order[i]];
            // Validate payload size before every participant enters Alltoallv.
            scaled(next->request_counts,1); scaled(next->owner_counts,1);
            scaled(next->request_offsets,1,true); scaled(next->owner_offsets,1,true);
        });
        comm->ids(send,next->request_counts,next->request_offsets,next->owner_nodes,next->owner_counts,next->owner_offsets);
        stats.received_bytes+=(Node(next->owner_nodes.size())-next->request_counts[comm->rank]+comm->size-1)*8;
        stats.routing_bytes+=Node(nodes.size())*8; stats.field_bytes+=Node(nodes.size())*8;
        comm->phase("contact route owners",[&] {
            next->local_rows.reserve(next->owner_nodes.size());
            for(auto global:next->owner_nodes) {
                auto local=local_of->at(global);
                if(local<0 || size_t(local)>=owned->size() || !(*owned)[local])
                    throw std::invalid_argument("contact field request reached a non-owner");
                next->local_rows.push_back(local);
            }
            if(prepare) prepare(*next);
        });
        route=std::move(next); composed.clear(); invalidate_buffers(); ++stats.plan_builds;
    }
    void ensure_route(const Ids& nodes,const Ids& hosts,TransportStats& stats,std::optional<bool> rebuild=std::nullopt) {
        if(!rebuild) {
            std::vector<double> decision{double(route_changed(nodes,hosts))}; comm->maximum(decision); rebuild=bool(decision[0]);
        }
        if(*rebuild) build_route(nodes,hosts,stats); else ++stats.plan_reuses;
    }
    void compose_routes(const Ids& nodes,const Ids& hosts,
                        const std::vector<std::shared_ptr<const NativeOwnerRoute>>& sources,TransportStats& stats) {
        if(sources==composed && route) {
            if(route_changed(nodes,hosts)) throw std::invalid_argument("contact return differs from established fetch routes");
            ++stats.plan_reuses; return;
        }
        if(sources.empty()) throw std::invalid_argument("contact return composition requires routes");
        auto next=std::make_shared<NativeOwnerRoute>();
        next->nodes=nodes; next->hosts=hosts;
        next->request_counts.assign(comm->size,0); next->owner_counts.assign(comm->size,0);
        std::vector<std::pair<Node,Node>> requested;
        std::vector<std::tuple<Node,Node,Node>> received;
        for(const auto& source:sources) {
            if(!source) throw std::invalid_argument("contact return composition requires established routes");
            for(size_t i=0;i<source->nodes.size();++i) requested.emplace_back(source->nodes[i],source->hosts[i]);
            for(int peer=0;peer<comm->size;++peer) {
                next->request_counts[peer]+=source->request_counts[peer]; next->owner_counts[peer]+=source->owner_counts[peer];
                for(auto i=source->owner_offsets[peer];i<source->owner_offsets[peer+1];++i)
                    received.emplace_back(peer,source->owner_nodes[i],source->local_rows[i]);
            }
        }
        std::sort(requested.begin(),requested.end());
        if(requested.size()!=nodes.size() || hosts.size()!=nodes.size()) throw std::invalid_argument("contact return coverage differs");
        for(size_t i=0;i<nodes.size();++i)
            if(requested[i]!=std::make_pair(nodes[i],hosts[i]) || (i && nodes[i-1]>=nodes[i]))
                throw std::invalid_argument("contact fetch routes must be disjoint and cover sorted return nodes/hosts");
        next->order.resize(nodes.size()); std::iota(next->order.begin(),next->order.end(),Node(0));
        std::stable_sort(next->order.begin(),next->order.end(),[&](Node a,Node b) { return hosts[a]<hosts[b]; });
        std::stable_sort(received.begin(),received.end());
        for(const auto& row:received) { next->owner_nodes.push_back(std::get<1>(row)); next->local_rows.push_back(std::get<2>(row)); }
        next->request_offsets=prefix_offsets(next->request_counts); next->owner_offsets=prefix_offsets(next->owner_counts);
        route=std::move(next); composed=sources; invalidate_buffers(); ++stats.plan_builds;
    }
    static NativePayload& prepare_payload(const NativeOwnerRoute& route,NativePayload& buffers,size_t width,TransportStats& stats) {
        if(width==0) throw std::invalid_argument("contact fields require a positive width");
        if(buffers.width!=width) {
            NativePayload next;
            next.request_counts=scaled(route.request_counts,width); next.owner_counts=scaled(route.owner_counts,width);
            next.request_offsets=scaled(route.request_offsets,width,true); next.owner_offsets=scaled(route.owner_offsets,width,true);
            next.requester.resize(route.nodes.size()*width); next.owner.resize(route.local_rows.size()*width);
            next.width=width; buffers=std::move(next); ++stats.buffer_allocations;
        }
        return buffers;
    }
    NativePayload& payload(size_t width,TransportStats& stats) {
        if(!route) throw std::invalid_argument("contact fields require a route");
        return prepare_payload(*route,buffers,width,stats);
    }
    void prepare_fields_for(const NativeOwnerRoute& route,NativePayload& buffers,
                            const std::vector<MatrixView>& blocks,TransportStats& stats) {
        if(blocks.empty()) throw std::invalid_argument("contact field blocks are empty");
        size_t width=0;
        for(const auto& block:blocks) {
            if(block.rows!=owned->size()) throw std::invalid_argument("incompatible contact field rows");
            width+=block.columns;
        }
        auto& b=prepare_payload(route,buffers,width,stats);
        if(b.result_rows!=route.nodes.size() || b.result.size()!=b.requester.size()) {
            b.result_rows=route.nodes.size(); b.result.resize(b.requester.size()); ++stats.buffer_allocations;
        }
        size_t column=0;
        for(const auto& block:blocks) {
            for(size_t i=0;i<route.local_rows.size();++i) for(size_t j=0;j<block.columns;++j)
                b.owner[i*width+column+j]=block(route.local_rows[i],j);
            column+=block.columns;
        }
    }
    void prepare_fields(const std::vector<MatrixView>& blocks,TransportStats& stats) {
        if(!route) throw std::invalid_argument("contact fields require a route");
        prepare_fields_for(*route,buffers,blocks,stats);
    }
    void rebuild_fetch(const Ids& nodes,const Ids& hosts,const std::vector<MatrixView>& blocks,TransportStats& stats) {
        NativePayload staged;
        build_route(nodes,hosts,stats,[&](const NativeOwnerRoute& next) { prepare_fields_for(next,staged,blocks,stats); });
        buffers=std::move(staged);
    }
    void transfer(bool reverse,TransportStats& stats) {
        auto& b=buffers;
        if(reverse) {
            comm->values(b.owner,b.owner_counts,b.owner_offsets,b.requester,b.request_counts,b.request_offsets);
            stats.received_bytes+=(Node(b.requester.size())-b.request_counts[comm->rank])*8;
        } else {
            comm->values(b.requester,b.request_counts,b.request_offsets,b.owner,b.owner_counts,b.owner_offsets);
            stats.received_bytes+=(Node(b.owner.size())-b.owner_counts[comm->rank])*8;
        }
    }
    const std::vector<double>& consume_fetch(TransportStats& stats) {
        auto& b=buffers;
        for(size_t i=0;i<route->nodes.size();++i)
            std::copy_n(b.requester.data()+i*b.width,b.width,b.result.data()+route->order[i]*b.width);
        stats.field_bytes+=Node(b.result.size())*8; return b.result;
    }
    const std::vector<double>& fetch(const std::vector<MatrixView>& blocks,TransportStats& stats,const std::string& input_error={}) {
        comm->phase("contact field payload preparation",[&] {
            if(!input_error.empty()) throw std::invalid_argument(input_error);
            prepare_fields(blocks,stats);
        });
        transfer(true,stats); return consume_fetch(stats);
    }
    void prepare_return(MatrixView values,TransportStats& stats) {
        if(!route || values.rows!=route->nodes.size()) throw std::invalid_argument("contact return requires one row per request");
        auto& b=payload(values.columns,stats);
        for(size_t i=0;i<values.rows;++i) for(size_t j=0;j<values.columns;++j)
            b.requester[i*values.columns+j]=values(route->order[i],j);
        if(assembly_slots.size()!=route->local_rows.size()) {
            assembly_rows=route->local_rows; std::sort(assembly_rows.begin(),assembly_rows.end());
            assembly_rows.erase(std::unique(assembly_rows.begin(),assembly_rows.end()),assembly_rows.end());
            assembly_slots.clear(); assembly_slots.reserve(route->local_rows.size());
            for(auto n:route->local_rows)
                assembly_slots.push_back(std::lower_bound(assembly_rows.begin(),assembly_rows.end(),n)-assembly_rows.begin());
        }
        if(b.result_rows!=assembly_rows.size() || b.result.size()!=assembly_rows.size()*b.width) {
            b.result_rows=assembly_rows.size(); b.result.resize(assembly_rows.size()*b.width); ++stats.buffer_allocations;
        }
        stats.field_bytes+=Node(values.rows*values.columns)*8;
    }
    NativeOwnerAssembly consume_return() {
        std::fill(buffers.result.begin(),buffers.result.end(),0.);
        NativeOwnerAssembly result{assembly_rows,buffers.result,buffers.width};
        for(size_t i=0;i<assembly_slots.size();++i) for(size_t j=0;j<buffers.width;++j)
            result.values[assembly_slots[i]*buffers.width+j]+=buffers.owner[i*buffers.width+j];
        return result;
    }
};
} // namespace ck
