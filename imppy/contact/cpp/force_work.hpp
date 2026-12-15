// Actual force-map and physical-owner work consumers of the contact-only scalar primitive.
#pragma once
#include "pairs.hpp"
#include "work.hpp"
#include <cstring>

namespace ck {
inline std::uint64_t force_work_bits(double x) {
    std::uint64_t bits;std::memcpy(&bits,&x,sizeof bits);return bits;
}
inline bool force_work_zero(double x) { return (force_work_bits(x)<<1)==0; }
inline bool force_work_same(double a,double b) {
    const auto x=force_work_bits(a),y=force_work_bits(b);
    return x==y || ((x<<1)==0 && (y<<1)==0);
}
inline bool force_work_finite(double x) { return ((force_work_bits(x)>>52)&0x7ff)!=0x7ff; }

template<class Scalar>
inline void visit_endpoint_force_work(const std::vector<NodalForce>& forces,
        EndpointCoordinates current,EndpointCoordinates previous,int sign,int exponent,Scalar&& scalar) {
    for(const auto& entry:forces) {
        const auto now=current.at(entry.node),old=previous.at(entry.node);
        for(size_t d=0;d<3;++d)scalar(entry.force[d],now[d],old[d],sign,exponent);
    }
}

struct EndpointForceWork { double mean,change; };
// Compute -1/2 (old+new).(X-X0) and 1/2 (old-new).(X-X0), each rounded once.
// The two accumulators keep their original term order. Only the exact product
// expansions are shared; a failed enclosure replays original operands for that
// result alone, without subtracting independently rounded map works.
inline EndpointForceWork endpoint_force_work_pair(const std::vector<NodalForce>& old_force,
        const std::vector<NodalForce>& new_force,EndpointCoordinates current,EndpointCoordinates previous) {
    using namespace endpoint_work_detail;
    Accumulator mean,change;
    bool mean_ok=false,change_ok=false;double mean_value=0.,change_value=0.;
    if(supported_arithmetic()) {
        const auto add=[&](const std::vector<NodalForce>& forces,int change_sign) {
            visit_endpoint_force_work(forces,current,previous,-1,-1,
                [&](double f,double now,double old,int sign,int exponent) {
                    validate(f,now,old,sign,exponent);
                    if(!mean.valid&&!change.valid)return;
                    const auto delta=two_sum(now,-old);
                    if(!delta.valid){mean.valid=change.valid=false;return;}
                    if(force_work_zero(f)||force_work_same(now,old))return;
                    const auto term=[&](double value) {
                        if(!mean.valid&&!change.valid)return;
                        const auto expansion=product(f,value,exponent);
                        if(mean.valid)mean.add_expansion(expansion,-1);
                        if(change.valid)change.add_expansion(expansion,change_sign);
                    };
                    term(delta.high);term(delta.low);
                });
        };
        add(old_force,1);add(new_force,-1);
        mean_ok=mean.rounded(mean_value);change_ok=change.rounded(change_value);
    }
    const auto replay=[&](int old_sign) {
        auto visit=[&](auto&& scalar) {
            visit_endpoint_force_work(old_force,current,previous,old_sign,-1,scalar);
            visit_endpoint_force_work(new_force,current,previous,-1,-1,scalar);
        };
        return exact(visit);
    };
    // Keep exception priority: mean work is resolved before force change.
    if(!mean_ok)mean_value=replay(-1);
    if(!change_ok)change_value=replay(1);
    return {mean_value,change_value};
}

// Upper neighbor of a correctly-rounded magnitude. Unknown rounded zero is
// enclosed by eta; callers separately recognize PROVED exact-zero components.
inline double force_work_absolute_upper(double x) {
    auto bits=force_work_bits(x)&0x7fffffffffffffffULL;
    if(bits>=0x7fefffffffffffffULL)
        throw std::invalid_argument("endpoint damping work scale exceeds finite enclosure range");
    ++bits;double out;std::memcpy(&out,&bits,sizeof out);return out;
}

template<class Visit>
inline std::pair<double,double> original_damping_work(Visit visit) {
    // Visit emits ORIGINAL (previous force,current force,current X,previous X)
    // components from the actual assembled physical-owner damping maps.
    const double work=accurate_endpoint_work([&](auto&& scalar) {
        visit([&](double a,double b,double now,double old) {
            if(!force_work_finite(a)||!force_work_finite(b)||!force_work_finite(now)||!force_work_finite(old))
                throw std::invalid_argument("nonfinite endpoint damping work input");
            if((force_work_zero(a)&&force_work_zero(b))||force_work_same(now,old))return;
            if(!force_work_zero(a))scalar(a,now,old,-1,-1);
            if(!force_work_zero(b))scalar(b,now,old,-1,-1);
        });
    });
    std::vector<double> absolute;
    visit([&](double a,double b,double now,double old) {
        if(!force_work_finite(a)||!force_work_finite(b)||!force_work_finite(now)||!force_work_finite(old))
            throw std::invalid_argument("nonfinite endpoint damping work input");
        if((force_work_zero(a)&&force_work_zero(b))||force_work_same(now,old))return;
        const double component=accurate_endpoint_work([&](auto&& scalar) {
            scalar(a,now,old,1,-1);scalar(b,now,old,1,-1);
        });
        absolute.push_back(force_work_absolute_upper(component));
    });
    if(absolute.empty())return {work,0.};
    const double total=accurate_endpoint_work([&](auto&& scalar) {
        for(double value:absolute)scalar(value,1.,0.,1,0);
    });
    return {work,force_work_absolute_upper(total)};
}
} // namespace ck
