// Correctly rounded full-map work from original represented endpoint operands.
// Visitor contract: visit(emit), emit(force, now, old, sign, exponent), where
// sign is +/-1 and exponent is 0 or -1.  All mean/change map terms enter ONE
// invocation, before rounding either map or half.  Visit is synchronous and
// replayable, without mutations of the original operand source.

// Error-free transforms are accepted only in their checked domain, then a
// strict rounding-cell enclosure proves the answer.  Otherwise original IEEE
// bits are replayed into an integer dyadic sum and explicitly encoded RNE.
// No resultant/common-origin contribution is projected away.
// Requires the contact target's existing -ffp-contract=off/no-fast-math
// contract.  The sole intentional fused operation is explicit std::fma.
#pragma once
#include <boost/multiprecision/cpp_int.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ck {
namespace endpoint_work_detail {

static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559
    && std::numeric_limits<double>::radix==2 && std::numeric_limits<double>::digits==53
    && std::numeric_limits<double>::min_exponent==-1021
    && std::numeric_limits<double>::max_exponent==1024,"endpoint work requires IEEE binary64");

using boost::multiprecision::cpp_int;
static constexpr int base = -2149;
static constexpr uint64_t fraction_mask = (uint64_t(1) << 52) - 1;
static constexpr uint64_t sign_mask = uint64_t(1) << 63;

inline uint64_t bits(double x) { uint64_t b; std::memcpy(&b,&x,sizeof b); return b; }
inline double from_bits(uint64_t b) { double x; std::memcpy(&x,&b,sizeof x); return x; }
inline bool finite(double x) { return ((bits(x)>>52)&0x7ff)!=0x7ff; }
inline bool supported_arithmetic() {
    if(std::fegetround()!=FE_TONEAREST) return false;
    volatile double tiny=from_bits(1);
    volatile double sum=tiny+tiny;
    return bits(sum)==2;
}
inline void validate(double f,double now,double old,int sign,int exponent) {
    if(!finite(f)||!finite(now)||!finite(old))
        throw std::invalid_argument("endpoint work requires finite original operands");
    if((sign!=1&&sign!=-1)||(exponent!=0&&exponent!=-1))
        throw std::invalid_argument("endpoint work requires sign +/-1 and exponent 0 or -1");
}

struct Expansion { double high=0.,low=0.; bool valid=true; };
inline Expansion two_sum(double a,double b) {
    const double value=a+b,other=value-a,left=value-other,right=b-other;
    const double error=(a-left)+right;
    return {value,error,finite(value)&&finite(other)&&finite(left)&&finite(right)&&finite(error)};
}

struct Dyadic { int64_t mantissa; int exponent; };
inline Dyadic decode(double x) {
    const uint64_t b=bits(x),e=(b>>52)&0x7ff;
    uint64_t m=b&fraction_mask;
    int power=-1074;
    if(e) { m|=uint64_t(1)<<52; power=int(e)-1075; }
    return {b&sign_mask ? -int64_t(m) : int64_t(m),power};
}
inline int least_bit_exponent(double x) {
    auto d=decode(x);
    uint64_t m=d.mantissa<0 ? uint64_t(-d.mantissa) : uint64_t(d.mantissa);
    while((m&1)==0) { m>>=1; ++d.exponent; }
    return d.exponent;
}
inline Expansion product(double a,double b,int exponent) {
    if(a==0.||b==0.) return {};
    // This sufficient bit-domain condition excludes ANY product bit below
    // the minimum subnormal, including the allowed half factor.  FMA's
    // residual is then exactly representable; finite output alone is not
    // an underflow proof.
    if(least_bit_exponent(a)+least_bit_exponent(b)+exponent < -1074)
        return {0.,0.,false};
    double high=a*b;
    if(!finite(high)) return {0.,0.,false};
    double low=std::fma(a,b,-high);
    if(!finite(low)) return {0.,0.,false};
    if(exponent==-1) {
        const double hs=high*.5,ls=low*.5;
        if(hs*2.!=high||ls*2.!=low) return {0.,0.,false};
        high=hs;low=ls;
    }
    return {high,low,true};
}

struct Accumulator {
    double high=0.,low=0.,bound=0.; bool valid=true;
    void correction(double value) {
        const auto next=two_sum(low,value);
        if(!next.valid) { valid=false; return; }
        low=next.high;
        if(next.low!=0.) {
            bound=bound==0. ? std::abs(next.low) :
                std::nextafter(bound+std::abs(next.low),std::numeric_limits<double>::infinity());
            if(!finite(bound)) valid=false;
        }
    }
    void add_expansion(const Expansion& term,int sign) {
        if(!term.valid) {valid=false;return;}
        const auto next=two_sum(high,sign==1?term.high:-term.high);
        if(!next.valid) {valid=false;return;}
        high=next.high;
        correction(next.low);
        if(valid) correction(sign==1?term.low:-term.low);
    }
    void add_product(double a,double b,int sign,int exponent) {
        add_expansion(product(a,b,exponent),sign);
    }
    void add(double f,double now,double old,int sign,int exponent) {
        validate(f,now,old,sign,exponent);
        if(!valid) return;
        const auto delta=two_sum(now,-old);
        if(!delta.valid) {valid=false;return;}
        add_product(f,delta.high,sign,exponent);
        if(valid) add_product(f,delta.low,sign,exponent);
    }
    bool rounded(double& out) const {
        if(!valid) return false;
        const auto sum=two_sum(high,low);
        if(!sum.valid) return false;
        const double value=sum.high,tail=sum.low;
        if(tail==0.&&bound==0.) { out=value==0.?0.:value; return true; }
        if(value==0.) return false;
        const double inf=std::numeric_limits<double>::infinity();
        const double before=std::nextafter(value,-inf),after=std::nextafter(value,inf);
        if(!finite(before)||!finite(after)) return false;
        const double down=value-before,up=after-value,dh=.5*down,uh=.5*up;
        if(dh==0.||uh==0.||2.*dh!=down||2.*uh!=up) return false;
        const double lower=bound==0.?tail:std::nextafter(tail-bound,-inf);
        const double upper=bound==0.?tail:std::nextafter(tail+bound,inf);
        if(lower>-dh&&upper<uh) {out=value;return true;}
        return false;
    }
};

inline cpp_int rounded_quotient(const cpp_int& n,unsigned shift) {
    cpp_int q=n>>shift;
    const cpp_int remainder=n-(q<<shift),half=cpp_int(1)<<(shift-1);
    if(remainder>half||(remainder==half&&bool(q&1))) ++q;
    return q;
}
inline double encode(const cpp_int& total) {
    if(total==0) return 0.;
    const bool negative=total<0;
    const cpp_int n=negative?-total:total;
    const unsigned length=boost::multiprecision::msb(n)+1;
    int exponent=int(length)-1+base;
    uint64_t encoded=negative?sign_mask:0;
    if(exponent < -1022) {
        const auto q=rounded_quotient(n,unsigned(-1074-base));
        encoded|=q.convert_to<uint64_t>(); // <= 2**52, exact INTEGER conversion
    } else {
        auto q=rounded_quotient(n,length-53);
        if(q==(cpp_int(1)<<53)) {q>>=1;++exponent;}
        if(exponent>1023) throw std::overflow_error("nonfinite correctly rounded endpoint work");
        const uint64_t mantissa=q.convert_to<uint64_t>(); // <= 2**53, not a float conversion
        encoded|=(uint64_t(exponent+1023)<<52)|(mantissa-(uint64_t(1)<<52));
    }
    return from_bits(encoded);
}
template<class Visit> inline double exact(Visit& visit) {
    cpp_int total=0;
    visit([&](double f,double now,double old,int sign,int exponent) {
        validate(f,now,old,sign,exponent);
        const auto a=decode(f),b=decode(now),c=decode(old);
        const auto add=[&](Dyadic point,int direction) {
            cpp_int value=cpp_int(a.mantissa)*point.mantissa;
            if(direction==-1) value=-value;
            total+=value << unsigned(a.exponent+point.exponent+exponent-base);
        };
        add(b,sign);add(c,-sign);
    });
    return encode(total);
}
} // namespace endpoint_work_detail

template<class Visit> inline double accurate_endpoint_work(Visit visit) {
    using namespace endpoint_work_detail;
    if(supported_arithmetic()) {
        Accumulator sum;
        visit([&](double f,double now,double old,int sign,int exponent) {
            sum.add(f,now,old,sign,exponent);
        });
        double out;
        if(sum.rounded(out)) return out;
    }
    return exact(visit);
}
} // namespace ck
