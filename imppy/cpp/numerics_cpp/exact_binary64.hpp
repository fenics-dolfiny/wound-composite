// Exact original IEEE input. No floating normalization or mode changes.
#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace imppy::exact_binary64 {
inline std::uint64_t bits(double value) {
    std::uint64_t result;
    static_assert(sizeof result==sizeof value);
    static_assert(std::numeric_limits<double>::is_iec559
                  && std::numeric_limits<double>::digits==53
                  && std::numeric_limits<double>::max_exponent==1024);
    std::memcpy(&result,&value,sizeof result);
    return result;
}

template<class Rational,class Integer>
inline Rational value(double input) {
    const auto word=bits(input),exponent=(word>>52)&0x7ff;
    if(exponent==0x7ff)throw std::invalid_argument("nonfinite exact binary64 input");
    const auto magnitude=(word&((std::uint64_t(1)<<52)-1))
        |(exponent ? std::uint64_t(1)<<52 : 0);
    if(!magnitude)return Rational(0);
    Integer significand=magnitude;
    if(word>>63)significand=-significand;
    const int shift=exponent ? int(exponent)-1075 : -1074;
    if(shift>=0){significand<<=shift;return Rational(significand);}
    Integer denominator=1;denominator<<=-shift;
    return Rational(significand)/Rational(denominator);
}
} // namespace imppy::exact_binary64
