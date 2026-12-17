#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace bound_math {
inline double up(double value) noexcept { return std::nextafter(value,INFINITY); }

inline double norm3(const double* v) noexcept {
    const double square=(v[0]*v[0]+v[1]*v[1])+v[2]*v[2];
    // The ordinary case first, bit for bit the general path's value: a finite square has finite components (an
    // infinite or NaN component makes its square, hence the sum of these nonnegative terms, infinite or NaN), so the
    // loop below returns no NaN and its condition holds through `square >= DBL_MIN`: it returns this same
    // sqrt(square). Only the validation work is skipped; every other input takes the unchanged general path.
    if(std::isfinite(square)&&square>=std::numeric_limits<double>::min()) return std::sqrt(square);
    double largest=0.;int nonzero=0;
    for(int i=0;i<3;++i) {
        if(!std::isfinite(v[i]))return NAN;
        largest=std::max(largest,std::abs(v[i]));nonzero+=v[i]!=0.;
    }
    if(largest==0. || (std::isfinite(square)&&square>=std::numeric_limits<double>::min()))
        return std::sqrt(square);
    if(nonzero==1)return largest;
    double squares[3];
    for(int i=0;i<3;++i) {
        if(v[i]==0.)squares[i]=0.;
        else { const double ratio=up(std::abs(v[i])/largest);squares[i]=up(ratio*ratio); }
    }
    const double total=up(up(squares[0]+squares[1])+squares[2]);
    return up(largest*up(std::sqrt(total)));
}

// The general path of positive_product (validation, exceptional-range recovery), unchanged; out of line, so that
// the ordinary case below stays small where it is inlined.
[[gnu::noinline]] inline double positive_product_general(const double* factors,size_t count) noexcept {
    if(!count)return NAN;
    bool zero=false,recover=false;
    for(size_t i=0;i<count;++i) {
        if(!std::isfinite(factors[i])||factors[i]<0.)return NAN;
        zero=zero||factors[i]==0.;
    }
    double result=factors[0];
    for(size_t i=1;i<count;++i) {
        const double old=result;result=old*factors[i];
        recover=recover||(old>0.&&factors[i]>0.&&(result<std::numeric_limits<double>::min()||!std::isfinite(result)));
    }
    if(zero)return 0.;
    if(!recover)return result;
    int exponent;double mantissa=std::frexp(factors[0],&exponent);
    for(size_t i=1;i<count;++i) {
        int power;const double value=std::frexp(factors[i],&power);
        mantissa=up(mantissa*value);exponent+=power;
    }
    return up(std::scalbn(mantissa,exponent));
}
[[gnu::always_inline]] inline double positive_product(const double* factors,size_t count) noexcept {
    // The ordinary case first, bit for bit the general path's value. Taken when the first factor is > 0, every
    // later factor is > 0 with its partial product >= DBL_MIN, and the full product is <= DBL_MAX. Then every factor
    // is positive and finite and every partial normal and finite: NaN fails every comparison; a partial >= DBL_MIN
    // is positive; an infinite factor or partial makes every later partial (positive x inf) and so the full product
    // infinite, which the last check excludes. On such factors the general path returns no NaN (no non-finite or
    // negative factor), no 0 (no zero factor) and never sets recover (old > 0, factor > 0, partial normal and
    // finite): it returns this same left-associated product, multiplied in the same order. Only the validation work
    // is skipped; every other input takes the general path, which recomputes from the factors. (The checks are
    // combined without branches; a product of rejected factors is discarded, never returned.)
    if(count) {
        constexpr double low=std::numeric_limits<double>::min(), high=std::numeric_limits<double>::max();
        double result=factors[0];
        bool ordinary=result>0.;
        for(size_t i=1;i<count;++i) {
            const double factor=factors[i];
            result=result*factor;
            ordinary=ordinary&(factor>0.)&(result>=low);
        }
        if(ordinary&(result<=high)) return result;
    }
    return positive_product_general(factors,count);
}
inline double product(double a,double b,double c) noexcept {
    const double factors[3]={a,b,c};return positive_product(factors,3);
}
}
