// Positive-weight means with caller-supplied reduction order. Called in a
// serial preflight before any parallel output loop; exceptions never cross OMP.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace numerics {
template<class Value,class Weight,class Reduce>
inline double positive_mean(size_t count,Value value,Weight weight,Reduce reduce) {
    double maxw=0.,maxv=0.; bool exceptional=false;
    const double tiny=std::numeric_limits<double>::min();
    for(size_t k=0;k<count;++k) {
        const double v=value(k),w=weight(k);
        if(!std::isfinite(v) || !std::isfinite(w) || w<0.)
            throw std::invalid_argument("positive mean requires finite values and nonnegative finite weights");
        maxw=std::max(maxw,w);
        if(w>0.) maxv=std::max(maxv,std::abs(v));
        const double product=w*v;
        exceptional|=w!=0. && v!=0. && (std::abs(product)<tiny || !std::isfinite(product));
    }
    const double den=reduce(weight);
    const double num=reduce([&](size_t k) { return weight(k)*value(k); });
    if(!std::isfinite(den) || den<=0.)
        throw std::invalid_argument("positive mean requires finite positive total weight per represented element");
    exceptional|=!std::isfinite(num) || (num!=0. && std::abs(num)<tiny);
    if(!exceptional) {
        const double result=num/den;
        if(!std::isfinite(result)) throw std::overflow_error("positive mean result is not finite");
        return result;
    }
    if(maxv==0.) return 0.;
    auto wn=[&](size_t k) { return weight(k)/maxw; };
    auto term=[&](size_t k) {
        if(weight(k)==0.) return 0.;
        const double w=wn(k),v=value(k)/maxv,product=w*v;
        if(weight(k)>0. && value(k)!=0. && (w==0. || v==0. || product==0.))
            throw std::overflow_error("positive mean has unresolved normalized products");
        return product;
    };
    const double numerator=reduce(term),denominator=reduce(wn);
    int en,ed,ev;
    const double mn=std::frexp(numerator,&en),md=std::frexp(denominator,&ed),mv=std::frexp(maxv,&ev);
    const double result=std::ldexp((mn*mv)/md,en+ev-ed);
    if(!std::isfinite(result)) throw std::overflow_error("positive mean result is not finite");
    return result;
}
} // namespace numerics
