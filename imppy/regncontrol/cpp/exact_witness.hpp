#pragma once
// Literal exact negative-point completion of imppy/fem/_exact_witness.py.
// Candidate bounds locate points only: original represented vertex maps own
// every final witness. No positive verdict, cache or simulation state lives here.
#include "exact_cell.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mk { namespace exact_cell {
namespace negative_detail {

using RootInterval=std::pair<Q,Q>;
using FacePoint=std::array<Q,2>;
using Point=std::array<double,3>;

inline Poly trim(Poly polynomial) {
    while(!polynomial.empty() && polynomial.back()==0) polynomial.pop_back();
    return polynomial;
}

inline Poly primitive(Poly polynomial) {
    polynomial=trim(std::move(polynomial));
    if(polynomial.empty()) return polynomial;
    const IntegerPoly integers=integerize(polynomial);
    Z divisor=0;
    for(const Z& coefficient: integers)
        divisor=boost::multiprecision::gcd(divisor,coefficient);
    if(divisor<0) divisor=-divisor;
    if(divisor==0) throw std::logic_error("zero content in a trimmed polynomial");
    Poly result;
    result.reserve(integers.size());
    for(const Z& coefficient: integers) result.emplace_back(coefficient/divisor);
    return result;
}

inline Q value(const Poly& polynomial,const Q& point) {
    Q result=0;
    for(auto coefficient=polynomial.rbegin();coefficient!=polynomial.rend();++coefficient)
        result=result*point+*coefficient;
    return result;
}

inline std::pair<Poly,Poly> divide(Poly dividend,const Poly& supplied_divisor) {
    dividend=trim(std::move(dividend));
    const Poly divisor=trim(supplied_divisor);
    if(divisor.empty()) throw std::domain_error("zero exact polynomial divisor");
    Poly quotient(dividend.size()>=divisor.size() ? dividend.size()-divisor.size()+1 : 0,Q(0));
    while(!dividend.empty() && dividend.size()>=divisor.size()) {
        const std::size_t offset=dividend.size()-divisor.size();
        const Q ratio=dividend.back()/divisor.back();
        quotient[offset]=ratio;
        for(std::size_t j=0;j<divisor.size();++j)
            dividend[offset+j]-=ratio*divisor[j];
        dividend=trim(std::move(dividend));
    }
    return {trim(std::move(quotient)),std::move(dividend)};
}

inline Poly multiply(const Poly& first,const Poly& second) {
    if(first.empty() || second.empty()) return {};
    Poly result(first.size()+second.size()-1,Q(0));
    for(std::size_t i=0;i<first.size();++i)
        for(std::size_t j=0;j<second.size();++j)
            result[i+j]+=first[i]*second[j];
    return primitive(std::move(result));
}

inline Poly derivative(const Poly& polynomial) {
    Poly result;
    if(polynomial.size()>1) result.reserve(polynomial.size()-1);
    for(std::size_t i=1;i<polynomial.size();++i) result.emplace_back(Q(i)*polynomial[i]);
    return result;
}

inline Poly squarefree(Poly polynomial) {
    polynomial=primitive(std::move(polynomial));
    if(polynomial.size()<2) return polynomial;
    Poly first=polynomial,second=primitive(derivative(polynomial));
    while(!second.empty()) {
        Poly remainder=primitive_remainder(first,second);
        first=std::move(second);
        second=std::move(remainder);
    }
    auto quotient=divide(polynomial,first);
    if(!quotient.second.empty()) throw std::logic_error("nonzero squarefree polynomial remainder");
    return primitive(std::move(quotient.first));
}

inline std::vector<Poly> sturm(const Poly& polynomial) {
    std::vector<Poly> sequence{polynomial,primitive(derivative(polynomial))};
    while(!sequence.back().empty()) {
        Poly remainder=primitive_remainder(sequence[sequence.size()-2],sequence.back());
        if(remainder.empty()) break;
        for(Q& coefficient: remainder) coefficient=-coefficient;
        sequence.push_back(primitive(std::move(remainder)));
    }
    return sequence;
}

inline int variations(const std::vector<Poly>& sequence,const Q& point) {
    int changes=0,previous=0;
    for(const Poly& polynomial: sequence) {
        const Q evaluated=value(polynomial,point);
        const int sign=evaluated>0 ? 1 : (evaluated<0 ? -1 : 0);
        if(sign) {
            if(previous && sign!=previous) ++changes;
            previous=sign;
        }
    }
    return changes;
}

inline std::vector<RootInterval> unit_root_intervals(const Poly& supplied_polynomial) {
    Poly polynomial=squarefree(supplied_polynomial);
    for(int endpoint: {0,1}) {
        const Q point=endpoint;
        if(polynomial.size()>1 && value(polynomial,point)==0) {
            auto divided=divide(polynomial,Poly{-point,Q(1)});
            if(!divided.second.empty()) throw std::logic_error("nonzero endpoint deflation remainder");
            polynomial=std::move(divided.first);
        }
    }
    std::vector<Q> rational;
    struct Pending { Q lower,upper; int count; };
    while(polynomial.size()>1) {
        const auto sequence=sturm(polynomial);
        std::vector<Q> partitions=rational;
        std::sort(partitions.begin(),partitions.end());
        partitions.insert(partitions.begin(),Q(0));
        partitions.emplace_back(1);
        std::vector<Pending> pending;
        pending.reserve(partitions.size()-1);
        for(std::size_t i=0;i+1<partitions.size();++i)
            pending.push_back({partitions[i],partitions[i+1],
                variations(sequence,partitions[i])-variations(sequence,partitions[i+1])});
        std::vector<RootInterval> brackets;
        std::optional<Q> found;
        while(!pending.empty()) {
            Pending current=std::move(pending.back());
            pending.pop_back();
            if(!current.count) continue;
            bool left_gap=false,right_gap=false;
            while(true) {
                const Q midpoint=(current.lower+current.upper)/2;
                if(value(polynomial,midpoint)==0) {
                    found=midpoint;
                    break;
                }
                const int left=variations(sequence,current.lower)-variations(sequence,midpoint);
                if(left<0 || left>current.count) throw std::logic_error("invalid exact Sturm partition count");
                if(current.count>1) {
                    // Python appends left then right and pops from the end.
                    if(left) pending.push_back({current.lower,midpoint,left});
                    if(current.count-left) pending.push_back({midpoint,current.upper,current.count-left});
                    break;
                }
                if(left) { current.upper=midpoint; right_gap=true; }
                else { current.lower=midpoint; left_gap=true; }
                if(left_gap && right_gap) {
                    brackets.emplace_back(current.lower,current.upper);
                    break;
                }
            }
            if(found) break;
        }
        if(!found) {
            for(const Q& point: rational) brackets.emplace_back(point,point);
            std::sort(brackets.begin(),brackets.end());
            return brackets;
        }
        auto divided=divide(polynomial,Poly{-*found,Q(1)});
        if(!divided.second.empty()) throw std::logic_error("nonzero dyadic deflation remainder");
        polynomial=primitive(std::move(divided.first));
        rational.push_back(*found);
    }
    std::sort(rational.begin(),rational.end());
    std::vector<RootInterval> result;
    result.reserve(rational.size());
    for(const Q& point: rational) result.emplace_back(point,point);
    return result;
}

// Normal candidate coordinates use the installed Boost rational conversion.
// Subnormals are rounded directly on their integer grid to avoid double
// rounding through ldexp (e.g. 2^-1075+2^-1129). These coordinates locate
// candidates; the final negative-polynomial proof still uses exact inputs.
inline double rational_to_double(const Q& supplied) {
    if(supplied==0) return 0.;
    const bool negative=supplied<0;
    const Q magnitude=negative ? Q(-supplied) : supplied;
    const Q smallest_normal(std::numeric_limits<double>::min());
    if(magnitude>=smallest_normal) return supplied.convert_to<double>();
    Z numerator=boost::multiprecision::numerator(magnitude);
    const Z denominator=boost::multiprecision::denominator(magnitude);
    numerator<<=1074;
    Z quotient=numerator/denominator;
    const Z remainder=numerator%denominator;
    const Z twice_remainder=remainder*2;
    if(twice_remainder>denominator || (twice_remainder==denominator && (quotient&1)!=0))
        ++quotient;
    // quotient<=2^52, so both conversion and the subnormal-grid ldexp are exact.
    const double result=std::ldexp(quotient.convert_to<double>(),-1074);
    return negative ? -result : result;
}

inline Q coefficient(const Poly& polynomial,std::size_t index) {
    return index<polynomial.size() ? polynomial[index] : Q(0);
}

template<class Visitor>
bool visit_negative_face_points(const Poly& face,Visitor&& visitor) {
    if(face.size()!=9) throw std::invalid_argument("invalid exact face coefficient shape");
    const auto minimum=[](const std::array<Q,3>& values) {
        const Q& a=values[0]; const Q& b=values[1]; const Q& c=values[2];
        std::pair<Q,Q> result{a,Q(0)};
        const std::pair<Q,Q> endpoint{c,Q(1)};
        if(endpoint<result) result=endpoint;
        const Q curvature=a-2*b+c,numerator=a-b;
        if(curvature>0 && numerator>0 && numerator<curvature) {
            const std::pair<Q,Q> interior{a-numerator*numerator/curvature,numerator/curvature};
            if(interior<result) result=interior;
        }
        return result;
    };
    for(int axis=0;axis<2;++axis) for(int side: {0,2}) {
        std::array<Q,3> line;
        for(int j=0;j<3;++j) line[j]=axis==0 ? face[3*side+j] : face[3*j+side];
        const auto candidate=minimum(line);
        if(candidate.first<=0) {
            const FacePoint point=axis==0 ? FacePoint{Q(side)/2,candidate.second}
                                         : FacePoint{candidate.second,Q(side)/2};
            if(visitor(point)) return true;
        }
    }
    const auto power=[](const std::array<Q,3>& values) {
        return trim(Poly{values[0],2*(values[1]-values[0]),values[0]-2*values[1]+values[2]});
    };
    std::array<Q,3> av,bv,cv;
    for(int j=0;j<3;++j) {
        av[j]=face[6+j]-2*face[3+j]+face[j];
        bv[j]=2*(face[3+j]-face[j]);
        cv[j]=face[j];
    }
    const Poly a=power(av),b=power(bv),c=power(cv);
    Poly r(std::max(a.size(),b.size()),Q(0));
    for(std::size_t j=0;j<r.size();++j) r[j]=coefficient(b,j)+2*coefficient(a,j);
    r=trim(std::move(r));
    // Do not primitive-normalize the individual products in 4ac-b^2: that
    // would destroy their relative scale and can change this sign polynomial.
    Poly delta(5,Q(0));
    for(int i=0;i<3;++i) for(int j=0;j<3;++j)
        delta[i+j]+=4*coefficient(a,i)*coefficient(c,j)-coefficient(b,i)*coefficient(b,j);
    delta=trim(std::move(delta));
    if(a.empty() || b.empty() || r.empty() || delta.empty()) return false;
    Poly sign_product{Q(1)};
    for(const Poly* factor: std::array<const Poly*,4>{{&a,&b,&r,&delta}})
        sign_product=multiply(sign_product,*factor);
    auto roots=unit_root_intervals(sign_product);
    roots.emplace_back(Q(1),Q(1));
    Q previous=0;
    for(const auto& bracket: roots) {
        if(previous<bracket.first) {
            const Q v=(previous+bracket.first)/2;
            const Q avalue=value(a,v),bvalue=value(b,v);
            if(avalue>0 && bvalue<0 && value(r,v)>0 && value(delta,v)<0) {
                if(visitor(FacePoint{-bvalue/(2*avalue),v})) return true;
            }
        }
        previous=bracket.second;
    }
    return false;
}

template<class Visitor>
bool visit_face_proposals(const Poly& values,const Coord& lower,const Coord& upper,Visitor&& visitor) {
    if(values.size()!=27) throw std::invalid_argument("invalid exact hex coefficient shape");
    for(int axis=0;axis<3;++axis) {
        bool all_positive=true,all_negative=true;
        for(const auto& index: HEX_INDICES) if(index[axis]<2) {
            auto following=index;
            ++following[axis];
            const Q difference=values[following[0]*9+following[1]*3+following[2]]
                              -values[index[0]*9+index[1]*3+index[2]];
            all_positive=all_positive && difference>0;
            all_negative=all_negative && difference<0;
        }
        const int side=all_positive ? 0 : (all_negative ? 2 : -1);
        if(side<0) continue;
        std::array<int,2> other{};
        for(int j=0,k=0;j<3;++j) if(j!=axis) other[k++]=j;
        Poly face;
        face.reserve(9);
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            std::array<int,3> index{};
            index[axis]=side; index[other[0]]=i; index[other[1]]=j;
            face.push_back(values[index[0]*9+index[1]*3+index[2]]);
        }
        if(visit_negative_face_points(face,[&](const FacePoint& uv) {
            Coord exact_point{Q(0),Q(0),Q(0)};
            exact_point[axis]=side==0 ? lower[axis] : upper[axis];
            for(int j=0;j<2;++j)
                exact_point[other[j]]=lower[other[j]]+(upper[other[j]]-lower[other[j]])*uv[j];
            Point point;
            for(int j=0;j<3;++j) point[j]=rational_to_double(exact_point[j]);
            return visitor(point);
        })) return true;
    }
    return false;
}

class NegativeSearch {
    const Vertices& reference;
    const Vertices& start;
    const Vertices& endpoint;
    const Q& floor;

    bool verified(const Point& point) const {
        Coord represented;
        for(int j=0;j<3;++j) {
            if(!std::isfinite(point[j]) || point[j]<-1. || point[j]>1.) return false;
            represented[j]=exact(point[j]);
        }
        const Q denominator=determinant(reference,represented);
        if(denominator==0) return false;
        return determinant(start,represented)/denominator>floor
            && determinant(endpoint,represented)/denominator<=floor;
    }
public:
    NegativeSearch(const Vertices& r,const Vertices& s,const Vertices& e,const Q& f)
        :reference(r),start(s),endpoint(e),floor(f) {}

    std::optional<Point> search(const IntegerPoly& values,const IntegerPoly& actual,
                                const Coord& lower,const Coord& upper,int depth) const {
        if(*std::min_element(values.begin(),values.end())>0 || axis_positive(values)) return std::nullopt;
        if(depth==0) {
            Poly physical;
            physical.reserve(actual.size());
            for(const Z& coefficient: actual) physical.emplace_back(coefficient);
            std::optional<Point> result;
            visit_face_proposals(physical,lower,upper,[&](const Point& point) {
                if(!verified(point)) return false;
                result=point;
                return true;
            });
            return result;
        }
        Coord middle;
        for(int j=0;j<3;++j) middle[j]=(lower[j]+upper[j])/2;
        for(int x=0;x<2;++x) for(int y=0;y<2;++y) for(int z=0;z<2;++z) {
            const std::array<int,3> halves{x,y,z};
            IntegerPoly child,physical;
            for(int axis=0;axis<3;++axis) {
                child=split_integer_axis(axis==0 ? values : child,axis,halves[axis]);
                physical=split_integer_axis(axis==0 ? actual : physical,axis,halves[axis]);
            }
            Coord child_lower,child_upper;
            for(int j=0;j<3;++j) {
                child_lower[j]=halves[j] ? middle[j] : lower[j];
                child_upper[j]=halves[j] ? upper[j] : middle[j];
            }
            auto result=search(child,physical,child_lower,child_upper,depth-1);
            if(result) return result;
        }
        return std::nullopt;
    }
};

} // namespace negative_detail

inline std::optional<std::array<double,3>> negative_hex_point(
        const double* reference,const double* start,const double* current,
        const double* reference_coefficients,double scale,double min_ratio,
        int max_depth,double reserve) {
    if(max_depth<0 || max_depth>8) throw std::invalid_argument("invalid whole-cell witness depth");
    if(!valid_policy(scale,min_ratio,reserve)) return std::nullopt;
    if(!reference || !start || !current || !reference_coefficients)
        throw std::invalid_argument("invalid whole-cell witness geometry shape");
    for(std::size_t i=0;i<24;++i)
        if(!std::isfinite(reference[i]) || !std::isfinite(start[i]) || !std::isfinite(current[i]))
            return std::nullopt;
    for(std::size_t i=0;i<27;++i) if(!std::isfinite(reference_coefficients[i])) return std::nullopt;
    const Vertices original=vertices_from_doubles(reference,8);
    const Vertices accepted=vertices_from_doubles(start,8);
    const Vertices endpoint=vertices_from_doubles(current,8);
    const Q floor=exact(min_ratio),normalizer=exact(scale),tau=exact(reserve);
    const Poly current_coefficients=coefficients(endpoint,normalizer);
    const Poly original_coefficients=coefficients(original,normalizer);
    Poly reference_upper(27),margin(27),actual_margin(27);
    for(std::size_t i=0;i<27;++i) {
        reference_upper[i]=exact(reference_coefficients[i])+tau;
        if(original_coefficients[i]>reference_upper[i]) return std::nullopt;
        margin[i]=current_coefficients[i]-floor*reference_upper[i];
        actual_margin[i]=current_coefficients[i]-floor*original_coefficients[i];
    }
    const IntegerPoly cached=integerize(margin),actual=integerize(actual_margin);
    const Coord lower{Q(-1),Q(-1),Q(-1)},upper{Q(1),Q(1),Q(1)};
    return negative_detail::NegativeSearch(original,accepted,endpoint,floor)
        .search(cached,actual,lower,upper,max_depth);
}

}} // namespace mk::exact_cell
