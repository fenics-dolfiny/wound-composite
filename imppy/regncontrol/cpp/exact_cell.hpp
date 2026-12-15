// Literal exact positive completion of imppy/fem/_exact_cell.py. This service
// supplies positive authority only; all policy, subdivisions and proof order
// remain the reference algorithm. No history, communication or moving cache.
#pragma once
#include <boost/multiprecision/gmp.hpp>
#include "../../cpp/numerics_cpp/exact_binary64.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mk::exact_cell {
using Q = boost::multiprecision::mpq_rational;
using Z = boost::multiprecision::mpz_int;
using Poly = std::vector<Q>;
using IntegerPoly = std::vector<Z>;
using Coord = std::array<Q,3>;
using Vertices = std::vector<Coord>;
inline constexpr std::array<std::array<int,3>,8> HEX_SIGNS{{
    {{-1,-1,-1}},{{1,-1,-1}},{{1,1,-1}},{{-1,1,-1}},
    {{-1,-1,1}},{{1,-1,1}},{{1,1,1}},{{-1,1,1}}
}};
inline constexpr std::array<std::array<int,3>,27> HEX_INDICES{{
    {{0,0,0}},{{0,0,1}},{{0,0,2}},{{0,1,0}},{{0,1,1}},{{0,1,2}},{{0,2,0}},{{0,2,1}},{{0,2,2}},
    {{1,0,0}},{{1,0,1}},{{1,0,2}},{{1,1,0}},{{1,1,1}},{{1,1,2}},{{1,2,0}},{{1,2,1}},{{1,2,2}},
    {{2,0,0}},{{2,0,1}},{{2,0,2}},{{2,1,0}},{{2,1,1}},{{2,1,2}},{{2,2,0}},{{2,2,1}},{{2,2,2}}
}};
inline constexpr std::array<int,8> HEX_CORNERS{{0,2,6,8,18,20,24,26}};
inline int flat(const std::array<int,3>& p) {return p[0]*9+p[1]*3+p[2];}
inline std::array<int,2> other_axes(int axis) {
    std::array<int,2> out{};
    int next=0;
    for(int j=0;j<3;++j)if(j!=axis)out[next++]=j;
    return out;
}
inline std::uint64_t binary64_bits(double value) {
    return imppy::exact_binary64::bits(value);
}
inline Q exact(double value) {
    return imppy::exact_binary64::value<Q,Z>(value);
}
inline bool valid_policy(double scale,double ratio,double reserve) {
    constexpr std::uint64_t sign=std::uint64_t(1)<<63;
    constexpr std::uint64_t magnitude=sign-1,nonfinite=0x7ff0000000000000ULL;
    const auto s=binary64_bits(scale),r=binary64_bits(ratio),t=binary64_bits(reserve);
    return (s&magnitude)!=0 && (s&nonfinite)!=nonfinite
        && (!(r&sign) || (r&magnitude)==0) && (r&magnitude)<=0x3ff0000000000000ULL
        && (t&nonfinite)!=nonfinite && (!(t&sign) || (t&magnitude)==0);
}
inline Vertices vertices_from_doubles(const double* values,std::size_t count) {
    Vertices out(count);
    for(std::size_t j=0;j<count;++j)
        for(int c=0;c<3;++c)out[j][c]=exact(values[3*j+c]);
    return out;
}
inline Z positive_lcm(const Z& a,const Z& b) {
    const Z divisor=boost::multiprecision::gcd(a,b);
    return Z((a/divisor)*b);
}
inline Q determinant(const Vertices& vertices,const Coord& point) {
    const auto count=vertices.size();
    Vertices gradients;
    if(count==8) {
        gradients.resize(8);
        for(std::size_t j=0;j<8;++j)for(int axis=0;axis<3;++axis) {
            Q value=Q(HEX_SIGNS[j][axis])/8;
            for(int other=0;other<3;++other)
                if(other!=axis)value*=1+HEX_SIGNS[j][other]*point[other];
            gradients[j][axis]=value;
        }
    } else if(count==6) {
        const Q r=point[0],s=point[1],z=point[2];
        const std::array<Q,3> shapes{{1-r-s,r,s}};
        const std::array<int,3> dr{{-1,1,0}},ds{{-1,0,1}};
        gradients.reserve(6);
        for(int sign:{-1,1})for(int j=0;j<3;++j)
            gradients.push_back(Coord{{Q(1)/2*(1+sign*z)*dr[j],
                Q(1)/2*(1+sign*z)*ds[j],Q(sign)/2*shapes[j]}});
    } else {
        gradients={Coord{{-1,-1,-1}},Coord{{1,0,0}},Coord{{0,1,0}},Coord{{0,0,1}}};
    }
    std::array<Coord,3> jac{};
    for(int c=0;c<3;++c)for(int a=0;a<3;++a)
        for(std::size_t j=0;j<std::min(vertices.size(),gradients.size());++j)
            jac[c][a]+=vertices[j][c]*gradients[j][a];
    const auto& a=jac[0];const auto& b=jac[1];const auto& c=jac[2];
    return Q(a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])
             +a[2]*(b[0]*c[1]-b[1]*c[0]));
}
inline Poly hex_coefficients(const Vertices& vertices,const Q& scale) {
    Z common=1;
    for(const auto& row:vertices)for(const auto& x:row)
        common=positive_lcm(common,denominator(x));
    std::array<std::array<Z,3>,8> integer{};
    for(std::size_t j=0;j<8;++j)for(int c=0;c<3;++c)
        integer[j][c]=numerator(vertices[j][c])*(common/denominator(vertices[j][c]));
    const auto origin=integer[0];
    for(auto& row:integer)for(int c=0;c<3;++c)row[c]-=origin[c];
    IntegerPoly values;
    values.reserve(27);
    for(const auto& index:HEX_INDICES) {
        const std::array<int,3> point{{index[0]-1,index[1]-1,index[2]-1}};
        std::array<std::array<int,3>,8> gradients{};
        for(int j=0;j<8;++j)for(int axis=0;axis<3;++axis)
            gradients[j][axis]=HEX_SIGNS[j][axis]
                *(1+HEX_SIGNS[j][(axis+1)%3]*point[(axis+1)%3])
                *(1+HEX_SIGNS[j][(axis+2)%3]*point[(axis+2)%3]);
        std::array<std::array<Z,3>,3> jac{};
        for(int c=0;c<3;++c)for(int a=0;a<3;++a)
            for(int j=0;j<8;++j)jac[c][a]+=integer[j][c]*gradients[j][a];
        const auto& a=jac[0];const auto& b=jac[1];const auto& c=jac[2];
        values.emplace_back(a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])
                            +a[2]*(b[0]*c[1]-b[1]*c[0]));
    }
    for(int axis=0;axis<3;++axis) {
        const IntegerPoly previous=values;
        for(std::size_t j=0;j<values.size();++j)values[j]=2*previous[j];
        for(const auto& index:HEX_INDICES)if(index[axis]==1) {
            auto low=index,high=index;low[axis]=0;high[axis]=2;
            values[flat(index)]=4*previous[flat(index)]-previous[flat(low)]-previous[flat(high)];
        }
    }
    const Z side=8*common;
    const Z divisor=8*side*side*side*numerator(scale);
    const Z scale_denominator=denominator(scale);
    Poly out;out.reserve(27);
    for(const auto& value:values)out.emplace_back(Q(value*scale_denominator)/Q(divisor));
    return out;
}
inline Poly coefficients(const Vertices& vertices,const Q& scale) {
    if(vertices.size()==4)return {Q(determinant(vertices,Coord{{0,0,0}})/scale)};
    if(vertices.size()==6) {
        Poly result;result.reserve(9);
        for(const auto& rs:std::array<std::array<int,2>,3>{{{{0,0}},{{1,0}},{{0,1}}}}) {
            const Q a=determinant(vertices,Coord{{Q(rs[0]),Q(rs[1]),Q(-1)}})/scale;
            const Q b=determinant(vertices,Coord{{Q(rs[0]),Q(rs[1]),Q(0)}})/scale;
            const Q c=determinant(vertices,Coord{{Q(rs[0]),Q(rs[1]),Q(1)}})/scale;
            result.push_back(a);result.emplace_back(2*b-(a+c)/2);result.push_back(c);
        }
        return result;
    }
    // Both public exact services convert binary64 data to rational first;
    // this is the reference's existing rational HEX branch.
    return hex_coefficients(vertices,scale);
}
inline Q quadratic_minimum(const Q& a,const Q& b,const Q& c) {
    Q lower=std::min(a,c);
    const Q curvature=a-2*b+c,numerator=a-b;
    if(curvature>0 && numerator>0 && numerator<curvature) {
        const Q interior=a-numerator*numerator/curvature;
        lower=std::min(lower,interior);
    }
    return lower;
}
template<class Number>
inline bool quadratic_positive(const Number& a,const Number& b,const Number& c) {
    return a>0 && c>0 && (b>=0 || a*c>b*b);
}
inline IntegerPoly integerize(const Poly& values) {
    Z common=1;
    for(const auto& value:values)common=positive_lcm(common,denominator(value));
    IntegerPoly out;out.reserve(values.size());
    for(const auto& value:values)out.emplace_back(numerator(value)*(common/denominator(value)));
    return out;
}
inline IntegerPoly primitive_integer_polynomial(Poly values) {
    while(!values.empty() && values.back()==0)values.pop_back();
    if(values.empty())return {};
    IntegerPoly out=integerize(values);
    Z content=0;
    for(const auto& value:out)content=boost::multiprecision::gcd(content,value);
    for(auto& value:out)value/=content;
    return out;
}
inline Poly primitive_remainder(const Poly& p,const Poly& q) {
    IntegerPoly remainder=primitive_integer_polynomial(p);
    const IntegerPoly divisor=primitive_integer_polynomial(q);
    if(divisor.empty())throw std::domain_error("zero exact polynomial divisor");
    const Z lead=divisor.back(),absolute_lead=boost::multiprecision::abs(lead);
    while(!remainder.empty() && remainder.size()>=divisor.size()) {
        const auto offset=remainder.size()-divisor.size();
        const Z coefficient=lead>0?Z(remainder.back()):Z(-remainder.back());
        for(auto& value:remainder)value*=absolute_lead;
        for(std::size_t j=0;j<divisor.size();++j)remainder[offset+j]-=coefficient*divisor[j];
        while(!remainder.empty() && remainder.back()==0)remainder.pop_back();
        if(!remainder.empty()) {
            Z content=0;
            for(const auto& value:remainder)content=boost::multiprecision::gcd(content,value);
            for(auto& value:remainder)value/=content;
        }
    }
    Poly out;out.reserve(remainder.size());
    for(const auto& value:remainder)out.emplace_back(value);
    return out;
}
inline IntegerPoly split_integer_axis(const IntegerPoly& values,int axis,int half) {
    IntegerPoly result=values;
    for(auto& value:result)value*=4;
    const auto other=other_axes(axis);
    for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
        std::array<int,3> index{};index[other[0]]=i;index[other[1]]=j;
        std::array<int,3> ids{};
        for(int k=0;k<3;++k){index[axis]=k;ids[k]=flat(index);}
        const Z a=values[ids[0]],b=values[ids[1]],c=values[ids[2]],middle=a+2*b+c;
        if(half==0){result[ids[0]]=4*a;result[ids[1]]=2*(a+b);result[ids[2]]=middle;}
        else {result[ids[0]]=middle;result[ids[1]]=2*(b+c);result[ids[2]]=4*c;}
    }
    return result;
}
inline bool axis_positive(const IntegerPoly& values) {
    for(int axis=0;axis<3;++axis) {
        const auto other=other_axes(axis);
        bool positive=true;
        for(int i=0;i<3 && positive;++i)for(int j=0;j<3;++j) {
            std::array<int,3> index{};index[other[0]]=i;index[other[1]]=j;
            std::array<int,3> ids{};
            for(int k=0;k<3;++k){index[axis]=k;ids[k]=flat(index);}
            if(!quadratic_positive(values[ids[0]],values[ids[1]],values[ids[2]])) {
                positive=false;break;
            }
        }
        if(positive)return true;
    }
    return false;
}
inline bool root_free_unit(Poly p) {
    while(!p.empty() && p.back()==0)p.pop_back();
    if(p.empty() || p.size()>6)return false;
    while(p.size()>1 && p.front()==0)p.erase(p.begin());
    const auto sum=[](const Poly& values){Q out=0;for(const auto& value:values)out+=value;return out;};
    while(p.size()>1 && sum(p)==0) {
        Poly quotient;
        Q value=p.back();quotient.push_back(value);
        // reversed(p[1:-1]) in the exact reference.
        for(std::size_t j=p.size()-1;j>1;--j){value+=p[j-1];quotient.push_back(value);}
        if(p.front()+value!=0)throw std::logic_error("exact unit boundary deflation");
        std::reverse(quotient.begin(),quotient.end());p=std::move(quotient);
    }
    if(p.size()==1)return true;
    Poly derivative;derivative.reserve(p.size()-1);
    for(std::size_t j=1;j<p.size();++j)derivative.emplace_back(Q(j)*p[j]);
    std::vector<Poly> sequence{p,derivative};
    while(!sequence.back().empty()) {
        Poly remainder=primitive_remainder(sequence[sequence.size()-2],sequence.back());
        if(remainder.empty())break;
        for(auto& value:remainder)value=-value;
        sequence.push_back(std::move(remainder));
    }
    const auto variations=[&](bool at_one) {
        int previous=0,count=0;
        for(const auto& polynomial:sequence) {
            const Q value=at_one?sum(polynomial):polynomial.front();
            if(value!=0){const int sign=value>0?1:-1;if(previous && previous!=sign)++count;previous=sign;}
        }
        return count;
    };
    return variations(false)==variations(true);
}
inline bool positive_quartic_unit(Poly p) {
    while(!p.empty() && p.back()==0)p.pop_back();
    Q sum=0;for(const auto& value:p)sum+=value;
    return !p.empty() && p.size()<=5 && p.front()>0 && sum>0 && root_free_unit(p);
}
inline std::array<Q,3> power(const std::array<Q,3>& p) {
    return {{p[0],2*(p[1]-p[0]),p[0]-2*p[1]+p[2]}};
}
inline bool positive_stationary_free_face(const Poly& face) {
    for(int axis=0;axis<2;++axis)for(int side:{0,2}) {
        const Q a=axis==0?face[3*side]:face[side];
        const Q b=axis==0?face[3*side+1]:face[3+side];
        const Q c=axis==0?face[3*side+2]:face[6+side];
        if(quadratic_minimum(a,b,c)<=0)return false;
    }
    std::array<Q,3> a{},b{},c{};
    for(int j=0;j<3;++j){a[j]=face[6+j]-2*face[3+j]+face[j];b[j]=2*(face[3+j]-face[j]);c[j]=face[j];}
    a=power(a);b=power(b);c=power(c);
    Poly stationary(6,Q(0));
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k:{1,2})
        stationary[i+j+k-1]+=4*a[i]*a[j]*k*c[k]-2*a[i]*b[j]*k*b[k]+k*a[k]*b[i]*b[j];
    return root_free_unit(stationary);
}
inline bool positive_face_quartic(const Poly& face) {
    std::array<Q,3> a{},b{},c{};
    for(int j=0;j<3;++j){a[j]=face[6+j]-2*face[3+j]+face[j];b[j]=2*(face[3+j]-face[j]);c[j]=face[j];}
    if(*std::min_element(a.begin(),a.end())<=0)return false;
    a=power(a);b=power(b);c=power(c);
    Poly h(5,Q(0));
    for(int i=0;i<3;++i)for(int j=0;j<3;++j)h[i+j]+=4*a[i]*c[j]-b[i]*b[j];
    return positive_quartic_unit(h);
}
inline bool positive_monotone_face(const Poly& values) {
    for(int axis=0;axis<3;++axis) {
        Poly differences;
        for(const auto& index:HEX_INDICES)if(index[axis]<2) {
            auto next=index;++next[axis];
            differences.emplace_back(values[flat(next)]-values[flat(index)]);
        }
        int side;
        if(*std::min_element(differences.begin(),differences.end())>0)side=0;
        else if(*std::max_element(differences.begin(),differences.end())<0)side=2;
        else continue;
        const auto other=other_axes(axis);
        Poly face;face.reserve(9);
        for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
            std::array<int,3> index{};index[axis]=side;index[other[0]]=i;index[other[1]]=j;
            face.push_back(values[flat(index)]);
        }
        std::array<Q,3> yy{},zz{};
        Poly yz;
        for(int j=0;j<3;++j)yy[j]=2*(face[6+j]-2*face[3+j]+face[j]);
        for(int i=0;i<3;++i)zz[i]=2*(face[3*i+2]-2*face[3*i+1]+face[3*i]);
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)
            yz.emplace_back(4*(face[3*(i+1)+j+1]-face[3*(i+1)+j]-face[3*i+j+1]+face[3*i+j]));
        const Q a=*std::min_element(yy.begin(),yy.end()),c=*std::min_element(zz.begin(),zz.end());
        Q b=0;for(const auto& value:yz){const Q absolute=boost::multiprecision::abs(value);b=std::max(b,absolute);}
        const Q determinant=a*c-b*b;
        if(a>0 && c>0 && determinant>0) {
            constexpr std::array<int,3> weights{{1,2,1}};
            Q value=0,dy=0,dz=0;
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)value+=face[3*i+j]*weights[i]*weights[j];
            value/=16;
            for(int j=0;j<3;++j)dy+=(face[6+j]-face[j])*weights[j];
            dy/=4;
            for(int i=0;i<3;++i)dz+=(face[3*i+2]-face[3*i])*weights[i];
            dz/=4;
            const Q absolute_product=boost::multiprecision::abs(Q(dy*dz));
            const Q penalty=(c*dy*dy+2*b*absolute_product+a*dz*dz)/(2*determinant);
            if(value-penalty>0)return true;
        }
        if(positive_face_quartic(face))return true;
        if(positive_stationary_free_face(face))return true;
    }
    return false;
}
inline bool positive_integer_hex(const IntegerPoly& values,int depth) {
    if(*std::min_element(values.begin(),values.end())>0)return true;
    for(const auto index:HEX_CORNERS)if(values[index]<=0)return false;
    if(axis_positive(values))return true;
    if(depth==0) {
        Poly rational;rational.reserve(values.size());
        for(const auto& value:values)rational.emplace_back(value);
        return positive_monotone_face(rational);
    }
    for(int h0:{0,1})for(int h1:{0,1})for(int h2:{0,1}) {
        IntegerPoly child=values;
        const std::array<int,3> halves{{h0,h1,h2}};
        for(int axis=0;axis<3;++axis)child=split_integer_axis(child,axis,halves[axis]);
        if(!positive_integer_hex(child,depth-1))return false;
    }
    return true;
}
inline bool positive(const Poly& values,std::size_t count,int depth) {
    const IntegerPoly integer=integerize(values);
    if(count==8)return positive_integer_hex(integer,depth);
    if(count==6) {
        for(int j:{0,3,6})if(!quadratic_positive(integer[j],integer[j+1],integer[j+2]))return false;
        return true;
    }
    return integer[0]>0;
}
inline bool cell_positive(const double* coordinates,std::size_t count,
                          const double* reference_coefficients,double scale,
                          double min_ratio,int max_depth,double reserve) {
    if(max_depth<0 || max_depth>8)throw std::invalid_argument("invalid whole-cell certificate depth");
    if(!valid_policy(scale,min_ratio,reserve))return false;
    if(count!=4 && count!=6 && count!=8)throw std::invalid_argument("invalid whole-cell exact completion shape");
    const std::size_t size=count==4?1:count==6?9:27;
    for(std::size_t j=0;j<3*count;++j)if(!std::isfinite(coordinates[j]))return false;
    for(std::size_t j=0;j<size;++j)if(!std::isfinite(reference_coefficients[j]))return false;
    Poly reference;reference.reserve(size);
    for(std::size_t j=0;j<size;++j)reference.push_back(exact(reference_coefficients[j]));
    const Q tau=exact(reserve);
    Poly lower;lower.reserve(size);
    for(const auto& value:reference)lower.emplace_back(value-tau);
    if(!positive(lower,count,max_depth))return false;
    const Vertices vertices=vertices_from_doubles(coordinates,count);
    const Poly current=coefficients(vertices,exact(scale));
    const Q ratio=exact(min_ratio);
    Poly margin;margin.reserve(size);
    for(std::size_t j=0;j<size;++j)margin.emplace_back(current[j]-ratio*(reference[j]+tau));
    return positive(margin,count,max_depth);
}
} // namespace mk::exact_cell
