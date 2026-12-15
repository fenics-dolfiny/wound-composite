// Normal penalty/damping and transported stick-slip response of a batch lane.
#pragma once
#include "pairs.hpp"

namespace ck {
// Packed response order shared by the batch kernel and contact execution.
// Keep these integer positions stable: Python SCALARS/VECTORS use this layout.
enum class ContactScalar : size_t {
    spring_force, damping_coefficient, normal_velocity, damping_force, total_normal_force,
    capped, normal_potential, potential_used, trial_slip_length, returned_slip_length,
    sliding, friction_dissipation, initial_slip_squared, transported_slip_squared,
    tangential_energy, count
};
enum class ContactVector : size_t {
    tangential_increment, transported_slip, returned_slip, friction_force,
    total_force, history_force, count
};
inline constexpr size_t contact_scalar_count=size_t(ContactScalar::count);
inline constexpr size_t contact_vector_count=size_t(ContactVector::count);
static_assert(contact_scalar_count==15 && contact_vector_count==6,"contact response ABI changed");

inline std::vector<double> aligned_history_weights(const std::vector<int64_t>& ids,
        const std::vector<int64_t>& old_ids,const std::vector<double>& old_weights) {
    if(ids.size()!=old_ids.size() || old_weights.size()!=old_ids.size())
        throw std::invalid_argument("same-facet friction lost accepted weight authority");
    double total=0.;
    for(size_t j=0;j<old_ids.size();++j) {
        const double w=old_weights[j];
        if(!std::isfinite(w)||w < -PARTITION_TOL||w>1.+PARTITION_TOL ||
                std::find(old_ids.begin(),old_ids.begin()+j,old_ids[j])!=old_ids.begin()+j)
            throw std::invalid_argument("same-facet friction lost accepted weight authority");
        total+=w;
    }
    if(std::abs(total-1.)>PARTITION_TOL)
        throw std::invalid_argument("same-facet friction lost accepted weight authority");
    std::vector<double> out;out.reserve(ids.size());
    for(size_t j=0;j<ids.size();++j) {
        const auto found=std::find(old_ids.begin(),old_ids.end(),ids[j]);
        if(found==old_ids.end() || std::find(ids.begin(),ids.begin()+j,ids[j])!=ids.begin()+j)
            throw std::invalid_argument("same-facet friction lost accepted weight authority");
        out.push_back(old_weights[size_t(found-old_ids.begin())]);
    }
    return out;
}

inline V3 averaged_corotated_drive(const std::vector<int64_t>& ids,const std::vector<double>& before,
        const std::vector<double>& after,const std::vector<int64_t>& anchors,
        const FaceFrame& previous,const FaceFrame& current,const double* coordinates,const double* increment,
        size_t count,const V3& current_drive,EndpointCoordinates old={}) {
    if(before.size()!=ids.size() || after.size()!=ids.size() || anchors.empty())
        throw std::invalid_argument("same-facet friction requires matching current weights");
    const auto at=[&](const double* a,int64_t node) {
        if(node<0||size_t(node)>=count)throw std::invalid_argument("same-facet friction vertex outside endpoint");
        return V3{a[3*node],a[3*node+1],a[3*node+2]};
    };
    const auto x0=(old.data || previous!=current) ? at(coordinates,anchors.front()) : V3{};
    const auto u0=old.data ? V3{} : at(increment,anchors.front());V3 correction{};
    for(size_t j=0;j<ids.size();++j) {
        V3 ell;
        if(old.data) {
            const auto edge=sub(at(coordinates,ids[j]),x0);
            const auto prior=sub(old.at(ids[j]),old.at(anchors.front()));
            ell=sub(edge,rotate_material(prior,previous,current));
        } else {
            const auto delta=sub(at(increment,ids[j]),u0);
            if(previous==current) ell=delta;
            else {
                const auto edge=sub(at(coordinates,ids[j]),x0);
                ell=sub(edge,rotate_material(sub(edge,delta),previous,current));
            }
        }
        correction=add(correction,scl(after[j]-before[j],ell));
    }
    return correction==V3{} ? current_drive : add(current_drive,scl(.5,correction));
}

// K_s [N/m] in series with master stiffness/area [N/m^3] over A_s [m^2].
// Positive finite inputs; preserve each nodal producer's ordinary grouping.
inline double nodal_series_stiffness(double Ks,double master_stiffness_per_area,
                                    double As,double beta,bool retained=false) {
    const double tiny=std::numeric_limits<double>::min();
    const auto normal=[tiny](double x) {return std::isfinite(x) && x>=tiny;};
    double value;
    if(retained) {
        const double Km=master_stiffness_per_area*As,numerator=Ks*Km,denominator=Ks+Km,unscaled=numerator/denominator;
        value=beta*unscaled;
        if(normal(Ks)&&normal(master_stiffness_per_area)&&normal(As)&&normal(beta)
           &&normal(Km)&&normal(numerator)&&normal(denominator)&&normal(unscaled)&&normal(value)) return value;
    } else {
        const double numerator=Ks*master_stiffness_per_area,slave_stiffness_per_area=Ks/As,
                     denominator=slave_stiffness_per_area+master_stiffness_per_area,unscaled=numerator/denominator;
        value=beta*unscaled;
        if(normal(Ks)&&normal(master_stiffness_per_area)&&normal(As)&&normal(beta)
           &&normal(numerator)&&normal(slave_stiffness_per_area)&&normal(denominator)&&normal(unscaled)&&normal(value)) return value;
    }
    // Do not materialize an overflowing master_stiffness_per_area*As or an underflowing unscaled
    // series: combine beta with the smaller mantissa before the final ldexp.
    int es,er,ea,em,eb;
    const double ms=std::frexp(Ks,&es),mr=std::frexp(master_stiffness_per_area,&er),ma=std::frexp(As,&ea);
    const double mm=std::frexp(mr*ma,&em);em+=er+ea;
    const bool slave_smaller=es<em || (es==em && ms<=mm);
    const double lo=slave_smaller?ms:mm,hi=slave_smaller?mm:ms;
    const int elo=slave_smaller?es:em,ehi=slave_smaller?em:es;
    const double ratio=std::ldexp(lo/hi,elo-ehi),mb=std::frexp(beta,&eb);
    return std::ldexp((lo*mb)/(1.+ratio),elo+eb);
}

// k*h^2 + 2*c*h = 4*m*2^mass_shift. Preserve ordinary arithmetic.
inline double oscillator_step(double k,double c,double m,double inverse_mass=0.,int mass_shift=0) {
    if(!std::isfinite(k)||!std::isfinite(c)||!std::isfinite(m)||k<0.||c<0.||m<0.)
        throw std::invalid_argument("invalid contact oscillator coefficients");
    if(m==0.) return 0.;
    if(k==0. && c==0.) return INF;
    const double product=k*m,frequency2=inverse_mass>0. ? k*inverse_mass : k/m;
    if(mass_shift==0 && std::isfinite(product) && product>=std::numeric_limits<double>::min()
       && std::isfinite(frequency2) && frequency2>=std::numeric_limits<double>::min()) {
        const double xi=c/(2.*std::sqrt(product));
        if(xi<=1.) return (2./std::sqrt(frequency2))*(std::sqrt(1.+xi*xi)-xi);
    }
    // Solve a*t*t+2*b*t=4 with h=t*2^exponent; do not materialize
    // individually overflowing undamped/damped time scales first.
    int em,ek,ec;
    const double mm=std::frexp(m,&em),mk=std::frexp(k,&ek),mc=std::frexp(c,&ec);
    em+=mass_shift;
    const int delta=em-ek;
    const int half=delta>=0 ? delta/2 : (delta-1)/2; // Python floor division
    const int exponent=k==0. ? em-ec : (c==0. ? half : std::min(half,em-ec));
    const double a=k>0. ? std::ldexp(mk/mm,ek+2*exponent-em) : 0.;
    const double b=c>0. ? std::ldexp(mc/mm,ec+exponent-em) : 0.;
    return std::ldexp(4./(std::sqrt(b*b+4.*a)+b),exponent);
}
template<class Vertices,class Weights>
inline double pair_oscillator_step(int64_t node,const Vertices& vertices,const Weights& weights,
                                    const double* mass,double k,double c) {
    const double ms=mass[node];
    if(!std::isfinite(ms)||ms<0.) throw std::invalid_argument("invalid contact oscillator mass");
    double inverse=ms>0. ? 1./ms : 0.;
    constexpr double tiny=std::numeric_limits<double>::min();
    for(size_t j=0;j<vertices.size();++j) {
        const double m=mass[vertices[j]];
        if(!std::isfinite(m)||m<0.) throw std::invalid_argument("invalid contact oscillator mass");
        if(m>0.) {
            const double w=weights[j],square=w*w;
            inverse+=square/m;
            if(square<tiny && w!=0.) inverse=INF;
        }
    }
    if(inverse>=tiny && inverse<=1./tiny) return oscillator_step(k,c,1./inverse,inverse);

    // Factor out the largest exponent of w²/m. Pass its opposite to the
    // solver so neither the inverse nor the reduced mass has to fit.
    double total=0.;
    int shift=0;
    const auto add=[&](double m,double w) {
        if(m==0. || w==0.) return;
        if(!std::isfinite(w)) throw std::invalid_argument("invalid contact oscillator weight");
        int ew,em;
        const double mw=std::frexp(w,&ew),mm=std::frexp(m,&em);
        const int exponent=2*ew-em;
        if(total==0. || exponent>shift) {
            total=std::ldexp(total,shift-exponent);
            shift=exponent;
        }
        total+=std::ldexp(mw*mw/mm,exponent-shift);
    };
    add(ms,1.);
    for(size_t j=0;j<vertices.size();++j) add(mass[vertices[j]],weights[j]);
    return total==0. ? INF : oscillator_step(k,c,1./total,0.,-shift);
}
// Scalar contact_law runs inside OpenMP regions: norm3_scaled must not throw.
inline double norm3_scaled(const V3& vector) noexcept {
    const double value=norm3_fresh(vector);
    if(!std::isfinite(value) || value<std::sqrt(std::numeric_limits<double>::min()))
        return std::hypot(vector[0],vector[1],vector[2]);
    return value;
}
inline bool friction_bound_coupled(const V3& friction,bool sliding,double spring,double total_normal,
        double area,double mu,double tau_max,bool use_tau,bool spring_only,bool speculative=false) {
    // Enclose the stored trial force at stick, independent of BLAS reduction
    // rounding. The trial/returned scalars are slip lengths, not force norms.
    if(sliding||speculative)return true;
    if(mu<=0.)return false;
    const double load=spring_only ? spring : total_normal,radius=mu*load;
    // Only certified separation removes the adjacent load derivative. Keep
    // cap ties and rounded yield neighborhoods coupled, including the apex.
    const double lower=load==0. ? 0. : std::max(0.,std::nextafter(radius,-INF));
    if(use_tau) {
        const double fixed_upper=tau_max==0. || area==0. ? 0. : std::nextafter(tau_max*area,INF);
        if(fixed_upper<lower)return false;
    }
    return contact_norm_upper(friction.data(),3)>=lower;
}
inline double friction_energy(double kt,double area,const V3& slip) noexcept {
    // Halving a tiny stiffness can lose precision before area rescales it.
    const double half_kt=.5*kt,coefficient=half_kt*area,square=dot3_fresh(slip,slip),energy=coefficient*square;
    const double tiny=std::numeric_limits<double>::min();
    if(std::isfinite(energy) && energy>=tiny && half_kt>=tiny && std::isfinite(coefficient)
            && coefficient>=tiny && std::isfinite(square) && square>=tiny) return energy;
    const double scale=std::max(std::abs(slip[0]),std::max(std::abs(slip[1]),std::abs(slip[2])));
    // A component maximum can hide a NaN. Only finite inputs admit the zero shortcut.
    if(std::isnan(square) || !std::isfinite(kt) || !std::isfinite(area) || !std::isfinite(scale)) return energy;
    if(kt==0. || area==0. || scale==0.) return 0.;
    const auto direction=divs(slip,scale);
    int ek=0,ea=0,es=0;
    const double mk=std::frexp(kt,&ek),ma=std::frexp(area,&ea),ms=std::frexp(scale,&es);
    const double value=((((.5*mk)*ma)*ms)*ms)*dot3_red(direction,direction);
    return std::ldexp(value,ek+ea+2*es);
}
struct FrictionReturn { V3 force,slip; double fraction; };
inline FrictionReturn friction_radial_return(const V3& elastic,const V3& trial,double limit,double magnitude) noexcept {
    if(limit==0.) return {scl(0.,elastic),scl(0.,trial),0.};
    double denominator=0.; int exponent=0;
    if(std::isfinite(magnitude)) {
        const double fraction=limit/magnitude;
        if(fraction>=std::numeric_limits<double>::min())
            return {scl(fraction,elastic),scl(fraction,trial),fraction};
        denominator=std::frexp(magnitude,&exponent);
    } else {
        const double scale=std::max(std::abs(elastic[0]),std::max(std::abs(elastic[1]),std::abs(elastic[2])));
        if(!std::isfinite(scale)) return {scl(0.,elastic),scl(0.,trial),0.};
        const auto direction=divs(elastic,scale);
        denominator=std::frexp(scale,&exponent)*std::sqrt(dot3_red(direction,direction));
    }
    int power=0; const double numerator=std::frexp(limit,&power);
    const double factor=numerator/denominator; power-=exponent;
    const double fraction=std::ldexp(factor,power);
    if(fraction>=1.) return {elastic,trial,1.};
    if(fraction>=std::numeric_limits<double>::min())
        return {scl(fraction,elastic),scl(fraction,trial),fraction};
    const auto scaled=[&](const V3& vector) {
        V3 result;
        for(size_t j=0;j<3;++j) {
            int exponent=0; const double mantissa=std::frexp(vector[j],&exponent);
            result[j]=std::ldexp(mantissa*factor,exponent+power);
        }
        return result;
    };
    return {scaled(elastic),scaled(trial),fraction};
}
// Tangential slip and force use the closest-point normal; projection is scale-free.
inline void contact_law(const V3& n,const V3& v,const V3& du,const V3& old,
                        std::optional<V3> previous,const double* fields,
                        double kn,double cn,double kt,double sigma_cap,double mu,double tau_max,
                        bool use_tau,bool spring_only,double* scalars,double* vectors) {
    double pen=fields[0],area=fields[1],fraction=fields[2];
    double spring=(kn*pen)*area,normal_damping_coefficient=cn*area,vn=dot3_fresh(v,n);
    const bool uncapped=sigma_cap==INF;
    double normal_damping_force=pyfloat::pymax(0.,normal_damping_coefficient*(-vn)),cap=uncapped ? 0. : sigma_cap*area;
    bool capped=!uncapped && spring>cap; if(capped) spring=cap;
    bool potential_used=!uncapped && (capped || fields[3]!=0.);
    double potential=0.;
    if(potential_used && kn>0.) {
        double gc=sigma_cap/kn;
        potential=area*(pen<=gc ? ((.5*kn)*pen)*pen : sigma_cap*pen-((.5*sigma_cap)*sigma_cap)/kn);
    }
    if(!uncapped) normal_damping_force=pyfloat::pymin(normal_damping_force,pyfloat::pymax(0.,cap-spring));
    double total=spring+normal_damping_force;
    V3 tangent=scl(fraction,sub(du,scl(dot3_fresh(du,n),n)));
    V3 transported=slip_transport(old,previous,n),trial=add(transported,tangent);
    double initial_slip_norm2=dot3_fresh(old,old),
           transported_slip_norm2=dot3_fresh(transported,transported);
    V3 elastic=scl((-kt)*area,trial); double magnitude=norm3_scaled(elastic);
    double limit=mu*(spring_only ? spring : total);
    if(use_tau) limit=pyfloat::pymin(limit,tau_max*area);
    bool sliding=magnitude>limit;
    double trial_slip_magnitude=norm3_scaled(trial);
    const auto radial=sliding ? friction_radial_return(elastic,trial,limit,magnitude) : FrictionReturn{elastic,trial,1.};
    const auto& friction=radial.force; const auto& returned=radial.slip;
    double returned_slip_magnitude=sliding ? norm3_scaled(returned) : trial_slip_magnitude;
    const double friction_magnitude=sliding ? norm3_scaled(friction) : 0.;
    double dissipation=friction_magnitude!=0. ? friction_magnitude*((1.-radial.fraction)*trial_slip_magnitude) : 0.;
    double energy=friction_energy(kt,area,returned);
    double values[contact_scalar_count]={spring,normal_damping_coefficient,vn,normal_damping_force,total,double(capped),potential,double(potential_used),
                       trial_slip_magnitude,returned_slip_magnitude,double(sliding),dissipation,
                       initial_slip_norm2,transported_slip_norm2,energy};
    std::copy(values,values+contact_scalar_count,scalars);
    V3 vs[contact_vector_count]={tangent,transported,returned,friction,add(scl(total,n),friction),add(scl(spring,n),friction)};
    for(size_t j=0;j<contact_vector_count;++j) std::copy(vs[j].begin(),vs[j].end(),vectors+j*3);
}
} // namespace ck
