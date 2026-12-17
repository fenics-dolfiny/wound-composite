// Rank-local pure-array Flanagan--Belytschko viscous law. No MPI/history.
#include "viscous_hourglass.hpp"
#include <pybind11/numpy.h>
#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mk::viscous_hourglass {
namespace py=pybind11;
using Real=py::array_t<double,py::array::c_style>;
using Index=py::array_t<std::int64_t,py::array::c_style>;
using Matrix3=Eigen::Matrix<double,3,3>;
using Gamma=Eigen::Matrix<double,4,8>;

template<class T,int Flags> static void aligned(const py::array_t<T,Flags>& a) {
    if(reinterpret_cast<std::uintptr_t>(a.data())%alignof(T))
        throw py::value_error("hourglass arrays must be aligned");
}
struct Input {
    const std::int64_t* vertices;
    const double *reference,*gradient,*volume,*modes,*base,*activity,*displacement;
    py::ssize_t cells,width,count,nodes;
    Input(const Index& v,const Real& x,const Real& b,const Real& vol,const Real& h,
          const Real& c,const Real& a,const Real& u)
        :vertices(v.data()),reference(x.data()),gradient(b.data()),volume(vol.data()),
         modes(h.data()),base(c.data()),activity(a.data()),displacement(u.data()),
         cells(v.ndim()==2 ? v.shape(0) : 0),
         width(v.ndim()==2 ? v.shape(1) : 0),count(h.ndim()==2 ? h.shape(0) : 0),
         nodes(u.size()/3) {
        aligned(v);aligned(x);aligned(b);aligned(vol);aligned(h);aligned(c);aligned(a);aligned(u);
        if(v.ndim()!=2 || (width!=4 && width!=6 && width!=8)
                || h.ndim()!=2 || h.shape(1)!=width || count<0 || count>4
                || x.ndim()!=3 || x.shape(0)!=cells || x.shape(1)!=width || x.shape(2)!=3
                || b.ndim()!=3 || b.shape(0)!=cells || b.shape(1)!=width || b.shape(2)!=3
                || vol.ndim()!=1 || vol.size()!=cells || c.ndim()!=1 || c.size()!=cells
                || a.ndim()!=1 || a.size()!=cells || u.ndim()!=1 || u.size()%3
                || cells>std::numeric_limits<py::ssize_t>::max()/(3*width))
            throw py::value_error("invalid viscous hourglass array layout");
        for(py::ssize_t k=0;k<h.size();++k)
            if(!std::isfinite(modes[k]))throw py::value_error("nonfinite hourglass modes");
        for(py::ssize_t k=0;k<v.size();++k)
            if(vertices[k]<0 || vertices[k]>=nodes)throw py::value_error("hourglass node index outside field");
        for(py::ssize_t e=0;e<cells;++e)
            if(!std::isfinite(activity[e]) || activity[e]<0. || activity[e]>1.)
                throw py::value_error("hourglass activity must be finite in [0,1]");
    }
};

// Shared current projector for force and spectral damping rows. Only active
// cells reach this function; deleted forensic geometry is never evaluated.
static double projection(const Input& in,py::ssize_t e,Gamma& gamma) {
    Eigen::Matrix<double,8,3> x,b,bhat;
    Matrix3 f=Matrix3::Zero();
    for(py::ssize_t a=0;a<in.width;++a) {
        const auto node=in.vertices[e*in.width+a];
        for(int i=0;i<3;++i) {
            x(a,i)=in.reference[(e*in.width+a)*3+i]+in.displacement[i*in.nodes+node];
            b(a,i)=in.gradient[(e*in.width+a)*3+i];
            if(!std::isfinite(x(a,i)) || !std::isfinite(b(a,i)))
                throw std::invalid_argument("nonfinite active hourglass geometry");
        }
        f.noalias()+=x.row(a).transpose()*b.row(a);
    }
    if(!f.allFinite())throw std::invalid_argument("nonfinite active hourglass mean map");
    const Eigen::PartialPivLU<Matrix3> factor(f);
    for(int i=0;i<3;++i) {
        const double pivot=factor.matrixLU()(i,i);
        if(!std::isfinite(pivot) || pivot==0.)
            throw std::invalid_argument("singular or unrepresentable active hourglass geometry");
    }
    const double j=factor.determinant();
    if(!std::isfinite(j) || j==0.)
        throw std::invalid_argument("singular or unrepresentable active hourglass geometry");
    const Matrix3 inverse=factor.inverse();
    if(!inverse.allFinite())throw std::invalid_argument("unrepresentable active hourglass inverse");
    bhat.topRows(in.width).noalias()=b.topRows(in.width)*inverse;
    for(py::ssize_t m=0;m<in.count;++m) {
        Eigen::RowVector3d hx=Eigen::RowVector3d::Zero();
        for(py::ssize_t a=0;a<in.width;++a)hx+=in.modes[m*in.width+a]*x.row(a);
        for(py::ssize_t a=0;a<in.width;++a) {
            gamma(m,a)=in.modes[m*in.width+a]-hx.dot(bhat.row(a));
            if(!std::isfinite(gamma(m,a)))throw std::invalid_argument("unrepresentable hourglass projector");
        }
    }
    const double v0=in.volume[e],base=in.base[e],absolute=std::abs(j);
    if(!std::isfinite(v0) || v0<=0. || !std::isfinite(base) || base<0.)
        throw std::invalid_argument("invalid active hourglass reference coefficient");
    const double length=std::cbrt(absolute*v0);
    const double coefficient=((base*in.activity[e])*(length*length))/absolute;
    if(!std::isfinite(coefficient) || coefficient<0.)
        throw std::invalid_argument("unrepresentable hourglass damping coefficient");
    return coefficient;
}

static py::tuple force(Index vertices,Real reference,Real gradient,Real volume,Real modes,
                       Real base,Real activity,Real displacement,Real velocity) {
    const Input in(vertices,reference,gradient,volume,modes,base,activity,displacement);
    aligned(velocity);
    if(velocity.ndim()!=1 || velocity.size()!=displacement.size())
        throw py::value_error("hourglass velocity must match component-major displacement");
    Real forces({in.cells,in.width,py::ssize_t(3)}),power(in.cells);
    auto* force_data=forces.mutable_data();auto* power_data=power.mutable_data();
    const auto* velocity_data=velocity.data();
    std::fill_n(force_data,forces.size(),0.);std::fill_n(power_data,power.size(),0.);
    {
        py::gil_scoped_release release;
        if(in.count)for(py::ssize_t e=0;e<in.cells;++e) {
            if(in.activity[e]==0.)continue;
            Gamma gamma;const double coefficient=projection(in,e,gamma);
            Eigen::Matrix<double,4,3> rate=Eigen::Matrix<double,4,3>::Zero();
            for(py::ssize_t a=0;a<in.width;++a) {
                const auto node=in.vertices[e*in.width+a];
                for(int i=0;i<3;++i) {
                    const double v=velocity_data[i*in.nodes+node];
                    if(!std::isfinite(v))throw std::invalid_argument("nonfinite active hourglass velocity");
                    for(py::ssize_t m=0;m<in.count;++m)rate(m,i)+=gamma(m,a)*v;
                }
            }
            const double p=coefficient*rate.topRows(in.count).squaredNorm();
            if(!std::isfinite(p) || p<0.)throw std::invalid_argument("unrepresentable hourglass power");
            power_data[e]=p;
            for(py::ssize_t a=0;a<in.width;++a)for(int i=0;i<3;++i) {
                double value=0.;for(py::ssize_t m=0;m<in.count;++m)value+=gamma(m,a)*rate(m,i);
                value*=-coefficient;
                if(!std::isfinite(value))throw std::invalid_argument("unrepresentable hourglass force");
                force_data[(e*in.width+a)*3+i]=value;
            }
        }
    }
    return py::make_tuple(std::move(forces),std::move(power));
}

static Real rows(Index vertices,Real reference,Real gradient,Real volume,Real modes,
                 Real base,Real activity,Real displacement) {
    const Input in(vertices,reference,gradient,volume,modes,base,activity,displacement);
    Real result({in.cells,in.width});auto* result_data=result.mutable_data();
    std::fill_n(result_data,result.size(),0.);
    {
        py::gil_scoped_release release;
        if(in.count)for(py::ssize_t e=0;e<in.cells;++e) {
            if(in.activity[e]==0.)continue;
            Gamma gamma;const double coefficient=projection(in,e,gamma);
            using Small=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,0,4,4>;
            Small gram(in.count,in.count);
            gram.noalias()=gamma.topLeftCorner(in.count,in.width)*gamma.topLeftCorner(in.count,in.width).transpose();
            if(!gram.allFinite())throw std::invalid_argument("unrepresentable hourglass Gram matrix");
            Eigen::SelfAdjointEigenSolver<Small> eigen(gram,Eigen::EigenvaluesOnly);
            if(eigen.info()!=Eigen::Success || !eigen.eigenvalues().allFinite())
                throw std::invalid_argument("hourglass symmetric eigenvalue solve failed");
            const double bound=coefficient*eigen.eigenvalues()[in.count-1];
            if(!std::isfinite(bound) || bound<0.)throw std::invalid_argument("unrepresentable hourglass damping bound");
            std::fill_n(result_data+e*in.width,in.width,bound);
        }
    }
    return result;
}

void bind(py::module_& module) {
    module.def("hourglass_viscous_force",&force,
        py::arg("vertices").noconvert(),py::arg("reference").noconvert(),py::arg("gradient").noconvert(),
        py::arg("volume").noconvert(),py::arg("modes").noconvert(),py::arg("base").noconvert(),
        py::arg("activity").noconvert(),py::arg("displacement").noconvert(),py::arg("velocity").noconvert());
    module.def("hourglass_viscous_rows",&rows,
        py::arg("vertices").noconvert(),py::arg("reference").noconvert(),py::arg("gradient").noconvert(),
        py::arg("volume").noconvert(),py::arg("modes").noconvert(),py::arg("base").noconvert(),
        py::arg("activity").noconvert(),py::arg("displacement").noconvert());
}
}
