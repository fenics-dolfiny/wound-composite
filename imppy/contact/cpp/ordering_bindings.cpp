// Runtime discovery only. NumPy's own compiled double SVD/angle/sort loops
// retain its LAPACK and tie policy without Python evaluation callbacks.
// ABI reference: numpy v1.26.4 numpy/linalg/umath_linalg.cpp, svd_wrapper.
#include "ordering.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <cstring>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>
namespace py=pybind11;
namespace contact_bridge {
namespace {
std::pair<ck::NumericLoop,void*> double_loop(py::handle value,int inputs,int outputs,const char* signature) {
    if(!PyObject_TypeCheck(value.ptr(),&PyUFunc_Type)) throw py::type_error("native contact requires a numerical ufunc");
    auto* function=reinterpret_cast<PyUFuncObject*>(value.ptr());
    if(function->nin!=inputs || function->nout!=outputs ||
       (signature && (!function->core_signature || std::string(function->core_signature)!=signature)))
        throw py::value_error("native contact numerical loop signature changed");
    for(int i=0;i<function->ntypes;++i) {
        bool match=true;
        for(int j=0;j<inputs+outputs;++j) match&=function->types[i*(inputs+outputs)+j]==NPY_DOUBLE;
        if(match) return {function->functions[i],function->data[i]};
    }
    throw py::value_error("native contact double numerical loop is unavailable");
}
}
void bind_ordering(py::module_& module) {
    if(_import_array()<0 || _import_umath()<0) throw py::error_already_set();
    auto numpy=py::module_::import("numpy"),linalg=py::module_::import("numpy.linalg._umath_linalg");
    // NumPy 2.3 unified the former m/n-specific wrappers and made
    // p=min(m,n) explicit in the gufunc signature. Keep the installed
    // runtime's own double loops; admit only these checked layouts.
    const bool has_svd_n_s=py::hasattr(linalg,"svd_n_s");
    auto svd=linalg.attr(has_svd_n_s ? "svd_n_s" : "svd_s");
    auto angle=numpy.attr("arctan2");
    ck::OrderingBackend backend;
    std::tie(backend.svd,backend.svd_data)=double_loop(svd,1,3,
        has_svd_n_s ? "(m,n)->(m,n),(n),(n,n)" : "(m,n)->(m,p),(p),(p,n)");
    std::tie(backend.atan2,backend.atan2_data)=double_loop(angle,2,1,nullptr);
    auto descriptor=py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_DOUBLE)));
    if(!descriptor) throw py::error_already_set();
#if NPY_ABI_VERSION >= 0x02000000
    backend.argsort=PyDataType_GetArrFuncs(reinterpret_cast<PyArray_Descr*>(descriptor.ptr()))->argsort[NPY_QUICKSORT];
#else
    backend.argsort=reinterpret_cast<PyArray_Descr*>(descriptor.ptr())->f->argsort[NPY_QUICKSORT];
#endif
    backend.require(); ck::ordering_backend=backend;
    module.attr("_ordering_runtime")=py::make_tuple(svd,angle,descriptor);
    using Array=py::array_t<double,py::array::c_style | py::array::forcecast>;
    module.def("face_vertex_order",[](const Array& coordinates) {
        if(coordinates.ndim()!=2 || coordinates.shape(1)!=3) throw py::value_error("expected face points (n,3)");
        std::vector<ck::V3> points(coordinates.shape(0));
        for(size_t i=0;i<points.size();++i)
            std::memcpy(points[i].data(),reinterpret_cast<const char*>(coordinates.data())+3*i*sizeof(double),3*sizeof(double));
        std::vector<int64_t> order; ck::V3 normal;
        { py::gil_scoped_release release; order=ck::face_vertex_order(points); normal=ck::plane_normal_pca(points); }
        return py::make_tuple(order,normal);
    });
}
} // namespace contact_bridge
