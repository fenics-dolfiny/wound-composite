// Setup/rebuild import only: no Python arrays remain borrowed during MPI work.
#pragma once
#include <cstring>
#include "distributed_volume.hpp"
#include <pybind11/numpy.h>

namespace contact_bridge {
inline std::shared_ptr<const ck::DistributedNodalVolume> import_distributed_volume(pybind11::handle value) {
    namespace py=pybind11;
    if(value.is_none()) return nullptr;
    const auto input=py::cast<py::dict>(value);
    auto out=std::make_shared<ck::DistributedNodalVolume>();
    auto ids=[&](const char* name) {
        auto raw=py::array::ensure(input[name]);
        if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u'))
            throw py::value_error("distributed nodal volume IDs must be integer vectors");
        if(raw.dtype().kind()=='u') {
            auto wide=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
            if(!wide) throw py::value_error("cannot convert unsigned distributed nodal volume IDs");
            for(py::ssize_t i=0;i<wide.size();++i) {
                uint64_t value;
                std::memcpy(&value,reinterpret_cast<const char*>(wide.data())+i*sizeof(value),sizeof(value));
                if(value>uint64_t(std::numeric_limits<ck::Node>::max()))
                    throw py::value_error("distributed nodal volume ID exceeds int64");
            }
        }
        auto array=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>::ensure(raw);
        if(!array) throw py::value_error("cannot convert distributed nodal volume IDs");
        ck::Ids result(size_t(array.size()));
        if(!result.empty()) std::memcpy(result.data(),array.data(),result.size()*sizeof(ck::Node));
        return result;
    };
    auto real=[&](const char* name,int width=1) {
        auto array=py::array_t<double,py::array::c_style | py::array::forcecast>::ensure(input[name]);
        if(!array || (width==1 ? array.ndim()!=1 : array.ndim()!=2 || array.shape(1)!=width))
            throw py::value_error("invalid distributed nodal volume real array shape");
        std::vector<double> result(size_t(array.size()));
        if(!result.empty()) std::memcpy(result.data(),array.data(),result.size()*sizeof(double));
        return result;
    };
    out->cell_ids=ids("cell_ids"); out->cell_hosts=ids("cell_hosts"); out->cell_ptr=ids("cell_ptr");
    out->cell_vertices=ids("cell_vertices"); out->nodes=ids("nodes"); out->node_ptr=ids("node_ptr");
    out->node_cells=ids("node_cells");
    const auto live=ids("node_live");
    for(ck::Node flag:live) {
        if(flag!=0 && flag!=1) throw py::value_error("invalid distributed nodal cell activity flag");
        out->node_live.push_back(static_cast<unsigned char>(flag));
    }
    out->reference=real("reference",3); out->cell_volume=real("cell_volume");
    out->cell_dbar=real("cell_dbar",6); out->cell_reference_scale=real("cell_reference_scale");
    out->incident_block=real("incident_block",6); out->node_K=real("node_K"); out->node_A=real("node_A");
    out->node_tau=real("node_tau"); out->node_D=real("node_D",6); out->node_Dmax=real("node_Dmax");
    out->validate();
    return out;
}
}
