// Immutable face-record I/O shared by search, lifecycle and controller adapters.
#pragma once
#include "search_protocol.hpp"
#include <pybind11/stl.h>

namespace contact_bridge {
inline ck::ContactFaceRecord import_contact_face(pybind11::handle value) {
    auto row=pybind11::reinterpret_borrow<pybind11::sequence>(value);
    if(row.size()!=6 && row.size()!=7 && row.size()!=8) throw pybind11::value_error("invalid contact face record width");
    ck::ContactFaceRecord face{row[0].cast<ck::Node>(),row[4].cast<ck::Node>(),row[1].cast<ck::Ids>(),
        row[2].cast<ck::Ids>(),row[3].cast<ck::Ids>(),row[5].cast<double>(),{}};
    if(row.size()>=7) face.feature_support=row[6].cast<std::vector<ck::FeatureLoop>>();
    if(row.size()==8) {
        auto volume=pybind11::reinterpret_borrow<pybind11::sequence>(row[7]);
        if(volume.size()!=0 && volume.size()!=9) throw pybind11::value_error("invalid nodal contact face owner width");
        if(volume.size()) {
            face.has_nodal_owner=true; face.volume_element=volume[0].cast<ck::Node>();
            for(size_t i=0;i<8;++i) face.volume_scale[i]=volume[i+1].cast<double>();
            if(face.volume_element<0 || !(face.volume_scale[0]>0.) || !(face.volume_scale[7]>0.) ||
               !std::all_of(face.volume_scale.begin(),face.volume_scale.end(),[](double x) { return std::isfinite(x); }))
                throw pybind11::value_error("invalid nodal contact face owner scale");
        }
    }
    return face;
}
inline pybind11::tuple export_contact_face(const ck::ContactFaceRecord& face) {
    if(face.has_nodal_owner) {
        pybind11::tuple volume(9); volume[0]=pybind11::int_(face.volume_element);
        for(size_t i=0;i<8;++i) volume[i+1]=pybind11::float_(face.volume_scale[i]);
        return pybind11::make_tuple(face.number,face.vertices,face.owner_vertices,face.neighbors,
            face.order,face.activity,face.feature_support,volume);
    }
    if(face.feature_support.empty()) return pybind11::make_tuple(face.number,face.vertices,face.owner_vertices,
        face.neighbors,face.order,face.activity);
    return pybind11::make_tuple(face.number,face.vertices,face.owner_vertices,face.neighbors,face.order,face.activity,face.feature_support);
}
}
