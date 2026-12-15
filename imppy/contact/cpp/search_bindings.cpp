// Standalone native search protocol I/O for direct callers and MPI
// differential witnesses, separate from the distributed contact controller.
#include "protocol_bindings.h"
#include "search_protocol.hpp"
#include "face_bindings.h"
#include "array_bindings.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <cstdint>
#include <cstring>
namespace py=pybind11;
namespace contact_bridge {
namespace {
using Doubles=py::array_t<double,py::array::c_style | py::array::forcecast>;
using Ints=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>;
ck::Ids ids(py::handle object) {
    auto raw=py::array::ensure(object);
    if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u'))
        throw py::value_error("contact identities require one-dimensional integer arrays");
    if(raw.dtype().kind()=='u') {
        auto values=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
        if(!values) throw py::value_error("cannot convert unsigned contact identities");
        for(py::ssize_t i=0;i<values.size();++i) {
            uint64_t value; std::memcpy(&value,reinterpret_cast<const char*>(values.data())+size_t(i)*sizeof(value),sizeof(value));
            if(value>uint64_t(std::numeric_limits<ck::Node>::max()))
                throw py::value_error("contact identity exceeds signed int64");
        }
    }
    auto values=Ints::ensure(raw);
    if(!values) throw py::value_error("cannot convert signed contact identities");
    if(!values.size()) return {};
    if(reinterpret_cast<std::uintptr_t>(values.data())%alignof(ck::Node)==0)
        return {values.data(),values.data()+values.size()};
    ck::Ids result(size_t(values.size()));
    std::memcpy(result.data(),values.data(),result.size()*sizeof(ck::Node)); return result;
}
struct SearchBoundary {
    std::shared_ptr<ck::ContactCommunication> comm;
    std::unique_ptr<ck::NativeContactSearch> search;
    std::vector<ck::ContactFaceRecord> faces;
    std::map<ck::Node,ck::ContactNodeRecord> metadata;
    ck::TransportStats stats;
    bool busy=false;
    SearchBoundary(int handle,int window,py::handle records,py::dict nodes):comm(contact_communicator(handle)) {
        std::string error;
        try {
            for(auto face:py::reinterpret_borrow<py::sequence>(records)) faces.push_back(import_contact_face(face));
            for(auto node:nodes) {
                const auto value=node.second.cast<std::pair<ck::Node,ck::V3>>();
                metadata.emplace(node.first.cast<ck::Node>(),ck::ContactNodeRecord{value.first,value.second});
            }
            search=std::make_unique<ck::NativeContactSearch>(comm,window);
        } catch(const std::exception& exception) { error=exception.what(); }
        py::gil_scoped_release release;
        comm->phase("contact search ownership inputs",[&] { if(!error.empty()) throw std::invalid_argument(error); });
    }
    py::dict evaluate(py::handle fields,py::handle numbers,py::handle coordinates,
                      py::handle needed,py::handle mandatory,py::handle bounds,ck::Node generation,
                      double factor,int batch,bool history_only,double feature_h) {
        comm->require_main_thread();
        if(busy) throw std::runtime_error("native contact search is already active");
        struct Lease { bool& value; explicit Lease(bool& v):value(v) { v=true; } ~Lease() { value=false; } } lease(busy);
        std::vector<ck::ContactFaceFields> geometry;
        std::vector<ck::V3> points;
        ck::Ids query,history,required; ck::V3 lo{},hi{}; std::string error;
        try {
            auto f=py::cast<Doubles>(fields),x=py::cast<Doubles>(coordinates),box=py::cast<Doubles>(bounds);
            query=ids(numbers); history=ids(needed); required=ids(mandatory);
            if(f.ndim()!=2 || f.shape(0)!=py::ssize_t(faces.size()) || (f.shape(1)!=8 && f.shape(1)!=ck::contact_geometry_width) ||
               x.ndim()!=2 || x.shape(0)!=py::ssize_t(query.size()) || x.shape(1)!=3 || box.size()!=6)
                throw py::value_error("native contact search field shape mismatch");
            geometry.resize(faces.size()); points.resize(query.size());
            for(size_t i=0;i<faces.size();++i) {
                if(f.shape(1)==ck::contact_geometry_width) {
                    if(reinterpret_cast<std::uintptr_t>(f.data())%alignof(double)) {
                        std::array<double,ck::contact_geometry_width> row;
                        std::memcpy(row.data(),reinterpret_cast<const char*>(f.data())+ck::contact_geometry_width*i*sizeof(double),ck::contact_geometry_width*sizeof(double));
                        geometry[i]=ck::unpack_contact_geometry(row.data());
                    } else geometry[i]=ck::unpack_contact_geometry(f.data()+ck::contact_geometry_width*i);
                    continue;
                }
                const auto* row=reinterpret_cast<const char*>(f.data())+8*i*sizeof(double);
                std::memcpy(geometry[i].center.data(),row,3*sizeof(double));
                std::memcpy(geometry[i].normal.data(),row+3*sizeof(double),3*sizeof(double));
                double edge,invalid;std::memcpy(&edge,row+6*sizeof(double),sizeof(double));std::memcpy(&invalid,row+7*sizeof(double),sizeof(double));
                geometry[i].edge=edge; geometry[i].invalid=bool(invalid);
            }
            for(size_t i=0;i<query.size();++i)
                std::memcpy(points[i].data(),reinterpret_cast<const char*>(x.data())+3*i*sizeof(double),3*sizeof(double));
            std::memcpy(lo.data(),box.data(),3*sizeof(double));
            std::memcpy(hi.data(),reinterpret_cast<const char*>(box.data())+3*sizeof(double),3*sizeof(double));
        } catch(const std::exception& exception) { error=exception.what(); }
        ck::NativeSearchResult result;
        {
            py::gil_scoped_release release;
            comm->phase("contact search field inputs",[&] { if(!error.empty()) throw std::invalid_argument(error); });
            result=search->search(faces,geometry,metadata,generation,query,points,
                std::set<ck::Node>(history.begin(),history.end()),std::set<ck::Node>(required.begin(),required.end()),
                lo,hi,factor,batch,stats,history_only,nullptr,feature_h);
        }
        py::dict out,nodes,geometry_out,candidates;
        py::list records; for(const auto& face:result.faces) records.append(export_contact_face(face));
        for(const auto& node:result.metadata) nodes[py::int_(node.first)]=py::make_tuple(node.second.host,node.second.reference);
        for(const auto& row:result.geometry) {
            const auto& f=row.second;
            if(f.has_features) {
                std::array<double,ck::contact_geometry_width> values; ck::pack_contact_geometry(f,values.data());
                geometry_out[py::int_(row.first)]=values;
            } else geometry_out[py::int_(row.first)]=std::array<double,8>{f.center[0],f.center[1],f.center[2],f.normal[0],f.normal[1],f.normal[2],f.edge,double(f.invalid)};
        }
        for(const auto& pool:result.candidates) candidates[py::int_(pool.first)]=copied_array(pool.second);
        out["faces"]=records; out["metadata"]=nodes; out["geometry"]=geometry_out; out["candidates"]=candidates;
        return out;
    }
    py::dict counters() const {
        if(busy) throw std::runtime_error("native contact search is already active");
        py::dict out;
#define FIELD(name) out[#name]=stats.name
        FIELD(search_windows); FIELD(search_count_exchanges); FIELD(search_payloads_sent); FIELD(search_payloads_received);
        FIELD(search_bytes_sent); FIELD(search_bytes_received); FIELD(search_buffer_bytes_peak); FIELD(search_peers_peak);
        FIELD(received_bytes); FIELD(peer_messages); FIELD(query_points_peak); FIELD(fallback_queries);
#undef FIELD
        const auto& c=comm->calls;
        out["Allreduce"]=c.allreduce; out["Alltoall"]=c.alltoall; out["Allgather"]=c.allgather;
        out["Irecv"]=c.irecv; out["Isend"]=c.isend; out["Waitall"]=c.waitall;
        return out;
    }
};
} // namespace
void bind_contact_search(py::module_& module) {
    py::class_<SearchBoundary>(module,"NativeContactSearch")
        .def(py::init<int,int,py::handle,py::dict>())
        .def("evaluate",&SearchBoundary::evaluate,py::arg("geometry"),py::arg("nodes"),py::arg("coordinates"),
             py::arg("needed"),py::arg("mandatory"),py::arg("bounds"),py::arg("generation"),
             py::arg("dip_factor")=2.,py::arg("batch")=256,py::arg("history_only")=false,py::arg("feature_h")=0.)
        .def_property_readonly("counters",&SearchBoundary::counters);
}
} // namespace contact_bridge
