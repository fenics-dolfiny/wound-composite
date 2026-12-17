// Lifecycle input/output boundary. History, closure, remapping and MPI payload
// execution remain Python-free and publish only after the final agreement.
#include <cstring>
#include <cstdint>
#include "lifecycle_protocol.hpp"
#include "face_bindings.h"
#include "history_bindings.h"
#include "array_bindings.h"
#include "protocol_bindings.h"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;
namespace contact_bridge {
namespace {
using Array=py::array_t<double,py::array::c_style | py::array::forcecast>;
ck::NodeMetadata metadata(py::handle data) {
    ck::NodeMetadata out;
    for(const auto& item:py::cast<py::dict>(data)) {
        auto value=py::cast<py::tuple>(item.second);
        out.emplace(py::cast<ck::Node>(item.first),ck::ContactNodeRecord{value[0].cast<ck::Node>(),value[1].cast<ck::V3>()});
    }
    return out;
}
std::vector<ck::ContactFaceRecord> faces(py::handle data) {
    std::vector<ck::ContactFaceRecord> out;
    for(auto face:py::reinterpret_borrow<py::sequence>(data)) out.push_back(import_contact_face(face));
    return out;
}
ck::ContactLifecycleView import_view(py::dict data) {
    ck::ContactLifecycleView view; view.nodes=data["nodes"].cast<ck::Ids>(); view.faces=faces(data["faces"]);
    view.metadata=metadata(data["metadata"]); view.step=data["step"].cast<ck::Node>();
    view.overrides=data["overrides"].cast<std::map<ck::Node,ck::Node>>();
    view.home_nodes=data["home_nodes"].cast<std::set<ck::Node>>();
    auto records=metadata(data["task_metadata"]);
    auto homes=data["homes"].cast<std::map<ck::Node,ck::Node>>();
    auto areas=data["areas"].cast<std::map<ck::Node,double>>();
    auto effective=data["effective"].cast<std::map<ck::Node,double>>();
    for(const auto& [n,m]:records) {
        const bool assigned=areas.count(n);
        view.tasks.emplace(n,ck::ContactTask{homes.at(n),assigned ? areas.at(n) : 0.,assigned ? effective.at(n) : 0.,m,assigned});
    }
    return view;
}
py::dict export_metadata(const ck::NodeMetadata& data) {
    py::dict out; for(const auto& [n,m]:data) out[py::int_(n)]=py::make_tuple(m.host,m.reference); return out;
}
py::object export_faces(const std::vector<ck::ContactFaceRecord>& data) {
    py::list out;
    for(const auto& f:data) out.append(export_contact_face(f));
    return out;
}
py::dict export_view(const ck::ContactLifecycleView& view) {
    py::dict out; auto nodes=copied_array(view.nodes);
    out["nodes"]=nodes; out["faces"]=export_faces(view.faces); out["metadata"]=export_metadata(view.metadata);
    py::dict tasks,homes,areas,effective;
    for(const auto& [n,t]:view.tasks) {
        auto key=py::int_(n); tasks[key]=py::make_tuple(t.metadata.host,t.metadata.reference);
        homes[key]=t.home; if(t.assigned) { areas[key]=t.area; effective[key]=t.effective; }
    }
    out["task_metadata"]=tasks; out["homes"]=homes; out["areas"]=areas; out["effective"]=effective;
    out["overrides"]=view.overrides; return out;
}
py::dict export_closure(const ck::ContactClosure& closure) {
    py::dict out; out["acc"]=export_accumulator(closure.acc);
    out["pairs_closed"]=closure.pairs_closed; out["keys_remapped"]=closure.keys_remapped;
    // the lifecycle rows of the per-birth record, (rows, RECORD_LIFECYCLE)
    if(closure.record.size()%ck::RECORD_LIFECYCLE) throw std::logic_error("lifecycle record rows have a ragged width");
    py::array_t<double> record({py::ssize_t(closure.record.size()/ck::RECORD_LIFECYCLE),py::ssize_t(ck::RECORD_LIFECYCLE)});
    if(!closure.record.empty()) std::memcpy(record.mutable_data(),closure.record.data(),closure.record.size()*sizeof(double));
    out["record"]=record; return out;
}
py::dict metrics(const ck::ContactCommunication& comm,const ck::TransportStats& s) {
    py::dict out,mpi;
#define FIELD(n) out[#n]=s.n
    FIELD(received_bytes); FIELD(field_bytes); FIELD(routing_bytes); FIELD(plan_builds); FIELD(plan_reuses);
    FIELD(buffer_allocations); FIELD(peer_messages); FIELD(search_windows); FIELD(search_count_exchanges);
    FIELD(search_payloads_sent); FIELD(search_payloads_received); FIELD(search_bytes_sent); FIELD(search_bytes_received);
    FIELD(search_buffer_bytes_peak); FIELD(search_peers_peak);
#undef FIELD
    const auto& m=comm.calls;
    mpi["Allreduce"]=m.allreduce; mpi["Alltoall"]=m.alltoall; mpi["Alltoallv"]=m.alltoallv;
    mpi["Allgather"]=m.allgather; mpi["Allgatherv"]=m.allgatherv;
    mpi["Isend"]=m.isend; mpi["Irecv"]=m.irecv; mpi["Waitall"]=m.waitall;
    out["mpi"]=mpi; return out;
}
py::dict migrate(int handle,py::handle state,py::dict data,py::dict config) {
    auto comm=contact_communicator(handle); comm->require_main_thread();
    std::unique_ptr<HistoryTransaction> staged; ck::ContactLifecycleView view;
    std::map<ck::Node,ck::Node> destinations; int batch=0,window=0; std::string error;
    try {
        if(config.contains("boundary_error") && !config["boundary_error"].cast<std::string>().empty())
            throw py::value_error(config["boundary_error"].cast<std::string>());
        staged=begin_history_transaction(state); view=import_view(data);
        destinations=config["destinations"].cast<std::map<ck::Node,ck::Node>>();
        batch=config["batch"].cast<int>(); window=config["window"].cast<int>();
    } catch(const std::exception& e) { error=e.what(); }
    ck::ContactMigrationResult result;
    {
        py::gil_scoped_release release;
        comm->phase("contact migration input boundary",[&] { if(!error.empty()) throw std::invalid_argument(error); });
        result=ck::migrate_contact(comm,staged->history,std::move(view),destinations,batch,window);
    }
    py::dict out;
    comm->phase("contact migration output boundary",[&] {
        if(result.changed) staged->prepare();
        out=export_view(result.view); out["moved"]=result.moved; out["changed"]=result.changed;
    });
    out["metrics"]=metrics(*comm,result.stats);
    if(result.changed) staged->publish();
    return out;
}
py::dict close_surface(int handle,py::handle state,py::dict data,py::dict config,py::handle reference_input,
                      py::handle displacement_input,py::object previous) {
    auto comm=contact_communicator(handle); comm->require_main_thread();
    std::unique_ptr<HistoryTransaction> staged; ck::ContactLifecycleView view;
    std::vector<ck::ContactFaceRecord> owners;
    ck::Ids nodes,removed; std::vector<unsigned char> owned; std::vector<double> ref;
    std::optional<std::vector<double>> prior; ck::Node step=0; int window=0; bool defer_body=false; std::string error;
    Array reference,displacement;
    try {
        if(config.contains("boundary_error") && !config["boundary_error"].cast<std::string>().empty())
            throw py::value_error(config["boundary_error"].cast<std::string>());
        staged=begin_history_transaction(state); view=import_view(data);
        reference=py::cast<Array>(reference_input); displacement=py::cast<Array>(displacement_input);
        owners=faces(data["owner_faces"]); nodes=data["mesh_nodes"].cast<ck::Ids>();
        owned=data["owned"].cast<std::vector<unsigned char>>(); removed=config["removed"].cast<ck::Ids>();
        step=config["step"].cast<ck::Node>(); window=config["window"].cast<int>();
        if(config.contains("defer_body")) defer_body=config["defer_body"].cast<bool>();
        if(config.contains("transfer"))
            throw py::value_error("removed-master transfer is unsupported; use actual-deletion closure");
        if(reference.ndim()!=2 || reference.shape(1)!=3 || displacement.ndim()!=2 || displacement.shape(1)!=3)
            throw py::value_error("contact surface endpoints must have three columns");
        ref=input_copy<double>(reference); align_borrowed(displacement);
        if(!previous.is_none()) {
            auto old=previous.cast<Array>(); prior=input_copy<double>(old);
        }
    } catch(const std::exception& e) { error=e.what(); }
    ck::ContactSurfaceClosure result;
    {
        py::gil_scoped_release release;
        comm->phase("contact surface input boundary",[&] { if(!error.empty()) throw std::invalid_argument(error); });
        result=ck::close_distributed_surface(comm,staged->history,view,owners,nodes,owned,ref,
            {displacement.data(),size_t(displacement.shape(0)),3,3,1},prior,removed,step,window,defer_body);
    }
    py::dict out;
    comm->phase("contact surface output boundary",[&] {
        staged->prepare(); out=export_closure(result.closure); out["faces"]=export_faces(result.faces);
    });
    out["metrics"]=metrics(*comm,result.stats);
    staged->publish(); return out;
}
} // namespace
void bind_contact_lifecycle(py::module_& module) {
    module.def("close_contact_topology",[](py::handle state,const ck::Ids& face_map,const ck::Ids& removed,
                    Array displacement,ck::Node step,bool role,bool forward,bool reverse,const ck::Ids& population,
                    bool record,bool deleted_masters,const ck::Ids& deleted_slaves,bool defer_body,
                    py::object current_coordinates,py::object previous_coordinates) {
        if(displacement.ndim()!=2 || displacement.shape(1)!=3) throw py::value_error("closure displacement must be (nodes,3)");
        py::array now,old;ck::EndpointCoordinates now_view,old_view;
        if(current_coordinates.is_none()!=previous_coordinates.is_none())
            throw py::value_error("contact closure requires both original endpoints");
        if(!current_coordinates.is_none()) {
            const auto checked=[&](py::handle value) {
                if(!py::isinstance<py::array>(value))throw py::value_error("original closure endpoint must be an array");
                auto a=py::reinterpret_borrow<py::array>(value);
                if(!a.dtype().equal(py::dtype::of<double>())||a.ndim()!=2||a.shape(0)!=displacement.shape(0)||a.shape(1)!=3||
                   !(a.flags()&py::array::c_style)||reinterpret_cast<std::uintptr_t>(a.data())%alignof(double))
                    throw py::value_error("original closure endpoint must be aligned contiguous float64 (nodes,3)");
                const auto* data=static_cast<const double*>(a.data());
                for(py::ssize_t i=0;i<a.size();++i)if(!ck::force_work_finite(data[i]))
                    throw py::value_error("nonfinite original closure endpoint");
                return a;
            };
            now=checked(current_coordinates);old=checked(previous_coordinates);
            if(displacement.shape(0)) {
                now_view={static_cast<const double*>(now.data()),3};old_view={static_cast<const double*>(old.data()),3};
            }
        }
        auto staged=begin_history_transaction(state); ck::ContactClosure result;
        auto du=input_copy<double>(displacement);
        { py::gil_scoped_release release;
          result=ck::close_contact_topology(staged->history,face_map,removed,du,step,role,forward,reverse,population,
                                           record,deleted_masters,deleted_slaves,defer_body,now_view,old_view); }
        staged->prepare(); auto out=export_closure(result); staged->publish(); return out;
    },py::arg("state"),py::arg("face_map"),py::arg("removed"),py::arg("displacement"),py::arg("step"),py::arg("role"),
      py::arg("forward"),py::arg("reverse"),py::arg("population"),py::arg("record")=false,
      py::arg("deleted_masters")=false,py::arg("deleted_slaves")=ck::Ids{},py::arg("defer_body")=false,
      py::arg("current_coordinates")=py::none(),py::arg("previous_coordinates")=py::none());
    module.def("migrate_contact",&migrate);
    module.def("close_contact_surface",&close_surface);
}
} // namespace contact_bridge
