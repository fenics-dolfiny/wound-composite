// Native distributed contact's explicit configuration, field-input and result
// boundary. No Python callbacks execute during the numerical/MPI transaction.
#include "distributed.hpp"
#include "face_bindings.h"
#include "protocol_bindings.h"
#include "history_bindings.h"
#include "array_bindings.h"
#include "distributed_volume_bindings.h"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
namespace py=pybind11;
namespace contact_bridge {
namespace {
using Doubles=py::array_t<double,py::array::forcecast>;
template<class T> std::vector<T> vector(py::handle source) {
    if constexpr(std::is_integral_v<T>) {
        auto raw=py::array::ensure(source);
        if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u' &&
                                    !(std::is_same_v<T,unsigned char> && raw.dtype().kind()=='b')))
            throw py::value_error("native contact identities require one-dimensional integer arrays");
        if(raw.dtype().kind()=='u') {
            auto wide=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
            if(!wide) throw py::value_error("cannot convert unsigned contact identities");
            for(py::ssize_t i=0;i<wide.size();++i) {
                uint64_t value;
                std::memcpy(&value,reinterpret_cast<const char*>(wide.data())+i*sizeof(value),sizeof(value));
                if(value>uint64_t(std::numeric_limits<T>::max()))
                    throw py::value_error("native contact integer is not representable");
            }
        } else if(raw.dtype().kind()=='i') {
            auto wide=py::array_t<int64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
            if(!wide) throw py::value_error("cannot convert signed contact identities");
            for(py::ssize_t i=0;i<wide.size();++i) {
                int64_t value;
                std::memcpy(&value,reinterpret_cast<const char*>(wide.data())+i*sizeof(value),sizeof(value));
                if(value<int64_t(std::numeric_limits<T>::min()) || value>int64_t(std::numeric_limits<T>::max()))
                    throw py::value_error("native contact integer is not representable");
            }
        }
    }
    auto data=py::array_t<T,py::array::c_style | py::array::forcecast>::ensure(source);
    if(!data) throw py::value_error("invalid native distributed contact array");
    std::vector<T> out(size_t(data.size()));
    if(!out.empty()) std::memcpy(out.data(),data.data(),out.size()*sizeof(T));
    return out;
}
// Rebuilds and in-place updates import the same owned domain tables. The
// caller prepares them against its local mesh map only after import succeeds.
std::shared_ptr<ck::NodalDomainTopology> import_nodal_domain(py::handle value) {
    auto source=value.cast<py::dict>();
    auto domain=std::make_shared<ck::NodalDomainTopology>();
    domain->cell_ids=vector<ck::Node>(source["cell_ids"]);
    domain->element_rows=vector<ck::Node>(source["element_rows"]);
    for(ck::Node width:vector<ck::Node>(source["nvert"])) {
        if(width!=4 && width!=6 && width!=8) throw std::invalid_argument("invalid nodal cell corner count");
        domain->cells.nvert.push_back(int(width));
    }
    domain->cells.vertices=vector<ck::Node>(source["vertices"]);
    domain->cells.refs=vector<double>(source["refs"]);
    for(ck::Node flag:vector<ck::Node>(source["live"])) {
        if(flag!=0 && flag!=1) throw std::invalid_argument("invalid nodal material presence flag");
        domain->live.push_back(static_cast<unsigned char>(flag));
    }
    for(ck::Node flag:vector<ck::Node>(source["selected"])) {
        if(flag!=0 && flag!=1) throw std::invalid_argument("invalid nodal boundary selection flag");
        domain->selected.push_back(static_cast<unsigned char>(flag));
    }
    domain->face_cells=vector<ck::Node>(source["face_cells"]);
    for(auto face:source["faces"]) domain->faces.push_back(import_contact_face(face));
    return domain;
}
py::array readonly_coordinates(const std::shared_ptr<const std::vector<double>>& values) {
    auto retained=std::make_unique<std::shared_ptr<const std::vector<double>>>(values);
    py::capsule base(retained.get(),[](void* pointer) { delete static_cast<std::shared_ptr<const std::vector<double>>*>(pointer); });
    retained.release();
    py::array out(py::dtype::of<double>(),{py::ssize_t(values->size()/3),py::ssize_t(3)},
                  {py::ssize_t(3*sizeof(double)),py::ssize_t(sizeof(double))},values->data(),base);
    out.attr("setflags")(false); return out;
}
void align_readonly(Doubles& a) {
    // NumPy permits C-contiguous buffers with an unaligned base address.
    // The handle owns the exceptional copy for the entire numerical call.
    if(reinterpret_cast<uintptr_t>(a.data())%alignof(double))
        a=a.attr("copy")("C").cast<Doubles>();
}
ck::MatrixView matrix(Doubles& a) {
    if(a.ndim()!=2) throw py::value_error("native contact fields must be matrices");
    if(a.strides(0)%ptrdiff_t(sizeof(double)) || a.strides(1)%ptrdiff_t(sizeof(double)))
        a=a.attr("copy")("C").cast<Doubles>();
    else align_readonly(a);
    return {a.data(),size_t(a.shape(0)),size_t(a.shape(1)),a.strides(0)/ptrdiff_t(sizeof(double)),a.strides(1)/ptrdiff_t(sizeof(double))};
}

// Python NativeDistributedContact(handle, data, policy) boundary. Producer:
// imppy/contact/distributed/native.py NativeContactBoundary.inputs/_policy.
// Construction/evaluation are collective on the Fortran communicator handle;
// rank-local import failures join phase agreement before numerical exchanges.
// data required groups: mesh_nodes/mesh_hosts and plate_rows/bullet_rows
// (global integer IDs/rows), owned (one byte per local mesh node), reference
// (n_mesh,3), slave_nodes/slave_hosts, slave_reference (n_slave,3),
// slave_areas (n_slave), faces (ContactFace tuples), generation (integer).
// Optional slave_entry_* and slave_loop_* arrays form matching CSR topology,
// reference shares, orientation and support metadata. Nodal production adds
// nodal_volume, nodal_domain, material_cells and material_live; feature_* keys
// carry complete physical-feature halo data. Named input-group producers in
// native.py define the nested records and replacement identities.
// policy required keys: h_min/active_min/hysteresis/quad_epsilon,
// query_batch/peer_window and mutable_surface.
// Optional reverse/topk select reverse search; feature_h sets its horizon;
// reply_threads (default 1), lend_bytes (default 0), constitutive_lending
// (default 0) configure the node-shared lending team at collective setup.
// evaluate(state, config, displacement, velocity, mass, cell_activity=None):
// fields are binary64 (n_local,3) matrices in local mesh-node order (strided
// component-major views are supported); cell_activity is a contiguous vector
// in owned-cell order. config includes the resolved law/time/execution keys
// parsed by import_parameters plus optional boundary_error, published,
// known_view_generation, reconfigure, update, exposed_displacement and exposed_activity.
// reconfigure=(all groups, policy, view); update=(changed groups, policy,
// view, group names).
// Results include owner_rows and owner_values (9 columns,14 with viz),
// completed mesh_coordinates, view_generation and optional nodes/faces/
// metadata, diagnostics/validity/rejections, force extrema, damping evidence,
// reverse_filter and warnings. An exposed-boundary retry first returns only
// exposed_requests. Publication commits staged history only after
// the complete collective transaction and output preparation succeed.
struct DistributedBoundary {
    std::shared_ptr<ck::ContactCommunication> comm;
    std::unique_ptr<ck::NativeDistributedContact> native;
    bool busy=false;
    // the per-evaluation local work outside the transaction's phases: the trial history copy,
    // and the output boundary's three parts (the history compaction, the result export, the view export)
    double staging_seconds=0.,boundary_prepare_seconds=0.,boundary_export_seconds=0.,boundary_view_seconds=0.;
    // Diagnostic controller replacements by path and their steady-clock times,
    // including input preparation and view publication.
    ck::Node controller_updates=0,controller_rebuilds=0;
    double controller_update_seconds=0.,controller_rebuild_seconds=0.;
    DistributedBoundary(std::shared_ptr<ck::ContactCommunication> c,std::unique_ptr<ck::NativeDistributedContact> n)
        :comm(std::move(c)),native(std::move(n)) {}
    static auto inputs_from(py::dict data,py::dict config) {
        auto inputs=std::make_shared<ck::DistributedContactInputs>();
        ck::DistributedContactPolicy policy;
#define IDS(name) inputs->name=vector<ck::Node>(data[#name])
            IDS(mesh_nodes); IDS(mesh_hosts); IDS(plate_rows); IDS(bullet_rows); IDS(slave_nodes); IDS(slave_hosts);
#undef IDS
#define VALUES(name) inputs->name=vector<double>(data[#name])
            VALUES(reference); VALUES(slave_reference); VALUES(slave_areas);
#undef VALUES
            inputs->owned=vector<unsigned char>(data["owned"]);
            if(data.contains("slave_entry_offsets")) {   // the slaves' entry tables
                inputs->has_entries=true;
                inputs->slave_entry_offsets=vector<ck::Node>(data["slave_entry_offsets"]);
                inputs->slave_entry_shares=vector<double>(data["slave_entry_shares"]);
                inputs->slave_entry_normals=vector<double>(data["slave_entry_normals"]);
                inputs->slave_entry_oriented=vector<unsigned char>(data["slave_entry_oriented"]);
                inputs->slave_entry_faces=vector<ck::Node>(data["slave_entry_faces"]);
                inputs->slave_entry_signs=vector<signed char>(data["slave_entry_signs"]);
                inputs->slave_loop_offsets=vector<ck::Node>(data["slave_loop_offsets"]);
                inputs->slave_loop_vertices=vector<ck::Node>(data["slave_loop_vertices"]);
                inputs->slave_support_nodes=vector<ck::Node>(data["slave_support_nodes"]);
                inputs->slave_support_hosts=vector<ck::Node>(data["slave_support_hosts"]);
                inputs->slave_support_reference=vector<double>(data["slave_support_reference"]);
                if(inputs->slave_entry_offsets.empty() || size_t(inputs->slave_entry_offsets.back())!=inputs->slave_entry_shares.size()
                   || inputs->slave_entry_normals.size()!=3*inputs->slave_entry_shares.size()
                   || inputs->slave_entry_oriented.size()!=inputs->slave_entry_shares.size()
                   || inputs->slave_entry_faces.size()!=inputs->slave_entry_shares.size()
                   || inputs->slave_entry_signs.size()!=inputs->slave_entry_shares.size()
                   || inputs->slave_support_hosts.size()!=inputs->slave_support_nodes.size()
                   || inputs->slave_support_reference.size()!=3*inputs->slave_support_nodes.size())
                    throw std::invalid_argument("invalid contact slave entry table");
                ck::validate_entry_csr(inputs->slave_entry_offsets.data(),inputs->slave_entry_offsets.size(),nullptr,
                                       inputs->slave_entry_shares.size());     // monotone, from 0
                ck::validate_entry_csr(inputs->slave_loop_offsets.data(),inputs->slave_loop_offsets.size(),nullptr,
                                      inputs->slave_loop_vertices.size());
                const auto nf=inputs->slave_loop_offsets.size()-1;
                for(size_t f=0;f<nf;++f) {
                    const auto count=inputs->slave_loop_offsets[f+1]-inputs->slave_loop_offsets[f];
                    if(count!=3 && count!=4) throw std::invalid_argument("invalid contact slave face loop");
                }
                for(size_t e=0;e<inputs->slave_entry_shares.size();++e) {
                    const auto face=inputs->slave_entry_faces[e];
                    const auto sign=inputs->slave_entry_signs[e];
                    if(inputs->slave_entry_oriented[e]>1 || (sign!=1 && sign!=-1)
                       || (inputs->slave_entry_oriented[e] ? (face<0 || size_t(face)>=nf) : face!=-1))
                        throw std::invalid_argument("oriented contact slave entry has no current face support");
                }
            }
            if(data.contains("feature_nodes")) {
                inputs->has_features=true;
                inputs->feature_nodes=vector<ck::Node>(data["feature_nodes"]);
                inputs->feature_hosts=vector<ck::Node>(data["feature_hosts"]);
                inputs->feature_reference=vector<double>(data["feature_reference"]);
                for(auto row:data["feature_loops"]) inputs->feature_loops.push_back(vector<ck::Node>(row));
                if(data.contains("feature_owner_of")) inputs->feature_owner_of=vector<ck::Node>(data["feature_owner_of"]);
                if(data.contains("feature_faces")) inputs->feature_faces=vector<ck::Node>(data["feature_faces"]);
                if(data.contains("feature_face_hosts")) inputs->feature_face_hosts=vector<ck::Node>(data["feature_face_hosts"]);
            }
            if(data.contains("nodal_volume")) inputs->nodal_volume=import_distributed_volume(data["nodal_volume"]);
            if(data.contains("nodal_domain")) {
                inputs->material_cells=vector<ck::Node>(data["material_cells"]);
                for(ck::Node flag:vector<ck::Node>(data["material_live"])) {
                    if(flag!=0 && flag!=1) throw std::invalid_argument("invalid owned material presence flag");
                    inputs->material_live.push_back(static_cast<unsigned char>(flag));
                }
                auto domain=import_nodal_domain(data["nodal_domain"]);
                ck::IndexMap local;
                for(size_t i=0;i<inputs->mesh_nodes.size();++i) local.emplace(inputs->mesh_nodes[i],ck::Node(i));
                domain->prepare(local,inputs->mesh_nodes.size());
                inputs->nodal_domain=std::move(domain);
            }
            inputs->generation=data["generation"].cast<ck::Node>();
            for(auto face:data["faces"]) inputs->faces.push_back(import_contact_face(face));
            policy=policy_from(config);
        return std::make_pair(std::move(inputs),policy);
    }
    // inputs_from's policy block, verbatim: shared by the rebuild and the update requests
    static ck::DistributedContactPolicy policy_from(py::dict config) {
        ck::DistributedContactPolicy policy;
#define POLICY(name) policy.name=config[#name].cast<decltype(policy.name)>()
            const double h_min=config["h_min"].cast<double>();
            POLICY(active_min);
            const double hysteresis=config["hysteresis"].cast<double>();
            POLICY(quad_epsilon); POLICY(query_batch); POLICY(peer_window); POLICY(mutable_surface);
            if(config.contains("feature_h")) POLICY(feature_h);
            if(config.contains("reverse")) {
                POLICY(reverse);
                policy.reverse_policy={h_min,hysteresis,config["topk"].cast<int>()};
            }
            // owner-reply threads; absent = 1, the serial roundtrip
            if(config.contains("reply_threads")) {
                const int threads=config["reply_threads"].cast<int>();
                if(threads<1) throw std::invalid_argument("contact reply_threads must be positive");
                policy.reverse_policy.reply_threads=threads;
            }
            // B_lend of lend-only core lending; absent or 0 = no lending
            if(config.contains("lend_bytes")) {
                const auto bytes=config["lend_bytes"].cast<ck::Node>();
                if(bytes<0) throw std::invalid_argument("contact lend_bytes must be nonnegative");
                if(bytes>0 && policy.reverse_policy.reply_threads<2)
                    throw std::invalid_argument("contact core lending needs reply_threads >= 2");
                policy.reverse_policy.lend_bytes=bytes;
            }
#undef POLICY
        return policy;
    }
    // Decode the named input groups carried by a controller replacement request.
    static ck::ControllerUpdateGroups update_groups(py::handle names) {
        ck::ControllerUpdateGroups changed;
        for(auto item:names) {
            const auto name=item.cast<std::string>();
            if(name=="faces") changed.faces=true;
            else if(name=="slaves") changed.slaves=true;
            else if(name=="entries") changed.entries=true;
            else if(name=="features") changed.features=true;
            else if(name=="volume") changed.volume=true;
            else if(name=="domain") changed.domain=true;
            else if(name=="live") changed.live=true;
            else throw std::invalid_argument("unknown contact controller update group "+name);
        }
        return changed;
    }
    // Re-import each changed group completely into copied bound inputs, clearing
    // its old contents first and using inputs_from expressions. The mesh group is retained.
    static void import_update(py::dict data,const ck::ControllerUpdateGroups& changed,ck::DistributedContactInputs& inputs,
                              const ck::IndexMap& local) {
        if(changed.faces) {
            inputs.faces.clear();
            for(auto face:data["faces"]) inputs.faces.push_back(import_contact_face(face));
        }
        if(changed.slaves) {
            inputs.slave_nodes=vector<ck::Node>(data["slave_nodes"]); inputs.slave_hosts=vector<ck::Node>(data["slave_hosts"]);
            inputs.slave_reference=vector<double>(data["slave_reference"]); inputs.slave_areas=vector<double>(data["slave_areas"]);
        }
        if(changed.entries) {
            inputs.has_entries=false;
            inputs.slave_entry_offsets={0}; inputs.slave_entry_shares.clear(); inputs.slave_entry_normals.clear();
            inputs.slave_entry_oriented.clear(); inputs.slave_entry_faces.clear(); inputs.slave_entry_signs.clear();
            inputs.slave_loop_offsets={0}; inputs.slave_loop_vertices.clear(); inputs.slave_support_nodes.clear();
            inputs.slave_support_hosts.clear(); inputs.slave_support_reference.clear();
            if(data.contains("slave_entry_offsets")) {
                inputs.has_entries=true;
                inputs.slave_entry_offsets=vector<ck::Node>(data["slave_entry_offsets"]);
                inputs.slave_entry_shares=vector<double>(data["slave_entry_shares"]);
                inputs.slave_entry_normals=vector<double>(data["slave_entry_normals"]);
                inputs.slave_entry_oriented=vector<unsigned char>(data["slave_entry_oriented"]);
                inputs.slave_entry_faces=vector<ck::Node>(data["slave_entry_faces"]);
                inputs.slave_entry_signs=vector<signed char>(data["slave_entry_signs"]);
                inputs.slave_loop_offsets=vector<ck::Node>(data["slave_loop_offsets"]);
                inputs.slave_loop_vertices=vector<ck::Node>(data["slave_loop_vertices"]);
                inputs.slave_support_nodes=vector<ck::Node>(data["slave_support_nodes"]);
                inputs.slave_support_hosts=vector<ck::Node>(data["slave_support_hosts"]);
                inputs.slave_support_reference=vector<double>(data["slave_support_reference"]);
                if(inputs.slave_entry_offsets.empty() || size_t(inputs.slave_entry_offsets.back())!=inputs.slave_entry_shares.size()
                   || inputs.slave_entry_normals.size()!=3*inputs.slave_entry_shares.size()
                   || inputs.slave_entry_oriented.size()!=inputs.slave_entry_shares.size()
                   || inputs.slave_entry_faces.size()!=inputs.slave_entry_shares.size()
                   || inputs.slave_entry_signs.size()!=inputs.slave_entry_shares.size()
                   || inputs.slave_support_hosts.size()!=inputs.slave_support_nodes.size()
                   || inputs.slave_support_reference.size()!=3*inputs.slave_support_nodes.size())
                    throw std::invalid_argument("invalid contact slave entry table");
                ck::validate_entry_csr(inputs.slave_entry_offsets.data(),inputs.slave_entry_offsets.size(),nullptr,
                                       inputs.slave_entry_shares.size());     // monotone, from 0
                ck::validate_entry_csr(inputs.slave_loop_offsets.data(),inputs.slave_loop_offsets.size(),nullptr,
                                      inputs.slave_loop_vertices.size());
                const auto nf=inputs.slave_loop_offsets.size()-1;
                for(size_t f=0;f<nf;++f) {
                    const auto count=inputs.slave_loop_offsets[f+1]-inputs.slave_loop_offsets[f];
                    if(count!=3 && count!=4) throw std::invalid_argument("invalid contact slave face loop");
                }
                for(size_t e=0;e<inputs.slave_entry_shares.size();++e) {
                    const auto face=inputs.slave_entry_faces[e];
                    const auto sign=inputs.slave_entry_signs[e];
                    if(inputs.slave_entry_oriented[e]>1 || (sign!=1 && sign!=-1)
                       || (inputs.slave_entry_oriented[e] ? (face<0 || size_t(face)>=nf) : face!=-1))
                        throw std::invalid_argument("oriented contact slave entry has no current face support");
                }
            }
        }
        if(changed.features) {
            inputs.has_features=false;
            inputs.feature_nodes.clear(); inputs.feature_hosts.clear(); inputs.feature_reference.clear();
            inputs.feature_loops.clear(); inputs.feature_owner_of.clear(); inputs.feature_faces.clear();
            inputs.feature_face_hosts.clear();
            if(data.contains("feature_nodes")) {
                inputs.has_features=true;
                inputs.feature_nodes=vector<ck::Node>(data["feature_nodes"]);
                inputs.feature_hosts=vector<ck::Node>(data["feature_hosts"]);
                inputs.feature_reference=vector<double>(data["feature_reference"]);
                for(auto row:data["feature_loops"]) inputs.feature_loops.push_back(vector<ck::Node>(row));
                if(data.contains("feature_owner_of")) inputs.feature_owner_of=vector<ck::Node>(data["feature_owner_of"]);
                if(data.contains("feature_faces")) inputs.feature_faces=vector<ck::Node>(data["feature_faces"]);
                if(data.contains("feature_face_hosts")) inputs.feature_face_hosts=vector<ck::Node>(data["feature_face_hosts"]);
            }
        }
        if(changed.volume)
            inputs.nodal_volume=data.contains("nodal_volume") ? import_distributed_volume(data["nodal_volume"]) : nullptr;
        if(changed.live) {   // (update) material_live
            inputs.material_live.clear();
            for(ck::Node flag:vector<ck::Node>(data["material_live"])) {
                if(flag!=0 && flag!=1) throw std::invalid_argument("invalid owned material presence flag");
                inputs.material_live.push_back(static_cast<unsigned char>(flag));
            }
        }
        if(changed.domain) {   // (update) the nodal domain
            auto domain=import_nodal_domain(data["nodal_domain"]);
            domain->prepare(local,inputs.mesh_nodes.size());
            inputs.nodal_domain=std::move(domain);
        }
    }
    // the view records of a rebuild or update request (request[2]): what the reconfigure branch imports,
    // in its order
    static void import_view(py::dict view,ck::Ids& nodes,ck::NativeSearchResult& support,
                            std::map<ck::Node,ck::ContactNodeRecord>& metadata) {
        for(auto face:view["faces"]) support.faces.push_back(import_contact_face(face));
        for(const auto& item:view["metadata"].cast<py::dict>()) {
            auto record=item.second.cast<py::tuple>();
            metadata.emplace(item.first.cast<ck::Node>(),ck::ContactNodeRecord{record[0].cast<ck::Node>(),record[1].cast<ck::V3>()});
        }
        nodes=vector<ck::Node>(view["nodes"]);
    }
    // Reconfigure from complete input records.
    static std::unique_ptr<ck::NativeDistributedContact> rebuild_from(const ck::NativeDistributedContact& native,py::tuple request) {
        auto [data,policy]=inputs_from(request[0].cast<py::dict>(),request[1].cast<py::dict>());
        ck::Ids nodes; ck::NativeSearchResult support; std::map<ck::Node,ck::ContactNodeRecord> metadata;
        import_view(request[2].cast<py::dict>(),nodes,support,metadata);
        return native.reconfigured(data,policy,nodes,support,metadata);
    }
    // the update request: (changed groups' arrays, policy, view records, group names)
    static std::unique_ptr<ck::NativeDistributedContact> update_from(const ck::NativeDistributedContact& native,py::tuple request) {
        const auto changed=update_groups(request[3]);
        auto next=std::make_shared<ck::DistributedContactInputs>(*native.current_inputs());
        import_update(request[0].cast<py::dict>(),changed,*next,native.local_index());
        const auto policy=policy_from(request[1].cast<py::dict>());
        ck::Ids nodes; ck::NativeSearchResult support; std::map<ck::Node,ck::ContactNodeRecord> metadata;
        import_view(request[2].cast<py::dict>(),nodes,support,metadata);
        return native.updated(next,policy,nodes,support,metadata,changed);
    }
    DistributedBoundary(int handle,py::dict data,py::dict config):comm(contact_communicator(handle)) {
        std::string error;
        std::shared_ptr<ck::DistributedContactInputs> inputs;
        ck::DistributedContactPolicy policy;
        ck::Node lend_bytes=0; int team=1; bool hypo=false;
        try {
            std::tie(inputs,policy)=inputs_from(data,config);
            if(config.contains("lend_bytes")) lend_bytes=config["lend_bytes"].cast<ck::Node>();
            if(config.contains("reply_threads")) team=config["reply_threads"].cast<int>();
            // the constitutive lending window's lines in the same node window; absent or 0 = none
            if(config.contains("constitutive_lending")) hypo=config["constitutive_lending"].cast<int>()!=0;
        } catch(const std::exception& e) { error=e.what(); }
        {
            py::gil_scoped_release release;
            // Local admission precedes the rank-uniform, conditional node
            // window setup: no worker may enter it while another refuses.
            comm->phase("native distributed contact configuration",[&] {
                if(!error.empty()) throw std::invalid_argument(error);
            });
            const auto descriptor=std::to_string(lend_bytes)+":"+std::to_string(team)+":"+std::to_string(hypo);
            const auto descriptors=comm->messages(descriptor);
            comm->phase("native distributed contact lending configuration",[&] {
                for(const auto& value:descriptors) if(value!=descriptor)
                    throw std::invalid_argument("contact core lending configuration differs across ranks");
            });
        }
        if(lend_bytes>0) {
            std::string lend_error;
            { py::gil_scoped_release release;   // MPI collectives and the team's warm-up region; no Python object
              comm->lending=contact_node_lending(handle,team,lend_error,hypo); }
            if(error.empty()) error=lend_error;
        }
        py::gil_scoped_release release;
        comm->phase("native distributed contact construction",[&] {
            if(!error.empty()) throw std::invalid_argument(error);
            native=std::make_unique<ck::NativeDistributedContact>(comm,inputs,policy);
        });
    }
    py::dict view_records() {
        // the committed view's node numbers, face records and node metadata, converted on request
        py::dict out; const auto& view=native->committed_view();
        out["view_generation"]=py::int_(view ? view->generation : 0);
        out["nodes"]=view ? copied_array(view->nodes) : copied_array(std::vector<ck::Node>{});
        py::list faces; if(view) for(const auto& f:view->faces) faces.append(export_contact_face(f));
        out["faces"]=faces;
        py::dict metadata; if(view) for(const auto& node:view->metadata)
            metadata[py::int_(node.first)]=py::make_tuple(node.second.host,node.second.reference);
        out["metadata"]=metadata;
        return out;
    }
    std::unique_ptr<DistributedBoundary> joint_removal_endpoint(py::handle coordinates) {
        comm->require_main_thread();
        std::string error; std::vector<double> values;
        try {
            if(busy) throw std::runtime_error("native distributed contact is already active");
            auto a=py::cast<Doubles>(coordinates);
            if(a.ndim()!=2 || a.shape(1)!=3) throw py::value_error("joint removal coordinates must be n-by-3");
            auto m=matrix(a); values.resize(m.rows*3);
            for(size_t i=0;i<m.rows;++i) for(size_t d=0;d<3;++d) values[3*i+d]=m(i,d);
        } catch(const std::exception& e) { error=e.what(); }
        std::unique_ptr<ck::NativeDistributedContact> next;
        {
            py::gil_scoped_release release;
            comm->phase("joint removal endpoint staging",[&] {
                if(!error.empty()) throw std::invalid_argument(error);
                next=native->fork(); next->joint_removal_endpoint(std::move(values));
            });
        }
        return std::make_unique<DistributedBoundary>(comm,std::move(next));
    }
    py::dict evaluate(py::handle state,py::dict config,py::handle displacement,py::handle velocity,py::handle mass,
                      py::handle cell_activity) {
        comm->require_main_thread();
        if(busy) throw std::runtime_error("native distributed contact is already active");
        struct Lease { bool& busy; explicit Lease(bool& b):busy(b) { b=true; } ~Lease() { busy=false; } } lease(busy);
        std::unique_ptr<HistoryTransaction> staged;
        std::unique_ptr<ck::NativeDistributedContact> rebound;
        ck::ContactParameters parameters;
        Doubles u,v,m,a; ck::MatrixView uv,vv,mv; const double* activity=nullptr; size_t activity_count=0;
        std::string error;
        try {

            if(config.contains("boundary_error") && !config["boundary_error"].cast<std::string>().empty())
                throw py::value_error(config["boundary_error"].cast<std::string>());
            { const auto _t0=std::chrono::steady_clock::now(); staged=begin_history_transaction(state);
              staging_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_t0).count(); }
            parameters=import_parameters(config);
            u=py::cast<Doubles>(displacement); v=py::cast<Doubles>(velocity); m=py::cast<Doubles>(mass);
            uv=matrix(u); vv=matrix(v); mv=matrix(m);
            if(config.contains("exposed_faces")) {
                auto saved=py::cast<Doubles>(config["exposed_displacement"]);
                const auto check=matrix(saved);
                if(check.rows!=uv.rows || check.columns!=uv.columns)
                    throw py::value_error("exposed boundary displacement snapshot has a different layout");
                for(size_t i=0;i<uv.rows;++i) for(size_t j=0;j<uv.columns;++j) {
                    const double a=uv(i,j),b=check(i,j);
                    if(std::memcmp(&a,&b,sizeof(double))) throw py::value_error("exposed boundary has a stale master endpoint");
                }
            }
            if(!cell_activity.is_none()) {
                a=py::cast<Doubles>(cell_activity);
                if(a.ndim()!=1 || (a.size() && a.strides(0)!=ptrdiff_t(sizeof(double))))
                    throw py::value_error("native contact cell activity must be a contiguous vector");
                align_readonly(a);
                activity=a.data(); activity_count=size_t(a.size());
            }
            if(config.contains("exposed_faces")) {
                const auto saved=config["exposed_activity"];
                if(cell_activity.is_none()!=saved.is_none())
                    throw py::value_error("exposed boundary material snapshot differs");
                if(!saved.is_none()) {
                    auto prior=py::cast<Doubles>(saved);
                    if(prior.ndim()!=1 || size_t(prior.size())!=activity_count)
                        throw py::value_error("exposed boundary material snapshot has a different layout");
                    for(size_t i=0;i<activity_count;++i) {
                        double b;std::memcpy(&b,reinterpret_cast<const char*>(prior.data())+ptrdiff_t(i)*prior.strides(0),sizeof(double));
                        if(std::memcmp(&b,activity+i,sizeof(double))) throw py::value_error("exposed boundary has a stale material endpoint");
                    }
                }
            }
            if(!std::isfinite(parameters.dt) || parameters.dt<=0 || !std::isfinite(parameters.time) ||
               parameters.threads<1 || parameters.reduction_block<1)
                throw py::value_error("invalid native distributed contact execution parameters");
            if(config.contains("reconfigure")) {
                const auto _r0=std::chrono::steady_clock::now();   // the full rebuild path
                rebound=rebuild_from(*native,config["reconfigure"].cast<py::tuple>());
                controller_rebuild_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_r0).count();
                ++controller_rebuilds;
            }
            if(config.contains("update")) {
                const auto _u0=std::chrono::steady_clock::now();   // the in-place update path
                rebound=update_from(*native,config["update"].cast<py::tuple>());
                controller_update_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-_u0).count();
                ++controller_updates;

            }

        } catch(const std::exception& e) { error=e.what(); }
        ck::NativeDistributedResult result;
        {
            py::gil_scoped_release release;
            comm->phase("native distributed contact input boundary",[&] {
                if(!error.empty()) throw std::invalid_argument(error);
            });
            result=(rebound ? rebound : native)->evaluate(staged->history,parameters,uv,vv,mv,activity,activity_count);
        }
        if(result.needs_exposed_boundary) {
            py::list requests;
            for(const auto& row:result.exposed_requests) requests.append(py::make_tuple(row.first,row.second));
            py::dict out;out["exposed_requests"]=requests;return out;
        }
        py::dict out;
        comm->phase("native distributed contact output boundary",[&] {
        auto _t0=std::chrono::steady_clock::now();
        const auto _lap=[&](double& into) { const auto _t1=std::chrono::steady_clock::now(); into+=std::chrono::duration<double>(_t1-_t0).count(); _t0=_t1; };

        staged->prepare(); _lap(boundary_prepare_seconds);
        out=export_outputs(result,parameters,config,&_lap);

        });
        if(rebound) native=std::move(rebound);
        native->commit(result); staged->publish(); return out;
    }
    // Export one completed evaluation and its measured boundary phases.
    template<class Lap> py::dict export_outputs(ck::NativeDistributedResult& result,const ck::ContactParameters& parameters,
                                                py::dict config,const Lap* lap) {
        py::dict out;
        const auto _lap=[&](double& into) { if(lap) (*lap)(into); };
        result.completed_coordinates=std::make_shared<const std::vector<double>>(std::move(result.next_coordinates));
        const bool published=config.contains("published") && config["published"].cast<bool>();
        out=export_result(result.local.law,parameters,published ? ResultLayout::flat_distributed : ResultLayout::flat_local);
        out["forward_counts"]=result.local.searched ? py::cast(result.local.forward_counts) : py::none();
        out["owner_evidence"]=py::make_tuple(result.owner.eroded,result.owner.gross_flip,result.owner.validity);
        const auto rows=result.owner_rows.size();
        out["owner_rows"]=published ? completed_array(result.owner_rows) : copied_array(result.owner_rows);
        auto values=published ? completed_array(result.owner_values) : copied_array(result.owner_values);
        values=values.reshape({py::ssize_t(rows),py::ssize_t(result.width)});
        out["owner_values"]=values;
        // The view's tables travel once per built view: a caller naming the generation it
        // already holds receives only the generation back.
        // A caller naming its known generation fetches records on request
        // through view_records(); other callers receive the tables here.
        const bool lazy_view=config.contains("known_view_generation");
        out["view_generation"]=py::int_(result.view->generation);
        _lap(boundary_export_seconds);
        if(!lazy_view) {
            out["nodes"]=copied_array(result.view->nodes);
            py::list faces;
            for(const auto& f:result.view->faces) faces.append(export_contact_face(f));
            out["faces"]=faces;
            py::dict metadata;
            for(const auto& node:result.view->metadata)
                metadata[py::int_(node.first)]=py::make_tuple(node.second.host,node.second.reference);
            out["metadata"]=metadata;
        }
        _lap(boundary_view_seconds);
        out["mesh_coordinates"]=readonly_coordinates(result.completed_coordinates);
        out["diagnostics"]=result.evidence.values;
        out["validity"]=result.evidence.validity; out["rejections"]=result.evidence.rejections;
        out["force_absolute"]=result.evidence.force_absolute; out["bullet_force_z"]=result.evidence.bullet_force_z;
        out["active_peak"]=result.evidence.active_peak;
        out["damping_statistics"]=py::make_tuple(result.accounting.min_work,result.accounting.injection_events,result.accounting.injection_energy);
        out["reverse_filter"]=result.local.reverse_filter;
        py::array_t<double> damping_forces({py::ssize_t(result.accounting.damping->forces.size()),py::ssize_t(3)});
        for(size_t i=0;i<result.accounting.damping->forces.size();++i)
            std::copy_n(result.accounting.damping->forces[i].data(),3,damping_forces.mutable_data()+3*i);
        out["owner_damping"]=py::make_tuple(copied_array(result.accounting.damping->nodes),damping_forces);
        out["warnings"]=result.local.warnings; out["recall_warned"]=result.local.recall_warned;
        return out;
    }
    // Optional debug snapshot of the bound reverse cache: owner generation,
    // cached generations/records per peer and working owner faces. This reads
    // controller state without evaluating another contact force.
    py::dict reverse_cache_debug() const {
        if(busy) throw std::runtime_error("native distributed contact is already active");
        py::dict out,peers;
        const auto& cache=native->reverse_cache_state();
        out["owner_generation"]=py::int_(cache.owner_generation);
        for(const auto& [peer,topology]:cache.retained) {
            py::list faces;
            if(topology) for(const auto& item:topology->faces) faces.append(export_contact_face(item.second));
            peers[py::int_(peer)]=py::make_tuple(py::int_(topology ? topology->generation : 0),faces);
        }
        out["peers"]=peers;
        py::list owner; for(const auto& face:native->owner_face_records()) owner.append(export_contact_face(face));
        out["owner_faces"]=owner;
        return out;
    }
    py::dict metrics(bool details=true) const {
        if(busy) throw std::runtime_error("native distributed contact is already active");
        py::dict out,mpi;
        const auto& s=native->transport;
#define FIELD(name) out[#name]=s.name
        FIELD(received_bytes); FIELD(routing_bytes); FIELD(field_bytes); FIELD(plan_builds); FIELD(plan_reuses); FIELD(buffer_allocations);
        FIELD(peer_messages); FIELD(search_windows); FIELD(search_count_exchanges); FIELD(search_payloads_sent); FIELD(search_payloads_received);
        FIELD(search_bytes_sent); FIELD(search_bytes_received);
        FIELD(search_buffer_bytes_peak); FIELD(search_peers_peak); FIELD(query_points_peak);
        FIELD(fallback_queries); FIELD(reply_seconds); FIELD(reply_consume_seconds);
        FIELD(reply_regions); FIELD(reply_team_peak); FIELD(reply_team_short);
        FIELD(reply_fp_mismatch); FIELD(lend_windows);
#undef FIELD
        const auto& c=native->counters;
#define FIELD(name) out[#name]=c.name
        FIELD(calls); FIELD(tracked_calls); FIELD(fallback_calls); FIELD(history_refreshes); FIELD(history_geometry_bytes);
        FIELD(compact_builds); FIELD(compact_reuses);
        FIELD(ghost_faces_peak); FIELD(ghost_vertices_peak); FIELD(active_peak); FIELD(local_active);
        FIELD(compact_field_prepares);
        FIELD(search_seconds); FIELD(exchange_seconds); FIELD(law_seconds); FIELD(assembly_seconds);
        FIELD(tracked_compute_seconds); FIELD(law_compute_seconds);
        FIELD(precompute_seconds); FIELD(compact_seconds); FIELD(fields_seconds); FIELD(retain_seconds);
        FIELD(features_seconds); FIELD(history_prepare_seconds); FIELD(slave_prepare_seconds);
        FIELD(law_candidates);
#undef FIELD
        if(details) { // the operator's stage clocks on the distributed path: preparation, owner (unused here),
          // candidate selection + features, the law engine, the endpoint
          py::list clocks; for(int i=0;i<5;++i) clocks.append(native->operator_clocks()[i]); out["law_stage_seconds"]=clocks; }
        const auto& cc=native->certificates();
        out["geometry_bound_reuse_count"]=cc.reused; out["geometry_bound_recalculation_count"]=cc.recertified; out["geometry_bound_reset_count"]=cc.resets;
        const auto& m=comm->calls;
        out["mpi_seconds"]=m.seconds;   // this rank's wall seconds inside MPI calls
        out["staging_seconds"]=staging_seconds; out["boundary_prepare_seconds"]=boundary_prepare_seconds;
        out["boundary_export_seconds"]=boundary_export_seconds; out["boundary_view_seconds"]=boundary_view_seconds;
        // reporting only: the controller replacements by path and their native wall clocks
        out["controller_updates"]=controller_updates; out["controller_update_seconds"]=controller_update_seconds;
        out["controller_rebuilds"]=controller_rebuilds; out["controller_rebuild_seconds"]=controller_rebuild_seconds;
        out["phase_work_seconds"]=m.phase_work_seconds;   // this rank's own work inside phase lambdas
        if(details) { py::dict by_label; for(const auto& kv:m.phase_work_by_label) by_label[py::str(kv.first)]=kv.second; out["phase_work_by_label"]=by_label; }
        mpi["Allreduce"]=m.allreduce; mpi["Alltoall"]=m.alltoall; mpi["Alltoallv"]=m.alltoallv;
        mpi["Allgather"]=m.allgather; mpi["Allgatherv"]=m.allgatherv;
        mpi["Isend"]=m.isend; mpi["Irecv"]=m.irecv; mpi["Waitall"]=m.waitall;
        if(comm->lending) {
            // one Ialltoall per agreed lending window instead of one Alltoall (W_lend = lend_windows);
            // MPI_Test calls and futex waits are in the non-compared 'lending' counters
            mpi["Ialltoall"]=m.ialltoall;
            if(details) out["lending"]=contact_lending_record();
        }
        out["mpi"]=mpi; return out;
    }
};
} // namespace
void bind_distributed_contact(py::module_& module) {
    py::class_<DistributedBoundary>(module,"NativeDistributedContact")
        .def(py::init<int,py::dict,py::dict>())
        .def("evaluate",&DistributedBoundary::evaluate,py::arg("state"),py::arg("config"),py::arg("displacement"),
             py::arg("velocity"),py::arg("mass"),py::arg("cell_activity")=py::none())
        .def("view_records",&DistributedBoundary::view_records)
        .def("joint_removal_endpoint",&DistributedBoundary::joint_removal_endpoint)
        // Debug cache snapshot; never called on the production path.
        .def("reverse_cache_debug",&DistributedBoundary::reverse_cache_debug)
        .def_property_readonly("metrics",[](const DistributedBoundary& source) { return source.metrics(); })
        // Per-evaluation publication needs additive deltas, scalar peaks and
        // local activity. Detailed containers are converted only on request.
        .def_property_readonly("metric_counters",[](const DistributedBoundary& source) { return source.metrics(false); })
        .def("fork",[](const DistributedBoundary& source) {
            if(source.busy) throw std::runtime_error("native distributed contact is already active");
            return std::make_unique<DistributedBoundary>(source.comm,source.native->fork());
        });
}
} // namespace contact_bridge
