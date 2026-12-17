#include "selection_bindings.h"
#include "array_bindings.h"
#include "features.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace py=pybind11;
namespace contact_bridge {
using Floats=py::array_t<double,py::array::c_style | py::array::forcecast>;
using Indices=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>;
using Flags=py::array_t<bool,py::array::c_style | py::array::forcecast>;

py::tuple selection_record(const ck::ContactCandidate& c) {
    if(c.face<0) return py::make_tuple(-1,ck::INF,py::none(),py::none(),py::none(),0.,0.,py::none(),c.reset);
    std::vector<ck::Node> vertices(c.vertices.begin(),c.vertices.end());
    auto normal=copied_array(std::vector<double>(c.normal.begin(),c.normal.end()));
    return py::make_tuple(c.face,c.d2,vertices,copied_array(c.weights),normal,c.gap,c.dip,
        c.xieta ? py::object(py::cast(*c.xieta)) : py::none(),c.reset);
}
py::dict selection_unpack(const ck::ForwardSelection& selection) {
    py::dict out;
    for(const auto& c:selection.candidates) out[py::int_(c.node)]=selection_record(c);
    return out;
}
void selection_stats(py::dict target,const ck::CpStats& s) {
    ck::visit_cp_counters([&](const char* name,auto member) {
        target[name]=py::cast(target[name].cast<std::int64_t>()+s.*member);
    });
    target["cert_boxes_max"]=std::max(target["cert_boxes_max"].cast<std::int64_t>(),s.cert_boxes_max);
    target["gain_max"]=std::max(target["gain_max"].cast<double>(),s.gain_max);
}

namespace {
void integer_field(py::handle field,const char* key) {
    auto source=py::array::ensure(field);
    if(!source || (source.dtype().kind()!='i' && source.dtype().kind()!='u'))
        throw py::value_error(std::string("forward selection indices must be integers: ")+key);
    if(source.dtype().kind()=='u') {
        auto values=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(source);
        if(!values) throw py::value_error("invalid unsigned forward selection indices");
        for(py::ssize_t i=0;i<values.size();++i) {
            uint64_t value; std::memcpy(&value,reinterpret_cast<const char*>(values.data())+size_t(i)*sizeof(value),sizeof(value));
            if(value>uint64_t(std::numeric_limits<ck::Node>::max()))
                throw py::value_error("forward selection index exceeds signed int64");
        }
    }
}
void check_csr(const Indices& off,const Indices& flat,size_t rows,size_t limit) {
    if(off.ndim()!=1 || flat.ndim()!=1 || size_t(off.size())!=rows+1 || off.data()[0]!=0 ||
       off.data()[rows]!=flat.size()) throw py::value_error("invalid forward selection CSR");
    for(size_t i=0;i<rows;++i) if(off.data()[i]<0 || off.data()[i]>off.data()[i+1])
        throw py::value_error("unordered forward selection CSR offsets");
    for(py::ssize_t i=0;i<flat.size();++i) if(flat.data()[i]<0 || size_t(flat.data()[i])>=limit)
        throw py::value_error("forward selection CSR index out of range");
}
}
// Private snapshots: retaining a caller array does not make it immutable.
// No property exposes these copies; evaluations only borrow their const data.
template<class Array> Array frozen_table(py::handle source) {
    Array out=source.cast<Array>().attr("copy")().template cast<Array>();
    out.attr("setflags")(false);
    return out;
}
// Numbering-scoped search/owner tables, validated once at construction.
struct ForwardTopology {
    Indices face_offsets,vertices,ring_offsets,ring_faces,slaves;
    Indices owner_offsets,owner_vertices,face_elements,first_face;
    Floats reference;
    Indices neighbor_offsets,neighbor_indices;
    size_t nv=0,nf=0;
    bool has_owner=false,has_neighbors=false;
    const uint64_t identity=ck::next_certificate_identity();
    mutable ck::CertificateCache certificates;   // one evaluation at a time per topology, as the store's lease
    ForwardTopology(size_t vertex_count,py::object faces,py::object face_vertices,py::object rings,py::object ring_entries,
                    py::object slave_nodes,py::object owner,py::object neighbors) {
        integer_field(faces,"face_offsets"); integer_field(face_vertices,"vertices");
        integer_field(rings,"ring_offsets"); integer_field(ring_entries,"ring_faces"); integer_field(slave_nodes,"slaves");
        face_offsets=frozen_table<Indices>(faces); vertices=frozen_table<Indices>(face_vertices);
        ring_offsets=frozen_table<Indices>(rings); ring_faces=frozen_table<Indices>(ring_entries); slaves=frozen_table<Indices>(slave_nodes);
        if(face_offsets.ndim()!=1 || !face_offsets.size() || slaves.ndim()!=1)
            throw py::value_error("invalid forward selection face offsets");
        nv=vertex_count; nf=size_t(face_offsets.size()-1);
        check_csr(face_offsets,vertices,nf,nv); check_csr(ring_offsets,ring_faces,nf,nf);
        for(py::ssize_t i=0;i<slaves.size();++i) if(slaves.data()[i]<0 || size_t(slaves.data()[i])>=nv)
            throw py::value_error("forward slave out of range");
        if(!neighbors.is_none()) {
            auto tables=neighbors.cast<py::tuple>();
            if(tables.size()!=2) throw py::value_error("forward neighbor tables are offsets and indices");
            integer_field(tables[0],"neighbor_offsets"); integer_field(tables[1],"neighbor_indices");
            neighbor_offsets=frozen_table<Indices>(tables[0]); neighbor_indices=frozen_table<Indices>(tables[1]);
            check_csr(neighbor_offsets,neighbor_indices,nf,nf);
            has_neighbors=true;
        }
        if(owner.is_none()) return;
        auto tables=owner.cast<py::tuple>();
        if(tables.size()!=5) throw py::value_error("forward owner tables are offsets, vertices, face elements, first faces and references");
        for(size_t i=0;i<4;++i) integer_field(tables[i],"owner");
        owner_offsets=frozen_table<Indices>(tables[0]); owner_vertices=frozen_table<Indices>(tables[1]);
        face_elements=frozen_table<Indices>(tables[2]); first_face=frozen_table<Indices>(tables[3]); reference=frozen_table<Floats>(tables[4]);
        if(face_elements.ndim()!=1 || size_t(face_elements.size())!=nf || first_face.ndim()!=1 || reference.ndim()!=1
           || reference.size()!=first_face.size())
            throw py::value_error("invalid operator owner geometry/certificate fields");
        check_csr(owner_offsets,owner_vertices,nf,nv);
        ck::ForwardOwnerInput in{}; in.face_offsets=face_offsets.data(); in.face_vertices=vertices.data();
        in.owner_offsets=owner_offsets.data(); in.owner_vertices=owner_vertices.data(); in.vertices=nv; in.faces=nf;
        in.face_entries=size_t(vertices.size()); in.owner_entries=size_t(owner_vertices.size());
        ck::ForwardCertificateInput cert{face_elements.data(),first_face.data(),reference.data(),size_t(first_face.size()),0.};
        ck::validate_owner_connectivity(in);
        ck::validate_certificate_tables(in,cert);
        has_owner=true;
    }
};
struct ForwardArrays {
    std::vector<py::array> owners;
    std::shared_ptr<const ForwardTopology> topology;
    ck::ForwardSearchInput input;
    ck::FeatureEvidence features{};
    std::optional<ck::ForwardOwnerInput> owner=std::nullopt;
    std::optional<ck::ForwardCertificateInput> certificate=std::nullopt;
};
const ck::ForwardSearchInput& forward_input(const ForwardArrays& arrays) { return arrays.input; }
ck::CertificateCache* topology_certificates(py::handle topology,
        const ck::ForwardOwnerInput& in,ck::ForwardCertificateInput& cert) {
    cert.identity=0;
    if(topology.is_none() || !py::isinstance<ForwardTopology>(topology)) return nullptr;
    const auto& t=topology.cast<const ForwardTopology&>();
    if(!t.has_owner) return nullptr;
    if(in.vertices!=t.nv || in.faces!=t.nf || in.face_entries!=size_t(t.vertices.size()) ||
       in.owner_entries!=size_t(t.owner_vertices.size()) || cert.elements!=size_t(t.first_face.size()) ||
       !std::equal(in.face_offsets,in.face_offsets+in.faces+1,t.face_offsets.data()) ||
       !std::equal(in.face_vertices,in.face_vertices+in.face_entries,t.vertices.data()) ||
       !std::equal(in.owner_offsets,in.owner_offsets+in.faces+1,t.owner_offsets.data()) ||
       !std::equal(in.owner_vertices,in.owner_vertices+in.owner_entries,t.owner_vertices.data()) ||
       !std::equal(cert.face_elements,cert.face_elements+in.faces,t.face_elements.data()) ||
       !std::equal(cert.first_face,cert.first_face+cert.elements,t.first_face.data()) ||
       !std::equal(cert.reference,cert.reference+cert.elements,t.reference.data()))
        throw py::value_error("owner certificate tables disagree with immutable topology");
    cert.identity=t.identity; return &t.certificates;
}
bool topology_neighbors(py::handle topology,const ck::Node*& offsets,const ck::Node*& indices,size_t& faces) {
    if(topology.is_none() || !py::isinstance<ForwardTopology>(topology)) return false;
    const auto& t=topology.cast<const ForwardTopology&>();
    if(!t.has_neighbors) return false;
    offsets=t.neighbor_offsets.data(); indices=t.neighbor_indices.data(); faces=t.nf; return true;
}
std::optional<ck::ForwardOwnerInput> forward_owner_input(const ForwardArrays& arrays) { return arrays.owner; }
std::optional<ck::ForwardCertificateInput> forward_certificate_input(const ForwardArrays& arrays) { return arrays.certificate; }

std::shared_ptr<ForwardArrays> import_forward_arrays(py::dict arrays,py::dict parameters,const ck::ContactHistory* history) {
    std::shared_ptr<const ForwardTopology> topology;
    if(arrays.contains("topology") && !arrays["topology"].is_none())
        topology=arrays["topology"].cast<std::shared_ptr<const ForwardTopology>>();
    for(const char* key:{"pool_offsets","pool_faces"}) integer_field(arrays[key],key);
    if(!history) integer_field(arrays["tracker"],"tracker");
    if(!topology) for(const char* key:{"face_offsets","vertices","ring_offsets","ring_faces","slaves"}) integer_field(arrays[key],key);
    const bool owner=arrays.contains("owner");
    auto coords=arrays["coordinates"].cast<Floats>();
    auto centers=owner ? Floats(0) : arrays["centers"].cast<Floats>();
    auto normals=owner ? Floats(0) : arrays["normals"].cast<Floats>();
    auto edges=owner ? Floats(0) : arrays["edges"].cast<Floats>();
    auto activity=arrays["activity"].cast<Floats>();
    auto xi=history ? Floats(std::vector<py::ssize_t>{0,2}) : arrays["xieta"].cast<Floats>();
    auto offsets=topology ? topology->face_offsets : arrays["face_offsets"].cast<Indices>();
    auto vertices=topology ? topology->vertices : arrays["vertices"].cast<Indices>();
    auto rings=topology ? topology->ring_offsets : arrays["ring_offsets"].cast<Indices>();
    auto ring_faces=topology ? topology->ring_faces : arrays["ring_faces"].cast<Indices>();
    auto slaves=topology ? topology->slaves : arrays["slaves"].cast<Indices>();
    auto tracker=history ? Indices(0) : arrays["tracker"].cast<Indices>();
    auto pool=arrays["pool_offsets"].cast<Indices>(),pool_faces=arrays["pool_faces"].cast<Indices>();
    auto eroded=owner ? Flags(0) : arrays["eroded"].cast<Flags>();
    if(coords.ndim()!=2 || coords.shape(1)!=3 || (!owner && (centers.ndim()!=2 || centers.shape(1)!=3 ||
       normals.ndim()!=2 || normals.shape(0)!=centers.shape(0) || normals.shape(1)!=3 ||
       edges.ndim()!=1 || edges.size()!=centers.shape(0) || eroded.ndim()!=1 || eroded.size()!=edges.size())) ||
       xi.ndim()!=2 || xi.shape(1)!=2 || activity.ndim()!=1 || tracker.ndim()!=1 || slaves.ndim()!=1)
        throw py::value_error("invalid forward selection field layout");
    align_borrowed(coords); align_borrowed(activity);
    if(!owner) { align_borrowed(centers); align_borrowed(normals); align_borrowed(edges); }
    if(!history) { align_borrowed(xi); align_borrowed(tracker); }
    if(!topology) {
        align_borrowed(offsets); align_borrowed(vertices); align_borrowed(rings);
        align_borrowed(ring_faces); align_borrowed(slaves);
    }
    align_borrowed(pool); align_borrowed(pool_faces);
    const auto csr=check_csr;
    if(offsets.ndim()!=1 || !offsets.size()) throw py::value_error("invalid forward selection face offsets");
    size_t nv=coords.shape(0),nf=owner ? offsets.size()-1 : edges.size();
    if(topology) {
        if(topology->nv!=nv || topology->nf!=nf) throw py::value_error("forward topology numbering disagrees with the current fields");
    } else { csr(offsets,vertices,nf,nv); csr(rings,ring_faces,nf,nf); }
    if(pool.size()) csr(pool,pool_faces,nv,nf);
    else if(pool_faces.size()) throw py::value_error("forward selection pool lacks offsets");
    if(!topology) for(py::ssize_t i=0;i<slaves.size();++i) if(slaves.data()[i]<0 || size_t(slaves.data()[i])>=nv)
        throw py::value_error("forward slave out of range");
    ck::ForwardSearchInput in{coords.data(),centers.data(),normals.data(),edges.data(),
        activity.size() ? activity.data() : nullptr,xi.data(),offsets.data(),vertices.data(),rings.data(),
        ring_faces.data(),slaves.data(),tracker.data(),pool.data(),pool_faces.data(),eroded.data(),
        nv,nf,size_t(slaves.size()),size_t(activity.size()),size_t(tracker.size()),size_t(xi.shape(0)),
        parameters["old_zmin"].cast<double>(),parameters["active_min"].cast<double>(),
        parameters["hysteresis"].cast<double>(),
        parameters["dip_factor"].cast<double>(),bool(pool.size())};
    // Preserve the boundary spelling, but never condition the horizon on
    // the presence of feature tables. Raw geometry-only callers may omit it.
    in.feature_h=parameters.contains("feature_h") ? parameters["feature_h"].cast<double>() : 0.;
    in.witness=parameters.contains("witness") && parameters["witness"].cast<bool>();     // the forward witness
    if(parameters.contains("capture")) {        // (capture) the captured nodes, sorted for the emission's lookup
        in.capture=parameters["capture"].cast<std::vector<std::int64_t>>();
        std::sort(in.capture.begin(),in.capture.end());
    }
    if(!std::isfinite(in.feature_h) || in.feature_h<0.) throw py::value_error("invalid contact search radius");
    if(history) {
        in.tracker=history->tracker.data();
        in.xieta=history->xieta.empty() ? nullptr : history->xieta.front().data();
        in.nt=history->tracker.size(); in.nxi=history->xieta.size();
    }
    // the query decision's inputs, REQUIRED (a forgotten envelope must not silently disable): the envelope
    // (lo, hi) and the history mask (uint8 per node); the reverse owner's request passes an explicit unbounded box
    const auto envelope=parameters["envelope"].cast<std::vector<double>>();
    if(envelope.size()!=6) throw py::value_error("forward envelope: (lo, hi) of 6 values");
    std::copy(envelope.begin(),envelope.end(),in.envelope.begin());
    auto mask=arrays["history_mask"].cast<py::array_t<unsigned char,py::array::c_style | py::array::forcecast>>();
    if(mask.ndim()!=1) throw py::value_error("forward history mask: one flag per node");
    in.history=mask.size() ? mask.data() : nullptr; in.nh=size_t(mask.size());
    auto result=std::make_shared<ForwardArrays>(ForwardArrays{
        {coords,centers,normals,edges,activity,xi,offsets,vertices,rings,ring_faces,slaves,tracker,pool,pool_faces,eroded,mask},
        topology,in});
    if(arrays.contains("feature_fields")) {
        auto values=arrays["feature_fields"].cast<Floats>();
        auto& features=result->features;
        features.loops=arrays["feature_loops"].cast<std::vector<ck::FeatureLoop>>();
        features.stars=arrays["feature_stars"].cast<std::vector<std::vector<ck::FeatureLoop>>>();
        if(values.ndim()!=3 || size_t(values.shape(0))!=features.loops.size() || values.shape(1)!=4 || values.shape(2)!=16)
            throw py::value_error("invalid forward feature layout");
        features.fields.resize(features.loops.size());
        for(size_t f=0;f<features.fields.size();++f) for(size_t j=0;j<4;++j)
            std::memcpy(features.fields[f][j].data(),reinterpret_cast<const char*>(values.data())+(64*f+16*j)*sizeof(double),16*sizeof(double));
        features.coordinates=coords.data(); features.nv=nv;
        result->input.features=&features;
    }
    if(owner) {
        auto source=arrays["owner"].cast<py::dict>();
        // The owner tables' own validated topology (the search topology may be search-only).
        std::shared_ptr<const ForwardTopology> owner_topology=topology;
        if(source.contains("topology") && !source["topology"].is_none() && py::isinstance<ForwardTopology>(source["topology"]))
            owner_topology=source["topology"].cast<std::shared_ptr<const ForwardTopology>>();
        const bool tables=owner_topology && owner_topology->has_owner;
        if(tables && (owner_topology->nv!=nv || owner_topology->nf!=nf)) throw py::value_error("owner topology numbering disagrees");
        if(!tables) for(const char* key:{"offsets","vertices","face_elements","first_face"}) integer_field(source[key],key);
        auto oo=tables ? owner_topology->owner_offsets : source["offsets"].cast<Indices>();
        auto ov=tables ? owner_topology->owner_vertices : source["vertices"].cast<Indices>();
        auto fe=tables ? owner_topology->face_elements : source["face_elements"].cast<Indices>();
        auto first=tables ? owner_topology->first_face : source["first_face"].cast<Indices>();
        auto ref=tables ? owner_topology->reference : source["reference"].cast<Floats>();
        auto bounds=source["bounds"].cast<Floats>();
        const bool has_faces=!source["face_activity"].is_none();
        auto fa=has_faces ? source["face_activity"].cast<Floats>() : Floats(0);
        if(bounds.ndim()!=2 || bounds.shape(0)!=2 || bounds.shape(1)!=3 ||
           fe.ndim()!=1 || size_t(fe.size())!=nf || first.ndim()!=1 || ref.ndim()!=1 || ref.size()!=first.size() ||
           fa.ndim()!=1 || (has_faces && size_t(fa.size())!=nf))
            throw py::value_error("invalid operator owner geometry/certificate fields");
        if(!tables) {
            align_borrowed(oo); align_borrowed(ov); align_borrowed(fe); align_borrowed(first); align_borrowed(ref);
            csr(oo,ov,nf,nv);
        }
        align_borrowed(bounds); if(has_faces) align_borrowed(fa);
        result->owners.insert(result->owners.end(),{oo,ov,fe,first,ref,bounds,fa});
        result->owner=ck::ForwardOwnerInput{coords.data(),activity.data(),fa.data(),bounds.data(),
            offsets.data(),vertices.data(),oo.data(),ov.data(),nv,nf,size_t(vertices.size()),size_t(ov.size()),
            size_t(activity.size()),source["has_activity"].cast<bool>(),has_faces,in.active_min,in.dip_factor,source["h"].cast<double>(),tables};
        result->certificate=ck::ForwardCertificateInput{fe.data(),first.data(),ref.data(),size_t(first.size()),
            source["quad_epsilon"].cast<double>(),tables ? owner_topology->identity : uint64_t(0)};
    }
    return result;
}

ck::ForwardSelection select_forward(py::dict arrays,py::dict parameters,py::object previous,py::dict stats,int threads) {
    auto history=arrays.contains("history") ? borrow_history(arrays["history"]) : nullptr;
    auto inputs=import_forward_arrays(arrays,parameters,history.get());
    const auto& in=inputs->input;
    if(inputs->owner) throw py::value_error("owner geometry requires the complete contact operator entry");
    const ck::ForwardSelection* old=previous.is_none() ? nullptr : &previous.cast<const ck::ForwardSelection&>();
    ck::CpStats delta; ck::ForwardSelection out;
    try {
        py::gil_scoped_release release;
        out=old ? ck::forward_fallback(in,*old,delta,threads) : ck::forward_tracked(in,delta,threads);
    } catch(...) { selection_stats(stats,delta); throw; }
    selection_stats(stats,delta);
    return out;
}

void bind_selection(py::module_& m) {
    py::class_<ck::FeatureTopology,std::shared_ptr<ck::FeatureTopology>>(m,"FeatureTopology")
        .def(py::init([](py::sequence rows,bool require_closed,py::object owners) {
            std::vector<ck::FeatureLoop> faces;
            const auto numpy_bool=py::module_::import("numpy").attr("bool_");
            for(auto row:rows) {
                for(auto value:py::reinterpret_borrow<py::sequence>(row))
                    if(PyBool_Check(value.ptr()) || py::isinstance(value,numpy_bool))
                        throw py::value_error("feature vertices must not be Boolean");
                integer_field(row,"feature vertices");
                auto a=Indices::ensure(row);
                if(!a || a.ndim()!=1) throw py::value_error("feature loops must be one dimensional");
                faces.push_back(input_copy<ck::Node>(a));
            }
            std::vector<ck::FeatureId> owner_of;
            if(!owners.is_none()) {
                for(auto value:py::reinterpret_borrow<py::sequence>(owners))
                    if(PyBool_Check(value.ptr()) || py::isinstance(value,numpy_bool))
                        throw py::value_error("feature owners must not be Boolean");
                integer_field(owners,"feature owners");
                auto o=Indices::ensure(owners);
                if(!o || o.ndim()!=1 || size_t(o.size())!=faces.size())
                    throw py::value_error("feature owners require one integer per face");
                owner_of=input_copy<ck::FeatureId>(o);
            }
            return ck::FeatureTopology(std::move(faces),require_closed,std::move(owner_of));
        }),py::arg("rows"),py::arg("require_closed")=false,py::arg("owners")=py::none())
        .def("stars", [](const ck::FeatureTopology& topology,py::sequence indices) {
            if(indices.size()==0) return ck::feature_stars(topology,{});
            const auto numpy_bool=py::module_::import("numpy").attr("bool_");
            for(auto value:indices) if(PyBool_Check(value.ptr()) || py::isinstance(value,numpy_bool))
                throw py::value_error("feature indices must not be Boolean");
            integer_field(indices,"feature faces");
            auto a=Indices::ensure(indices);
            if(!a || a.ndim()!=1) throw py::value_error("feature face indices must be one dimensional");
            return ck::feature_stars(topology,input_copy<ck::FeatureId>(a));
        })
        .def("eligible",[](const ck::FeatureTopology& topology,Floats coordinates,ck::FeatureId face,
                           const std::vector<double>& weights,const ck::V3& point,double distance2,py::dict stats) {
            if(coordinates.ndim()!=2 || coordinates.shape(1)!=3) throw py::value_error("invalid feature coordinates");
            align_borrowed(coordinates);
            ck::CpStats delta; bool result;
            try {
                py::gil_scoped_release release;
                result=ck::feature_eligible(topology,face,coordinates.data(),coordinates.shape(0),weights,point,distance2,delta);
            } catch(...) { selection_stats(stats,delta); throw; }
            selection_stats(stats,delta); return result;
        })
        .def("geometry",[](const ck::FeatureTopology& topology,Floats coordinates) {
            if(coordinates.ndim()!=2 || coordinates.shape(1)!=3) throw py::value_error("invalid feature coordinates");
            align_borrowed(coordinates);
            std::vector<ck::FeatureFields> result;
            { py::gil_scoped_release release; result=topology.geometry(coordinates.data(),coordinates.shape(0)); }
            py::array_t<double> out({py::ssize_t(result.size()),py::ssize_t(4),py::ssize_t(16)});
            for(size_t f=0;f<result.size();++f) for(size_t j=0;j<4;++j)
                std::copy(result[f][j].begin(),result[f][j].end(),out.mutable_data()+64*f+16*j);
            return out;
        })
        // (one geometric body) one face's rows with the physical faces `excluded` contributing nothing
        // (features.py FeatureTopology.face_fields, the reference)
        .def("face_fields",[](const ck::FeatureTopology& topology,size_t face,Floats coordinates,py::iterable excluded) {
            if(coordinates.ndim()!=2 || coordinates.shape(1)!=3) throw py::value_error("invalid feature coordinates");
            align_borrowed(coordinates);
            std::vector<unsigned char> mask(topology.faces.size(),0);
            const auto numpy_bool=py::module_::import("numpy").attr("bool_");
            for(auto value:excluded) {
                if(PyBool_Check(value.ptr()) || py::isinstance(value,numpy_bool))
                    throw py::value_error("excluded feature faces must not be Boolean");
                const auto g=value.cast<long long>();
                if(g<0 || size_t(g)>=mask.size()) throw py::value_error("excluded feature face out of range");
                mask[size_t(g)]=1;
            }
            ck::FeatureFields result;
            {
                py::gil_scoped_release release;
                result=topology.face_fields(face,coordinates.data(),coordinates.shape(0),
                                            [&mask](size_t g) { return mask[g]!=0; });
            }
            py::array_t<double> out({py::ssize_t(4),py::ssize_t(16)});
            for(size_t j=0;j<4;++j) std::copy(result[j].begin(),result[j].end(),out.mutable_data()+16*j);
            return out;
        },py::arg("face"),py::arg("coordinates"),py::arg("excluded"))
        .def("__deepcopy__",[](std::shared_ptr<ck::FeatureTopology> self,py::dict) { return self; });
    m.def("classify_feature",[](Floats fields,Floats weights,ck::V3 delta,double distance2,double gap,double dip) {
        if(fields.ndim()!=2 || fields.shape(0)!=4 || fields.shape(1)!=16 || weights.ndim()!=1)
            throw py::value_error("invalid shared-feature layout");
        ck::FeatureFields data;
        for(int j=0;j<4;++j) std::memcpy(data[j].data(),reinterpret_cast<const char*>(fields.data())+16*j*sizeof(double),16*sizeof(double));
        const bool feature=ck::classify_feature(data,input_copy<double>(weights),delta,distance2,gap,dip);
        return py::make_tuple(gap,dip,feature);
    });
    py::class_<ForwardTopology,std::shared_ptr<ForwardTopology>>(m,"ForwardTopology")
        .def(py::init<size_t,py::object,py::object,py::object,py::object,py::object,py::object,py::object>(),
             py::arg("vertices"),py::arg("face_offsets"),py::arg("face_vertices"),py::arg("ring_offsets"),
             py::arg("ring_faces"),py::arg("slaves"),py::arg("owner")=py::none(),py::arg("neighbors")=py::none())
        .def_readonly("faces",&ForwardTopology::nf)
        .def_readonly("has_owner",&ForwardTopology::has_owner)
        .def_readonly("has_neighbors",&ForwardTopology::has_neighbors)
        .def_readonly("identity",&ForwardTopology::identity)
        .def_property_readonly("certificate_cache",[](const ForwardTopology& t) {
            py::dict out; const auto& c=t.certificates;
            out["reused"]=c.reused; out["recertified"]=c.recertified; out["resets"]=c.resets; out["entries"]=c.entries.size();
            out["nonreusable"]=c.nonreusable;
            out["faces_reused"]=c.faces_reused; out["faces_recertified"]=c.faces_recertified;
            return out;
        })
        // Validated tables are immutable: a deep copy of a request shares them.
        .def("__deepcopy__",[](std::shared_ptr<ForwardTopology> self,py::dict) { return self; });
    py::class_<ck::ForwardSelection>(m,"ForwardSelection")
        .def_readonly("nodes",&ck::ForwardSelection::nodes)
        .def_readonly("counts",&ck::ForwardSelection::counts)
        .def_readonly("query",&ck::ForwardSelection::query)
        .def_property_readonly("fallback_nodes",&ck::ForwardSelection::fallback_nodes)
        .def("remap",&ck::ForwardSelection::remap)
        // (forward witness) node -> (hyst_kept, far_nearer, far_fail, elig_fail, elig_rejects, fallback)
        .def("witness",[](const ck::ForwardSelection& s) {
            py::dict out;
            for(const auto& c:s.candidates) out[py::int_(c.node)]=py::make_tuple(c.fw_hyst,c.fw_far,c.fw_far_fail,
                c.fw_elig_fail,c.fw_elig_rejects,c.fw_fallback);
            return out;
        })
        .def("unpack",&selection_unpack)
        .def("keys",[](const ck::ForwardSelection& s) { return selection_unpack(s).attr("keys")(); })
        .def("items",[](const ck::ForwardSelection& s) { return selection_unpack(s).attr("items")(); })
        .def("get",[](const ck::ForwardSelection& s,ck::Node n,py::object fallback) -> py::object {
            auto it=s.index.find(n); return it==s.index.end() ? fallback : selection_record(s.candidates[it->second]);
        },py::arg("node"),py::arg("default")=py::none())
        .def("__getitem__",[](const ck::ForwardSelection& s,ck::Node n) {
            auto it=s.index.find(n); if(it==s.index.end()) throw py::key_error(std::to_string(n));
            return selection_record(s.candidates[it->second]);
        })
        .def("__deepcopy__",[](const ck::ForwardSelection& s,py::dict) { return s; });
    m.def("forward_selection",&select_forward,py::arg("arrays"),py::arg("parameters"),
          py::arg("previous"),py::arg("stats"),py::arg("threads")=1);
}
} // namespace contact_bridge
