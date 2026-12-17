#include "state.hpp"
#include "execution.hpp"
#include "selection.hpp"
#include "selection_bindings.h"
#include "operator.hpp"
#include "history_bindings.h"
#include "array_bindings.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
namespace py=pybind11;
namespace contact_bridge {
using InputArray=py::array_t<double,py::array::c_style | py::array::forcecast>;
namespace {
ck::NativeDot double_dot=nullptr;
template<class T> T input_scalar(const void* data,size_t row) {
    T value; std::memcpy(&value,static_cast<const char*>(data)+row*sizeof(T),sizeof(T)); return value;
}
// Discrete topology is never rounded or narrowed into a different identity.
// Boolean input is admitted only for fields whose producer supplies flags.
template<class T> py::array_t<T,py::array::c_style | py::array::forcecast>
topology_integer_array(py::handle source,bool allow_boolean=false) {
    static_assert(std::is_integral_v<T> && !std::is_same_v<T,bool>);
    auto raw=py::array::ensure(source);
    if(!raw || raw.ndim()!=1 || (raw.dtype().kind()!='i' && raw.dtype().kind()!='u' &&
                                !(allow_boolean && raw.dtype().kind()=='b')))
        throw py::value_error("contact topology indices require one-dimensional integer arrays");
    if(raw.dtype().kind()=='u' || raw.dtype().kind()=='b') {
        auto wide=py::array_t<uint64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
        if(!wide) throw py::value_error("cannot convert unsigned contact topology indices");
        for(py::ssize_t i=0;i<wide.size();++i)
            if(input_scalar<uint64_t>(wide.data(),size_t(i))>uint64_t(std::numeric_limits<T>::max()))
                throw py::value_error("contact topology index exceeds native integer range");
    } else {
        auto wide=py::array_t<int64_t,py::array::c_style | py::array::forcecast>::ensure(raw);
        if(!wide) throw py::value_error("cannot convert signed contact topology indices");
        for(py::ssize_t i=0;i<wide.size();++i) {
            const auto value=input_scalar<int64_t>(wide.data(),size_t(i)); bool outside;
            if constexpr(std::is_signed_v<T>)
                outside=value<int64_t(std::numeric_limits<T>::min()) ||
                        value>int64_t(std::numeric_limits<T>::max());
            else outside=value<0 || uint64_t(value)>uint64_t(std::numeric_limits<T>::max());
            if(outside) throw py::value_error("contact topology index exceeds native integer range");
        }
    }
    auto values=py::array_t<T,py::array::c_style | py::array::forcecast>::ensure(raw);
    if(!values) throw py::value_error("cannot convert contact topology indices");
    return values;
}
template<class T> std::vector<T> topology_integer_vector(py::handle source,bool allow_boolean=false) {
    auto values=topology_integer_array<T>(source,allow_boolean);
    return input_copy<T>(values);
}
template<class T> std::vector<T> numeric_vector(py::handle source) {
    if constexpr(std::is_integral_v<T> && !std::is_same_v<T,bool>) {
        // Untyped empty sequences carry no identities. Preserve their neutral
        // input contract, but never round/narrow a nonempty topology channel.
        if((py::isinstance<py::list>(source) || py::isinstance<py::tuple>(source)) && py::len(source)==0)
            return {};
        return topology_integer_vector<T>(source);
    } else {
        auto values=py::array_t<T,py::array::c_style | py::array::forcecast>::ensure(source);
        if(!values || values.ndim()!=1) throw py::value_error("contact numeric channel must be one-dimensional");
        if constexpr(std::is_same_v<T,bool>) return std::vector<bool>(values.data(),values.data()+values.size());
        else return input_copy<T>(values);
    }
}
// the deletion lane's inputs (operator.py _deletion_inputs): a CSR of 4 / 6 / 8 corner rows over n_el cells, their
// body, one 0 / 1 body per node, deleted ids in range -- the preparation's parse and deletion_release_probe the same
void check_deletion_inputs(const std::vector<ck::Node>& offsets,const std::vector<ck::Node>& vertices,
                           const std::vector<ck::Node>& body,const std::vector<ck::Node>& node_body,
                           const std::vector<ck::Node>& deleted,size_t n_el,size_t nodes) {
    if(offsets.size()!=n_el+1 || body.size()!=n_el || offsets.front()!=0 || size_t(offsets.back())!=vertices.size())
        throw py::value_error("invalid contact deletion cell layout");
    for(size_t e=0;e<n_el;++e) {
        if(offsets[e]<0 || offsets[e+1]<offsets[e] || size_t(offsets[e+1])>vertices.size())
            throw py::value_error("invalid contact deletion cell offsets");
        const auto count=offsets[e+1]-offsets[e];
        if(count!=4 && count!=6 && count!=8) throw py::value_error("invalid contact deletion cell corner count");
        if(body[e]!=0 && body[e]!=1) throw py::value_error("invalid contact deletion cell body");
    }
    for(auto v:vertices) if(v<0 || size_t(v)>=nodes) throw py::value_error("invalid contact deletion cell vertex");
    for(auto c:deleted) if(c<0 || size_t(c)>=n_el) throw py::value_error("invalid contact deleted cell id");
    if(node_body.size()!=nodes) throw py::value_error("invalid contact deletion node bodies");
    for(auto b:node_body) if(b!=0 && b!=1) throw py::value_error("invalid contact deletion node body");
}
template<class T> T decode(py::handle v) { return py::cast<T>(v); }
template<class T> py::object encode(const T& v) { return py::cast(v); }
template<> py::object encode(const ck::V3& v) {
    return copied_array(std::vector<double>(v.begin(),v.end()));
}
template<> py::object encode(const std::vector<double>& v) { return copied_array(v); }
template<> py::object encode(const std::vector<ck::Node>& v) { return copied_array(v); }
template<> ck::ForceMap decode(py::handle v) {
    ck::ForceMap out;
    for(auto item:py::reinterpret_borrow<py::dict>(v))
        out.push_back({py::cast<std::int64_t>(item.first),py::cast<ck::V3>(item.second)});
    return out;
}
template<> py::object encode(const ck::ForceMap& v) {
    py::dict out; for(const auto& f:v) out[py::int_(f.node)]=encode(f.force); return out;
}
template<> ck::MaterialFrame decode(py::handle v) {
    auto pair=py::cast<py::tuple>(v);
    if(pair.size()!=2) throw py::value_error("invalid contact material frame record");
    auto ids=numeric_vector<ck::Node>(pair[0]);
    auto array=InputArray::ensure(pair[1]);
    if(ids.size()<3 || !array || array.ndim()!=2 || array.shape(0)!=3 || array.shape(1)!=3)
        throw py::value_error("invalid contact material frame layout");
    ck::MaterialFrame out{std::move(ids),{}};
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
        auto value=input_scalar<double>(array.data(),size_t(3*i+j));
        if(!std::isfinite(value)) throw py::value_error("nonfinite contact material frame");
        out.basis[i][j]=value;
    }
    return out;
}
template<> py::object encode(const ck::MaterialFrame& v) {
    py::array_t<double> basis({3,3});
    for(int i=0;i<3;++i) std::copy(v.basis[i].begin(),v.basis[i].end(),basis.mutable_data()+3*i);
    return py::make_tuple(encode(v.vertices),basis);
}
template<> ck::OnsetRecord decode(py::handle v) {
    return {py::cast<ck::Node>(v.attr("step")),py::cast<ck::Node>(v.attr("face")),
            py::cast<double>(v.attr("signed_gap")),py::cast<std::vector<double>>(v.attr("weights")),
            py::cast<std::vector<ck::Node>>(v.attr("vertices"))};
}
template<> py::object encode(const ck::OnsetRecord& v) {
    auto type=py::module_::import("imppy.contact.state").attr("OnsetObservation");
    return type(v.step,v.gap,v.face,encode(v.weights),encode(v.vertices));
}
template<class K,class V,class H> void read(ck::HistoryChannel<K,V,H>& out,py::handle source) {
    for(auto item:source.attr("items")()) {
        auto row=py::cast<py::tuple>(item);
        out.set(py::cast<K>(row[0]),decode<V>(row[1]));
    }
}
template<class K,class V,class H> py::dict write(const ck::HistoryChannel<K,V,H>& source,py::handle onset_type=py::handle()) {
    py::dict out;
    for(const auto& row:source.rows) if(row.live) {
        if constexpr(std::is_same_v<V,ck::OnsetRecord>) {
            const auto& v=row.value;
            out[py::cast(row.key)]=onset_type ? onset_type(v.step,v.gap,v.face,encode(v.weights),encode(v.vertices)) : encode(v);
        } else out[py::cast(row.key)]=encode(row.value);
    }
    return out;
}
}
void import_tracker(py::handle source,ck::ContactHistory& h) {
    auto tracker=source.attr("last_master_face")[py::int_(0)];
    h.has_tracker=!tracker.is_none();
    if(!h.has_tracker) { h.tracker.clear(); h.xieta.clear(); return; }
    h.tracker=numeric_vector<ck::Node>(tracker);
    auto xi=InputArray::ensure(source.attr("last_master_xieta")[py::int_(0)]);
    if(!xi || xi.ndim()!=2 || size_t(xi.shape(0))!=h.tracker.size() || xi.shape(1)!=2)
        throw py::value_error("contact tracker shapes disagree");
    h.xieta.resize(h.tracker.size());
    for(size_t i=0;i<h.xieta.size();++i) std::memcpy(h.xieta[i].data(),reinterpret_cast<const char*>(xi.data())+2*i*sizeof(double),2*sizeof(double));
}
void import_endpoint(py::handle value,std::optional<std::vector<double>>& target,bool coordinates) {
    if(value.is_none()) { target.reset(); return; }
    auto array=InputArray::ensure(value);
    if(!array || (coordinates ? array.ndim()!=2 || array.shape(1)!=3 : array.ndim()!=1 || array.size()%3!=0))
        throw py::value_error("invalid contact endpoint layout");
    target=input_copy<double>(array);
}
py::object export_endpoint(const std::optional<std::vector<double>>& value,bool coordinates) {
    if(!value) return py::none();
    auto out=copied_array(*value);
    if(coordinates) out.resize({py::ssize_t(value->size()/3),py::ssize_t(3)});
    return out;
}
ck::ContactHistory import_history(py::handle source) {
    ck::ContactHistory h;
    auto e=source.attr("engage");
#define ENG(member,name) read(h.member,e[py::str(name)])
    ENG(gap,"g"); ENG(face,"face"); ENG(energy,"E"); ENG(force,"fn_prev");
    ENG(active_step,"last_active"); ENG(active_time,"last_active_t"); ENG(cap,"cap");
    ENG(weights,"w"); ENG(vertices,"verts"); ENG(closed,"closed_at");
    ENG(offset,"g0");
#undef ENG
    if(!e.contains(py::str("Kn")))
        throw py::value_error("nodal contact history is missing the episode stiffness K_n");
    for(const char* key:{"A","kn","rim_hold"})
        if(e.contains(py::str(key)) && py::len(e[py::str(key)]))
            throw py::value_error("nodal contact history cannot contain projected-area or refrozen-stiffness channels");
    read(h.nodal_stiffness,e[py::str("Kn")]);
#define FIELD(member,name) read(h.member,source.attr(name))
    FIELD(slip,"slip_history"); FIELD(normal,"slip_normal"); FIELD(frame,"slip_frame"); FIELD(tangent_energy,"slip_stored_E");
    FIELD(tangent_force,"ft_nodal_prev"); FIELD(normal_force,"normal_force_prev");
    FIELD(onset,"gap_prev"); FIELD(reverse_face,"rev_last_face"); FIELD(reverse_normal,"rev_entry_normal");
#undef FIELD
    import_tracker(source,h);
    import_endpoint(source.attr("prev_coords")[py::int_(0)],h.previous_coordinates,true);
    import_endpoint(source.attr("prev_damp_force")[py::int_(0)],h.previous_damping,false);
    return h;
}
py::dict export_history(const ck::ContactHistory& h) {
    py::dict out,e;
    auto onset_type=py::module_::import("imppy.contact.state").attr("OnsetObservation");
#define ENG(member,name) e[name]=write(h.member)
    ENG(gap,"g"); ENG(face,"face"); ENG(energy,"E"); ENG(force,"fn_prev");
    ENG(active_step,"last_active"); ENG(active_time,"last_active_t"); ENG(cap,"cap");
    ENG(weights,"w"); ENG(vertices,"verts"); ENG(closed,"closed_at");
    ENG(offset,"g0"); ENG(nodal_stiffness,"Kn");
#undef ENG
    out["engage"]=e;
#define FIELD(member,name) out[name]=write(h.member,onset_type)
    FIELD(slip,"slip_history"); FIELD(normal,"slip_normal"); FIELD(frame,"slip_frame"); FIELD(tangent_energy,"slip_stored_E");
    FIELD(tangent_force,"ft_nodal_prev"); FIELD(normal_force,"normal_force_prev");
    FIELD(onset,"gap_prev"); FIELD(reverse_face,"rev_last_face"); FIELD(reverse_normal,"rev_entry_normal");
#undef FIELD
    out["last_master_face"]=h.has_tracker ? py::object(copied_array(h.tracker)) : py::none();
    py::array_t<double> xi({py::ssize_t(h.xieta.size()),py::ssize_t(2)});
    for(size_t i=0;i<h.xieta.size();++i) std::copy(h.xieta[i].begin(),h.xieta[i].end(),xi.mutable_data()+2*i);
    out["last_master_xieta"]=h.has_tracker ? py::object(xi) : py::none();
    out["prev_coords"]=export_endpoint(h.previous_coordinates,true);
    out["prev_damp_force"]=export_endpoint(h.previous_damping,false);
    return out;
}

// Runtime boundary state. The numerical history remains Python-free; the
// cached output type is used only when an explicit Python view is requested.
struct NativeHistoryStore {
    ck::ContactHistory history;
    ck::ContactHistory history_scratch; // working storage, excluded from snapshots/clones
    py::object onset_type;
    size_t generation=0,exports=0,imports=0,tracker_exports=0,tracker_imports=0,endpoint_exports=0,endpoint_imports=0;
    ck::OperatorWorkspace workspace;
    std::array<double,4> step_clocks{};   // imports, operator, export, commit (seconds, accumulated)
    size_t step_calls=0;
    bool busy=false;
    NativeHistoryStore(py::handle state,py::object type):history(import_history(state)),onset_type(std::move(type)) {}
    static const ck::ContactHistory& idle_history(const NativeHistoryStore& other) {
        other.require_idle(); return other.history;
    }
    NativeHistoryStore(const NativeHistoryStore& other):history(idle_history(other)),onset_type(other.onset_type),
        generation(other.generation),exports(other.exports),imports(other.imports),
        tracker_exports(other.tracker_exports),tracker_imports(other.tracker_imports),
        endpoint_exports(other.endpoint_exports),endpoint_imports(other.endpoint_imports) {}
    void require_idle() const {
        if(busy) throw std::runtime_error("native contact state is already in an evaluation");
    }
    py::object channel(const std::string& name) {
        require_idle();
        if(name=="prev_coords" || name=="prev_damp_force") {
            ++endpoint_exports;
            return export_endpoint(name=="prev_coords" ? history.previous_coordinates : history.previous_damping,name=="prev_coords");
        }
        if(name=="last_master_face" || name=="last_master_xieta") {
            ++tracker_exports;
            if(!history.has_tracker) return py::none();
            if(name=="last_master_face") {
                return copied_array(history.tracker);
            }
            py::array_t<double> out({py::ssize_t(history.xieta.size()),py::ssize_t(2)});
            for(size_t i=0;i<history.xieta.size();++i)
                std::copy(history.xieta[i].begin(),history.xieta[i].end(),out.mutable_data()+2*i);
            return out;
        }
        py::dict out; bool found=false;
        ck::visit_history(history,[&](const char* key,const auto& values) {
            if(name==key) { out=write(values,onset_type); found=true; }
        });
        if(!found) throw py::key_error(name);
        ++exports; return out;
    }
    py::list keys(const std::string& name) const {
        require_idle();
        py::list out; bool found=false;
        ck::visit_history(history,[&](const char* key,const auto& values) {
            if(name==key) { for(const auto& k:values.keys()) out.append(py::cast(k)); found=true; }
        });
        if(!found) throw py::key_error(name);
        return out;
    }
    size_t size(const std::string& name) const {
        require_idle();
        size_t count=0; bool found=false;
        ck::visit_history(history,[&](const char* key,const auto& values) {
            if(name==key) { count=values.index.size(); found=true; }
        });
        if(!found) throw py::key_error(name);
        return count;
    }
    void update_channels(py::dict channels) {
        require_idle();
        // Endpoint-only updates (a driver that publishes its previous coordinates
        // every step, and every flush before the next commit repeats the push):
        // parsed into fresh vectors, then swapped in. The staged copy of the whole
        // history below is for the map and tracker channels.
        bool endpoints_only=channels.size()>0;
        for(auto item:channels) {
            const std::string key=py::str(item.first);
            if(key!="prev_coords" && key!="prev_damp_force") { endpoints_only=false; break; }
        }
        if(endpoints_only) {
            std::optional<std::vector<double>> coords,damping;
            const bool has_coords=channels.contains("prev_coords"), has_damping=channels.contains("prev_damp_force");
            if(has_coords) import_endpoint(channels["prev_coords"],coords,true);
            if(has_damping) import_endpoint(channels["prev_damp_force"],damping,false);
            if(has_coords) history.previous_coordinates.swap(coords);
            if(has_damping) history.previous_damping.swap(damping);
            endpoint_imports+=size_t(has_coords)+size_t(has_damping);
            return;
        }
        auto staged=history;
        size_t consumed=0;
        ck::visit_history(staged,[&](const char* key,auto& values) {
            if(channels.contains(key)) {
                values={}; read(values,channels[key]); ++consumed;
            }
        });
        size_t trackers=0;
        if(channels.contains("last_master_face")) {
            auto value=channels["last_master_face"];
            staged.has_tracker=!value.is_none();
            staged.tracker=value.is_none() ? std::vector<ck::Node>{} : numeric_vector<ck::Node>(value);
            ++trackers;
        }
        if(channels.contains("last_master_xieta")) {
            auto value=channels["last_master_xieta"];
            staged.xieta.clear();
            if(!value.is_none()) {
                auto xi=InputArray::ensure(value);
                if(!xi || xi.ndim()!=2 || xi.shape(1)!=2) throw py::value_error("contact tracker shapes disagree");
                staged.xieta.resize(xi.shape(0));
                for(size_t i=0;i<staged.xieta.size();++i)
                    std::memcpy(staged.xieta[i].data(),reinterpret_cast<const char*>(xi.data())+2*i*sizeof(double),2*sizeof(double));
            }
            ++trackers;
        }
        if(staged.has_tracker && staged.tracker.size()!=staged.xieta.size())
            throw py::value_error("contact tracker shapes disagree");
        size_t endpoints=0;
        for(const char* key:{"prev_coords","prev_damp_force"}) if(channels.contains(key)) {
            const bool coords=std::string(key)=="prev_coords";
            import_endpoint(channels[key],coords ? staged.previous_coordinates : staged.previous_damping,coords);
            ++endpoints;
        }
        if(consumed+trackers+endpoints!=channels.size()) throw py::key_error("unknown contact history channel");
        history=std::move(staged); imports+=consumed; tracker_imports+=trackers; endpoint_imports+=endpoints;
    }
};
struct NativeHistoryLease {
    NativeHistoryStore* store;
    explicit NativeHistoryLease(NativeHistoryStore* s):store(s) {
        if(s) { s->require_idle(); s->busy=true; }
    }
    ~NativeHistoryLease() { if(store) store->busy=false; }
};
namespace {
struct StagedHistory final : HistoryTransaction {
    NativeHistoryStore& store;
    NativeHistoryLease lease;
    ck::HistoryStaging staging;
    explicit StagedHistory(NativeHistoryStore& owner)
        :store(owner),lease(&owner),staging(history,owner.history_scratch,owner.history) {}
    void prepare() override {
        ck::visit_history(history,[](const char*,auto& channel) { channel.compact(); });
    }
    void publish() override {
        staging.publish(store.history); ++store.generation;
    }
};
}
std::unique_ptr<HistoryTransaction> begin_history_transaction(py::handle object) {
    return std::make_unique<StagedHistory>(object.cast<NativeHistoryStore&>());
}
std::shared_ptr<const ck::ContactHistory> borrow_history(py::handle object) {
    auto& store=object.cast<NativeHistoryStore&>();
    store.require_idle(); store.busy=true;
    return {&store.history,[&store](const ck::ContactHistory*) { store.busy=false; }};
}
std::vector<ck::ContactCandidate> import_candidates(py::dict selected,py::iterable nodes,bool reverse) {
    std::vector<ck::ContactCandidate> candidates;
    for(auto node:nodes) {
        ck::ContactCandidate c; c.node=py::cast<ck::Node>(node);
        if(!selected.contains(node) || selected[node].is_none()) { candidates.push_back(c); continue; }
        try {
            auto row=selected[node].cast<py::tuple>();
            if(row.size()!=(reverse ? 7 : 9)) { c.well_formed=false; candidates.push_back(c); continue; }
            c.face=py::cast<ck::Node>(row[reverse ? 4 : 0]);
            if(!reverse) c.reset=py::cast<bool>(row[8]);
            if(c.face<0) { candidates.push_back(c); continue; }
            c.gap=py::cast<double>(row[reverse ? 0 : 5]);
            c.dip=py::cast<double>(row[6]);
            c.d2=reverse ? 0. : py::cast<double>(row[1]);
            auto vertex_source=py::array::ensure(row[reverse ? 1 : 2]);
            auto vertices=InputArray::ensure(row[reverse ? 1 : 2]);
            auto weights=InputArray::ensure(row[reverse ? 2 : 3]);
            auto normal=InputArray::ensure(row[reverse ? 3 : 4]);
            if(!vertex_source || !vertices || !weights || !normal || normal.size()!=3) c.well_formed=false;
            else {
                const char kind=vertex_source.dtype().kind();
                if(kind=='b' || kind=='O' || kind=='S' || kind=='U') c.well_formed=false;
                c.vertices=input_copy<double>(vertices);
                c.weights=input_copy<double>(weights);
                std::memcpy(c.normal.data(),normal.data(),3*sizeof(double));
            }
            auto xi=row[reverse ? 5 : 7];
            if(!xi.is_none()) c.xieta=py::cast<ck::V2>(xi);
        } catch(const py::cast_error&) { c.well_formed=false; }
          catch(py::error_already_set& error) { error.restore(); PyErr_Clear(); c.well_formed=false; }
        candidates.push_back(std::move(c));
    }
    return candidates;
}
// Private snapshots: validation is paid once per layer generation, and callers cannot mutate the borrowed buffers
// after validation. Only cell activity stays live and is attached to each request separately.
class NativeNodalVolumeScale {
    ck::ContactDirection layout;
    std::vector<py::array> arrays;
    std::array<const ck::Node*,2> owners{};
    std::array<size_t,2> owner_sizes{};
    std::array<std::shared_ptr<const ck::NodalContinuationCells>,2> continuation_membership;
public:
    explicit NativeNodalVolumeScale(py::dict volume) {
        using Indices=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>;
        auto integers=[&](const char* key) {
            auto values=Indices::ensure(volume[key]);
            if(!values || values.ndim()!=1) throw py::value_error("nodal volume indices must be one-dimensional");
            values=Indices::ensure(values.attr("copy")());
            values.attr("setflags")(false); arrays.push_back(values); return values;
        };
        auto reals=[&](const char* key,int ndim) {
            auto values=InputArray::ensure(volume[key]);
            if(!values || values.ndim()!=ndim) throw py::value_error("invalid nodal volume array rank");
            values=InputArray::ensure(values.attr("copy")());
            for(py::ssize_t k=0;k<values.size();++k)
                if(!std::isfinite(values.data()[k])) throw py::value_error("nonfinite nodal volume input");
            values.attr("setflags")(false); arrays.push_back(values); return values;
        };
        auto ptr=integers("el_ptr"),vertices=integers("el_verts"),entry_element=integers("ent_el");
        auto node_ptr=integers("node_ptr"),node_entries=integers("node_ent");
        auto volumes=reals("el_vol",1),mean=reals("el_dbar",2),blocks=reals("node_D",2);
        auto maximum=reals("node_Dmax",1),reference=reals("reference",2);
        const size_t cells=size_t(volumes.size()),entries=size_t(vertices.size()),nodes=size_t(maximum.size());
        if(ptr.size()!=py::ssize_t(cells+1) || mean.shape(0)!=py::ssize_t(cells) || mean.shape(1)!=6
           || entry_element.size()!=py::ssize_t(entries) || node_ptr.size()!=py::ssize_t(nodes+1)
           || node_entries.size()!=py::ssize_t(entries) || blocks.shape(0)!=py::ssize_t(nodes) || blocks.shape(1)!=6
           || reference.shape(0)!=py::ssize_t(nodes) || reference.shape(1)!=3)
            throw py::value_error("inconsistent nodal volume array shapes");
        ck::validate_entry_csr(ptr.data(),size_t(ptr.size()),nullptr,entries);
        ck::validate_entry_csr(node_ptr.data(),size_t(node_ptr.size()),node_entries.data(),entries);
        for(size_t e=0;e<cells;++e) {
            const auto count=ptr.data()[e+1]-ptr.data()[e];
            if(count!=4 && count!=6 && count!=8) throw py::value_error("invalid nodal volume element corner count");
            if(!(volumes.data()[e]>0.)) throw py::value_error("nodal reference volumes must be positive");
            for(auto k=ptr.data()[e];k<ptr.data()[e+1];++k)
                if(entry_element.data()[k]!=ck::Node(e) || vertices.data()[k]<0 || size_t(vertices.data()[k])>=nodes)
                    throw py::value_error("invalid nodal volume element entry");
        }
        for(size_t n=0;n<nodes;++n) {
            if(maximum.data()[n]<0.) throw py::value_error("nodal block maximum must be nonnegative");
            for(auto k=node_ptr.data()[n];k<node_ptr.data()[n+1];++k)
                if(vertices.data()[node_entries.data()[k]]!=ck::Node(n))
                    throw py::value_error("nodal volume entry belongs to another node");
        }
        for(int direction=0;direction<2;++direction) {
            auto faces=integers(volume.contains("face_elements") ? "face_elements"
                                : direction==0 ? "forward_elements" : "reverse_elements");
            for(py::ssize_t k=0;k<faces.size();++k)
                if(faces.data()[k]<0 || size_t(faces.data()[k])>=cells) throw py::value_error("invalid nodal master element");
            owners[size_t(direction)]=faces.data(); owner_sizes[size_t(direction)]=size_t(faces.size());
        }
        if(volume.contains("continuation_membership")) {
            auto bodies=volume["continuation_membership"].cast<py::tuple>();
            if(bodies.size()!=2) throw py::value_error("deep continuation needs two body topology slots");
            for(size_t direction=0;direction<2;++direction) if(!bodies[direction].is_none()) {
                auto row=bodies[direction].cast<py::tuple>();
                if(row.size()!=4) throw py::value_error("invalid deep-continuation cell topology");
                auto domain=std::make_shared<ck::NodalContinuationCells>();
                domain->elements=numeric_vector<ck::Node>(row[0]);
                domain->cells.vertices=numeric_vector<std::int64_t>(row[1]);
                domain->cells.nvert=numeric_vector<int>(row[2]);
                domain->cells.refs=numeric_vector<double>(row[3]);
                const size_t count=domain->elements.size();
                if(domain->cells.vertices.size()!=8*count || domain->cells.nvert.size()!=count || domain->cells.refs.size()!=count)
                    throw py::value_error("inconsistent deep-continuation cell topology");
                for(size_t i=0;i<count;++i) {
                    const auto element=domain->elements[i]; const int nvert=domain->cells.nvert[i];
                    if(element<0 || size_t(element)>=cells || (i && domain->elements[i-1]>=element) ||
                       nvert!=ptr.data()[element+1]-ptr.data()[element] ||
                       !std::isfinite(domain->cells.refs[i]) || domain->cells.refs[i]==0.)
                        throw py::value_error("invalid deep-continuation material element");
                    for(int j=0;j<nvert;++j)
                        if(domain->cells.vertices[8*i+size_t(j)]!=vertices.data()[ptr.data()[element]+j])
                            throw py::value_error("deep-continuation cell differs from its volume element");
                }
                continuation_membership[direction]=std::move(domain);
            }
        }
        layout.volume_ptr=ptr.data(); layout.volume_vertices=vertices.data(); layout.volume_entry_element=entry_element.data();
        layout.node_volume_ptr=node_ptr.data(); layout.node_volume_entries=node_entries.data();
        layout.volume_values=volumes.data(); layout.volume_mean_block=mean.data(); layout.node_block=blocks.data();
        layout.node_block_max=maximum.data(); layout.reference_coordinates=reference.data();
        layout.volume_cells=cells; layout.volume_entries=entries; layout.volume_nodes=nodes; layout.reference_nodes=nodes;
    }
    void attach(ck::ContactDirection& d,std::vector<py::array>& retained) const {
        if(d.node_K_size!=layout.volume_nodes) throw py::value_error("inconsistent nodal scale and layer node counts");
        d.volume_ptr=layout.volume_ptr; d.volume_vertices=layout.volume_vertices;
        d.volume_entry_element=layout.volume_entry_element; d.node_volume_ptr=layout.node_volume_ptr;
        d.node_volume_entries=layout.node_volume_entries; d.volume_values=layout.volume_values;
        d.volume_mean_block=layout.volume_mean_block; d.node_block=layout.node_block; d.node_block_max=layout.node_block_max;
        d.reference_coordinates=layout.reference_coordinates; d.volume_cells=layout.volume_cells;
        d.volume_entries=layout.volume_entries; d.volume_nodes=layout.volume_nodes; d.reference_nodes=layout.reference_nodes;
        d.master_elements=owners[size_t(d.reverse)]; d.master_elements_size=owner_sizes[size_t(d.reverse)];
        d.continuation_membership=continuation_membership[size_t(d.reverse)];
        retained.insert(retained.end(),arrays.begin(),arrays.end());
    }
};
ck::ContactDirection import_direction(py::dict request,std::vector<py::array>& retained) {
    ck::ContactDirection d;
    d.reverse=request["reverse"].cast<bool>(); d.carries_force=request["physical"].cast<bool>();
    if(request.contains("body_side")) {
        using Ints=py::array_t<int,py::array::c_style>;
        if(!py::isinstance<Ints>(request["body_side"]))
            throw py::value_error("contact body side requires native integer rows");
        auto side=Ints::ensure(request["body_side"]);
        if(!side || side.ndim()!=1) throw py::value_error("contact body side must use local node rows");
        align_borrowed(side);
        for(py::ssize_t i=0;i<side.size();++i)
            if(side.data()[i]!=ck::MEMBERSHIP_INSIDE && side.data()[i]!=ck::MEMBERSHIP_OUTSIDE &&
               side.data()[i]!=ck::MEMBERSHIP_INDETERMINATE && side.data()[i]!=-2)
                throw py::value_error("invalid contact body side code");
        retained.push_back(side); d.body_side=side.data(); d.body_side_size=size_t(side.size());
    }
    auto areas=InputArray::ensure(request["areas"]);
    if(!areas || areas.ndim()!=1) throw py::value_error("contact slave measures must be one-dimensional");
    align_borrowed(areas); retained.push_back(areas); d.areas=areas.data(); d.areas_size=size_t(areas.size());

    // a request may carry its direction's entry table (a
    // surface.ShareTable), used by direct callers without a native preparation.
    // Precedence: a preparation's table overrides it only when that
    // table carries normals (operator.hpp); no participation on this route -- refused with mutable cells
    if(request.contains("entries") && !request["entries"].is_none()) {
        auto row=request["entries"].cast<py::tuple>();
        if(row.size()>=7 && !row[3].is_none()) {
            auto shares=InputArray::ensure(row[2]),normals=InputArray::ensure(row[3]);
            auto ptr=topology_integer_array<ck::Node>(row[4]),index=topology_integer_array<ck::Node>(row[5]);
            auto kind=topology_integer_array<unsigned char>(row[6],true);
            if(!shares || !normals || !ptr || !index || !kind || shares.ndim()!=1 || normals.ndim()!=2 || normals.shape(1)!=3
               || normals.shape(0)!=shares.shape(0) || index.size()!=shares.size() || kind.size()!=shares.size() || ptr.size()<1)
                throw py::value_error("invalid contact request entry table");
            for(py::ssize_t i=0;i<kind.size();++i)
                if(kind.data()[i]>1) throw py::value_error("contact orientation flags must be zero or one");
            align_borrowed(shares); align_borrowed(normals); align_borrowed(ptr); align_borrowed(index);
            ck::validate_entry_csr(ptr.data(),size_t(ptr.size()),index.data(),size_t(shares.size()));
            retained.push_back(shares); retained.push_back(normals); retained.push_back(ptr); retained.push_back(index);
            retained.push_back(kind);
            d.entries_present=true; d.entry_shares=shares.data(); d.entry_normals=normals.data();
            d.entry_ptr=ptr.data(); d.entry_index=index.data(); d.entry_oriented=kind.data();
            d.entry_nodes=size_t(ptr.size())-1; d.entry_count=size_t(shares.size());
            d.delivered_normals=true;
            // (objective pair measure) a face table's loops and orientation signs: current normals; none: delivered rows
            if(row.size()>=9 && !row[7].is_none()) {
                auto vertices=topology_integer_array<ck::Node>(row[0]),faces=topology_integer_array<ck::Node>(row[1]);
                auto loops=topology_integer_array<ck::Node>(row[7]);
                auto signs=topology_integer_array<signed char>(row[8]);
                if(!vertices || !faces || !loops || !signs || vertices.size()!=shares.size() || faces.size()!=shares.size()
                   || signs.size()!=shares.size() || loops.size()<1)
                    throw py::value_error("invalid contact request entry loops");
                align_borrowed(vertices); align_borrowed(faces); align_borrowed(loops);
                ck::validate_entry_loops(loops.data(),size_t(loops.size()),faces.data(),signs.data(),size_t(shares.size()));
                retained.push_back(vertices); retained.push_back(faces); retained.push_back(loops); retained.push_back(signs);
                d.delivered_normals=false;
                d.entry_vertices=vertices.data(); d.entry_faces=faces.data(); d.entry_loop_ptr=loops.data();
                d.entry_signs=signs.data(); d.entry_loop_faces=size_t(loops.size())-1;
            }
        }
    }
    if(request.contains("face_stiffness")) {
        auto faces=InputArray::ensure(request["face_stiffness"]);
        if(!faces || faces.ndim()!=1) throw py::value_error("master reference layer stiffness per unit area must be one-dimensional");
        align_borrowed(faces); retained.push_back(faces); d.face_stiffness=faces.data(); d.face_stiffness_size=size_t(faces.size());
    }
    if(request.contains("node_K")) {     // (nodal penalty reference) the slave side's nodal K_s, A_s and tau per node
        auto K=InputArray::ensure(request["node_K"]),A=InputArray::ensure(request["node_A"]),tau=InputArray::ensure(request["node_tau"]);
        if(!K || K.ndim()!=1 || !A || A.ndim()!=1 || !tau || tau.ndim()!=1 || A.size()!=K.size() || tau.size()!=K.size())
            throw py::value_error("the nodal layer stiffness must be three one-dimensional arrays of one length");
        align_borrowed(K); align_borrowed(A); align_borrowed(tau);
        retained.push_back(K); d.node_K=K.data(); d.node_K_size=size_t(K.size());
        retained.push_back(A); d.node_A=A.data(); d.node_A_size=size_t(A.size());
        retained.push_back(tau); d.node_tau=tau.data(); d.node_tau_size=size_t(tau.size());
        if(!request.contains("nodal_volume")) throw py::value_error("nodal contact needs its volume-element scale");
        auto volume=request["nodal_volume"];
        py::object active_source=py::none();
        if(py::isinstance<NativeNodalVolumeScale>(volume)) volume.cast<const NativeNodalVolumeScale&>().attach(d,retained);
        else {
            // Direct native requests remain validated; the production adapter passes the cached typed handle.
            auto source=volume.cast<py::dict>();
            NativeNodalVolumeScale(source).attach(d,retained);
            if(source.contains("active")) active_source=source["active"];
        }
        if(request.contains("volume_activity")) active_source=request["volume_activity"];
        if(!active_source.is_none()) {
            auto active=InputArray::ensure(active_source);
            if(!active || active.ndim()!=1 || active.size()!=py::ssize_t(d.volume_cells))
                throw py::value_error("invalid nodal volume activity length");
            align_borrowed(active); retained.push_back(active);
            d.volume_activity=active.data();
        }
    }
    if(!d.reverse && request.contains("eroded") && !request["eroded"].is_none())
        d.eroded=numeric_vector<bool>(request["eroded"]);
    if(!(request.contains("topology") && topology_neighbors(request["topology"],
            d.neighbor_offsets,d.neighbor_indices,d.neighbor_faces))) {
        using Indices=py::array_t<ck::Node,py::array::c_style | py::array::forcecast>;
        auto offsets=request["neighbor_offsets"].cast<Indices>(), neighbors=request["neighbor_indices"].cast<Indices>();
        align_borrowed(offsets); align_borrowed(neighbors);
        if(offsets.ndim()!=1 || neighbors.ndim()!=1 || !offsets.size() || offsets.data()[0]!=0 ||
                offsets.data()[offsets.size()-1]!=neighbors.size())
            throw py::value_error("invalid contact neighbor offsets");
        for(py::ssize_t i=1;i<offsets.size();++i)
            if(offsets.data()[i]<offsets.data()[i-1] || offsets.data()[i]>neighbors.size())
                throw py::value_error("invalid contact neighbor offsets");
        for(py::ssize_t i=0;i<neighbors.size();++i)
            if(neighbors.data()[i]<0 || neighbors.data()[i]>=offsets.size()-1)
                throw py::value_error("invalid contact neighbor index");
        retained.insert(retained.end(),{offsets,neighbors});
        d.neighbor_offsets=offsets.data(); d.neighbor_indices=neighbors.data(); d.neighbor_faces=size_t(offsets.size()-1);
    }
    if(d.reverse) {
        d.master_active=request["master_active"].cast<ck::Node>();
        d.z_threshold=request["z_threshold"].cast<double>();
        d.bounds_min=request["bounds_min"].cast<ck::V3>(); d.bounds_max=request["bounds_max"].cast<ck::V3>();
        d.activity_threshold=request["activity_threshold"].cast<double>();
        if(!request["activity"].is_none()) d.activity=numeric_vector<double>(request["activity"]);
        // Keep the direct-binding input accepted and validated. Its
        // planes do not decide present-pose eligibility or survive this
        // import; the production adapter passes only rigid_master.
        bool inferred_rigid_master=false;
        if(request.contains("hull") && !request["hull"].is_none()) {
            auto hull=request["hull"].cast<py::tuple>();
            auto normals=hull[0].cast<std::vector<ck::V3>>();
            auto offsets=hull[1].cast<std::vector<double>>();
            if(normals.size()!=offsets.size()) throw py::value_error("invalid contact hull");
            inferred_rigid_master=!normals.empty();
        }
        d.rigid_master=request.contains("rigid_master") ? request["rigid_master"].cast<bool>() : inferred_rigid_master;
    }
    if(!d.reverse && py::isinstance<ck::ForwardSelection>(request["selected"])) {
        const auto& selection=request["selected"].cast<const ck::ForwardSelection&>();
        d.candidates=ck::selection_candidates(selection);
        return d;
    }
    if(!d.reverse && request.contains("search")) return d;
    d.candidates=import_candidates(request["selected"].cast<py::dict>(),request["nodes"].cast<py::iterable>(),d.reverse);
    return d;
}

ck::ContactParameters import_parameters(py::dict source) {
    ck::ContactParameters p;
#define PARAM(name) p.name=source[#name].cast<decltype(p.name)>()
    PARAM(kn); PARAM(cn); PARAM(kt); PARAM(cap); PARAM(mu); PARAM(tau); PARAM(dt);
    PARAM(time); PARAM(grace); PARAM(h); PARAM(pen_warn); PARAM(cbrt_eps); PARAM(step);
    PARAM(use_tau); PARAM(spring_only); PARAM(speculative); PARAM(geometry);
    PARAM(fric_debug); PARAM(viz); PARAM(dump);
    PARAM(threads); PARAM(reduction_block);
    if(source.contains("overlap_offset")) { PARAM(overlap_offset); }   // (PASSIVE)
    if(source.contains("kn_mode")) { PARAM(kn_mode); }
    if(source.contains("penalty_multiplier")) { PARAM(penalty_multiplier); }
    if(source.contains("record")) { PARAM(record); }        // output.contact_diagnostics: the per-birth record
    if(source.contains("one_body")) { PARAM(one_body); }    // ContactTopology.one_body
    if(source.contains("removal_event")) { PARAM(removal_event); }
    if(source.contains("exposed_faces")) {
        p.exposed_retry=true;
        std::set<ck::Node> seen;
        for(auto item:source["exposed_faces"].cast<py::list>()) {
            const auto row=py::cast<py::tuple>(item);
            if(row.size()!=4) throw py::value_error("invalid exposed-face witness row");
            ck::ExposedFaceChoice c{row[0].cast<ck::Node>(),row[1].cast<ck::Node>(),row[2].cast<ck::V3>(),row[3].cast<double>()};
            if(c.node<0 || c.face<0 || !ck::finite3(c.point) || !std::isfinite(c.upper) || c.upper<0. || !seen.insert(c.node).second)
                throw py::value_error("invalid exposed-face witness");
            p.exposed_faces.push_back(c);
        }
    }
    if(p.kn_mode!=3) throw py::value_error("contact law requires volume-based nodal stiffness");
    if(!(std::isfinite(p.penalty_multiplier) && p.penalty_multiplier>0.)) throw py::value_error("nodal contact needs a finite positive penalty_multiplier");
    if(!p.overlap_offset || p.use_tau || p.cap!=ck::INF || p.kn!=1. || p.cn!=0.)
        throw py::value_error("nodal contact requires its passive offset, unit coefficient and uncapped law without added inertia");
    if(source.contains("previous_step")) {
        p.check_recall=true; PARAM(previous_step); PARAM(recall_warned);
    }
    if(source.contains("reverse_reset")) { PARAM(reverse_reset); PARAM(reverse_filter); }
#undef PARAM
    return p;
}
py::dict export_accumulator(const ck::ContactStepAccum& a) {
    py::dict out;
    out["released_E"]=a.released_E;
    out["sep_events"]=a.sep_events;
    out["sep_E"]=a.sep_E;
    out["weight_gross"]=a.weight_gross;
    out["weight_gross_n"]=a.weight_gross_n;
    out["weight_gross_t"]=a.weight_gross_t;
    out["area_gross"]=a.area_gross;
    out["onset_gross"]=a.onset_gross;
    out["released_Et"]=a.released_Et;
    out["area_remark"]=a.area_remark;
    out["weight_remark"]=a.weight_remark;
    out["onset_weight"]=a.onset_weight;
    out["weight_remark_n"]=a.weight_remark_n;
    out["weight_remark_t"]=a.weight_remark_t;
    out["slip_kink"]=a.slip_kink;
    out["transport_loss"]=a.transport_loss;
    out["transport_fallback_n"]=a.transport_fallback_n;
    out["regrace_n"]=a.regrace_n;
    out["regrace_Et"]=a.regrace_Et;
    out["overlap_accepted"]=a.overlap_accepted;
    out["overlap_accepted_n"]=a.overlap_accepted_n;
    out["overlap_accepted_max"]=a.overlap_accepted_max;
    out["onset_weight_n"]=a.onset_weight_n;             // (PASSIVE split)
    out["onset_weight_t"]=a.onset_weight_t;
    out["trunc_abs"]=a.trunc_abs;
    out["deact_overlap_n"]=a.deact_overlap_n;
    out["deact_overlap_passive_n"]=a.deact_overlap_passive_n;
    out["deact_unclassified_n"]=a.deact_unclassified_n;
    out["deact_transfer_loaded_n"]=a.deact_transfer_loaded_n;
    out["deact_deletion_n"]=a.deact_deletion_n;
    out["deletion_E"]=a.deletion_E;
    out["deact_delayed_n"]=a.deact_delayed_n;
    out["deact_undecided_n"]=a.deact_undecided_n;
    out["deact_firm_n"]=a.deact_firm_n;
    out["deact_overlap_rev_n"]=a.deact_overlap_rev_n;
    out["deact_delayed_rev_n"]=a.deact_delayed_rev_n;
    out["deact_undecided_rev_n"]=a.deact_undecided_rev_n;
    out["deact_firm_rev_n"]=a.deact_firm_rev_n;
    out["deact_unevaluated_n"]=a.deact_unevaluated_n;
    return out;
}
py::dict export_result(ck::ContactResult& r,const ck::ContactParameters& p,ResultLayout layout,bool force_arrays) {
    py::dict out,cp,fd,diagnostics;
    const bool nested_output=layout==ResultLayout::nested_local;
    auto field=[&](const char* flat_name,const char* nested_name,auto& value,bool accumulated) {
        if(accumulated && !nested_output) return;
        py::object encoded;
        if constexpr(std::is_same_v<std::decay_t<decltype(value)>,std::vector<double>>)
            encoded=nested_output ? py::object(completed_array(value)) : encode(value);
        else encoded=encode(value);
        if(nested_output) diagnostics[nested_name]=encoded;
        else out[flat_name]=encoded;
    };
    auto object=[&](const char* flat_name,const char* nested_name,py::object value) {
        if(nested_output) diagnostics[nested_name]=value; else out[flat_name]=value;
    };
    auto friction=p.fric_debug ? py::cast(r.slip_magnitudes) : py::none();
    if(layout!=ResultLayout::flat_distributed) {
        py::dict rejected; rejected["grazing"]=r.rejected_by[0]; rejected["cone"]=r.rejected_by[1]; rejected["deep"]=r.rejected_by[2];
        py::list forward,reverse;
        for(const auto& record:r.forward_pairs) {
            const auto& c=record.candidate;
            std::vector<ck::Node> vertices(c.vertices.begin(),c.vertices.end());
            forward.append(py::make_tuple(c.node,c.face,record.pen,encode(c.normal),encode(vertices),encode(c.weights),record.area,encode(record.force)));
        }
        for(const auto& record:r.reverse_pairs) {
            const auto& c=record.candidate;
            reverse.append(py::make_tuple(c.node,c.face,record.pen,encode(record.force)));
        }
        auto forward_pairs=p.viz ? py::object(forward) : py::none();
        auto reverse_pairs=p.viz ? py::object(reverse) : py::none();
        field("E_contact_stored","stored_contact_energy",r.stored,false);
        field("released_E","released_E",r.acc.released_E,true);
        field("sep_events","sep_events",r.acc.sep_events,true);
        field("n_rev_support_rejected","rev_support_rejected",r.reverse_rejected,false);
        field("n_rev_rejected_engaged","rev_rejected_engaged",r.reverse_rejected_engaged,false);
        field("n_fwd_rejected_engaged","fwd_rejected_engaged",r.forward_rejected_engaged,false);
        field("n_switch","switch",r.switches,false);
        field("_switch_res","switch_residue",r.switch_residue,false);
        field("n_frame_fallback","frame_fallback_n",r.frame_fallback,false);   // published always
        field("_bal_force_rel","balance_force_rel",r.balance_force,false);
        field("_bal_moment_rel","balance_moment_rel",r.balance_moment,false);
        field("_bal_moment_n_rel","balance_moment_n_rel",r.balance_normal,false);
        field("_bal_moment_t_rel","balance_moment_t_rel",r.balance_tangent,false);
        field("n_opp","opposite_overlap_n",r.opp_n,false);
        field("opp_max","opposite_overlap_max",r.opp_max,false);
        field("n_candidate_invalid","candidate_invalid",r.candidate_invalid,false);
        if(nested_output) diagnostics["opposite_overlap_measured"]=py::none();
        if(nested_output) diagnostics["face_inverted"]=py::none();
        if(nested_output) diagnostics["validity"]=py::none();
        if(nested_output) diagnostics["opposite_diagnostic"]=py::none();
        object("_rev_rejected_by","rev_rejected_by",rejected);
        field("n_deep_tracked","deep_tracked",r.deep_tracked,false);
        field("deep_tracked_max","deep_tracked_max",r.deep_tracked_max,false);
        field("n_onset_hist","onset_hist",r.onset_hist,false);
        field("n_onset_nohist","onset_nohist",r.onset_nohist,false);
        field("_onset_tau_sum","onset_tau_sum",r.onset_tau_sum,false);
        field("sep_E","sep_E",r.acc.sep_E,true);
        field("_phantom_E","phantom_E",r.phantom,false);
        field("weight_gross","weight_gross",r.acc.weight_gross,true);
        field("weight_gross_n","weight_n_gross",r.acc.weight_gross_n,true);
        field("weight_gross_t","weight_t_gross",r.acc.weight_gross_t,true);
        field("area_gross","area_gross",r.acc.area_gross,true);
        field("onset_gross","onset_gross",r.acc.onset_gross,true);
        // published always, at the Python diagnostics' position
        field("trunc_abs","trunc_abs",r.acc.trunc_abs,true);
        field("deact_overlap_n","deact_overlap_n",r.acc.deact_overlap_n,true);
        field("deact_overlap_passive_n","deact_overlap_passive_n",r.acc.deact_overlap_passive_n,true);
        field("deact_unclassified_n","deact_unclassified_n",r.acc.deact_unclassified_n,true);
        field("deact_transfer_loaded_n","deact_transfer_loaded_n",r.acc.deact_transfer_loaded_n,true);
        // the deletion lane, at the Python diagnostics' position
        field("deact_deletion_n","deact_deletion_n",r.acc.deact_deletion_n,true);
        field("deletion_E","deletion_E",r.acc.deletion_E,true);
        field("deact_delayed_n","deact_delayed_n",r.acc.deact_delayed_n,true);
        field("deact_undecided_n","deact_undecided_n",r.acc.deact_undecided_n,true);
        field("deact_firm_n","deact_firm_n",r.acc.deact_firm_n,true);
        field("deact_overlap_rev_n","deact_overlap_rev_n",r.acc.deact_overlap_rev_n,true);
        field("deact_delayed_rev_n","deact_delayed_rev_n",r.acc.deact_delayed_rev_n,true);
        field("deact_undecided_rev_n","deact_undecided_rev_n",r.acc.deact_undecided_rev_n,true);
        field("deact_firm_rev_n","deact_firm_rev_n",r.acc.deact_firm_rev_n,true);
        field("deact_unevaluated_n","deact_unevaluated_n",r.acc.deact_unevaluated_n,true);
        // measured: the cells supplied and no eligible release left unevaluated
        diagnostics["deletion_measured"]=r.deletion_measured && r.acc.deact_unevaluated_n==0;
        {
            field("onset_weight_n","onset_weight_n",r.acc.onset_weight_n,true);
            field("onset_weight_t","onset_weight_t",r.acc.onset_weight_t,true);
            field("_offset_max","offset_max",r.offset_max,false);
        }
        field("released_Et","released_Et",r.acc.released_Et,true);
        field("area_remark","area_remark",r.acc.area_remark,true);
        field("weight_remark","weight_remark",r.acc.weight_remark,true);
        field("onset_weight","onset_weight",r.acc.onset_weight,true);
        field("weight_remark_n","weight_n_remark",r.acc.weight_remark_n,true);
        field("weight_remark_t","weight_t_remark",r.acc.weight_remark_t,true);
        field("slip_kink","slip_kink",r.acc.slip_kink,true);
        field("transport_loss","transport_loss",r.acc.transport_loss,true);
        field("transport_fallback_n","transport_fallback_n",r.acc.transport_fallback_n,true);
        field("regrace_n","regrace_n",r.acc.regrace_n,true);
        field("regrace_Et","regrace_Et",r.acc.regrace_Et,true);
        field("_dt_pair_min","dt_pair_min",r.dt_pair,false);
        field("_knode_acc","knode_acc",r.stiffness,false);
        field("_cnode_acc","cnode_acc",r.damping,false);
        field("_M_n","_moment_normal",r.moment_n,false);
        field("_M_t","_moment_tangent",r.moment_t,false);
        field("overlap_accepted","overlap_accepted",r.acc.overlap_accepted,true);
        field("overlap_accepted_n","overlap_accepted_n",r.acc.overlap_accepted_n,true);
        field("overlap_accepted_max","overlap_accepted_max",r.acc.overlap_accepted_max,true);
        field("total_area","contact_area",r.total_area,false);
        object("total_area_node","contact_area_node",py::float_(r.total_area_node));
        object("rejected_no_support_fwd","rejected_no_support_fwd",py::int_(r.rejected_no_support[0]));
        object("rejected_no_support_rev","rejected_no_support_rev",py::int_(r.rejected_no_support[1]));
        field("max_pen","pen_max",r.max_pen,false);
        field("max_traction","tmax",r.max_traction,false);
        field("n_active","n_active",r.active,false);
        field("fric_power_total","fric_power",r.fric_power,false);
        field("_fric_dD_sum","fric_dD_sum",r.fric_dD,false);
        object("_fric_smags","fric_smags",friction);
        field("n_trac_capped","n_trac_capped",r.capped,false);
        field("n_pen_warn","n_pen_warn",r.pen_warn,false);
        field("damp_power_total","damp_power",r.damp_power,false);
        if(nested_output) diagnostics["n_track_reset"]=py::none();
        if(nested_output) diagnostics["n_global_path"]=py::none();
        field("n_geom_fd_fail","n_geom_fd_fail",r.geom_fail,false);
        field("geom_fd_row_max","geom_fd_row_max",r.geom_fd_row_max,false);
        if(nested_output) diagnostics["n_local_skip_far"]=py::none();
        if(nested_output) diagnostics["hyb_scalar"]=py::none();
        if(nested_output) diagnostics["hyb_batched"]=py::none();
        if(nested_output) diagnostics["hyb_ambiguous"]=py::none();
        if(nested_output) diagnostics["hyb_violation"]=py::none();
        field("n_deep_skip_fwd","n_deep_skip_fwd",r.deep_skip,false);
        field("deep_skip_max","deep_skip_max",r.deep_skip_max,false);
        if(nested_output) diagnostics["n_slave_eroded"]=py::none();
        if(nested_output) diagnostics["n_master_eroded"]=py::none();
        if(nested_output) diagnostics["n_bmaster_eroded"]=py::none();
        field("n_plate_slave_eroded","n_plate_slave_eroded",r.plate_eroded,false);
        object("_pair_rec_fwd","pairs_fwd",forward_pairs);
        object("_pair_rec_rev","pairs_rev",reverse_pairs);
        out["n_opp_deep"]=encode(r.opp_deep);
        out["n_opp_candidate_invalid"]=encode(r.opp_invalid);
        if(nested_output) out["diagnostics"]=diagnostics; else out["_acc"]=export_accumulator(r.acc);
        if(force_arrays) {
            out["force"]=nested_output ? completed_array(r.force) : copied_array(r.force);
            out["history_force"]=nested_output ? completed_array(r.history_force) : copied_array(r.history_force);
        }
        out["viz_pen"]=nested_output ? completed_array(r.viz_pen) : copied_array(r.viz_pen);
        out["viz_mask"]=nested_output ? completed_array(r.viz_mask) : copied_array(r.viz_mask);
        out["viz_reaction"]=nested_output ? completed_array(r.viz_reaction) : copied_array(r.viz_reaction);
        py::list dump;
        for(const auto& record:r.dump) {
            py::list row;
            row.append(record.reverse ? "rev" : "fwd");
            row.append(record.node); row.append(record.face); row.append(record.old_face);
            for(double value:record.values) row.append(value);
            row.append(record.fresh); row.append(record.previous_size);
            if(!record.reverse) {
                for(double value:record.forward_values) row.append(value);
                row.append(record.old_eroded ? py::object(py::bool_(*record.old_eroded)) : py::none());
                row.append(record.neighbor ? py::object(py::bool_(*record.neighbor)) : py::none());
                row.append(record.reset);
            }
            dump.append(py::tuple(row));
        }
        out["_dump_rows"]=p.dump ? py::object(dump) : py::none();

    } else out["_fric_smags"]=friction;
    ck::visit_cp_counters([&](const char* name,auto member) {
        cp[name]=py::cast(r.cp.*member);
    });
    cp["cert_boxes_max"]=py::cast(r.cp.cert_boxes_max);
    cp["gain_max"]=py::cast(r.cp.gain_max);
    fd["central"]=r.fd.central; fd["one_sided"]=r.fd.one_sided; fd["both_sided"]=r.fd.both_sided;
    out["cp"]=cp; out["fd"]=fd;
    // the per-birth record is a TOP-LEVEL rank-local output in every layout: inside
    // 'diagnostics' it would be dropped by the distributed layout and overwritten by the reduced evidence. Live calls of
    // a record run only; imppy/contact/record.py reads the (rows, width) arrays.
    auto rows=[](const std::vector<double>& values,size_t width) {
        if(values.size()%width) throw std::logic_error("contact record rows have a ragged width");
        py::array_t<double> a({py::ssize_t(values.size()/width),py::ssize_t(width)});
        if(!values.empty()) std::memcpy(a.mutable_data(),values.data(),values.size()*sizeof(double));
        return a;
    };
    if(p.record && !p.speculative) {
        py::dict record;
        record["admit"]=rows(r.record_admit,ck::RECORD_ADMIT); record["release"]=rows(r.record_release,ck::RECORD_RELEASE);
        record["reject"]=rows(r.record_reject,ck::RECORD_REJECT); record["flip"]=rows(r.record_flip,ck::RECORD_FLIP);
        record["pair"]=rows(r.record_pair,ck::RECORD_PAIR); record["count"]=rows(r.record_count,ck::RECORD_COUNT);
        record["fselect"]=rows(r.record_fselect,ck::RECORD_FSELECT);         // the forward witness
        record["fcensus"]=rows(r.record_fcensus,ck::RECORD_FCENSUS);
        record["frelease"]=rows(r.record_frelease,ck::RECORD_FRELEASE);
        out["_record"]=record;
    }
    return out;
}
// One validator serves mutable/raw requests and explicit immutable snapshots.
ck::SlaveFaceShares parse_face_shares(py::handle object) {
    auto row=object.cast<py::tuple>();
    if(row.size()<3) throw py::value_error("invalid contact face-share tuple");
    ck::SlaveFaceShares out{numeric_vector<ck::Node>(row[0]),numeric_vector<ck::Node>(row[1]),numeric_vector<double>(row[2])};
    if(out.vertices.size()!=out.faces.size() || out.vertices.size()!=out.values.size())
        throw py::value_error("invalid contact face-share layout");
    if(row.size()>=7 && !row[3].is_none()) {
        auto normals=py::array_t<double,py::array::c_style | py::array::forcecast>::ensure(row[3]);
        if(!normals || normals.ndim()!=2 || normals.shape(1)!=3 || size_t(normals.shape(0))!=out.values.size())
            throw py::value_error("invalid contact entry normals");
        out.normals=input_copy<double>(normals);
        out.node_ptr=numeric_vector<ck::Node>(row[4]); out.node_entries=numeric_vector<ck::Node>(row[5]);
        out.oriented=topology_integer_vector<unsigned char>(row[6],true);
        for(auto flag:out.oriented) if(flag>1)
            throw py::value_error("contact orientation flags must be zero or one");
        if(out.node_entries.size()!=out.values.size() || out.oriented.size()!=out.values.size() || out.node_ptr.empty()
           || out.node_ptr.front()!=0 || size_t(out.node_ptr.back())!=out.values.size())
            throw py::value_error("invalid contact entry table layout");
        ck::validate_entry_csr(out.node_ptr.data(),out.node_ptr.size(),out.node_entries.data(),out.values.size());
        out.normals_present=true;
        if(row.size()>=9 && !row[7].is_none()) {
            out.loop_ptr=numeric_vector<ck::Node>(row[7]); out.signs=numeric_vector<signed char>(row[8]);
            if(out.signs.size()!=out.values.size()) throw py::value_error("invalid contact entry loops");
            ck::validate_entry_loops(out.loop_ptr.data(),out.loop_ptr.size(),out.faces.data(),out.signs.data(),
                                     out.values.size());
            out.loops_present=true;
        }
    }
    return out;
}
struct NativeSlaveFaceShares {
    std::shared_ptr<const ck::SlaveFaceShares> value;
    explicit NativeSlaveFaceShares(py::tuple source)
        :value(std::make_shared<const ck::SlaveFaceShares>(parse_face_shares(source))) {}
};
// Borrowed buffers are kept alive by the preparation dictionary for this call.
struct PreparationArrays {
    std::vector<InputArray> arrays;
    ck::ContactPreparationInputs input;
    explicit PreparationArrays(py::dict source,size_t nodes) {
        auto field=[&](const char* key,int dimensions,py::ssize_t size) -> const double* {
            if(source[key].is_none()) return nullptr;
            auto array=source[key].cast<InputArray>();
            if(array.ndim()!=dimensions || (size>=0 && array.size()!=size) ||
               (dimensions==2 && array.shape(1)!=3)) throw py::value_error(std::string("invalid contact preparation field: ")+key);
            align_borrowed(array); arrays.push_back(array); return array.data();
        };
        input.reference=field("reference",2,3*nodes);
        input.displacement=field("displacement",1,3*nodes);
        input.coordinates=field("coordinates",2,3*nodes);
        input.increment=field("increment",2,3*nodes);
        if(!input.reference || !input.displacement) throw py::value_error("contact preparation requires reference and displacement");
        input.bullet_vertices=numeric_vector<ck::Node>(source["bullet_vertices"]);
        input.supplied_bounds=!source["bounds"].is_none();
        if(input.supplied_bounds) {
            auto bounds=source["bounds"].cast<InputArray>();
            if(bounds.ndim()!=2 || bounds.shape(0)!=2 || bounds.shape(1)!=3) throw py::value_error("invalid contact preparation bounds");
            std::memcpy(input.bounds.data(),bounds.data(),6*sizeof(double));
        }
        input.endpoint=source["endpoint"].cast<bool>(); input.book_damping=source["book_damping"].cast<bool>();
        input.min_work=source["min_work"].cast<double>(); input.injection_energy=source["injection_energy"].cast<double>();
        input.injection_events=source["injection_events"].cast<ck::Node>();
        input.activity_threshold=source["threshold"].cast<double>();
        input.mutable_cells=!source["cells"].is_none();
        // Entry tables carry reference tributary shares, outward orientation
        // and loop/frame support independently of cell mutability. The
        // surface.ShareTable tuple is (vertex, face, share, normals (E,3)|None,
        // node_ptr, node_entries, oriented, loop_ptr, signs); the parser also
        // accepts shorter tuples but cannot manufacture missing orientation.
        const auto shares=[](py::handle object,ck::SlaveFaceShares& raw,std::shared_ptr<const ck::SlaveFaceShares>& fixed) {
            if(py::isinstance<NativeSlaveFaceShares>(object)) fixed=object.cast<const NativeSlaveFaceShares&>().value;
            else raw=parse_face_shares(object);
        };
        shares(source["plate_shares"],input.plate_shares,input.immutable_plate_shares);
        shares(source["bullet_shares"],input.bullet_shares,input.immutable_bullet_shares);
        if(input.mutable_cells) {
            input.cells=field("cells",1,-1); input.cell_count=arrays.back().size();
            input.plate_owners=numeric_vector<ck::Node>(source["plate_owners"]);
            input.bullet_owners=numeric_vector<ck::Node>(source["bullet_owners"]);
            input.surface_owners=numeric_vector<ck::Node>(source["surface_owners"]);
            // (nodes, areas) of the retained orphan slaves; an absent or None entry is none retained
            auto retained=[&](const char* key) {
                ck::SlaveFaceShares out;
                if(!source.contains(key) || source[key].is_none()) return out;
                auto row=source[key].cast<py::tuple>();
                out.vertices=numeric_vector<ck::Node>(row[0]); out.values=numeric_vector<double>(row[1]);
                if(out.values.size()!=out.vertices.size()) throw py::value_error("invalid retained contact slave layout");
                out.faces.resize(out.vertices.size());
                for(size_t i=0;i<out.faces.size();++i) out.faces[i]=ck::Node(i);
                return out;
            };
            input.plate_retained=retained("plate_retained"); input.bullet_retained=retained("bullet_retained");
            // the deletion lane's cells; absent or None: the lane is not evaluated
            if(source.contains("deletion") && !source["deletion"].is_none()) {
                auto d=source["deletion"].cast<py::dict>();
                input.deletion=true;
                input.deletion_offsets=numeric_vector<ck::Node>(d["offsets"]);
                input.deletion_vertices=numeric_vector<ck::Node>(d["vertices"]);
                input.deletion_body=numeric_vector<ck::Node>(d["body"]);
                input.deletion_node_body=numeric_vector<ck::Node>(d["node_body"]);
                input.deletion_deleted=numeric_vector<ck::Node>(d["deleted"]);
                check_deletion_inputs(input.deletion_offsets,input.deletion_vertices,input.deletion_body,
                                      input.deletion_node_body,input.deletion_deleted,input.cell_count,nodes);
            }
        }
        input.dot=double_dot;
    }
};
// Borrow exact output storage; implicit conversions would publish into a temporary.
struct ContactOutputs {
    std::array<py::array,2> arrays;
    py::ssize_t size;
    static py::array borrow(py::handle value) {
        if(!py::isinstance<py::array>(value))
            throw py::value_error("contact force outputs must be NumPy arrays");
        return py::reinterpret_borrow<py::array>(value);
    }
    ContactOutputs(py::dict parameters,py::ssize_t count)
        :arrays{borrow(parameters["force_out"]),borrow(parameters["history_force_out"])},size(count) {
        pointers();
    }
    std::array<double*,2> pointers() const {
        std::array<double*,2> result;
        for(size_t i=0;i<arrays.size();++i) {
            const auto& array=arrays[i];
            auto* raw=reinterpret_cast<PyArrayObject*>(array.ptr());
            if(PyArray_TYPE(raw)!=NPY_DOUBLE || !PyArray_ISNOTSWAPPED(raw) ||
               !PyArray_ISCARRAY(raw) || array.ndim()!=1 || array.size()!=size)
                throw py::value_error("contact force outputs must be writable, aligned, C-contiguous native float64 arrays of size 3*n");
            result[i]=static_cast<double*>(PyArray_DATA(raw));
        }
        const auto a=reinterpret_cast<std::uintptr_t>(result[0]);
        const auto b=reinterpret_cast<std::uintptr_t>(result[1]);
        if(size && (a<b ? b-a : a-b)<size_t(size)*sizeof(double))
            throw py::value_error("contact force output buffers must not overlap");
        return result;
    }
    void publish(const ck::ContactResult& result) const {
        // Recheck after the GIL-released calculation, before either write.
        const auto targets=pointers();
        const std::vector<double>* values[]={&result.force,&result.history_force};
        for(const auto* value:values)
            if(!value->empty() && value->size()!=size_t(size))
                throw std::logic_error("completed contact force size disagrees with its outputs");
        for(size_t i=0;i<arrays.size();++i) if(size) {
            if(values[i]->empty()) std::fill_n(targets[i],size,0.);
            else std::memcpy(targets[i],values[i]->data(),size_t(size)*sizeof(double));
        }
    }
};
// Serial transaction boundary; producer: imppy/contact/operator.py evaluate,
// wrapper: imppy/contact/law.py evaluate_local. Floating arrays are aligned
// binary64; index arrays are exact integer topology IDs, validated on import.
// coordinates/displacement: C-contiguous (n,3) vertex rows. velocity: flat
// (3n) component-major blocks. mass: flat, at least n nodal values.
// Each request requires reverse/physical booleans, areas (n) reference
// reporting measures, nodes/selected candidates and neighbor_offsets/indices
// CSR. Forward search supplies search=(arrays, policy, tracked); reverse
// search supplies reverse_search={arrays, parameters, slaves, bullet_vertices,
// h_min, hysteresis, topk, filter, reset, membership}. Reverse requests also
// carry master_active, z_threshold, bounds_min/max, activity (or None) and
// activity_threshold. Nodal requests carry face_stiffness, node_K/node_A/
// node_tau (node-indexed), nodal_volume and volume_activity (or None).
// Optional topology/feature_topology+indices or feature_fields+loops+stars
// supply certified feature support.
// parameters requires kn/cn/kt/cap/mu/tau, dt/time/grace/h/pen_warn/cbrt_eps/
// step, use_tau/spring_only/speculative/geometry/fric_debug/viz/dump and
// threads/reduction_block. Nodal admission additionally requires kn_mode=3,
// positive penalty_multiplier and overlap_offset=true (kn=1, cn=0, cap=inf, use_tau=false).
// Per-point area carries K_n [N/m], not the reported tributary area [m^2].
// Optional preparation owns endpoint/activity tables; published controls
// output schema, native_trackers keeps tracker custody native, record enables
// row capture, and force_out/history_force_out must be writable disjoint
// binary64 arrays of 3n values supplied together.
// Result: force/history_force (omitted with direct outputs), viz_pen/mask/
// reaction, cp/fd counters, owner/membership/search evidence, warnings,
// recall_warned and optional _record/endpoint. published=true exports named
// diagnostics; otherwise flat accumulator keys are retained. Without a
// persistent store state is returned; with one, native history publishes only
// after validation, execution and result export succeed. Retained arrays stay
// alive across released-GIL work; this entry performs no MPI communication.
py::dict contact_step(py::handle state,py::list requests,py::dict parameters,
                      InputArray coords,InputArray velocity,InputArray du,InputArray mass,
                      NativeHistoryStore* persistent) {
    // Boundary timing includes validation and the transactional history copy.
    auto clock=std::chrono::steady_clock::now();
    if(persistent) persistent->require_idle();
    const bool native_trackers=parameters.contains("native_trackers") && parameters["native_trackers"].cast<bool>();
    if(coords.ndim()!=2 || coords.shape(1)!=3 || du.ndim()!=2 || du.shape(0)!=coords.shape(0) || du.shape(1)!=3)
        throw py::value_error("contact coordinates/displacements must have shape (n,3)");
    auto n=coords.shape(0);
    if(velocity.ndim()!=1 || velocity.size()!=3*n || mass.ndim()!=1 || mass.size()<n)
        throw py::value_error("invalid contact velocity/mass layout");
    align_borrowed(coords); align_borrowed(velocity); align_borrowed(du); align_borrowed(mass);
    const bool direct=parameters.contains("force_out");
    if(direct!=parameters.contains("history_force_out"))
        throw py::value_error("contact force outputs must be supplied together");
    std::optional<ContactOutputs> outputs;
    if(direct) outputs.emplace(parameters,3*n);
    NativeHistoryLease lease(persistent);
    ck::ContactHistory history;
    std::optional<ck::HistoryStaging> staging;
    if(persistent) staging.emplace(history,persistent->history_scratch,persistent->history);
    else history=import_history(state);
    if(persistent && !native_trackers) import_tracker(state,history);
    auto charge=[&](int slot) {
        if(!persistent) return;
        const auto now=std::chrono::steady_clock::now();
        persistent->step_clocks[slot]+=std::chrono::duration<double>(now-clock).count(); clock=now;
    };
    auto p=import_parameters(parameters);
    if(!std::isfinite(p.dt) || p.dt<=0 || !std::isfinite(p.time))
        throw py::value_error("contact execution requires finite time and a positive finite increment");
    if(p.threads<1 || p.reduction_block<1)
        throw py::value_error("contact thread and reduction block sizes must be positive");
    std::optional<PreparationArrays> preparation;
    if(parameters.contains("preparation")) preparation.emplace(parameters["preparation"].cast<py::dict>(),n);
    std::vector<py::array> retained;
    std::vector<ck::OperatorDirection> directions;
    std::vector<std::shared_ptr<ForwardArrays>> search_inputs;
    std::vector<std::unique_ptr<ck::ForwardSelection>> tracked_inputs;
    for(auto object:requests) {
        auto request=py::cast<py::dict>(object);
        ck::OperatorDirection direction; direction.law=import_direction(request,retained);
        if(request.contains("feature_topology") && request.contains("feature_fields"))
            throw py::value_error("contact feature topology and fields are mutually exclusive");
        if(request.contains("feature_topology")) {
            direction.feature_topology=request["feature_topology"].cast<std::shared_ptr<ck::FeatureTopology>>();
            direction.feature_indices=numeric_vector<ck::Node>(request["feature_indices"]);
        }
        if(request.contains("feature_fields")) {
            auto fields=InputArray::ensure(request["feature_fields"]);
            direction.features.loops=request["feature_loops"].cast<std::vector<ck::FeatureLoop>>();
            direction.features.stars=request["feature_stars"].cast<std::vector<std::vector<ck::FeatureLoop>>>();
            const auto count=direction.features.loops.size();
            if(!fields || fields.ndim()!=3 || fields.shape(0)!=py::ssize_t(count) || fields.shape(1)!=4 || fields.shape(2)!=16)
                throw py::value_error("invalid contact feature evidence layout");
            direction.features.fields.resize(count);
            for(size_t f=0;f<count;++f) for(int j=0;j<4;++j)
                std::memcpy(direction.features.fields[f][j].data(),reinterpret_cast<const char*>(fields.data())+(64*f+16*j)*sizeof(double),16*sizeof(double));
        }
        if(request.contains("reverse_search")) {
            auto source=request["reverse_search"].cast<py::dict>();
            search_inputs.push_back(import_forward_arrays(source["arrays"].cast<py::dict>(),source["parameters"].cast<py::dict>(),&history));
            ck::ReverseInput in;
            in.owner=*forward_owner_input(*search_inputs.back()); in.certificate=*forward_certificate_input(*search_inputs.back());
            in.slaves=numeric_vector<ck::Node>(source["slaves"]); in.bullet_vertices=numeric_vector<ck::Node>(source["bullet_vertices"]);
            in.policy={source["h_min"].cast<double>(),source["hysteresis"].cast<double>(),source["topk"].cast<int>()};
            in.filter=source["filter"].cast<std::array<ck::Node,3>>(); in.reset=source["reset"].cast<bool>();
            if(source.contains("membership") && !source["membership"].is_none()) {
                // the master body's live cells: 8 vertex ids per cell (-1 padded), the corner counts
                auto cells=source["membership"].cast<py::tuple>();
                ck::MembershipCells m; m.vertices=numeric_vector<std::int64_t>(cells[0]); m.nvert=numeric_vector<int>(cells[1]);
                m.refs=numeric_vector<double>(cells[2]);     // the cells' reference scales (validity certificates)
                in.membership=std::move(m);
            }
            direction.reverse=std::move(in);
        }
        if(request.contains("search")) {
            auto search=request["search"].cast<py::tuple>();
            auto arrays=search[0].cast<py::dict>();
            if(arrays.contains("history") && (!persistent || &arrays["history"].cast<NativeHistoryStore&>()!=persistent))
                throw py::value_error("contact search and law must share history authority");
            search_inputs.push_back(import_forward_arrays(arrays,search[1].cast<py::dict>(),
                                                         arrays.contains("history") ? &history : nullptr));
            direction.search=forward_input(*search_inputs.back());
            direction.owner=forward_owner_input(*search_inputs.back());
            direction.certificate=forward_certificate_input(*search_inputs.back());
            if(!search[2].is_none()) {
                if(py::isinstance<ck::ForwardSelection>(search[2])) direction.tracked=&search[2].cast<const ck::ForwardSelection&>();
                else {
                    auto tracked=std::make_unique<ck::ForwardSelection>();
                    auto source=search[2];
                    tracked->nodes=source.attr("nodes").cast<std::vector<ck::Node>>();
                    auto selected=source.attr("selected").cast<py::dict>();
                    for(auto c:import_candidates(selected,source.attr("nodes"),false)) tracked->set(std::move(c));
                    const char* keys[]={"n_slave_eroded","n_track_reset","n_local_skip_far","n_hyb_scalar",
                        "n_hyb_batched","n_hyb_ambiguous","n_hyb_violation"};
                    for(size_t i=0;i<7;++i) tracked->counts[i]=source.attr(keys[i]).cast<ck::Node>();
                    direction.tracked=tracked.get(); tracked_inputs.push_back(std::move(tracked));
                }
            }
        }
        directions.push_back(std::move(direction));
    }
    ck::OperatorResult result;
    charge(0);
    {
        py::gil_scoped_release release;
        result=ck::evaluate_operator(history,p,coords.data(),velocity.data(),du.data(),mass.data(),n,directions,
                                    persistent ? &persistent->workspace : nullptr,
                                    preparation ? &preparation->input : nullptr);
    }
    charge(1);
    if(!result.exposed_requests.empty()) {
        py::list requests;
        for(const auto& row:result.exposed_requests) requests.append(py::make_tuple(row.first,row.second));
        py::dict out;out["exposed_requests"]=requests;out["exposed_active"]=py::cast(result.exposed_active);return out;
    }
    auto out=export_result(result.law,p,parameters.contains("published") && parameters["published"].cast<bool>()
                           ? ResultLayout::nested_local : ResultLayout::flat_local,!direct);
    out["warnings"]=py::cast(result.warnings);
    out["recall_warned"]=result.recall_warned;
    if(result.endpoint) {
        const auto& e=*result.endpoint;
        out["endpoint"]=py::make_tuple(e.work,e.scale,e.min_work,e.injection_events,e.injection_energy);
    }
    out["forward_counts"]=result.searched ? py::cast(result.forward_counts) : py::none();
    out["forward_query"]=result.searched ? py::cast(result.forward_query) : py::none();
    out["rim"]=py::make_tuple(py::cast(result.law.rim_forward),py::cast(result.law.rim_reverse));   // (rim rule)
    out["rim_masked"]=py::make_tuple(py::cast(result.rim_masked_forward),py::cast(result.rim_masked_reverse));
    out["forward_owner"]=py::none();
    out["reverse_owner"]=py::none();
    out["forward_reserve"]=result.forward_owner ? py::object(contact_bridge::reserve_block(*result.forward_owner)) : py::none();
    out["reverse_reserve"]=result.reverse_owner ? py::object(contact_bridge::reserve_block(*result.reverse_owner)) : py::none();
    out["membership"]=result.membership ? py::cast(*result.membership) : py::none();
    out["inside_nearest"]=result.inside_nearest ? py::cast(*result.inside_nearest) : py::none();
    out["membership_classified"]=result.membership_classified ? py::cast(*result.membership_classified) : py::none();
    // joined to the top-level record of a live witness call
    if(out.contains("_record")) {
        auto rows=[](const std::vector<double>& values,size_t width) {
            if(values.size()%width) throw std::logic_error("selection witness rows have a ragged width");
            py::array_t<double> a({py::ssize_t(values.size()/width),py::ssize_t(width)});
            if(!values.empty()) std::memcpy(a.mutable_data(),values.data(),values.size()*sizeof(double));
            return a;
        };
        py::dict record=out["_record"].cast<py::dict>();
        record["select"]=rows(result.witness_select,ck::WITNESS_SELECT); record["lane"]=rows(result.witness_lane,ck::WITNESS_LANE);
        record["motion"]=rows(result.witness_motion,ck::WITNESS_MOTION); record["sel"]=rows(result.witness_sel,ck::WITNESS_SEL);
        record["active"]=rows(result.witness_active,1); record["query"]=rows(result.witness_query,ck::WITNESS_QUERY);
    }
    out["membership_outcome"]=py::make_tuple(result.law.membership_outcome[0],result.law.membership_outcome[1],
                                             result.law.membership_outcome[2],result.law.membership_flip_max);
    if(result.reverse_owner) {
        const auto& e=*result.reverse_owner; py::dict counts;
        const char* keys[]={"inverted","undecided","degenerate_el","folded","degenerate","disagreement"};
        for(size_t i=0;i<e.validity.size();++i) counts[keys[i]]=e.validity[i];
        out["reverse_owner"]=py::make_tuple(e.eroded,e.gross_flip,counts,result.reverse_filter,result.reverse_active);
    }
    if(result.forward_owner) {
        const auto& e=*result.forward_owner;
        py::dict counts;
        const char* keys[]={"inverted","undecided","degenerate_el","folded","degenerate","disagreement"};
        for(size_t i=0;i<e.validity.size();++i) counts[keys[i]]=e.validity[i];
        out["forward_owner"]=py::make_tuple(e.eroded,e.gross_flip,counts);
    }
    // Reuse the diagnostic schema, without publishing passive search counts
    // to the selected role's closest-point statistics.
    py::dict cp;
    ck::visit_cp_counters([&](const char* name,auto member) {
        cp[name]=py::cast(result.passive_search.*member);
    });
    cp["cert_boxes_max"]=py::cast(result.passive_search.cert_boxes_max);
    out["passive_forward_cp"]=cp;
    if(persistent) {
        // Both dense trackers and sparse channels remain native. Explicit
        // Python views materialize detached arrays only when requested.
        if(!native_trackers) {
            out["tracker"]=history.has_tracker ? py::object(copied_array(history.tracker)) : py::none();
            py::array_t<double> xi({py::ssize_t(history.xieta.size()),py::ssize_t(2)});
            for(size_t i=0;i<history.xieta.size();++i)
                std::copy(history.xieta[i].begin(),history.xieta[i].end(),xi.mutable_data()+2*i);
            out["xieta"]=history.has_tracker ? py::object(xi) : py::none();
        }
        charge(2);
        ck::visit_history(history,[](const char*,auto& channel) { channel.compact(); });
    } else out["state"]=export_history(history);
    // Export and compaction can throw. Publish neither solver field until both
    // have finished; only nonthrowing history transfer follows the field writes.
    static_assert(std::is_nothrow_swappable_v<ck::ContactHistory>);
    if(outputs) outputs->publish(result.law);
    if(persistent) {
        staging->publish(persistent->history); ++persistent->generation; ++persistent->step_calls;
        charge(3);
    }
    return out;
}
void bind_state(py::module_& m) {
    if(_import_array()<0) throw py::error_already_set();
    auto descriptor=py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_DOUBLE)));
    if(!descriptor) throw py::error_already_set();
#if NPY_ABI_VERSION >= 0x02000000
    double_dot=PyDataType_GetArrFuncs(reinterpret_cast<PyArray_Descr*>(descriptor.ptr()))->dotfunc;
#else
    double_dot=reinterpret_cast<PyArray_Descr*>(descriptor.ptr())->f->dotfunc;
#endif
    if(!double_dot) throw std::runtime_error("NumPy double dot backend is unavailable");
    py::register_exception<ck::NonfiniteContactDisplacement>(m,"NonfiniteContactDisplacement",PyExc_FloatingPointError);
    py::class_<NativeNodalVolumeScale>(m,"NodalVolumeScale")
        .def(py::init<py::dict>(),py::arg("volume"));
    py::class_<NativeSlaveFaceShares>(m,"SlaveFaceShares")
        .def(py::init<py::tuple>(),py::arg("table"));
    py::class_<NativeHistoryStore>(m,"NativeHistoryStore")
        .def(py::init<py::handle,py::object>())
        .def_readonly("generation",&NativeHistoryStore::generation)
        .def_readonly("exports",&NativeHistoryStore::exports)
        .def_readonly("imports",&NativeHistoryStore::imports)
        .def_readonly("tracker_exports",&NativeHistoryStore::tracker_exports)
        .def_readonly("tracker_imports",&NativeHistoryStore::tracker_imports)
        .def_readonly("endpoint_exports",&NativeHistoryStore::endpoint_exports)
        .def_readonly("endpoint_imports",&NativeHistoryStore::endpoint_imports)
        .def_property_readonly("has_tracker",[](const NativeHistoryStore& store) {
            store.require_idle(); return store.history.has_tracker;
        })
        .def_property_readonly("has_tracked",[](const NativeHistoryStore& store) {
            store.require_idle();
            return ck::has_tracked(store.history);
        })
        .def("tracked",[](NativeHistoryStore& store,py::object nodes) {
            NativeHistoryLease lease(&store);
            auto selected=nodes.is_none() ? std::vector<ck::Node>{} : numeric_vector<ck::Node>(nodes);
            const bool all=nodes.is_none();
            py::gil_scoped_release release;
            return ck::tracked_pairs(store.history,all ? nullptr : &selected);
        },py::arg("nodes")=py::none())
        .def("reset_tracker",[](NativeHistoryStore& store) {
            NativeHistoryLease lease(&store);
            ck::reset_tracker(store.history);
            ++store.generation;
        })
        .def("remap",[](NativeHistoryStore& store,py::dict node_map,py::dict face_map,py::object count_value) {
            NativeHistoryLease lease(&store);
            const auto boolean=[](py::handle value) { return PyBool_Check(value.ptr()) || PyArray_IsScalar(value.ptr(),Bool); };
            if(boolean(count_value)) throw py::value_error("contact node count must be an integer, not bool");
            for(const auto& mapping:{node_map,face_map}) for(const auto& item:mapping)
                if(boolean(item.first) || boolean(item.second))
                    throw py::value_error("contact identities must be integers, not bool");
            const auto nodes=node_map.cast<ck::IndexMap>(),faces=face_map.cast<ck::IndexMap>();
            const auto count=count_value.cast<int64_t>();
            if(count < -1) throw py::value_error("invalid contact node count");
            for(const auto* mapping:{&nodes,&faces}) {
                std::set<ck::Node> targets;
                for(const auto& [old_node,new_node]:*mapping) {
                    if(old_node<0 || new_node<0 || !targets.insert(new_node).second)
                        throw py::value_error("contact maps must be nonnegative and injective");
                    if(count>=0 && ((mapping==&nodes && new_node>=count) ||
                       (mapping==&faces && new_node>std::numeric_limits<int32_t>::max())))
                        throw py::value_error("contact dense map target out of range");
                }
            }
            auto staged=store.history;
            try {
                py::gil_scoped_release release;
                ck::remap_history(staged,nodes,faces);
                if(count>=0) ck::remap_trackers(staged,nodes,faces,size_t(count));
            } catch(const std::out_of_range& error) { throw py::key_error(error.what()); }
            store.history=std::move(staged); ++store.generation;
        },py::arg("nodes"),py::arg("faces"),py::arg("count")=-1)
        .def_property_readonly("workspace_allocations",[](const NativeHistoryStore& store) {
            store.require_idle(); return store.workspace.allocations;
        })
        .def_property_readonly("step_timing",[](const NativeHistoryStore& store) {
            store.require_idle();
            py::dict out; out["calls"]=store.step_calls;
            const char* names[]={"imports","operator","export","commit"};
            for(int i=0;i<4;++i) out[names[i]]=store.step_clocks[i];
            const char* stages[]={"preparation","owner","search","law","endpoint","owner_geometry","owner_cells_tally","owner_faces",
                                  "owner_bind","owner_select","owner_cells_verify","unused"};
            for(int i=0;i<12;++i) out[stages[i]]=store.workspace.clocks[i];
            return out;
        })
        .def_property_readonly("certificate_cache",[](const NativeHistoryStore& store) {
            store.require_idle();
            const auto& c=store.workspace.certificates;
            py::dict out; out["reused"]=c.reused; out["recertified"]=c.recertified; out["resets"]=c.resets;
            out["nonreusable"]=c.nonreusable;
            out["faces_reused"]=c.faces_reused; out["faces_recertified"]=c.faces_recertified;
            out["last_owners"]=c.last_owners; out["last_footprint"]=c.last_footprint;
            out["entries"]=c.entries.size(); out["identity"]=c.identity; return out;
        })
        .def("clone",[](const NativeHistoryStore& store) { return store; })
        .def("channel",&NativeHistoryStore::channel)
        .def("keys",&NativeHistoryStore::keys)
        .def("size",&NativeHistoryStore::size)
        .def("update_channels",&NativeHistoryStore::update_channels)
        .def("support",[](NativeHistoryStore& store) {
            NativeHistoryLease lease(&store);
            py::gil_scoped_release release; return ck::history_support(store.history);
        })
        // node ids and the stored length (for the caller's 3 n layout check) only: the forward query's history
        // mask never exports the damping endpoint array
        .def("damped_nodes",[](NativeHistoryStore& store) {
            NativeHistoryLease lease(&store);
            py::gil_scoped_release release;
            const size_t size=store.history.previous_damping ? store.history.previous_damping->size() : 0;
            return std::make_pair(ck::damped_support(store.history),size);
        });
    m.def("contact_step",&contact_step,py::arg("state"),py::arg("requests"),py::arg("parameters"),
          py::arg("coordinates"),py::arg("velocity"),py::arg("displacement"),py::arg("mass"),
          py::arg("persistent")=nullptr);
    // Debug entry point, not called by the solver: the deletion criterion
    // alone (ContactExecution::deletion_probe; nts.py deletion_release).
    // face -2 means no stored face. Returns (lane, part): part 0 none,
    // 1 delayed, 2 undecided, 3 firm, 4 unevaluated (missing previous point or nonfinite current/previous coordinate).
    m.def("deletion_release_probe",[](py::dict cells,py::array_t<double,py::array::c_style|py::array::forcecast> activity,
                                      py::array_t<double,py::array::c_style|py::array::forcecast> previous,
                                      py::array_t<double,py::array::c_style|py::array::forcecast> current,
                                      ck::Node node,int lane,ck::Node face) {
        auto offsets=numeric_vector<ck::Node>(cells["offsets"]),vertices=numeric_vector<ck::Node>(cells["vertices"]);
        auto body=numeric_vector<ck::Node>(cells["body"]),node_body=numeric_vector<ck::Node>(cells["node_body"]);
        auto deleted=numeric_vector<ck::Node>(cells["deleted"]);
        auto act=numeric_vector<double>(activity);    // the coordinates any shape, read as 3 n (row-major)
        auto prev=input_copy<double>(previous),cur=input_copy<double>(current);
        const size_t nodes=cur.size()/3,n_el=act.size();
        // an EMPTY x_(n-1): no previous coordinates (the run's first evaluation; the 'unevaluated' answers)
        if(cur.size()!=3*nodes || (!prev.empty() && prev.size()!=cur.size()) || node<0 || size_t(node)>=nodes)
            throw py::value_error("invalid deletion probe coordinates");
        check_deletion_inputs(offsets,vertices,body,node_body,deleted,n_el,nodes);
        ck::ContactHistory history;
        if(!prev.empty()) history.previous_coordinates=prev;
        if(face!=-2) history.face.set(node,face);
        ck::ContactParameters parameters;
        ck::ContactExecution engine(history,parameters,cur.data(),nullptr,nullptr,nullptr,nodes,true);
        ck::DeletionView view; view.valid=true; view.n_el=n_el;
        view.offsets=offsets.data(); view.vertices=vertices.data(); view.body=body.data();
        view.node_body=node_body.data(); view.activity=act.data();
        view.deleted.assign(n_el,0);
        for(auto c:deleted) view.deleted[size_t(c)]=1;
        engine.deletion_view(std::move(view));
        int part=0; const int out=engine.deletion_probe(node,lane,part);
        return py::make_tuple(out,part);
    },py::arg("cells"),py::arg("activity"),py::arg("previous"),py::arg("current"),py::arg("node"),py::arg("lane"),
      py::arg("face"));
    m.def("membership_classify_cells",[](py::array_t<double,py::array::c_style|py::array::forcecast> points,
                                         py::array_t<double,py::array::c_style|py::array::forcecast> corners,
                                         bool certify_inside) {
        if(points.ndim()!=2 || points.shape(1)!=3 || corners.ndim()!=3 || corners.shape(2)!=3 || corners.shape(0)!=points.shape(0))
            throw py::value_error("membership_classify_cells: points (m, 3) and corners (m, n, 3)");
        const py::ssize_t m_=points.shape(0),n=corners.shape(1);
        if(n!=4 && n!=6 && n!=8)
            throw py::value_error("membership: a master cell has neither 4, 6 nor 8 corners");
        py::array_t<std::int64_t> codes(m_),boxes(m_),causes(m_);
        align_borrowed(points); align_borrowed(corners);
        auto P=points.unchecked<2>(); auto C=corners.unchecked<3>();
        auto co=codes.mutable_unchecked<1>(); auto bo=boxes.mutable_unchecked<1>(); auto ca=causes.mutable_unchecked<1>();
        for(py::ssize_t i=0;i<m_;++i) {
            std::vector<ck::MV3> cell(static_cast<size_t>(n));
            for(py::ssize_t a=0;a<n;++a) cell[size_t(a)]={C(i,a,0),C(i,a,1),C(i,a,2)};
            const double p[3]={P(i,0),P(i,1),P(i,2)};
            const auto answer=ck::membership_classify_cell(p,cell,certify_inside);
            co(i)=answer.code; bo(i)=answer.boxes; ca(i)=answer.cause;
        }
        return py::make_tuple(codes,boxes,causes);
    },py::arg("points"),py::arg("corners"),py::kw_only(),py::arg("certify_inside")=true);
    // Debug body-membership entry point; not called by the solver. Returns
    // point codes and MasterCells.classify counters: inside/outside/indeterminate,
    // three cause counts, invalid cells, maximum boxes and total boxes.
    m.def("membership_classify_body",[](py::array_t<double,py::array::c_style|py::array::forcecast> coordinates,
                                        py::array_t<std::int64_t,py::array::c_style|py::array::forcecast> vertices,
                                        py::array_t<int,py::array::c_style|py::array::forcecast> nvert,
                                        py::array_t<double,py::array::c_style|py::array::forcecast> refs,
                                        py::array_t<double,py::array::c_style|py::array::forcecast> points,bool count) {
        if(coordinates.ndim()!=2 || coordinates.shape(1)!=3 || vertices.ndim()!=2 || vertices.shape(1)!=8 ||
           nvert.ndim()!=1 || refs.ndim()!=1 || nvert.shape(0)!=vertices.shape(0) || refs.shape(0)!=vertices.shape(0) ||
           points.ndim()!=2 || points.shape(1)!=3)
            throw py::value_error("membership_classify_body: coordinates (n, 3), vertices (k, 8), nvert (k), refs (k), points (m, 3)");
        ck::MembershipCells cells;
        cells.vertices=input_copy<std::int64_t>(vertices);
        cells.nvert=input_copy<int>(nvert);
        cells.refs=input_copy<double>(refs);
        align_borrowed(coordinates); align_borrowed(points);
        const ck::MembershipIndex index(cells,coordinates.data(),size_t(coordinates.shape(0)));
        const py::ssize_t m_=points.shape(0);
        py::array_t<std::int64_t> codes(m_);
        auto co=codes.mutable_unchecked<1>(); auto P=points.unchecked<2>();
        for(py::ssize_t i=0;i<m_;++i) { const double p[3]={P(i,0),P(i,1),P(i,2)}; co(i)=index.classify(p,count); }
        const std::array<std::int64_t,9> counters{index.classified[0],index.classified[1],index.classified[2],
            index.indeterminate_cause[0],index.indeterminate_cause[1],index.indeterminate_cause[2],index.invalid_cells,
            index.boxes_max,index.boxes_total};
        return py::make_tuple(codes,py::cast(counters));
    },py::arg("coordinates"),py::arg("vertices"),py::arg("nvert"),py::arg("refs"),py::arg("points"),py::arg("count")=true);
    py::class_<ck::ContactHistory>(m,"ContactHistoryImage")
        .def(py::init([](py::handle state) { return import_history(state); }))
        .def("unpack",&export_history);
}
}
