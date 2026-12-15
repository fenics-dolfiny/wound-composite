// Runtime-only history transaction adapter. Other native runtime frontends
// share one persistent state authority without exporting Python dictionaries.
#pragma once
#include "execution.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <memory>
namespace contact_bridge {
struct HistoryTransaction {
    ck::ContactHistory history;
    virtual ~HistoryTransaction()=default;
    virtual void prepare()=0;
    virtual void publish()=0;
};
std::unique_ptr<HistoryTransaction> begin_history_transaction(pybind11::handle);
ck::ContactParameters import_parameters(pybind11::dict);
// Layout selection changes packaging only: local flat fields, nested local
// diagnostics, or the distributed flat subset. All three are active interfaces.
enum class ResultLayout { flat_local, nested_local, flat_distributed };
// Transfer a completed, detached allocation. Never use with live history or
// controller-owned buffers. Both capsule construction and destruction hold GIL.
template<class T> pybind11::array_t<T> completed_array(std::vector<T>& values) {
    if(values.empty()) return pybind11::array_t<T>(0);
    auto owner=std::make_unique<std::vector<T>>(std::move(values));
    auto* data=owner->data(); const auto size=owner->size();
    pybind11::capsule base(owner.get(),[](void* p) { delete static_cast<std::vector<T>*>(p); });
    owner.release();
    return pybind11::array_t<T>({pybind11::ssize_t(size)}, {pybind11::ssize_t(sizeof(T))}, data, base);
}
pybind11::dict export_accumulator(const ck::ContactStepAccum&);
pybind11::dict export_result(ck::ContactResult&,const ck::ContactParameters&,ResultLayout=ResultLayout::flat_local,bool force_arrays=true);
}
