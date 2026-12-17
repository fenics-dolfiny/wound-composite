// Binding-only buffer ownership. Callers validate dtype/shape/contiguity and
// retain input handles through the native call and hold the GIL here.
#pragma once
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace contact_bridge {
// An independent NumPy allocation: neither the vector nor live native history
// is borrowed. Detached result ownership transfer stays in completed_array.
template<class T> pybind11::array_t<T> copied_array(const std::vector<T>& values) {
    pybind11::array_t<T> out(values.size());
    std::copy(values.begin(),values.end(),out.mutable_data()); return out;
}
// Copy an already converted contiguous input, including a NumPy view whose
// base address is unaligned. Empty inputs never form a typed pointer range.
template<class T> std::vector<T> input_copy(const pybind11::array& array) {
    static_assert(std::is_trivially_copyable_v<T>);
    if(!array.size()) return {};
    if(reinterpret_cast<std::uintptr_t>(array.data())%alignof(T)==0) {
        const auto* data=static_cast<const T*>(array.data()); return {data,data+array.size()};
    }
    std::vector<T> result(size_t(array.size()));
    std::memcpy(result.data(),array.data(),result.size()*sizeof(T));
    return result;
}
// Read-only inputs may replace their handle with an aligned copy before the
// numerical code borrows data(). Never use this for mutable output buffers.
template<class T,int Flags> void align_borrowed(pybind11::array_t<T,Flags>& array) {
    if(array.size() && reinterpret_cast<std::uintptr_t>(array.data())%alignof(T))
        array=array.attr("copy")("C").template cast<pybind11::array_t<T,Flags>>();
}
}
