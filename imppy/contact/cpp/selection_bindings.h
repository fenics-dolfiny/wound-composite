// Binding-only declarations. Numerical headers do not include this file.
#pragma once
#include "selection.hpp"
#include <pybind11/pybind11.h>
#include <memory>
namespace contact_bridge {
struct ForwardArrays;
bool topology_neighbors(pybind11::handle,const ck::Node*&,const ck::Node*&,size_t&);
// The topology's certificate cache and identity for the stateless owner precompute entry; null without owner tables.
ck::CertificateCache* topology_certificates(pybind11::handle topology,
    const ck::ForwardOwnerInput& input,ck::ForwardCertificateInput& certificate);
std::shared_ptr<ForwardArrays> import_forward_arrays(pybind11::dict,pybind11::dict,const ck::ContactHistory* = nullptr);
std::shared_ptr<const ck::ContactHistory> borrow_history(pybind11::handle);
const ck::ForwardSearchInput& forward_input(const ForwardArrays&);
std::optional<ck::ForwardOwnerInput> forward_owner_input(const ForwardArrays&);
std::optional<ck::ForwardCertificateInput> forward_certificate_input(const ForwardArrays&);
// the certificate-reserve block of one pass, as nts.py _reserve_evidence publishes it
inline pybind11::dict reserve_block(const ck::ForwardOwnerEvidence& e) {
    pybind11::dict block; pybind11::list rows;
    for(const auto& r : e.flip_rows) rows.append(pybind11::make_tuple(int64_t(r[0]),int64_t(r[1]),r[2],r[3]));
    block["tau_ratio_max"]=e.tau_ratio_max; block["tau_cell"]=e.tau_cell; block["flip_v2"]=e.flip_v2;
    block["flip_v2_rows"]=rows;
    return block;
}
}
