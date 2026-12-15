#pragma once
#include "protocol.hpp"
#include <pybind11/pybind11.h>
namespace contact_bridge {
std::shared_ptr<ck::ContactCommunication> contact_communicator(int handle);
// the process's lend-only core lending over the node-shared window: a setup-time collective of every rank at
// the first call (later calls reuse it); error carries a refusal reason for the caller's construction agreement.
// hypo: the same window also holds the constitutive lending window's own lines (a second line array).
std::shared_ptr<ck::CoreLending> contact_node_lending(int handle,int team_max,std::string& error,bool hypo=false);
void release_contact_node_lending();
// Complete report-only lending snapshot, empty without the shared window.
pybind11::dict contact_lending_record();
// the constitutive lending window's record (empty without one)
pybind11::dict contact_hypo_lending_record();
void bind_protocol(pybind11::module_& module);
}
