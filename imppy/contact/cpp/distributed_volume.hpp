// Immutable reference volume support, projected once per compact generation.
#pragma once
#include "execution.hpp"
#include "search_protocol.hpp"
#include <memory>
#include <map>
#include <cmath>
#include <algorithm>
#include <array>
#include <set>
#include <limits>

namespace ck {
struct DistributedNodalVolume {
    Ids cell_ids,cell_hosts,cell_ptr,cell_vertices,nodes,node_ptr,node_cells;
    std::vector<unsigned char> node_live;
    std::vector<double> reference,cell_volume,cell_dbar,cell_reference_scale,incident_block;
    std::vector<double> node_K,node_A,node_tau,node_D,node_Dmax,cell_activity;
    std::map<Node,size_t> node_of;

    void validate() {
        const size_t nc=cell_ids.size(),nn=nodes.size(),ni=node_cells.size();
        if(cell_hosts.size()!=nc || cell_ptr.size()!=nc+1 || cell_volume.size()!=nc || cell_dbar.size()!=6*nc ||
           cell_reference_scale.size()!=nc || reference.size()!=3*cell_vertices.size() || node_ptr.size()!=nn+1 ||
           node_live.size()!=ni || incident_block.size()!=6*ni || node_K.size()!=nn || node_A.size()!=nn ||
           node_tau.size()!=nn || node_D.size()!=6*nn || node_Dmax.size()!=nn)
            throw std::invalid_argument("inconsistent distributed nodal volume array shapes");
        auto ordered=[](const Ids& ids) {
            return std::all_of(ids.begin(),ids.end(),[](Node n) { return n>=0; }) &&
                std::adjacent_find(ids.begin(),ids.end(),[](Node a,Node b) { return a>=b; })==ids.end();
        };
        auto csr=[](const Ids& offsets,size_t entries) {
            return !offsets.empty() && offsets.front()==0 && offsets.back()>=0 && size_t(offsets.back())==entries &&
                std::is_sorted(offsets.begin(),offsets.end());
        };
        if(!ordered(cell_ids) || !ordered(nodes) || !csr(cell_ptr,cell_vertices.size()) || !csr(node_ptr,ni))
            throw std::invalid_argument("invalid distributed nodal volume identities or CSR");
        auto finite=[](const std::vector<double>& values) {
            return std::all_of(values.begin(),values.end(),[](double x) { return std::isfinite(x); });
        };
        for(const auto* values:{&reference,&cell_volume,&cell_dbar,&cell_reference_scale,&incident_block,
                                &node_K,&node_A,&node_tau,&node_D,&node_Dmax})
            if(!finite(*values)) throw std::invalid_argument("nonfinite distributed nodal volume input");
        for(size_t c=0;c<nc;++c) {
            const Node count=cell_ptr[c+1]-cell_ptr[c];
            if(cell_hosts[c]<0 || (count!=4 && count!=6 && count!=8) || !(cell_volume[c]>0.) || cell_reference_scale[c]==0.)
                throw std::invalid_argument("invalid distributed reference cell");
            std::set<Node> corners;
            for(Node k=cell_ptr[c];k<cell_ptr[c+1];++k)
                if(cell_vertices[size_t(k)]<0 || !corners.insert(cell_vertices[size_t(k)]).second)
                    throw std::invalid_argument("invalid distributed reference cell corners");
        }
        cell_activity.assign(nc,-1.);
        for(size_t n=0;n<nn;++n) {
            if(node_K[n]<0. || node_A[n]<0. || node_tau[n]<0. || node_Dmax[n]<0.)
                throw std::invalid_argument("invalid distributed carried nodal scale");
            Node previous=-1;
            std::array<double,6> block{};
            for(Node k=node_ptr[n];k<node_ptr[n+1];++k) {
                const size_t entry=size_t(k);
                const Node c=node_cells[entry];
                if(c<0 || size_t(c)>=nc || c<=previous || node_live[entry]>1)
                    throw std::invalid_argument("invalid distributed nodal incidence");
                previous=c;
                bool belongs=false;
                for(Node p=cell_ptr[size_t(c)];p<cell_ptr[size_t(c)+1];++p)
                    belongs|=cell_vertices[size_t(p)]==nodes[n];
                if(!belongs) throw std::invalid_argument("distributed incident cell does not contain its slave");
                const double live=node_live[entry] ? 1. : 0.;
                if(cell_activity[size_t(c)]>=0. && cell_activity[size_t(c)]!=live)
                    throw std::invalid_argument("distributed nodal cell activity is inconsistent");
                cell_activity[size_t(c)]=live;
                if(live) for(size_t j=0;j<6;++j) block[j]+=incident_block[6*entry+j];
            }
            for(size_t j=0;j<6;++j) if(block[j]!=node_D[6*n+j])
                throw std::invalid_argument("distributed nodal block differs from unique active incidence sum");
            if(!node_of.emplace(nodes[n],n).second)
                throw std::invalid_argument("duplicate distributed nodal volume custody");
        }
        if(std::any_of(cell_activity.begin(),cell_activity.end(),[](double x) { return x<0.; }))
            throw std::invalid_argument("unreferenced distributed nodal volume cell");
    }
};

struct CompactNodalVolume {
    std::shared_ptr<const DistributedNodalVolume> source;
    std::vector<double> K,A,tau,D,Dmax,master_scale,face_density,retained;
    Ids node_ptr,node_entries,owner_ptr,owner_vertices;

    static std::shared_ptr<const CompactNodalVolume> build(
            std::shared_ptr<const DistributedNodalVolume> source,const Ids& nodes,
            const std::vector<ContactFaceRecord>& faces,const IndexMap& node_of) {
        if(!source) return nullptr;
        auto out=std::make_shared<CompactNodalVolume>(); out->source=std::move(source);
        const auto& input=*out->source;
        out->K.assign(nodes.size(),0.); out->A=out->K; out->tau=out->K; out->Dmax=out->K;
        out->retained.assign(nodes.size(),std::numeric_limits<double>::quiet_NaN());
        out->D.assign(6*nodes.size(),0.); out->node_ptr.push_back(0);
        for(size_t n=0;n<nodes.size();++n) {
            const auto at=input.node_of.find(nodes[n]);
            if(at!=input.node_of.end()) {
                const size_t row=at->second;
                out->K[n]=input.node_K[row]; out->A[n]=input.node_A[row]; out->tau[n]=input.node_tau[row];
                out->Dmax[n]=input.node_Dmax[row];
                std::copy_n(input.node_D.data()+6*row,6,out->D.data()+6*n);
                bool live=false;
                for(Node k=input.node_ptr[row];k<input.node_ptr[row+1];++k) {
                    out->node_entries.push_back(k); live|=input.node_live[size_t(k)]!=0;
                }
                if(!live && input.node_ptr[row]<input.node_ptr[row+1] && out->K[n]>0. && out->A[n]>0.)
                    out->retained[n]=out->A[n];
            }
            out->node_ptr.push_back(Node(out->node_entries.size()));
        }
        out->owner_ptr.push_back(0);
        for(const auto& face:faces) {
            if(!face.has_nodal_owner)
                throw std::invalid_argument("distributed nodal master face has no reference volume owner");
            out->master_scale.insert(out->master_scale.end(),face.volume_scale.begin(),face.volume_scale.end());
            out->face_density.push_back(face.volume_scale[7]);
            for(Node vertex:face.owner_vertices) out->owner_vertices.push_back(node_of.at(vertex));
            out->owner_ptr.push_back(Node(out->owner_vertices.size()));
        }
        return out;
    }

    void attach(ContactDirection& direction,const double* reference,size_t nodes) const {
        if(nodes!=K.size()) throw std::invalid_argument("distributed nodal compact/reference layouts differ");
        const auto& input=*source;
        static const double zero=0.;
        auto pointer=[&](const std::vector<double>& values) { return values.empty() ? &zero : values.data(); };
        direction.node_K=pointer(K); direction.node_K_size=K.size();
        direction.node_A=pointer(A); direction.node_A_size=A.size();
        direction.node_tau=pointer(tau); direction.node_tau_size=tau.size();
        direction.face_stiffness=pointer(face_density); direction.face_stiffness_size=face_density.size();
        direction.node_block=pointer(D); direction.node_block_max=pointer(Dmax); direction.volume_nodes=nodes;
        direction.node_volume_ptr=node_ptr.data(); direction.node_volume_entries=node_entries.data();
        direction.volume_ptr=input.cell_ptr.data(); direction.volume_vertices=input.cell_vertices.data();
        direction.volume_entry_element=input.node_cells.data(); direction.volume_values=input.cell_volume.data();
        direction.volume_mean_block=input.cell_dbar.data(); direction.volume_activity=input.cell_activity.data();
        direction.volume_cells=input.cell_ids.size(); direction.volume_entries=input.node_cells.size();
        direction.reference_coordinates=reference ? reference : &zero; direction.reference_nodes=nodes;
        direction.volume_corner_coordinates=input.reference.data(); direction.volume_corner_rows=input.cell_vertices.size();
        direction.master_volume_scale=master_scale.data(); direction.master_volume_faces=master_scale.size()/8;
        direction.owner_offsets=owner_ptr.data(); direction.owner_vertices=owner_vertices.data();
        direction.owner_faces=master_scale.size()/8;
        direction.retained_area=retained.data(); direction.retained_size=retained.size();
        // The retained orphan path reads a face's M/h, not its volume Dbar.
        // A separate strided layout is consumed directly by the nodal path.
    }
};
}
