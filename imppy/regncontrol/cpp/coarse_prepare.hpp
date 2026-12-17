// Validated-input, rank-local numerical fills. No allocation or MPI.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace mk {
inline void coarse_labels_fill(const int64_t* r,const int64_t* d,const int64_t* p,
                               std::size_t k,std::size_t nr,int64_t* roots,int64_t* result) {
    for (std::size_t i=0;i<nr;++i) roots[i]=i;
    auto find=[&](int64_t i) {
        while (roots[i]!=i) {roots[i]=roots[roots[i]];i=roots[i];}
        return i;
    };
    for (std::size_t i=1;i<k;++i) if (d[p[i]]==d[p[i-1]]) {
        const auto a=find(r[p[i-1]]),b=find(r[p[i]]);
        roots[std::max(a,b)]=std::min(a,b);
    }
    for (std::size_t i=0;i<nr;++i) result[i]=find(i);
}
inline int64_t coarse_csr_fill(const int64_t* r,const int64_t* c,const int64_t* p,
                              const int64_t* take,const double* w,std::size_t k,std::size_t nr,
                              int64_t* off,int64_t* col,double* data) {
    std::fill(off,off+nr+1,int64_t(0));
    int64_t used=0,previous_row=-1,previous_column=-1;
    for (std::size_t i=0;i<k;++i) {
        const auto q=p[i],row=r[q],column=c[q];
        if (row!=previous_row || column!=previous_column) {
            col[used]=column;data[used]=0.;++used;++off[row+1];
            previous_row=row;previous_column=column;
        }
        data[used-1]+=w[take[q]];
    }
    for (std::size_t row=0;row<nr;++row) off[row+1]+=off[row];
    return used;
}
} // namespace mk
