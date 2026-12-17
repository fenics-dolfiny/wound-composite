#pragma once
// Recover a finite tensor invariant when only its squared intermediate loses
// range. The caller supplies its original squared-sum association.
#include <algorithm>
#include <cmath>
#include <limits>

namespace numerics {
inline double von_mises_from_square(const double* tensor,double square) {
    // The caller's sum contains only nonnegative squared components. A
    // finite normal square already certifies the ordinary result; inspect
    // tensor components only when that intermediate may have lost range.
    if(std::isfinite(square)&&square>=std::numeric_limits<double>::min())
        return std::sqrt(square);
    double largest=0.;bool finite=true;
    for(int k=0;k<9;++k) {
        finite=finite&&std::isfinite(tensor[k]);largest=std::max(largest,std::abs(tensor[k]));
    }
    if(finite&&largest>0.&&(square<std::numeric_limits<double>::min()||!std::isfinite(square))) {
        double normalized[9];for(int k=0;k<9;++k)normalized[k]=tensor[k]/largest;
        double sum=normalized[0]*normalized[0];
        for(int k=1;k<9;++k)sum=sum+normalized[k]*normalized[k];
        return largest*std::sqrt(1.5*sum);
    }
    return std::sqrt(square);
}
}
