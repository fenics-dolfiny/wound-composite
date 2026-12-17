// Endpoint-local conservative face bounds for the nodal owner nearest query.
// The index owns its bounds and is shared only across batches at that endpoint.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <vector>
#include <unordered_map>
#include <utility>

namespace ck {
enum class ReverseBoxMeasure { nearest, nearest_and_farthest, allowance };
struct ReverseBoxBounds {
    double lower,allowance;
};
struct ReverseBoxExtent { double lower,allowance,farthest_squared; };
// Keep each accumulator's axis order. Compile-time selection avoids unneeded
// distance arithmetic in allowance-only calls. Farthest distance is unadjusted:
// the caller adds the margin only when that face supplies an upper bound.
template<ReverseBoxMeasure Measure=ReverseBoxMeasure::nearest>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline auto reverse_box_bounds(const std::array<double,3>& lo,const std::array<double,3>& hi,
                               const std::array<double,3>& point) {
    double distance=0.,farthest=0.,scale=0.;
    for(int d=0;d<3;++d) {
        double near=0.,far=0.;
        if constexpr(Measure!=ReverseBoxMeasure::allowance)
            near=std::max({lo[d]-point[d],point[d]-hi[d],0.});
        if constexpr(Measure==ReverseBoxMeasure::nearest_and_farthest)
            far=std::max(std::abs(lo[d]-point[d]),std::abs(hi[d]-point[d]));
        const double magnitude=std::max({std::abs(lo[d]),std::abs(hi[d]),std::abs(point[d])});
        if constexpr(Measure!=ReverseBoxMeasure::allowance) distance+=near*near;
        if constexpr(Measure==ReverseBoxMeasure::nearest_and_farthest) farthest+=far*far;
        scale+=magnitude*magnitude;
    }
    const double allowance=64.*std::numeric_limits<double>::epsilon()*scale;
    if constexpr(Measure==ReverseBoxMeasure::allowance) return allowance;
    else {
        const double lower=std::max(distance-allowance,0.);
        if constexpr(Measure==ReverseBoxMeasure::nearest_and_farthest) return ReverseBoxExtent{lower,allowance,farthest};
        else return ReverseBoxBounds{lower,allowance};
    }
}
class ReverseFaceIndex {
    using Point=std::array<double,3>;
    struct Box { Point lo,hi; size_t begin=0,end=0,left=0,right=0; bool leaf=true; };
    std::vector<Point> lower,upper;
    std::vector<size_t> order;
    std::vector<Box> boxes;
    std::unordered_map<int64_t,size_t> rows;
    std::vector<int64_t> active_ids;
    bool regular=true;
    struct Item { double lower; size_t box; };
    struct Greater { bool operator()(const Item& a,const Item& b) const {
        return a.lower!=b.lower ? a.lower>b.lower : a.box>b.box;
    } };
    static double limit() { return std::sqrt(std::numeric_limits<double>::max())/16.; }
    size_t build(size_t begin,size_t end) {
        Box box; box.begin=begin; box.end=end; box.lo=lower[order[begin]]; box.hi=upper[order[begin]];
        for(size_t k=begin+1;k<end;++k) for(int d=0;d<3;++d) {
            box.lo[d]=std::min(box.lo[d],lower[order[k]][d]);
            box.hi[d]=std::max(box.hi[d],upper[order[k]][d]);
        }
        const size_t id=boxes.size(); boxes.push_back(box);
        if(end-begin>8) {
            int axis=0;
            for(int d=1;d<3;++d) if(box.hi[d]-box.lo[d]>box.hi[axis]-box.lo[axis]) axis=d;
            const size_t middle=begin+(end-begin)/2;
            std::nth_element(order.begin()+begin,order.begin()+middle,order.begin()+end,[&](size_t a,size_t b) {
                const double x=.5*lower[a][axis]+.5*upper[a][axis],y=.5*lower[b][axis]+.5*upper[b][axis];
                return x!=y ? x<y : a<b;
            });
            const auto left=build(begin,middle),right=build(middle,end);
            boxes[id].leaf=false; boxes[id].left=left; boxes[id].right=right;
        }
        return id;
    }
    static double bound(const Point& lo,const Point& hi,const Point& x) {
        // Exactly the leaf allowance of reverse_select. A union box has no
        // larger nonnegative box gap and no smaller coordinate scale than any
        // descendant, so monotone rounded arithmetic gives a lower bound on
        // every descendant's *computed* leaf lower bound, including its reserve.
        return reverse_box_bounds(lo,hi,x).lower;
    }
public:
    struct QueryScratch { std::vector<Item> queue; };
    ReverseFaceIndex(const std::vector<Point>& lo,const std::vector<Point>& hi,const std::vector<int64_t>& active) {
        reset(lo,hi,active);
    }
    // Rebuild the same current-endpoint tree and visit order. Only allocations
    // and an unchanged face-ID map survive; no coordinate bound is reused.
    void reset(const std::vector<Point>& lo,const std::vector<Point>& hi,const std::vector<int64_t>& active) {
        lower=lo; upper=hi;
        regular=lower.size()==upper.size() && active.size()==lower.size();
        if(active_ids!=active || rows.size()!=active.size()) {
            rows.clear(); active_ids=active;
            for(size_t f=0;regular && f<active.size();++f) regular=rows.emplace(active[f],f).second;
        }
        regular=regular && rows.size()==active.size();
        for(size_t f=0;regular && f<lower.size();++f) for(int d=0;d<3;++d)
            regular=regular && std::isfinite(lower[f][d]) && std::isfinite(upper[f][d]) && lower[f][d]<=upper[f][d]
                && std::abs(lower[f][d])<=limit() && std::abs(upper[f][d])<=limit();
        boxes.clear();
        if(!regular) return;
        order.resize(lower.size()); std::iota(order.begin(),order.end(),size_t(0));
        boxes.reserve(2*order.size());
        if(!order.empty()) build(0,order.size());
    }
    bool usable(const Point& point) const {
        if(!regular) return false;
        for(double x:point) if(!std::isfinite(x) || std::abs(x)>limit()) return false;
        return true;
    }
    size_t size() const { return lower.size(); }
    size_t row(int64_t face) const { const auto at=rows.find(face); return at==rows.end() ? lower.size() : at->second; }
    double allowance(size_t face,const Point& point) const {
        return reverse_box_bounds<ReverseBoxMeasure::allowance>(lower[face],upper[face],point);
    }
    double radius_upper(double distance2,const Point& point) const {
        // A forward winner must satisfy d2<=R0^2. Its original search upper
        // d2+allowance(face) cannot exceed this union-scale value. Never use
        // a face's certification verdict to filter it: a nearer uncertified
        // face must still block a farther certified one.
        if(!std::isfinite(distance2) || distance2<0. || boxes.empty()) return std::numeric_limits<double>::infinity();
        const double value=distance2+reverse_box_bounds<ReverseBoxMeasure::allowance>(boxes[0].lo,boxes[0].hi,point);
        return std::isfinite(value) ? value : std::numeric_limits<double>::infinity();
    }
    template<class Upper,class Visit> void nearest(const Point& point,Upper&& upper_bound,Visit&& visit,QueryScratch& scratch) const {
        auto& queue=scratch.queue; queue.clear();
        const auto push=[&](Item item) { queue.push_back(item); std::push_heap(queue.begin(),queue.end(),Greater{}); };
        if(!boxes.empty()) push({bound(boxes[0].lo,boxes[0].hi,point),0});
        while(!queue.empty()) {
            const auto next=queue.front(); std::pop_heap(queue.begin(),queue.end(),Greater{}); queue.pop_back();
            if(next.lower>upper_bound()) continue; // Equality must survive.
            const auto& box=boxes[next.box];
            if(box.leaf) {
                for(size_t k=box.begin;k<box.end;++k) {
                    const auto face=order[k];
                    if(bound(lower[face],upper[face],point)<=upper_bound()) visit(face);
                }
            } else for(size_t child:{box.left,box.right}) {
                const double value=bound(boxes[child].lo,boxes[child].hi,point);
                if(value<=upper_bound()) push({value,child});
            }
        }
    }
    template<class Upper,class Visit> void nearest(const Point& point,Upper&& upper_bound,Visit&& visit) const {
        QueryScratch scratch;
        nearest(point,std::forward<Upper>(upper_bound),std::forward<Visit>(visit),scratch);
    }
};
} // namespace ck
