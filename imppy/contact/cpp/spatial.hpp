// Rank-local conservative box queries. No MPI and no global-size storage.
#pragma once
#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <string>

namespace contact_spatial {
struct NonfiniteQuery : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
// Tri/quad CP-to-centroid <= edge; fresh admission gives |x-CP| <= sqrt(2)*h.
// Keep existing margins. Deep continuing support is independently history-routed.
inline double forward_search_radius(double edge,double factor,double h) {
    return std::max(std::max(factor*edge,2.*edge+h),edge+std::sqrt(2.)*h);
}

struct OwnerGroups {
    std::vector<int64_t> faces;
    std::vector<std::vector<int64_t>> cells;
    std::array<std::vector<int64_t>,3> ids, vertices;
};
struct VertexHash {
    size_t operator()(const std::vector<int64_t>& key) const {
        size_t value=0;
        for(auto v:key) value^=std::hash<int64_t>{}(v)+0x9e3779b9+(value<<6)+(value>>2);
        return value;
    }
};
inline OwnerGroups owner_groups(const int64_t* indices,const int64_t* counts,size_t n,size_t length) {
    OwnerGroups out;
    std::unordered_map<std::vector<int64_t>,int64_t,VertexHash> lookup;
    size_t start=0,other=0;
    for(size_t i=0;i<n;++i) {
        if(counts[i]<0 || size_t(counts[i])>length-start)
            throw std::invalid_argument("invalid owner-cell connectivity counts");
        std::vector<int64_t> key(indices+start,indices+start+counts[i]);
        start+=counts[i];
        auto [where,inserted]=lookup.emplace(key,out.cells.size());
        if(inserted) {
            auto id=out.cells.size();
            out.cells.push_back(key);
            int group=key.size()==8 ? 0 : key.size()==6 ? 1 : key.size()==4 ? 2 : -1;
            if(group<0) ++other;
            else {
                out.ids[group].push_back(id);
                out.vertices[group].insert(out.vertices[group].end(),key.begin(),key.end());
            }
        }
        out.faces.push_back(where->second);
    }
    if(start!=length) throw std::invalid_argument("invalid owner-cell connectivity counts");
    if(other) throw std::runtime_error("(VALIDITY) "+std::to_string(other)+" owner elements with an unsupported vertex count");
    return out;
}

using Point = std::array<double, 3>;
struct Node {
    Point lo, hi;
    std::int64_t begin, end, left = -1, right = -1;
};
class AABBIndex {
    std::vector<Point> lower, upper;
    std::vector<std::int64_t> order;
    std::vector<Node> nodes;
    std::int64_t build(std::int64_t begin, std::int64_t end) {
        Node node;
        node.begin = begin; node.end = end;
        node.lo = lower[order[begin]]; node.hi = upper[order[begin]];
        for (std::int64_t k = begin + 1; k < end; ++k)
            for (int j = 0; j < 3; ++j) {
                node.lo[j] = std::min(node.lo[j], lower[order[k]][j]);
                node.hi[j] = std::max(node.hi[j], upper[order[k]][j]);
            }
        std::int64_t at = static_cast<std::int64_t>(nodes.size());
        nodes.push_back(node);
        if (end - begin > 16) {
            int axis = 0;
            for (int j = 1; j < 3; ++j)
                if (node.hi[j] - node.lo[j] > node.hi[axis] - node.lo[axis]) axis = j;
            std::int64_t middle = begin + (end - begin) / 2;
            std::nth_element(order.begin() + begin, order.begin() + middle, order.begin() + end,
                [&](std::int64_t a, std::int64_t b) {
                    return 0.5 * lower[a][axis] + 0.5 * upper[a][axis]
                         < 0.5 * lower[b][axis] + 0.5 * upper[b][axis];
                });
            std::int64_t left = build(begin, middle), right = build(middle, end);
            nodes[at].left = left; nodes[at].right = right;
        }
        return at;
    }
    static bool contains(const Point &lo, const Point &hi, const Point &p) {
        for (int j = 0; j < 3; ++j) if (p[j] < lo[j] || p[j] > hi[j]) return false;
        return true;
    }
public:
    struct QueryScratch { std::vector<std::int64_t> found, stack; };
    AABBIndex(const double *lo, const double *hi, std::int64_t count) {
        lower.resize(count); upper.resize(count); order.resize(count);
        std::iota(order.begin(), order.end(), std::int64_t(0));
        for (std::int64_t k = 0; k < count; ++k)
            for (int j = 0; j < 3; ++j) {
                double a = lo[3*k+j], b = hi[3*k+j];
                if (!std::isfinite(a) || !std::isfinite(b) || a > b)
                    throw std::invalid_argument("invalid contact AABB table");
                lower[k][j] = a; upper[k][j] = b;
            }
        if (count) build(0, count);
    }
    const std::vector<std::int64_t>& query(const Point &point,QueryScratch& scratch) const {
        for (double v : point) if (!std::isfinite(v))
            throw NonfiniteQuery("non-finite contact query");
        auto& found=scratch.found; auto& stack=scratch.stack;
        found.clear(); stack.clear();
        if (!nodes.empty()) stack.push_back(0);
        while (!stack.empty()) {
            const Node &node = nodes[stack.back()]; stack.pop_back();
            if (!contains(node.lo, node.hi, point)) continue;
            if (node.left >= 0) { stack.push_back(node.right); stack.push_back(node.left); }
            else for (std::int64_t k = node.begin; k < node.end; ++k) {
                std::int64_t id = order[k];
                if (contains(lower[id], upper[id], point)) found.push_back(id);
            }
        }
        std::sort(found.begin(), found.end());
        return found;
    }
    std::vector<std::int64_t> query(const Point& point) const {
        QueryScratch scratch;
        query(point,scratch);
        return std::move(scratch.found);
    }
};

// Compact the union of current candidates and retained history supports.
// IDs remain int64_t; scratch is proportional to requested support.
inline std::vector<int64_t> pack_candidate_reply(const int64_t* cr,size_t n,const int64_t* hr,
                                                size_t nh,const int64_t* f,size_t nf,int64_t* out) {
    std::vector<int64_t> rows;
    // Scratch follows distinct requested support, not all owner faces or
    // the number of repeated candidate occurrences across query lanes.
    std::unordered_set<int64_t> seen;
    for(size_t i=0;i<n;++i) {
        if(cr[i]<0 || size_t(cr[i])>=nf) throw std::invalid_argument("candidate row out of range");
        seen.insert(cr[i]);
    }
    for(size_t i=0;i<nh;++i) {
        if(hr[i]<0 || size_t(hr[i])>=nf) throw std::invalid_argument("history row out of range");
        seen.insert(hr[i]);
    }
    rows.assign(seen.begin(),seen.end());
    std::sort(rows.begin(),rows.end());
    // Commit only after both index sets and all allocations have succeeded.
    for(size_t i=0;i<n;++i) out[i]=f[cr[i]];
    return rows;
}
struct RemappedCandidates {
    std::vector<int64_t> rows, offsets{0};
};
inline RemappedCandidates remap_candidates(const int64_t* off,const int64_t* ids,
                                           const int64_t* f,size_t nq,size_t nf) {
    RemappedCandidates packed;
    auto& result=packed.rows;
    auto& out_offsets=packed.offsets;
    std::unordered_map<int64_t,int64_t> lookup;
    for(size_t i=0;i<nf;++i) if(!lookup.emplace(f[i],i).second)
        throw std::invalid_argument("duplicate compact face ID");
    std::vector<int64_t> row;
    for(size_t q=0;q<nq;++q) {
        row.clear();
        for(int64_t k=off[q];k<off[q+1];++k) {
            auto found=lookup.find(ids[k]);
            if(found==lookup.end()) throw std::invalid_argument("candidate has no compact face");
            row.push_back(found->second);
        }
        std::sort(row.begin(),row.end());
        row.erase(std::unique(row.begin(),row.end()),row.end());
        result.insert(result.end(),row.begin(),row.end());
        out_offsets.push_back(result.size());
    }
    return packed;
}
} // namespace contact_spatial
