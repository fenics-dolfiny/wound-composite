// Shared-feature classification. Array-only classification; shadow geometry belongs to one endpoint.
#pragma once
#include "pairs.hpp"
#include <algorithm>
#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace ck {
using FeatureId=int64_t;
// Contact-feature refusal type. Its detail is preserved in what(), and the machine token
// CONTACT_FEATURE_INVALID is appended, because the ONLY thing that survives the distributed
// boundary is text: ContactCommunication::phase reduces a failure to exception.what() and
// fail() rethrows the concatenation as a plain std::runtime_error, so across ranks the type
// is gone and the token is what the driver can still match on. invalid_argument stays the
// base so any existing catch keeps working; the Python type comes from the registration in
// bindings.cpp, not from pybind's default mapping.
struct ContactFeatureRefused : std::invalid_argument {
    explicit ContactFeatureRefused(const std::string& detail)
        :std::invalid_argument(detail+" [CONTACT_FEATURE_INVALID]") {}
};
// Only the geometry producer's unresolved edge/normal outcomes may await a
// global distance proof. Malformed payloads retain ContactFeatureRefused.
enum class FeatureGeometryFailure : int64_t { edge=1, normal=2 };
struct ContactFeatureGeometryUnresolved : ContactFeatureRefused {
    FeatureGeometryFailure reason;
    explicit ContactFeatureGeometryUnresolved(FeatureGeometryFailure value)
        :ContactFeatureRefused(value==FeatureGeometryFailure::edge
            ? "invalid/nonmanifold shared contact edge"
            : "degenerate/nonmanifold shared contact feature"),reason(value) {}
};
// Same feasible-point/coordinate margin as the nodal competitor certificate.
// The hint is not itself a prune: callers still require the existing CP proof.
inline std::optional<double> feature_distance_hint(double b,const std::vector<V3>& points,const V3& x) {
    if(!std::isfinite(b) || b<0.) return std::nullopt;
    double radius=0.;
    for(int d=0;d<3;++d) {
        if(!std::isfinite(x[d])) return std::nullopt;
        radius=std::max(radius,std::abs(x[d]));
        for(const auto& p:points) {
            if(!std::isfinite(p[d])) return std::nullopt;
            radius=std::max(radius,std::abs(p[d]));
        }
    }
    if(!(radius>0.)) return std::nullopt;
    const double root=std::sqrt(b)*(1.+16.*EPS)+64.*EPS*radius;
    const double hint=root*root/(1.-CP_CERT_RTOL);
    const double threshold=hint*(1.-CP_CERT_RTOL);
    // An optional prune must keep its STRICT margin after rounding. Retain
    // the face if underflow or a lost reserve could discard a nearest tie.
    constexpr double quantum_reserve=8.*std::numeric_limits<double>::denorm_min();
    if(!std::isfinite(hint) || !(threshold>b) || threshold-b<=quantum_reserve)
        return std::nullopt;
    return hint;
}
inline double feature_distance_upper(double d2,const std::vector<V3>& points,const V3& x,
                                     const std::vector<double>& weights) {
    // d2 and the returned outward distance bound are squared distances [m^2].
    // Construct a feasible point using represented parameters in [0,1].
    // Enclose its distance from ORIGINAL coordinates, not a rounded residual.
    // TRI uses nested segment interpolation; Q1 uses its tensor parameters.
    using namespace quad_support;
    if((points.size()!=3 && points.size()!=4) || weights.size()!=points.size())
        throw std::invalid_argument("invalid shared-feature distance support");
    if(!supported_arithmetic() || !finite3(x) || !std::isfinite(d2) || d2<0.) return INF;
    for(size_t j=0;j<points.size();++j)
        if(!finite3(points[j]) || !std::isfinite(weights[j]) || weights[j]<0.) return INF;
    const auto clamp=[](double t) { return std::min(1.,std::max(0.,t)); };
    double s,t;
    if(points.size()==3) {
        s=clamp(weights[2]);
        const double total=weights[0]+weights[1];
        if(!std::isfinite(total)) return INF;
        t=total>0. ? clamp(weights[1]/total) : 0.;
    } else {
        s=clamp(weights[2]+weights[3]); t=clamp(weights[1]+weights[2]);
    }
    if(!std::isfinite(s) || !std::isfinite(t)) return INF;
    const Interval S(s),T(t),one(1.);
    Vector delta;
    for(int d=0;d<3;++d) {
        const auto a=(one-T)*(Interval(points[0][d])-Interval(x[d]))
                    +T*(Interval(points[1][d])-Interval(x[d]));
        const auto b=points.size()==3 ? Interval(points[2][d])-Interval(x[d])
                    : (one-T)*(Interval(points[3][d])-Interval(x[d]))
                      +T*(Interval(points[2][d])-Interval(x[d]));
        delta[d]=(one-S)*a+S*b;
    }
    const auto bound=norm2(delta);
    return valid(bound) ? std::max(d2,bound.hi) : INF;
}
inline double feature_distance_lower(const std::vector<V3>& points,const std::vector<double>& weights,const V3& x) {
    if((points.size()!=3 && points.size()!=4) || weights.size()!=points.size())
        throw std::invalid_argument("invalid shared-feature distance support");
    const P4 hull{points[0],points[1],points[2],points.back()};
    double lower=0.;
    if(!hull_support_lower(hull,x,material_residual(points,weights,x),lower)) return 0.;
    return lower;
}
using FeatureLoop=std::vector<FeatureId>;
using FeatureFields=std::array<std::array<double,16>,4>;
using FeatureStars=std::vector<std::vector<FeatureLoop>>;
struct FeatureStarCache {
    std::mutex mutex;
    std::vector<FeatureId> indices;
    std::shared_ptr<const FeatureStars> value;
    std::shared_ptr<const std::vector<std::vector<size_t>>> physical;   // each star patch's physical face index
};
inline V3 feature_unit(const V3& v) {
    const double n=norm3_red(v);
    if(std::isfinite(n) && n>0) return divs(v,n);
    const auto nan=std::numeric_limits<double>::quiet_NaN(); return {nan,nan,nan};
}
struct FeatureTopology {
    struct EdgeSide { size_t face; FeatureId a,b; };
    std::vector<FeatureLoop> faces;
    std::map<FeatureId,std::vector<size_t>> vertices;
    std::map<std::pair<FeatureId,FeatureId>,std::vector<EdgeSide>> edges;
    std::map<std::pair<FeatureId,FeatureId>,bool> valid_edges;
    std::map<FeatureId,bool> valid_vertices;
    // (shared-feature classification) Per vertex, its SHEETS: the connected components of the incident faces once
    // edges with more than two sides are excluded from the linking, each with its verdict.
    // Mirrors FeatureTopology._vertex_sheets in imppy/contact/features.py, which is the
    // reference. A vertex touching no contested edge holds exactly one sheet, its members
    // in incident order; uncontested vertices use that single sheet directly.
    std::map<FeatureId,std::vector<std::pair<std::set<size_t>,bool>>> vertex_sheets;
    // (cavity-corner classification) The owner-paired classification sheets, which the contested-edge shares keep: equal to vertex_sheets except at
    // a capped cavity corner owner-paired classification refused, whose corner normals take the owner-blind components.
    // Mirrors FeatureTopology._edge_sheets in imppy/contact/features.py.
    std::map<FeatureId,std::vector<std::pair<std::set<size_t>,bool>>> edge_sheets;
    std::vector<size_t> order;
    // Geometry plan: resolve static incidence at construction. The incident
    // (face, corner) pairs each vertex sheet sums, in `vertices` map order then sheet order,
    // with the members in incident order (the summation order the Python reference fixes);
    // and per face and edge, the share faces whose corner normals the row copies, with the
    // row's count-or-refusal value. Built once at the end of the constructor; geometry()
    // then computes only what moves: the corner cross products and angles.
    struct SheetJob { std::vector<std::pair<size_t,size_t>> members; bool verdict=false; };
    struct EdgeShare { double row15=-1.; size_t count=0; size_t face[2]{}; size_t start[2]{}; size_t end[2]{}; };
    std::vector<SheetJob> sheet_jobs;
    std::vector<std::array<EdgeShare,4>> edge_shares;
    std::vector<std::array<size_t,4>> corner_job;     // per face corner, the sheet job holding it
    // One selected topology per immutable surface is retained. Borrowed
    // results survive replacement/fork; geometry is never part of this cache.
    std::shared_ptr<FeatureStarCache> star_cache=std::make_shared<FeatureStarCache>();
    static auto edge(FeatureId a,FeatureId b) { return std::make_pair(std::min(a,b),std::max(a,b)); }
    // (owner-paired classification) `owner_of` is the element still owning each face, or empty. Empty keeps the shared-feature classification
    // behaviour exactly: contested edges are excluded from the fan links, which resolves a
    // vertex touching one of them but shatters a vertex where several meet. With owners the
    // contested edge is PAIRED instead: each survivor must supply exactly one
    // oppositely oriented pair, and these pairs join the
    // links, so the fan reconnects and a confluent vertex yields one sheet per survivor.
    explicit FeatureTopology(std::vector<FeatureLoop> rows,bool require_closed=false,
                             std::vector<FeatureId> owner_of={}):faces(std::move(rows)) {
        std::set<FeatureLoop> keys;
        std::vector<FeatureLoop> sorted;
        for(size_t f=0;f<faces.size();++f) {
            const auto& row=faces[f]; auto key=row; std::sort(key.begin(),key.end());
            if((row.size()!=3 && row.size()!=4) || key.front()<0 ||
               std::adjacent_find(key.begin(),key.end())!=key.end() || !keys.insert(key).second)
                throw std::invalid_argument("invalid or duplicate shared-feature face");
            sorted.push_back(key); order.push_back(f);
        }
        std::sort(order.begin(),order.end(),[&](size_t a,size_t b){ return sorted[a]<sorted[b]; });
        for(auto f:order) {
            const auto& row=faces[f];
            for(size_t j=0;j<row.size();++j) {
                auto a=row[j],b=row[(j+1)%row.size()];
                vertices[a].push_back(f); edges[edge(a,b)].push_back({f,a,b});
            }
        }
        for(const auto& item:edges) {
            const auto& r=item.second;
            valid_edges[item.first]=(r.size()==1 && !require_closed) || (r.size()==2 && r[0].a==r[1].b && r[0].b==r[1].a);
        }
        // (owner-paired classification) Pair every contested edge's sides by owning element, mirroring
        // FeatureTopology.pair_across in imppy/contact/features.py.
        std::map<std::pair<std::pair<FeatureId,FeatureId>,size_t>,size_t> pair_across;
        if(!owner_of.empty()) {
            if(owner_of.size()!=faces.size())
                throw std::invalid_argument("feature owners must have one entry per face");
            for(const auto& item:edges) {
                if(item.second.size()<=2) continue;
                std::map<long long,std::vector<EdgeSide>> by_owner;
                // Negative sentinels carry no owner evidence; they must not
                // join otherwise unrelated faces into one certified sheet.
                for(const auto& r:item.second) if(owner_of[r.face]>=0)
                    by_owner[owner_of[r.face]].push_back(r);
                for(const auto& g:by_owner) {
                    const auto& v=g.second;
                    if(v.size()==2 && v[0].a==v[1].b && v[0].b==v[1].a) {
                        pair_across[{item.first,v[0].face}]=v[1].face;
                        pair_across[{item.first,v[1].face}]=v[0].face;
                    }
                }
            }
        }
        for(const auto& item:vertices) {
            auto a=item.first; const auto& incident=item.second;
            bool valid=true, contested=false; std::map<size_t,std::set<size_t>> links;
            std::map<size_t,std::set<size_t>> blind;                  // (cavity-corner classification) the owner-blind links alone
            bool owner_linked=false;
            for(auto f:incident) {
                const auto& row=faces[f]; size_t j=size_t(std::find(row.begin(),row.end(),a)-row.begin());
                for(auto b:{row[(j+row.size()-1)%row.size()],row[(j+1)%row.size()]}) {
                    auto e=edge(a,b); valid&=valid_edges.at(e);
                    if(edges.at(e).size()>2) {                         // (shared-feature classification) not a link
                        contested=true;
                        auto it=pair_across.find({e,f});                // (owner-paired classification) unless paired
                        if(it!=pair_across.end()) { links[f].insert(it->second); owner_linked=true; }
                        continue;
                    }
                    for(const auto& side:edges.at(e)) if(side.face!=f) { links[f].insert(side.face); blind[f].insert(side.face); }
                }
            }
            // Both ordinary and contested feature fans need components.
            // Incident-row order determines traversal; one sheet contains
            // all incident rows connected by the admitted fan links.
            auto components=[&](std::map<size_t,std::set<size_t>>& links_used) {
                std::vector<std::set<size_t>> out; std::set<size_t> placed;
                for(auto seed:incident) {                   // `incident` order, as in Python
                    if(placed.count(seed)) continue;
                    std::set<size_t> sheet; std::vector<size_t> stack{seed};
                    while(!stack.empty()) { auto f=stack.back(); stack.pop_back();
                        if(sheet.insert(f).second) for(auto g:links_used[f]) if(!sheet.count(g)) stack.push_back(g);
                    }
                    placed.insert(sheet.begin(),sheet.end()); out.push_back(sheet);
                }
                return out;
            };
            auto verdicts=[&](const std::vector<std::set<size_t>>& found,bool& every) {
                std::vector<std::pair<std::set<size_t>,bool>> resolved; every=true;
                for(const auto& sheet:found) {
                    bool good=true;
                    for(auto f:sheet) {
                        const auto& row=faces[f]; size_t j=size_t(std::find(row.begin(),row.end(),a)-row.begin());
                        for(auto b:{row[(j+row.size()-1)%row.size()],row[(j+1)%row.size()]}) {
                            auto e=edge(a,b); const auto& all=edges.at(e);
                            if(all.size()>2) {
                                std::vector<EdgeSide> mine;
                                for(const auto& side:all) if(sheet.count(side.face)) mine.push_back(side);
                                good&=(mine.size()==2 && mine[0].a==mine[1].b && mine[0].b==mine[1].a);
                            } else good&=valid_edges.at(e);
                        }
                    }
                    every&=good; resolved.push_back({sheet,good});
                }
                return resolved;
            };
            const auto sheets=components(links);
            if(!contested) {
                // (feature-fan classification) FeatureTopology.__post_init__ in imppy/contact/features.py. A fan that
                // falls apart with no contested edge is a bowtie. Without owners it stays
                // refused: a pinched single solid and two solids touching look the same and
                // only the first is ambiguous. (disconnected-owner classification) The split is admitted when every owner is
                // known and no owner has faces in two components -- feature-fan classification's one owner per
                // component is the special case; two cavity corners touching at a vertex, each
                // three faces of three survivors, are the case disconnected-owner classification adds.
                bool one=valid && sheets.size()==1;
                bool split=owner_of.size()==faces.size() && sheets.size()>1;
                std::set<FeatureId> claimed;
                if(split) for(const auto& sheet:sheets) {
                    std::set<FeatureId> group;
                    for(auto f:sheet) group.insert(owner_of[f]);
                    for(auto o:group) if(o<0 || !claimed.insert(o).second) { split=false; break; }
                    if(!split) break;
                }
                if(split) {
                    std::vector<std::pair<std::set<size_t>,bool>> parts;
                    for(const auto& sheet:sheets) {
                        bool good=true;
                        for(auto f:sheet) {
                            const auto& row=faces[f]; size_t j=size_t(std::find(row.begin(),row.end(),a)-row.begin());
                            for(auto b:{row[(j+row.size()-1)%row.size()],row[(j+1)%row.size()]})
                                good&=valid_edges.at(edge(a,b));
                        }
                        parts.push_back({sheet,good});
                    }
                    valid_vertices[a]=false;
                    vertex_sheets[a]=parts; edge_sheets[a]=parts;
                    continue;
                }
                valid_vertices[a]=one;
                vertex_sheets[a]={{std::set<size_t>(incident.begin(),incident.end()),one}};
                edge_sheets[a]=vertex_sheets[a];
                continue;
            }
            bool every=true;
            const auto resolved=verdicts(sheets,every);
            valid_vertices[a]=every && sheets.size()==1;
            vertex_sheets[a]=resolved; edge_sheets[a]=resolved;
            // (cavity-corner classification) A capped cavity corner: see FeatureTopology.__post_init__ in
            // imppy/contact/features.py, the reference. Only where owner-paired classification refuses a vertex it linked by
            // owners, and only if every owner-blind component is a good sheet, do the corner normals
            // take those components; the contested-edge shares keep owner-paired classification's (edge_sheets).
            if(owner_linked && !every) {
                bool blind_every=true;
                auto blind_resolved=verdicts(components(blind),blind_every);
                if(blind_every) vertex_sheets[a]=blind_resolved;
            }
        }
        build_plan();
    }
    size_t local_corner(size_t f,FeatureId a) const {
        return size_t(std::find(faces[f].begin(),faces[f].end(),a)-faces[f].begin());
    }
    void build_plan() {
        sheet_jobs.clear(); corner_job.assign(faces.size(),{});
        for(const auto& item:vertices) {
            const auto a=item.first;
            for(const auto& sheet:vertex_sheets.at(a)) {
                SheetJob job; job.verdict=sheet.second;
                for(auto f:item.second) if(sheet.first.count(f)) {
                    job.members.push_back({f,local_corner(f,a)}); corner_job[f][local_corner(f,a)]=sheet_jobs.size();
                }
                sheet_jobs.push_back(std::move(job));
            }
        }
        edge_shares.assign(faces.size(),{});
        for(size_t f=0;f<faces.size();++f) { const auto& loop=faces[f];
            for(size_t j=0;j<loop.size();++j) {
                const auto a=loop[j],b=loop[(j+1)%loop.size()]; auto e=edge(a,b); const auto& sides=edges.at(e);
                const std::vector<EdgeSide>* share=&sides;
                std::vector<EdgeSide> mine; EdgeShare es;
                if(sides.size()>2) {
                    // Use the sheet's share at both endpoints. Their edge
                    // partitions must agree; incompatible partitions refuse.
                    auto share_of=[&](const std::map<FeatureId,std::vector<std::pair<std::set<size_t>,bool>>>& found,
                                      std::vector<EdgeSide>& out) {
                        out.clear();
                        const std::set<size_t>* sa=nullptr; const std::set<size_t>* sb=nullptr;
                        for(const auto& sh:found.at(a)) if(sh.first.count(f)) { sa=&sh.first; break; }
                        for(const auto& sh:found.at(b)) if(sh.first.count(f)) { sb=&sh.first; break; }
                        if(sa && sb) for(const auto& side:sides)
                            if(sa->count(side.face) && sb->count(side.face)) out.push_back(side);
                        return out.size()==2 && out[0].a==out[1].b && out[0].b==out[1].a;
                    };
                    bool good=share_of(edge_sheets,mine);
                    if(!good && (vertex_sheets.at(a)!=edge_sheets.at(a) || vertex_sheets.at(b)!=edge_sheets.at(b))) {
                        // (cavity-corner classification) only an edge owner-paired classification refused: a share the capped corners' owner-blind
                        // sheets agree on at both ends is the edge's pair
                        std::vector<EdgeSide> blind;
                        if(share_of(vertex_sheets,blind)) { mine=blind; good=true; }
                    }
                    es.row15=good ? double(mine.size()) : -1.;
                    if(good) share=&mine;
                } else es.row15=valid_edges.at(e) ? double(sides.size()) : -1.;
                es.count=std::min<size_t>(2,share->size());
                for(size_t k=0;k<es.count;++k) {
                    const auto g=(*share)[k].face; es.face[k]=g; es.start[k]=local_corner(g,a); es.end[k]=local_corner(g,b);
                }
                edge_shares[f][j]=es;
            }
        }
    }
    // geometry() into caller-owned buffers reused from step to step: the same values in the
    // same order, without the per-call allocation of the rows, corners and angles and the NaN fill of every row
    // (about 45 % of the call on a cold cache). Every entry of `out` is written on every call -- the corner normals
    // by the sheet jobs (each face corner is a member of exactly one sheet of its vertex), row[15] and the present
    // edge shares by the edge plan, and NaN explicitly where geometry() left the fill: the shares an edge does not
    // have (count < 2) and a triangle's fourth row -- so a reused buffer carries nothing from the previous call.
    struct GeometryScratch { std::vector<std::array<V3,4>> corners; std::vector<std::array<double,4>> angles; };
    void geometry_into(const double* coordinates,size_t nv,std::vector<FeatureFields>& out,GeometryScratch& scratch) const {
        const double nan=std::numeric_limits<double>::quiet_NaN();
        out.resize(faces.size()); scratch.corners.resize(faces.size()); scratch.angles.resize(faces.size());
        auto& corners=scratch.corners; auto& angles=scratch.angles;
        const auto x=[&](FeatureId n) { if(n<0 || size_t(n)>=nv) throw std::invalid_argument("feature vertex out of range");
            return V3{coordinates[3*n],coordinates[3*n+1],coordinates[3*n+2]}; };
        for(auto f:order) { const auto& row=faces[f];
            for(size_t j=0;j<row.size();++j) {
                const auto a=row[j]; const auto u=sub(x(row[(j+1)%row.size()]),x(a));
                const auto v=sub(x(row[(j+row.size()-1)%row.size()]),x(a));
                const auto raw=cross(u,v); corners[f][j]=raw;
                angles[f][j]=std::atan2(norm3_red(raw),dot3_red(u,v));
            }
        }
        // the plan's sheet jobs: the same sums in the same order as the map walk
        // they replace (vertices in map order, sheets in stored order, members in incident
        // order), the same writes; the plan's edge shares: the same corner copies and row[15].
        for(const auto& job:sheet_jobs) {
            V3 total{};
            for(const auto& m:job.members) total=add(total,scl(angles[m.first][m.second],feature_unit(corners[m.first][m.second])));
            const auto normal=job.verdict ? feature_unit(total) : V3{nan,nan,nan};
            for(const auto& m:job.members) std::copy(normal.begin(),normal.end(),out[m.first][m.second].begin());
        }
        for(size_t f=0;f<faces.size();++f) {
            const size_t corners_f=faces[f].size();
            for(size_t j=0;j<corners_f;++j) {
                const auto& es=edge_shares[f][j]; auto& row=out[f][j];
                row[15]=es.row15;
                for(size_t k=0;k<es.count;++k) {
                    const auto& start=corners[es.face[k]][es.start[k]]; const auto& end=corners[es.face[k]][es.end[k]];
                    std::copy(start.begin(),start.end(),row.begin()+3+6*k);
                    std::copy(end.begin(),end.end(),row.begin()+6+6*k);
                }
                std::fill(row.begin()+3+6*es.count,row.begin()+15,nan);     // the shares this edge does not have
            }
            for(size_t j=corners_f;j<out[f].size();++j) out[f][j].fill(nan); // a triangle's fourth row
        }
    }
    // (one geometric body) ONE face's rows of geometry() with the faces excluded(g) contributing nothing: a vertex
    // pseudonormal sums only the kept members of its sheet job (incident order), a resolved edge row carries only its
    // kept shares (count 2 -> 1 at the rim of an excluded face), a refused row (-1) stays as geometry() writes it.
    // Nothing excluded: geometry()[face] bit for bit -- the same corner arithmetic and sums (features.py face_fields).
    template<class Excluded>
    FeatureFields face_fields(size_t face,const double* coordinates,size_t nv,const Excluded& excluded) const {
        if(face>=faces.size()) throw std::invalid_argument("invalid selected feature face");
        const auto x=[&](FeatureId n) { if(n<0 || size_t(n)>=nv) throw std::invalid_argument("feature vertex out of range");
            return V3{coordinates[3*n],coordinates[3*n+1],coordinates[3*n+2]}; };
        const auto corner=[&](size_t g,size_t j,double* angle) {
            const auto& row=faces[g]; const auto a=row[j];
            const auto u=sub(x(row[(j+1)%row.size()]),x(a));
            const auto v=sub(x(row[(j+row.size()-1)%row.size()]),x(a));
            const auto raw=cross(u,v);
            if(angle) *angle=std::atan2(norm3_red(raw),dot3_red(u,v));
            return raw;
        };
        return face_fields_from_corners(face,excluded,corner);
    }
    // The current endpoint's geometry_into() has already evaluated every corner and
    // angle. Filtering its rows changes only the kept members/shares, not that geometry.
    // The scratch must belong to this topology and this endpoint (as in the owner path).
    template<class Excluded>
    FeatureFields face_fields_prepared(size_t face,const GeometryScratch& scratch,const Excluded& excluded) const {
        if(face>=faces.size()) throw std::invalid_argument("invalid selected feature face");
        if(scratch.corners.size()!=faces.size() || scratch.angles.size()!=faces.size())
            throw std::invalid_argument("feature geometry scratch layout differs");
        const auto corner=[&](size_t g,size_t j,double* angle) {
            if(angle) *angle=scratch.angles[g][j];
            return scratch.corners[g][j];
        };
        return face_fields_from_corners(face,excluded,corner);
    }
private:
    template<class Excluded,class Corner>
    FeatureFields face_fields_from_corners(size_t face,const Excluded& excluded,const Corner& corner) const {
        const double nan=std::numeric_limits<double>::quiet_NaN();
        FeatureFields out;
        const size_t corners_f=faces[face].size();
        for(size_t j=0;j<corners_f;++j) {
            const auto& job=sheet_jobs[corner_job[face][j]];
            V3 total{};
            for(const auto& m:job.members) if(!excluded(m.first)) {
                double angle=0.; const auto raw=corner(m.first,m.second,&angle);
                total=add(total,scl(angle,feature_unit(raw)));
            }
            const auto normal=job.verdict ? feature_unit(total) : V3{nan,nan,nan};
            auto& row=out[j];
            std::copy(normal.begin(),normal.end(),row.begin());
            const auto& es=edge_shares[face][j];
            size_t count=0;
            for(size_t k=0;k<es.count;++k) {
                if(es.row15>=0 && excluded(es.face[k])) continue;
                const auto start=corner(es.face[k],es.start[k],nullptr),end=corner(es.face[k],es.end[k],nullptr);
                std::copy(start.begin(),start.end(),row.begin()+3+6*count);
                std::copy(end.begin(),end.end(),row.begin()+6+6*count);
                ++count;
            }
            row[15]=es.row15<0 ? es.row15 : double(count);
            std::fill(row.begin()+3+6*count,row.begin()+15,nan);
        }
        for(size_t j=corners_f;j<out.size();++j) out[j].fill(nan);
        return out;
    }
public:
    std::vector<FeatureFields> geometry(const double* coordinates,size_t nv) const {
        std::vector<FeatureFields> out; GeometryScratch scratch;
        geometry_into(coordinates,nv,out,scratch);
        return out;
    }
};
// the stars of the selected faces and each star patch's physical face index, built together under ONE lock
inline std::pair<std::shared_ptr<const FeatureStars>,std::shared_ptr<const std::vector<std::vector<size_t>>>>
borrow_feature_star_sets(const FeatureTopology& topology,const std::vector<FeatureId>& indices) {
    auto& cache=*topology.star_cache;
    std::lock_guard<std::mutex> guard(cache.mutex);
    if(cache.value && cache.physical && cache.indices==indices) return {cache.value,cache.physical};
    auto value=std::make_shared<FeatureStars>(); auto& out=*value;
    auto physical=std::make_shared<std::vector<std::vector<size_t>>>();
    for(auto index:indices) {
        if(index<0 || size_t(index)>=topology.faces.size()) throw std::invalid_argument("invalid selected feature face");
        std::set<size_t> incident;
        for(auto node:topology.faces[index]) for(auto face:topology.vertices.at(node)) incident.insert(face);
        std::vector<size_t> sorted(incident.begin(),incident.end());
        std::sort(sorted.begin(),sorted.end(),[&](size_t a,size_t b) {
            auto ka=topology.faces[a],kb=topology.faces[b]; std::sort(ka.begin(),ka.end()); std::sort(kb.begin(),kb.end()); return ka<kb;
        });
        out.emplace_back(); for(auto face:sorted) out.back().push_back(topology.faces[face]);
        physical->push_back(std::move(sorted));
    }
    cache.indices=indices; cache.value=value; cache.physical=physical;
    return {value,physical};
}
inline std::shared_ptr<const FeatureStars> borrow_feature_stars(const FeatureTopology& topology,const std::vector<FeatureId>& indices) {
    return borrow_feature_star_sets(topology,indices).first;
}
inline FeatureStars feature_stars(const FeatureTopology& topology,const std::vector<FeatureId>& indices) {
    return *borrow_feature_stars(topology,indices);
}
struct FeatureSupport { size_t count=0,a=0,b=0; };
inline FeatureSupport feature_support(const FeatureFields& data,const std::vector<double>& weights) {
    const auto n=weights.size(); FeatureSupport support;
    if(n!=3 && n!=4) throw std::invalid_argument("invalid shared-feature weights");
    for(size_t j=0;j<n;++j) {
        if(!std::isfinite(weights[j]) || weights[j]<0) throw std::invalid_argument("invalid shared-feature weights");
        if(weights[j]>0) {
            if(support.count==0) support.a=j;
            else if(support.count==1) support.b=j;
            ++support.count;
        }
    }
    if(support.count==1) return support;
    if(support.count==2) {
        auto& a=support.a; auto& b=support.b;
        if((b+1)%n==a) std::swap(a,b);
        if((a+1)%n!=b) return {};
        const double count=data[a][15];
        if(count!=-1 && count!=1 && count!=2)
            throw ContactFeatureRefused("invalid/nonmanifold shared contact edge");
        return support;
    }
    if(support.count>2) return {};
    throw std::invalid_argument("empty shared-feature weights");
}
inline bool feature_normal_supported(const FeatureFields& data,const std::vector<double>& weights,
                                     const FeatureSupport& support,V3& normal) {
    normal={};
    if(support.count==1) std::copy_n(data[support.a].begin(),3,normal.begin());
    else if(support.count==2) {
        const auto a=support.a,b=support.b;
        const auto& row=data[a]; const double count=row[15];
        if(count==-1) throw ContactFeatureGeometryUnresolved(FeatureGeometryFailure::edge);
        if(count!=1 && count!=2) throw ContactFeatureRefused("invalid/nonmanifold shared contact edge");
        const double t=weights[b]/(weights[a]+weights[b]);
        for(int k=0;k<int(count);++k) {
            V3 raw{}; for(int d=0;d<3;++d) raw[d]=(1.-t)*row[3+6*k+d]+t*row[6+6*k+d];
            normal=add(normal,feature_unit(raw));
        }
        normal=feature_unit(normal);
    } else return false;
    if(!finite3(normal)) throw ContactFeatureGeometryUnresolved(FeatureGeometryFailure::normal);
    return true;
}
inline bool feature_normal(const FeatureFields& data,const std::vector<double>& weights,V3& normal) {
    return feature_normal_supported(data,weights,feature_support(data,weights),normal);
}
inline bool classify_feature(const FeatureFields& data,const std::vector<double>& weights,
                             const V3& delta,double distance2,double& gap,double& dip) {
    V3 normal{}; if(!feature_normal(data,weights,normal)) return false;
    const double side=dot3_red(delta,normal);
    if(!std::isfinite(side) || !std::isfinite(distance2) || distance2<0)
        throw std::invalid_argument("invalid shared-feature distance");
    if(side==0 && distance2>0) throw std::invalid_argument("ambiguous shared contact side");
    gap=std::copysign(std::sqrt(distance2),side); dip=0.; return true;
}
inline bool shared_feature(const std::vector<double>& weights) {
    std::vector<size_t> active;
    for(size_t j=0;j<weights.size();++j) if(weights[j]>0) active.push_back(j);
    return active.size()==1 || (active.size()==2 &&
        ((active[0]+1)%weights.size()==active[1] || (active[1]+1)%weights.size()==active[0]));
}
// IDs share one numbering space; coordinates do not establish identity.
template<class A,class B>
inline bool same_feature(const std::vector<A>& vertices,const std::vector<double>& weights,
                         const std::vector<B>& other,const std::vector<double>& other_weights) {
    if(!shared_feature(weights) || !shared_feature(other_weights)) return false;
    std::set<FeatureId> a,b;
    for(size_t j=0;j<weights.size();++j) if(weights[j]>0) a.insert(FeatureId(vertices[j]));
    for(size_t j=0;j<other_weights.size();++j) if(other_weights[j]>0) b.insert(FeatureId(other[j]));
    return a==b;
}
// Scratch belongs to one query in one evaluation, never persistent history.
// Oriented loops preserve the scalar patch arithmetic. Counters count solves.
using FeatureProjections=std::map<FeatureLoop,std::pair<double,double>>;
// the patch that blocked a feature:
// filled at eligible()'s `return false` for the selection witness; no solve and no counter added
struct FeatureBlocker { FeatureLoop patch; double other2=NAN,allowance=NAN; };
inline FeatureFields reorder_feature_fields(const FeatureLoop&,const FeatureLoop&,const FeatureFields&);
// Immutable endpoint snapshot. The tree only removes faces whose enclosing box
// is already beyond the original cap. Exact projections still run in shadow
// order, including first-face custody at equal distances. Nonfinite boxes
// bypass tree pruning and retain the scalar path's projection/refusal.
struct ShadowGeometry {
    struct Face {
        size_t physical;
        int reason;
        std::vector<V3> points;
        V3 lower{},upper{},normal{};
        bool bounded=true;
    };
    struct Branch { V3 lower,upper; size_t begin,end,left=0,right=0; };
    std::vector<Face> faces;
    std::vector<size_t> order,unbounded;
    std::vector<Branch> branches;

    static double box_d2(const V3& lo,const V3& hi,const V3& x) {
        double box=0.;
        for(int d=0;d<3;++d) {
            double gap=lo[d]-x[d]; const double b=x[d]-hi[d];
            if(b>gap) gap=b;
            if(0.>gap) gap=0.;
            box+=gap*gap;
        }
        return box;
    }
    size_t build(size_t begin,size_t end) {
        Branch branch{faces[order[begin]].lower,faces[order[begin]].upper,begin,end};
        for(size_t k=begin+1;k<end;++k) for(int d=0;d<3;++d) {
            branch.lower[d]=std::min(branch.lower[d],faces[order[k]].lower[d]);
            branch.upper[d]=std::max(branch.upper[d],faces[order[k]].upper[d]);
        }
        const size_t at=branches.size(); branches.push_back(branch);
        if(end-begin>16) {
            int axis=0;
            for(int d=1;d<3;++d) if(branch.upper[d]-branch.lower[d]>branch.upper[axis]-branch.lower[axis]) axis=d;
            const size_t middle=begin+(end-begin)/2;
            std::nth_element(order.begin()+begin,order.begin()+middle,order.begin()+end,[&](size_t a,size_t b) {
                return .5*faces[a].lower[axis]+.5*faces[a].upper[axis]
                     < .5*faces[b].lower[axis]+.5*faces[b].upper[axis];
            });
            const size_t left=build(begin,middle),right=build(middle,end);
            branches[at].left=left; branches[at].right=right;
        }
        return at;
    }
    void finish() {
        for(size_t k=0;k<faces.size();++k) (faces[k].bounded ? order : unbounded).push_back(k);
        if(!order.empty()) build(0,order.size());
    }
    std::vector<size_t> query(const V3& x,double cap2) const {
        std::vector<size_t> rows=unbounded,stack;
        if(!branches.empty()) stack.push_back(0);
        while(!stack.empty()) {
            const auto& branch=branches[stack.back()]; stack.pop_back();
            if(box_d2(branch.lower,branch.upper,x)>cap2) continue;
            if(branch.left) { stack.push_back(branch.right); stack.push_back(branch.left); }
            else for(size_t k=branch.begin;k<branch.end;++k) {
                const size_t row=order[k]; const auto& face=faces[row];
                if(!(box_d2(face.lower,face.upper,x)>cap2)) rows.push_back(row);
            }
        }
        std::sort(rows.begin(),rows.end());
        return rows;
    }
};
struct FeatureEvidence {
    std::vector<FeatureLoop> loops;
    std::vector<FeatureFields> fields;
    std::vector<std::vector<FeatureLoop>> stars;
    std::shared_ptr<const FeatureStars> shared_stars;
    std::vector<FeatureLoop> anchors;
    const double* coordinates=nullptr;
    size_t nv=0;
    std::shared_ptr<const std::vector<double>> coordinate_owner;
    // (one geometric body) the selected faces that are not lanes this step, by physical index: they block no
    // lane and contribute to no feature normal (rows() recomputes an unprepared lane whose star touches one).
    std::function<bool(size_t)> excluded;
    bool any_excluded=false;    // `excluded` holds a face this step (features.py: the frozenset non-empty)
    // Owner-only authority: fields already include this endpoint's exclusions
    // and anchor order. Generic/serial evidence remains unfiltered by default.
    bool fields_filtered=false;
    const FeatureTopology* topology=nullptr;        // with `physical` (each selected face's physical index) and
    std::vector<FeatureId> physical;                // `star_physical` (aligned with the stars): set with `excluded`
    std::shared_ptr<const std::vector<std::vector<size_t>>> star_physical;
    // every physical face that is not a lane, in physical index order, with its
    // reason (0 eroded / floor, 1 validity, 2 noncontact): the closed surface's other faces (features.py shadow)
    std::vector<std::pair<size_t,int>> shadow;
    std::shared_ptr<const ShadowGeometry> shadow_geometry;
    // NodalDomainFields calls this after rebuilding the endpoint's shadow list.
    // Other feature consumers keep their existing uncached coordinate contract.
    void prepare_shadow_geometry() {
        if(shadow.empty()) { shadow_geometry.reset(); return; }
        auto geometry=std::make_shared<ShadowGeometry>();
        geometry->faces.reserve(shadow.size());
        for(const auto& [g,reason]:shadow) {
            const auto& loop=topology->faces.at(g);
            ShadowGeometry::Face face; face.physical=g; face.reason=reason;
            face.points.reserve(loop.size());
            for(auto node:loop) {
                if(node<0 || size_t(node)>=nv) throw std::invalid_argument("shadow face vertex out of range");
                const V3 point{coordinates[3*node],coordinates[3*node+1],coordinates[3*node+2]};
                for(double value:point) face.bounded=face.bounded && std::isfinite(value);
                face.points.push_back(point);
            }
            face.lower=face.upper=face.points[0];
            for(const auto& q:face.points) for(int d=0;d<3;++d) {
                face.lower[d]=pyfloat::npmin(face.lower[d],q[d]);
                face.upper[d]=pyfloat::npmax(face.upper[d],q[d]);
            }
            if(face.bounded) face.normal=polygon_normal_newell(face.points);
            geometry->faces.push_back(std::move(face));
        }
        geometry->finish(); shadow_geometry=std::move(geometry);
    }
    // the shadow face g's squared distance to x at `coords` when its box lies within cap2 (else +inf); nts.py rim_test /
    // rim_test uses the same arithmetic: the box gap per axis max(lo - x, x - hi, 0), summed in order
    double shadow_face_d2(size_t g,const double* coords,size_t n,const V3& x,double cap2,CpStats& stats,double* radius) const {
        const auto& loop=topology->faces.at(g);
        std::vector<V3> points; points.reserve(loop.size());
        for(auto node:loop) {
            if(node<0 || size_t(node)>=n) throw std::invalid_argument("shadow face vertex out of range");
            points.push_back(V3{coords[3*node],coords[3*node+1],coords[3*node+2]});
        }
        V3 lo=points[0],hi=points[0];
        for(const auto& q:points) for(int d=0;d<3;++d) { lo[d]=pyfloat::npmin(lo[d],q[d]); hi[d]=pyfloat::npmax(hi[d],q[d]); }
        double box=0.;
        for(int d=0;d<3;++d) {       // Python's max(a, b, 0.): the first maximum in argument order
            double gap=lo[d]-x[d]; const double b=x[d]-hi[d];
            if(b>gap) gap=b;
            if(0.>gap) gap=0.;
            box+=gap*gap;
        }
        if(box>cap2) return INFINITY;
        const auto other=face_closest_eval(points,polygon_normal_newell(points),x,std::nullopt,std::nullopt,false,stats);
        if(!std::isfinite(other.dist2) || other.dist2<0) throw std::invalid_argument("invalid shadow face projection");
        if(radius) {
            *radius=std::max({std::abs(x[0]),std::abs(x[1]),std::abs(x[2])});
            for(const auto& q:points) for(auto value:q) *radius=std::max(*radius,std::abs(value));
        }
        return other.dist2;
    }
    // whether the selected lane certifies its side at x (every shadow face farther by the eligibility allowance; a
    // shadow face beyond twice the lane's distance by its box is not evaluated): nullopt, or the rim (d2 of the nearest
    // shadow face, its reason) -- nts.py rim_test
    struct RimHit { double first; int second; };
    std::optional<RimHit> rim_test(const V3& x,double d2_sel,CpStats& stats,size_t* winning_face=nullptr) const {
        std::optional<RimHit> best;
        if(winning_face) *winning_face=std::numeric_limits<size_t>::max();
        if(shadow.empty()) return best;
        const double eps=std::numeric_limits<double>::epsilon();
        if(shadow_geometry) {
            for(size_t row:shadow_geometry->query(x,4.*d2_sel)) {
                const auto& face=shadow_geometry->faces[row];
                if(ShadowGeometry::box_d2(face.lower,face.upper,x)>4.*d2_sel) continue;
                const auto normal=face.bounded ? face.normal : polygon_normal_newell(face.points);
                const auto other=face_closest_eval(face.points,normal,x,std::nullopt,std::nullopt,false,stats);
                const double other2=other.dist2;
                if(!std::isfinite(other2) || other2<0) throw std::invalid_argument("invalid shadow face projection");
                double radius=std::max({std::abs(x[0]),std::abs(x[1]),std::abs(x[2])});
                for(const auto& q:face.points) for(auto value:q) radius=std::max(radius,std::abs(value));
                const double d2=std::max(d2_sel,other2);
                const double allowance=256.*eps*((d2+std::sqrt(d2)*radius)+eps*radius*radius);
                if(other2-allowance<=d2_sel) {
                    if(!best || other2<best->first) {
                        best=RimHit{other2,face.reason};
                        if(winning_face) *winning_face=face.physical;
                    }
                }
            }
            return best;
        }
        for(const auto& [g,reason]:shadow) {
            double radius=0.;
            const double other2=shadow_face_d2(g,coordinates,nv,x,4.*d2_sel,stats,&radius);
            if(!std::isfinite(other2)) continue;
            const double d2=std::max(d2_sel,other2);
            const double allowance=256.*eps*((d2+std::sqrt(d2)*radius)+eps*radius*radius);
            if(other2-allowance<=d2_sel) {
                if(!best || other2<best->first) {
                    best=RimHit{other2,reason};
                    if(winning_face) *winning_face=g;
                }
            }
        }
        return best;
    }
    // whether the closest point's feature (the vertices of positive weight) lies on an excluded patch of the face's
    // star: the feature is then one-sided (features.py rim_feature)
    bool rim_feature(size_t face,const std::vector<double>& ordered) const {
        if(!excluded || !star_physical) return false;
        const auto& support=shared_stars ? *shared_stars : stars;
        const auto& anchor=anchors.empty() ? loops.at(face) : anchors.at(face);
        std::set<FeatureId> active;
        for(size_t j=0;j<ordered.size();++j) if(ordered[j]>0) active.insert(anchor[j]);
        for(size_t k=0;k<support.at(face).size();++k) {
            const auto& patch=support[face][k];
            bool incident=true; for(auto node:active) if(std::find(patch.begin(),patch.end(),node)==patch.end()) incident=false;
            if(incident && excluded((*star_physical)[face][k])) return true;
        }
        return false;
    }
    FeatureFields rows(size_t face) const {
        if(excluded) {
            if(!topology || !star_physical || face>=physical.size() || face>=star_physical->size())
                throw std::invalid_argument("feature exclusion without its physical topology");
            if(!fields_filtered) for(auto g:(*star_physical)[face]) if(excluded(g)) {
                const auto raw=topology->face_fields(size_t(physical[face]),coordinates,nv,excluded);
                return anchors.empty() ? raw : reorder_feature_fields(topology->faces.at(size_t(physical[face])),anchors.at(face),raw);
            }
        }
        return fields.at(face);
    }
    bool eligible(size_t face,const std::vector<double>& vertices,const std::vector<double>& weights,
                  const V3& point,double distance2,CpStats& stats,FeatureProjections* projections=nullptr,
                  FeatureBlocker* blocker=nullptr) const {
        if(!shared_feature(weights)) return true;
        if(!std::isfinite(distance2) || distance2<0 || !std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2]))
            throw std::invalid_argument("invalid shared-feature distance");
        const auto& support=shared_stars ? *shared_stars : stars;
        if(face>=loops.size() || support.size()!=loops.size() || !coordinates ||
           vertices.size()!=loops[face].size() || weights.size()!=vertices.size())
            throw std::invalid_argument("missing physical feature support");
        const auto& anchor=anchors.empty() ? loops[face] : anchors.at(face);
        if(anchor.size()!=loops[face].size()) throw std::invalid_argument("invalid physical feature anchors");
        std::set<FeatureId> active;
        std::vector<double> ordered;
        for(size_t j=0;j<loops[face].size();++j) {
            auto at=std::find(vertices.begin(),vertices.end(),double(loops[face][j]));
            if(at==vertices.end()) throw std::invalid_argument("feature evidence misses selected vertex");
            if(weights[size_t(at-vertices.begin())]>0) active.insert(anchor[j]);
            ordered.push_back(weights[size_t(at-vertices.begin())]);
        }
        // Malformed payloads still refuse before projection. The explicit
        // unresolved-geometry marker is only needed if a strictly closer
        // incident patch cannot prove this feature irrelevant.
        const auto data=rows(face);
        const auto feature=feature_support(data,ordered);
        bool seen=false;
        for(size_t k=0;k<support[face].size();++k) {
            const auto& patch=support[face][k];
            bool incident=true; for(auto node:active) if(std::find(patch.begin(),patch.end(),node)==patch.end()) incident=false;
            if(!incident) continue;
            if(excluded && excluded((*star_physical)[face][k])) continue;     // not a lane: not in contact's body
            if(patch.size()!=3 && patch.size()!=4) throw std::invalid_argument("invalid physical feature patch");
            seen=true;
            double other2,radius;
            auto cached=projections ? projections->find(patch) : FeatureProjections::iterator{};
            if(projections && cached!=projections->end()) {
                other2=cached->second.first; radius=cached->second.second;
            } else {
                std::vector<V3> points;
                radius=std::max({std::abs(point[0]),std::abs(point[1]),std::abs(point[2])});
                for(auto node:patch) {
                    if(node<0 || size_t(node)>=nv) throw std::invalid_argument("physical feature vertex out of range");
                    V3 x{coordinates[3*node],coordinates[3*node+1],coordinates[3*node+2]}; points.push_back(x);
                    for(auto value:x) radius=std::max(radius,std::abs(value));
                }
                auto other=face_closest_eval(points,polygon_normal_newell(points),point,std::nullopt,std::nullopt,false,stats);
                other2=other.dist2;
                if(!std::isfinite(other2) || other2<0) throw std::invalid_argument("invalid physical feature projection");
                if(projections) projections->emplace(patch,std::make_pair(other2,radius));
            }
            double d2=std::max(distance2,other2),eps=std::numeric_limits<double>::epsilon();
            double allowance=256.*eps*((d2+std::sqrt(d2)*radius)+eps*radius*radius);
            if(other2<distance2-allowance) {
                if(blocker) { blocker->patch=patch; blocker->other2=other2; blocker->allowance=allowance; }
                return false;
            }
        }
        if(!seen) throw std::invalid_argument("physical feature support misses its incident patches");
        V3 normal; feature_normal_supported(data,ordered,feature,normal);
        return true;
    }
    std::vector<double> ordered_weights(size_t face,const std::vector<double>& vertices,
                                        const std::vector<double>& weights) const {
        if(face>=loops.size() || fields.size()!=loops.size() || vertices.size()!=weights.size() ||
           vertices.size()!=loops[face].size()) throw std::invalid_argument("feature evidence and selected face disagree");
        std::vector<double> ordered;
        for(auto node:loops[face]) {
            auto found=std::find(vertices.begin(),vertices.end(),double(node));
            if(found==vertices.end()) throw std::invalid_argument("feature evidence misses selected vertex");
            ordered.push_back(weights[size_t(found-vertices.begin())]);
        }
        return ordered;
    }
    void check_normal(size_t face,const std::vector<double>& vertices,const std::vector<double>& weights) const {
        const auto ordered=ordered_weights(face,vertices,weights);
        V3 normal; feature_normal(rows(face),ordered,normal);
    }
    bool classify(size_t face,const std::vector<double>& vertices,const std::vector<double>& weights,
                  const V3& delta,double distance2,double& gap,double& dip) const {
        const auto ordered=ordered_weights(face,vertices,weights);
        // only a shared feature reads the rows: an interior point certifies nothing more
        if(!shared_feature(ordered)) return classify_feature(fields[face],ordered,delta,distance2,gap,dip);
        const auto data=rows(face);
        if(rim_feature(face,ordered)) {
            // (rim rule) a one-sided feature's side is not a certificate (the rim rule decides it): an exactly
            // tangent point is provisionally outside, not refused (features.py classify the same)
            V3 normal{};
            if(feature_normal(data,ordered,normal) && dot3_red(delta,normal)==0 && distance2>0) {
                gap=std::sqrt(distance2); dip=0.; return true;
            }
        }
        return classify_feature(data,ordered,delta,distance2,gap,dip);
    }
};
inline bool feature_eligible(const FeatureTopology& topology,FeatureId face,const double* coordinates,size_t nv,
                             const std::vector<double>& weights,const V3& point,double d2,CpStats& stats) {
    FeatureEvidence evidence;
    evidence.stars=feature_stars(topology,{face});
    evidence.loops={topology.faces.at(face)}; evidence.fields={topology.geometry(coordinates,nv).at(face)};
    evidence.coordinates=coordinates; evidence.nv=nv;
    const auto& loop=evidence.loops.front();
    return evidence.eligible(0,std::vector<double>(loop.begin(),loop.end()),weights,point,d2,stats);
}
inline FeatureFields reorder_feature_fields(const FeatureLoop& source,const FeatureLoop& target,const FeatureFields& fields) {
    if(source.size()!=target.size() || std::set<FeatureId>(source.begin(),source.end())!=std::set<FeatureId>(target.begin(),target.end()))
        throw std::invalid_argument("feature loop mismatch");
    FeatureFields out; for(auto& row:out) row.fill(NAN);
    for(size_t j=0;j<target.size();++j) {
        const auto a=target[j],b=target[(j+1)%target.size()];
        const size_t k=size_t(std::find(source.begin(),source.end(),a)-source.begin());
        std::copy_n(fields[k].begin(),3,out[j].begin());
        if(source[(k+1)%source.size()]==b) std::copy(fields[k].begin()+3,fields[k].end(),out[j].begin()+3);
        else if(source[(k+source.size()-1)%source.size()]==b) {
            const auto& row=fields[(k+source.size()-1)%source.size()]; out[j][15]=row[15];
            for(size_t side=0;side<2;++side) {
                std::copy_n(row.begin()+6+6*side,3,out[j].begin()+3+6*side);
                std::copy_n(row.begin()+3+6*side,3,out[j].begin()+6+6*side);
            }
        } else throw std::invalid_argument("feature loop is not a cyclic permutation");
    }
    return out;
}
} // namespace ck
