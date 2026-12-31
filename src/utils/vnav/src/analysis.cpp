#include "analysis.h"
#include "device.h"
#include "visibility.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include "parallel.h"
#include <numeric>
#include <numbers>
#include <optional>

namespace vnav {
namespace {
constexpr Byte inCover = 1, exposed = 8;
constexpr Byte potential = 1, complete = 2;

bool covered(const World& world, Vec p) {
    p.z += humanHeight/2;
    if (world.collision.trace(p,p+Vec{0,0,20}).blocked()) return true;
    int hits = 0;
    for (int i = 0; i < 16; ++i) {
        float angle = i * std::numbers::pi_v<float> / 8;
        Vec end = p+Vec{100*std::cos(angle),100*std::sin(angle),humanHeight/2};
        if (world.collision.trace(p,end).blocked() && ++hits >= 8) return true;
    }
    return false;
}

void hidingSpots(const World& world, Mesh& mesh) {
    Id next = 0;
    for (std::size_t i = 0; i < mesh.size(); ++i) {
        auto& a = mesh[i];
        auto corners = a.bounds.corners();
        for (int c = 0; c < 4; ++c) {
            // Each of the two incident edges must be closed within 20 units.
            bool open = false;
            for (int side : {c, (c + 3) % 4}) {
                for (auto j : a.adjacent[side]) {
                    const auto& back = mesh[j].adjacent[side^2];
                    if (std::find(back.begin(),back.end(),i) == back.end())
                        continue;
                    Rect b = mesh[j].bounds;
                    Point p = corners[c];
                    if (side == North || side == South) open |= p.x > b.left-20 && p.x < b.right+20;
                    else open |= p.y > b.top-20 && p.y < b.bottom+20;
                }
            }
            if (open) continue;
            Point pos{corners[c].x + (c == 0 || c == 3 ? step/2 : -step/2),
                      corners[c].y + (c < 2 ? step/2 : -step/2)};
            if (std::any_of(a.spots.begin(), a.spots.end(), [&](Spot s) {
                    return (atHeight(s.pos,s.z)-atHeight(pos,a.z[c])).lengthSq() < 30*30;
                })) continue;
            a.spots.push_back({next++,pos,a.z[c],covered(world,atHeight(pos,a.z[c])) ? inCover : exposed});
        }
    }
}

bool collinear(Vec a, Vec b) {
    return a.dot(b) >= .98f * std::sqrt(a.lengthSq()*b.lengthSq()) && a.dot(b) > 0;
}

constexpr Vec eyeOffset{0,0,eye};
bool partiallyVisible(const World& world, Vec p, const Area& target, bool exact,
                      Collision::BrushHint& hint, const Candidates* list = nullptr) {
    auto blocked = [&](Vec end,const Candidates* candidates = nullptr) {
        if (exact) return world.collision.traceHull(p,end,{},Query::Vision).blocked();
        if (candidates && candidates->usable()) return world.collision.blocked(p,end,candidates);
        return world.collision.blocked(p,end,Query::Vision,hint);
    };
    Vec center = target.center()+eyeOffset;
    if (!blocked(center,list)) return true;
    auto corners = target.bounds.corners();
    for (int k = 0; k < 4; ++k) {
        Vec c = atHeight(corners[k],target.z[k])+eyeOffset;
        // IsPartiallyVisible applies the eye offset a second time to the
        // corner trace (but not to its angular rejection test).
        if (!collinear(center-p,c-p) && !blocked(c+eyeOffset)) return true;
    }
    return false;
}

template<class Blocked>
bool cornersHidden(Bounds bounds, const Area& viewer, Blocked blocked) {
    // Even a single potentially visible corner invalidates the shortcut.
    auto v = viewer.bounds.corners();
    Vec eyePos = viewer.center()+eyeOffset;
    Vec closest{std::clamp(eyePos.x,bounds.lo.x,bounds.hi.x),
                std::clamp(eyePos.y,bounds.lo.y,bounds.hi.y),
                std::clamp(eyePos.z,bounds.lo.z,bounds.hi.z)};
    // If the corner lies in a sphere of radius < sin(acos(.98))
    // times the minimum range, the SDK rejects it as collinear for
    // every ray origin. Round down slightly for the float dot product.
    float radiusSq = .039f*(eyePos-closest).lengthSq();
    for (int i = 0; i < 4; ++i) {
        Vec corner = atHeight(v[i],viewer.z[i])+eyeOffset;
        if ((corner-eyePos).lengthSq() < radiusSq) continue;
        if (!blocked(corner+eyeOffset)) return false;
    }
    return true;
}

// The centre test is always performed separately: during subdivision its
// Z can differ from a point sampled on the final bilinear surface.
struct Samples {
    const World& world;
    const Area& subject;
    const Area& viewer;
    Vec center, d;
    bool far, any, all;
    const std::optional<Rect>& embedded;
    Collision::BrushHint& hint;

    Vec eyeAt(Point p) const { return atHeight(p,ground(subject,p)+eye); }
    bool skip(Vec p) const { return far && collinear(p-center,d); }

    bool uniform(Rect r, Candidates& list) {
        auto corners = r.corners();
        Bounds bounds{eyeAt(corners[0]),eyeAt(corners[0])};
        bool tested = false;
        for (auto c : corners) {
            Vec p = eyeAt(c);
            bounds.include(p);
            tested |= !skip(p);
        }
        // No inference from a skipped point. In particular the SDK can
        // ignore an entire small block far away from the viewer.
        if (!tested) return false;
        auto& scene = world.collision;
        auto result = scene.beam(bounds,viewer.center()+eyeOffset,&list);
        if (result == Beam::Clear) { any = true; return true; }
        if (result != Beam::Blocked) return false;
        if (!cornersHidden(bounds,viewer,[&](Vec to) {
            return scene.beam(bounds,to) == Beam::Blocked;
        })) return false;
        all = false;
        return true;
    }

    void visit(Rect r) {
        if (any && !all) return;
        // A single embedded sample must not turn a whole plaza into
        // individual nearest-hit rays. Keep the exact test only on
        // subdivisions that touch the affected part of the sample grid.
        bool exact = embedded && r.right>=embedded->left && r.left<=embedded->right &&
                     r.bottom>=embedded->top && r.top<=embedded->bottom;
        Candidates list;
        float size = (r.width()+step)*(r.height()+step);
        if (size >= step*step*6 && !exact && uniform(r,list)) return;
        // A shortlist still costs one test per sample and per shape.
        // On large flat areas, subdividing to prove entire patches clear
        // or hidden is much cheaper than iterating up to 2500 samples.
        if (size >= step*step*24 && (!list.usable() || size >= step*step*96)) {
            Rect first = r, second = r;
            if (r.width() > r.height()) {
                first.right = r.left + std::floor(r.width()/(2*step))*step;
                second.left = first.right+step;
            } else {
                first.bottom = r.top + std::floor(r.height()/(2*step))*step;
                second.top = first.bottom+step;
            }
            visit(first);
            visit(second);
            return;
        }
        for (float y = r.top; y <= r.bottom; y += step) {
            for (float x = r.left; x <= r.right; x += step) {
                if (any && !all) return;
                Vec p = eyeAt({x,y});
                // The exact centre was already evaluated, including the
                // four corner rays. Do not assume the interpolated Z agrees.
                if (skip(p) || (p.x==center.x && p.y==center.y && p.z==center.z)) continue;
                if (partiallyVisible(world,p,viewer,exact,hint,&list)) any = true;
                else all = false;
            }
        }
    }
};

struct ViewSource {
    Vec center, adjust, half;
    Rect samples;
    Bounds origins;
    bool testHull, testCenter = false;
    std::optional<Rect> embedded;

    ViewSource(const Collision& scene,const Area& a) {
        center = a.center()+eyeOffset;
        Rect r = a.bounds;
        auto [lo,hi] = std::minmax_element(a.z.begin(),a.z.end());
        Vec mins = Vec{r.left,r.top,*lo+eye}-center;
        Vec maxs = Vec{r.right,r.bottom,float(*hi+eye+0.1)}-center;
        adjust = (maxs+mins)*.5f;
        half = (maxs-mins)*.5f;
        Vec start = center+adjust;
        testHull = scene.traceHull(start,start,half,Query::Vision).solid;

        samples = r.expand(-step/2,-step/2);
        origins = {center,center};
        if (hasSamples()) {
            origins.include({samples.left,samples.top,*lo+eye});
            origins.include({samples.right,samples.bottom,*hi+eye});
        }
        if (!scene.mayStartSolid(origins)) return;

        // Each point can start inside a different solid. Bound their
        // grid positions once, separately from the pre-snap centre.
        auto inside = [&](Vec p) { return scene.traceHull(p,p,{},Query::Vision).solid; };
        testCenter = inside(center);
        for (float y=samples.top; y<=samples.bottom; y+=step) {
            for (float x=samples.left; x<=samples.right; x+=step) {
                if (!inside({x,y,ground(a,{x,y})+eye})) continue;
                if (!embedded) embedded = Rect{x,y,x,y};
                embedded->left = std::min(embedded->left,x);
                embedded->right = std::max(embedded->right,x);
                embedded->bottom = y; // scanning in increasing Y
            }
        }
    }
    bool hasSamples() const { return samples.width()>=0 && samples.height()>=0; }
};

Byte visibility(const World& world, const Area& subject, const Area& viewer,
                const ViewSource& source, Collision::BrushHint& hint,
                Byte provisional = SightDevice::unresolved) {
    if (provisional<SightDevice::checkHull) return provisional;
    const auto& [center,adjust,half,r,origins,testHull,testCenter,embedded] = source;
    Rect v = viewer.bounds;
    auto interior = [&](Vec p) { return p.x>v.left && p.x<v.right && p.y>v.top && p.y<v.bottom; };
    // The closest point has the same XY as the centre in this case.
    // Even a stopped hull satisfies the SDK's endpoint test.
    if (interior(center)) return complete;
    Point closest{std::clamp(center.x,v.left,v.right),std::clamp(center.y,v.top,v.bottom)};
    Vec target = atHeight(closest,ground(viewer,closest)+eye);
    // For an outside centre, the move ends at the near face of the box.
    // Float reconstruction can round past it; check the farthest possible
    // end point before relying on the cheap Boolean test.
    if (testHull || (target.x==center.x && target.y==center.y) || interior(center+(target-center))) {
        auto hit = world.collision.traceHull(center+adjust,target+adjust,half,Query::Vision);
        if (hit.fraction==1 || interior(center+(target-center)*hit.fraction)) return complete;
    } else if (!world.collision.sweepBlocked(center+adjust,target+adjust,half,hint)) {
        return complete;
    }
    if (provisional!=SightDevice::unresolved) return provisional&3;
    if (hint.known() && !testCenter && !embedded) {
        auto hidden = [&](Vec to) { return world.collision.shields(hint,origins,to,Query::Vision); };
        if (hidden(viewer.center()+eyeOffset) && cornersHidden(origins,viewer,hidden)) return 0;
    }
    const bool seen = partiallyVisible(world,center,viewer,testCenter,hint);
    Vec d = subject.center()-viewer.center();
    Samples samples{world,subject,viewer,center,d,d.lengthSq() > 1000*1000,seen,seen,embedded,hint};
    if (source.hasSamples()) samples.visit(r);
    return samples.any ? (samples.all ? potential | complete : potential) : 0;
}

// A zero in a full row means absent. In an inherited row it is
// an explicit cancellation, so never pack differences into a bitmap.
constexpr std::size_t maxDelta = 64;
bool difference(const SightRow& here, const SightRow& base, SightList& out) {
    if (here.size()>base.size()+maxDelta || base.size()>here.size()+maxDelta) return false;
    out.clear();
    if (!here.packed.empty() && !base.packed.empty()) {
        for (std::size_t i=0; i<here.packed.size(); ++i) {
            auto changed = here.packed[i]^base.packed[i];
            while (changed) {
                const int bitOffset = std::countr_zero(changed)&~1;
                out.push_back({Id(i*32+bitOffset/2),Byte((here.packed[i]>>bitOffset)&3)});
                if (out.size()>maxDelta) return false;
                changed &= ~(std::uint64_t{3}<<bitOffset);
            }
        }
        return true;
    }

    // For a mixed comparison the size test guarantees the dense row
    // has at most 64 entries more than the sparse threshold.
    SightList scratch;
    auto unpack = [&](const SightRow& row) -> const SightList& {
        if (row.packed.empty()) return row.entries;
        row.each([&](Sight s) { scratch.push_back(s); });
        return scratch;
    };
    const auto& a = unpack(here);
    const auto& b = unpack(base);
    auto i = a.begin(), j = b.begin();
    while (i!=a.end() || j!=b.end()) {
        if (j==b.end() || (i!=a.end() && i->rank<j->rank)) out.push_back(*i++);
        else if (i==a.end() || j->rank<i->rank) out.push_back({(j++)->rank,0});
        else {
            if (i->flags!=j->flags) out.push_back(*i);
            ++i; ++j;
        }
        if (out.size()>maxDelta) return false;
    }
    return true;
}

// SDK SetupPVS unions point samples on the *first* area, then
// CheckBoxInPVS queries the second. Thin tops may have no samples.
// Cache both halves independently of the order used by the workers.
struct Clusters {
    std::vector<int> targets;
    std::vector<Byte> mask;

    Clusters(const Pvs& pvs, const Area& a) {
        if (pvs.bits.empty()) return;
        auto r = a.bounds;
        mask.resize(pvs.stride);
        int previous = -1;
        constexpr float margin = step/2;
        for (float dy=margin; dy<=r.height()-margin; dy+=step) {
            for (float dx=margin; dx<=r.width()-margin; dx+=step) {
                Point p{r.left+dx,r.top+dy};
                int k = pvs.clusterAt(atHeight(p,ground(a,p)+eye));
                if (k<0 || k==previous) continue;
                previous = k;
                auto row = pvs.bits.data()+std::size_t(k)*pvs.stride;
                for (unsigned j=0; j<pvs.stride; ++j) mask[j] |= row[j];
            }
        }
        auto [lo,hi] = std::minmax_element(a.z.begin(),a.z.end());
        pvs.boxClusters({{r.left,r.top,std::min(*lo,a.centerZ)+eye},
                         {r.right,r.bottom,std::max(*hi,a.centerZ)+eye}},targets);
    }

    bool maySee(const Clusters& other) const {
        if (mask.empty()) return true; // no PVS at all
        for (int k : other.targets)
            if (mask[k/8] & (1u << (k%8))) return true;
        return false;
    }
};

// Materialize only the grid eye positions for the device, using the
// exact same float increments and ground interpolation as CPU samples.
// Embedded origins need exit / nearest-hit semantics. Keep those on CPU.
std::unique_ptr<SightDevice> makeDevice(const World& world,const Mesh& mesh,
                                        const std::vector<ViewSource>& sources) {
    std::vector<EyeGrid> grids;
    std::vector<Vec> eyes;
    for (std::size_t i=0; i<mesh.size(); ++i) {
        const auto& s = sources[i];
        auto& grid = grids.emplace_back(EyeGrid{s.center,s.adjust,s.half,unsigned(eyes.size()),0,
                                               !s.testCenter && !s.embedded,s.testHull});
        if (!grid.eligible || !s.hasSamples()) continue;
        auto r = s.samples;
        for (float y=r.top; grid.eligible && y<=r.bottom; y+=step) {
            for (float x=r.left; x<=r.right; x+=step) {
                if (grid.count==4096 || eyes.size()==4*1024*1024) {
                    grid.eligible = false;
                    eyes.resize(grid.begin);
                    break;
                }
                eyes.push_back({x,y,ground(mesh[i],{x,y})+eye});
                ++grid.count;
            }
        }
    }
    return cudaSight(world.collision,mesh,grids,eyes);
}

Byte packSight(Byte ab, Byte ba) {
    if (!ab && !ba) return 0;
    return Byte((ab ? ab : potential) | ((ba ? ba : potential) << 2));
}

Visibility visiblePairs(const World& world, const Mesh& mesh, unsigned threads,bool cuda) {
    constexpr float range = 6000;
    std::vector<std::size_t> byX(mesh.size());
    std::iota(byX.begin(),byX.end(),0);
    // Keep endpoints of consecutive rays close in both dimensions.
    // Sort inside each X strip by Y, and break only after the last
    // strip that can reach the viewer. The pair test below is exact.
    constexpr float strip = 512;
    auto column = [&](auto i) { return std::floor(mesh[i].center().x/strip); };
    std::sort(byX.begin(),byX.end(),[&](auto a, auto b) {
        if (column(a)!=column(b)) return column(a)<column(b);
        return mesh[a].center().y < mesh[b].center().y;
    });

    std::vector<Vec> centers;
    centers.reserve(mesh.size());
    for (auto i : byX) centers.push_back(mesh[i].center());

    std::vector<ViewSource> sources;
    sources.reserve(mesh.size());
    for (const Area& a : mesh) sources.emplace_back(world.collision,a);
    std::vector<Clusters> clusters;
    clusters.reserve(mesh.size());
    for (const Area& a : mesh) clusters.emplace_back(world.pvs,a);

    // A byte holds both directions. Position within the sorted X window
    // implies the other area ID; zero denotes a rejected pair. Keep only
    // a bounded batch in addition to the lists needed for inheritance.
    Visibility result;
    auto& full = result.rows;
    full.resize(mesh.size());
    std::vector<std::size_t> byId(mesh.size());
    std::iota(byId.begin(),byId.end(),0);
    std::sort(byId.begin(),byId.end(),[&](auto a, auto b) { return mesh[a].id < mesh[b].id; });
    std::vector<Id> rank(mesh.size());
    for (auto i : byId) {
        rank[i] = Id(result.targets.size());
        result.targets.push_back(mesh[i].id);
        full[i].add(rank[i],complete,mesh.size());
    }
    auto device = cuda ? makeDevice(world,mesh,sources) : nullptr;
    std::vector<SightPair> pairs;
    std::vector<Byte*> locations;
    std::vector<Byte> flags;
    auto flush = [&] {
        if (pairs.empty()) return;
        flags.resize(pairs.size());
        using namespace std::chrono;
        result.devicePairs += pairs.size();
        auto start = steady_clock::now();
        device->evaluate(pairs,flags.data());
        result.batchMs += duration<double,std::milli>(steady_clock::now()-start).count();
        for (std::size_t k=0; k<pairs.size(); ++k) {
            Byte pair = flags[k];
            if (pair & (SightDevice::checkHull | (SightDevice::checkHull<<3))) {
                ++result.cpuRetries;
                *locations[k] = SightDevice::retryTag|pair;
            } else *locations[k] = packSight(pair&3,pair>>3);
        }
        pairs.clear();
        locations.clear();
    };
    constexpr std::size_t budget = 4*1024*1024;
    const auto batch = std::clamp<std::size_t>(budget/std::max<std::size_t>(1,mesh.size()),1,512);
    using Rows = std::vector<std::vector<Byte>>;
    const bool overlap = device && threads>1 && mesh.size()>batch;
    const unsigned workers = overlap ? threads-1 : threads;
    auto prepare = [&](Rows& rows,std::size_t first) {
        auto count = std::min(batch,mesh.size()-first);
        parallelFor(count,workers,[&](std::size_t row) {
            const auto pos = first+row;
            auto i = byX[pos];
            const Vec origin = centers[pos];
            auto& results = rows[row];
            Collision::BrushHint hint;
            results.clear();
            for (auto k = pos+1; k < byX.size(); ++k) {
                auto j = byX[k];
                Vec d = centers[k]-origin;
                if (d.x > range+strip) break;
                results.push_back(0);
                if (d.lengthSq() > range*range) continue;
                // The SDK marks the pair as processed even when the first
                // area rejects it via PVS. This is mesh order, not ID or X.
                auto firstIndex = std::min(i,j), secondIndex = std::max(i,j);
                if (!clusters[firstIndex].maySee(clusters[secondIndex])) continue;
                // Exactly at the range limit, the SDK only tests the
                // reverse direction when the first pass saw something.
                auto test = [&](std::size_t subject,std::size_t viewer) {
                    return visibility(world,mesh[subject],mesh[viewer],sources[subject],hint);
                };
                Byte ab = 0, ba = 0;
                if (d.lengthSq()<range*range) {
                    // Within the radius both tests always run. Keep the
                    // previous obstruction near the same endpoint.
                    if (device) { results.back()=SightDevice::queued; continue; }
                    ab = test(j,i);
                    ba = test(i,j);
                } else {
                    ba = test(firstIndex,secondIndex);
                    if (ba) ab = test(secondIndex,firstIndex);
                    if (j<i) std::swap(ab,ba);
                }
                results.back() = packSight(ab,ba);
            }
        });
    };

    auto dispatch = [&](Rows& rows,std::size_t first) {
        auto count = std::min(batch,mesh.size()-first);
        // Stable locations: no row reallocates between here and flush.
        for (std::size_t row=0; row<count; ++row) {
            auto pos = first+row;
            auto i = byX[pos];
            for (Byte& pair : rows[row]) {
                auto j = byX[++pos];
                if (pair!=SightDevice::queued) continue;
                pairs.push_back({unsigned(i),unsigned(j)});
                locations.push_back(&pair);
                if (pairs.size()==SightDevice::capacity) flush();
            }
        }
        flush();
    };

    auto consume = [&](const Rows& rows,std::size_t first) {
        auto count = std::min(batch,mesh.size()-first);
        // Each worker owns its row. Consume completed rows in stable order.
        for (std::size_t row = 0; row < count; ++row) {
            auto k = first+row;
            auto i = byX[k];
            for (Byte pair : rows[row]) {
                auto j = byX[++k];
                if (!pair) continue;
                full[i].add(rank[j],Byte(pair & 3),mesh.size());
                full[j].add(rank[i],Byte(pair >> 2),mesh.size());
            }
        }
    };

    auto finish = [&](Rows& rows,std::size_t first) {
        if (device) {
            auto count = std::min(batch,mesh.size()-first);
            parallelFor(count,workers,[&](std::size_t row) {
                Collision::BrushHint hint;
                auto pos = first+row;
                auto i = byX[pos];
                for (Byte& pair : rows[row]) {
                    auto j = byX[++pos];
                    if (!(pair&SightDevice::retryTag)) continue;
                    Byte ab = visibility(world,mesh[j],mesh[i],sources[j],hint,pair&7);
                    Byte ba = visibility(world,mesh[i],mesh[j],sources[i],hint,(pair>>3)&7);
                    pair = packSight(ab,ba);
                }
            });
        }
        consume(rows,first);
    };

    Rows current(std::min(batch,mesh.size()));
    if (overlap) {
        // GPU owner works on batch k, while the other workers retry and
        // append k-1 in order, then filter k+1 in that same spare buffer.
        // get() joins all readers and writers before swapping ownership.
        Rows spare(current.size());
        prepare(current,0);
        for (std::size_t first=0; first<mesh.size(); first+=batch) {
            auto cpu = std::async(std::launch::async,[&,first] {
                if (first) finish(spare,first-batch);
                if (first+batch<mesh.size()) prepare(spare,first+batch);
            });
            dispatch(current,first);
            cpu.get();
            if (first+batch>=mesh.size()) finish(current,first);
            current.swap(spare);
        }
    } else {
        for (std::size_t first=0; first<mesh.size(); first+=batch) {
            prepare(current,first);
            if (device) dispatch(current,first);
            finish(current,first);
        }
    }
    for (auto& row : full)
        std::sort(row.entries.begin(),row.entries.end(),[](Sight a,Sight b) { return a.rank<b.rank; });
    return result;
}
} // namespace

void analyzeHiding(const World& world, Mesh& mesh) {
    hidingSpots(world,mesh);
}

Visibility analyzeVisibility(const World& world, const Mesh& mesh, unsigned threads,bool cuda) {
    auto result = visiblePairs(world,mesh,threads,cuda);
    auto& rows = result.rows;
    // A chosen anchor keeps its full list. Subsequent neighbours of a
    // derived row compare with the anchor, so inheritance stays one deep.
    std::vector<std::size_t> base(mesh.size());
    std::vector<bool> anchor(mesh.size());
    SightList delta, best;
    for (std::size_t i = 0; i < mesh.size(); ++i) {
        base[i] = i;
        if (anchor[i]) continue;
        for (const auto& side : mesh[i].adjacent) {
            for (auto j : side) {
                auto source = rows[j].inherit ? base[j] : j;
                if (source==i || !difference(rows[i],rows[source],delta)) continue;
                if (base[i]!=i && delta.size()>=best.size()) continue;
                base[i] = source;
                best.swap(delta);
            }
        }
        if (base[i]!=i) {
            anchor[base[i]] = true;
            rows[i] = SightRow{};
            rows[i].inherit = mesh[base[i]].id;
            rows[i].entries.assign(best.begin(),best.end());
        }
    }
    return result;
}
}
