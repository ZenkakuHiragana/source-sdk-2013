#include "collision.h"
#include "trace_detail.h"

#include <stdexcept>
#include <limits>
#include <bit>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace vnav {
namespace {
using namespace detail;
} // namespace

void Collision::addBrush(Bounds b, unsigned mask, std::span<const Halfspace> extra, bool skyTop) {
    items.push_back({b,-1,mask,int(planes.size()),int(extra.size()),int(items.size()),skyTop});
    planes.insert(planes.end(),extra.begin(),extra.end());
}

bool Collision::addTerrain(Vec a, Vec b, Vec c, unsigned mask) {
    Vec n = (c-a).cross(b-a); // Source uses clockwise face vertices
    if (n.lengthSq() < 1e-12f) return false; // collapsed or below normalization tolerance
    Bounds box{a,a};
    box.include(b);
    box.include(c);
    topTerrain = std::max(topTerrain,box.hi.z);
    if (terrainCeilings.empty()) terrainCeilings.assign(side*side,-16384.f);
    // Enclose a sample with up to one unit of radius on both axes.
    int x0 = bucketAt(box.lo.x-1), x1 = bucketAt(box.hi.x+1);
    int y0 = bucketAt(box.lo.y-1), y1 = bucketAt(box.hi.y+1);
    for (int y = y0; y <= y1; ++y) {
        auto row = terrainCeilings.data()+y*side;
        for (int x = x0; x <= x1; ++x) row[x] = std::max(row[x],box.hi.z);
    }
    items.push_back({box,int(triangles.size()),mask,0,0,int(items.size()),false});
    triangles.push_back({a,b,c,n.unit()});
    return true;
}

// A median split on world extent mixes enclosing walls with tiny, densely
// tessellated surfaces. Estimate traversal cost by the areas of the child
// boxes, using a small histogram rather than sorting on all three axes.
void Collision::partition(int begin, int end, int depth) {
    auto midpoint = [](const Primitive& p) { return (p.box.lo+p.box.hi)*.5f; };
    auto area = [](Bounds b) {
        Vec d = b.hi-b.lo;
        return d.x*d.y+d.x*d.z+d.y*d.z;
    };
    Bounds b = items[begin].box;
    const Vec first = midpoint(items[begin]);
    Bounds centers{first,first};
    for (int i = begin+1; i < end; ++i) {
        b.include(items[i].box.lo);
        b.include(items[i].box.hi);
        centers.include(midpoint(items[i]));
    }
    int index = int(nodes.size());
    nodes.push_back({b,begin,end,index+1});
    if (end-begin <= 3 || depth >= 48) return;

    constexpr int bins = 12;
    struct Bin {
        Bounds box{};
        int count = 0;
        void add(Bounds other, int n) {
            if (!n) return;
            if (!count) box = other;
            else { box.include(other.lo); box.include(other.hi); }
            count += n;
        }
    };
    auto bucket = [&](const Primitive& p, int axis) {
        float relative = (midpoint(p)-centers.lo).axis(axis);
        float size = (centers.hi-centers.lo).axis(axis);
        return std::clamp(int(bins*relative/size),0,bins-1);
    };
    float best = area(b)*float(end-begin-1);
    int axis = -1, split = 0;
    for (int d = 0; d < 3; ++d) {
        if ((centers.hi-centers.lo).axis(d) < .001f) continue;
        Bin bin[bins]{}, suffix[bins]{}, left;
        for (int i = begin; i < end; ++i) bin[bucket(items[i],d)].add(items[i].box,1);
        for (int k = bins-1; k > 0; --k) {
            if (k+1 < bins) suffix[k] = suffix[k+1];
            suffix[k].add(bin[k].box,bin[k].count);
        }
        for (int k = 1; k < bins; ++k) {
            left.add(bin[k-1].box,bin[k-1].count);
            const auto& right = suffix[k];
            if (!left.count || !right.count) continue;
            float cost = area(left.box)*left.count + area(right.box)*right.count;
            if (cost < best) { best = cost; axis = d; split = k; }
        }
    }
    if (axis == -1) return;
    int mid = int(std::partition(items.begin()+begin, items.begin()+end,
        [&](const auto& p) { return bucket(p,axis) < split; })-items.begin());
    nodes[index].end = begin; // descend by advancing one slot
    partition(begin,mid,depth+1);
    partition(mid,end,depth+1);
    nodes[index].skip = int(nodes.size());
}

void Collision::build() {
    nodes.clear();
    wide.clear();
    if (!items.empty()) {
        partition(0, int(items.size()));
        collapse(0);
    }
}

// A four-way view of the same binary hierarchy, not a second partition.
// A negative child encodes the original leaf; sibling order is unchanged.
int Collision::collapse(int parent) {
    int index = int(wide.size());
    wide.emplace_back();
    Four group;
    unsigned slot = 0;
    auto append = [&](int i) {
        const auto& node = nodes[i];
        for (int k=0;k<3;++k) {
            group.lo[k][slot] = node.box.lo.axis(k);
            group.hi[k][slot] = node.box.hi.axis(k);
        }
        group.child[slot] = node.begin==node.end ? collapse(i) : ~i;
        group.valid |= 1u<<slot++;
    };
    if (nodes[parent].begin!=nodes[parent].end) append(parent);
    else for (int i=parent+1; i<nodes[parent].skip; i=nodes[i].skip) {
        if (nodes[i].begin!=nodes[i].end) append(i);
        else for (int j=i+1; j<nodes[i].skip; j=nodes[j].skip) append(j);
    }
    wide[index] = group;
    return index;
}

template<class Visit>
bool Collision::anyLeaf(Vec p,Vec d,Vec half,Visit visit) const {
    const Sweep sweep(p,d,half);
#if defined(_M_X64) || defined(__SSE2__)
    if (wide.empty()) return false;
    // Match Sweep::mayHit exactly, including near-parallel axes.
    const auto test = [&](const Four& node) {
        __m128 enter = _mm_setzero_ps(), leave = _mm_set1_ps(1.f);
        for (int k=0;k<3;++k) {
            __m128 inv = _mm_set1_ps(sweep.inv.axis(k));
            __m128 a = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.lo[k]),_mm_set1_ps(sweep.hi.axis(k))),inv);
            __m128 b = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(node.hi[k]),_mm_set1_ps(sweep.lo.axis(k))),inv);
            enter = _mm_max_ps(enter,_mm_min_ps(a,b));
            leave = _mm_min_ps(leave,_mm_max_ps(a,b));
        }
        return unsigned(_mm_movemask_ps(_mm_cmple_ps(enter,leave))) & node.valid;
    };
    // partition stops at depth 48. One four-way step consumes two levels.
    int stack[3*24+1], count=0;
    int id = 0;
    for (;;) {
        if (id<0) {
            if (visit(nodes[~id],sweep)) return true;
        } else {
            auto& node = wide[id];
            unsigned hits = test(node);
            if (hits) {
                while (hits & (hits-1)) {
                    unsigned i = std::bit_width(hits)-1;
                    stack[count++] = node.child[i];
                    hits ^= 1u<<i;
                }
                id = node.child[std::countr_zero(hits)];
                continue;
            }
        }
        if (!count) return false;
        id = stack[--count];
    }
#else
    for (int i=0; i<int(nodes.size());) {
        const auto& node = nodes[i];
        if (!sweep.mayHit(node.box,1)) { i=node.skip; continue; }
        if (node.begin!=node.end && visit(node,sweep)) return true;
        ++i;
    }
    return false;
#endif
}

// A connected walk cannot cross an empty altitude gap wider than a
// drop or a climb. Use the whole height of non-axial primitives as a
// superset of their support heights, never the height of the seed alone.
Bounds Collision::samplingBounds(std::span<const Seed> seeds, std::span<const Seed> hints,
                                 float climb, float drop) const {
    Vec first = seeds.empty() ? hints.front().pos : seeds.front().pos;
    Bounds b{first,first};
    for (const auto& seed : seeds) b.include(seed.pos);
    for (const auto& hint : hints) b.include(hint.pos);
    std::vector<std::pair<float,float>> ranges;
    for (const auto& item : items) {
        if (!(item.mask & unsigned(Query::Movement))) continue;
        const auto& box = item.box;
        const bool axial = item.triangle<0 && item.count==0;
        if (axial && item.skyTop) continue;
        b.lo.x = std::min(b.lo.x,box.lo.x);
        b.lo.y = std::min(b.lo.y,box.lo.y);
        b.hi.x = std::max(b.hi.x,box.hi.x);
        b.hi.y = std::max(b.hi.y,box.hi.y);
        ranges.emplace_back((axial ? box.hi.z : box.lo.z)-1,box.hi.z+1);
    }
    std::sort(ranges.begin(),ranges.end());
    for (auto [lo,hi] : ranges) {
        if (lo > b.hi.z+climb) break;
        b.hi.z = std::max(b.hi.z,hi);
    }
    for (auto it=ranges.rbegin(); it!=ranges.rend(); ++it)
        if (it->second >= b.lo.z-drop) b.lo.z = std::min(b.lo.z,it->first);
    return b;
}

// nav_displacement_test: a one-sided surface has no solid volume
// underneath. A trace up can pass through its back; a return trace then
// detects the actual floor above the apparent one. A real ceiling stops
// the upward trace first, preserving rooms beneath solid floors.
bool Collision::buried(Vec feet, Vec half, float tolerance) const {
    if (terrainCeilings.empty() || topTerrain <= feet.z+tolerance-epsilon) return false;
    if (half.x <= 1 && half.y <= 1 &&
        terrainCeilings[bucketAt(feet.x)+bucketAt(feet.y)*side] < feet.z+tolerance-2*epsilon)
        return false;
    Vec start = feet+Vec{0,0,half.z};
    float rise = std::min(10000.f,topTerrain-feet.z+1.f);
    auto up = trace(start,start+Vec{0,0,rise},half);
    rise *= up.fraction;
    if (rise <= tolerance) return false;
    auto down = trace(start+Vec{0,0,rise},start,half);
    return down.terrain && (1-down.fraction)*rise > tolerance;
}

Collision::Tile Collision::tile(Bounds box) const {
    Tile result;
    auto touches = [&](const Bounds& b) {
        return b.hi.x >= box.lo.x && b.lo.x <= box.hi.x &&
               b.hi.y >= box.lo.y && b.lo.y <= box.hi.y &&
               b.hi.z >= box.lo.z && b.lo.z <= box.hi.z;
    };
    for (int i=0; i<int(nodes.size());) {
        const auto& node = nodes[i];
        if (!touches(node.box)) { i = node.skip; continue; }
        ++i;
        for (int j=node.begin; j<node.end; ++j) {
            const auto& item = items[j];
            const auto& b = item.box;
            if (!(item.mask & unsigned(Query::Movement)) || !touches(b)) continue;
            result.shapes.push_back(j);
            if (item.count || item.triangle>=0 || b.lo.x>box.lo.x || b.hi.x<box.hi.x ||
                b.lo.y>box.lo.y || b.hi.y<box.hi.y) result.uniform = false;
        }
    }
    return result;
}

// Conservative broad phase for a horizontal, axis-aligned movement.
// A thin wall between open columns must still force an exact hull test.
bool Collision::clearEdge(const Tile& tile, Vec from, Vec to, Vec half) const {
    Vec lo = {std::min(from.x,to.x),std::min(from.y,to.y),from.z};
    Vec hi = {std::max(from.x,to.x),std::max(from.y,to.y),from.z};
    lo = lo-half; hi = hi+half;
    for (int j : tile.shapes) {
        const auto& b = items[j].box;
        if (b.hi.z >= lo.z && b.lo.z <= hi.z && b.hi.x >= lo.x && b.lo.x <= hi.x &&
            b.hi.y >= lo.y && b.lo.y <= hi.y) return !trace(from,to,half).blocked();
    }
    return true;
}

// Sweep the entire column once. A downward first-hit query would hide
// every passage under a bridge. Use the primitive's own height range
// for clipping: avoid subtracting two map-sized numbers for tiny ledges.
void Collision::column(const Tile& tile, float x, float y, Vec half,
                       std::vector<FloorEvent>& events, std::vector<Surface>& floors) const {
    events.clear();
    floors.clear();
    for (int j : tile.shapes) {
        const Primitive& item = items[j];
        const auto& b = item.box;
        if (b.hi.x+half.x < x || b.lo.x-half.x > x ||
            b.hi.y+half.y < y || b.lo.y-half.y > y) continue;
        bool terrain = item.triangle >= 0;
        float top = item.box.hi.z+epsilon, bottom = item.box.lo.z-2*half.z;
        Vec normal{0,0,1};
        bool sky = item.skyTop;
        if (terrain || item.count) {
            Vec p{x,y,item.box.hi.z+half.z+1};
            Vec d{0,0,bottom-item.box.hi.z-2};
            Span span;
            if (!span.box(p,d,half,item.box,epsilon)) continue;
            span.sky = sky;
            bool inside = false;
            if (terrain) {
                const auto& t = triangles[item.triangle];
                if (!triangleSweep(span,p,d,half,t.a,t.b,t.c,t.normal)) continue;
            } else if (!clipBrush(span,p,d,half,false,inside,
                                  planes.data()+item.first,item.count)) continue;
            top = p.z+d.z*span.enter-half.z;
            bottom = p.z+d.z*span.leave-half.z;
            normal = span.normal;
            sky = span.sky;
        }
        events.push_back({top,bottom,normal,item.order,terrain,sky});
    }
    std::sort(events.begin(),events.end(),[](const FloorEvent& a, const FloorEvent& b) {
        return a.top != b.top ? a.top > b.top : a.order < b.order;
    });
    float ceiling = 32768;
    for (const auto& e : events) {
        if (e.top < ceiling && !e.sky && e.normal.z >= .7f) {
            floors.push_back({e.top,e.normal,ceiling,e.terrain});
        }
        ceiling = std::min(ceiling,e.bottom-epsilon);
    }
}

namespace {
constexpr float beamMargin = 3*epsilon;
struct Interval {
    float begin = 0, end = 1;
    bool clip(float a, float b) {
        if (a > 0) {
            if (b > 0) return false;
            begin = std::max(begin,a/(a-b));
        } else if (b > 0) end = std::min(end,a/(a-b));
        return begin <= end;
    }
    bool box(Vec lo, Vec hi, Vec to, Bounds b, float margin) {
        return clip(b.lo.x-hi.x-margin,b.lo.x-to.x-margin) &&
               clip(lo.x-b.hi.x-margin,to.x-b.hi.x-margin) &&
               clip(b.lo.y-hi.y-margin,b.lo.y-to.y-margin) &&
               clip(lo.y-b.hi.y-margin,to.y-b.hi.y-margin) &&
               clip(b.lo.z-hi.z-margin,b.lo.z-to.z-margin) &&
               clip(lo.z-b.hi.z-margin,to.z-b.hi.z-margin);
    }
};
} // namespace

// A line or hull embedded in a convex brush can exit without a hit.
// The Boolean shortcuts below are safe only for subjects starting free.
// Expand for float rounding at world limits. Displacements are one-sided
// surfaces, not initial solids (vertical hulls use the exact path).
bool Collision::mayStartSolid(Bounds box) const {
    auto touches = [&](Bounds b) {
        return box.lo.x<=b.hi.x+beamMargin && box.hi.x>=b.lo.x-beamMargin &&
               box.lo.y<=b.hi.y+beamMargin && box.hi.y>=b.lo.y-beamMargin &&
               box.lo.z<=b.hi.z+beamMargin && box.hi.z>=b.lo.z-beamMargin;
    };
    for (int i=0; i<int(nodes.size());) {
        const Node& node = nodes[i];
        if (!touches(node.box)) { i = node.skip; continue; }
        for (int j=node.begin; j<node.end; ++j) {
            const auto& item = items[j];
            if (item.triangle<0 && (item.mask & unsigned(Query::Vision)) && touches(item.box))
                return true;
        }
        ++i;
    }
    return false;
}

// For a free start, only the existence of a hit matters. Coherent
// rays often hit the last solid again, even when the direction reverses.
// Recheck the actual box (including bevel planes); never reuse a verdict.
bool Collision::sweepBlocked(Vec from, Vec to, Vec half, BrushHint& hint) const {
    if (hint.brush>=0 && (items[hint.brush].mask & unsigned(Query::Vision)) &&
        obstructs<false>(from,to-from,half,items[hint.brush],planes.data(),triangles.data())) return true;
    hint.brush = -1;
    Vec d = to-from;
    return anyLeaf(from,d,half,[&](const Node& node,const Sweep& sweep) {
        for (int i=node.begin; i<node.end; ++i) {
            const auto& item = items[i];
            if (!(item.mask & unsigned(Query::Vision)) || !sweep.mayHit(item.box,1)) continue;
            if (obstructs<false>(from,d,half,item,planes.data(),triangles.data())) {
                if (item.triangle<0) hint.brush = i;
                return true;
            }
        }
        return false;
    });
}

// The preceding swept-box test found a solid. If all points in the
// source box lie inside that solid at a common fraction along their rays,
// the centre and all samples are hidden. Failure proves nothing: the
// actual rays may hit this shape at different times, or different shapes.
bool Collision::shields(BrushHint hint, Bounds origins, Vec target, Query query) const {
    if (hint.brush<0) return false;
    const auto& item = items[hint.brush];
    if (!(item.mask & unsigned(query))) return false;
    Interval through;
    if (!through.box(origins.hi,origins.lo,target,item.box,-beamMargin)) return false;
    if (!item.count) return true;
    Vec center = (origins.lo+origins.hi)*.5f;
    Vec half = (origins.hi-origins.lo)*.5f;
    for (const auto& plane : std::span(planes).subspan(item.first,item.count)) {
        if (plane.bevel) continue;
        Vec n = plane.normal;
        float gap = center.dot(n)-plane.distance;
        if (!through.clip(gap+(half.dot(n.abs())+beamMargin),
                          target.dot(n)-plane.distance+beamMargin)) return false;
    }
    return true;
}

// Clip a *bundle* of rays to one point. At time t their cross section
// is the box (1-t)*origins + t*target. For a separating plane use the
// minimum over this box; for guaranteed occlusion require the maximum to
// be inside every plane of ONE solid at the same t. A missing separating
// plane is not proof of a hit. Ambiguities go to smaller bundles or traces.
Beam Collision::beam(Bounds origins, Vec target, Candidates* list) const {
    const Vec center = (origins.lo+origins.hi)*.5f;
    const Vec half = (origins.hi-origins.lo)*.5f;
    // Leave room for the entry backoff and rounding near the world limits.
    const float margin = beamMargin;
    bool uncertain = false;
    for (int i = 0; i < int(nodes.size());) {
        const Node& node = nodes[i];
        if (!Interval{}.box(origins.lo,origins.hi,target,node.box,margin)) {
            i = node.skip;
            continue;
        }
        for (int j = node.begin; j < node.end; ++j) {
            const auto& item = items[j];
            if (!(item.mask & unsigned(Query::Vision))) continue;
            Interval possible, certain;
            if (!possible.box(origins.lo,origins.hi,target,item.box,margin)) continue;
            if (item.triangle >= 0) {
                // One-sided triangles can only occlude front-to-back.
                const auto& t = triangles[item.triangle];
                if ((target-t.a).dot(t.normal) > margin ||
                    (center-t.a).dot(t.normal)+half.dot(t.normal.abs()) < -margin) continue;
                uncertain = true;
                if (list) list->add(j);
                continue;
            }
            // Swapping lo and hi checks the farthest extreme of each slab.
            bool through = certain.box(origins.hi,origins.lo,target,item.box,-margin);
            bool maybe = true;
            for (int k = item.first; k < item.first+item.count; ++k) {
                const auto& plane = planes[k];
                if (plane.bevel) continue;
                Vec n = plane.normal;
                float dist = center.dot(n)-plane.distance;
                float r = half.dot(n.abs())+margin;
                float end = target.dot(n)-plane.distance;
                if (!possible.clip(dist-r,end-margin)) { maybe = false; break; }
                if (through) through = certain.clip(dist+r,end+margin);
            }
            if (maybe && through) {
                if (list) list->blocked = true;
                return Beam::Blocked;
            }
            if (maybe && list) list->add(j);
            uncertain |= maybe;
        }
        ++i;
    }
    return uncertain ? Beam::Uncertain : Beam::Clear;
}

// Boolean, zero-radius visibility query. Both paths share the same
// primitive test; only how they enumerate candidate shapes differs.
bool Collision::blocked(Vec p, Vec to, Query query, BrushHint& hint) const {
    return lineBlocked(p,to,query,nullptr,&hint);
}
bool Collision::blocked(Vec p, Vec to, const Candidates* list) const {
    return lineBlocked(p,to,Query::Vision,list,nullptr);
}
bool Collision::lineBlocked(Vec p, Vec to, Query query, const Candidates* list, BrushHint* hint) const {
    Vec d = to-p;
    auto hit = [&](const Primitive& item) {
        return obstructs<true>(p,d,{},item,planes.data(),triangles.data());
    };
    if (hint && hint->known()) {
        const auto& item = items[hint->brush];
        if ((item.mask & unsigned(query)) && hit(item)) return true;
    }
    if (list && list->usable()) {
        if (list->blocked) return true;
        for (int k = 0; k < list->count; ++k)
            if (hit(items[list->indices[k]])) return true;
        return false;
    }
    return anyLeaf(p,d,{},[&](const Node& node,const Sweep& sweep) {
        for (int j = node.begin; j < node.end; ++j) {
            const auto& item = items[j];
            if ((item.mask & unsigned(query)) && sweep.mayHit(item.box,1) && hit(item)) {
                if (hint && item.triangle<0) hint->brush = j;
                return true;
            }
        }
        return false;
    });
}

Hit Collision::trace(Vec p, Vec to, Vec half, Query query) const {
    return sweep<false>(p,to,half,query,nullptr);
}

HullHit Collision::traceHull(Vec p,Vec to,Vec half,Query query) const {
    return exact<false>(p,to,half,query,{});
}

namespace {
constexpr float windowRadius = 48;
}

void Collision::MovementWindow::relocate(Vec p,Bounds footprint) {
    constexpr float limit = std::numeric_limits<float>::max();
    // A 40-unit tile adds at most 20 units of offset: one 25-unit
    // step with the SDK's narrow hull still fits the 48-unit radius.
    constexpr float size = 40;
    float x = std::round(p.x/size), y = std::round(p.y/size);
    auto bounds = [&](float a,float b) {
        return Bounds{{a-windowRadius,b-windowRadius,-limit},
                      {a+windowRadius,b+windowRadius,limit}};
    };
    auto r = bounds(x*size,y*size);
    if (footprint.lo.x<r.lo.x || footprint.lo.y<r.lo.y ||
        footprint.hi.x>r.hi.x || footprint.hi.y>r.hi.y ||
        std::abs(x)>1024 || std::abs(y)>1024) {
        region = bounds(p.x,p.y);
        candidates = scene.tile(region);
        return;
    }
    unsigned key = unsigned(int(x))*73856093u ^ unsigned(int(y))*19349663u;
    auto& slot = cache[key%slots];
    region = r;
    if (slot.region.lo.x==r.lo.x && slot.region.lo.y==r.lo.y && slot.region.lo.z==-limit) {
        candidates = slot.candidates;
        return;
    }
    candidates = scene.tile(region);
    if (candidates.shapes.size()<=32) {
        slot.region = region;
        slot.candidates = candidates;
    }
}

HullHit Collision::MovementWindow::trace(Vec p,Vec to,Vec half) {
    constexpr float radius = windowRadius, pad = 3*epsilon;
    const Vec extent = half+Vec{pad,pad,0};
    Bounds footprint{p-extent,p+extent};
    footprint.include(to-extent);
    footprint.include(to+extent);
    if (footprint.hi.x-footprint.lo.x>radius || footprint.hi.y-footprint.lo.y>radius)
        return scene.traceHull(p,to,half);
    // A narrow vertical landing is usually followed by all four
    // standing-space checks. Centre the window before hitting its rim.
    if (p.x==to.x && p.y==to.y && half.x<1 && half.y<1) {
        constexpr float r = 16+pad;
        footprint.lo.x = p.x-r;
        footprint.lo.y = p.y-r;
        footprint.hi.x = p.x+r;
        footprint.hi.y = p.y+r;
    }
    if (footprint.lo.x<region.lo.x || footprint.lo.y<region.lo.y ||
        footprint.hi.x>region.hi.x || footprint.hi.y>region.hi.y) {
        relocate(p,footprint);
    }
    if (candidates.shapes.size()>32) return scene.traceHull(p,to,half);
    return scene.exact<true>(p,to,half,Query::Movement,candidates.shapes);
}

// Sufficient, not necessary. Both SDK stationary hulls must be clear
// at height zero for all four XY corners. Use the same centre/half Z
// arithmetic as the narrow phase (floor clearance may be only 1/32).
bool Collision::MovementWindow::standingSpace(Vec feet,float radius,float crouch,float stand) const {
    const float r = radius+3*epsilon;
    float x0 = feet.x-r, x1 = feet.x+r, y0 = feet.y-r, y1 = feet.y+r;
    if (x0<region.lo.x || y0<region.lo.y || x1>region.hi.x || y1>region.hi.y) return false;
    float a = crouch*.5f, b = stand*.5f;
    for (int id : candidates.shapes) {
        const auto& box = scene.items[id].box;
        if (box.lo.x>x1 || box.hi.x<x0 || box.lo.y>y1 || box.hi.y<y0) continue;
        if ((feet.z+a>box.hi.z+a && feet.z+b>box.hi.z+b) ||
            (feet.z+a<box.lo.z-a && feet.z+b<box.lo.z-b)) continue;
        return false;
    }
    return true;
}

// SDK tries h+1 even when only the Z slab is consulted differently.
// In horizontal motion this slab is a closed membership test. As long
// as membership stays constant in every prism, fractions (including
// initial overlap), and hence BOTH obstacle distances, stay identical.
int Collision::MovementWindow::sameClimbThrough(Vec from,Vec to,Vec half,int height,int limit) const {
    const float dx = half.x+3*epsilon, dy = half.y+3*epsilon;
    float left = std::min(from.x,to.x)-dx, right = std::max(from.x,to.x)+dx;
    float bottom = std::min(from.y,to.y)-dy, top = std::max(from.y,to.y)+dy;
    if (from.z!=to.z || left<region.lo.x || right>region.hi.x ||
        bottom<region.lo.y || top>region.hi.y) return height;

    // Match the order of the two additions in SampleStep and TraceHull.
    auto z = [&](int h) { return (from.z+float(h))+half.z; };
    const float start = z(height);
    for (int id : candidates.shapes) {
        const auto& item = scene.items[id];
        const auto& b = item.box;
        if (b.lo.x>right || b.hi.x<left || b.lo.y>top || b.hi.y<bottom) continue;
        float lo = b.lo.z-half.z, hi = b.hi.z+half.z;
        if (start>hi || z(limit)<lo) continue;
        const bool below = start<lo;
        if (!below) {
            if (item.triangle>=0) return height;
            for (int k=0; k<item.count; ++k)
                if (scene.planes[item.first+k].normal.z!=0) return height;
            if (z(limit)<=hi) continue;
        }
        // First contact from below, or first *strictly* outside from
        // within. Integer bisection handles even a skipped thin slab.
        int high = limit, low = height;
        while (high-low>1) {
            int mid = (low+high)/2;
            if (below ? z(mid)<lo : z(mid)<=hi) low=mid;
            else high=mid;
        }
        limit = low;
        if (limit==height) break;
    }
    return limit;
}

template<bool local>
HullHit Collision::exact(Vec p,Vec to,Vec half,Query query,std::span<const int> shapes) const {
    float exit = -1;
    Hit hit = sweep<true,local>(p,to,half,query,&exit,shapes);
    // An early contact can have pruned a later one before the traversal
    // discovered a brush containing the start. All such brushes intersect
    // t=0, so one retry with the known exit bound is sufficient.
    if (exit >= 0 && exit < 1 && hit.fraction <= exit)
        hit = sweep<true,local>(p,to,half,query,&exit,shapes);
    hit.solid = exit >= 0;
    return {hit,exit >= 1};
}

template<bool full,bool local>
Hit Collision::sweep(Vec p,Vec to,Vec half,Query query,float* exit,std::span<const int> shapes) const {
    const Vec d = to-p;
    const bool line = half.lengthSq() == 0;
    const Sweep sweep(p,d,half);
    Hit hit;
    const float after = full ? *exit : -1;
    int order = int(items.size());
    // tile() emits primitives in the same order as this BVH walk.
    for (int at = 0; at < (local ? 1 : int(nodes.size()));) {
        int begin = 0, end = int(shapes.size());
        if constexpr (!local) {
            const Node& node = nodes[at];
            if (!sweep.mayHit(node.box,hit.fraction)) {
                at = node.skip;
                continue;
            }
            begin = node.begin;
            end = node.end;
        }
        ++at;
        for (int j=begin; j<end; ++j) {
            const int i = local ? shapes[j] : j;
            const Primitive& item = items[i];
            if constexpr (local) {
                // tile() already filtered by movement. Most local tests
                // are stationary or horizontal, often above the floor.
                if (d.z==0 && (p.z>item.box.hi.z+half.z || p.z<item.box.lo.z-half.z)) continue;
            } else if (!(item.mask & unsigned(query))) continue;
            Span span;
            if (!span.box(p,d,half,item.box,epsilon) || span.enter > hit.fraction) continue;
            span.sky = item.skyTop && span.normal.z == 1;
            bool terrain = item.triangle >= 0;
            bool inside = !terrain && span.enter < 0;
            if (item.count && !clipBrush(span,p,d,half,line,inside,
                    planes.data()+item.first,item.count)) continue;
            if (terrain) {
                const auto& t = triangles[item.triangle];
                if (line) {
                    if (d.dot(t.normal) >= 0) continue;
                    span.enter = rayTriangle(p,d,t.a,t.b,t.c);
                    span.normal = t.normal;
                } else if (!triangleSweep(span,p,d,half,t.a,t.b,t.c,t.normal)) continue;
                // A downward hull starting part-way through a triangle
                // is not a new floor at the artificial search ceiling.
                if (span.enter < 0 && span.normal.dot(d) >= 0) continue;
                if (!line && d.x == 0 && d.y == 0 && d.z < 0 &&
                    span.enter * d.z > 2*epsilon) {
                    if constexpr (full) {
                        *exit = std::max(*exit,span.leave);
                        if (*exit < 1) continue;
                    }
                    return {0, {}, true, true};
                }
            }
            if (span.enter > hit.fraction) continue;
            if (inside && span.enter < 0) {
                const Vec lo = item.box.lo - half, hi = item.box.hi + half;
                if (p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z) {
                    if constexpr (full) {
                        *exit = std::max(*exit,span.leave);
                        if (*exit < 1) continue;
                    }
                    return {0, {}, false, true, false, i};
                }
            }
            if (span.enter < 0 && line && terrain) continue;
            // At a shared edge several faces can win with different
            // normals. Tree construction and traversal order must not
            // affect the chosen floor or the subsequent area partition.
            const float t = std::max(span.enter,0.0f);
            if constexpr (full) {
                // At a common sloped face a ray can enter the second solid
                // at exactly the backed-off fraction where it left the first.
                if (line ? t < after : t <= after) continue;
            }
            if (t >= 1 || (t == hit.fraction && item.order >= order)) continue;
            order = item.order;
            hit = {t, span.normal, terrain, false, span.sky, terrain ? -1 : i};
            if (!full && query == Query::Vision) return hit; // Boolean-only fast query
        }
    }
    return hit;
}
}
