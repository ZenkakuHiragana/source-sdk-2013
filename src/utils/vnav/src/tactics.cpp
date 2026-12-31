#include "analysis.h"
#include "parallel.h"
#include "visibility.h"

#include <chrono>

#include <cstdio>
#include <numeric>
#include <stdexcept>

#if defined(_M_X64) || defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace vnav {
namespace {
// nav.h and HidingSpot in nav_area.h. These are NOT the eye height
// or trace masks used for area-to-area visibility.
constexpr float standingEye = 62, crouchedEye = 37, halfHeight = humanHeight/2;
constexpr Byte covered = 1, goodSniper = 2, idealSniper = 4;

// Reproduce Vector::NormalizeInPlace (mathlib/vector.h), including its
// returned length. A one-ulp change can add a final 25-unit sample or
// move a byte-quantized encounter time to the next bin.
float normalize(Vec& v) {
    float s = v.lengthSq()+1.e-10f;
#if defined(_M_X64) || defined(__SSE__)
    float r = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(s)));
    float inv = r * (.5f*(3.f-r*r*s));
#else
    float inv = 1/std::sqrt(s);
#endif
    v = v*inv;
    return s*inv;
}

// CNavArea::ComputePortal: a disjoint neighbour (e.g. a jump) is
// clamped onto THIS area's edge, then projected onto the OTHER floor.
Vec portal(const Area& here,const Area& other,int dir) {
    auto mid = [](float lo,float hi,float a,float b) {
        return (std::clamp(a,lo,hi)+std::clamp(b,lo,hi))*.5f;
    };
    Rect r = here.bounds, s = other.bounds;
    Point p;
    if (dir==North || dir==South)
        p = {mid(r.left,r.right,s.left,s.right),dir==North ? r.top : r.bottom};
    else
        p = {dir==West ? r.left : r.right,mid(r.top,r.bottom,s.top,s.bottom)};
    return atHeight(p,ground(other,p)+standingEye);
}

struct Exit { Id id; Byte dir; Vec eye; };
struct Target { Id id; Vec eye, aim; };
struct Sample {
    Vec pos;
    float along;
    bool embedded;
};
struct Event { std::size_t sample; Id id; };

struct PathQueries {
    const Collision& scene;
    std::uint64_t& traces;

    Sample sample(Vec p,float along) const {
        ++traces;
        return {p,along,scene.traceHull(p,p,{},Query::Movement).solid};
    }

    bool sees(const Sample& from, const Target& spot, Collision::BrushHint& hint) const {
        ++traces;
        // AddSpotEncounters checks fraction only. A ray starting in a
        // brush can leave it and still reach the target.
        if (from.embedded) return !scene.traceHull(from.pos,spot.aim,{},Query::Movement).blocked();
        return !scene.blocked(from.pos,spot.aim,Query::Movement,hint);
    }
};

constexpr float rangeSq = 2000.f*2000.f;
enum class Start { Unknown, Visible, Hidden };

// An encounter occurs only when the FIRST visible sample is lateral and
// is not the entrance. Test such samples first. On a hit we still have
// to exclude earlier visibility, including non-lateral observations.
std::size_t firstEvent(const PathQueries& rays, const Target& target, Vec dir,
                       const Sample& entrance, Start& start, std::span<const Sample> path,
                       Collision::BrushHint& hint) {
    if (start==Start::Visible) return path.size();
    for (std::size_t i=0; i<path.size(); ++i) {
        Vec delta = target.eye-path[i].pos;
        if (delta.lengthSq()>rangeSq) continue;
        normalize(delta);
        if (std::abs(dir.dot(delta))>=.7071f) continue;
        if (start==Start::Unknown) {
            bool visible = (target.eye-entrance.pos).lengthSq()<=rangeSq && rays.sees(entrance,target,hint);
            start = visible ? Start::Visible : Start::Hidden;
            if (visible) break;
        }
        if (!rays.sees(path[i],target,hint)) continue;
        for (const auto& before : path.first(i))
            if ((target.eye-before.pos).lengthSq()<=rangeSq && rays.sees(before,target,hint))
                return path.size();
        return i;
    }
    return path.size();
}

void encounters(const PathQueries& rays, const Mesh& mesh, Area& area, std::span<const Target> targets) {
    std::vector<Exit> exits;
    for (int d=0; d<4; ++d) {
        for (auto j : area.adjacent[d]) {
            const auto& other = mesh[j];
            exits.push_back({other.id,Byte(d),portal(area,other,d)});
        }
    }
    if (exits.size()<2) return;

    // The path stays on this area in XY. Round outwards by a world unit
    // for normalize/multiply rounding on the final sample.
    std::vector<Target> local;
    const auto box = area.bounds.expand(2001,2001);
    for (const auto& t : targets)
        if (box.contains({t.eye.x,t.eye.y})) local.push_back(t);
    // Every sampled path is a segment between two exits. A solid
    // across the entire bundle of rays from those exits can hide this
    // spot on every route, not just on the one that found the solid.
    Bounds routes{exits[0].eye,exits[0].eye};
    for (auto& e : exits) routes.include(e.eye);
    routes.lo = routes.lo-Vec{1,1,1};
    routes.hi = routes.hi+Vec{1,1,1};
    std::vector<Byte> hidden(local.size());
    std::vector<Start> atEntrance(local.size());
    std::vector<Collision::BrushHint> hints(local.size());
    std::vector<Sample> path;
    std::vector<Event> events;
    for (const auto& from : exits) {
        auto entrance = rays.sample(from.eye,0);
        std::fill(atEntrance.begin(),atEntrance.end(),Start::Unknown);
        for (const auto& to : exits) {
            if (&to==&from) continue;
            auto& record = area.encounters.emplace_back(Encounter{from.id,to.id,from.dir,to.dir,{}});
            Vec dir = to.eye-from.eye;
            float length = normalize(dir);
            path.clear();
            for (float t=step; t<length; t+=step)
                path.push_back(rays.sample(from.eye+dir*t,t));
            // Use the same arithmetic as the SDK, not the stored endpoint.
            path.push_back(rays.sample(from.eye+dir*length,length));
            events.clear();
            // For non-negative t the coordinates are monotone, even
            // after rounding. Verify the computed endpoint lies inside.
            // A solid containing a sample could be exited, so use the
            // ordinary per-sample tests on these routes.
            auto end = path.back().pos;
            bool shared = end.x>=routes.lo.x && end.x<=routes.hi.x &&
                          end.y>=routes.lo.y && end.y<=routes.hi.y &&
                          end.z>=routes.lo.z && end.z<=routes.hi.z &&
                          std::none_of(path.begin(),path.end(),[](auto& p){ return p.embedded; });
            for (std::size_t k=0; k<local.size(); ++k) {
                if (shared && hidden[k]) continue;
                auto i = firstEvent(rays,local[k],dir,entrance,atEntrance[k],path,hints[k]);
                if (shared && !hidden[k] && hints[k].known() && atEntrance[k]==Start::Hidden) {
                    hidden[k] = rays.scene.shields(hints[k],routes,local[k].aim,Query::Movement);
                }
                if (i<path.size()) events.push_back({i,local[k].id});
            }
            // The original loop is sample-major, then creation order.
            // Order BEFORE truncating t to a byte: different samples can tie.
            std::sort(events.begin(),events.end(),[](Event a,Event b) {
                return a.sample!=b.sample ? a.sample<b.sample : a.id<b.id;
            });
            if (events.size()>255) {
                std::fprintf(stderr,"VNAV: truncated encounter in area %u to 255 spots\n",area.id);
                events.resize(255);
            }
            for (auto event : events) {
                float t = path[event.sample].along/length;
                record.order.push_back({event.id,Byte(255*t)});
            }
        }
    }
}

// Keep SDK area / Y / X order. A run is a contiguous interval, NOT a
// 2-D tile: sorting by distance or interleaving rows changes the flags.
struct AimRun {
    Bounds box;
    std::size_t begin,end;
};
struct Walkable {
    static constexpr std::size_t batch = 64;
    std::vector<Vec> points;
    std::vector<AimRun> runs;

    explicit Walkable(std::span<const Area> mesh) {
        for (const auto& area : mesh) {
            Rect r = area.bounds;
            std::size_t start = points.size();
            for (float y=r.top+step/2; y<r.bottom; y+=step) {
                for (float x=r.left+step/2; x<r.right; x+=step) {
                    Vec p{x,y,ground(area,{x,y})+halfHeight};
                    if (points.size()==start) runs.push_back({{p,p},start,start});
                    auto& run = runs.back();
                    run.box.include(p);
                    ++run.end;
                    points.push_back(p);
                    if (run.end-start==batch) start = run.end;
                }
            }
        }
    }
};

// ClassifySniperSpot grows the extent ONLY on a new distance record.
Byte classify(const Collision& scene, const Walkable& floors, const Spot& spot, std::uint64_t& traces) {
    // Fresh generation never assigns NAV_MESH_STAND (checked on input).
    const Vec origin = atHeight(spot.pos,spot.z+crouchedEye);
    constexpr float minRangeSq = 1000.f*1000.f, longRangeSq = 1500.f*1500.f;
    float farthest = 0;
    Rect extent{};
    Collision::BrushHint hint;
    // A SINGLE clear shot at >=1500 proves the highest class, no
    // matter when the SDK would visit it. Try one actual sample per
    // batch, favouring nearby shots over rays across the entire world.
    // A miss says nothing: keep the ordered record scan below intact.
    for (std::size_t i=Walkable::batch/2; i<floors.points.size(); i+=Walkable::batch) {
        Vec p = floors.points[i];
        float distance = (origin-p).lengthSq();
        if (distance<longRangeSq || distance>4*longRangeSq) continue;
        ++traces;
        if (!scene.blocked(origin,p,Query::Sniper,hint)) return idealSniper;
    }
    for (const auto& run : floors.runs) {
        // A brush (unlike a triangle) is convex and two-sided. Only
        // reject if the entire bundle passes through it at the same t.
        if (hint.known() && run.end-run.begin>1 &&
            scene.shields(hint,run.box,origin,Query::Sniper)) continue;
        for (auto i=run.begin; i<run.end; ++i) {
            Vec p = floors.points[i];
            float distance = (origin-p).lengthSq();
            // Below 1000 no record contributes to the result. A tie
            // doesn't extend the rectangle. Starting solid blocks LOS.
            if (distance<minRangeSq || distance<=farthest) continue;
            ++traces;
            if (scene.blocked(origin,p,Query::Sniper,hint)) continue;
            if (distance>=longRangeSq) return idealSniper;
            if (!farthest) extent = {p.x,p.y,p.x,p.y};
            else {
                extent.left = std::min(extent.left,p.x);
                extent.right = std::max(extent.right,p.x);
                extent.top = std::min(extent.top,p.y);
                extent.bottom = std::max(extent.bottom,p.y);
                if (extent.width()*extent.height()>=200.f*200.f) return idealSniper;
            }
            farthest = distance;
        }
    }
    return farthest ? goodSniper : 0;
}

// Preserve creation order. Take this snapshot before any classifier
// writes a flag, even when a CUDA job finishes very early.
std::vector<Target> coveredTargets(const Mesh& mesh) {
    std::vector<Target> targets;
    for (const auto& a : mesh) {
        if (!a.encounters.empty()) throw std::logic_error("encounters already computed");
        for (const auto& spot : a.spots)
            if (spot.flags & covered)
                targets.push_back({spot.id,atHeight(spot.pos,spot.z+standingEye),
                                           atHeight(spot.pos,spot.z+halfHeight)});
    }
    return targets;
}

std::uint64_t scanRoutes(const Collision& scene,Mesh& mesh,unsigned threads,std::span<const Target> targets) {
    std::vector<std::uint64_t> queries(mesh.size());
    parallelFor(mesh.size(),threads,[&](std::size_t i) {
        encounters({scene,queries[i]},mesh,mesh[i],targets);
    });
    return std::accumulate(queries.begin(),queries.end(),std::uint64_t{0});
}

struct Snipers {
    const Collision& scene;
    std::vector<Spot*> spots;
    std::atomic<std::size_t> next{0};

    Snipers(const Collision& scene,Mesh& mesh) : scene(scene) {
        for (auto& a : mesh) {
            if (a.has(0x400)) throw std::logic_error("STAND needs an edited-mesh area lookup");
            for (auto& spot : a.spots) spots.push_back(&spot);
        }
    }

    // May be called by both teams. Each spot has just one owner, and
    // the scan of walkable points within that spot is still serial.
    std::uint64_t run(const Walkable& floors,unsigned workers) {
        if (next.load(std::memory_order_relaxed)>=spots.size()) return 0;
        std::vector<std::uint64_t> counts(workers);
        parallelFor(workers,workers,[&](std::size_t k) {
            std::uint64_t queries = 0;
            for (;;) {
                auto i = next.fetch_add(1,std::memory_order_relaxed);
                if (i>=spots.size()) break;
                auto& spot = *spots[i];
                spot.flags |= classify(scene,floors,spot,queries);
            }
            counts[k] = queries;
        });
        return std::accumulate(counts.begin(),counts.end(),std::uint64_t{0});
    }
};
} // namespace

std::uint64_t analyzeEncounters(const Collision& scene,Mesh& mesh,unsigned threads) {
    return scanRoutes(scene,mesh,threads,coveredTargets(mesh));
}

std::uint64_t analyzeSnipers(const Collision& scene,Mesh& mesh,unsigned threads) {
    Snipers jobs(scene,mesh);
    return jobs.spots.empty() ? 0 : jobs.run(Walkable(mesh),threads);
}

Visibility analyzeFull(const World& world,Mesh& mesh,unsigned threads,bool cuda,FullStats& stats) {
    using namespace std::chrono;
    auto elapsed = [](steady_clock::time_point start) {
        return duration<double,std::milli>(steady_clock::now()-start).count();
    };
    auto sight = [&](unsigned workers) {
        auto start = steady_clock::now();
        auto out = analyzeVisibility(world,mesh,workers,cuda);
        stats.visibilityMs = elapsed(start);
        return out;
    };
    if (!cuda || threads<4 || mesh.size()<1024) {
        stats.sightThreads = 0;
        auto run = [&](StageStats& stage, auto analyze) {
            auto start = steady_clock::now();
            stage.traces = analyze(world.collision,mesh,threads);
            stage.ms = elapsed(start);
        };
        run(stats.encounters,analyzeEncounters);
        run(stats.sniper,analyzeSnipers);
        return sight(threads);
    }

    // Sight reads geometry, IDs and adjacency only. Routes write
    // encounters and read a private snapshot of the target positions.
    // Do not copy whole Area objects on either path. The first team
    // to finish starts sniping; the other joins it with the remaining
    // thread budget. All local storage outlives the async job.
    const auto targets = coveredTargets(mesh);
    Snipers jobs(world.collision,mesh);
    const Walkable floors(jobs.spots.empty() ? std::span<const Area>{} : std::span<const Area>{mesh});
    stats.sightThreads = threads/2;
    const auto routeThreads = threads-stats.sightThreads;
    const auto epoch = steady_clock::now();
    struct Shift { double start, end; std::uint64_t traces; };
    auto assist = [&](unsigned workers) {
        double start = elapsed(epoch);
        auto count = jobs.run(floors,workers);
        return Shift{start,elapsed(epoch),count};
    };
    auto routes = std::async(std::launch::async,[&] {
        stats.encounters.traces = scanRoutes(world.collision,mesh,routeThreads,targets);
        stats.encounters.ms = elapsed(epoch);
        return assist(routeThreads);
    });
    auto out = sight(stats.sightThreads);
    auto a = assist(stats.sightThreads);
    auto b = routes.get();
    stats.sniper.traces = a.traces+b.traces;
    // An idle team's join may be much later than the final shot.
    if (a.traces && b.traces)
        stats.sniper.ms = std::max(a.end,b.end)-std::min(a.start,b.start);
    else
        stats.sniper.ms = a.traces ? a.end-a.start : b.traces ? b.end-b.start : 0;
    return out;
}
}
