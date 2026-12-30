#include "vnav.h"

#include <iostream>
#include <optional>
#include <stdexcept>

namespace vnav {
namespace {
// SDK gamerules.cpp: standing and ducking players are both 32 wide.
// The SDK nav sampler is taller than the actual crouched player. Use
// the latter *only* to verify this short transition and its landing.
constexpr Vec duck{16,16,18};
constexpr float stepUp = 18;

std::optional<Climb> match(const Collision& scene, LadderMarker m, Bounds b) {
    Vec size = b.hi-b.lo;
    if (std::abs(m.lower.x-m.upper.x)>1 || std::abs(m.lower.y-m.upper.y)>1 ||
        size.z<step || m.upper.z-m.lower.z<step || std::abs(m.upper.z-b.hi.z)>step ||
        m.lower.z<b.lo.z-step || m.lower.z>b.hi.z-step) return {};
    const bool ns = size.x>size.y;
    float width = ns ? size.x : size.y;
    if (width < 16 || (ns ? size.y : size.x) > 16) return {};
    Vec center = (b.lo+b.hi)*.5f;
    Vec delta = m.lower-center;
    if (std::abs(ns ? delta.x : delta.y)>width*.5f) return {};
    Side side = ns ? (delta.y<0 ? North : South) : (delta.x<0 ? West : East);
    constexpr Vec normals[] = {{0,-1,0},{1,0,0},{0,1,0},{-1,0,0}};
    Vec n = normals[side];
    Vec front = center+n*((ns ? size.y : size.x)*.5f+epsilon);
    float distance = (m.lower-front).dot(n);
    if (distance<0 || distance>2*step) return {};
    Vec out = front-n*(duck.x+std::min(size.x,size.y)+2*epsilon);
    Vec lane = m.lower+n*std::max(0.f,duck.x+epsilon-distance);

    // Trace the feet first. A full-height probe lifted above the lip
    // could begin inside the ceiling even when the player fits below it.
    auto floor = [&](Vec p, float expected) -> std::optional<Vec> {
        Vec a{p.x,p.y,expected+stepUp}, z{p.x,p.y,expected-stepUp};
        auto hit = scene.trace(a,z,{hullRadius,hullRadius,0});
        if (!hit.blocked() || hit.solid || hit.sky || hit.normal.z<.7f) return {};
        Vec feet = a+(z-a)*hit.fraction;
        if (scene.buried(feet,{hullRadius,hullRadius,duck.z},stepUp)) return {};
        return feet;
    };
    auto bottom = floor(lane,m.lower.z);
    auto top = floor(out,b.hi.z);
    if (!bottom || !top || top->z-bottom->z<step) return {};
    Vec start = *bottom+Vec{0,0,duck.z};
    Vec end = *top+Vec{0,0,duck.z};
    Vec crest{start.x,start.y,end.z};
    if (scene.trace(start,crest,duck).blocked() || scene.trace(crest,end,duck).blocked()) return {};
    return Climb{{front.x,front.y},width,side,*bottom,*top};
}

// Require a real sampled surface at the appropriate end. Never attach
// to a different floor just because its projection contains the ladder.
std::optional<std::size_t> landing(const World& world, const Mesh& mesh, Vec feet, Id preferred) {
    std::optional<std::size_t> best;
    float score = step*step;
    for (std::size_t i = 0; i < mesh.size(); ++i) {
        auto& a = mesh[i];
        Point p{std::clamp(feet.x,a.bounds.left,a.bounds.right),
                std::clamp(feet.y,a.bounds.top,a.bounds.bottom)};
        Vec d = atHeight(p,a.height(p))-feet;
        if (std::abs(d.z)>stepUp || d.lengthSq()>=step*step) continue;
        if (a.id!=preferred && d.lengthSq()>=score) continue;
        if (d.x || d.y) {
            Vec start = feet+Vec{0,0,duck.z+std::max(0.f,d.z)};
            if (world.collision.trace(start,atHeight(p,start.z),duck).blocked()) continue;
        }
        // Preserve the SDK choice if this exact endpoint is reachable.
        // A nearest area on another storey is not a usable landing.
        if (a.id==preferred) return i;
        best = i;
        score = d.lengthSq();
    }
    return best;
}
}

void findClimbs(World& world, std::span<const LadderMarker> markers, std::span<const Bounds> brushes) {
    for (auto marker : markers) {
        std::optional<Climb> path;
        for (auto b : brushes) {
            auto next = match(world.collision,marker,b);
            if (!next) continue;
            if (path) { path.reset(); break; } // ambiguous
            path = next;
        }
        if (path) world.climbs.push_back(*path);
        else std::cerr << "Warning: skipped unmatched or obstructed ladder near "
                       << marker.lower.x << ", " << marker.lower.y << ", " << marker.lower.z << ".\n";
    }
}

std::vector<Ladder> connectClimbs(const World& world, Mesh& mesh,
                                  std::span<const ClimbEnds> candidates) {
    if (!candidates.empty() && candidates.size()!=world.climbs.size())
        throw std::logic_error("inconsistent SDK ladder count");
    std::vector<Ladder> result;
    for (std::size_t i=0; i<world.climbs.size(); ++i) {
        const auto& path = world.climbs[i];
        const auto ends = candidates.empty() ? ClimbEnds{} : candidates[i];
        auto bottom = landing(world,mesh,path.approach,ends.bottom);
        auto top = landing(world,mesh,path.exit,ends.forward);
        if (!bottom || !top || *bottom == *top) {
            std::cerr << "Warning: skipped ladder without two reachable landings.\n";
            continue;
        }
        if (std::any_of(result.begin(),result.end(),[&](const Ladder& ladder) {
                return (ladder.path.approach-path.approach).lengthSq()<epsilon &&
                       (ladder.path.exit-path.exit).lengthSq()<epsilon;
            })) continue;
        result.push_back({path,mesh[*bottom].id,mesh[*top].id});
        mesh[*bottom].ladders[0].push_back(Id(result.size()));
        mesh[*top].ladders[1].push_back(Id(result.size()));
    }
    return result;
}
}
