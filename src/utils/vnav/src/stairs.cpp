#include "sampling.h"

namespace vnav {
// MarkJumpAreas runs on the initial rectangles, before any merging.
// A shallow-looking patch on horizontal steps is not a continuous ramp.
bool isJump(const Collision& scene, Rect r, const Shape& a) {
    constexpr float tolerance = .1f;
    float z = std::min(a.nw.z,a.se.z);
    if (z < minSlope) return true;
    if (z >= minSlope+tolerance) return false;
    Vec p = atHeight(r.center(),(a.z[0]+a.z[2]+humanHeight)/2);
    auto floor = scene.trace(p,p-Vec{0,0,9999.9f});
    return !floor.solid && std::abs(floor.normal.z-z)>tolerance;
}

namespace {
constexpr float increment = 5;
constexpr float minTreadNormal = .97f;
constexpr float search = 36; // VEC_DUCK_HULL_MAX.z

// A cast with a wide leading edge measures the next tread slightly
// before crossing the riser. Displacements and smooth ramps don't count.
bool tread(const Collision& scene, Vec p, Vec half, float& height) {
    Vec from = p+Vec{0,0,search+half.z};
    auto hit = scene.trace(from,from-Vec{0,0,2*search},half);
    if (hit.solid || hit.terrain || hit.normal.z < minTreadNormal) return false;
    height = p.z+search-2*search*hit.fraction;
    return true;
}

// CNavArea::TestStairs: all six sections must be compatible and at
// least one must contain a step. Near-flat sections supply no evidence.
bool section(const Collision& scene, Vec from, Vec to, bool& evidence) {
    if (std::abs(to.z-from.z)<=stepHeight) return true;
    const Vec d = to-from;
    const bool alongX = d.x!=0;
    Vec half = alongX ? Vec{8,2.5f,.5f} : Vec{2.5f,8,.5f};
    const float length = std::abs(alongX ? d.x : d.y);
    const float minRise = increment*std::sqrt(1/(minSlope*minSlope)-1);
    float prior = 0;
    for (float offset=0; offset<=length; offset+=increment) {
        Vec p = from+d*(offset/length);
        float z;
        if (!tread(scene,p,half,z)) return false;
        if ((offset==0 || offset==length) && std::abs(z-p.z)>stepHeight) return false;
        if (offset>0) {
            float rise = std::abs(z-prior);
            if (rise>stepHeight) return false;
            if (rise>=minRise) evidence = true;
        }
        prior = z;
    }
    return true;
}
} // namespace

bool isStaircase(const Collision& scene, Rect r, const Shape& a) {
    if (r.width()<=step && r.height()<=step) return false;
    if (a.nw.dot(a.se)<.95f) return false;
    auto corners = r.expand(-increment,-increment).corners();
    auto corner = [&](int i) { return atHeight(corners[i],a.z[i]); };
    Vec nw=corner(0), ne=corner(1), se=corner(2), sw=corner(3);
    bool evidence = false;
    return section(scene,nw,ne,evidence) && section(scene,sw,se,evidence) &&
           section(scene,nw,sw,evidence) && section(scene,ne,se,evidence) &&
           section(scene,(nw+ne)*.5f,(sw+se)*.5f,evidence) &&
           section(scene,(ne+se)*.5f,(nw+sw)*.5f,evidence) && evidence;
}

// Extension, never implicit in the SDK comparison: test a short flight
// between two stair patches instead of treating its entire rise as one
// jump. Verify every tread and the raised sampling hull between treads.
bool walkUpSteps(const Collision& scene, Vec from, Vec to) {
    Vec d = to-from;
    const float length = std::abs(d.x)+std::abs(d.y);
    if (length<=0 || length>2*step || (d.x!=0 && d.y!=0)) return false;
    Vec prev = from;
    int rises = 0;
    for (float offset=increment; offset<=length; offset+=increment) {
        Vec p = from+d*(offset/length);
        if (!tread(scene,p,{sampleHull.x,sampleHull.y,.5f},p.z)) return false;
        const float rise = p.z-prev.z;
        if (rise < -epsilon || rise > stepHeight) return false;
        rises += rise>epsilon;
        Vec low = prev+Vec{0,0,sampleHull.z};
        Vec raised{low.x,low.y,p.z+sampleHull.z};
        if (scene.trace(low,raised,sampleHull).blocked() ||
            scene.trace(raised,p+Vec{0,0,sampleHull.z},sampleHull).blocked()) return false;
        prev = p;
    }
    return rises>=2 && std::abs(prev.z-to.z)<=epsilon;
}
}
