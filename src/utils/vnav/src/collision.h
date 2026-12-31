#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <span>

namespace vnav {
constexpr float epsilon = 1.0f / 32; // coordsize.h: DIST_EPSILON

#if defined(__CUDACC__)
#define VNAV_HD __host__ __device__
#else
#define VNAV_HD
#endif
struct Vec {
    float x, y, z;
    VNAV_HD Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    VNAV_HD Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    VNAV_HD Vec operator*(float k) const { return {x*k, y*k, z*k}; }
    VNAV_HD float dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    VNAV_HD Vec cross(Vec b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
    VNAV_HD Vec abs() const { return {std::abs(x), std::abs(y), std::abs(z)}; }
    VNAV_HD float lengthSq() const { return dot(*this); }
    VNAV_HD Vec unit() const { return *this * (1 / std::sqrt(lengthSq())); }
    VNAV_HD float axis(int d) const { return d == 0 ? x : d == 1 ? y : z; }
};

struct Bounds {
    Vec lo, hi;
    void include(Vec v) {
        lo = {std::min(lo.x,v.x), std::min(lo.y,v.y), std::min(lo.z,v.z)};
        hi = {std::max(hi.x,v.x), std::max(hi.y,v.y), std::max(hi.z,v.z)};
    }
};

struct Halfspace { Vec normal; float distance; bool bevel; bool sky = false; };
enum class Beam { Clear, Blocked, Uncertain };
// A bounded shortlist for rays from the same patch to one viewer centre.
// "Overflow" means unknown, not truncated: fall back to a complete query.
struct Candidates {
    std::array<int,24> indices;
    int count = 0;
    bool blocked = false;
    bool usable() const { return blocked || (count && count <= int(indices.size())); }
    void add(int index) {
        if (count < int(indices.size())) indices[count] = index;
        ++count;
    }
};
enum class Query : unsigned { Movement = 1, Vision = 2, Sniper = 4 };
constexpr unsigned allQueries = unsigned(Query::Movement)|unsigned(Query::Vision)|unsigned(Query::Sniper);

struct Hit {
    float fraction = 1;
    Vec normal{};
    bool terrain = false;
    bool solid = false;
    bool sky = false;
    int blocker = -1; // Optional known solid for a subsequent visibility query.
    bool blocked() const { return fraction < 1; }
};

struct HullHit : Hit { bool allSolid = false; };

struct Seed { Vec pos, normal; };

struct Surface {
    float z;
    Vec normal;
    float ceiling; // highest allowed foot Z for the given sampling hull
    bool terrain;
};

// Geometry shared by terrain sampling, cover tests and visibility. All traces
// use the moving box's centre and half-extents; a zero extent is a line.
class Collision {
    friend class CudaScene;
public:
    struct Triangle { Vec a, b, c, normal; };
    struct Primitive {
        Bounds box;
        int triangle;
        unsigned mask;
        int first, count;
        int order; // tie breaker for coincident faces
        bool skyTop;
    };
    struct Node { Bounds box; int begin, end, skip; };
private:
    std::vector<Primitive> items;
    std::vector<Halfspace> planes;
    std::vector<Triangle> triangles;
    std::vector<Node> nodes;
    struct alignas(16) Four {
        float lo[3][4]{}, hi[3][4]{};
        int child[4]{};
        unsigned valid = 0;
        unsigned padding[3]{}; // align the next group of SIMD slabs
    };
    std::vector<Four> wide;
    int collapse(int parent);
    template<class Visit> bool anyLeaf(Vec p,Vec d,Vec half,Visit visit) const;
    float topTerrain = -16384;
    // Conservative XY buckets for the vertical buried-in-terrain check.
    // Allocated only for scenes with displacements.
    static constexpr int bucketSize = 64, side = 32768/bucketSize;
    static int bucketAt(float x) {
        return std::clamp(int((x+16384)/bucketSize),0,side-1);
    }
    std::vector<float> terrainCeilings;
    // An optional in/out lower bound excludes contacts inside the starting solid.
    template<bool full,bool local = false>
    Hit sweep(Vec p,Vec to,Vec half,Query query,float* exit,std::span<const int> shapes = {}) const;
    template<bool local>
    HullHit exact(Vec p,Vec to,Vec half,Query query,std::span<const int> shapes) const;
    void partition(int begin, int end, int depth = 0);
public:
    void addBrush(Bounds b, unsigned mask, std::span<const Halfspace> extra, bool skyTop = false);
    bool addTerrain(Vec a, Vec b, Vec c, unsigned mask);
    void build();
    Bounds samplingBounds(std::span<const Seed> seeds, std::span<const Seed> hints,
                          float climb, float drop) const;
    bool buried(Vec feet, Vec half, float tolerance) const;
    // A tile covers the outgoing east/south edges too. Uniform tiles
    // contain the same stack of axial solids everywhere in that footprint.
    struct Tile {
        std::vector<int> shapes;
        bool uniform = true;
    };
    Tile tile(Bounds footprint) const;

    // Scratch for repeated short hull sweeps on ONE immutable scene.
    // Only the XY broad phase is reused, never a height or a trace result.
    class MovementWindow {
        const Collision& scene;
        Bounds region{{1,1,0},{-1,-1,0}};
        // Nearby SDK steps often return after exhausting a branch.
        // Cache only short candidate lists. A miss or a collision in
        // the direct map just runs the usual spatial query.
        struct Slot { Bounds region; Tile candidates; };
        static constexpr unsigned slots = 4096;
        std::vector<Slot> cache;
        Tile candidates;
        void relocate(Vec p, Bounds footprint);
    public:
        explicit MovementWindow(const Collision& owner) : scene(owner), cache(slots) {}
        HullHit trace(Vec p,Vec to,Vec half);
        bool standingSpace(Vec feet,float radius,float crouch,float stand) const;
        // Base coordinates are feet; the hull has zero lower Z.
        int sameClimbThrough(Vec from,Vec to,Vec half,int height,int limit) const;
    };
    bool clearEdge(const Tile& tile, Vec from, Vec to, Vec half) const;
    struct FloorEvent {
        float top, bottom;
        Vec normal;
        int order;
        bool terrain, sky;
    };
    void column(const Tile& tile, float x, float y, Vec half, std::vector<FloorEvent>& events,
                std::vector<Surface>& floors) const;
    // Per-job hint tied to this immutable tree. Only a primitive index:
    // every query must verify its own mask and intersection.
    class BrushHint {
        friend class Collision;
        int brush = -1;
    public:
        bool known() const { return brush >= 0; }
    };
    bool mayStartSolid(Bounds box) const;
    // Precondition: the starting hull is disjoint from all solids.
    bool sweepBlocked(Vec from, Vec to, Vec half, BrushHint& hint) const;
    bool shields(BrushHint hint, Bounds origins, Vec target, Query query) const;
    Beam beam(Bounds origins, Vec target, Candidates* list = nullptr) const;
    // Candidates are valid only for vision; line queries for other masks
    // walk the tree directly. A solid starting point counts as blocked.
    bool blocked(Vec p, Vec to, Query query, BrushHint& hint) const;
    bool blocked(Vec p, Vec to, const Candidates* visionCandidates) const;
    // trace(Vision) is any-hit. traceHull always needs the nearest hit.
    // SDK callers distinguish a hull that exits its starting brush from
    // one embedded for the entire trace. Regular movement can stop early.
    HullHit traceHull(Vec from, Vec to, Vec half, Query query = Query::Movement) const;
    Hit trace(Vec from, Vec to, Vec half = {}, Query query = Query::Movement) const;
private:
    bool lineBlocked(Vec p, Vec to, Query query, const Candidates* list, BrushHint* hint) const;
};
}
