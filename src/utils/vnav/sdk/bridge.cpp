// SDK 2013 generation probe. No game DLL, static initialization of server
// entities, engine cvars, or optimized sampler in the reference path.
#include "bridge.h"
#include "analysis.h"
#include <bit>
#include <chrono>
#include <optional>
#include <memory>
#include <cstdlib>
#include <set>
#include <deque>
#include <cstdio>
#include <stdexcept>

#pragma warning(push)
#pragma warning(disable: 4267) // CUtlVectorUltraConservative reallocates in bytes
#include "mathlib/vector.h"
#include "tier1/utlhash.h"
#include "tier1/iconvar.h"
#include "bspflags.h"
#include "worldsize.h"
#pragma warning(pop)

void CalcClosestPointOnAABB(const Vector& lo,const Vector& hi,const Vector& p,Vector& result) {
    // Only XY is used: SDK replaces Z with GetZ immediately. NW.z can
    // exceed SE.z on a slope, so do not use std::clamp for that axis.
    for (int d=0; d<3; ++d) result[d] = std::min(std::max(p[d],lo[d]),hi[d]);
}

namespace reference {
namespace {
class CNavArea;
class CNavMesh;
class CNavLadder;
class CBaseEntity;
#include "sdk_types.inc"

#define _NAV_H_ // sdk_types.inc replaces the game-dependent header
#include "nav_node.h"
#undef _NAV_H_

static_assert(vnav::Area::crouch==NAV_MESH_CROUCH && vnav::Area::stairs==NAV_MESH_STAIRS);
static_assert(GenerationStepSize == vnav::step && StepHeight == vnav::stepHeight);
static_assert(DeathDrop == vnav::deathDrop && ClimbUpHeight == vnav::maxClimb);
static_assert(HumanCrouchHeight == vnav::crouchHeight && HumanHeight == vnav::humanHeight);

// Hash8 selects a bucket, not node identity or enumeration order. CNodeHashFuncs,
// CUtlHash, the XY chains and GetNode's Z tolerance are the SDK originals.
unsigned Hash8(const Vector2D* key) {
    return HashIntAlternate(unsigned(int(key->x))) ^ (HashIntAlternate(unsigned(int(key->y))) * 16777619u);
}

struct ConVar {
    float value;
    ConVar(const char*, const char* initial, int, const char* = nullptr)
        : value(std::strtof(initial,nullptr)) {}
    bool GetBool() const { return value != 0; }
    int GetInt() const { return int(value); }
    float GetFloat() const { return value; }
};
const Vector vec3_origin(0,0,0);
const Vector VEC_DUCK_HULL_MAX(16,16,36);
constexpr int COLLISION_GROUP_NONE = 0, COLLISION_GROUP_PLAYER_MOVEMENT = 1;
struct CTraceFilterWalkableEntities {
    CTraceFilterWalkableEntities(void*, int, int flags) {
        if (flags != WALK_THRU_EVERYTHING) throw std::logic_error("unexpected dynamic entity filter");
    }
};
struct trace_t {
    Vector endpos;
    struct { Vector normal; } plane;
    struct { int flags; } surface;
    float fraction;
    bool startsolid, allsolid, displacement;
    bool IsDispSurface() const { return displacement; }
};

// Kept for compile-time type checking only. Never answer an unimplemented
// query with a plausible value if a future mode starts reaching it.
[[noreturn]] void unsupported() { throw std::logic_error("not a fresh standalone sampling pass"); }
namespace NDebugOverlay {
    void Box(const Vector&,const Vector&,const Vector&,int,int,int,int,float) { unsupported(); }
}
struct CTraceFilterNoNPCsOrPlayer {
    CTraceFilterNoNPCsOrPlayer(const void* ignore,int group) {
        if (ignore || (group!=COLLISION_GROUP_PLAYER_MOVEMENT && group!=COLLISION_GROUP_NONE)) unsupported();
    }
};
struct IncrementallyGeneratedAreas {};
using CTraceFilterGroundEntities = CTraceFilterWalkableEntities;
struct TestOverlapping {
    TestOverlapping(const Vector&,const Vector&,const Vector&,const Vector&) { unsupported(); }
    bool OverlapsExistingArea() const { unsupported(); }
};
// The extent visitor only needs a non-repeating nonzero marker. Mixed
// place names (the other use of RandomInt) cannot occur on a fresh map.
int RandomInt(int a,int b) {
    if (a!=0 || b!=1024*1024) unsupported();
    return 0;
}
class CNavArea {
    friend class CNavMesh;
    Vector m_nwCorner{}, m_seCorner{}, m_center{0,0,0};
    float m_neZ = 0, m_swZ = 0, m_invDxCorners = 0, m_invDyCorners = 0;
    CNavNode* m_node[NUM_CORNERS]{};
    NavConnectVector m_connect[NUM_DIRECTIONS], m_incomingConnect[NUM_DIRECTIONS];
    NavLadderConnectVector m_ladder[CNavLadder::NUM_LADDER_DIRECTIONS];
    HidingSpotVector m_hidingSpots;
    SpotEncounterVector m_spotEncounters;
    Place m_place = UNDEFINED_PLACE;
    int attributes = 0;
    unsigned m_id, m_nearNavSearchMarker = 0;
    bool retired = false;
    std::vector<CNavArea*> contacts;
    void remember(CNavArea*);
    std::span<CNavArea* const> referrers() const;
    void AssignNodes(CNavArea*);
    void CalcDebugID() {} // only for the game editor
public:
    void Build(CNavNode*,CNavNode*,CNavNode*,CNavNode*);
    void Build(const Vector&,const Vector&,const Vector&,const Vector&);
    Vector GetCorner(NavCornerType) const;
    float GetSizeX() const { return m_seCorner.x - m_nwCorner.x; }
    float GetSizeY() const { return m_seCorner.y - m_nwCorner.y; }
    bool HasAttributes(int bits) const { return (attributes & bits) != 0; }
    explicit CNavArea(unsigned id) : m_id(id) {}
    ~CNavArea() { m_spotEncounters.PurgeAndDeleteElements(); }
    CNavArea(const CNavArea&) = delete;
#include "sdk_visibility.inc"
    void ComputeHidingSpots();
    bool IsHidingSpotCollision(const Vector&) const;
    void ComputeSniperSpots();
    void ComputeSpotEncounters();
    void AddSpotEncounters(const CNavArea*,NavDirType,const CNavArea*,NavDirType);
    unsigned GetID() const { return m_id; }
    Place GetPlace() const { return m_place; }
    void SetPlace(Place p) { m_place = p; }
    void InheritAttributes(CNavArea*,CNavArea* = nullptr);
    bool TestStairs();
    void GetNodes(NavDirType,CUtlVector<CNavNode*>*) const;
    CNavNode* FindClosestNode(const Vector&,NavDirType) const;
    void ComputePortal(const CNavArea*,NavDirType,Vector*,float*) const;
    bool Contains(const CNavArea*) const;
    bool Contains(const Vector&) const;
    void GetClosestPointOnArea(const Vector* RESTRICT,Vector*) const RESTRICT;
    void GetClosestPointOnArea(const Vector& p,Vector* point) const { GetClosestPointOnArea(&p,point); }
    bool IsFlat() const;
    bool IsCoplanar(const CNavArea*) const;
    bool IsRoughlySquare() const;
    bool IsAbleToMergeWith(CNavArea*) const;
    bool IsOverlapping(const Vector&,float = 0) const;
    bool IsOverlapping(const CNavArea*) const;
    bool IsOverlappingX(const CNavArea*) const;
    bool IsOverlappingY(const CNavArea*) const;
    void GetExtent(Extent*) const;
    float GetZ(float,float) const RESTRICT;
    float GetZ(const Vector* RESTRICT) const RESTRICT;
    float GetZ(const Vector&) const RESTRICT;
    void ConnectTo(CNavArea*,NavDirType);
    void ConnectTo(CNavLadder*);
    void Disconnect(CNavLadder*);
    void AddLadderUp(CNavLadder*);
    void AddLadderDown(CNavLadder*);
    bool IsBlocked(int) const { return false; } // No live nav blockers in static BSP input.
    void Disconnect(CNavArea*);
    void OnDestroyNotify(CNavArea*);
    bool IsConnected(const CNavArea*,NavDirType) const;
    void AddIncomingConnection(CNavArea*,NavDirType);
    const NavConnectVector* GetAdjacentAreas(NavDirType d) const { return &m_connect[d]; }
    const NavConnectVector* GetIncomingConnections(NavDirType d) const { return &m_incomingConnect[d]; }
    int GetAdjacentCount(NavDirType d) const { return m_connect[d].Count(); }
    CNavArea* GetAdjacentArea(NavDirType,int) const;
    void RemoveOrthogonalConnections(NavDirType);
    void FinishMerge(CNavArea*);
    void MergeAdjacentConnections(CNavArea*);
    bool SplitEdit(bool,float,CNavArea**,CNavArea**);
    void FinishSplitEdit(CNavArea*,NavDirType);
    void PlaceOnGround(NavCornerType) { unsupported(); }
    float GetDistanceSquaredToPoint(const Vector&) const;
    bool HasNodes() const;
    const Vector& GetCenter() const { return m_center; }
    void ComputeNormal(Vector*,bool alternate=false) const;
    void SetAttributes(int flags) { attributes = flags; }
    int GetAttributes() const { return attributes; }
    InitialArea exportArea() const {
        return {{m_nwCorner.x,m_nwCorner.y,m_seCorner.x,m_seCorner.y},
                {m_nwCorner.z,m_neZ,m_seCorner.z,m_swZ},attributes,false};
    }
};

CUtlVector<CNavArea*> TheNavAreas;
CNavMesh* TheNavMesh = nullptr;
class CNavMesh {
    struct WalkableSeedSpot { Vector pos, normal; };
    CUtlVector<WalkableSeedSpot> m_walkableSeeds;
    int m_seedIdx = 0;
    CNavNode* m_currentNode = nullptr;
    NavDirType m_generationDir = NORTH;
    enum { GENERATE_FULL, GENERATE_INCREMENTAL, GENERATE_SIMPLIFY };
    static constexpr int m_generationMode = GENERATE_FULL;
    struct { bool Contains(const Vector&) const { unsupported(); } } m_simplifyGenerationExtent;
    const vnav::World& world;
    void addDismounts();
    std::deque<CNavLadder> ladderStorage;
    CUtlVector<CNavLadder*> m_ladders;
    void resetSearchMarkers() const {
        FOR_EACH_VEC(TheNavAreas,i) TheNavAreas[i]->m_nearNavSearchMarker = 0;
    }
    // Keep retired storage until the pass ends. All area pointers stay
    // stable, and references to retired IDs can be diagnosed unambiguously.
    std::deque<CNavArea> areas;
    // Sparse outer X, contiguous inner Y. Only exact lattice coordinates
    // are keys. The newest-first same-XY list is still owned by CNavNode.
    static constexpr int gridLimit = int(16384/vnav::step)+1;
    std::array<std::unique_ptr<CNavNode*[]>,2*gridLimit+1> columns;
    mutable CUtlVector<NavAreaVector> m_grid;
    float m_minX = 0, m_minY = 0, m_gridCellSize = 300.0f;
    int m_gridSizeX = 0, m_gridSizeY = 0;
    int WorldToGridX(float) const;
    int WorldToGridY(float) const;
    void AllocateGrid(float,float,float,float);
    int GetGridSize(bool) const { return int(GenerationStepSize); }
    void OnNodeAdded(CNavNode*) {} // default implementation in nav_mesh.h
    CNavNode* AddNode(const Vector&,const Vector&,NavDirType,CNavNode*,bool,float,float,float);
    CNavNode* GetNextWalkableSeedNode();
    bool CheckObstacles(CNavNode*,int,int,int,int);
    int nextCoverRank = 0;
    bool TestArea(CNavNode*,int,int);
    int BuildArea(CNavNode*,int,int);
    void CreateNavAreasFromNodes();
    void filteredCover();
    void MarkJumpAreas();
    void RaiseAreasWithInternalObstacles();
    void measureIsolatedTops(Snapshot& out);
    void ConnectGeneratedAreas();
    void StitchGeneratedAreas();
    void StitchMesh(IncrementallyGeneratedAreas&) { unsupported(); }
    void MarkPlayerClipAreas();
    void MergeGeneratedAreas();
    void mergeLocal();
    void compactAreas();
    bool tryMerge(CNavArea*);
    void SplitAreasUnderOverhangs();
    void SquareUpAreas();
    void MarkStairAreas();
    void StichAndRemoveJumpAreas();
    void RemoveJumpAreas();
    void HandleObstacleTopAreas();
    void CreateObstacleTopAreas();
    bool CreateObstacleTopAreaIfNecessary(CNavArea*,CNavArea*,NavDirType,bool);
    void RemoveOverlappingObstacleTopAreas();
    void FixUpGeneratedAreas();
    void FixCornerOnCornerAreas();
    void FixConnections();
    void StripNavigationAreas() {} // only clears spot encounters / analyzed flag, not created yet
    NavCornerType m_markedCorner = NUM_CORNERS;
    void SetMarkedArea(CNavArea* a) { if (a) unsupported(); }
    void DestroyHidingSpots();
    void analyze(Analysis mode);
    template<class Run> void measure(StageStats& stage,Run execute) {
        using namespace std::chrono;
        const auto before = traces;
        auto start = steady_clock::now();
        execute();
        stage = {duration<double,std::milli>(steady_clock::now()-start).count(),traces-before};
    }
    void BeginVisibilityComputations();
    void EndVisibilityComputations();
    void buildCover(std::span<const vnav::Seed>);
    void postProcess(Snapshot*);
    void capture(Snapshot&,const char*) const;
    bool GetSimpleGroundHeight(const Vector&,float*,Vector*) const;
    bool FindGroundForNode(Vector*,Vector*);
    void AddWalkableSeed(const Vector&,const Vector&);
    bool SampleStep();

public:
    CNavNode** gridSlot(const Vector& p) {
        if (!window || std::abs(p.x)>16384 || std::abs(p.y)>16384) return nullptr;
        int x = int(p.x/vnav::step), y = int(p.y/vnav::step);
        if (x*vnav::step!=p.x || y*vnav::step!=p.y) return nullptr;
        auto& column = columns[gridLimit+x];
        if (!column) column = std::make_unique<CNavNode*[]>(2*gridLimit+1);
        return &column[gridLimit+y];
    }
    CNavArea* CreateArea() {
        return &areas.emplace_back(unsigned(areas.size()+1));
    }
    HidingSpot* CreateHidingSpot() const;
    void AddNavArea(CNavArea*);
    void RemoveNavArea(CNavArea*);
    void DestroyArea(CNavArea*);
    // No actors, editor state or prior NAV in a fresh pass.
    bool IsGenerating() const { return true; }
    bool IsInSelectedSet(const CNavArea*) const { return false; }
    void AddToSelectedSet(CNavArea*) { unsupported(); }
    void RemoveFromSelectedSet(CNavArea*) {}
    void OnEditCreateNotify(CNavArea*) {}
    void OnEditDestroyNotify(CNavArea*) {}
    std::vector<vnav::ClimbEnds> ladderEnds() const {
        std::vector<vnav::ClimbEnds> ends;
        auto id = [](CNavArea* a) { return a ? a->GetID() : 0u; };
        for (const auto& l : ladderStorage)
            ends.push_back({id(l.m_bottomArea),id(l.m_topForwardArea),
                            id(l.m_topLeftArea),id(l.m_topRightArea),id(l.m_topBehindArea)});
        return ends;
    }
    void setLadders(std::span<const vnav::Climb> climbs) {
        for (const auto& path : climbs) {
            auto& ladder = ladderStorage.emplace_back();
            ladder.m_dir = NavDirType(path.facing);
            ladder.m_bottom.Init(path.face.x,path.face.y,path.approach.z);
            ladder.m_top.Init(path.face.x,path.face.y,path.exit.z);
            m_ladders.AddToTail(&ladder);
        }
    }
    bool GetGroundHeight(const Vector&,float*,Vector* = nullptr) const;
    CNavArea* GetNearestNavArea(const Vector&,bool,float=10000.f,bool=false,bool=true,int=-1) const;
    const vnav::Collision& scene;
    const bool indexed;
    bool deferSplitRemoval = false;
    std::optional<float> crouchLift; // reset on entry to each CheckCrouch
    Timings timings;
    std::uint64_t traces = 0;
    std::optional<vnav::Collision::MovementWindow> window;
    explicit CNavMesh(const vnav::World& input,bool fastMesh)
        : world(input), scene(input.collision), indexed(fastMesh) {
        if (fastMesh) window.emplace(scene);
        if (TheNavMesh) throw std::logic_error("SDK sampling is non-reentrant");
        setLadders(input.climbs);
        TheNavMesh = this;
    }
    CNavMesh(const CNavMesh&) = delete;
    CNavMesh& operator=(const CNavMesh&) = delete;
    ~CNavMesh() {
        DestroyHidingSpots();
        TheNavAreas.RemoveAll();
        CNavNode::CleanupGeneration();
        TheNavMesh = nullptr;
    }
    unsigned GetGenerationTraceMask() const;
    float SnapToGrid(float,bool = false) const;
    CNavArea* GetNavArea(const Vector&,float = 120.0f) const;
#define Warning(...) throw std::logic_error("SDK extent search outside grid")
#include "sdk_members.inc"
#undef Warning
    void computeVisibility(const vnav::Pvs&, vnav::Visibility&);
    Snapshot run(std::span<const vnav::Seed> seeds, bool stages);
    vnav::Mesh generate(std::span<const vnav::Seed> seeds, Analysis mode, SightPass sight);
};

vnav::Vec vec(const Vector& p) { return {p.x,p.y,p.z}; }
Vector sdk(vnav::Vec p) { return {p.x,p.y,p.z}; }
void UTIL_TraceHull(const Vector& start, const Vector& end, const Vector& mins, const Vector& maxs,
                    unsigned mask, CTraceFilterWalkableEntities*, trace_t* result) {
    constexpr unsigned sniperMask = CONTENTS_SOLID|CONTENTS_MOVEABLE|CONTENTS_PLAYERCLIP;
    constexpr unsigned sightMask = MASK_BLOCKLOS_AND_NPCS|CONTENTS_IGNORE_NODRAW_OPAQUE;
    if (mask!=MASK_NPCSOLID_BRUSHONLY && mask!=sniperMask && mask!=sightMask) unsupported();
    auto query = mask==sniperMask ? vnav::Query::Sniper :
                 mask==sightMask ? vnav::Query::Vision : vnav::Query::Movement;
    ++TheNavMesh->traces;
    const auto offset = (vec(maxs)+vec(mins))*.5f;
    const auto half = (vec(maxs)-vec(mins))*.5f;
    const auto p = vec(start)+offset, to = vec(end)+offset;
    auto hit = TheNavMesh->window && query==vnav::Query::Movement
             ? TheNavMesh->window->trace(p,to,half)
             : TheNavMesh->scene.traceHull(p,to,half,query);
    result->fraction = hit.fraction;
    result->startsolid = hit.solid;
    result->allsolid = hit.allSolid;
    result->displacement = hit.terrain;
    result->surface.flags = hit.sky ? SURF_SKY : 0;
    result->plane.normal = sdk(hit.normal);
    result->endpos = hit.fraction == 1 ? end : start + (end-start)*hit.fraction;
}

void UTIL_TraceHull(const Vector& start, const Vector& end, const Vector& mins, const Vector& maxs,
                    unsigned mask, CBaseEntity* ignore, int group, trace_t* result) {
    if (ignore || group != COLLISION_GROUP_NONE) unsupported();
    UTIL_TraceHull(start,end,mins,maxs,mask,nullptr,result);
}

// For the static scene, NPC and monster entities are absent and the
// collision set already includes solid props. Only the filter differs.
void UTIL_TraceHull(const Vector& start, const Vector& end, const Vector& mins, const Vector& maxs,
                    unsigned mask, CTraceFilterNoNPCsOrPlayer*, trace_t* result) {
    if (mask!=MASK_NPCSOLID && mask!=(MASK_BLOCKLOS_AND_NPCS|CONTENTS_IGNORE_NODRAW_OPAQUE)) unsupported();
    UTIL_TraceHull(start,end,mins,maxs,mask==MASK_NPCSOLID ? MASK_NPCSOLID_BRUSHONLY : mask,
                   static_cast<CTraceFilterWalkableEntities*>(nullptr),result);
}

void UTIL_TraceLine(const Vector& start, const Vector& end, unsigned mask, void*, int, trace_t* result) {
    UTIL_TraceHull(start,end,vec3_origin,vec3_origin,mask,static_cast<CTraceFilterWalkableEntities*>(nullptr),result);
}

void UTIL_TraceLine(const Vector& start,const Vector& end,unsigned mask,
                    CTraceFilterGroundEntities* filter,trace_t* result) {
    UTIL_TraceHull(start,end,vec3_origin,vec3_origin,mask,filter,result);
}

#include "vis_adapter.inc"

#pragma warning(push)
#pragma warning(disable: 4100 4101 4127 4244 4305 4456 4702)
#define Error(message) throw std::runtime_error(message)
#define VPROF_BUDGET(...) ((void)0)
#define Msg(...) ((void)0)
#define DevMsg(...) ((void)0)
#define VPROF(...) ((void)0)
#include "graph.inc"
#include "sdk_body.inc"
#undef VPROF
#undef DevMsg
#undef Msg
#undef VPROF_BUDGET
#undef Error
#pragma warning(pop)

void CNavMesh::computeVisibility(const vnav::Pvs& pvs,vnav::Visibility& result) {
    if (pvs.bits.empty())
        std::fprintf(stderr,"SDK: no usable BSP PVS, using line-of-sight only\n");
    EnginePvs session(pvs);
    struct Cleanup {
        ~Cleanup() {
            delete g_pNavVisPairHash;
            g_pNavVisPairHash = nullptr;
            g_pCurVisArea = nullptr;
            g_ComputedVis.items.clear();
        }
    } cleanup;
    // Radius and extent visitors have independent static counters that
    // share the same per-area marker. The SDK randomizes the counter seeds.
    // Our deterministic stand-in starts at zero; begin a fresh search epoch.
    resetSearchMarkers();
    BeginVisibilityComputations();
    FOR_EACH_VEC(TheNavAreas,i) TheNavAreas[i]->ComputeVisibilityToMesh();
    EndVisibilityComputations();

    std::vector<vnav::Id> ranks(areas.size()+1,~vnav::Id{0});
    for (const auto& area : areas) {
        if (area.retired) continue;
        ranks[area.GetID()] = vnav::Id(result.targets.size());
        result.targets.push_back(area.GetID());
    }
    if (result.targets.size()!=std::size_t(TheNavAreas.Count()))
        throw std::logic_error("unregistered live SDK area");
    FOR_EACH_VEC(TheNavAreas,i) {
        auto& row = result.rows.emplace_back();
        auto* source = TheNavAreas[i];
        if (auto* anchor = source->m_inheritVisibilityFrom.area) {
            if (anchor==source || anchor->retired || anchor->m_inheritVisibilityFrom.area)
                throw std::logic_error("invalid SDK visibility anchor");
            row.inherit = anchor->GetID();
        }
        const auto& entries = source->m_potentiallyVisibleAreas;
        row.entries.reserve(entries.Count());
        FOR_EACH_VEC(entries,j) {
            const auto& entry = entries[j];
            if (!entry.area || entry.area->retired || entry.attributes>3 || (!row.inherit && !entry.attributes))
                throw std::logic_error("invalid SDK visibility entry");
            row.entries.push_back({ranks.at(entry.area->GetID()),entry.attributes});
        }
    }
}

void CNavMesh::DestroyArea(CNavArea* dead) {
    // Spatial and graph side effects of nav_area.cpp:532-551. There are
    // no actors, spot encounters or ladders in this generation phase.
    if (dead->retired || (!indexed && TheNavAreas.HasElement(dead))) unsupported();
    for (auto* source : dead->referrers())
        if (!source->retired) source->OnDestroyNotify(dead);
    RemoveNavArea(dead);
    dead->retired = true;
}

void CNavMesh::capture(Snapshot& out,const char* name) const {
    Stage current{name,{}};
    current.graph.reserve(TheNavAreas.Count());
    FOR_EACH_VEC(TheNavAreas,i) {
        CNavArea* a = TheNavAreas[i];
        if (a->retired) throw std::logic_error("retired SDK area in mesh");
        GraphArea record{a->GetID(),a->exportArea(),a->GetCenter().z,{}};
        record.shape.jump = a->HasAttributes(NAV_MESH_JUMP);
        for (int d=0; d<NUM_DIRECTIONS; ++d) {
            auto& exits = a->m_connect[d];
            FOR_EACH_VEC(exits,j) {
                auto* next = exits[j].area;
                if (!next || next->retired || a==next) throw std::logic_error("invalid SDK exit");
                record.exits[d].push_back(next->GetID());
            }
            auto& incoming = a->m_incomingConnect[d];
            FOR_EACH_VEC(incoming,j) {
                if (!incoming[j].area || incoming[j].area->retired)
                    throw std::logic_error("retired SDK incoming connection");
            }
        }
        current.graph.push_back(std::move(record));
    }
    out.stages.push_back(std::move(current));
}

void CNavMesh::measureIsolatedTops(Snapshot& out) {
    // Take the already-saved cover as the control. Do not imply that
    // these candidates survive stair adjacency, merging or overlap fixes.
    TheNavAreas.RemoveAll();
    for (auto& area : areas) {
        if (area.HasAttributes(NAV_MESH_JUMP) ||
            area.GetSizeX()!=GenerationStepSize || area.GetSizeY()!=GenerationStepSize) continue;
        AddNavArea(&area);
        TheNavAreas.AddToTail(&area);
    }
    RaiseAreasWithInternalObstacles();
    for (std::size_t i=0; i<areas.size(); ++i) {
        if (areas[i].HasAttributes(NAV_MESH_OBSTACLE_TOP))
            out.isolatedTops.push_back({i,areas[i].exportArea()});
    }
}

#include "cover.inc"

// GMod's player can duck under a lower roof than NavTraceMaxs. Add only
// missing patches around a validated exit before hiding/visibility. Use
// the SDK's own area, grid and link mutators, not overlapping duplicates.
void CNavMesh::addDismounts() {
    vnav::Mesh geometry;
    const auto count = std::size_t(TheNavAreas.Count());
    geometry.reserve(count);
    FOR_EACH_VEC(TheNavAreas,i) {
        auto* a = TheNavAreas[i];
        auto [bounds,z,flags,jump] = a->exportArea();
        vnav::Area shape{a->GetID(),bounds,z,a->GetCenter().z,{},{}};
        shape.attributes = flags;
        geometry.push_back(std::move(shape));
    }
    vnav::appendDismounts(world,geometry);
    if (geometry.size()==count) return;
    for (std::size_t i=count; i<geometry.size(); ++i) {
        auto& a = geometry[i];
        auto corners = a.bounds.corners();
        auto point = [&](int k) { return sdk(vnav::atHeight(corners[k],a.z[k])); };
        auto* area = CreateArea();
        area->Build(point(0),point(1),point(2),point(3));
        area->SetAttributes(a.attributes);
        TheNavAreas.AddToTail(area);
        AddNavArea(area);
    }
    for (std::size_t i=0; i<geometry.size(); ++i)
        for (int d=0; d<NUM_DIRECTIONS; ++d)
            for (auto j : geometry[i].adjacent[d])
                if (i>=count || j>=count)
                    TheNavAreas[int(i)]->ConnectTo(TheNavAreas[int(j)],NavDirType(d));
}


void CNavMesh::buildCover(std::span<const vnav::Seed> seeds) {
    measure(timings.sampling,[&] {
        for (const auto& seed : seeds) AddWalkableSeed(sdk(seed.pos),sdk(seed.normal));
        auto drain = [&] {
            while (SampleStep()) {
                if (CNavNode::GetListLength() > 2000000)
                    throw std::runtime_error("SDK node budget exceeded");
            }
        };
        drain();
        timings.unexaminedSeeds = seeds.size()-std::size_t(m_seedIdx);
        // Preserve the stock early stop for explicit seeds. Auto mode
        // gets at most one spawn. Exhaust its component and ladder ends
        // first; only then test each grid-snapped hint at its own height.
        for (const auto& hint : world.floorHints) {
            auto pos = sdk(hint.pos);
            if (CNavNode::GetNode(pos)) continue;
            AddWalkableSeed(pos,sdk(hint.normal));
            ++timings.hintsUsed;
            drain();
        }
    });
    const bool filter = window.has_value();
    window.reset(); // later traces use the BVH; node lookup ends with sampling
    columns = {};
    measure(timings.cover,[&] {
        if (filter) filteredCover();
        else CreateNavAreasFromNodes();
    });
}

Snapshot CNavMesh::run(std::span<const vnav::Seed> seeds, bool stages) {
    buildCover(seeds);
    Snapshot out;
    out.nodes = CNavNode::GetListLength();
    out.examinedSeeds = unsigned(m_seedIdx);

    for (auto* n = CNavNode::GetFirst(); n; n = n->GetNext()) {
        if (!n->GetParent()) ++out.usedSeeds;
        if (n->IsClosedCell()) ++out.closed;
        for (int d = 0; d < NUM_DIRECTIONS; ++d) {
            if (!n->GetConnectedNode(NavDirType(d))) continue;
            ++out.links;
            if (n->m_obstacleHeight[d] > MaxTraversableHeight)
                out.obstacles.push_back({vec(*n->GetPosition()),d,n->m_obstacleHeight[d],
                                         n->m_obstacleStartDist[d],n->m_obstacleEndDist[d]});
        }
    }
    for (int i=0; i<TheNavAreas.Count(); ++i) out.areas.push_back(TheNavAreas[i]->exportArea());
    if (stages) {
        postProcess(&out);
        out.ladderEnds = ladderEnds();
        if (!out.stages.empty()) {
            const auto& connected = out.stages.front().graph;
            if (connected.size()!=out.areas.size()) unsupported();
            for (std::size_t i=0; i<connected.size(); ++i) out.areas[i].jump = connected[i].shape.jump;
        }
    } else {
        MarkJumpAreas();
        for (int i=0; i<TheNavAreas.Count(); ++i)
            out.areas[i].jump = TheNavAreas[i]->HasAttributes(NAV_MESH_JUMP);
        measureIsolatedTops(out);
    }
    out.traces = traces;
    return out;
}
// Compile directly from live SDK areas. The diagnostic snapshots and
// optimized mesh are never built in this mode. Preserve IDs, side order,
// attributes and the pre-snap center height used by visibility.
void CNavMesh::analyze(Analysis mode) {
    if (mode==Analysis::None) return;
    // Both modes use the SDK hiding spots. Fast passes operate on the
    // exported graph below rather than mutating global SDK markers.
    nav_quicksave.value = mode==Analysis::FullSpots ? 0.f : 1.f;
    DestroyHidingSpots(); // resets m_nextID to zero, as in UpdateGeneration
    measure(timings.hiding,[&] {
        FOR_EACH_VEC(TheNavAreas,i) TheNavAreas[i]->ComputeHidingSpots();
    });
    // HidingSpot's SDK constructor does not initialize m_marker. Do not
    // rely on the game's allocator returning zero-filled memory.
    HidingSpot::m_masterMarker = 0;
    FOR_EACH_VEC(TheHidingSpots,i) TheHidingSpots[i]->Mark();
    measure(timings.encounters,[&] {
        FOR_EACH_VEC(TheNavAreas,i) TheNavAreas[i]->ComputeSpotEncounters();
    });
    measure(timings.sniper,[&] {
        FOR_EACH_VEC(TheNavAreas,i) TheNavAreas[i]->ComputeSniperSpots();
    });
}

vnav::Mesh CNavMesh::generate(std::span<const vnav::Seed> seeds, Analysis mode, SightPass sight) {
    buildCover(seeds);
    measure(timings.graph,[&] { postProcess(nullptr); });
    if (!TheNavAreas.Count()) throw std::runtime_error("SDK did not generate any areas");
    // The SDK materializes a pointer pair even for invisible neighbours,
    // and compares adjacent lists quadratically. Bound this reference run.
    if (mode!=Analysis::None && sight==SightPass::SDK && TheNavAreas.Count()>2048)
        throw std::runtime_error("SDK visibility limited to 2048 areas; use --fast-vis or --mesh-only");
    analyze(mode);
    const auto count = std::size_t(TheNavAreas.Count());
    std::vector<std::size_t> index(areas.size()+1,count);
    vnav::Mesh result;
    result.reserve(count);
    FOR_EACH_VEC(TheNavAreas,i) {
        const auto* area = TheNavAreas[i];
        const auto id = area->GetID();
        if (area->retired || index.at(id)!=count || area->HasAttributes(NAV_MESH_JUMP))
            throw std::logic_error("invalid final SDK area");
        index[id] = result.size();
        const auto shape = area->exportArea();
        if (!(shape.bounds.width()>0 && shape.bounds.height()>0))
            throw std::logic_error("degenerate SDK area");
        vnav::Area item{id,shape.bounds,shape.z,area->GetCenter().z,{},{}};
        item.attributes = std::uint32_t(shape.flags);
        FOR_EACH_VEC(area->m_hidingSpots,j) {
            const auto* spot = area->m_hidingSpots[j];
            const auto& p = spot->GetPosition();
            item.spots.push_back({spot->GetID(),{p.x,p.y},p.z,vnav::Byte(spot->GetFlags())});
        }
        FOR_EACH_VEC(area->m_spotEncounters,j) {
            const auto& path = *area->m_spotEncounters[j];
            vnav::Encounter rec{path.from.area->GetID(),path.to.area->GetID(),
                                vnav::Byte(path.fromDir),vnav::Byte(path.toDir),{}};
            // nav_file.cpp:307-333: unsigned byte count and truncated fraction.
            const int limit = std::min(255,path.spots.Count());
            if (limit!=path.spots.Count())
                std::fprintf(stderr,"SDK: truncated encounter %u:%d to 255 spots\n",id,j);
            for (int k=0; k<limit; ++k) {
                const auto& spot = path.spots[k];
                rec.order.push_back({spot.spot->GetID(),vnav::Byte(255*spot.t)});
            }
            item.encounters.push_back(std::move(rec));
        }
        result.push_back(std::move(item));
    }
    FOR_EACH_VEC(TheNavAreas,i) {
        for (int d=0; d<NUM_DIRECTIONS; ++d) {
            const auto& side = TheNavAreas[i]->m_connect[d];
            FOR_EACH_VEC(side,j) {
                auto next = index.at(side[j].area->GetID());
                if (next==count || next==std::size_t(i)) throw std::logic_error("invalid SDK exit");
                result[i].adjacent[d].push_back(next);
            }
        }
    }
    return result;
}

} // namespace

Compilation generate(const vnav::World& world, Analysis mode, SightPass sight, unsigned threads, bool fastMesh) {
    using namespace std::chrono;
    if (!world.floorHints.empty() && (!fastMesh || world.seeds.size()>1))
        throw std::logic_error("automatic hints require accelerated SDK sampling and at most one spawn");
    Compilation output;
    {
        CNavMesh mesh(world,fastMesh);
        output.mesh = mesh.generate(world.seeds,mode,sight);
        output.ladders = vnav::connectClimbs(world,output.mesh,mesh.ladderEnds());
        output.timings = mesh.timings;
        if (mode==Analysis::None) return output;
        if (sight==SightPass::SDK) {
            auto begin = steady_clock::now();
            mesh.computeVisibility(world.pvs,output.visibility);
            output.visibilityMs = duration<double,std::milli>(steady_clock::now()-begin).count();
        }
    }
    // Release all SDK nodes and the area grid before allocating fast rows.
    if (mode==Analysis::FastSpots && sight!=SightPass::SDK) {
        vnav::FullStats stats;
        output.visibility = vnav::analyzeFull(world,output.mesh,threads,sight==SightPass::Cuda,stats);
        output.visibilityMs = stats.visibilityMs;
        output.timings.parallelSightThreads = stats.sightThreads;
        output.timings.encounters = stats.encounters;
        output.timings.sniper = stats.sniper;
    } else if (mode==Analysis::FastSpots) {
        auto run = [&](StageStats& stage, auto analyze) {
            auto start = steady_clock::now();
            stage.traces = analyze(world.collision,output.mesh,threads);
            stage.ms = duration<double,std::milli>(steady_clock::now()-start).count();
        };
        run(output.timings.encounters,vnav::analyzeEncounters);
        run(output.timings.sniper,vnav::analyzeSnipers);
    } else if (sight!=SightPass::SDK) {
        auto begin = steady_clock::now();
        output.visibility = vnav::analyzeVisibility(world,output.mesh,threads,sight==SightPass::Cuda);
        output.visibilityMs = duration<double,std::milli>(steady_clock::now()-begin).count();
    }
    return output;
}

Snapshot sample(const vnav::World& world, bool stages, bool fastMesh) {
    if (!world.floorHints.empty()) throw std::runtime_error("reference probe: automatic hints not supported");
    CNavMesh mesh(world,fastMesh);
    return mesh.run(world.seeds,stages);
}
}
