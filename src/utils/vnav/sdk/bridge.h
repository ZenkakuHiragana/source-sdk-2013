#pragma once

#include "visibility.h"
#include "analysis.h"

namespace reference {
// Stage boundary: before ConnectGeneratedAreas, MarkJumpAreas and merging.
struct InitialArea {
    vnav::Rect bounds;
    std::array<float,4> z; // NW NE SE SW
    int flags; // before MarkJumpAreas
    bool jump; // classified separately
};
struct Obstacle {
    vnav::Vec from;
    int direction;
    float height, start, end;
};
struct IsolatedTop {
    std::size_t source; // index in areas, not a game ID
    InitialArea raised;
};
struct GraphArea {
    vnav::Id id;
    InitialArea shape;
    float centerZ;
    std::array<std::vector<vnav::Id>,4> exits;
};
struct Stage {
    const char* name;
    std::vector<GraphArea> graph;
};
struct Snapshot {
    unsigned nodes = 0, links = 0, closed = 0;
    unsigned usedSeeds = 0, examinedSeeds = 0;
    std::uint64_t traces = 0;
    std::vector<Obstacle> obstacles;
    std::vector<InitialArea> areas;
    std::vector<IsolatedTop> isolatedTops;
    std::vector<Stage> stages;
    std::vector<vnav::ClimbEnds> ladderEnds; // bottom, forward, left, right, behind
};
void selfTest(bool cuda);
enum class Analysis { None, Quick, FullSpots, FastSpots };
using vnav::StageStats;
struct PassStats {
    const char* name;
    std::size_t areas;
    StageStats stats;
};
struct Timings {
    std::vector<PassStats> passes;
    StageStats sampling, cover, graph, hiding, encounters, sniper;
    std::size_t hintsUsed = 0, unexaminedSeeds = 0;
    unsigned parallelSightThreads = 0;
};
struct Compilation {
    Timings timings;
    vnav::Mesh mesh;
    std::vector<vnav::Ladder> ladders;
    vnav::Visibility visibility;
    double visibilityMs = 0;
};
enum class SightPass { SDK, Fast, Cuda };
Compilation generate(const vnav::World& world, Analysis mode, SightPass sight, unsigned threads,
                     bool fastMesh = false);
Snapshot sample(const vnav::World& world, bool stages = false,bool fastMesh = false);
}
