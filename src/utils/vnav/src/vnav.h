#pragma once

#include "collision.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace vnav {
using Id = std::uint32_t;
using Byte = std::uint8_t;
constexpr float step = 25;  // nav.h: GenerationStepSize
constexpr float hullRadius = 0.45f; // nav_generate.cpp: NavTraceMins/Maxs
constexpr float humanHeight = 71;
constexpr float eye = 0.75f * humanHeight;

constexpr float stepHeight = 18, maxClimb = 200, deathDrop = 400, crouchHeight = 55;
constexpr Vec sampleHull{hullRadius,hullRadius,crouchHeight/2};
constexpr float minSlope = .7f;

struct Point { float x, y; };
inline Vec atHeight(Point p, float z) { return {p.x,p.y,z}; }
struct Rect {
    float left, top, right, bottom;
    float width() const { return right - left; }
    float height() const { return bottom - top; }
    Point center() const { return {(left + right) / 2, (top + bottom) / 2}; }
    std::array<Point, 4> corners() const {
        return {{{left, top}, {right, top}, {right, bottom}, {left, bottom}}};
    }
    Rect expand(float dx, float dy) const {
        return {left - dx, top - dy, right + dx, bottom + dy};
    }
    bool contains(Point p) const {
        return left <= p.x && p.x <= right && top <= p.y && p.y <= bottom;
    }
};

struct Pvs {
    std::vector<Byte> bits;
    unsigned stride = 0;

    // Only the world partition is used by the engine PVS interface.
    // Negative child k encodes leaf -(k+1), including solid leaves.
    struct Node { Vec normal; float distance; int type; int child[2]; };
    std::vector<Node> nodes;
    std::vector<int> clusters;
    int clusterAt(Vec p) const;
    // Ordered, limited to the first 256 leaves. A solid leaf terminates
    // the query, so the caller never sees any clusters after that leaf.
    void boxClusters(Bounds box, std::vector<int>& result) const;
};

enum Side { North, East, South, West };
struct LadderMarker { Vec lower, upper; };
struct Climb {
    Point face;
    float width;
    Side facing;
    Vec approach, exit;
};
struct ClimbEnds {
    Id bottom, forward, left, right, behind; // raw SDK candidates; zero means no attachment
};
struct Ladder {
    Climb path;
    Id bottom, top; // NAV area IDs
};

struct World {
    std::uint32_t bspSize;
    std::vector<Seed> seeds;
    std::vector<Seed> floorHints; // ground-checked, snapped NPC nodes and brush tops
    std::vector<Climb> climbs;
    Collision collision;
    Pvs pvs;
    bool walkStairs = false;
};

struct Spot { Id id; Point pos; float z; Byte flags; };
struct Encounter {
    Id from, to; // NAV IDs, not mesh indices
    Byte fromDir, toDir;
    struct Order { Id spot; Byte t; };
    std::vector<Order> order;
};
struct Area {
    Id id;
    Rect bounds;
    std::array<float,4> z; // NW, NE, SE, SW
    float centerZ; // during generation this can differ from the serialized corners' midpoint
    Vec center() const { return atHeight(bounds.center(), centerZ); }
    float height(Point p) const {
        float u = std::clamp((p.x-bounds.left)/bounds.width(),0.f,1.f);
        float v = std::clamp((p.y-bounds.top)/bounds.height(),0.f,1.f);
        return std::lerp(std::lerp(z[0],z[1],u),std::lerp(z[3],z[2],u),v);
    }
    std::array<std::vector<std::size_t>, 4> adjacent; // mesh indices, not NAV IDs
    std::vector<Spot> spots;
    std::vector<Encounter> encounters;
    static constexpr std::uint32_t crouch = 0x1, stairs = 0x1000;
    std::uint32_t attributes = 0; // NAV v16 bit mask, including NO_MERGE / OBSTACLE_TOP
    bool has(std::uint32_t mask) const { return (attributes & mask)!=0; }
    std::array<std::vector<Id>,2> ladders; // up, down
};
using Mesh = std::vector<Area>;

struct Input {
    bool worldOnly = false;
    bool staticScene = false;
    bool autoSeeds = false;
    bool meshOnly = false;
    bool fullSpots = false; // optional SDK encounter and sniper passes
    bool walkStairs = false;
    bool approximateProps = false;
    std::vector<Vec> seeds;
    std::vector<std::filesystem::path> vpks, mounts;
};
World readWorld(const std::filesystem::path& bsp, const Input& options);
void findClimbs(World& world, std::span<const LadderMarker> markers, std::span<const Bounds> brushes);
void appendDismounts(const World& world, Mesh& geometry);
std::vector<Ladder> connectClimbs(const World& world, Mesh& mesh,
                                  std::span<const ClimbEnds> candidates = {});
Mesh buildMesh(const World& world, unsigned threads);
void analyzeHiding(const World& world, Mesh& mesh);
struct Visibility;
Visibility analyzeVisibility(const World& world, const Mesh& mesh, unsigned threads, bool cuda = false);
void save(const std::filesystem::path& output, const World& world, const Mesh& mesh,
          std::span<const Ladder> ladders, const Visibility& visibility);
}
