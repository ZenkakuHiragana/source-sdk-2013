#include "vnav.h"
#include "props.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <iostream>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <map>
#include <sstream>
#include <stdexcept>

namespace vnav {
namespace {
// Disk layout: src/public/bspfile.h and gamebspfile.h. No SDK runtime required.
static_assert(std::endian::native == std::endian::little);
struct Lump { std::uint32_t offset, length, version, expanded; };
struct Header { std::uint32_t magic, version; Lump lumps[64]; int revision; };
struct Plane { Vec normal; float distance; int type; };
struct TexInfo { float coords[16]; int flags, data; };
struct Brush { int first, count, contents; };
struct BrushSide { std::uint16_t plane; std::int16_t texture, displacement, bevel; };
struct GameLump { std::uint32_t id, flagsAndVersion, offset, length; };
static_assert(sizeof(Header) == 1036 && sizeof(Plane) == 20 && sizeof(Brush) == 12);
static_assert(sizeof(BrushSide) == 8 && sizeof(GameLump) == 16);
enum { Entities = 0, Planes = 1, Vertices = 3, Visibility = 4, Faces = 7, Edges = 12, SurfEdges = 13,
       Models = 14, Brushes = 18, Sides = 19, Displacements = 26, DispVerts = 33,
       Game = 35, DispTris = 48, FacesHDR = 58 };


struct Face {
    std::uint32_t planeAndFlags;
    int first;
    std::int16_t count, texture, displacement;
    Byte rest[42];
};
struct DispInfo {
    Vec start;
    int vertex, triangle, power, minTess;
    float smoothing;
    int contents;
    std::uint16_t face;
    Byte rest[138];
};
struct DispVertex { Vec direction; float distance, alpha; };
static_assert(sizeof(Face)==56 && sizeof(DispInfo)==176 && sizeof(DispVertex)==20);

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

class Bsp {
    std::ifstream file;
    Header header{};
public:
    std::uint32_t size;
    std::vector<Prop> props;
    Bsp(const std::filesystem::path& path, bool worldOnly) : file(path, std::ios::binary | std::ios::ate) {
        require(file.is_open(), "cannot open input BSP");
        const std::streamoff bytes = file.tellg();
        require(bytes >= std::streamoff(sizeof(Header)) && bytes <= UINT32_MAX, "invalid BSP size");
        size = static_cast<std::uint32_t>(bytes);
        read(0, &header, sizeof(header));
        require(header.magic == 0x50534256 && header.version == 20, "expected VBSP version 20");
        for (const auto& l : header.lumps) {
            if (l.length) require(l.offset >= sizeof(header) && l.offset <= size &&
                                  l.length <= size - l.offset, "BSP lump outside file");
        }
        if (!worldOnly) {
            checkProps();
        }
    }

    bool has(int index) const { return header.lumps[index].length != 0; }

    template<typename T>
    std::vector<T> lump(int index, unsigned limit, unsigned version = 0) {
        auto l = header.lumps[index];
        require(!l.expanded && l.version == version, "unsupported: compressed or versioned BSP lump");
        require(l.length && l.length % sizeof(T) == 0 && l.length / sizeof(T) <= limit,
                "invalid BSP lump length");
        std::vector<T> items(l.length / sizeof(T));
        read(l.offset, items.data(), l.length);
        return items;
    }

private:
    void read(std::uint32_t offset, void* data, std::size_t n) {
        file.seekg(offset);
        require(bool(file.read(static_cast<char*>(data), n)), "truncated BSP");
    }

    void checkProps() {
        const auto g = header.lumps[Game];
        if (!g.length) return;
        require(!g.expanded && g.length >= 4, "invalid game lump");
        std::uint32_t count;
        read(g.offset, &count, 4);
        require(count <= (g.length - 4) / sizeof(GameLump), "invalid game directory");
        for (std::uint32_t i = 0; i < count; ++i) {
            GameLump entry;
            read(g.offset + 4 + i * 16, &entry, sizeof(entry));
            if (entry.id != 0x73707270) continue; // sprp: model, leaf and instance counts
            require(entry.offset >= g.offset && entry.offset <= g.offset + g.length &&
                    entry.length <= g.offset + g.length - entry.offset, "invalid static prop lump");
            require(!(entry.flagsAndVersion & 0xffff) && entry.length <= 32*1024*1024,
                    "unsupported compressed or oversized static prop lump");
            std::vector<Byte> data(entry.length);
            read(entry.offset,data.data(),entry.length);
            props = readProps(data,entry.flagsAndVersion >> 16);
            return;
        }
    }
};

bool validPoint(Vec p) {
    return std::abs(p.x) <= 16384 && std::abs(p.y) <= 16384 && std::abs(p.z) <= 16384;
}

// MASK_NPCSOLID_BRUSHONLY and MASK_NAV_VISION (bspflags.h).
// CONTENTS_GRATE stops a moving hull, but not a sight line.
unsigned collisionMask(int contents) {
    return ((contents & 0x2400b) ? unsigned(Query::Movement) : 0) |
           ((contents & 0x06041) ? unsigned(Query::Vision) : 0) |
           ((contents & 0x14001) ? unsigned(Query::Sniper) : 0); // solid, moveable, playerclip
}

void readTerrain(Bsp& bsp, Collision& collision) {
    if (!bsp.has(Displacements)) return;
    const auto faces = bsp.lump<Face>(bsp.has(Faces) ? Faces : FacesHDR,65536,1);
    const auto surfEdges = bsp.lump<int>(SurfEdges,512000);
    const auto edges = bsp.lump<std::array<std::uint16_t,2>>(Edges,256000);
    const auto vertices = bsp.lump<Vec>(Vertices,65536);
    const auto offsets = bsp.lump<DispVertex>(DispVerts,32768*289);
    const auto tags = bsp.lump<std::uint16_t>(DispTris,32768*512);
    const auto surfaces = bsp.lump<DispInfo>(Displacements,32768);
    std::size_t collapsed = 0;
    for (std::size_t index = 0; index < surfaces.size(); ++index) {
        const auto& d = surfaces[index];
        require(d.face < faces.size() && d.power >= 2 && d.power <= 4 && validPoint(d.start),
                "invalid displacement info");
        const auto mask = collisionMask(d.contents);
        require((d.contents & 0x9) && !(d.contents & ~0x38000009),
                "unsupported displacement contents");
        const auto& f = faces[d.face];
        require(f.count == 4 && f.first >= 0 && std::size_t(f.first)+4 <= surfEdges.size() &&
                f.displacement == int(index), "invalid displacement face");
        // Signed surfedges select the start vertex in face winding order.
        std::array<Vec,4> quad;
        int first = 0;
        float nearest = std::numeric_limits<float>::max();
        for (int k = 0; k < 4; ++k) {
            int e = surfEdges[f.first+k];
            require(e > -int(edges.size()) && e < int(edges.size()), "bad displacement edge");
            auto v = edges[std::abs(e)][e < 0];
            require(v < vertices.size() && validPoint(vertices[v]), "bad displacement vertex");
            quad[k] = vertices[v];
            // FindSurfPointStartIndex: compiled vertices may be snapped.
            float dist = (quad[k]-d.start).lengthSq();
            if (dist < nearest) { first = k; nearest = dist; }
        }
        require(nearest <= 1.f, "displacement start not on base quad");
        std::rotate(quad.begin(),quad.begin()+first,quad.end());

        const int n = 1 << d.power, w = n+1;
        require(d.vertex >= 0 && std::size_t(d.vertex)+w*w <= offsets.size() &&
                d.triangle >= 0 && std::size_t(d.triangle)+2*n*n <= tags.size(),
                "invalid displacement range");
        std::array<Vec,17*17> grid;
        for (int i = 0; i <= n; ++i) {
            float t = float(i)/float(n);
            Vec left = quad[0]+(quad[1]-quad[0])*t;
            Vec right = quad[3]+(quad[2]-quad[3])*t;
            for (int j = 0; j <= n; ++j) {
                int at = i*w+j;
                const auto& v = offsets[d.vertex+at];
                grid[at] = left+(right-left)*(float(j)/float(n))+v.direction*v.distance;
                require(validPoint(grid[at]), "invalid terrain coordinates");
            }
        }

        // builddisp.cpp: GenerateCollisionSurface uses alternating diagonals.
        int tri = d.triangle;
        auto add = [&](int a, int b, int c) {
            if (tags[tri++] & 0x20) return;
            // Collapsed rows and triangular patches can contain perfectly
            // valid, zero-area faces. No normal or supporting surface exists.
            if (!collision.addTerrain(grid[a],grid[b],grid[c],mask)) ++collapsed;
        };
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                int a = i*w+j;
                if (a & 1) {
                    add(a,a+w,a+1);
                    add(a+1,a+w,a+w+1);
                } else {
                    add(a,a+w,a+w+1);
                    add(a,a+w+1,a+1);
                }
            }
        }
    }
    if (collapsed)
        std::cerr << "Skipped " << collapsed << " degenerate displacement triangles.\n";
}

struct Instance {
    Vec translation{};
    unsigned mask = 0;
};
struct Origins {
    std::optional<Vec> spawn;
    std::vector<Vec> cameras, hints;
    std::vector<LadderMarker> ladders;
    std::vector<Bounds> rungs;
    std::map<int,Instance> models;
};

Vec coordinates(const std::string& text) {
    Vec p{};
    std::istringstream coords(text);
    require(bool(coords >> p.x >> p.y >> p.z) && validPoint(p),"invalid entity coordinates");
    return p;
}

int integer(const std::string& s) {
    int n = 0;
    auto [last,err] = std::from_chars(s.data(),s.data()+s.size(),n);
    require(err == std::errc{} && last == s.data()+s.size(),"invalid entity integer");
    return n;
}

Origins origins(const std::vector<char>& text, const Input& options) {
    require(text.back() == 0, "unterminated entity lump");
    std::istringstream in(std::string(text.begin(), text.end() - 1));
    Origins result;
    char brace;
    while (in >> brace) {
        require(brace == '{', "expected entity");
        std::string key, value, type, origin, angles, model, parent, point0, point1;
        int solidity = 0, disabled = 0;
        while ((in >> std::ws).peek() != '}') {
            require(bool(in >> std::quoted(key) >> std::quoted(value)), "invalid entity key/value");
            for (auto& c : key) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
            if (key == "classname") type = value;
            if (key == "origin") origin = value;
            if (key == "point0") point0 = value;
            if (key == "point1") point1 = value;
            if (key == "model") model = value;
            if (key == "angles") angles = value;
            if (key == "parentname") parent = value;
            if (key == "solidity") solidity = integer(value);
            if (key == "startdisabled") disabled = integer(value);
        }
        in.get();
        if (type == "info_player_start") {
            if (!result.spawn) result.spawn = coordinates(origin);
            continue;
        }
        if (type == "sky_camera") { result.cameras.push_back(coordinates(origin)); continue; }
        if (type == "info_node" && options.autoSeeds && !origin.empty())
            result.hints.push_back(coordinates(origin));
        if (options.worldOnly) continue;
        if (type == "info_ladder_dismount") continue;
        if (type == "func_useableladder" && parent.empty() && !disabled) {
            auto a = coordinates(point0), b = coordinates(point1);
            if (a.z > b.z) std::swap(a,b);
            result.ladders.push_back({a,b});
            continue;
        }
        if (type == "worldspawn" || type == "light" || type == "light_environment" ||
            type == "light_directional" || type == "light_spot" || type == "info_node" ||
            type == "info_node_air" || type == "infodecal" || type == "shadow_control" ||
            type == "logic_auto" || type.starts_with("env_") || type == "water_lod_control" ||
            type == "info_target" || type == "ambient_generic" || type == "logic_timer") continue;

        unsigned mask = 0;
        if (type == "func_brush" || type == "func_reflective_glass") {
            // nav.h: WALK_THRU_EVERYTHING includes toggle brushes. LOS
            // can still hit an enabled brush even when movement ignores it.
            require(solidity >= 0 && solidity <= 2,"invalid brush solidity");
            if (solidity == 2) mask = allQueries;
            else if (solidity == 0 && !disabled) mask = unsigned(Query::Vision);
        } else if (type == "func_button" || type == "func_wall") {
            mask = allQueries; // use the initial pose, not a simulated animation
        } else if (type.starts_with("trigger_") || type == "func_illusionary" ||
                   type == "func_vehicleclip" || type == "func_areaportal") {
            mask = 0;
        } else if (!options.staticScene) {
            throw std::runtime_error("unsupported entity: "+type+"; try --static-scene");
        }
        if (!model.starts_with('*')) {
            require(!mask,"missing brush model");
            continue;
        }
        int id = integer(model.substr(1));
        require(id > 0,"invalid submodel number");
        if (mask && (!parent.empty() || (!angles.empty() && coordinates(angles).lengthSq() > 0))) {
            require(options.staticScene,"parented or rotated brush; try --static-scene");
            mask = 0;
        }
        Instance item{origin.empty() ? Vec{} : coordinates(origin),mask};
        require(result.models.emplace(id,item).second,"duplicate submodel");
    }
    return result;
}

struct Model { Vec lo, hi, origin; int root, firstFace, count; };
struct Node { int plane, children[2]; Byte rest[20]; };
struct Leaf {
    int contents;
    std::uint16_t cluster, flags;
    std::int16_t lo[3], hi[3];
    std::uint16_t face, faces, first, count;
    Byte rest[4];
    int area() const { return flags & 511; }
};
static_assert(sizeof(Model)==48 && sizeof(Node)==32 && sizeof(Leaf)==32);

// Decompress only PVS, not PAS. No VIS (e.g. a fast VBSP build) is an
// unknown, never a completely hidden map. A missing row is also unknown.
Pvs readPvs(Bsp& bsp) {
    if (!bsp.has(Visibility)) return {};
    const auto data = bsp.lump<Byte>(Visibility,64*1024*1024);
    auto word = [&](std::size_t k) {
        require(k+4 <= data.size(),"truncated visibility directory");
        int v;
        std::memcpy(&v,data.data()+k,4);
        return v;
    };
    int count = word(0);
    require(count >= 0 && count <= 65536 && 4+8u*count <= data.size(),"invalid PVS cluster count");
    Pvs pvs;
    pvs.stride = (count+7)/8;
    auto bytes = std::size_t(count)*pvs.stride;
    if (!count || bytes > 64*1024*1024) return {}; // bound optional acceleration data
    pvs.bits.resize(bytes);
    for (int cluster = 0; cluster < count; ++cluster) {
        int start = word(4+8*cluster);
        Byte* row = pvs.bits.data()+cluster*pvs.stride;
        if (start == -1) { std::fill_n(row,pvs.stride,Byte{255}); continue; }
        require(start >= 4+8*count,"invalid PVS offset");
        std::size_t pos = start;
        for (unsigned j = 0; j < pvs.stride;) {
            require(pos < data.size(),"truncated PVS");
            Byte b = data[pos++];
            if (b) row[j++] = b;
            else {
                require(pos < data.size() && data[pos] && data[pos] <= pvs.stride-j,
                        "invalid PVS zero run");
                j += data[pos++];
            }
        }
    }
    for (auto l : bsp.lump<Leaf>(10,65536,1)) {
        pvs.clusters.push_back(l.cluster==0xffff ? -1 : int(l.cluster));
        if (l.cluster == 0xffff) continue;
        require(l.cluster < count,"invalid leaf cluster");
    }
    // Validate once: a walk can only encounter these nodes, cannot loop,
    // and all leaf and plane indices are in range. Ignore submodel trees.
    const auto planes = bsp.lump<Plane>(Planes,65536);
    const auto nodes = bsp.lump<Node>(5,65536);
    require(bsp.lump<Model>(Models,1024).front().root == 0,"invalid PVS world headnode");
    std::vector<int> pending{0};
    std::vector<bool> seen(nodes.size());
    pvs.nodes.resize(nodes.size());
    while (!pending.empty()) {
        int i = pending.back();
        pending.pop_back();
        if (i < 0) {
            require(std::size_t(-(i+1))<pvs.clusters.size(),"invalid PVS leaf");
            continue;
        }
        require(std::size_t(i)<nodes.size() && !seen[i],"invalid or repeated PVS node");
        seen[i] = true;
        const Node& n = nodes[i];
        require(std::size_t(n.plane)<planes.size(),"invalid PVS plane");
        const auto& p = planes[n.plane];
        require(p.type>=0 && p.type<=5 && std::abs(p.distance)<=32768 &&
                std::abs(1-p.normal.lengthSq())<.002f,"invalid PVS splitter");
        pvs.nodes[i] = {p.normal,p.distance,p.type,{n.children[0],n.children[1]}};
        for (int child : n.children) pending.push_back(child);
    }
    return pvs;
}

// Submodels can have their own local coordinates. Never mix their brush
// records into worldspawn just because they occur in the same lump.
std::vector<int> brushOwners(Bsp& bsp, std::size_t count, const Origins& points, bool worldOnly) {
    auto models = bsp.lump<Model>(Models,1024);
    if (!worldOnly) {
        require(points.models.size()+1 == models.size() &&
                (points.models.empty() || points.models.rbegin()->first < int(models.size())),
                "incomplete submodel references");
    }
    if (models.size() == 1) return std::vector<int>(count,0);
    const auto nodes = bsp.lump<Node>(5,65536);
    const auto leaves = bsp.lump<Leaf>(10,65536,1);
    const auto indices = bsp.lump<std::uint16_t>(17,65536);
    std::vector<int> owners(count,-1);
    std::vector<bool> visited(nodes.size());
    for (int id = 0; id < int(models.size()); ++id) {
        if (id && (worldOnly || !points.models.at(id).mask)) continue;
        std::vector<int> pending{models[id].root};
        while (!pending.empty()) {
            int k = pending.back();
            pending.pop_back();
            if (k < 0) {
                auto index = std::size_t(-(k+1));
                require(index < leaves.size(), "invalid world leaf");
                const auto& leaf = leaves[index];
                require(std::size_t(leaf.first)+leaf.count <= indices.size(),"invalid leaf range");
                for (int i = leaf.first; i < leaf.first+leaf.count; ++i) {
                    require(indices[i] < count, "invalid leaf brush");
                    auto& owner = owners[indices[i]];
                    require(owner == -1 || owner == id,"brush shared by different models");
                    owner = id;
                }
            } else {
                require(std::size_t(k) < nodes.size() && !visited[k],"invalid world node");
                visited[k] = true;
                for (auto child : nodes[k].children) pending.push_back(child);
            }
        }
    }
    return owners;
}

void addSolids(Bsp& bsp, Collision& scene, Origins& points, const Input& options) {
    const auto planes = bsp.lump<Plane>(Planes,65536);
    const auto sides = bsp.lump<BrushSide>(Sides,655360);
    const auto textures = bsp.lump<TexInfo>(6,65536);
    const auto brushes = bsp.lump<Brush>(Brushes,32768);
    const auto owners = brushOwners(bsp,brushes.size(),points,options.worldOnly);
    std::vector<Halfspace> extra;
    for (std::size_t j = 0; j < brushes.size(); ++j) {
        if (owners[j]<0) continue;
        const auto instance = owners[j] ? points.models.at(owners[j]) : Instance{{},allQueries};
        auto b = brushes[j];
        unsigned mask = collisionMask(b.contents) & instance.mask;
        // Player clips must not change the regular BVH or sampling domain.
        if (!options.fullSpots) mask &= ~unsigned(Query::Sniper);
        if (!mask) continue;
        require(b.first >= 0 && b.count >= 6 && std::size_t(b.first)+b.count <= sides.size(),
                "invalid brush side range");
        extra.clear();
        bool skyTop = false;
        float lo[3]{}, hi[3]{};
        for (int i = 0; i < b.count; ++i) {
            auto side = sides[b.first+i];
            require(side.plane < planes.size(), "invalid brush plane");
            const auto& p = planes[side.plane];
            require(std::abs(p.distance) <= 32768 && std::abs(1-p.normal.lengthSq()) < .002f,
                    "invalid brush normal or distance");
            require(side.texture < int(textures.size()),"invalid brush texture");
            // SURF_SKY or SURF_SKY2D: collide, but never walk on the sky.
            bool sky = side.texture >= 0 && (textures[side.texture].flags & 6);
            if (i == 5) skyTop = sky;
            if (i >= 6) {
                extra.push_back({p.normal,p.distance+p.normal.dot(instance.translation),side.bevel != 0,sky});
                continue;
            }
            // Source stores the six axial bounds first, including bevels.
            int axis = i/2;
            require(p.normal.axis(axis) == (i%2 ? 1 : -1) && std::abs(p.distance) <= 16384,
                    "invalid axial brush bounds");
            if (i%2) hi[axis] = p.distance;
            else lo[axis] = -p.distance;
        }
        require(lo[0]<hi[0] && lo[1]<hi[1] && lo[2]<hi[2], "invalid brush volume");
        Bounds bounds{{lo[0],lo[1],lo[2]},{hi[0],hi[1],hi[2]}};
        bounds.lo = bounds.lo+instance.translation;
        bounds.hi = bounds.hi+instance.translation;
        // CONTENTS_LADDER can also be set on unrelated grated shapes.
        // Keep collision unchanged; only use matched vertical ladders.
        if (!options.worldOnly && !owners[j] && (b.contents & 0x20000000) && b.count == 6)
            points.rungs.push_back(bounds);
        // Upper walkways often have no NPC nodes. Use the centre of a
        // broad, drawn horizontal face as another candidate, not as proof
        // of support. Exclude bevels, SURF_SKY*, NODRAW and submodels.
        if (options.autoSeeds && owners[j] == 0 && b.count == 6 && (b.contents & 1) &&
            hi[0]-lo[0] >= 3*step && hi[1]-lo[1] >= 3*step) {
            const auto& top = sides[b.first+5];
            if (!top.bevel && top.texture >= 0 && !(textures[top.texture].flags & 0x86))
                points.hints.push_back({(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,hi[2]});
        }
        scene.addBrush(bounds,mask,extra,skyTop);
    }
}

// Resolve a starting point with the same hull used by grid samples.
// Invalid user seeds are errors; non-walkable leaf centres are just skipped.
std::optional<Seed> groundAt(Vec seed, const Collision& scene) {
    require(validPoint(seed),"invalid seed");
    seed.x = std::round(seed.x/step)*step;
    seed.y = std::round(seed.y/step)*step;
    constexpr Vec half = sampleHull;
    Vec from = seed+Vec{0,0,35.9f+half.z}, to = seed+Vec{0,0,half.z-deathDrop};
    auto ground = scene.trace(from,to,half);
    if (ground.solid) {
        // The initial lift may put the head inside a low ceiling.
        from.z = seed.z+half.z+epsilon;
        ground = scene.trace(from,to,half);
    }
    if (!ground.blocked() || ground.solid || ground.sky || ground.normal.z < minSlope) return {};
    float z = from.z+(to.z-from.z)*ground.fraction-half.z;
    return Seed{{seed.x,seed.y,z},ground.normal};
}

// Air areas are BSP partitions, not NAV areas. Add one wide, supported
// starting region per air area, even if it shares an area with a raised
// player spawn. Do not treat the separate 3D skybox as walkable terrain.
void discover(Bsp& bsp, const Origins& points, World& world) {
    auto nodes = bsp.lump<Node>(5,65536);
    auto leaves = bsp.lump<Leaf>(10,65536,1);
    auto planes = bsp.lump<Plane>(Planes,65536);
    int root = bsp.lump<Model>(Models,1024).front().root;
    auto areaAt = [&](Vec p) {
        int index = root;
        std::size_t limit = nodes.size();
        while (index >= 0) {
            require(std::size_t(index) < nodes.size() && limit--, "invalid BSP node chain");
            const Node& n = nodes[index];
            require(std::size_t(n.plane) < planes.size(),"invalid BSP node plane");
            auto plane = planes[n.plane];
            index = n.children[p.dot(plane.normal) < plane.distance];
        }
        require(std::size_t(-(index+1)) < leaves.size(),"invalid leaf index");
        return leaves[-(index+1)].area();
    };
    std::array<bool,512> sky{};
    for (auto p : points.cameras) sky[areaAt(p)] = true;
    std::map<int,std::vector<const Leaf*>> regions;
    for (const Leaf& leaf : leaves) {
        int id = leaf.area();
        if (!id || sky[id] || (leaf.contents & 1)) continue;
        if (leaf.hi[2]-leaf.lo[2] >= 55 && leaf.hi[0]-leaf.lo[0] >= step &&
            leaf.hi[1]-leaf.lo[1] >= step) regions[id].push_back(&leaf);
    }
    auto rank = [](const Leaf* l) {
        return float(l->hi[0]-l->lo[0])*float(l->hi[1]-l->lo[1]);
    };
    for (auto& [id,list] : regions) {
        std::stable_sort(list.begin(),list.end(),[&](auto a,auto b) { return rank(a) > rank(b); });
        for (const Leaf* l : list) {
            Vec center{(l->lo[0]+l->hi[0])*.5f,(l->lo[1]+l->hi[1])*.5f,float(l->lo[2])+1};
            if (!validPoint(center)) continue;
            auto ground = groundAt(center,world.collision);
            if (!ground || areaAt(ground->pos+Vec{0,0,20}) != id) continue;
            world.floorHints.push_back(*ground);
            break;
        }
    }
    // A ground NPC node or face centre is only a hint. A snap may
    // cross a wall, so only retain positions supported near their own Z.
    // Do not use info_node_air or the 3D skybox.
    for (Vec p : points.hints) {
        if (!validPoint(p)) continue;
        int id = areaAt(p+Vec{0,0,8});
        if (!id || sky[id]) continue;
        auto ground = groundAt(p,world.collision);
        if (!ground || std::abs(ground->pos.z-p.z) > 36) continue;
        if (areaAt(ground->pos+Vec{0,0,20}) != id) continue;
        world.floorHints.push_back(*ground);
    }
}
} // namespace

World readWorld(const std::filesystem::path& path, const Input& options) {
    Bsp bsp(path,options.worldOnly);
    auto points = origins(bsp.lump<char>(Entities,16*1024*1024),options);
    auto seeds = options.seeds;
    if (seeds.empty() && points.spawn) seeds.push_back(*points.spawn);
    World world{};
    world.bspSize = bsp.size;
    world.walkStairs = options.walkStairs;
    if (!options.meshOnly) world.pvs = readPvs(bsp);
    readTerrain(bsp,world.collision);
    addSolids(bsp,world.collision,points,options);
    if (!bsp.props.empty()) {
        addProps(world.collision,bsp.props,options);
    }
    world.collision.build();
    if (!points.ladders.empty()) {
        findClimbs(world,points.ladders,points.rungs);
        if (options.autoSeeds)
            for (const auto& climb : world.climbs) points.hints.push_back(climb.approach);
    }
    for (auto seed : seeds) {
        auto ground = groundAt(seed,world.collision);
        require(ground.has_value(),"no walkable ground below snapped seed");
        world.seeds.push_back(*ground);
    }
    if (options.seeds.size() > 1)
        std::stable_sort(world.seeds.begin(),world.seeds.end(),[](const Seed& a,const Seed& b) { return a.pos.z < b.pos.z; });
    if (options.autoSeeds) discover(bsp,points,world);
    require(!world.seeds.empty() || !world.floorHints.empty(),"no seeds; supply --seed X Y Z or --auto-seeds");
    return world;
}
}
