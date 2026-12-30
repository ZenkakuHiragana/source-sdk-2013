#include "sampling.h"
#include "parallel.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace vnav {
namespace {
int down(float x) { return int(std::floor(x / step)); }
int up(float x) { return int(std::ceil(x / step)); }

// Three nearly level corners and a fourth far above or below them form
// a false diagonal shortcut around a ledge (nav_generate.cpp: IsHeightDifferenceValid).
bool twisted(std::array<float,4> z) {
    if (z[0]==z[1] && z[0]==z[2] && z[0]==z[3]) return false;
    std::sort(z.begin(),z.end());
    return z[3]-z[0] > stepHeight &&
           (z[2]-z[0] <= stepHeight/2 || z[3]-z[1] <= stepHeight/2);
}

// Neighbours name a slot in the next column, never a global storey.
// A bridge can have two slots over the road, one over solid ground.
using Slot = std::uint16_t;
constexpr Slot none = std::numeric_limits<Slot>::max();
struct Node {
    Surface floor;
    std::array<Slot,4> next{none,none,none,none};
    bool visited = false;
};
// Extents are checked once when the grid is allocated. These are
// unsigned offsets within the padded grid, not world coordinates.
struct Address {
    std::uint16_t x, y;
    Slot slot;
    Address(int x_,int y_,Slot slot_) : x(std::uint16_t(x_)), y(std::uint16_t(y_)), slot(slot_) {}
};
using Column = std::span<Node>;

struct Strip {
    std::vector<Node> nodes;
    std::vector<unsigned> offsets;
    Column column(int y) {
        return std::span(nodes).subspan(offsets[y],offsets[y+1]-offsets[y]);
    }
};

// The hull must be able to rise at the low end and cross the gap.
// A second surface over the low end constrains the entire climb/drop.
void link(const Collision& scene, const Collision::Tile& tile, Vec probe, Point p, Point q,
          Column left, Column right, int side, Column before, Column after) {
    if (right.empty()) return;
    if (tile.uniform && left.size()==right.size() &&
        std::equal(left.begin(),left.end(),right.begin(),[](const Node& a,const Node& b) {
            return a.floor.z == b.floor.z;
        })) {
        for (Slot i=0; i<left.size(); ++i) {
            left[i].next[side] = i;
            right[i].next[side^2] = i;
        }
        return;
    }
    for (Slot i = 0; i < left.size(); ++i) {
        auto& a = left[i];
        for (Slot j = 0; j < right.size(); ++j) {
            auto& b = right[j];
            const bool rising = b.floor.z > a.floor.z;
            const Surface& low = rising ? a.floor : b.floor;
            const Surface& high = rising ? b.floor : a.floor;
            float dz = high.z-low.z;
            if (dz >= deathDrop || high.z > low.ceiling) continue;
            Point from = b.floor.z < a.floor.z ? q : p, to = b.floor.z < a.floor.z ? p : q;
            auto across = [&](float z) {
                return scene.clearEdge(tile,atHeight(from,z+probe.z),atHeight(to,z+probe.z),probe);
            };
            if (!across(high.z)) {
                float lift = std::min({high.z+stepHeight,low.ceiling,high.ceiling});
                if (lift <= high.z || !across(lift)) continue;
            }
            bool up = dz <= maxClimb;
            if (up && dz >= 50 && high.terrain) {
                up = scene.trace(atHeight(from,low.z+probe.z),
                                 atHeight(to,low.z+probe.z),probe).blocked();
            }
            // Descending slots. Prefer stepping under an overhang to
            // climbing it, except for a shallow recess with no room to
            // stand and no further supported step inside the passage.
            auto choose = [&](Node& n, int dir, Column dest, Slot k, Column beyond) {
                Slot& old = n.next[dir];
                if (old!=none) {
                    if (dest[old].floor.z <= n.floor.z) return;
                    const auto& floor = dest[k].floor;
                    if (floor.ceiling-floor.z+2*probe.z < humanHeight &&
                        std::none_of(beyond.begin(),beyond.end(),[&](const Node& next) {
                            return std::abs(next.floor.z-floor.z)<=stepHeight;
                        })) return;
                }
                old = k;
            };
            if (!rising || up) choose(a,side,right,j,after);
            if (rising || up) choose(b,side^2,left,i,before);
        }
    }
}

struct Walk {
    const Collision& scene;
    Vec probe;
    Grid grid;
    // North is first in the SDK's DFS. Store north/south runs together
    // rather than striding across the entire map for every step.
    std::vector<Strip> strips;
    std::vector<Address> cells;

    Node& node(Address a) {
        auto& strip = strips[a.x];
        return strip.nodes[strip.offsets[a.y]+a.slot];
    }
    Point position(int x,int y) const {
        return {step*(grid.x0+x),step*(grid.y0+y)};
    }

    void build(unsigned threads, Bounds b) {
        const int w=grid.stride, h=grid.rows;
        if (w<3 || h<3 || w>=none || h>=none || std::int64_t(w)*h>std::numeric_limits<int>::max())
            throw std::runtime_error("invalid sampling extent");
        strips.resize(w);
        if (w*h < 16384) threads = 1;
        // One work unit owns a band of strips. Share the XY projection
        // of the collision tree across all columns and edges in a tile.
        constexpr int width = 8;
        const int cols = (w-2+width-1)/width, rows = (h-2+width-1)/width;
        std::vector<Collision::Tile> tiles(cols*rows);
        strips.front().offsets.resize(h+1);
        strips.back().offsets.resize(h+1);
        parallelFor(cols,threads,[&](std::size_t col) {
            int x0 = 1+int(col)*width, x1 = std::min(x0+width,w-1);
            for (int x=x0; x<x1; ++x) {
                strips[x].offsets.resize(h+1);
                strips[x].nodes.reserve(h);
            }
            std::vector<Collision::FloorEvent> events;
            std::vector<Surface> floors;
            for (int i=0; i<rows; ++i) {
                int y0 = 1+i*width, y1 = std::min(y0+width,h-1);
                auto& tile = tiles[col*rows+i];
                tile = scene.tile({atHeight(position(x0,y0),b.lo.z-1)-probe,
                                   atHeight(position(x1,y1),b.hi.z+humanHeight)+probe});
                for (int x=x0; x<x1; ++x) {
                    Strip& strip = strips[x];
                    for (int y=y0; y<y1; ++y) {
                        Point p = position(x,y);
                        if (!tile.uniform || (x==x0 && y==y0)) {
                            scene.column(tile,p.x,p.y,probe,events,floors);
                            if (floors.size() >= none) throw std::runtime_error("too many stacked floors");
                        }
                        // Terrain above the reachable band may still bury
                        // only part of an otherwise uniform stack of floors.
                        for (const auto& f : floors)
                            if (f.z >= b.lo.z && f.z <= b.hi.z &&
                                !scene.buried(atHeight(p,f.z),probe,stepHeight))
                                strip.nodes.push_back({f});
                        strip.offsets[y+1] = unsigned(strip.nodes.size());
                    }
                }
            }
            for (int x=x0; x<x1; ++x)
                strips[x].offsets[h] = unsigned(strips[x].nodes.size());
        });
        // A job owns the east, north and south slots of its strip and
        // the west slots of the following strip. No two jobs write the
        // same scalar. All column addresses and floors are now immutable.
        parallelFor(w-2,threads,[&](std::size_t index) {
            int x = int(index)+1;
            for (int y=1; y<h-1; ++y) {
                auto here = strips[x].column(y);
                if (here.empty()) continue;
                Point p = position(x,y);
                const auto& tile = tiles[((x-1)/width)*rows+(y-1)/width];
                link(scene,tile,probe,p,{p.x+step,p.y},here,strips[x+1].column(y),East,
                     strips[x-1].column(y),x+2<w ? strips[x+2].column(y) : Column{});
                link(scene,tile,probe,p,{p.x,p.y+step},here,strips[x].column(y+1),South,
                     strips[x].column(y-1),y+2<h ? strips[x].column(y+2) : Column{});
            }
        });
    }

    // A projection alone cannot close a cell: east-then-south and
    // south-then-east must arrive at the same SE node with reverse links.
    bool square(Address a) {
        auto& nw = node(a);
        auto e = nw.next[East], s = nw.next[South];
        if (e==none || s==none) return false;
        auto& ne = node({a.x+1,a.y,e});
        auto& sw = node({a.x,a.y+1,s});
        auto d = ne.next[South];
        if (ne.next[West]!=a.slot || sw.next[North]!=a.slot || d==none || d!=sw.next[East])
            return false;
        auto& se = node({a.x+1,a.y+1,d});
        return se.next[North]==e && se.next[West]==s &&
               !twisted({nw.floor.z,ne.floor.z,se.floor.z,sw.floor.z});
    }

    void visit(Vec seed, bool required, const SheetConsumer& consume) {
        int x = int(seed.x/step)-grid.x0, y = int(seed.y/step)-grid.y0;
        auto col = strips[x].column(y);
        Slot k = 0;
        while (k<col.size() && std::abs(col[k].floor.z-seed.z)>stepHeight) ++k;
        if (k==col.size()) {
            if (required) throw std::runtime_error("no walkable sample at spawn");
            return;
        }
        if (col[k].visited) return;
        const float z = col[k].floor.z;
        bool level = probe.z==sampleHull.z;
        std::vector<Address> stack{{x,y,k}};
        constexpr int dx[] = {0,1,0,-1}, dy[] = {-1,0,1,0};
        while (!stack.empty()) {
            auto at = stack.back();
            stack.pop_back();
            Node& n = node(at);
            if (n.visited) continue;
            n.visited = true;
            if (level && (n.floor.z!=z || n.floor.normal.z!=1 || n.floor.terrain ||
                          n.floor.ceiling-z+2*probe.z < humanHeight)) level = false;
            if (square(at)) cells.push_back(at);
            for (int d=West; d>=North; --d) {
                if (n.next[d]==none) continue;
                Address dest{at.x+dx[d],at.y+dy[d],n.next[d]};
                if (!node(dest).visited) stack.push_back(dest);
            }
        }
        if (required && cells.empty())
            throw std::runtime_error("no walkable cells at spawn");
        project(consume,level,z);
    }

    void project(const SheetConsumer& consume, bool level, float z) {
        std::reverse(cells.begin(),cells.end()); // CNavNode prepends
        // Finish each independently reached region before the next seed:
        // a disjoint overhead deck must not split a rectangle on the road.
        while (!cells.empty()) {
            int x0=grid.stride,y0=grid.rows,x1=0,y1=0;
            for (auto a : cells) {
                x0 = std::min(x0,int(a.x)); x1 = std::max(x1,int(a.x));
                y0 = std::min(y0,int(a.y)); y1 = std::max(y1,int(a.y));
            }
            Grid sheet{grid.x0+x0-1,grid.y0+y0-1,x1-x0+4,y1-y0+4,{},{}};
            sheet.open.resize(sheet.stride*sheet.rows);
            std::vector<int> order;
            order.reserve(cells.size());
            auto index = [&](Address a) { return (a.y-y0+1)*sheet.stride+(a.x-x0+1); };
            if (level) {
                // A single height has no overlapping corners, no jumps
                // and no planarity errors. Reuse the flat-room path.
                sheet.flatZ = z;
                for (auto a : cells) {
                    int p = index(a);
                    sheet.open[p] = 1;
                    order.push_back(p);
                }
                cells.clear();
                consume(sheet,std::move(order));
                return;
            }
            sheet.nodes.resize(sheet.open.size());
            // Defer a square only when one of its corners already holds
            // another floor. Each pass consumes at least its first cell.
            std::erase_if(cells,[&](Address a) {
                Node& nw = node(a);
                Node& ne = node({a.x+1,a.y,nw.next[East]});
                Node& sw = node({a.x,a.y+1,nw.next[South]});
                Node& se = node({a.x+1,a.y+1,ne.next[South]});
                const Surface* samples[] = {&nw.floor,&ne.floor,&sw.floor,&se.floor};
                int nwIndex = index(a);
                int corners[] = {nwIndex,nwIndex+1,nwIndex+sheet.stride,nwIndex+sheet.stride+1};
                for (int i=0;i<4;++i) {
                    auto current = sheet.nodes[corners[i]];
                    if (current && current != samples[i]) return false;
                }
                Byte kind = 1;
                for (int i=0;i<4;++i) {
                    auto f = samples[i];
                    sheet.nodes[corners[i]] = f;
                    if (f->ceiling-f->z+2*probe.z < humanHeight) kind = 2;
                }
                sheet.open[nwIndex] = kind;
                order.push_back(nwIndex);
                return true;
            });
            consume(sheet,std::move(order));
        }
    }
};

Grid extent(Bounds b) {
    int x = down(b.lo.x)-1, y = down(b.lo.y)-1;
    return {x,y,up(b.hi.x)-x+2,up(b.hi.y)-y+2,{},{}};
}
} // namespace

void sampleWorld(const World& world, unsigned threads, const SheetConsumer& consume) {
    auto b = world.collision.samplingBounds(world.seeds,world.floorHints,maxClimb,deathDrop);
    Walk walk{world.collision,sampleHull,extent(b),{},{}};
    walk.build(threads,b);
    for (const auto& seed : world.seeds) walk.visit(seed.pos,true,consume);
    for (const auto& hint : world.floorHints) walk.visit(hint.pos,false,consume);
}

void sampleLanding(const Collision& scene, Vec exit, const SheetConsumer& consume) {
    exit.x = std::round(exit.x/step)*step;
    exit.y = std::round(exit.y/step)*step;
    constexpr Vec radius{8*step,8*step,0};
    Walk walk{scene,{hullRadius,hullRadius,18},extent({exit-radius,exit+radius}),{},{}};
    walk.build(1,{{0,0,exit.z-stepHeight},{0,0,exit.z+stepHeight}});
    walk.visit(exit,false,consume);
}
}
