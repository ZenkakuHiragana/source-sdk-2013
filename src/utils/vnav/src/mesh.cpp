#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <compare>
#include <bit>
#include <cstdint>
#include <queue>
#include <stdexcept>


namespace vnav {
constexpr int maxCells = 50; // nav_area_max_size
constexpr float maxSize = maxCells * step;
constexpr float maxDeviation = 5;

// nav_area.cpp: ComputeNormal and IsCoplanar use opposite corners to
// distinguish twisted quads from genuinely sloped planes.
Shape Grid::shape(Rect r) const {
    Shape a{};
    auto c = r.corners();
    for (int i = 0; i < 4; ++i) {
        auto& n = *nodes[vertex(c[i])];
        a.z[i] = n.z;
        a.displaced |= n.terrain;
    }
    auto [nw,ne,se,sw] = a.z;
    a.nw = Vec{(nw-ne)/r.width(),(nw-sw)/r.height(),1}.unit();
    a.se = Vec{(sw-se)/r.width(),(ne-se)/r.height(),1}.unit();
    return a;
}

// SDK rectangle order is 50x50,49x50,49x49,...,1x1. Width+height
// uniquely identifies a trial. Grow in reverse order, examining only new
// vertices; the first off-plane vertex rules out every larger rectangle.
// Planarity is measured against the same NW normal in all those trials.
int Grid::planarLimit(int p, int w, int h) const {
    if (nodes.empty() || h == 1) return w+h;
    const auto& start = *nodes[p];
    auto fits = [&](int x,int y) {
        Vec d{step*x,step*y,nodes[p+y*stride+x]->z-start.z};
        return std::abs(start.normal.dot(d)) <= maxDeviation;
    };
    // 1x1 is always allowed, even if its corners fail the plane test.
    if (!fits(1,0) || !fits(0,1) || !fits(1,1)) return 2;
    for (int k = 2; k <= h; ++k) {
        for (int x = 0; x < k; ++x)
            if (!fits(x,k)) return 2*k-2;
        if (k > w) break;
        for (int y = 0; y <= k; ++y)
            if (!fits(k,y)) return 2*k-1;
    }
    return w+h;
}

namespace {
int down(float x) { return int(std::floor(x / step)); }
int up(float x) { return int(std::ceil(x / step)); }

} // namespace

std::vector<Patch> cover(Grid& g, std::vector<int> cells) {
    std::vector<Patch> patches;
    static_assert(2*maxCells < 256);
    // Largest same-kind square at each NW corner, from the three
    // neighbouring squares already visited in the reverse scan. A d by
    // d+1 trial additionally needs a d by d square one row below it.
    std::vector<Byte> limit(g.open.size());
    const int s = g.stride;
    for (int p = int(g.open.size())-s-2; p >= 0; --p) {
        Byte kind = g.open[p];
        if (!kind) continue;
        auto size = [&](int q) { return kind==g.open[q] ? limit[q]/2 : 0; };
        int below = size(p+s);
        int d = 1+std::min({below,size(p+1),size(p+s+1),maxCells-1});
        limit[p] = Byte(2*d+(below>=d));
    }
    // Rank is width+height. Activate each anchor when its best
    // possible trial arrives. The bitset iterates in the original DFS
    // order even if an anchor has been rescheduled many times.
    std::array<std::vector<int>,2*maxCells+1> ready;
    for (int i=0; i<int(cells.size()); ++i) {
        int rank = std::min<int>(limit[cells[i]],2*maxCells);
        if (rank >= 2) ready[rank].push_back(i);
    }
    std::vector<std::uint64_t> active((cells.size()+63)/64);
    for (int rank=2*maxCells; rank>=2; --rank) {
        int w=rank/2, h=rank-w;
        for (int i : ready[rank]) active[i/64] |= std::uint64_t{1} << (i%64);
        std::vector<int>().swap(ready[rank]); // bounded by pending trials, not their history
        for (int word=0; word<int(active.size()); ++word) {
            auto remaining = active[word];
            while (remaining) {
                int i = word*64+std::countr_zero(remaining);
                remaining &= remaining-1;
                int p = cells[i];
                auto defer = [&](int next) {
                    active[word] &= ~(std::uint64_t{1} << (i%64));
                    if (next>=2) ready[next].push_back(i);
                };
                if (!g.open[p]) { defer(0); continue; }
                if (!g.open[p+(h-1)*s+w-1]) continue;
                // DP certified the original kind. Covering only clears
                // cells; a zero is the only possible change.
                const Byte kind = g.open[p];
                auto row = g.open.begin() + p;
                int y = 0;
                for (; y < h; ++y) {
                    auto start = row + y * g.stride;
                    auto bad = std::find(start,start+w,Byte{0});
                    if (bad != start+w) {
                        // Avoid cell (dx,y) by selecting width<=dx OR height<=y.
                        defer(std::max(2*int(bad-start)+1,2*y));
                        break;
                    }
                }
                if (y != h) continue;
                int planar = g.planarLimit(p,w,h);
                if (planar < rank) { defer(planar); continue; }
                defer(0);
                for (y = 0; y < h; ++y) std::fill_n(row + y * g.stride, w, Byte{0});
                auto [x0, y0] = g.position(p);
                patches.push_back({Id(patches.size() + 1), {x0, y0, x0 + w * step, y0 + h * step}, kind==2});
            }
        }
    }
    return patches;
}

namespace {
struct Edge {
    float line, lo, hi;
    auto operator<=>(const Edge&) const = default;
};
Edge edge(Rect r, int side) {
    if (side == North || side == South)
        return {side == North ? r.top : r.bottom, r.left, r.right};
    return {side == West ? r.left : r.right, r.top, r.bottom};
}

// An exact common edge is necessary for a merge. Keep only prospective
// partners in SDK order. When a rectangle changes, only its four edges
// can introduce new matches; no restart scan of all earlier areas is needed.
bool coplanar(const Grid& grid, Rect a, Rect b) {
    if (grid.nodes.empty()) return true;
    Shape u = grid.shape(a), v = grid.shape(b);
    if (!u.displaced && u.nw.dot(u.se) <= .99f) return false;
    if (!v.displaced && v.nw.dot(v.se) <= .99f) return false;
    return u.nw.dot(v.nw) > (u.displaced ? .7f : .99f);
}

void merge(const Grid& grid, std::vector<Patch>& patches) {
    // Rectangles in one sheet never overlap, so at most one patch can
    // start at a given NW corner, and at most one can end at a given SE.
    // An exact neighbour must share one of the other two corners.
    constexpr int absent = -1;
    struct Ends { int nw = absent, se = absent; };
    std::vector<Ends> owners(grid.open.size());
    auto neighbour = [&](int i, int side) {
        Rect r = patches[i].r;
        bool ne = side==North || side==East;
        int corner = grid.vertex(ne ? Point{r.right,r.top} : Point{r.left,r.bottom});
        int j = (side==North || side==West) ? owners[corner].se : owners[corner].nw;
        if (j == absent || edge(patches[j].r,side^2) != edge(r,side)) return absent;
        return j;
    };
    std::priority_queue<int,std::vector<int>,std::greater<int>> pending;
    std::vector<Byte> queued(patches.size());
    auto schedule = [&](int i) {
        if (!queued[i]) {
            pending.push(i);
            queued[i] = 1;
        }
    };
    auto setOwner = [&](Rect r, int value) {
        owners[grid.vertex({r.left,r.top})].nw = value;
        owners[grid.vertex({r.right,r.bottom})].se = value;
    };
    auto insert = [&](int i) {
        setOwner(patches[i].r,i);
        for (int side=North; side<=West; ++side) {
            int j = neighbour(i,side);
            if (j != absent) {
                schedule(i);
                schedule(j);
            }
        }
    };
    for (int i=0; i<int(patches.size()); ++i) insert(i);
    while (!pending.empty()) {
        int i = pending.top();
        pending.pop();
        queued[i] = 0;
        if (!patches[i].id) continue;
        const Rect a = patches[i].r;
        for (int side : {North, South, West, East}) {
            int j = neighbour(i,side);
            if (j==absent) continue;
            if (patches[i].jump || patches[j].jump || patches[i].crouch != patches[j].crouch) continue;
            const Rect b = patches[j].r;
            Rect combined{std::min(a.left, b.left), std::min(a.top, b.top),
                          std::max(a.right, b.right), std::max(a.bottom, b.bottom)};
            if (combined.height() > maxSize || combined.width() > maxSize) continue;
            if (!coplanar(grid,a,b)) continue;
            setOwner(a,absent);
            setOwner(b,absent);
            patches[i].r = combined;
            patches[j].id = 0;
            insert(i);
            break;
        }
    }
    std::erase_if(patches, [](Patch p) { return !p.id; });
}
// SquareUpAreas appends the two children and removes the current parent
// after the scan cursor advances. The next entry slides behind the cursor.
// Reproducing this detail matters for stable area geometry as well as IDs.
struct Piece { Id id; Rect bounds; std::size_t parent; float centerZ; };
bool elongated(Rect r) {
    return std::max(r.width(),r.height()) > 3.01f * std::min(r.width(),r.height());
}

void split(const Grid& g, std::vector<Piece>& parts, Piece parent, Id& next) {
    Rect a = parent.bounds, b = a;
    if (!elongated(a)) { parts.push_back(parent); return; }
    if (a.width() > a.height())
        a.right = b.left = std::round(a.center().x/step)*step;
    else
        a.bottom = b.top = std::round(a.center().y/step)*step;
    // FinishSplitEdit computes the centre before snapping the corners to
    // nodes. Descendant splits then interpolate the already snapped corners.
    float za = parent.centerZ, zb = parent.centerZ;
    if (!g.nodes.empty()) {
        auto [nw,ne,se,sw] = g.shape(parent.bounds).z;
        float t = a.width() < b.right-a.left ? a.width()/parent.bounds.width()
                                             : a.height()/parent.bounds.height();
        bool splitX = a.width() != parent.bounds.width();
        za = (nw+std::lerp(splitX ? sw : ne,se,t))/2;
        zb = (std::lerp(nw,splitX ? ne : sw,t)+se)/2;
    }
    Piece alpha{next++,a,parent.parent,za}, beta{next++,b,parent.parent,zb};
    split(g,parts,alpha,next);
    split(g,parts,beta,next);
}

bool overlaps(Edge a, Edge b) { return a.lo < b.hi && b.lo < a.hi; }

Point along(Edge edge, float t, int side) {
    return (side == North || side == South) ? Point{t,edge.line} : Point{edge.line,t};
}

// findFirstAreaInDirection/testJumpDown: a wall between the lip and
// the target, or a floor above the proposed landing, blocks the drop.
bool clearDrop(const Collision& scene, Vec p, Vec q) {
    if (p.z-q.z <= 64 || p.z-q.z >= deathDrop) return false;
    // A preliminary horizontal trace at a fixed height is not
    // conservative: a low ceiling may allow a smaller lift, and a
    // railing may require a higher one. Test the actual three legs.
    Vec start = p+Vec{0,0,sampleHull.z};
    Vec dir{q.x-p.x,q.y-p.y,0};
    // Lift over the lip. Limit the takeoff to a crouch jump, not to
    // the sampler's much larger 200-unit ledge discovery distance.
    Vec up{0,0,64};
    auto vertical = scene.trace(start,start+up,sampleHull);
    float room = up.z*vertical.fraction-.5f;
    for (float rise : {.5f,stepHeight-.5f,room}) {
        if (rise<=0 || rise>room) continue;
        Vec from = start+Vec{0,0,rise};
        Vec across = from+dir;
        if (scene.trace(from,across,sampleHull).blocked()) continue;
        Vec end = q+Vec{0,0,sampleHull.z+2};
        auto hit = scene.trace(across,end,sampleHull);
        return !hit.solid && (across.z-end.z)*(1-hit.fraction)<=stepHeight;
    }
    return false;
}

// As in findJumpDownArea: test a drop, not an ordinary step, starting from
// each edge node except its terminal vertex. The check precedes subdivision.
bool canDrop(const Grid& g, const World& world, Edge a, Edge b, int side) {
    for (float v = std::max(a.lo,b.lo); v < std::min(a.hi,b.hi); v += step) {
        auto p = along(a,v,side), q = along(b,v,side);
        float z1 = g.nodes[g.vertex(p)]->z, z2 = g.nodes[g.vertex(q)]->z;
        if (clearDrop(world.collision,atHeight(p,z1),atHeight(q,z2))) return true;
    }
    return false;
}

// JumpConnector checks height at the portal, not area centres. The
// restriction is directional: a jump down onto stairs is still valid.
bool allowJump(const World& world, const Area& a, const Area& b, int side) {
    if (!a.has(Area::stairs)) return true;
    Edge lip = edge(a.bounds,side), far = edge(b.bounds,side^2);
    float v = (std::max(lip.lo,far.lo)+std::min(lip.hi,far.hi))/2;
    Point p = along(lip,v,side), q = along(far,v,side);
    float start = a.height(p), end = b.height(q);
    return end<=start+stepHeight ||
           (world.walkStairs && b.has(Area::stairs) &&
            walkUpSteps(world.collision,atHeight(p,start),atHeight(q,end)));
}

void connect(Mesh& mesh, const Grid& g, const World& world, const std::vector<Piece>& pieces,
             const std::vector<Patch>& parents, const std::vector<Rect>& jumps) {
    // A square belongs to at most one area. Store its positive
    // 1-based index, or the negative 1-based index for a jump patch.
    std::vector<int> owner(g.open.size());
    auto mark = [&](Rect r, int index) {
        int w = int(r.width()/step);
        int begin = g.vertex({r.left,r.top}), end = g.vertex({r.left,r.bottom});
        for (int p=begin; p<end; p+=g.stride)
            std::fill_n(owner.begin()+p,w,index);
    };
    for (int i=0; i<int(mesh.size()); ++i) mark(mesh[i].bounds,i+1);
    for (int i=0; i<int(jumps.size()); ++i) mark(jumps[i],-i-1);
    const int offsets[] = {-g.stride,1,g.stride,-1};
    std::vector<int> obstacles;
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < mesh.size(); ++i) {
        Area& area = mesh[i];
        for (int side = North; side <= West; ++side) {
            const Edge a = edge(area.bounds,side);
            auto& links = area.adjacent[side];
            std::vector<std::size_t> across;
            candidates.clear();
            obstacles.clear();
            const float delta = (side==East || side==South) ? step : -step;
            const int limit = g.nodes.empty() ? 0 : 4;
            for (float v=a.lo; v<a.hi; v+=step) {
                int start = g.vertex(along(a,v,side));
                if (side==West || side==North) start += offsets[side];
                for (int n=0; n<=limit; ++n) {
                    int p = start+offsets[side]*n;
                    if (p<0 || p>=int(owner.size())) break;
                    if ((side==East || side==West) && p/g.stride!=start/g.stride) break;
                    int target = owner[p];
                    if (target<0 && !n) obstacles.push_back(-target-1);
                    if (target>0 && edge(mesh[target-1].bounds,side^2).line == a.line+delta*n)
                        candidates.push_back(target-1);
                }
            }
            std::sort(candidates.begin(),candidates.end());
            candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());
            for (auto j : candidates) {
                const Edge b = edge(mesh[j].bounds,side^2);
                if (!overlaps(a,b)) continue;
                float gap = (side == East || side == South) ? b.line-a.line : a.line-b.line;
                if (gap == 0) { links.push_back(j); continue; }
                if (g.nodes.empty() || gap < 0 || gap > 4*step) continue;
                bool jump = false;
                for (auto k : obstacles) {
                    auto r = jumps[k];
                    Edge e = edge(r,side^2);
                    if (e.line == a.line && edge(r,side).line == b.line && overlaps(e,b)) {
                        jump = true;
                        break;
                    }
                }
                if (jump) {
                    if (allowJump(world,area,mesh[j],side)) across.push_back(j);
                    continue;
                }
                Edge source = edge(parents[pieces[i].parent].r,side);
                Edge dest = edge(parents[pieces[j].parent].r,side^2);
                if (source.line == a.line && dest.line == b.line &&
                    canDrop(g,world,source,dest,side)) links.push_back(j);
            }
            // Jump links are added only after the normal connections.
            links.insert(links.end(),across.begin(),across.end());
        }
    }
    // FixConnections: A -> B -> C already covers A -> C on a single side.
    for (auto& a : mesh) {
        for (int side = North; side <= West; ++side) {
            auto& links = a.adjacent[side];
            if (links.size() < 2) continue;
            const auto before = links;
            std::erase_if(links,[&](std::size_t dest) {
                for (auto j : before) {
                    auto& next = mesh[j].adjacent[side];
                    if (std::find(next.begin(),next.end(),dest) != next.end()) return true;
                }
                return false;
            });
        }
    }
}

// A seed on a balcony can also reach the floor sampled by an earlier
// seed. Keep only previously uncovered cells. Testing just the seed or
// comparing area rectangles after covering misses partial overlaps.
void excludeCovered(Grid& g, const Mesh& previous) {
    for (const auto& a : previous) {
        int x0 = std::max(g.x0,up(a.bounds.left)), y0 = std::max(g.y0,up(a.bounds.top));
        int x1 = std::min(g.x0+g.stride-1,down(a.bounds.right));
        int y1 = std::min(g.y0+g.rows-1,down(a.bounds.bottom));
        if (x0 >= x1 || y0 >= y1) continue;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                int p = g.index(x,y);
                if (!g.open[p]) continue;
                Point center{(x+.5f)*step,(y+.5f)*step};
                float z = (g.nodes[p]->z+g.nodes[p+1]->z+
                           g.nodes[p+g.stride]->z+g.nodes[p+g.stride+1]->z)*.25f;
                if (std::abs(a.height(center)-z) < crouchHeight) g.open[p] = 0;
            }
        }
    }
}

// Sample the actual landing column, not the projection of an entire
// rectangle: ramps can pass below walkways in the same sheet of XY.
class Landings {
    static constexpr int bin = 8;
    static constexpr int radius = 16384/(bin*25)+2;
    static constexpr int width = 2*radius+1;
    std::vector<std::vector<std::size_t>> areas;
    static int key(float v) {
        return std::clamp(int(std::floor(v/(step*bin)))+radius,0,width-1);
    }
public:
    explicit Landings(const Mesh& mesh) : areas(width*width) {
        for (std::size_t i=0; i<mesh.size(); ++i) {
            Rect r = mesh[i].bounds;
            for (int y=key(r.top); y<=key(r.bottom); ++y)
                for (int x=key(r.left); x<=key(r.right); ++x)
                    areas[y*width+x].push_back(i);
        }
    }
    std::size_t below(const Mesh& mesh, Point p, float z) const {
        float best = z-deathDrop;
        std::size_t match = mesh.size();
        int x=key(p.x), y=key(p.y);

        for (auto i : areas[y*width+x]) {
            const Area& a = mesh[i];
            if (!a.bounds.contains(p)) continue;
            float h = a.height(p);
            if (h>best && h<=z+humanHeight/2) { best=h; match=i; }
        }
        return match;
    }
    // A shared XY is not enough. The endpoint must be on the
    // measured side of this transition, at the height of its edge.
    std::size_t touching(const Mesh& mesh, Edge lip, int side, float v, float z) const {
        Point contact = along(lip,v,side);
        lip.line += (side==East || side==South) ? -step/2 : step/2;
        Point inside = along(lip,v,side);
        for (auto i : areas[key(inside.y)*width+key(inside.x)]) {
            const Area& a = mesh[i];
            if (a.bounds.contains(inside) && a.bounds.contains(contact) &&
                std::abs(a.height(contact)-z)<=stepHeight) return i;
        }
        return mesh.size();
    }
};

// A steep one-cell strip is removed during rectangularization. Both
// ends can survive on different sheets; retain the four actual contacts
// rather than inferring a climb from a pair of nearby rectangles.
struct Jump { Rect bounds; std::array<float,4> z; };
void bridge(const World& world, Mesh& mesh, const Landings& index, const Jump& jump) {
    auto link = [&](int side, float startZ, float endZ) {
        Edge a = edge(jump.bounds,side^2), b = edge(jump.bounds,side);
        if (std::abs(a.line-b.line)!=step) return;
        float v = (a.lo+a.hi)/2;
        auto i = index.touching(mesh,a,side,v,startZ);
        auto j = index.touching(mesh,b,side^2,v,endZ);
        if (i==mesh.size() || j==mesh.size() || i==j) return;
        auto add = [](auto& links,std::size_t dest) {
            if (std::find(links.begin(),links.end(),dest)==links.end()) links.push_back(dest);
        };
        if (allowJump(world,mesh[i],mesh[j],side)) add(mesh[i].adjacent[side],j);
        if (allowJump(world,mesh[j],mesh[i],side^2)) add(mesh[j].adjacent[side^2],i);
    };
    auto [nw,ne,se,sw] = jump.z;
    link(East,(nw+sw)/2,(ne+se)/2);
    link(South,(nw+ne)/2,(sw+se)/2);
}

// An overhead deck may split any walk, including a ramp, across
// projections. Stitch after all sheets exist. Do not jump past an
// intervening walkable surface or through the roof over a lower floor.
void stitch(Mesh& mesh, const World& world, std::span<const Jump> jumps) {
    const auto& scene = world.collision;
    Landings index(mesh);
    for (const auto& jump : jumps) bridge(world,mesh,index,jump);
    for (auto& a : mesh) {
        for (int side=North; side<=West; ++side) {
            Edge lip = edge(a.bounds,side);
            auto& links = a.adjacent[side];
            float delta = side==East || side==South ? step : -step;
            for (float v=lip.lo; v<lip.hi; v+=step) {
                Point p = along(lip,v,side);
                float z = a.height(p);
                Edge column = lip;
                column.line += delta/2;
                for (int n=0; n<=4; ++n, column.line+=delta) {
                    Point q = along(column,v,side);
                    Point interior = along(column,v+step/2,side);
                    auto j = index.below(mesh,interior,z);
                    if (j==mesh.size()) continue;
                    if (std::find(links.begin(),links.end(),j)!=links.end()) break;
                    const Area& b = mesh[j];
                    float target = b.height(q);
                    if (n==0 && edge(b.bounds,side^2).line==lip.line &&
                        std::abs(z-b.height(p))<=stepHeight) {
                        Vec probe = (a.has(Area::crouch) || b.has(Area::crouch)) ? Vec{hullRadius,hullRadius,18} : sampleHull;
                        Vec from = atHeight(p,std::max(z,target)+probe.z);
                        if (!scene.trace(from,atHeight(q,from.z),probe).blocked()) links.push_back(j);
                        break;
                    }
                    if (!n && z-target>64) continue;
                    if (n && clearDrop(scene,atHeight(p,z),atHeight(q,target))) links.push_back(j);
                    break;
                }
            }
        }
    }
}

Mesh makeAreas(Grid& grid, std::vector<int> cells, const World& world, Id& next,
               std::vector<Jump>& transitions) {
    auto patches = cover(grid,std::move(cells));
    if (patches.empty()) return {};
    for (auto& patch : patches) {
        patch.id = next++;
        if (!grid.nodes.empty())
            patch.jump = isJump(world.collision,patch.r,grid.shape(patch.r));
    }
    merge(grid,patches);
    std::vector<Piece> pieces, children;
    std::vector<Rect> jumps;
    bool skip = false;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        auto id = patches[i].id;
        Rect r = patches[i].r;
        Shape shape = grid.nodes.empty() ? Shape{} : grid.shape(r);
        float z = grid.nodes.empty() ? grid.flatZ : (shape.z[0]+shape.z[2])/2;
        if (patches[i].jump) {
            jumps.push_back(r);
            transitions.push_back({r,shape.z});
            skip = false;
        } else if (!skip && elongated(r)) {
            split(grid,children,{id,r,i,z},next);
            skip = true;
        } else {
            pieces.push_back({id,r,i,z});
            skip = false;
        }
    }
    pieces.insert(pieces.end(),children.begin(),children.end());
    Mesh mesh;
    for (auto piece : pieces) {
        Area a{piece.id,piece.bounds,{},piece.centerZ, {}, {}};
        if (patches[piece.parent].crouch) a.attributes = Area::crouch;
        if (grid.nodes.empty()) {
            a.z.fill(piece.centerZ);
        } else {
            const Shape surface = grid.shape(piece.bounds);
            a.z = surface.z;
            if (isStaircase(world.collision,piece.bounds,surface))
                a.attributes = Area::stairs; // SDK TestStairs replaces attributes
        }
        mesh.push_back(std::move(a));
    }
    connect(mesh,grid,world,pieces,patches,jumps);
    return mesh;
}

void appendAreas(Grid& grid,std::vector<int> cells,const World& world,Mesh& mesh,
                 Id& next,std::vector<Jump>& transitions) {
    auto component = makeAreas(grid,std::move(cells),world,next,transitions);
    if (component.empty()) return;
    const auto base = mesh.size();
    for (auto& a : component) {
        for (auto& links : a.adjacent)
            for (auto& index : links) index += base;
        mesh.push_back(std::move(a));
    }
}

void addDismounts(const World& world,Mesh& mesh,Id& next,std::vector<Jump>& transitions) {
    auto reached = [&](Point p, float z, float margin) {
        return std::any_of(mesh.begin(),mesh.end(),[&](const Area& a) {
            return a.bounds.expand(margin,margin).contains(p) &&
                   std::abs(a.height(p)-z) < stepHeight;
        });
    };
    // A validated ladder can exit through an opening lower than the
    // regular 55-unit sampling hull. Limit the player-duck pass to the
    // immediate surroundings of that exit, never the entire map.
    for (const auto& path : world.climbs) {
        if (!reached({path.approach.x,path.approach.y},path.approach.z,step)) continue;
        Vec p = path.exit;
        if (reached({p.x,p.y},p.z,0)) continue;
        sampleLanding(world.collision,p,[&](Grid& grid,std::vector<int> cells) {
            excludeCovered(grid,mesh);
            appendAreas(grid,std::move(cells),world,mesh,next,transitions);
        });
    }
}
} // namespace

// The SDK supplies a temporary geometric projection only. The caller
// imports new faces and their incident edges, never old-to-old edges.
void appendDismounts(const World& world, Mesh& geometry) {
    auto original = geometry.size();
    Id next = 1; // the SDK assigns actual IDs when importing landing patches
    std::vector<Jump> transitions;
    addDismounts(world,geometry,next,transitions);
    if (geometry.size()!=original) stitch(geometry,world,transitions);
}

Mesh buildMesh(const World& world, unsigned threads) {
    Mesh mesh;
    Id next = 1;
    std::vector<Jump> transitions;
    sampleWorld(world,threads,[&](Grid& grid,std::vector<int> cells) {
        appendAreas(grid,std::move(cells),world,mesh,next,transitions);
    });
    addDismounts(world,mesh,next,transitions);
    if (mesh.empty()) throw std::runtime_error("no reachable walkable areas");
    stitch(mesh,world,transitions);
    return mesh;
}
}
