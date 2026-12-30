#pragma once

#include "vnav.h"
#include <functional>

namespace vnav {
struct Shape {
    std::array<float,4> z;
    bool displaced;
    Vec nw, se;
};

bool isJump(const Collision& scene, Rect r, const Shape& a);
bool isStaircase(const Collision& scene, Rect r, const Shape& a);
bool walkUpSteps(const Collision& scene, Vec from, Vec to);

// One non-overlapping projection of reached squares. Adjacent squares
// in this grid share the exact same samples, not just XY coordinates.
// The empty border lets each vertex inspect all four incident squares.
struct Grid {
    int x0, y0, stride, rows;
    std::vector<Byte> open; // NW vertex of each cell: 0 absent, 1 standing, 2 crouch
    std::vector<const Surface*> nodes; // empty for flat rooms
    float flatZ = 0; // only used when nodes is empty
    int index(int x, int y) const { return (y-y0)*stride+x-x0; }
    int vertex(Point p) const { return index(int(p.x/step),int(p.y/step)); }
    Point position(int i) const {
        return {float(x0+i%stride)*step,float(y0+i/stride)*step};
    }
    Shape shape(Rect r) const;
    int planarLimit(int p, int w, int h) const;
};

struct Patch { Id id; Rect r; bool crouch; bool jump = false; };
// First greedy cover, before jump marking, merging, subdivision or stitching.
std::vector<Patch> cover(Grid& grid, std::vector<int> cells);

using SheetConsumer = std::function<void(Grid&,std::vector<int>)>;
void sampleWorld(const World& world, unsigned threads, const SheetConsumer& consume);
void sampleLanding(const Collision& scene, Vec exit, const SheetConsumer& consume);
}
