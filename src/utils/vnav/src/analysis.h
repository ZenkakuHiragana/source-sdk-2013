#pragma once
#include "vnav.h"

namespace vnav {
// Keep the multiply by a precomputed reciprocal and interpolation order
// of CNavArea::GetZ, including at BSP splitter planes.
inline float ground(const Area& area,Point p) {
    Rect r = area.bounds;
    float u = std::clamp((p.x-r.left)*(1/r.width()),0.f,1.f);
    float v = std::clamp((p.y-r.top)*(1/r.height()),0.f,1.f);
    auto [nw,ne,se,sw] = area.z;
    float north = nw + u*(ne-nw), south = sw + u*(se-sw);
    return north + v*(south-north);
}

// On newly generated geometry, after hiding spots and before serialization.
// Return the number of scene queries actually made (including solid checks).
std::uint64_t analyzeEncounters(const Collision& scene,Mesh& mesh,unsigned threads);
std::uint64_t analyzeSnipers(const Collision& scene,Mesh& mesh,unsigned threads);
}
