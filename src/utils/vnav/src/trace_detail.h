#pragma once

#include "collision.h"

namespace vnav::detail {
VNAV_HD constexpr Vec axis(int n) {
    return n==0 ? Vec{1,0,0} : n==1 ? Vec{0,1,0} : Vec{0,0,1};
}

// Broad phase only: precompute the reciprocal for all nodes of one
// trace. Enlarge the slab to cover the entry backoff and rounding error.
// A finite substitute for parallel axes avoids 0 * infinity at a face.
// Every primitive still goes through the original exact interval checks.
struct Sweep {
    Vec lo, hi, inv;
    VNAV_HD Sweep(Vec p, Vec d, Vec half) {
        auto reciprocal = [](float x) {
            return std::abs(x) < 1e-20f ? 1e20f : 1.f/x;
        };
        inv = {reciprocal(d.x),reciprocal(d.y),reciprocal(d.z)};
        constexpr float pad = 2*epsilon;
        Vec extent = half+Vec{pad,pad,pad};
        lo = p-extent;
        hi = p+extent;
    }
    VNAV_HD bool mayHit(const Bounds& b, float limit) const {
        float ax = (b.lo.x-hi.x)*inv.x, bx = (b.hi.x-lo.x)*inv.x;
        float ay = (b.lo.y-hi.y)*inv.y, by = (b.hi.y-lo.y)*inv.y;
        float az = (b.lo.z-hi.z)*inv.z, bz = (b.hi.z-lo.z)*inv.z;
        float begin = std::max(std::min(ax,bx),std::min(ay,by));
        float end = std::min(std::max(ax,bx),std::max(ay,by));
        return std::max(begin,std::max(0.f,std::min(az,bz))) <=
               std::min(end,std::min(limit,std::max(az,bz)));
    }
};

// Intersect a moving interval with a fixed one in projected coordinates.
// Separate the exact exit test from Source's small entry backoff.
struct Span {
    float enter = -1, leave = 1;
    bool sky = false;
    Vec normal{};

    VNAV_HD bool clip(float origin, float delta, float lo, float hi, Vec axis, float margin) {
        if (!delta) return origin >= lo && origin <= hi;
        float near = lo - origin, far = hi - origin;
        if (delta < 0) {
            std::swap(near, far);
            axis = axis * -1;
        }
        if ((delta > 0 && (far < 0 || near > delta)) ||
            (delta < 0 && (far > 0 || near < delta))) return false;
        float t = (near - std::copysign(margin,delta)) / delta;
        if (t > enter) {
            enter = t;
            normal = axis * -1;
        }
        leave = std::min(leave, far / delta);
        return enter <= leave && leave >= 0;
    }

    VNAV_HD bool box(Vec p, Vec d, Vec half, Bounds b, float margin) {
        Vec lo = b.lo - half, hi = b.hi + half;
        return clip(p.x,d.x,lo.x,hi.x,axis(0),margin) &&
               clip(p.y,d.y,lo.y,hi.y,axis(1),margin) &&
               clip(p.z,d.z,lo.z,hi.z,axis(2),margin);
    }
};

VNAV_HD inline bool clipBrush(Span& span, Vec p, Vec d, Vec half, bool line, bool& inside,
               const Halfspace* extra,int count) {
    const Vec end = p+d;
    for (int i=0; i<count; ++i) {
        const auto& plane = extra[i];
        if (line && plane.bevel) continue;
        Vec n = plane.normal;
        const float distance = plane.distance+n.abs().dot(half);
        const float gap = n.dot(p)-distance;
        // Evaluate the endpoint on the same plane, not gap+n.dot(d).
        // The latter can be positive under cancellation even when the
        // endpoint lies exactly on the face. A zero end gap is a contact.
        const float endGap = n.dot(end)-distance;
        if (gap > 0) {
            inside = false;
            if (endGap > 0) return false;
            const float t = std::max(0.f,gap-epsilon)/(gap-endGap);
            if (t > span.enter) { span.enter = t; span.normal = n; span.sky = plane.sky; }
        } else if (endGap > 0) {
            // Point traces use the backed-off exit to distinguish two
            // touching solids. Box sweeps still keep the exact interval.
            const float leave = line ? std::max(0.f,(gap+epsilon)/(gap-endGap)) : gap/(gap-endGap);
            span.leave = std::min(span.leave,leave);
        }
        if (span.enter > span.leave) return false;
    }
    return true;
}

// Project the swept box and triangle on the triangle normal and each
// nondegenerate triangle-edge x box-edge axis. The X/Y/Z slabs are already
// accounted for by the primitive's AABB.
VNAV_HD inline bool triangleSweep(Span& hit, Vec p, Vec d, Vec half, Vec a, Vec b, Vec c, Vec n) {
    if (d.dot(n) > epsilon) return false;
    float dist = a.dot(n), reach = half.dot(n.abs());
    if (!hit.clip(p.dot(n),d.dot(n),dist-reach,dist+reach,n,epsilon)) return false;
    const Vec edges[] = {b-a, c-b, a-c};
    for (Vec edge : edges) {
        for (int k=0; k<3; ++k) {
            Vec v = edge.cross(axis(k));
            if (v.lengthSq() < 1e-12f) continue;
            v = v.unit();
            float x = v.dot(a), y = v.dot(b), z = v.dot(c);
            float r = v.abs().dot(half);
            if (!hit.clip(v.dot(p),v.dot(d),std::min(std::min(x,y),z)-r,
                          std::max(std::max(x,y),z)+r,v,epsilon)) return false;
        }
    }
    return true;
}

VNAV_HD inline float rayTriangle(Vec p, Vec d, Vec a, Vec b, Vec c) {
    Vec e = b-a, f = c-a, h = d.cross(f);
    float det = e.dot(h);
    if (std::abs(det) < 1e-8f) return 1;
    Vec s = p-a;
    float u = s.dot(h)/det;
    if (u < 0 || u > 1) return 1;
    Vec q = s.cross(e);
    float v = d.dot(q)/det;
    return v < 0 || u+v > 1 ? 1 : f.dot(q)/det;
}
// Any-hit from a free origin. The nearest hit, initial overlap, and
// queries with a custom exit distance stay on the exact scalar path.
template<bool line>
VNAV_HD inline bool obstructs(Vec p,Vec d,Vec half,const Collision::Primitive& item,
                               const Halfspace* planes,const Collision::Triangle* triangles) {
    Span span;
    if (!span.box(p,d,half,item.box,epsilon)) return false;
    if (item.triangle>=0) {
        const auto& t = triangles[item.triangle];
        if constexpr (line) {
            if (d.dot(t.normal)>=0) return false;
            float f = rayTriangle(p,d,t.a,t.b,t.c);
            return f>=0 && f<1;
        }
        if (!triangleSweep(span,p,d,half,t.a,t.b,t.c,t.normal)) return false;
        if (span.enter<0 && span.normal.dot(d)>=0) return false;
    } else {
        bool inside = span.enter<0;
        if (item.count && !clipBrush(span,p,d,half,line,inside,planes+item.first,item.count)) return false;
    }
    return span.enter<1;
}
} // namespace vnav::detail
