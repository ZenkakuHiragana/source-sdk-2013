#pragma once

#include "sky.h"
#include <cmath>
#include <cstring>

namespace sky
{
// A sufficient condition for an unobstructed second sky ray. This is a
// hint about where to look, not a replacement for an intersection test.
// All coordinates below are in the unmodified SDK ray scene.
struct SkyCeiling
{
	enum { Side = 64, Capacity = 256 };
	static_assert((Side & (Side-1)) == 0 && Capacity <= 256, "ceiling table encoding");
	struct Portal
	{
		float left, bottom, right, top;
		int first, second;
	};
	Vec mins, maxs;
	float height, scale;
	unsigned char cells[Side][Side]; // zero = no witness
	Portal portals[Capacity];

	// Called on a zero-initialized table for a bounded ambient tree.
	// Try the lowest horizontal +Z sky plane above the scene floor.
	// A low sky room can have the rest of the map *above* its ceiling.
	// Choosing the wrong room can only cost an optimization.
	bool build(const Scene &s)
	{
		if (!s.skyFlag || !s.triangles || !s.indices || !ordinary(s.mins) || !ordinary(s.maxs) ||
		    s.mins.x >= s.maxs.x || s.mins.y >= s.maxs.y || s.mins.z >= s.maxs.z)
			return false;
		height = s.maxs.z;
		for (int i = 0; i < s.nTriangles; ++i)
		{
			const Triangle &t = s.triangles[i];
			if (roof(t, s.skyFlag) && t.dist > s.mins.z && t.dist < height)
				height = t.dist;
		}
		// A box four times as wide as it is tall is a search heuristic.
		float radius = 2.f * (height - s.mins.z);
		if (!(height < s.maxs.z && radius >= 1 && radius <= 8192))
			return false;
		float x = (s.mins.x + s.maxs.x) * .5f;
		float y = (s.mins.y + s.maxs.y) * .5f;
		mins = {x-radius, y-radius, s.mins.z};
		maxs = {x+radius, y+radius, height+1.f};
		scale = Side / (2.f * radius);
		Box box = {{mins.x,mins.y,mins.z}, {maxs.x,maxs.y,maxs.z}};
		for (int i = 0; i < 3; ++i)
			if (!(box.lo[i] >= -16384 && box.lo[i] < box.hi[i] && box.hi[i] <= 16384))
				return false;

		int used = 0;
		Portal bounds = {s.mins.x, s.mins.y, s.maxs.x, s.maxs.y, -1, -1};
		if (!index(s, 0, bounds, used) || !used)
			return false;

		// Even a triangle in an apparently unrelated leaf can be tested
		// on behalf of another lane. Check the entire scene, not the
		// leaves intersecting the box. Exhausting the budget means no.
		int budget = 1 << 20;
		for (int i = 0; i < s.nTriangles; ++i)
		{
			const Triangle &t = s.triangles[i];
			if (t.id & s.skyFlag)
				continue;
			if (!(fabsf(t.normal.x) <= 2 && fabsf(t.normal.y) <= 2 && fabsf(t.normal.z) <= 2 &&
			      fabsf(t.dist) <= 131072 && t.c0 < 3 && t.c1 < 3))
				return false;
			if (t.normal.x == 0 && t.normal.y == 0 && t.normal.z == 0)
				continue;
			// Both edge results must be finite to pass a,b>=eps, a+b<=1.
			bool finite = true;
			for (float e : t.edge)
				finite &= std::isfinite(e);
			if (finite && !excluded(t, box, 0, budget))
				return false;
		}
		return true;
	}

private:
	struct Box { float lo[3], hi[3]; };

	// The host may flush denormals. Never infer an exact split
	// ordering or a +Z plane from such a comparison.
	static bool ordinary(float value)
	{
		unsigned bits;
		std::memcpy(&bits, &value, sizeof(bits));
		bits &= 0x7fffffff;
		return bits == 0 || (bits >= 0x00800000 && bits < 0x7f800000);
	}

	static bool ordinary(Vec v)
	{
		return ordinary(v.x) && ordinary(v.y) && ordinary(v.z);
	}

	static bool roof(const Triangle &t, int flag)
	{
		return (t.id & flag) && t.id != -1 && t.normal.x == 0 && t.normal.y == 0 &&
		       t.normal.z == 1 && t.c0 == 0 && t.c1 == 1 && ordinary(t.normal) && ordinary(t.dist);
	}

	// A hit at 0<t<=4096, |start|<=16384, |dir|<=2 (componentwise)
	// puts the rounded point within 1/4 plane units. With binary32
	// u=2^-24, numerator error is <.033 (3*u*98304 + u*229377,
	// rounded up), t times denominator error <.005, division <.004
	// in plane units, and the rounded point adds <.02. The extra
	// slack also covers subnormals and the double precision box test.
	// Each rounded edge must lie in [0,1]. Pad its three operations
	// by 16*u times the absolute terms, plus an absolute error floor.
	static bool excluded(const Triangle &t, Box b, int depth, int &budget)
	{
		if (--budget < 0)
			return false;
		double c[3], r[3];
		for (int i = 0; i < 3; ++i)
		{
			c[i] = (double(b.hi[i]) + b.lo[i]) * .5;
			r[i] = (double(b.hi[i]) - b.lo[i]) * .5;
		}
		Vec n = t.normal;
		if (fabs(n.x*c[0] + n.y*c[1] + n.z*c[2] - t.dist) >
		    fabs(n.x)*r[0] + fabs(n.y)*r[1] + fabs(n.z)*r[2] + .25)
			return true;
		int x = t.c0, y = t.c1;
		for (int j = 0; j < 6; j += 3)
		{
			double u = t.edge[j], v = t.edge[j+1], w = t.edge[j+2];
			double pad = ((fabs(u) + fabs(v))*16384 + fabs(w) + 1) / 1048576;
			if (fabs(u*c[x] + v*c[y] + w - .5) > fabs(u)*r[x] + fabs(v)*r[y] + .5 + pad)
				return true;
		}
		// Correlation between the plane and edges can rule out a box
		// even when their individual intervals overlap it.
		int i = r[x] > r[y] ? x : y;
		float mid = float(c[i]);
		if (depth == 32 || !(b.lo[i] < mid && mid < b.hi[i]))
			return false;
		Box other = b;
		b.hi[i] = other.lo[i] = mid;
		return excluded(t, b, depth+1, budget) && excluded(t, other, depth+1, budget);
	}

	// Collect actual leaf references at z=height, including both sides
	// at an equal split. X/Y bounds summarize *all* ancestor splits.
	// Sampling a bin at its center only selects a candidate. The device
	// checks these bounds at the actual split time and tests an actual
	// triangle. A collision, a hole or table overflow just loses hints.
	bool index(const Scene &s, int i, Portal p, int &used)
	{
		if (used == Capacity-1)
			return true;
		const Node &node = s.nodes[i];
		int axis = node.children & 3, first = node.children >> 2;
		if (axis != 3)
		{
			float h = node.split;
			if (!ordinary(h))
				return false;
			if (axis == 2)
				return (height > h || index(s, first, p, used)) &&
				       (height < h || index(s, first+1, p, used));
			Portal q = p;
			float &hi = axis == 0 ? p.right : p.top;
			float &lo = axis == 0 ? q.left : q.bottom;
			if (h < hi) hi = h;
			if (h > lo) lo = h;
			return index(s, first, p, used) && index(s, first+1, q, used);
		}
		if (first < 0 || node.count < 0 || first > s.nIndices || node.count > s.nIndices-first)
			return false;
		p.first = -1;
		for (int j = 0; j < node.count; ++j)
		{
			int id = s.indices[first+j];
			if (id < 0 || id >= s.nTriangles)
				return false;
			const Triangle &t = s.triangles[id];
			if (t.dist != height || !roof(t, s.skyFlag))
				continue;
			if (p.first < 0)
				p.first = p.second = id;
			else
			{
				p.second = id;
				break;
			}
		}
		if (p.first < 0)
			return true;
		int slot = 0;
		for (int j = 0; j < Side; ++j)
		{
			float y = mins.y + (j+.5f)/scale;
			if (y < p.bottom || y >= p.top)
				continue;
			for (int k = 0; k < Side; ++k)
			{
				float x = mins.x + (k+.5f)/scale;
				if (x >= p.left && x < p.right && !cells[j][k])
				{
					if (!slot)
					{
						slot = ++used;
						portals[slot] = p;
					}
					cells[j][k] = static_cast<unsigned char>(slot);
				}
			}
		}
		return true;
	}
};
} // namespace sky
