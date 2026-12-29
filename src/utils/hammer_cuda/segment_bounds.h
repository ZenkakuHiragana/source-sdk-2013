#pragma once

#include "sky.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>

namespace sky
{
// Bounds on *accepted hit points*, not on the kd cells. Even a triangle
// outside its cell may hit a different lane in the same SDK packet.
// One pair of float4 loads per pending branch. No change to Scene.
// The two .w words are zero after build. For leaves, TriangleMailbox
// can then store one 64-bit mask for the tail of the GPU index list.
// Context checks the offsets of mailLow and mailHigh against float4.w.
// The GPU reads the two words as bits, not coordinates.
struct SegmentBox
{
	float lo[3];
	unsigned mailLow;
	float hi[3];
	unsigned mailHigh;

	// Domain of the point and slab error bounds below.
	static constexpr float MaxOrigin = 32768.f;
	static constexpr float MaxLength = 131072.f;

	// Shared per scene. Ambient origins arrive later in probe batches;
	// unlike transfer endpoints they must be checked on the device.
	static bool fits(const Scene &s)
	{
		return s.nNodes > 0 && s.nNodes <= MaxBoxes && s.nIndices <= (1<<22) &&
		       s.nTriangles <= MaxBoxes;
	}

	// The segment kernel also rejects |dir| > 2 via invalid().
	// With both ends in this cube, even the longest diagonal
	// sqrt(3)*65536 + 1 is below the proof limit of 131072.
	static bool eligible(const Scene &s, const Vec *points, int count)
	{
		if (!points || count <= 0 || !fits(s))
			return false;
		for (int j = 0; j < count; ++j)
		{
			Vec p = points[j];
			if (!(fabsf(p.x) <= MaxOrigin && fabsf(p.y) <= MaxOrigin && fabsf(p.z) <= MaxOrigin))
				return false;
		}
		return true;
	}

	// Requires the same bounded tree as fitsStack. The extra budget
	// limits repeated references, including those in overlapping lists.
	static bool build(const Scene &s, SegmentBox *boxes)
	{
		// A triangle can appear in many leaves. Invert its edges only
		// once, then discard this scratch space before GPU upload.
		int budget = s.nIndices;
		if (s.nTriangles <= 0 || s.nTriangles > MaxBoxes)
			return false;
		std::unique_ptr<SegmentBox[]> cache(new(std::nothrow) SegmentBox[s.nTriangles]);
		if (!cache)
			return false;
		for (int i = 0; i < s.nTriangles; ++i)
			cache[i] = triangle(s.triangles[i]);
		return fill(s, boxes, cache.get(), 0, budget);
	}

private:
	// Up to 32 MiB each for nodes and temporary triangles.
	static constexpr int MaxBoxes = 1 << 20;
	static constexpr float Extent = 524288.f;
	static SegmentBox empty()
	{
		return {{Extent,Extent,Extent}, 0, {-Extent,-Extent,-Extent}, 0};
	}
	static SegmentBox all()
	{
		return {{-Extent,-Extent,-Extent}, 0, {Extent,Extent,Extent}, 0};
	}

	void include(const SegmentBox &b)
	{
		for (int j = 0; j < 3; ++j)
		{
			lo[j] = (std::min)(lo[j], b.lo[j]);
			hi[j] = (std::max)(hi[j], b.hi[j]);
		}
	}

	// In particular, do not let host DAZ turn a small coefficient
	// into an exact zero. The CUDA intersection keeps denormals.
	static bool ordinary(float v)
	{
		unsigned bits;
		std::memcpy(&bits, &v, sizeof(bits));
		bits &= 0x7fffffff;
		return !bits || (bits >= 0x00800000 && bits < 0x7f800000);
	}

	// Each rounded edge a,b of a hit is in [0,1] and their exact sum
	// is <= 1 + 2^-24. Allow 8 binary32 units of roundoff on the
	// absolute terms for the two products and two sums, plus underflow.
	static double edgeError(const float *e)
	{
		return ((fabs(double(e[0])) + fabs(double(e[1]))) * Extent + fabs(double(e[2]))) *
		       (8.0 / 16777216.0) + 1.e-12;
	}

	// For |start|<=32768, |dir|<=2 and 0<t<length<=131072, each
	// component of P=fl(start+fl(t*dir)) has magnitude < Extent.
	// |normal.P-dist| < 1: the two three-term dots contribute < .04
	// and < .30 (including the factor t), subtraction and division
	// < .05 together, and rounding P adds < .21 in plane units.
	static SegmentBox triangle(const Triangle &t)
	{
		const float n[] = {t.normal.x,t.normal.y,t.normal.z};
		for (float a : n)
			if (!ordinary(a) || fabsf(a) > 2)
				return all();
		if (n[0] == 0 && n[1] == 0 && n[2] == 0)
			return empty(); // The denominator test always fails.
		int x = t.c0, y = t.c1, z = 3-x-y;
		if (x > 2 || y > 2 || x == y || fabsf(n[z]) < .25f ||
		    !ordinary(t.dist) || fabsf(t.dist) > 131072)
			return all();
		for (float a : t.edge)
			if (!ordinary(a))
				return all();

		// Invert the projected edge equations. Each coordinate has the
		// form c + u*a + v*b, with the plane error affecting only z.
		const float *a = t.edge, *b = t.edge+3;
		double det = double(a[0])*b[1] - double(a[1])*b[0];
		double da = edgeError(a), db = edgeError(b);
		if (!det || da > 16384 || db > 16384)
			return all();
		double c[3], u[3], v[3];
		c[x] = (double(a[1])*b[2] - double(a[2])*b[1]) / det;
		c[y] = (double(a[2])*b[0] - double(a[0])*b[2]) / det;
		u[x] = b[1]/det; u[y] = -b[0]/det;
		v[x] = -a[1]/det; v[y] = a[0]/det;
		for (int j : {x, y})
			if (fabs(c[j]) > 16777216 || fabs(u[j]) > 16777216 || fabs(v[j]) > 16777216)
				return all();
		c[z] = (t.dist - n[x]*c[x] - n[y]*c[y]) / n[z];
		u[z] = (-n[x]*u[x] - n[y]*u[y]) / n[z];
		v[z] = (-n[x]*v[x] - n[y]*v[y]) / n[z];

		// Products of two input floats are exact in double. After
		// the differences and division the x,y coefficients err by
		// < 1e-8 each, hence < 1e-6 for z. Even with the edge error
		// limits above this costs < .04. Reserve two units for that,
		// conversion to float and the device slab test combined.
		SegmentBox result = {};
		for (int j = 0; j < 3; ++j)
		{
			double margin = 2 + (j == z ? 4 : 0) + fabs(u[j])*da + fabs(v[j])*db;
			constexpr double limit = Extent;
			double low = c[j] + 1.000001 * (std::min)({0., u[j], v[j]}) - margin;
			double high = c[j] + 1.000001 * (std::max)({0., u[j], v[j]}) + margin;
			result.lo[j] = float(std::clamp(low, -limit, limit));
			result.hi[j] = float(std::clamp(high, -limit, limit));
		}
		return result;
	}

	static bool fill(const Scene &s, SegmentBox *boxes, const SegmentBox *cache, int node, int &budget)
	{
		const Node &n = s.nodes[node];
		int first = n.children >> 2;
		SegmentBox &box = boxes[node];
		if ((n.children & 3) != 3)
		{
			if (!fill(s, boxes, cache, first, budget) || !fill(s, boxes, cache, first+1, budget))
				return false;
			box = boxes[first];
			box.include(boxes[first+1]);
			return true;
		}
		if (first < 0 || n.count < 0 || first > s.nIndices || n.count > s.nIndices-first || n.count > budget)
			return false;
		budget -= n.count;
		box = empty();
		for (int j = 0; j < n.count; ++j)
		{
			int id = s.indices[first+j];
			if (id < 0 || id >= s.nTriangles)
				return false;
			box.include(cache[id]);
		}
		return true;
	}
};
} // namespace sky
