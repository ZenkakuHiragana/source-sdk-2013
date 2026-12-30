#include "sky.h"
#include "triangle_mailbox.h"
#include "sky_ceiling.h"
#include "sse_rcp.cuh"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <new>
#include <immintrin.h>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace sky
{
// Geometry is the SDK's own optimized tree. The CPU does not intersect each
// ray independently: even an inactive lane may hit a triangle in a leaf
// visited on behalf of another lane. Keep each SSE packet in four CUDA lanes.
enum { Depth = 24, Radius = 128 };
struct Scale { float length, inverse, rsqrt; };
struct Lengths
{
	Scale lengths[2 * Radius + 1];
	unsigned middle;
};
struct Solar
{
	Lengths samples;
	Vec delta;
};
struct Tables;
// Device allocations are aligned. Keep the SDK's byte layout (including
// the packed axis bytes), but request whole read-only records rather than
// a series of unrelated scalar loads. No change to the host ABI.
struct DeviceTriangle
{
	float4 plane;
	int4 first, second;
};
static_assert(sizeof(DeviceTriangle)==sizeof(Triangle) && offsetof(Triangle, dist)==12 &&
              offsetof(Triangle, id)==16 && offsetof(Triangle, edge)==20 &&
              offsetof(Triangle, c0)==44 && offsetof(Triangle, c1)==45, "triangle layout");
static_assert(sizeof(int2)==sizeof(Node) && offsetof(Node, children)==0 &&
              offsetof(Node, count)==4 && offsetof(Node, split)==4, "node layout");

struct Data
{
	Vec mins, maxs;
	float length, epsilon;
	int skyFlag;
	const Tables *math;
	const Vec *directions;
	const int2 *nodes;
	const int *indices;
	const DeviceTriangle *triangles;
};
__device__ inline float axis(Vec v, int i)
{
	return i == 0 ? v.x : (i == 1 ? v.y : v.z);
}
__device__ inline Vec add(Vec a, Vec b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ inline Vec sub(Vec a, Vec b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ inline Vec mul(Vec v, float f) { return {v.x*f, v.y*f, v.z*f}; }
__device__ inline float dot(Vec a, Vec b) { return (a.x*b.x + a.y*b.y) + a.z*b.z; }

} // namespace sky
#include "schedule.cuh"
namespace sky
{
// Each pending branch belongs to a different ancestor of the current
// node. A tree of height <= Depth therefore needs at most Depth entries,
// including for packets which visit both children at every split.
// A segment shortcut must never conceal an otherwise required Retry.
// Limit visits by the number of nodes even for malformed graphs. Keep
// the checked traversal on any failure to establish the bound.
static bool fitsStack(const Scene &s, int node, int depth, int &budget)
{
	if (node < 0 || node >= s.nNodes || --budget < 0)
		return false;
	int children = s.nodes[node].children;
	if ((children & 3) == 3)
		return true;
	int first = children >> 2;
	return depth < Depth && fitsStack(s, first, depth+1, budget)
		&& fitsStack(s, first+1, depth+1, budget);
}

// Ship the immutable order with the other per-scene tables. This
// needs no additional allocation, stream synchronization or cleanup.
struct Tables
{
	Lengths sky;
	SkyOrder order;
	unsigned rcp[sse_rcp::Seeds];
	SkyCeiling ceiling;
};

__device__ inline float reciprocal(float a, const Tables *t)
{
	return sse_rcp::reciprocal(a,t->rcp);
}
__device__ inline bool invalid(float v)
{
	return !(fabsf(v) <= 2.0f && (v == 0 || fabsf(v) > 1.e-15f));
}

struct Pending { int index; float lo, hi; };

__device__ inline bool insideTriangle(int4 a0, int4 b0, float x, float y)
{
	const float eps = 1.0e-10f;
	float a = (__int_as_float(a0.y)*x + __int_as_float(a0.z)*y) + __int_as_float(a0.w);
	float b = (__int_as_float(b0.x)*x + __int_as_float(b0.y)*y) + __int_as_float(b0.z);
	return a >= eps && b >= eps && b+a <= 1.f;
}

// WholePoint consumes a preloaded record. Unbounded trees, vertices
// and direct lights keep the checked traversal and lazy field loads.
template<bool WholePoint>
__device__ inline void hitTriangle(const DeviceTriangle &tri, Vec start, Vec dir,
								 float &distance, int &id, int skip)
{
	// raytrace.cpp's FourZeros (also used for both edge tests) is 1e-10.
	const float eps = 1.0e-10f;
	float4 plane = WholePoint ? tri.plane : __ldg(&tri.plane);
	Vec normal = {plane.x,plane.y,plane.z};
	float d = dot(dir,normal);
	if (!(fabsf(d) > eps))
		return;
	float t = (plane.w - dot(start,normal)) / d;
	if (!(t > eps && t < distance))
		return;
	int4 a0 = WholePoint ? tri.first : __ldg(&tri.first);
	int4 b0 = WholePoint ? tri.second : __ldg(&tri.second);
	int c0 = b0.w & 255, c1 = (unsigned(b0.w) >> 8) & 255;
	float x, y;
	if (WholePoint)
	{
		// Move the projection after t*dir + start. Every selected component
		// uses the original two rounded operations (--fmad=false).
		Vec point = add(start, mul(dir,t));
		x = axis(point,c0);
		y = axis(point,c1);
	}
	else
	{
		x = axis(start,c0) + t * axis(dir,c0);
		y = axis(start,c1) + t * axis(dir,c1);
	}
	if (a0.x != skip && insideTriangle(a0,b0,x,y))
	{
		distance = t;
		id = a0.x;
	}
}

// The specialized path issues all three record loads together. This is
// still one indexed triangle; only the index list can be reordered.
__device__ inline DeviceTriangle readTriangle(const Data &s, int slot)
{
	const DeviceTriangle &t = s.triangles[__ldg(s.indices + slot)];
	return {__ldg(&t.plane), __ldg(&t.first), __ldg(&t.second)};
}

// Return one visibility bit per lane, or Retry for the whole packet. No
// callbacks here: with texture coverage enabled VRAD keeps the CPU path.
template<bool Vertex>
__device__ inline bool anyLane(unsigned mask, bool test)
{
	if (Vertex)
		return test;
	return __any_sync(mask,test);
}

// 'wave' is the union of the four-lane masks participating in a vote.
// Every member executes each ballot with exactly the same wave.
// Only whole packets can leave a vote. A finished packet need not
// leave: bounded ambient traversal keeps it voting until all finish.
// Independent vertex rays never need a collective or a vote mask.
template<bool Vertex>
__device__ inline bool keepPacket(unsigned &wave, bool keep)
{
	if (!Vertex)
		wave = __ballot_sync(wave, keep);
	return keep;
}

template<bool Vertex>
__device__ inline bool voted(unsigned wave, unsigned mask, bool value)
{
	if (Vertex)
		return value;
	return (__ballot_sync(wave, value) & mask) != 0;
}

__device__ inline bool inRoom(const SkyCeiling &c, Vec p)
{
	return p.x >= c.mins.x && p.x <= c.maxs.x && p.y >= c.mins.y && p.y <= c.maxs.y &&
	       p.z >= c.mins.z && p.z <= c.maxs.z;
}

// A sky triangle alone is not proof: it may be stored in a leaf
// this packet will never visit. Use the walk's rounded split time
// for reachability, and hitTriangle's division for the actual hit.
__device__ inline bool throughCeiling(const Data &s, Vec start, Vec dir, Vec inv, float lo, float hi)
{
	const SkyCeiling &c = s.math->ceiling;
	float dz = c.height - start.z;
	float split = dz * inv.z;
	float t = dz / dir.z;
	float limit = fmaxf(split,t);
	// Rounded coordinates are monotone in time. The whole prefix
	// through both events stays inside the certified empty box.
	if (!(dir.z > 1.e-10f && inv.z > 0 && lo <= split && split <= hi &&
	      t > 1.e-10f && limit <= 4096 && inRoom(c,start) && inRoom(c,add(start,mul(dir,limit)))))
		return false;

	Vec p = add(start,mul(dir,t));
	// Wrapping an edge bin is safe: even a wrong hint has to pass
	// both tests below. In particular, no leaf is inferred from x,y.
	int x = int((p.x-c.mins.x)*c.scale) & (SkyCeiling::Side-1);
	int y = int((p.y-c.mins.y)*c.scale) & (SkyCeiling::Side-1);
	int slot = c.cells[y][x];
	if (!slot)
		return false;
	const SkyCeiling::Portal &w = c.portals[slot];
	// The leaf interval contains split, so this lane votes for the
	// path to the leaf at every ancestor. A preceding leaf has hi
	// <= split in this lane. Early packet termination there requires
	// an even closer hit, which can itself only be sky.
	float l = (w.left-start.x)*inv.x, r = (w.right-start.x)*inv.x;
	float b = (w.bottom-start.y)*inv.y, u = (w.top-start.y)*inv.y;
	if (!(fminf(l,r) <= split && split <= fmaxf(l,r) && fminf(b,u) <= split && split <= fmaxf(b,u)))
		return false;
	// Both references have normal +Z and project onto X,Y. Later
	// hits can only lower the hit distance, still inside the box.
	const DeviceTriangle &a = s.triangles[w.first], &d = s.triangles[w.second];
	return insideTriangle(a.first,a.second,p.x,p.y) || insideTriangle(d.first,d.second,p.x,p.y);
}

// The SDK split reciprocal is part of the traversal contract. For
// the optional box rejection use a separate, correctly rounded inverse.
// Substituting 1e-8 for an exact zero moves that coordinate < .002.
// The rounded point differs from the exact ray by < .04 per axis.
// On an axis with a hit, the slab times must straddle its t: three
// rounded operations (subtract, reciprocal, multiply) shift a boundary
// at t by < 4*2^-24 * 2 * 131072 = .0625 spatial units. The box has
// more than one unit of slack. Farther boundaries are monotonic.
__device__ inline float slabInverse(float d)
{
	return __frcp_rn(d == 0 ? 1.e-8f : d);
}

__device__ inline bool mayBlock(const float4 *bounds, int node, Vec start, Vec inv, float length)
{
	float4 a = __ldg(bounds + 2*node);
	float4 b = __ldg(bounds + 2*node+1);
	float x = (a.x-start.x)*inv.x, y = (a.y-start.y)*inv.y, z = (a.z-start.z)*inv.z;
	float r = (b.x-start.x)*inv.x, t = (b.y-start.y)*inv.y, u = (b.z-start.z)*inv.z;
	float enter = fmaxf(fmaxf(fminf(x,r), fminf(y,t)), fmaxf(0.f, fminf(z,u)));
	float exit = fminf(fminf(fmaxf(x,r), fmaxf(y,t)), fminf(length, fmaxf(z,u)));
	return a.x <= b.x && enter <= exit;
}

template<bool Vertex=false, bool Segment=false, bool Bounded=false, bool Ceiling=false, bool Mailbox=false>
__device__ inline int walk(const Data &s, unsigned wave, unsigned mask, Vec start, Vec dir,
                           float length, int signs, int allowFlags, int skip=-1, const float4 *bounds=nullptr,
                           const uint2 *pages=nullptr)
{
	Vec inv = {reciprocal(dir.x,s.math), reciprocal(dir.y,s.math), reciprocal(dir.z,s.math)};
	float lo = 0, hi = length;
#pragma unroll
	for (int i=0; i<3; ++i)
	{
		float a = (axis(s.mins,i)-axis(start,i))*axis(inv,i);
		float b = (axis(s.maxs,i)-axis(start,i))*axis(inv,i);
		lo = fmaxf(lo, fminf(a,b));
		hi = fminf(hi, fmaxf(a,b));
	}
	if (!keepPacket<Vertex>(wave, anyLane<Vertex>(mask, lo <= hi)))
		return 1;
	if constexpr (Ceiling)
	{
		static_assert(Bounded && !Vertex && !Segment, "ambient sky only");
		// Keep all four lanes in the original walk if even one needs it.
		// Retry checks have already run; the bounded walk cannot overflow.
		bool clear = throughCeiling(s,start,dir,inv,lo,hi);
		if (!keepPacket<false>(wave, __any_sync(mask,!clear)))
			return 1;
	}
	[[maybe_unused]] Vec slabInv = {};
	// Only primary sky and segments on bounded trees receive boxes.
	if constexpr (Bounded && !Vertex)
		slabInv = {slabInverse(dir.x), slabInverse(dir.y), slabInverse(dir.z)};
	// Only the bounded primary sky and segment kernels can use the
	// mailbox. Each ray starts with an empty mask.
	static_assert(!Mailbox || (Bounded && !Vertex));
	[[maybe_unused]] TriangleMailbox::Mask seen = 0;
	[[maybe_unused]] unsigned page = 0, local = 0;
	Pending stack[Depth];
	int top = 0, current = 0, hit = -1;
	float closest = 1.e23f;
	// Use a fixed voting set only for bounded ambient sky. Here
	// active means this packet still traces, not that it still votes.
	constexpr bool parkFinished = Bounded && !Segment && !Vertex;
	bool active = true;
	for (;;)
	{
		int2 node = __ldg(s.nodes + current);
		int dim = node.x & 3;
		bool retry = false;
		// Reach a leaf in every packet before entering the triangle loop.
		// A packet that arrives early parks on that leaf.
		while (Vertex ? dim != 3 : __any_sync(wave, dim != 3))
		{
			int left = node.x >> 2;
			float t = (__int_as_float(node.y) - axis(start,dim)) * axis(inv,dim);
			int side = (signs >> dim) & 1;
			// Use the original interval for both votes. Only votes in
			// this group of four affect traversal. A parked leaf votes
			// too, but never changes its interval, stack or node.
			bool nearSide = voted<Vertex>(wave, mask, lo <= hi && t >= lo);
			bool farSide = voted<Vertex>(wave, mask, lo <= hi && t <= hi);
			if (dim != 3 && nearSide && farSide)
			{
				if (!Bounded && top == Depth)
					retry = true;
				else
					stack[top++] = {left + (side ^ 1), fmaxf(lo,t), hi};
			}
			bool parked = dim == 3 || retry;
			// As in the SDK, if neither side voted, take the far side.
			if (!parked)
				current = left + (side ^ int(!nearSide));
			if (!parked && nearSide)
				hi = fminf(hi,t);
			if (!parked && !nearSide)
				lo = fmaxf(lo,t);
			node = __ldg(s.nodes + current);
			dim = retry ? 3 : node.x & 3;
		}
		int left = node.x >> 2;
		int count = retry || !active ? 0 : node.y;
		if constexpr (Mailbox)
		{
			if (count >= TriangleMailbox::MinRun)
			{
				// Same ray, same triangle, and closest can only shrink.
				// Skip the entire suffix only if all its tests already ran.
				// Otherwise test it in full before consulting seen again.
				unsigned a = __float_as_uint(__ldg(&bounds[2*current].w));
				unsigned b = __float_as_uint(__ldg(&bounds[2*current+1].w));
				auto bits = a | (TriangleMailbox::Mask(b) << 32);
				if (!(bits & ~seen))
					count -= __popcll(bits);
				seen |= bits;
			}
			if (pages && count >= TriangleMailbox::MinLocal)
			{
				// The prefix and suffix are disjoint. Bits from a
				// different page never count, even at the same slot.
				uint2 group = __ldg(pages + current);
				unsigned known = page == group.y ? local : 0;
				if (group.x)
				{
					if (!(group.x & ~known))
					{
						int skipCount = __popc(group.x);
						left += skipCount;
						count -= skipCount;
					}
					page = group.y;
					local = group.x | known;
				}
			}
		}
		if (Bounded && Segment)
		{
			// Keep the current record in registers while requesting the next.
			// A leaf may be empty; never read past its last triangle.
			if (count > 0)
			{
				DeviceTriangle next = readTriangle(s,left);
				for (int i=0; i<count; ++i)
				{
					DeviceTriangle currentTri = next;
					if (i+1 < count)
						next = readTriangle(s,left+i+1);
					hitTriangle<true>(currentTri,start,dir,closest,hit,skip);
				}
			}
		}
		else if (Bounded)
		{
			for (int i=0; i<count; ++i)
				hitTriangle<true>(readTriangle(s,left+i),start,dir,closest,hit,skip);
		}
		else
		{
			for (int i=0; i<count; ++i)
				hitTriangle<false>(s.triangles[s.indices[left+i]],start,dir,closest,hit,skip);
		}
		bool need = voted<Vertex>(wave, mask, hi <= closest);
		// A skipped nonempty leaf still has the SDK's stopping vote.
		bool more = !retry && top && (!node.y || need);
		if (Segment && Bounded)
		{
			// All four opaque segments must already have a blocker strictly
			// before their endpoint. Later hits can only decrease closest.
			// Keep this vote separate: a blocked lane still affects the
			// original hi test while any of its peers might see through.
			bool open = voted<Vertex>(wave, mask, hit == -1 || !(closest < length));
			more = more && open;
		}
		if constexpr (parkFinished)
		{
			// Ambient sky: keep the vote mask fixed after box clipping.
			// Finished packets stay at this leaf with zero triangles;
			// their votes cannot cross the four-lane packet boundary.
			// An early hit can leave pending branches. Never pop one
			// after stopping, even if a later vote would allow it.
			active = active && more;
			if (!__any_sync(wave,active))
				break;
			if (bounds)
			{
				// Primary sky only. An earlier sky hit can replace a wall
				// (and vice versa). Keep every lane in both votes, even
				// after a hit. invalid() already checked the direction.
				bool safe = fabsf(start.x) <= SegmentBox::MaxOrigin &&
				            fabsf(start.y) <= SegmentBox::MaxOrigin &&
				            fabsf(start.z) <= SegmentBox::MaxOrigin &&
				            length <= SegmentBox::MaxLength;
				// A packet that finds work stays active but stops
				// seeking. Only a skipped branch can require another pop.
				bool seeking = active;
				do
				{
					int next = current;
					if (seeking)
					{
						Pending p = stack[--top];
						next = p.index;
						lo = p.lo;
						hi = p.hi;
					}
					// If no lane can get a closer in-range hit, one vote
					// to continue here persists in every descendant:
					// hi can only shrink and is always <= length. Without
					// that vote a nonempty leaf could have stopped us.
					bool continues = voted<false>(wave,mask,hi <= closest);
					bool possible = mayBlock(bounds,next,start,slabInv,fminf(length,closest));
					bool mayHit = voted<false>(wave,mask,possible || !safe);
					bool found = seeking && (!continues || mayHit);
					if (found)
						current = next;
					// Leave finished packets parked on their last leaf.
					active = active && (!seeking || found || top);
					seeking = seeking && !found && top;
				} while (__any_sync(wave,seeking));
				if (!__any_sync(wave,active))
					break;
				continue;
			}
			if (!active)
				continue;
		}
		else if (!keepPacket<Vertex>(wave, more))
		{
			if (retry)
				return Retry;
			break;
		}
		if constexpr (Segment && Bounded)
		{
			if (bounds)
			{
				// Every pending hi is <= length. While a lane is open
				// it always votes to continue, even after an out-of-range
				// hit. A blocked lane cannot become open again. Therefore
				// a subtree unable to block any open lane cannot affect
				// either the result or termination. Do not trim lo/hi:
				// even blocked lanes still vote inside every kept subtree.
				bool found = false;
				do
				{
					if (!found && top)
					{
						Pending p = stack[--top];
						current = p.index;
						lo = p.lo;
						hi = p.hi;
					}
					bool possible = mayBlock(bounds,current,start,slabInv,length);
					found = voted<Vertex>(wave, mask, possible && !(closest < length));
				} while (__any_sync(wave, !found && top));
				if (!keepPacket<Vertex>(wave, found))
					break;
				continue;
			}
		}
		Pending p = stack[--top];
		current = p.index;
		lo = p.lo;
		hi = p.hi;
	}
	return hit == -1 || !(closest < length) || (hit & allowFlags);
}

template<bool Vertex=false, bool Bounded=false, bool Ceiling=false, bool Mailbox=false>
__device__ int trace(unsigned wave, const Data &s, unsigned mask, Vec start, Vec delta, float &invNorm,
						int skip=-1, const Lengths *disc=nullptr, const float4 *bounds=nullptr,
                        const uint2 *pages=nullptr)
{
	const Lengths &lookup=disc ? *disc : s.math->sky;
	unsigned idx = __float_as_uint(dot(delta,delta)) - lookup.middle + Radius;
	if (!keepPacket<Vertex>(wave, !anyLane<Vertex>(mask, idx > 2*Radius)))
		return Retry;
	Scale scale = lookup.lengths[idx];
	invNorm = scale.rsqrt;
	Vec dir = mul(delta, scale.inverse);
	int signs = (__float_as_uint(dir.x) >> 31) | ((__float_as_uint(dir.y) >> 31) << 1)
	          | ((__float_as_uint(dir.z) >> 31) << 2);
	int first = Vertex ? signs : __shfl_sync(mask, signs, 0, 4);
	bool bad = signs != first || invalid(dir.x) || invalid(dir.y) || invalid(dir.z);
	if (!keepPacket<Vertex>(wave, !anyLane<Vertex>(mask, bad)))
		return Retry;
	return walk<Vertex,false,Bounded,Ceiling,Mailbox>(s,wave,mask,start,dir,scale.length,signs,s.skyFlag,skip,bounds,pages);
}

// The static-prop caller duplicates one position/normal into all four
// lanes, including for sky recursion. No cross-ray voting is needed.
__global__ void vertexVisibility(Data s, const VertexRay *rays, int count, unsigned char *out)
{
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	if (i>=count)
		return;
	VertexRay r=rays[i];
	int result=Retry;
	if (r.direction==-1)
	{
		Vec delta=sub(r.target,r.origin);
		float length=__fsqrt_rn(dot(delta,delta));
		if (length>=1.e-12f && length<1.e12f)
		{
			Vec dir=mul(delta,reciprocal(length,s.math));
			int signs=(__float_as_uint(dir.x)>>31) | ((__float_as_uint(dir.y)>>31)<<1)
				| ((__float_as_uint(dir.z)>>31)<<2);
			if (!(invalid(dir.x) || invalid(dir.y) || invalid(dir.z)))
				result=walk<true>(s,0,0,r.origin,dir,length,signs,0,r.skip);
		}
	}
	else if (r.direction>=0 && r.direction<2*VertexSky)
	{
		Vec n=s.directions[r.direction%VertexSky];
		Vec delta=sub(add(mul(n,-s.length),r.origin),r.origin);
		float invNorm;
		result=trace<true>(0,s,0,r.origin,delta,invNorm,r.skip);
		if (result==1 && r.direction>=VertexSky)
		{
			Vec end=add(mul(mul(delta,invNorm),s.length),r.target);
			result=trace<true>(0,s,0,r.target,sub(end,r.target),invNorm,r.skip);
		}
	}
	out[i]=static_cast<unsigned char>(result);
}

// Match AddToRayStream + FlushStreamEntry. The sign bucket was chosen
// before normalization (negative zero is in the positive half). In
// particular, hitting a sky triangle does *not* pass a transfer ray.
template<bool Bounded, bool Mailbox=false>
__global__ void segments(Data s, const Vec *points, const SegmentPacket *packets,
                         int count, unsigned char *output, const int *order, const float4 *bounds,
                         const uint2 *pages=nullptr)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	int j = i >> 2;
	unsigned wave = __ballot_sync(~0u, j < count);
	if (j >= count)
		return;
	if (order)
		j = order[j];
	const SegmentPacket &p = packets[j];
	Vec start = points[p.from];
	Vec delta = sub(points[p.to[i&3]],start);
	float length = __fsqrt_rn(dot(delta,delta));
	unsigned mask = 15u << (i&28);
	int signs = (delta.x<0) | ((delta.y<0)<<1) | ((delta.z<0)<<2);
	int result = Retry;
	// Distinct patches can share the same offset endpoint. FlushStreamEntry
	// normalizes even a zero segment with ReciprocalSaturateSIMD(0) and
	// keeps that lane in all tree decisions. Do not accept a nonzero delta
	// merely because its squared length underflowed to zero.
	bool coincident = delta.x == 0 && delta.y == 0 && delta.z == 0;
	bool valid = coincident || (length>=1.e-12f && length<1.e12f);
	if (keepPacket<false>(wave, !__any_sync(mask, !valid)))
	{
		Vec dir = mul(delta,reciprocal(length,s.math));
		bool invalidDir = invalid(dir.x) || invalid(dir.y) || invalid(dir.z);
		if (keepPacket<false>(wave, !__any_sync(mask, invalidDir)))
			result = walk<false,true,Bounded,false,Mailbox>(s,wave,mask,start,dir,length,signs,0,-1,bounds,pages);
	}
	unsigned bits = __ballot_sync(mask,result != 0);
	if ((i & 3)==0)
		output[j] = result == Retry ? Retry : ((bits & mask) >> (i & 28));
}

// Match TestLine, not the transfer stream: the sign mask comes
// from the normalized directions including negative zero. If the
// SDK would split a quartet, replay it there, not as four lone rays.
__global__ void faceVisibility(Data s, const FaceRay *input, int count, unsigned char *output)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	int j = i>>2, lane = i&3;
	unsigned wave = __ballot_sync(~0u, j<count);
	if (j>=count)
		return;
	const FaceRay &p = input[j];
	Vec start = {p.x[lane],p.y[lane],p.z[lane]};
	Vec delta = sub(p.target,start);
	float length = __fsqrt_rn(dot(delta,delta));
	unsigned mask = 15u<<(i&28);
	int result = Retry;
	bool valid = length>=1.e-12f && length<1.e12f;
	if (keepPacket<false>(wave,!__any_sync(mask,!valid)))
	{
		Vec dir = mul(delta,reciprocal(length,s.math));
		int signs = (__float_as_uint(dir.x)>>31) | ((__float_as_uint(dir.y)>>31)<<1)
			| ((__float_as_uint(dir.z)>>31)<<2);
		int first = __shfl_sync(mask,signs,0,4);
		bool bad = signs!=first || invalid(dir.x) || invalid(dir.y) || invalid(dir.z);
		if (keepPacket<false>(wave,!__any_sync(mask,bad)))
			result = walk(s,wave,mask,start,dir,length,signs,0);
	}
	unsigned bits = __ballot_sync(mask,result!=0);
	if (lane==0)
		output[j] = result==Retry ? Retry : ((bits & mask)>>(i&28));
}

// A disc direction has its own length, and the CPU has already
// accepted the quartet for the entire sun. Only ambient sky tests
// per-direction normals. Both use the ordinary length for recursion.
template<bool Sun, bool Bounded=false, bool Ceiling=false, bool Mailbox=false>
__device__ __forceinline__ void traceProbe(Data s, const Probe *input, int count, int stride,
                                           unsigned char *output, const Solar *disc,
                                           const float4 *bounds, const uint2 *pages)
{
	const int directions = Sun ? Disc : Directions;
	int i = blockIdx.x*blockDim.x+threadIdx.x;
	// Ambient: a warp takes eight nearby directions at one probe.
	// The solar disc keeps its original direction-major layout.
	constexpr int group = SkyOrder::Group;
	int j = Sun ? (i>>2)/stride : ((i>>5)/stride)*group + ((i>>2)%group);
	int k = Sun ? (i>>2)%stride : (i>>5)%stride;
	unsigned wave = __ballot_sync(~0u, k < count && j < directions);
	if (k >= count || j >= directions)
		return;
	if (!Sun)
		j = s.math->order.indices[j]; // Scatter back to the original direction.
	int lane = i & 3;
	unsigned mask = 15u << (i & 28);
	const Probe &p = input[k];
	int result = Skipped;
	if (Sun || keepPacket<false>(wave, __any_sync(mask, -dot(s.directions[j],p.normal[lane]) > s.epsilon)))
	{
		Vec origin = p.position[lane];
		Vec offset = Sun ? disc[j].delta : mul(s.directions[j],-s.length);
		Vec delta = sub(add(offset,origin),origin);
		float invNorm;
		int sees = trace<false,Bounded,false,Mailbox>(wave, s, mask, origin, delta, invNorm, -1, Sun ? &disc[j].samples : nullptr,bounds,pages);
		bool follow = sees != Retry && p.recurse && __any_sync(mask, sees);
		if (keepPacket<false>(wave, follow))
		{
			Vec sky = p.skyOrigin[lane];
			Vec end = add(mul(mul(delta,invNorm),s.length),sky);
			int skySees = trace<false,Bounded,Ceiling>(wave, s, mask, sky, sub(end,sky), invNorm);
			sees = skySees == Retry ? Retry : (sees & skySees);
		}
		unsigned bits = __ballot_sync(mask, sees != 0);
		result = sees == Retry ? Retry : ((bits & mask) >> (i & 28));
	}
	if (lane == 0)
		output[k*directions+j] = static_cast<unsigned char>(result);
}

template<bool Sun, bool Bounded=false, bool Ceiling=false, bool Mailbox=false>
__global__ void visibility(Data s, const Probe *input, int count, int stride, unsigned char *output,
                           const Solar *disc, const float4 *bounds=nullptr)
{
	traceProbe<Sun,Bounded,Ceiling,Mailbox>(s,input,count,stride,output,disc,bounds,nullptr);
}

// Keep page state out of existing sky kernels. Only the primary
// trace uses pages; sky-camera recursion starts an independent ray.
template<bool Ceiling>
__global__ void localSky(Data s, const Probe *input, int count, int stride, unsigned char *output,
                         const float4 *bounds, const uint2 *pages)
{
	traceProbe<false,true,Ceiling,true>(s,input,count,stride,output,nullptr,bounds,pages);
}

// The probe length is fixed; float roundoff changes its squared length by
// only a few ULPs. Store the exact SSE answers over a bounded window and
// re-run outliers on the CPU instead of extrapolating.
static void lengths(Lengths &t, float center)
{
	memcpy(&t.middle, &center, sizeof(center));
	for (int j=0; j<=2*Radius; ++j)
	{
		unsigned u = t.middle + j - Radius;
		float f;
		memcpy(&f,&u,sizeof(f));
		__m128 sq = _mm_set1_ps(f);
		__m128 len = _mm_sqrt_ps(sq);
		__m128 r = _mm_rcp_ps(len);
		__m128 inverse = _mm_sub_ps(_mm_add_ps(r,r), _mm_mul_ps(len,_mm_mul_ps(r,r)));
		__m128 q = _mm_rsqrt_ps(sq);
		__m128 factor = _mm_sub_ps(_mm_set1_ps(3), _mm_mul_ps(sq,_mm_mul_ps(q,q)));
		__m128 invNorm = _mm_mul_ps(_mm_set1_ps(.5f), _mm_mul_ps(q,factor));
		t.lengths[j] = {_mm_cvtss_f32(len),_mm_cvtss_f32(inverse),_mm_cvtss_f32(invNorm)};
	}
}

static bool makeTables(Tables &t, float length)
{
	lengths(t.sky,length*length);
	return sse_rcp::build(t.rcp);
}

struct Request
{
	const void *input;
	int count;
	unsigned char *out;
	Request *next = nullptr;
	CONDITION_VARIABLE ready = CONDITION_VARIABLE_INIT;
	bool done = false;
};

struct Lane
{
	SegmentOrder order;
	unsigned char *in = nullptr, *hostIn = nullptr;
	unsigned char *out = nullptr, *hostOut = nullptr;
	cudaStream_t stream = nullptr;
	int limit = 0; // whole packets, fixed before publishing the context
	bool busy = false;

	cudaError_t init(int inputBytes, int outputBytes)
	{
		cudaError_t rc = cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
		if (rc == cudaSuccess) rc = cudaMalloc(&in,inputBytes);
		if (rc == cudaSuccess) rc = cudaMalloc(&out,outputBytes);
		if (rc == cudaSuccess) rc = cudaMallocHost(&hostIn,inputBytes);
		if (rc == cudaSuccess) rc = cudaMallocHost(&hostOut,outputBytes);
		return rc;
	}

	void release()
	{
		if (stream)
		{
			cudaStreamSynchronize(stream);
			cudaStreamDestroy(stream);
		}
		order.release();
		if (in) cudaFree(in);
		if (out) cudaFree(out);
		if (hostIn) cudaFreeHost(hostIn);
		if (hostOut) cudaFreeHost(hostOut);
		stream = nullptr;
		in = out = hostIn = hostOut = nullptr;
	}
};

struct Context
{
	Data data = {};
	Stats stats = {};
	SRWLOCK lock = SRWLOCK_INIT;
	Request *head = nullptr, *tail = nullptr;
	bool failed = false;
	// Dispatch only the measured specializations. The bound permits
	// removing the overflow check and stopping fully blocked segments.
	// Whole-point projection and full-record loads do not require that
	// proof but are bundled here to leave other kernels unchanged. Only
	// segments read one additional triangle ahead within the same leaf.
	bool shortTree = false;
	bool hasCeiling = false;
	bool mailbox = false;
	bool vertices = false;
	bool direct = false; // borrows Data, owns lanes and optional disc table
	const Solar *disc = nullptr;
	const Vec *points = nullptr;
	float4 *bounds = nullptr;
	uint2 *pages = nullptr;
	// A lane can combine several calls. The public per-request limits
	// are unchanged and a submission never splits an SSE packet.
	int capacity = 2 * MaxBatch, inSize = sizeof(Probe), outSize = Directions;
	// Tiny ambient batches often finish before a normal lane can
	// combine enough queued work to cover its round-trip latency.
	// Offer a few more concurrent launches, not a wait for more work.
	static constexpr int Regular = 2;
	static constexpr int Extra = 4;
	static constexpr int Small = 7;
	static_assert(Small < MaxBatch);
	Lane lanes[Regular + Extra];
	unsigned long long smallBatches = 0;
	int slots = 0;

	template<typename T, typename Src>
	bool upload(const T *&dst, const Src *src, int count)
	{
		static_assert(sizeof(T)==sizeof(Src), "device record size");
		T *p = nullptr;
		if (count <= 0 || cudaMalloc(&p, size_t(count)*sizeof(T)) != cudaSuccess)
			return false;
		dst = p;
		return cudaMemcpy(p,src,size_t(count)*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
	}
	bool uploadPages(const TriangleMailbox::Page *src, int n)
	{
		static_assert(sizeof(TriangleMailbox::Page) == sizeof(uint2) &&
		              offsetof(TriangleMailbox::Page,tag) == offsetof(uint2,y), "page layout");
		uint2 *device = nullptr;
		size_t bytes = size_t(n) * sizeof(uint2);
		cudaError_t rc = cudaMalloc(&device, bytes);
		if (rc == cudaErrorMemoryAllocation)
		{
			cudaGetLastError();
			return true; // The prefix is still a valid list; just test it in full.
		}
		if (rc != cudaSuccess)
			return false;
		pages = device;
		return cudaMemcpy(device, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
	}
	// The context owns optional boxes and local pages. A null
	// output list (indices) keeps SDK order. Return false only if
	// setup must stop. Allocate after the required buffers.
	bool prepareTraversal(const Scene &s, const Vec *origins, int count, std::unique_ptr<int[]> &indices)
	{
		if (!shortTree)
			return true;
		bool eligible = origins ? SegmentBox::eligible(s,origins,count) : SegmentBox::fits(s);
		if (!eligible)
			return true;
		static_assert(sizeof(SegmentBox) == 2*sizeof(float4) &&
		              offsetof(SegmentBox,hi) == sizeof(float4) &&
		              offsetof(SegmentBox,mailLow) == offsetof(float4,w) &&
		              offsetof(SegmentBox,mailHigh) == sizeof(float4)+offsetof(float4,w), "segment box layout");
		auto *boxes = new(std::nothrow) SegmentBox[s.nNodes]();
		if (!boxes)
			return true;
		bool ok = true;
		if (SegmentBox::build(s,boxes))
		{
			size_t bytes = size_t(s.nNodes) * sizeof(SegmentBox);
			cudaError_t rc = cudaMalloc(&bounds,bytes);
			if (rc == cudaErrorMemoryAllocation)
			{
				cudaGetLastError();
				bounds = nullptr;
			}
			else if (rc == cudaSuccess)
			{
				auto groups = TriangleMailbox::prepare(s, boxes, origins != nullptr);
				indices = std::move(groups.indices);
				ok = cudaMemcpy(bounds,boxes,bytes,cudaMemcpyHostToDevice) == cudaSuccess;
				if (ok && groups.pages)
					ok = uploadPages(groups.pages.get(), s.nNodes);
			}
			else
				ok = false;
		}
		delete[] boxes;
		return ok;
	}
	bool init(const Scene &s, const Vec *origins = nullptr, int count = 0)
	{
		if (vertices)
		{
			capacity = MaxVertexRays;
			inSize = sizeof(VertexRay);
			outSize = 1;
		}
		else if (origins)
		{
			if (!upload(points,origins,count))
				return false;
			capacity = 2 * MaxSegments;
			inSize = sizeof(SegmentPacket);
			outSize = 1;
		}
		Tables tables = {};
		if (!makeTables(tables,origins ? 1.f : s.length))
			return false;
		tables.order.init(!origins && !vertices ? s.directions : nullptr);
		int budget = s.nNodes;
		shortTree = !vertices && s.nodes && fitsStack(s, 0, 0, budget);
		hasCeiling = shortTree && !origins && tables.ceiling.build(s);
		data.mins=s.mins;
		data.maxs=s.maxs;
		data.length=s.length;
		data.epsilon=s.epsilon;
		data.skyFlag=s.skyFlag;
		// Reserve the mandatory list before any optional box allocation.
		// The context owns the buffer even if a later allocation fails.
		int *indices = nullptr;
		if (s.nIndices <= 0 || !s.indices || cudaMalloc(&indices,size_t(s.nIndices)*sizeof(int)) != cudaSuccess)
			return false;
		data.indices = indices;
		if (!(upload(data.nodes,s.nodes,s.nNodes)
		    && upload(data.triangles,s.triangles,s.nTriangles)
		    && (origins || upload(data.directions,s.directions,Directions))
		    && upload(data.math,&tables,1)))
			return false;
		std::unique_ptr<int[]> reordered;
		if (!initLanes() || !prepareTraversal(s,origins,count,reordered))
			return false;
		// Upload the chosen list once. A pageable H2D copy may return
		// after staging. Publish the scene (including borrowed views
		// for direct lights) only after all uploads have completed.
		mailbox = bool(reordered);
		const int *list = mailbox ? reordered.get() : s.indices;
		if (cudaMemcpy(indices,list,size_t(s.nIndices)*sizeof(int),cudaMemcpyHostToDevice) != cudaSuccess ||
		    cudaStreamSynchronize(nullptr) != cudaSuccess)
			return false;
		if (!vertices && !origins && !addSkyLanes())
			return false;
		if (!vertices)
			std::fprintf(stderr,"CUDA triangle reuse: %s %s.\n", origins ? "transfers" : "ambient sky",
			             mailbox ? "enabled" : "disabled");
		if (!vertices)
			std::fprintf(stderr,"CUDA local %s groups: %s.\n", origins ? "transfer" : "sky",
			             pages ? "enabled" : "disabled");
		return true;
	}
	bool borrow(const Data &scene, const Vec *delta)
	{
		direct = true;
		data = scene;
		if (!delta)
		{
			capacity = MaxFaceRays;
			inSize = sizeof(FaceRay);
			outSize = 1;
			return initLanes();
		}

		capacity = 2 * MaxSun;
		outSize = Disc;
		auto *lut = new(std::nothrow) Solar[Disc];
		if (!lut)
			return false;
		bool good = true;
		for (int i=0; i<Disc; ++i)
		{
			Vec d = delta[i];
			float sq = (d.x*d.x + d.y*d.y) + d.z*d.z;
			if (!(sq > 1.e-6f && sq < 1.e14f))
			{
				good = false;
				break;
			}
			lut[i].delta = d;
			lengths(lut[i].samples,sq);
		}
		good = good && upload(disc,lut,Disc) && cudaStreamSynchronize(nullptr)==cudaSuccess;
		delete [] lut;
		return good && initLanes();
	}

	bool initLanes()
	{
		// A second in-flight batch can overlap a copy or CPU packing
		// with a launch. The tree and sample directions remain read-only.
		for (int i=0; i<Regular; ++i)
		{
			Lane &lane = lanes[i];
			cudaError_t rc = lane.init(capacity*inSize,capacity*outSize);
			// The larger coalescing buffer is optional. All legal calls
			// still fit in one lane at the original per-request limit.
			if (!slots && !vertices && !direct && rc == cudaErrorMemoryAllocation)
			{
				cudaGetLastError();
				lane.release();
				capacity = points ? int(MaxSegments) : int(MaxBatch);
				rc = lane.init(capacity*inSize,capacity*outSize);
			}
			if (rc != cudaSuccess)
			{
				if (!slots || rc != cudaErrorMemoryAllocation)
					return false;
				cudaGetLastError();
				lane.release();
				break;
			}
			if (points && lane.order.init(capacity, lane.stream) != cudaSuccess)
				return false;
			lane.limit = capacity;
			++slots;
		}
		return true;
	}

	// Ambient only, after the scene and both normal lanes. Never take
	// space for extra streams if we already fell back to smaller buffers.
	bool addSkyLanes()
	{
		if (slots != Regular || capacity < 2 * MaxBatch)
			return true;
		while (slots < Regular + Extra)
		{
			Lane &lane = lanes[slots];
			cudaError_t rc = lane.init(Small*inSize,Small*outSize);
			if (rc == cudaErrorMemoryAllocation)
			{
				cudaGetLastError();
				lane.release();
				break;
			}
			if (rc != cudaSuccess)
				return false;
			lane.limit = Small;
			++slots;
		}
		return true;
	}

	~Context()
	{
		for (Lane &lane : lanes)
			lane.release();
		if (disc) cudaFree((void *)disc);
		if (direct) return;
		if (pages) cudaFree(pages);
		if (bounds) cudaFree(bounds);
		if (points) cudaFree((void *)points);
		if (data.nodes) cudaFree((void *)data.nodes);
		if (data.triangles) cudaFree((void *)data.triangles);
		if (data.indices) cudaFree((void *)data.indices);
		if (data.directions) cudaFree((void *)data.directions);
		if (data.math) cudaFree((void *)data.math);
	}
	bool execute(Lane &lane, int count)
	{
		if (cudaMemcpyAsync(lane.in,lane.hostIn,count*inSize,cudaMemcpyHostToDevice,lane.stream)!=cudaSuccess)
			return false;
		if (disc)
		{
			int stride = (count+7)&~7;
			visibility<true><<<(Disc*stride*4+127)/128,128,0,lane.stream>>>(data,
				reinterpret_cast<const Probe *>(lane.in),count,stride,lane.out,disc);
		}
		else if (direct)
			faceVisibility<<<(count*4+127)/128,128,0,lane.stream>>>(data,
				reinterpret_cast<const FaceRay *>(lane.in),count,lane.out);
		else if (vertices)
			vertexVisibility<<<(count+127)/128,128,0,lane.stream>>>(data,
				reinterpret_cast<const VertexRay *>(lane.in),count,lane.out);
		else if (points)
		{
			auto packets = reinterpret_cast<const SegmentPacket *>(lane.in);
			const int *order;
			if (!lane.order.prepare(points, packets, count, lane.stream, order))
				return false;
			int blocks = (count*4+127)/128;
			if (mailbox)
				segments<true,true><<<blocks,128,0,lane.stream>>>(data,points,packets,count,lane.out,order,bounds,pages);
			else if (shortTree)
				segments<true><<<blocks,128,0,lane.stream>>>(data,points,packets,count,lane.out,order,bounds);
			else
				segments<false><<<blocks,128,0,lane.stream>>>(data,points,packets,count,lane.out,order,bounds);
		}
		else
		{
			int stride = (count+7)&~7;
			auto probes = reinterpret_cast<const Probe *>(lane.in);
			int blocks = (Directions*stride*4+127)/128;
			if (pages && hasCeiling)
				localSky<true><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,bounds,pages);
			else if (pages)
				localSky<false><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,bounds,pages);
			else if (mailbox && hasCeiling)
				visibility<false,true,true,true><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,nullptr,bounds);
			else if (mailbox)
				visibility<false,true,false,true><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,nullptr,bounds);
			else if (hasCeiling)
				visibility<false,true,true><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,nullptr,bounds);
			else if (shortTree)
				visibility<false,true><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,nullptr,bounds);
			else
				visibility<false,false><<<blocks,128,0,lane.stream>>>(data,probes,count,stride,lane.out,nullptr);
		}
		return cudaGetLastError()==cudaSuccess
		    && cudaMemcpyAsync(lane.hostOut,lane.out,count*outSize,cudaMemcpyDeviceToHost,lane.stream)==cudaSuccess
		    && cudaStreamSynchronize(lane.stream)==cudaSuccess;
	}

	// Prefer the normal lanes for coalescing. Only the FIFO head
	// can claim a lane: a later small call never bypasses a large one.
	Lane *available(int count)
	{
		for (int i=0; i<slots; ++i)
			if (!lanes[i].busy && count <= lanes[i].limit)
				return &lanes[i];
		return nullptr;
	}

	// A request's stack storage stays alive until its driver signals it.
	// Only queued requests are reachable from head. Never release another
	// driver's in-flight requests if one of the streams fails.
	bool submit(Request &r)
	{
		AcquireSRWLockExclusive(&lock);
		if (failed)
		{
			ReleaseSRWLockExclusive(&lock);
			return false;
		}
		if (tail) tail->next = &r;
		else head = &r;
		tail = &r;
		Lane *lane = nullptr;
		while (!r.done && (head != &r || !(lane = available(r.count))))
			SleepConditionVariableSRW(&r.ready,&lock,INFINITE,0);
		if (!r.done)
		{
			lane->busy = true;
			int n=0;
			Request *last = nullptr;
			while (head && n+head->count<=lane->limit)
			{
				n+=head->count;
				last=head;
				head=head->next;
			}
			// available() required room for the entire first request.
			// The exports cap every request at a normal lane's limit.
			last->next = nullptr;
			if (!head) tail=nullptr;
			else if (available(head->count)) WakeConditionVariable(&head->ready);
			ReleaseSRWLockExclusive(&lock);

			int i=0;
			for (Request *q=&r; q; q=q->next)
			{
				memcpy(lane->hostIn+i*inSize,q->input,q->count*inSize);
				i+=q->count;
			}
			bool ok=execute(*lane,n);
			if (ok)
			{
				i=0;
				for (Request *q=&r; q; q=q->next)
				{
					memcpy(q->out,lane->hostOut+i*outSize,q->count*outSize);
					i+=q->count;
				}
			}
			AcquireSRWLockExclusive(&lock);
			lane->busy = false;
			if (lane->limit == Small)
				++smallBatches;
			++stats.batches;
			stats.packets += n;
			if (!ok)
			{
				failed = true;
				// Finish this list and cancel the queue. A different
				// driver still owns any other detached list and will
				// observe failed before allowing those callers to return.
				last->next = head;
				head = tail = nullptr;
			}
			for (Request *q=&r; q; q=q->next)
			{
				q->done=true;
				if (q!=&r) WakeConditionVariable(&q->ready);
			}
			if (head) WakeConditionVariable(&head->ready);
		}
		bool ok=!failed;
		ReleaseSRWLockExclusive(&lock);
		return ok;
	}
};
} // namespace sky

extern "C" __declspec(dllexport) void *CreateSkyV1(const sky::Scene *scene)
{
	auto *c = new(std::nothrow) sky::Context;
	if (c && c->init(*scene)) return c;
	delete c;
	return nullptr;
}
extern "C" __declspec(dllexport) int TraceSkyV2(void *handle, const sky::Probe *probe, int count, unsigned char *out)
{
	if (count <= 0 || count > sky::MaxBatch) return 0;
	sky::Request r;
	r.count=count;
	r.input=probe;
	r.out=out;
	return static_cast<sky::Context *>(handle)->submit(r);
}
extern "C" __declspec(dllexport) int DestroySkyV1(void *handle, sky::Stats *stats)
{
	auto *c = static_cast<sky::Context *>(handle);
	*stats=c->stats;
	if (!c->direct && !c->vertices && !c->points && stats->batches)
		std::fprintf(stderr,"CUDA sky queue: %d extra streams; %llu of %llu batches on extra streams.\n",
		             c->slots > sky::Context::Regular ? c->slots - sky::Context::Regular : 0,
		             c->smallBatches,stats->batches);
	bool ok=!c->failed;
	delete c;
	return ok;
}

extern "C" __declspec(dllexport) void *CreateSegmentsV1(const sky::Scene *scene, const sky::Vec *points, int count)
{
	if (!points || count<=0) return nullptr;
	auto *c = new(std::nothrow) sky::Context;
	if (c && c->init(*scene,points,count)) return c;
	delete c;
	return nullptr;
}

extern "C" __declspec(dllexport) int TraceSegmentsV1(void *handle, const sky::SegmentPacket *packets, int count, unsigned char *out)
{
	if (count<=0 || count>sky::MaxSegments) return 0;
	sky::Request r;
	r.count=count;
	r.input=packets;
	r.out=out;
	return static_cast<sky::Context *>(handle)->submit(r);
}

extern "C" __declspec(dllexport) void *CreateVertexRaysV1(const sky::Scene *scene)
{
	auto *c=new(std::nothrow) sky::Context;
	if (c)
	{
		c->vertices=true;
		if (c->init(*scene))
			return c;
		delete c;
	}
	return nullptr;
}

extern "C" __declspec(dllexport) int TraceVertexRaysV1(void *handle, const sky::VertexRay *rays,
	int count, unsigned char *out)
{
	if (count<=0 || count>sky::MaxVertexRays)
		return 0;
	sky::Request r;
	r.count=count;
	r.input=rays;
	r.out=out;
	return static_cast<sky::Context *>(handle)->submit(r);
}

extern "C" __declspec(dllexport) void *CreateDirectV1(void *handle, const sky::Vec *delta)
{
	auto *parent = static_cast<sky::Context *>(handle);
	if (!parent || parent->vertices || parent->points || parent->direct)
		return nullptr;
	auto *c = new(std::nothrow) sky::Context;
	if (c && c->borrow(parent->data,delta))
		return c;
	delete c;
	// Optional queue allocation must not poison the parent sky launch.
	cudaGetLastError();
	return nullptr;
}

extern "C" __declspec(dllexport) int TraceFaceRaysV1(void *handle, const sky::FaceRay *rays,
	int count, unsigned char *out)
{
	auto *c = static_cast<sky::Context *>(handle);
	if (!c || !c->direct || c->disc || !rays || !out || count<=0 || count>sky::MaxFaceRays)
		return 0;
	sky::Request r;
	r.count=count;
	r.input=rays;
	r.out=out;
	return c->submit(r);
}

extern "C" __declspec(dllexport) int TraceSunV1(void *handle, const sky::Probe *rays,
	int count, unsigned char *out)
{
	auto *c = static_cast<sky::Context *>(handle);
	if (!c || !c->disc || !rays || !out || count<=0 || count>sky::MaxSun)
		return 0;
	sky::Request r;
	r.count=count;
	r.input=rays;
	r.out=out;
	return c->submit(r);
}
