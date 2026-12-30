#pragma once
#include "flow.h"
namespace portal_flow
{
using U = unsigned;
constexpr U ALL = ~0u;
constexpr int FIXED = 12;
#define DEV __device__ __forceinline__
DEV int lane()
{
	return threadIdx.x & 31;
}
DEV U ballot(bool b)
{
	return __ballot_sync(ALL, b);
}
DEV int pick(int x, int i)
{
	return __shfl_sync(ALL, x, i);
}
DEV V pick(V v, int i)
{
	return {__shfl_sync(ALL, v.x, i), __shfl_sync(ALL, v.y, i), __shfl_sync(ALL, v.z, i)};
}
DEV V neg(V a)
{
	return {-a.x, -a.y, -a.z};
}
DEV V sub(V a, V b)
{
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}
DEV V mul(V a, float t)
{
	return {a.x * t, a.y * t, a.z * t};
}
DEV V cross(V a, V b)
{
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
DEV float dot(V a, V b)
{
	return (a.x * b.x + a.y * b.y) + a.z * b.z;
}
DEV float dist(V a, Plane p)
{
	return dot(a, p.n) - p.d;
}
DEV Plane invert(Plane a)
{
	return {neg(a.n), -a.d};
}
// 0.01f is strictly below the SDK double constant. Next float is strictly above.
DEV bool positive(float d)
{
	return d > 0.01f;
}
DEV bool negative(float d)
{
	return d < -0.01f;
}
DEV float mid(float x, float y, float n, float d, float t)
{
	return n == 1.f ? d : n == -1.f ? -d : x + t * (y - x);
}
// A distributed polygon: each lane holds exactly one vertex. Count is warp-uniform.
// Original polygons can have more than 12 vertices; a clipped result never can.
struct Poly
{
	V v;
	int n;
};
struct Shape
{
	V v[FIXED];
	int n;
};
DEV Poly load(const Shape &s, const Map &m, int original)
{
	int n = s.n;
	V v = {};
	if (lane() < n)
		v = n > FIXED ? m.vertices[m.portals[original].start + lane()] : s.v[lane()];
	return {v, n};
}
DEV Poly original(const Map &m, int id)
{
	const Portal &p = m.portals[id];
	V v = {};
	if (lane() < p.count)
		v = m.vertices[p.start + lane()];
	return {v, p.count};
}
DEV void save(Shape &s, const Poly &p)
{
	if (lane() == 0)
		s.n = p.n;
	if (p.n <= FIXED && lane() < p.n)
		s.v[lane()] = p.v;
}
DEV bool chop(Poly &w, Plane split, V *tmp)
{
	int l = lane();
	float d = dist(w.v, split);
	U back = ballot(l < w.n && negative(d));
	if (!back)
		return true;
	U front = ballot(l < w.n && positive(d));
	if (!front)
		return false;
	U keep = ((1u << w.n) - 1u) & ~back;
	U cut = (front & ((back >> 1) | (back << (w.n - 1)))) | (back & ((front >> 1) | (front << (w.n - 1))));
	int total = __popc(keep) + __popc(cut);
	// SDK checks the limit even before an iteration that would append nothing.
	if (total > FIXED || (total == FIXED && !((keep | cut) & (1u << (w.n - 1)))))
		return true;
	U below = (1u << l) - 1u;
	int pos = __popc(keep & below) + __popc(cut & below);
	int j = (l + 1 == w.n) ? 0 : l + 1;
	V q = pick(w.v, j);
	float e = __shfl_sync(ALL, d, j);
	if (keep & (1u << l))
		tmp[pos++] = w.v;
	if (cut & (1u << l))
	{
		float t = d / (d - e);
		V v = w.v, n = split.n;
		tmp[pos] = {mid(v.x, q.x, n.x, split.d, t), mid(v.y, q.y, n.y, split.d, t),
					mid(v.z, q.z, n.z, split.d, t)};
	}
	__syncwarp();
	w.n = total;
	if (l < total)
		w.v = tmp[l];
	__syncwarp();
	return true;
}
// Peel k=0 to avoid loop setup when the first test settles the warp.
// Keep its index and sign rule in sync with the loop below. Only
// undecided lanes need a result, but all lanes must shuffle and vote.
DEV bool oriented(Poly a, int i, int next, bool valid, Plane &p)
{
	// The closing edge joins the last vertex to vertex zero.
	int first = next == 0 ? 1 : (i == 0 ? 2 : 0);
	float d = dist(pick(a.v, first), p);
	bool found = negative(d) || positive(d);
	if (positive(d))
		p = invert(p);

	if (__any_sync(ALL, valid && !found))
	{
		#pragma unroll 2
		for (int k = 1; k < a.n - 2; ++k)
		{
			int index = next == 0 ? k + 1 : (k < i ? k : k + 2);
			d = dist(pick(a.v, index), p);
			if (!found && (negative(d) || positive(d)))
			{
				if (positive(d))
					p = invert(p);
				found = true;
			}
			if (!__any_sync(ALL, valid && !found))
				break;
		}
	}
	return valid && found;
}

// One lane per (source edge, pass vertex) pair. Chops remain sequential in
// ascending CPU loop order, even when more than one plane qualifies per edge.
DEV bool separate(Poly a, Poly b, Poly &w, bool flip, V *tmp)
{
	int l = lane();
	for (int part = 0; part < a.n * b.n; part += 32)
	{
		int ij = part + l;
		int i = unsigned(ij) / unsigned(b.n); // ij >= 0, b.n > 0: avoid signed division.
		int j = ij - i * b.n, next = (i + 1 == a.n) ? 0 : i + 1;
		V start = pick(a.v, i);
		V through = pick(b.v, j);
		V normal = cross(sub(pick(a.v, next), start), sub(through, start));
		float len = dot(normal, normal);
		bool ok = i < a.n && positive(len);
		// A qualifying length squared exceeds 0.01, so no positive
		// subnormals reach this correctly rounded reciprocal square root.
		normal = mul(normal, __frsqrt_rn(ok ? len : 1.f));
		Plane p = {normal, dot(through, normal)};
		ok = oriented(a, i, next, ok, p);
		bool ahead = false;
		#pragma unroll 2
		for (int k = 0; k < b.n - 1; ++k)
		{
			int index = k < j ? k : k + 1;
			float d = dist(pick(b.v, index), p);
			ok &= !negative(d);
			ahead |= positive(d);
		}
		if (flip)
			p = invert(p);
		U good = ballot(ok && ahead);
		while (good)
		{
			int k = __ffs(good) - 1;
			Plane plane = {pick(p.n, k), __shfl_sync(ALL, p.d, k)};
			if (!chop(w, plane, tmp))
				return false;
			good &= good - 1;
		}
	}
	return true;
}
DEV bool clip(const Map &m, int base, int prev, int id, const Shape &source, const Shape &pass, Poly &src,
			  Poly &target, V *tmp)
{
	const Portal &p = m.portals[id], &s = m.portals[base];
	float d = dist(p.origin, s.pl);
	if (d < -p.radius)
		return false;
	target = original(m, id);
	if (!(d > p.radius) && !chop(target, s.pl, tmp))
		return false;
	float e = dist(s.origin, p.pl);
	if (e > s.radius)
		return false;
	src = (prev < 0) ? original(m, base) : load(source, m, base);
	if (!(e < -s.radius) && !chop(src, invert(p.pl), tmp))
		return false;
	if (prev < 0)
		return true;
	Poly entry = load(pass, m, prev);
	return separate(src, entry, target, false, tmp) && separate(entry, src, target, true, tmp);
}
} // namespace portal_flow
