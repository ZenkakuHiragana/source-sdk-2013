#pragma once
namespace portal_flow
{
struct V
{
	float x, y, z;
};
struct Plane
{
	V n;
	float d;
};
struct Portal
{
	Plane pl;
	V origin;
	float radius;
	int start, count, target, rank;
};
struct Map
{
	int n, leaves, words;
	const Portal *portals;
	const V *vertices;
	const int *start, *edges, *sorted;
	const unsigned *flood;
};
struct Stats
{
	int batches, overflow, replay, largest;
	long long jobs, work;
};
using Progress = void (*)(int, int);
using Run = int (*)(Map, unsigned *, Stats *, Progress);
} // namespace portal_flow
