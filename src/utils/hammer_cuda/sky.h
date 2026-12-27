#pragma once

// No CUDA types on the VRAD side. A request is the SDK's four positions,
// not four unrelated rays: kd-tree traversal and sky recursion are packet-wide.
namespace sky
{
enum { Directions = 162 * 16, Chunk = 32, Retry = 16, Skipped = 32 };

struct Vec { float x, y, z; };
struct Probe
{
	Vec position[4], normal[4], skyOrigin[4];
	int recurse;
};
struct Node
{
	int children;
	union { float split; int count; };
};
struct Triangle
{
	Vec normal;
	float dist;
	int id;
	float edge[6];
	unsigned char c0, c1, flags, pad;
};
struct Scene
{
	Vec mins, maxs;
	float length, epsilon;
	int skyFlag;
	const Vec *directions;
	int nNodes, nIndices, nTriangles;
	const Node *nodes;
	const int *indices;
	const Triangle *triangles;
};
struct Stats
{
	unsigned long long batches, packets;
};
typedef void *(*Create)(const Scene *);
typedef int (*Trace)(void *, const Probe *, int, unsigned char *);
typedef int (*Destroy)(void *, Stats *);
} // namespace sky
