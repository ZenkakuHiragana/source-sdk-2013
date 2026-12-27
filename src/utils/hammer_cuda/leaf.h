#pragma once

// Leaf lighting uses the BSP and lightmap rectangles, NOT the opaque
// triangle tree used by direct lighting. All values are in world space.
namespace leafgpu
{
enum { Directions = 162, MaxSamples = 128, MaxRays = Directions*MaxSamples, InlineLeaves = 4, MaxDispLeaves = 128 };
enum { Miss = -1, Retry = -2 };
enum { Sky = 1, DetailInLastLeaf = 2 };
struct Vec { float x, y, z; };
struct Node
{
	Vec normal;
	float distance;
	int axis, child[2], first, count;
};
struct Leaf { int first, count, firstBox, boxes; };
struct Box { Vec mins, maxs; int id; };
struct Face
{
	Vec normal;
	float distance;
	Vec s;
	float sOffset;
	Vec t;
	float tOffset;
	int mins[2], size[2];
	int firstEdge, edges;
};
struct Hit
{
	int face;
	float fraction, s, t;
	unsigned short flags, count;
	unsigned short leaves[InlineLeaves];
	int spill;
};
// Only rays crossing more than InlineLeaves displacement leaves reserve
// a slot. There can be at most one spill per ray in the batch.
struct Trail { unsigned short leaves[MaxDispLeaves-InlineLeaves]; };
struct Batch
{
	int used;
	Hit hits[MaxRays];
	Trail trails[MaxRays];
};
struct Scene
{
	const Node *nodes;
	const Leaf *leaves;
	const Face *faces;
	const int *indices;
	const Vec *edges, *offsets;
	const Box *boxes;
	int nodeCount, leafCount, faceCount, indexCount, edgeCount, boxCount;
};
typedef void *(*Create)(const Scene *);
typedef int (*Trace)(void *, const Vec *, int, Batch *);
typedef void (*Destroy)(void *);
}
