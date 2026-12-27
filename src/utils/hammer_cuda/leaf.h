#pragma once

// Leaf lighting uses the BSP and lightmap rectangles, NOT the opaque
// triangle tree used by direct lighting. All values are in world space.
namespace leafgpu
{
enum { Directions = 162, MaxSamples = 128, MaxRays = Directions*MaxSamples };
// Vertex lighting uses the SDK fast sequence, not the axial leaf
// directions. Keep the same fixed ray budget for both jobs.
enum { VertexDirections = Directions/4, MaxVertices = 512 };
static_assert(MaxVertices*VertexDirections <= MaxRays, "vertex capacity");
enum { Miss = -1, Retry = -2, BackFacing = -3 };
enum { Sky = 1, Visit = 2, NeedMore = 4 };
struct Vec { float x, y, z; };
struct Sample { Vec point, normal; };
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
struct Bounds { Vec mins, maxs; };
struct Terrain { int face, firstBound, nodes, firstTriangle; };
struct TerrainVertex { Vec pos; float s, t; };
struct TerrainTriangle { TerrainVertex a, b, c; };

struct Impact { int face; float fraction, s, t; };
struct Hit
{
	Impact surface;
	// In vertex mode the first leaf hit is conditional on the fraction
	// carried from the preceding direction. Keep a node alternative.
	Impact first;
	int flags;
};
struct Batch { Hit hits[MaxRays]; };
static_assert(sizeof(Hit)==36, "host/device BSP result layout");
struct Scene
{
	const Node *nodes;
	const Leaf *leaves;
	const Face *faces;
	const int *indices;
	const Vec *edges, *offsets;
	const Box *boxes;
	const Terrain *terrain;
	const Bounds *bounds;
	const TerrainTriangle *triangles;
	int nodeCount, leafCount, faceCount, indexCount, edgeCount, boxCount;
	int terrainCount, boundCount, triangleCount;
};
typedef void *(*Create)(const Scene *);
typedef int (*Trace)(void *, const Sample *, int, Batch *);
typedef void (*Destroy)(void *);
}
