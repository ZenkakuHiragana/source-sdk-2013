// Independent SDK packet decisions inside a warp: arrivals at different
// depths, Retry, recursion, exits, leaf bounds and tied hits. See README.md for the build command.
#include "module.h"
#include "sky.h"
#include "sky_ceiling.h"
#include "triangle_mailbox.h"
#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace
{
using namespace sky;

bool Segments(HMODULE dll, const Scene &scene, Destroy destroy, unsigned char deepRayExpected)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll, "TraceSegmentsV1"));
	if (!create || !trace)
		return false;

	// This synthetic far leaf lists a triangle before the x=25 split.
	// A long lane makes all lanes test it, even a short one ending at
	// 24.75. With only short lanes that leaf is not visited at all.
	const Vec points[] = {{0.5f, 0, 0},	 {1.5f, 0, 0}, {21, 0, 0}, {24, 0, 0}, {24.75f, 0, 0},
						  {25.5f, 0, 0}, {28, 0, 0},   {38, 0, 0}, {40, 0, 0}, {28, 1.e-25f, 0}};
	const SegmentPacket cases[] = {{0, {6, 6, 6, 6}}, {1, {6, 6, 6, 6}}, {2, {3, 4, 6, 4}}, {2, {3, 4, 4, 3}},
								   {5, {6, 6, 6, 6}}, {7, {8, 8, 8, 8}}, {6, {9, 6, 6, 6}}, {2, {6, 3, 6, 3}}};
	const unsigned char answers[] = {deepRayExpected, 0, 1, 15, 15, 15, Retry, 10};
	void *ctx = create(&scene, points, int(sizeof(points) / sizeof(*points)));
	if (!ctx)
		return false;
	bool ok = true;
	for (int n = 1; n <= 65 && ok; ++n)
	{
		SegmentPacket packets[65];
		unsigned char out[66];
		std::memset(out, 0xff, sizeof(out));
		for (int j = 0; j < n; ++j)
			packets[j] = cases[(j + n) % 8];
		ok = trace(ctx, packets, n, out) && out[n] == 0xff;
		for (int j = 0; j < n && ok; ++j)
		{
			if (out[j] != answers[(j + n) % 8])
			{
				std::fprintf(stderr, "Segment %d/%d expected %d, got %d.\n", j, n, answers[(j + n) % 8], out[j]);
				ok = false;
			}
		}
	}
	Stats stats = {};
	return destroy(ctx, &stats) && ok && stats.packets == 65 * 66 / 2;
}

// Exercise both sides of the optional scheduling threshold, a partial
// warp, and the largest public request. The plane at x=24.5 cuts all
// long segments but no short ones. Vary the direction bins independently
// of the expected bit mask, without changing signs inside a quartet.
bool LargeSegments(HMODULE dll, Scene scene, Destroy destroy)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll, "TraceSegmentsV1"));
	if (!create || !trace)
		return false;
	Node nodes[3] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = 24.f;
	nodes[1].children = nodes[2].children = 3;
	nodes[1].count = nodes[2].count = 1;
	scene.nodes = nodes;
	scene.nNodes = 3;
	Vec points[] = {{21,0,0},{22,0.6f,0},{27,0.6f,0},{22,0,0.6f},{27,0,0.6f},
		{28,0,0},{27,-0.6f,0},{22,-0.6f,0},{27,0,-0.6f},{22,0,-0.6f}};
	void *ctx = create(&scene, points, 10);
	if (!ctx)
		return false;
	bool ok = true;
	Stats stats = {};
	std::vector<SegmentPacket> packets(MaxSegments);
	std::vector<unsigned char> out(MaxSegments + 1), expected(MaxSegments);
	unsigned total = 0;
	for (int n : {32767, 32768, 32769, int(MaxSegments)})
	{
		for (int i = 0; i < n; ++i)
		{
			int from = (i & 1) ? 5 : 0;
			int offset = from + 1 + (i & 2);
			expected[i] = static_cast<unsigned char>(((i / 4) * 11 + i % 4 + n) & 15);
			packets[i].from = from;
			for (int lane = 0; lane < 4; ++lane)
				packets[i].to[lane] = offset + ((expected[i] >> lane & 1) == 0);
		}
		std::memset(out.data(), 0xff, out.size());
		total += n;
		if (!trace(ctx, packets.data(), n, out.data()) || out[n] != 0xff ||
			std::memcmp(out.data(), expected.data(), n))
		{
			std::fprintf(stderr, "Large segment masks failed at size %d.\n", n);
			ok = false;
			break;
		}
	}
	return destroy(ctx, &stats) && ok && stats.packets == total;
}

// Lane 0 stops at the near plane. Lane 1 misses that small triangle
// and reaches the far blocker. Lane 2 ends before it. A hit exactly
// at lane 3's endpoint is not a blocker. Stopping on ANY hit would
// leave lane 1 incorrectly visible (14 instead of 12).
bool SplitBlockers(HMODULE dll, Scene scene, Destroy destroy)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll, "TraceSegmentsV1"));
	if (!create || !trace)
		return false;
	Node nodes[3] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = 23.5f;
	nodes[1].children = 3;
	nodes[2].children = (1 << 2) | 3;
	nodes[1].count = nodes[2].count = 1;
	const Triangle planes[] = {
		{{1,0,0},22.f,6,{0.5f,0,0.75f,0,0.125f,0.125f},1,2,0,0},
		{{1,0,0},24.5f,7,{0.25f,0,0.25f,0,0.25f,0.25f},1,2,0,0}
	};
	int indices[] = {0,1};
	scene.nNodes = 3;
	scene.nodes = nodes;
	scene.nTriangles = scene.nIndices = 2;
	scene.indices = indices;
	scene.triangles = planes;
	const Vec points[] = {{21,0,0},{26,0,0},{26,2,0},{23,1,0},{22,0,0}};
	void *ctx = create(&scene, points, 5);
	if (!ctx)
		return false;
	const SegmentPacket cases[] = {{0,{1,2,3,4}}, {0,{1,1,1,1}}, {0,{3,3,4,4}}, {0,{2,2,1,2}}};
	unsigned char masks[5] = {};
	const unsigned char want[] = {12,0,15,0,0};
	Stats stats = {};
	bool ok = trace(ctx,cases,4,masks) && std::memcmp(masks,want,sizeof(want)) == 0;
	if (!ok)
		std::fprintf(stderr, "Split blocker mismatch: %u %u %u %u.\n",masks[0],masks[1],masks[2],masks[3]);
	return destroy(ctx,&stats) && ok && stats.packets == 4;
}

bool ProjectionBounds()
{
	Node node = {};
	node.children = 3;
	node.count = 1;
	int index = 0;
	Triangle t = {};
	SegmentBox box = {};
	Scene scene = {};
	scene.nNodes = scene.nIndices = scene.nTriangles = 1;
	scene.nodes = &node;
	scene.indices = &index;
	scene.triangles = &t;
	Vec points[] = {{0,0,0},{32768,-32768,0}};
	if (!SegmentBox::eligible(scene,points,2))
		return false;
	points[1].z = -32769;
	if (SegmentBox::eligible(scene,points,2))
		return false;
	points[1].z = 0;
	scene.nNodes = (1 << 20) + 1;
	if (SegmentBox::eligible(scene,points,2))
		return false;
	scene.nNodes = 1;
	scene.nIndices = (1 << 22) + 1;
	if (SegmentBox::eligible(scene,points,2))
		return false;
	scene.nIndices = 1;

	// Check the shared budget before using the single-element arrays.
	Scene limits = scene;
	limits.nNodes = limits.nTriangles = 1 << 20;
	limits.nIndices = 1 << 22;
	if (!SegmentBox::fits(limits))
		return false;
	++limits.nTriangles;
	if (SegmentBox::fits(limits))
		return false;
	limits = scene;
	limits.nNodes = 0;
	if (SegmentBox::fits(limits))
		return false;

	// The optional index refuses excessive scratch before reading
	// any triangle from the single-element input.
	scene.nTriangles = (1 << 20) + 1;
	if (SegmentBox::build(scene,&box))
		return false;
	scene.nTriangles = 1;

	// Invert the ZX projection. The accepted point (3,1,2)
	// lies on .5*x + .25*y + z = 3.75.
	t = {{.5f,.25f,1.f},3.75f,8,{.125f,0,.125f,0,.125f,0},2,0,0,0};
	if (!SegmentBox::build(scene,&box))
		return false;
	const float point[] = {3,1,2};
	for (int k = 0; k < 3; ++k)
		if (!(box.lo[k] <= point[k] && point[k] <= box.hi[k]))
			return false;

	// Neither the cached triangle id nor the leaf range may
	// escape the input. Two legal lists can exceed the total budget.
	index = 1;
	if (SegmentBox::build(scene,&box))
		return false;
	index = 0;
	node.count = 2;
	if (SegmentBox::build(scene,&box))
		return false;
	node.count = 1;
	Node nodes[] = {{1<<2},node,node};
	scene.nodes = nodes;
	scene.nNodes = 3;
	SegmentBox boxes[3] = {};
	if (SegmentBox::build(scene,boxes))
		return false;
	scene.nodes = &node;
	scene.nNodes = 1;

	Triangle good = t;
	t.normal = {};
	if (!SegmentBox::build(scene,&box))
		return false;
	for (int k = 0; k < 3; ++k)
		if (!(box.lo[k] > box.hi[k]))
			return false;
	t = good;
	auto full = [&]() {
		if (!SegmentBox::build(scene,&box))
			return false;
		for (int k = 0; k < 3; ++k)
			if (!(box.lo[k] <= -524288 && box.hi[k] >= 524288))
				return false;
		return true;
	};
	for (float invalid : {std::numeric_limits<float>::denorm_min(),
	                      std::numeric_limits<float>::infinity(), 1.e-9f, 1.e6f})
	{
		t.edge[0] = invalid;
		if (!full())
			return false;
	}
	t = good;
	t.c0 = 3;
	if (!full())
		return false;
	t = good;
	t.normal.y = 3;
	if (!full())
		return false;
	t = good;

	// Singular projected edges can still accept points. They must not
	// be treated as an empty box, even when the two edges coincide.
	t.edge[3] = t.edge[0];
	t.edge[4] = t.edge[1];
	return full();
}

// The long diagonal is blocked at x=2, but only its vote visits
// the last leaf. That leaf lists a triangle *before* its split.
// Lane 1 needs this triangle even though it already hit x=7 beyond
// its endpoint. Two intervening empty branches can be skipped.
bool PendingSegments(HMODULE dll, Destroy destroy)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll, "TraceSegmentsV1"));
	if (!create || !trace)
		return false;

	Node nodes[7] = {};
	for (int i = 0; i < 3; ++i)
	{
		Node &node = nodes[i ? i*2-1 : 0];
		node.children = (2*i+1) << 2;
		node.split = float(30-10*i);
		nodes[2*i+2].children = 3;
	}
	nodes[5].children = 3;
	nodes[5].count = 2;
	nodes[2].children = (2 << 2) | 3;
	nodes[2].count = 1;
	Triangle planes[] = {
		{{1,0,0},2.f,6,{.5f,0,-.75f,0,.125f,.25f},1,2,0,0},
		{{1,0,0},7.f,7,{.125f,0,.25f,0,.125f,.25f},1,2,0,0},
		{{1,0,0},4.f,8,{.125f,0,.25f,0,.125f,.25f},1,2,0,0}
	};
	int indices[] = {0,1,2};
	Scene scene = {{-1,-1,-1},{50,50,1},0,0,0,nullptr,7,3,3,nodes,indices,planes};
	SegmentBox boxes[7] = {};
	if (!SegmentBox::build(scene,boxes) || boxes[2].lo[0] > 4 || boxes[2].hi[0] < 4 ||
	    boxes[2].hi[0] >= 30 || boxes[4].lo[0] <= boxes[4].hi[0])
	{
		std::fprintf(stderr,"Pending segment bounds failed.\n");
		return false;
	}

	const Vec points[] = {{0,0,0},{40,40,0},{6,0,0},{4,0,0},{3,0,0}};
	const SegmentPacket cases[] = {{0,{1,2,3,4}}, {0,{2,2,3,4}}, {0,{1,1,1,1}}, {0,{2,1,4,2}}};
	// Lane 0 is bit 0. With the diagonal, only endpoints at
	// x=3 or exactly x=4 remain open. Without it all four pass.
	const unsigned char want[] = {12,15,0,4};
	unsigned char masks[4] = {};
	void *ctx = create(&scene,points,5);
	if (!ctx)
		return false;
	bool ok = trace(ctx,cases,4,masks) && std::memcmp(masks,want,sizeof(want)) == 0;
	if (!ok)
		std::fprintf(stderr,"Pending masks: expected 12 15 0 4, got %u %u %u %u.\n",
		             masks[0],masks[1],masks[2],masks[3]);
	Stats stats = {};
	return destroy(ctx,&stats) && ok && stats.packets == 4;
}

bool Direct(HMODULE dll, void *parent, Destroy destroy, unsigned char deepRayExpected)
{
	auto create = reinterpret_cast<CreateDirect>(GetProcAddress(dll,"CreateDirectV1"));
	auto local = reinterpret_cast<TraceFace>(GetProcAddress(dll,"TraceFaceRaysV1"));
	auto sun = reinterpret_cast<TraceSun>(GetProcAddress(dll,"TraceSunV1"));
	if (!create || !local || !sun)
		return false;
	Vec offsets[Disc] = {};
	for (int i=0; i<Disc; ++i)
		offsets[i].x = float(32+i);
	FaceRay packets[33] = {};
	Probe probes[33] = {};
	for (int i=0; i<33; ++i)
	{
		packets[i].target.x = 38;
		for (int lane=0; lane<4; ++lane)
		{
			float x = i%5==0 ? 0.5f : i%5==1 ? 21.f : i%5==2 && !(lane&1) ? 21.f : 25.5f;
			probes[i].position[lane].x = x;
			probes[i].recurse = i%5==3;
			probes[i].skyOrigin[lane].x = 21;
			packets[i].x[lane] = i%5==3 && !lane ? 39.f : i%5==4 ? 38.f : x;
		}
	}
	// Cases 3 and 4: mixed direction signs and zero-length local
	// segments retry. Sun rays instead recurse or see the open sky.
	const int faceBits[] = {deepRayExpected,0,10,Retry,Retry};
	const int sunBits[] = {deepRayExpected,0,10,0,15};
	void *a = create(parent,nullptr);
	void *b = create(parent,offsets);
	unsigned char out[33*Disc+1];
	bool ok = a && b && !local(b,packets,1,out) && !sun(a,probes,1,out)
		&& !local(a,packets,MaxFaceRays+1,out) && !sun(b,probes,MaxSun+1,out);
	for (int n=1; n<=33 && ok; ++n)
	{
		std::memset(out,0xff,sizeof(out));
		ok = local(a,packets,n,out) && out[n]==0xff;
		for (int j=0; j<n && ok; ++j)
			ok = out[j]==faceBits[j%5];
		std::memset(out,0xff,sizeof(out));
		ok = ok && sun(b,probes,n,out) && out[n*Disc]==0xff;
		for (int j=0; j<n*Disc && ok; ++j)
			ok = out[j]==sunBits[(j/Disc)%5];
		if (!ok)
			std::fprintf(stderr,"Direct packets failed at size %d.\n",n);
	}
	Stats stats = {};
	if (a) ok = destroy(a,&stats) && stats.packets==561 && ok;
	if (b) ok = destroy(b,&stats) && stats.packets==561 && ok;
	return ok;
}

struct SkyAPI
{
	Create create;
	Trace trace;
	Destroy destroy;
};

// One leaf, starting at a nonzero index. For count==0 the offset is
// exactly one past the allocation. The other cases put the only blocker
// first, last, or in the middle of repeated misses.
bool LeafOrder(HMODULE dll, Scene scene, const SkyAPI &api)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll, "TraceSegmentsV1"));
	if (!create || !trace)
		return false;

	Node leaf = {};
	leaf.children = (1 << 2) | 3;
	const Triangle planes[] = {
		{{1,0,0}, 4.f, 7, {0.25f,0,0.25f,0,0.25f,0.25f}, 1,2,0,0},
		{{1,0,0},-1.f, 6, {0.25f,0,0.25f,0,0.25f,0.25f}, 1,2,0,0},
		{{1,0,0}, 4.f, 8, {0.25f,0,0.25f,0,0.25f,0.25f}, 1,2,0,0}
	};
	scene.nNodes = 1;
	scene.nodes = &leaf;
	scene.nTriangles = 3;
	scene.triangles = planes;
	const Vec points[] = {{0,0,0}, {2,0,0}, {4,0,0}, {8,0,0}};
	const SegmentPacket packet = {0, {1,3,2,3}};
	for (int count : {0,1,2,3,17,65})
	{
		leaf.count = count;
		scene.nIndices = count + 1;
		for (int where : {-1,0,count/2,count-1})
		{
			if (where >= count)
				continue;
			std::vector<int> indices(count+1,1);
			indices[0] = 0; // Reading before this leaf gives a false hit.
			if (where >= 0)
				indices[1+where] = 0;
			scene.indices = indices.data();
			void *ctx = create(&scene,points,4);
			if (!ctx)
			{
				std::fprintf(stderr,"CreateSegmentsV1 failed for count=%d hit=%d.\n",count,where);
				return false;
			}
			unsigned char out[] = {0xff,0xfe};
			bool ok = trace(ctx,&packet,1,out) && out[0] == (where < 0 ? 15 : 5) && out[1] == 0xfe;
			Stats stats = {};
			if (!api.destroy(ctx,&stats) || !ok || stats.packets != 1)
			{
				std::fprintf(stderr,"Leaf count=%d hit=%d mask=%u.\n",count,where,out[0]);
				return false;
			}
		}
	}

	// Equal distances retain the first hit: sky first admits all four
	// lanes; swapping only the index order puts the wall first instead.
	leaf.count = 3;
	int order[] = {1,2,1,0};
	scene.indices = order;
	scene.nIndices = 4;
	Probe probe = {};
	for (auto &n : probe.normal)
		n.x = 1;
	for (int first : {2,0})
	{
		order[1] = first;
		order[3] = 2-first;
		void *ctx = api.create(&scene);
		if (!ctx)
		{
			std::fprintf(stderr,"CreateSkyV1 failed for first=%d.\n",first);
			return false;
		}
		unsigned char out[Directions+1];
		std::memset(out,0xff,sizeof(out));
		bool ok = api.trace(ctx,&probe,1,out) != 0;
		if (!ok)
			std::fprintf(stderr,"TraceSkyV2 failed for first=%d.\n", first);
		for (int i=0; i<=Directions && ok; ++i)
		{
			const int want = i==Directions ? 0xff : ((i&1) ? int(Skipped) : (first==2 ? 15 : 0));
			if (out[i] != want)
			{
				std::fprintf(stderr,"Sky tie first=%d offset=%d expected=%d got=%d.\n",first,i,want,int(out[i]));
				ok = false;
			}
		}
		Stats stats = {};
		if (!api.destroy(ctx,&stats) || stats.packets != 1)
		{
			std::fprintf(stderr,"Sky teardown/count failed for first=%d.\n",first);
			return false;
		}
		if (!ok)
			return false;
	}
	return true;
}

// All but three directions go straight through a nearby sky triangle.
// The oblique packet necessarily shares a warp with straight packets.
// It misses that triangle and still has two more leaves to visit.
bool ParkedSky(const SkyAPI &api)
{
	Node nodes[5] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = 8;
	nodes[1].children = 3;
	nodes[1].count = 1;
	nodes[2].children = 3 << 2;
	nodes[2].split = 16;
	nodes[3].children = 3; // Empty. Forces another outer iteration.
	nodes[4].children = (1 << 2) | 3;
	nodes[4].count = 1;
	// As in Segments, the last leaf deliberately lists a nearer wall.
	// A straight packet that resumes after stopping at x=4 will hit it.
	const Triangle triangles[] = {
		{{1,0,0}, 4, 8, {0.5f,0,0.25f,0,0.25f,0.25f}, 1,2,0,0},
		{{1,0,0}, 1, 7, {0.25f,0,0.25f,0,0.25f,0.25f}, 1,2,0,0}
	};
	const int indices[] = {0,1};
	Vec dirs[Directions] = {};
	for (Vec &d : dirs)
		d.x = -1;
	dirs[0] = {-0.8f,-0.6f,0}; // At x=4, y=3: miss. At x=1, y=0.75: hit.
	dirs[1].x = -0.5f; // Outside the length table.
	dirs[2].x = 1;     // Back-facing.
	Scene scene = {{-2,-32,-2}, {64,32,2}, 32, 0.001f, 8, dirs, 5, 2, 2, nodes, indices, triangles};
	Probe probes[2] = {};
	// In the second probe only the recursive trace starts at the origin.
	probes[1].recurse = 1;
	for (int lane = 0; lane < 4; ++lane)
	{
		probes[0].normal[lane].x = probes[1].normal[lane].x = 1;
		probes[1].position[lane].x = 25;
	}
	void *ctx = api.create(&scene);
	if (!ctx)
	{
		std::fprintf(stderr,"Parked sky: CreateSkyV1 failed.\n");
		return false;
	}
	unsigned char out[2 * Directions + 1];
	std::memset(out, 0xff, sizeof(out));
	int traced = api.trace(ctx, probes, 2, out);
	Stats stats = {};
	int released = api.destroy(ctx, &stats);
	if (!traced || !released || stats.packets != 2 || out[2 * Directions] != 0xff)
	{
		std::fprintf(stderr,"Parked sky: trace=%d destroy=%d packets=%llu/2 guard=%02x/ff.\n",
			traced, released, stats.packets, unsigned(out[2 * Directions]));
		return false;
	}
	const int expected[] = {0, Retry, Skipped};
	for (int i = 0; i < 2 * Directions; ++i)
	{
		int j = i % Directions;
		int want = j < 3 ? expected[j] : 15;
		if (out[i] != want)
		{
			std::fprintf(stderr,"Parked sky probe %d direction %d expected %d, got %d.\n",
				i / Directions, j, want, int(out[i]));
			return false;
		}
	}
	return true;
}

// Three leaves in order: x < 10, x < 40, then the rest. As in
// ParkedSky, some triangles deliberately extend outside their leaf.
bool PendingSky(const SkyAPI &api)
{
	Node nodes[5] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = 40;
	nodes[1].children = 3 << 2;
	nodes[1].split = 10;
	nodes[2].children = (2 << 2) | 3;
	nodes[3].children = 3;
	nodes[4].children = (1 << 2) | 3;
	nodes[3].count = 1;
	const int indices[] = {0,1,2};
	Vec dirs[Directions] = {};
	for (Vec &d : dirs)
		d.x = -1;
	Probe probe = {};
	for (int i = 0; i < 4; ++i)
	{
		probe.normal[i].x = 1;
		probe.position[i].y = (i & 1) ? 32.f : 0.f;
	}

	// The middle leaf cannot improve a sky hit at x=20. But being
	// nonempty it ends the walk before the last leaf's wall at x=5.
	// An empty leaf must not stop us. With the first hit at x=45
	// even a nonempty miss must resume. Finally a nearer sky patch
	// replaces a wall only in lanes 0 and 2.
	const int expected[] = {15,0,0,5};
	for (int test = 0; test < 4; ++test)
	{
		Triangle triangles[] = {
			{{1,0,0}, test < 2 ? 20.f : 45.f, test == 3 ? 7 : 8, {.01f,0,.25f,0,.25f,.25f}, 1,2,0,0},
			{{1,0,0}, test == 3 ? 5.f : 60.f, test == 3 ? 8 : 7, {.25f,0,.25f,0,.25f,.25f}, 1,2,0,0},
			{{1,0,0}, 5, 7, {.01f,0,.25f,0,.25f,.25f}, 1,2,0,0}
		};
		nodes[4].count = test == 1 ? 0 : 1;
		nodes[2].count = test == 3 ? 0 : 1;
		Scene scene = {{-2,-2,-2},{65,64,2},64,.001f,8,dirs,5,3,3,nodes,indices,triangles};
		void *ctx = api.create(&scene);
		if (!ctx)
		{
			std::fprintf(stderr,"Pending sky %d: CreateSkyV1 failed.\n",test);
			return false;
		}
		unsigned char out[Directions+1];
		std::memset(out,0xff,sizeof(out));
		int traced = api.trace(ctx,&probe,1,out);
		Stats stats = {};
		int released = api.destroy(ctx,&stats);
		if (!traced || !released || stats.packets != 1 || out[Directions] != 0xff)
		{
			std::fprintf(stderr,"Pending sky %d: trace=%d destroy=%d packets=%llu guard=%02x.\n",
			             test,traced,released,stats.packets,unsigned(out[Directions]));
			return false;
		}
		for (int j = 0; j < Directions; ++j)
			if (out[j] != expected[test])
			{
				std::fprintf(stderr,"Pending sky %d direction %d expected %d, got %d.\n",
				             test,j,expected[test],int(out[j]));
				return false;
			}
	}
	return true;
}

bool MailFailure(const char *test, const char *why)
{
	std::fprintf(stderr,"Mailbox %s: %s.\n",test,why);
	return false;
}

// Unlike the duplicate-leaf case below, exactly 25% of references
// qualify even before grouping: 32 shared indices and 192 singletons.
// No local page can help. Both early and final checks must accept ties.
bool GlobalQuarter()
{
	Node leaves[2] = {};
	Triangle triangles[224] = {};
	int ids[256];
	for (int i = 0; i < 2; ++i)
	{
		leaves[i].children = ((128*i) << 2) | 3;
		leaves[i].count = 128;
		for (int j = 0; j < 128; ++j)
			ids[128*i+j] = j < 32 ? j : 96*i+j;
	}
	Scene scene = {};
	scene.nodes = leaves; scene.nNodes = 2;
	scene.triangles = triangles; scene.nTriangles = 224;
	scene.indices = ids; scene.nIndices = 256;
	for (bool transfers : {false,true})
	{
		SegmentBox boxes[2] = {};
		auto groups = TriangleMailbox::prepare(scene, boxes, transfers);
		const char *name = transfers ? "25% transfers" : "25% sky";
		if (!groups.indices)
			return MailFailure(name,"rejected exact global coverage");
		if (groups.pages)
			return MailFailure(name,"unexpected local pages");
		for (int i = 0; i < 2; ++i)
		{
			if (boxes[i].mailLow != ~0u || boxes[i].mailHigh != 0)
				return MailFailure(name,"wrong mask for 32 shared indices");
			const int *src = ids + 128*i, *dst = groups.indices.get() + 128*i;
			if (!std::is_permutation(src+32,src+128,dst) ||
			    !std::is_permutation(src,src+32,dst+96))
				return MailFailure(name,"expected singletons followed by shared indices");
		}
	}
	return true;
}

bool MailboxLimits()
{
	// Exactly 64 grouped entries. The third leaf repeats one index;
	// its list must remain intact, not contribute to the group count.
	Node nodes[3] = {};
	Triangle triangles[64] = {};
	int ids[257];
	for (int j = 0; j < 257; ++j)
		ids[j] = j < 64 ? j % 32 : 32;
	for (int i = 0; i < 3; ++i)
	{
		nodes[i].children = ((32*i) << 2) | 3;
		nodes[i].count = i < 2 ? 32 : 192;
	}
	Scene s = {};
	s.nodes = nodes; s.nNodes = 3;
	s.triangles = triangles; s.nTriangles = 64;
	s.indices = ids; s.nIndices = 256;
	SegmentBox boxes[3] = {};
	auto list = TriangleMailbox::prepare(s,boxes,false).indices;
	if (!list || boxes[2].mailLow || boxes[2].mailHigh || !std::equal(ids,ids+256,list.get()))
		return MailFailure("coverage","expected original lists at exactly 25%, duplicate leaf unmarked");
	++s.nIndices;
	++nodes[2].count;
	if (TriangleMailbox::prepare(s,boxes,false).indices)
		return MailFailure("coverage","selected below 25%");
	--s.nIndices;
	--nodes[2].count;
	s.nTriangles = 63;
	if (TriangleMailbox::prepare(s,boxes,false).indices)
		return MailFailure("coverage","selected with fewer than 64 triangles");
	s.nTriangles = 64;
	nodes[1].children = (31 << 2) | 3;
	return !TriangleMailbox::prepare(s,boxes,false).indices || MailFailure("coverage","accepted overlapping leaf lists");
}

bool MailboxSegments(HMODULE dll, const SkyAPI &api, const Scene &scene, const char *name)
{
	auto create = reinterpret_cast<CreateSegments>(GetProcAddress(dll,"CreateSegmentsV1"));
	auto trace = reinterpret_cast<TraceSegments>(GetProcAddress(dll,"TraceSegmentsV1"));
	if (!create || !trace)
		return MailFailure(name,"missing transfer exports");
	// Both packets hit the sky triangle at x=20 on long segments only.
	// One starts in the first leaf; the other starts in the second.
	Vec points[] = {{0,0,0},{16,0,0},{32,0,0},{12,0,0}};
	SegmentPacket packets[] = {{0,{1,2,1,2}},{3,{2,1,2,1}}};
	void *ctx = create(&scene,points,4);
	if (!ctx)
		return MailFailure(name,"transfer context creation failed");
	unsigned char bits[3] = {0xff,0xff,0xff};
	int traced = trace(ctx,packets,2,bits);
	Stats stats = {};
	int done = api.destroy(ctx,&stats);
	if (traced && done && stats.packets == 2 && bits[0] == 5 && bits[1] == 10 && bits[2] == 0xff)
		return true;
	std::fprintf(stderr,"Mailbox %s transfer: trace=%d destroy=%d packets=%llu bits=%u,%u guard=%u.\n",
	             name,traced,done,stats.packets,unsigned(bits[0]),unsigned(bits[1]),unsigned(bits[2]));
	return false;
}

// With 32 occurrences each, the first 64 indices win the global
// tie. Ten more qualify for local groups: exactly 10/80 entries.
bool LocalLimits()
{
	Node leaves[32] = {};
	Triangle triangles[267] = {};
	int ids[2561];
	int next = 74;
	for (int i = 0; i < 32; ++i)
	{
		leaves[i].children = ((80*i) << 2) | 3;
		leaves[i].count = 80;
		for (int j = 0; j < 80; ++j)
			ids[80*i+j] = j < 74 ? j : next++;
	}
	Scene scene = {};
	scene.nodes = leaves; scene.nNodes = 32;
	scene.triangles = triangles; scene.nTriangles = 267;
	scene.indices = ids; scene.nIndices = 2560;
	auto check = [&](bool expected) {
		SegmentBox boxes[32] = {};
		auto groups = TriangleMailbox::prepare(scene,boxes,true);
		return groups.indices && bool(groups.pages) == expected;
	};
	if (!check(true))
		return MailFailure("local coverage","rejected exactly one eighth");
	ids[scene.nIndices++] = next;
	++leaves[31].count;
	if (!check(false))
		return MailFailure("local coverage","selected below one eighth");
	--leaves[31].count;
	--scene.nIndices;
	// Enough potential entries, but one mixed leaf disqualifies
	// ten of them. Only the final coverage test can reject this.
	triangles[74].id = 1;
	if (!check(false))
		return MailFailure("local coverage","included a mixed leaf");
	triangles[74].id = 0;

	// Keep ten eligible triangles independent of index 73. It now
	// occurs 31 times: it must not add an eleventh bit in leaf 1.
	for (int i = 0; i < 32; ++i)
		ids[80*i+74] = 74;
	ids[73] = next;
	SegmentBox boxes[32] = {};
	auto groups = TriangleMailbox::prepare(scene,boxes,true);
	if (!groups.pages)
		return MailFailure("local references","missing pages at ten eligible entries");
	if (groups.pages[1].bits == 0x3ffu)
		return true;
	std::fprintf(stderr,"Mailbox local references: expected 000003ff, got %08x.\n",groups.pages[1].bits);
	return false;
}

// At stride 512, global and local coverage are exactly 1/8
// and 1/4. At 256 they double. Ties at 32 references put
// indices [0,64) in the global set.
bool LocalMajority(int stride)
{
	constexpr int repeats = 32;
	std::vector<Triangle> triangles(repeats*stride);
	std::vector<int> indices;
	std::vector<Node> leaves;
	int next = 192;
	for (int i = 0; i < repeats; ++i)
	{
		// Separate leaves so making one ineligible changes only one
		// coverage count. The rest of each stride is unique padding.
		for (int j = 0; j < 5; ++j)
		{
			Node leaf = {};
			leaf.children = (int(indices.size()) << 2) | 3;
			const int start = j ? 64 + (j-1)*32 : 0;
			const int count = j ? 32 : 64;
			leaf.count = j == 4 ? stride - (int(indices.size()) % stride) : count+1;
			leaves.push_back(leaf);
			for (int k = 0; k < leaf.count; ++k)
				indices.push_back(k < count ? start+k : next++);
		}
	}
	Scene scene = {};
	scene.nodes = leaves.data(); scene.nNodes = int(leaves.size());
	scene.triangles = triangles.data(); scene.nTriangles = next;
	scene.indices = indices.data(); scene.nIndices = int(indices.size());
	auto check = [&](bool transfers, bool enabled) {
		std::vector<SegmentBox> boxes(leaves.size());
		auto groups = TriangleMailbox::prepare(scene,boxes.data(),transfers);
		if (!enabled)
			return !groups.indices && !groups.pages;
		return groups.indices && groups.pages && boxes[0].mailLow == ~0u &&
		       boxes[0].mailHigh == ~0u && groups.pages[1].bits == ~0u;
	};
	auto both = [&](bool enabled) { return check(true,enabled) && check(false,enabled); };
	// Changing a pad's hit ID excludes one leaf without changing
	// any tracked frequency. First drop below each individual floor.
	auto exclude = [&](int i, bool mixed) {
		const Node &leaf = leaves[i];
		triangles[indices[(leaf.children >> 2) + leaf.count - 1]].id = mixed ? 1 : 0;
	};
	if (stride == 256)
	{
		// The top 64 occupy exactly 1/4 before eligibility checks.
		// Sky must keep the old global-only policy even if one
		// mixed leaf puts actual coverage just below that mark.
		std::vector<SegmentBox> boxes(leaves.size());
		auto sky = TriangleMailbox::prepare(scene,boxes.data(),false);
		if (!sky.indices || sky.pages || !check(true,true))
			return MailFailure("frequency gate","expected global sky and both transfer groups");
		exclude(5,true); // Keep leaf zero intact for the positive control.
		return (check(false,false) && check(true,true)) ||
			MailFailure("frequency gate","mixed leaf changed the initial sky gate");
	}
	if (!both(true))
		return MailFailure("local majority","expected both paths on the boundaries");
	exclude(0,true);
	if (!both(false))
		return MailFailure("local majority","insufficient global coverage");
	exclude(0,false);
	exclude(1,true);
	if (!both(false))
		return MailFailure("local majority","insufficient local coverage");
	exclude(1,false);

	// Remove 256 unique pads. One eighth is now 2016, one quarter
	// 4032. Both counterexamples reach 3/8 in total, so a test of
	// the sum alone would incorrectly accept them.
	leaves.back().count -= 256;
	scene.nIndices -= 256;
	if (!both(true))
		return MailFailure("local majority","rejected shorter lists");
	exclude(0,true); // 1984 global + 4096 local
	if (!both(false))
		return MailFailure("local majority","local surplus hid a global shortfall");
	exclude(0,false);
	for (int i = 1; i <= 3; ++i)
		exclude(i,true); // 2048 global + 4000 local
	return both(false) || MailFailure("local majority","global surplus hid a local shortfall");
}

// 512 leaves, 64 entries each. The top 64 indices take 32 full
// leaves; another 256 indices fill half of each of 256 leaves.
// All occur 32 times; ties put the lowest indices in the global set.
bool SiblingLimits()
{
	constexpr int leaves = 512, first = leaves - 1, local = 64;
	std::vector<Node> nodes(first + leaves);
	std::vector<int> ids;
	std::vector<Triangle> triangles(leaves * 64);
	for (int i = 0; i < first; ++i)
		nodes[i].children = (2*i+1) << 2;
	Node *leaf = nodes.data() + first;
	int next = 64 + 256;
	for (int i = 0; i < leaves; ++i)
	{
		leaf[i].children = (int(ids.size()) << 2) | 3;
		leaf[i].count = 64;
		int k = i - local;
		// In the first half, siblings share a page. Shift the
		// second half by one leaf: matching neighbors there are
		// NOT siblings. Siblings have equal bits but distinct tags.
		int page = ((k + (k >= 128 ? 1 : 0))/2)%8;
		for (int j = 0; j < 64; ++j)
		{
			if (i < 32)
				ids.push_back(j);
			else if (k >= 0 && k < 256 && j < 32)
				ids.push_back(64 + page*32 + j);
			else
				ids.push_back(next++);
		}
	}
	Scene s = {};
	s.nodes = nodes.data(); s.nNodes = int(nodes.size());
	s.triangles = triangles.data(); s.nTriangles = next;
	s.indices = ids.data(); s.nIndices = int(ids.size());
	auto check = [&](bool enabled, const char *why) {
		for (bool transfers : {false,true})
		{
			std::vector<SegmentBox> boxes(nodes.size());
			auto groups = TriangleMailbox::prepare(s,boxes.data(),transfers);
			const char *path = transfers ? "siblings transfer" : "siblings sky";
			if (bool(groups.indices) != enabled || bool(groups.pages) != enabled)
				return MailFailure(path,why);
			if (enabled && (boxes[first].mailHigh != ~0u || boxes[first].mailLow != ~0u ||
			    groups.pages[first+local+2].bits != ~0u))
				return MailFailure(path,"unexpected global or local mask");
		}
		return true;
	};
	// Global 2048, local 8192, shareable 4096: all exactly at the floors.
	if (!check(true,"thresholds must include equality"))
		return false;
	std::swap(leaf[local+1],leaf[local+2]);
	if (!check(false,"expected groups off with only 3968 sibling-shareable entries"))
		return false;
	std::swap(leaf[local+1],leaf[local+2]);

	// Exclude a non-shared prefix by mixing hit IDs in that leaf.
	Triangle &pad = triangles[ids[(local+128)*64+32]];
	pad.id = 1;
	if (!check(false,"short local coverage"))
		return false;
	pad.id = 0;
	// Extend the last global leaf into the first unique pad and mix IDs.
	++leaf[31].count; leaf[32].children += 4; --leaf[32].count;
	triangles[ids[32*64]].id = 1;
	if (!check(false,"short global coverage"))
		return false;
	triangles[ids[32*64]].id = 0;
	--leaf[31].count; leaf[32].children -= 4; ++leaf[32].count;

	// Move half of one prefix to an unpaired leaf. Only 16 of its
	// pair's former 64 entries can now be skipped, in one direction.
	for (int j = 0; j < 16; ++j)
		std::swap(ids[local*64+j],ids[32*64+j]);
	// Drop six leaves of unique padding: 4048 is exactly 1/8.
	for (int i = leaves-6; i < leaves; ++i)
	{
		leaf[i].count = 0;
		leaf[i].children = (((leaves-6)*64) << 2) | 3;
	}
	s.nIndices -= 384;
	for (int i = 0; i < 2; ++i)
	{
		if (!check(true,"one-way subset missed"))
			return false;
		++s.nIndices; ++leaf[leaves-1].count;
		if (!check(false,"one-way subset overcounted"))
			return false;
		--s.nIndices; --leaf[leaves-1].count;
		std::swap(leaf[local],leaf[local+1]);
	}
	// The two masks now cover slots 16..31 and 0..31 (up to
	// relabeling). Move slot 31 out of the second: they overlap,
	// but neither includes the other, so neither may count.
	std::swap(ids[(local+1)*64+31],ids[32*64+16]);
	return check(false,"partial overlap counted as a subset");
}

// Three test leaves and a distant subtree supplying 32 repetitions
// of one 64-index global list and seven 32-index pages.
struct SkyPageTree
{
	static constexpr int farRoot = 6, farLeaves = 256;
	static constexpr int firstLeaf = farRoot + farLeaves - 1, total = firstLeaf + farLeaves;
	Node nodes[total] = {};
	std::vector<int> ids;

	SkyPageTree(float root, float left, float right)
	{
		nodes[0].children = 1 << 2; nodes[0].split = root;
		nodes[1].children = 3 << 2; nodes[1].split = left;
		nodes[2].children = 5 << 2; nodes[2].split = right;
		for (int i = 0; i < farLeaves-1; ++i)
		{
			nodes[farRoot+i].children = (farRoot + 2*i + 1) << 2;
			nodes[farRoot+i].split = 55;
		}
	}

	void Leaf(int index, const std::vector<int> &items)
	{
		nodes[index].children = (int(ids.size()) << 2) | 3;
		nodes[index].count = int(items.size());
		ids.insert(ids.end(),items.begin(),items.end());
	}

	void Finish(Scene &scene)
	{
		// Global singletons outrank local indices seen twice on the path.
		for (int i = 0; i < farLeaves; ++i)
		{
			int page = i % 8;
			std::vector<int> pad;
			if (page)
				pad.push_back(((i/8)*7 + page - 1) % 64);
			for (int j = page ? 31 : 63; j >= 0; --j)
				pad.push_back(page ? 64 + (page-1)*32 + j : j);
			Leaf(firstLeaf+i,pad);
		}
		scene.nNodes = total;
		scene.nodes = nodes;
		scene.nIndices = int(ids.size());
		scene.indices = ids.data();
	}
};

// Two leaves, then a sky at x=45.
bool LocalSky(const SkyAPI &api)
{
	Vec dirs[Directions] = {};
	for (Vec &v : dirs)
		v.x = -1;
	Probe probe = {};
	for (Vec &n : probe.normal)
		n.x = 1;
	for (int blocker : {96,65,288,-1})
	{
		// Same two bits on another page, a partial match on the
		// same page, and a cold middle between two known groups.
		SkyPageTree tree(40,10,50);
		tree.Leaf(3,{0,1,2,64,95});
		tree.Leaf(4,{0,1,2,blocker == 96 ? 96 : blocker == 65 ? 65 : 64,blocker == 96 ? 127 : 95,288});
		tree.Leaf(5,{289});
		Triangle triangles[290];
		for (auto &t : triangles)
			t = {{1,0,0}, 60, 8, {.01f,0,.25f,0,.25f,.25f}, 1,2,0,0};
		triangles[289].dist = 45;
		triangles[289].id = 1;
		if (blocker >= 0)
			triangles[blocker].dist = 20;
		Scene scene = {{-2,-2,-2},{65,64,2},64,.001f,1,dirs,0,0,290,nullptr,nullptr,triangles};
		tree.Finish(scene);
		SegmentBox boxes[SkyPageTree::total] = {};
		auto plan = TriangleMailbox::prepare(scene,boxes,false);
		if (!plan.indices || !plan.pages)
			return MailFailure("local sky","missing pages");
		auto a = plan.pages[3], b = plan.pages[4];
		if (!a.tag || !b.tag || (a.tag != b.tag) != (blocker == 96) || a.bits != 0x80000001u ||
		    b.bits != (blocker == 65 ? 0x80000002u : a.bits) || boxes[3].mailLow != 7 || boxes[4].mailLow != 7)
			return MailFailure("local sky","wrong groups");

		void *ctx = api.create(&scene);
		if (!ctx)
			return MailFailure("local sky","context creation failed");
		unsigned char out[Directions+1];
		std::memset(out,0xff,sizeof(out));
		int traced = api.trace(ctx,&probe,1,out);
		Stats stats = {};
		if (!api.destroy(ctx,&stats) || !traced || stats.packets != 1 || out[Directions] != 0xff)
			return MailFailure("local sky","submission, teardown, packet count or guard");
		for (int j = 0; j < Directions; ++j)
			if (out[j] != (blocker < 0 ? 15 : 0))
			{
				std::fprintf(stderr,"Local sky blocker %d direction %d got %d.\n",blocker,j,int(out[j]));
				return false;
			}
	}
	return true;
}

// Only the first two leaves are reachable by the test segments.
// The far subtree establishes two local pages as well as all 64
// global slots. Each pad uses 64 global and 32 local triangles.
bool LocalGroups(HMODULE dll, const SkyAPI &api)
{
	Node nodes[131] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = 40;
	nodes[1].children = 3 << 2;
	nodes[1].split = 10;
	for (int i = 0; i < 63; ++i)
	{
		Node &branch = nodes[i ? i+4 : 2];
		branch.children = (2*i + 5) << 2;
		branch.split = 50;
	}

	enum Case { Switch, Partial, Advance, Both, Duplicate, GlobalDuplicate, Mixed };
	for (Case test : {Switch, Partial, Advance, Both, Duplicate, GlobalDuplicate, Mixed})
	{
		const char *names[] = {"page", "local partial", "advance", "both ends",
		                       "duplicate", "global duplicate", "mixed"};
		const char *name = names[test];
		std::vector<int> ids;
		auto leaf = [&](int i, const std::vector<int> &indices) {
			nodes[i].children = (int(ids.size()) << 2) | 3;
			nodes[i].count = int(indices.size());
			ids.insert(ids.end(), indices.begin(), indices.end());
		};
		leaf(3,{0,1,2,64,95});
		// A single triangle blocks at x=20. In Advance it is in
		// the unseen suffix. In Both only the middle must remain.
		int blocker = 96;
		switch (test)
		{
		case Switch:    leaf(4,{0,1,2,96,127}); break;
		case Partial:   leaf(4,{0,1,2,65,95}); blocker = 65; break;
		case Advance:   leaf(4,{3,4,5,64,95}); blocker = 5; break;
		case Both:      leaf(4,{0,1,2,128,64,95}); blocker = 128; break;
		case Duplicate: leaf(4,{64,64,95,0,1,2}); break;
		case GlobalDuplicate: leaf(4,{64,95,0,0,1,2}); break;
		case Mixed:     leaf(4,{64,128,95}); break;
		}
		for (int j = 0; j < 64; ++j)
		{
			std::vector<int> pad;
			for (int i = 0; i < 64; ++i)
				pad.push_back(i);
			for (int i = 31; i >= 0; --i)
				pad.push_back(64 + (j%2)*32 + i);
			leaf(67+j,pad);
		}
		Triangle triangles[129];
		for (auto &t : triangles)
			t = {{1,0,0}, 60, 8, {.01f,0,.25f,0,.25f,.25f}, 1,2,0,0};
		triangles[blocker].dist = 20;
		if (test == Mixed)
			triangles[128].id = 7;
		// After skipping two entries in Advance, failing to shorten
		// the scan would reach index 94 in the next, unreachable leaf.
		if (test == Advance)
			triangles[94].dist = 6;
		Scene scene = {{-2,-2,-2},{65,64,2},0,0,0,nullptr,131,int(ids.size()),129,nodes,ids.data(),triangles};
		SegmentBox boxes[131] = {};
		// High global frequency keeps the old global-only sky path.
		SegmentBox ambient[131] = {};
		auto skyOnly = TriangleMailbox::prepare(scene,ambient,false);
		if (!skyOnly.indices || skyOnly.pages)
			return MailFailure(name,"unexpected ambient plan");
		auto groups = TriangleMailbox::prepare(scene,boxes,true);
		if (!groups.indices || !groups.pages)
			return MailFailure(name,"missing transfer index");
		auto a = groups.pages[3], b = groups.pages[4];
		if (a.bits != 0x80000001u || !a.tag)
			return MailFailure(name,"missing first page or bit 31");
		const int *second = groups.indices.get() + (nodes[4].children >> 2);
		if (test == Duplicate || test == GlobalDuplicate || test == Mixed)
		{
			// A duplicate global index invalidates both groups. A
			// duplicate local index leaves a disjoint global tail valid.
			if (b.bits || b.tag || boxes[4].mailHigh || (boxes[4].mailLow != 0) != (test == Duplicate))
			{
				std::fprintf(stderr,"Mailbox %s: page %u/%08x, tail %08x:%08x.\n",
				             name,b.tag,b.bits,boxes[4].mailHigh,boxes[4].mailLow);
				return false;
			}
			if (!std::equal(ids.begin()+5,ids.begin()+5+nodes[4].count,second))
				return MailFailure(name,"unexpected index order");
			continue;
		}
		if (b.bits != (test == Partial ? 0x80000002u : a.bits) || !b.tag ||
		    (a.tag != b.tag) != (test == Switch) || second[0] < 64 || second[1] < 64 ||
		    !boxes[3].mailLow || !boxes[4].mailLow ||
		    !std::is_permutation(ids.begin()+5,ids.begin()+5+nodes[4].count,second))
		{
			std::fprintf(stderr,"Mailbox %s: pages %u/%08x %u/%08x, tails %08x %08x, first %d %d.\n",
			             name,a.tag,a.bits,b.tag,b.bits,boxes[3].mailLow,boxes[4].mailLow,second[0],second[1]);
			return MailFailure(name,"page, mask or permutation");
		}
		if (test == Advance && second[nodes[4].count+1] != 94)
		{
			std::fprintf(stderr,"Mailbox %s: expected overrun control 94, got %d.\n",
			             name,second[nodes[4].count+1]);
			return false;
		}
		if (!MailboxSegments(dll,api,scene,name))
			return false;
	}
	return true;
}

// The wall at x=5 in the last leaf exposes a missing stop at the
// second leaf. Only the first two leaves can have a marked suffix.
bool Mailboxes(HMODULE dll, const SkyAPI &api)
{
	if (!GlobalQuarter() || !MailboxLimits() || !LocalLimits() || !LocalMajority(512) || !LocalMajority(256) ||
	    !SiblingLimits())
		return false;
	enum Case { Stop, Prefix, Tie, Partial };
	for (Case test : {Stop,Prefix,Tie,Partial})
	{
		const char *names[] = {"stop","prefix","tie","partial"};
		const char *name = names[test];
		Node nodes[5] = {};
		nodes[0].children = 1 << 2;
		nodes[0].split = 40;
		nodes[1].children = 3 << 2;
		nodes[1].split = 10;
		int indices[130], used = 0;
		// Partial and Tie omit index 63 in the first leaf. In the
		// second leaf, only bit 63 is new to the ray in Partial.
		// Tie puts a wall before that triangle at the same distance.
		const bool partial = test == Partial || test == Tie;
		auto leaf = [&](int node, int count) {
			nodes[node].children = (used << 2) | 3;
			nodes[node].count = count;
			for (int i = 0; i < count; ++i)
				indices[used++] = i;
		};
		leaf(3,partial ? 63 : 64);
		leaf(4,test == Prefix || test == Tie ? 65 : 64);
		if (test == Tie)
			std::swap(indices[used-1],indices[used-2]);
		leaf(2,partial ? 2 : 1);
		indices[nodes[2].children >> 2] = 65;
		if (partial)
			indices[used-1] = 63; // Second real reference puts 63 in the tracked set.

		Triangle triangles[66];
		for (auto &t : triangles)
			t = {{1,0,0}, 60, 8, {.01f,0,.25f,0,.25f,.25f}, 1,2,0,0};
		triangles[63].dist = test == Prefix ? 60.f : 20.f;
		triangles[64].dist = 20;
		triangles[64].id = test == Tie ? 7 : 8;
		triangles[65].id = 7;
		triangles[65].dist = 5;
		Vec dirs[Directions] = {};
		for (Vec &v : dirs)
			v.x = -1;
		Scene scene = {{-2,-2,-2},{65,64,2},64,.001f,8,dirs,5,used,66,nodes,indices,triangles};

		SegmentBox boxes[5] = {};
		auto order = TriangleMailbox::prepare(scene,boxes,false).indices;
		if (!order)
			return MailFailure(name,"missing host index");
		for (int node : {3,4,2})
		{
			int first = nodes[node].children >> 2;
			auto *begin = indices + first, *end = begin + nodes[node].count;
			auto *list = order.get() + first;
			if (!std::is_permutation(begin,end,list))
				return MailFailure(name,"lost or added a triangle");
			if (node == 4 && test == Prefix)
			{
				if (list[0] != 64 || list[64] != 63)
					return MailFailure(name,"missing untracked prefix");
			}
			else if (!std::equal(begin,end,list))
				return MailFailure(name,"unexpected change of order");
		}
		const unsigned second = test == Tie ? 0u : ~0u;
		if (boxes[3].mailLow != ~0u || boxes[3].mailHigh != (partial ? 0x7fffffffu : ~0u) ||
		    boxes[4].mailLow != second || boxes[4].mailHigh != second || boxes[2].mailLow || boxes[2].mailHigh)
			return MailFailure(name,"unexpected leaf mask");
		Probe probe = {};
		for (Vec &n : probe.normal)
			n.x = 1;
		void *ctx = api.create(&scene);
		if (!ctx)
			return MailFailure(name,"sky context creation failed");
		unsigned char out[Directions+1];
		std::memset(out,0xff,sizeof(out));
		int traced = api.trace(ctx,&probe,1,out);
		Stats stats = {};
		if (!api.destroy(ctx,&stats) || !traced || stats.packets != 1 || out[Directions] != 0xff)
			return MailFailure(name,"sky submission, teardown, packet count or guard");
		for (int j = 0; j < Directions; ++j)
			if (out[j] != (test == Tie ? 0 : 15))
			{
				std::fprintf(stderr,"Mailbox sky %s direction %d got %d.\n",name,j,int(out[j]));
				return false;
			}
		if ((test == Prefix || test == Partial) && !MailboxSegments(dll,api,scene,name))
			return false;
	}
	return true;
}

// Combine pages on the primary path with the camera rays from
// Ceiling. Only the camera visits the left subtree. On the right,
// the z=32 wall blocks primary lanes 0 and 1. Lanes 2 and 3
// start above it and stop before the second wall at z=112.
bool LocalCeiling(const SkyAPI &api, Scene scene, const Probe (&camera)[3], const int (&expected)[3])
{
	SkyPageTree tree(32,.125f,48);
	tree.Leaf(3,{288});
	tree.Leaf(4,{289,288});
	tree.Leaf(5,{64,95});
	tree.Finish(scene);
	std::vector<Triangle> triangles(290,scene.triangles[0]);
	triangles[95].dist = 112;
	triangles[289] = scene.triangles[1];
	scene.triangles = triangles.data();
	scene.nTriangles = int(triangles.size());
	SegmentBox boxes[SkyPageTree::total] = {};
	auto groups = TriangleMailbox::prepare(scene,boxes,false);
	SkyCeiling ceiling = {};
	if (!ceiling.build(scene) || !groups.indices || !groups.pages ||
	    !groups.pages[5].tag || groups.pages[5].bits != 0x80000001u)
		return MailFailure("local ceiling","missing certificate or primary page");

	Probe probes[3];
	for (int i=0; i<3; ++i)
	{
		probes[i] = camera[i];
		for (int j=0; j<4; ++j)
			probes[i].position[j] = {40,0,j < 2 ? 1.f : 40.f};
	}
	void *ctx = api.create(&scene);
	if (!ctx)
		return MailFailure("local ceiling","context creation failed");
	unsigned char out[3*Directions+1];
	std::memset(out,0xff,sizeof(out));
	bool ok = api.trace(ctx,probes,3,out) != 0;
	Stats stats = {};
	if (!api.destroy(ctx,&stats) || !ok || stats.packets != 3 || out[3*Directions] != 0xff)
		return MailFailure("local ceiling","submission, teardown, packet count or guard");
	const int primary = 0xc;
	for (int j=0; j<3*Directions; ++j)
	{
		int want = primary & expected[j/Directions];
		if (out[j] != want)
		{
			std::fprintf(stderr,"Local ceiling probe %d direction %d expected=%d got=%d.\n",
			             j/Directions,j%Directions,want,int(out[j]));
			return false;
		}
	}
	return true;
}

// The first ray misses the scene. In the sky room, a roof at z=8
// covers only part of the right leaf; a wall at z=32 sits behind it.
// The left leaf has no roof but shares one lookup bin with the right.
// Then put an opaque triangle at z=4 to invalidate the empty room.
bool Ceiling(const SkyAPI &api)
{
	Node nodes[3] = {};
	nodes[0].children = 1 << 2;
	nodes[0].split = .125f;
	nodes[1].children = 3;
	nodes[1].count = 1;
	nodes[2].children = (1 << 2) | 3;
	nodes[2].count = 2;
	const Triangle triangles[] = {
		{{0,0,1}, 32, 7, {0,0,.25f,0,0,.25f}, 0,1,0,0},
		{{0,0,1},  8, 8, {.03125f,0,0,0,.0625f,.25f}, 0,1,0,0},
		{{0,0,1},  4, 7, {0,0,.25f,0,0,.25f}, 0,1,0,0}
	};
	const int indices[] = {0,1,0,2};
	Vec dirs[Directions] = {};
	for (Vec &d : dirs)
		d.z = -1;
	Scene s = {{-64,-64,0}, {64,64,128}, 64, .001f, 8, dirs, 3, 4, 2, nodes, indices, triangles};
	Probe probes[3] = {};
	for (int i = 0; i < 3; ++i)
	{
		probes[i].recurse = 1;
		for (int j = 0; j < 4; ++j)
		{
			probes[i].position[j].x = 128;
			probes[i].normal[j].z = 1;
			// Probe 1: odd lanes fall exactly on the excluded b=0
			// edge. Probe 2: the roof would pass, but is never tested.
			probes[i].skyOrigin[j] = {i == 2 ? .0625f : 1.f, i == 1 && (j & 1) ? -4.f : 0.f, 1};
		}
	}

	const int expected[] = {15, 5, 0};
	for (int wall : {0,1})
	{
		s.nTriangles = 2 + wall;
		s.nIndices = 3 + wall;
		nodes[2].count = 2 + wall;
		if (!wall && !LocalCeiling(api,s,probes,expected))
			return false;
		// Output alone cannot tell a correct fallback from a working
		// shortcut. Check the host certificate as a separate invariant.
		SkyCeiling table = {};
		if (table.build(s) != (wall == 0))
		{
			std::fprintf(stderr, "Unexpected ceiling certificate (wall=%d).\n", wall);
			return false;
		}
		void *ctx = api.create(&s);
		if (!ctx)
		{
			std::fprintf(stderr, "Ceiling setup failed (wall=%d).\n", wall);
			return false;
		}
		unsigned char out[3*Directions];
		std::memset(out, 0xff, sizeof(out));
		bool ok = api.trace(ctx, probes, 3, out) != 0;
		Stats stats = {};
		if (!api.destroy(ctx,&stats) || !ok || stats.packets != 3)
		{
			std::fprintf(stderr, "Ceiling trace or teardown failed (wall=%d).\n", wall);
			return false;
		}
		for (int i = 0; i < 3*Directions; ++i)
		{
			int want = wall ? 0 : expected[i/Directions];
			if (out[i] != want)
			{
				std::fprintf(stderr, "Ceiling wall=%d probe=%d direction=%d expected=%d got=%d.\n",
				             wall, i/Directions, i%Directions, want, int(out[i]));
				return false;
			}
		}
	}
	// A subnormal split may compare equal to zero on the host.
	// Reject the certificate rather than assuming a leaf order.
	s.nTriangles = 2;
	s.nIndices = 3;
	nodes[2].count = 2;
	nodes[0].split = std::numeric_limits<float>::denorm_min();
	SkyCeiling unsafe = {};
	if (unsafe.build(s))
	{
		std::fprintf(stderr, "Subnormal ceiling split accepted.\n");
		return false;
	}
	return true;
}

bool Ambient(HMODULE dll, const Scene &scene, const SkyAPI &api, unsigned char deepRayExpected)
{
	const unsigned char answers[] = {deepRayExpected, 0, 15, 15, 0, deepRayExpected, 10, Skipped};
	void *ctx = api.create(&scene);
	if (!ctx)
		return false;
	bool ok = Direct(dll,ctx,api.destroy,deepRayExpected);
	if (!ok)
	{
		Stats stats = {};
		api.destroy(ctx,&stats);
		return false;
	}
	for (int n : {7, 8, 9, 31, 32, 33, 127, 128})
	{
		Probe probes[128] = {};
		unsigned char out[128 * Directions + 1];
		std::memset(out, 0xff, sizeof(out));
		for (int j = 0; j < n; ++j)
		{
			const int k = (j + n) % 8;
			Probe &p = probes[j];
			p.recurse = (k == 4 || k == 5);
			for (int r = 0; r < 4; ++r)
			{
				p.normal[r].x = (k == 7 ? 0.f : 1.f);
				// Case 6 alternates blocked and visible rays.
				const float starts[] = {0.5f, 21.f, 25.5f, 38.f, 25.5f, 25.5f, (r & 1) ? 25.5f : 21.f, 25.5f};
				p.position[r].x = starts[k];
				p.skyOrigin[r].x = k == 5 ? 0.5f : 21.f;
			}
		}
		ok = api.trace(ctx, probes, n, out) && out[n * Directions] == 0xff;
		for (int j = 0; j < n * Directions && ok; ++j)
		{
			int expected = (j & 1) ? Skipped : answers[(j / Directions + n) % 8];
			if (out[j] != expected)
			{
				std::fprintf(stderr, "Sky %d/%d expected %d, got %d.\n", j, n, expected, out[j]);
				ok = false;
			}
		}
		if (!ok)
			break;
	}
	Stats stats = {};
	return api.destroy(ctx, &stats) && ok && stats.packets == 375;
}
} // namespace

int main()
{
	if (!ProjectionBounds())
	{
		std::fprintf(stderr,"Segment projection or allocation bound failed.\n");
		return 1;
	}
	std::puts("Segment bounds passed: projection, fallback and budgets.");
	HMODULE dll = hammer_cuda::LoadCompanion();
	if (!dll)
		return 1;
	const SkyAPI api = {
		reinterpret_cast<sky::Create>(GetProcAddress(dll, "CreateSkyV1")),
		reinterpret_cast<sky::Trace>(GetProcAddress(dll, "TraceSkyV2")),
		reinterpret_cast<sky::Destroy>(GetProcAddress(dll, "DestroySkyV1"))
	};
	if (!api.create || !api.trace || !api.destroy)
	{
		std::fprintf(stderr,"Missing sky packet exports.\n");
		FreeLibrary(dll);
		return 1;
	}
	// The near child keeps splitting, the far child is a leaf. Enter
	// from x=0.5 to exhaust Depth=24, x=1.5 to use exactly 24 slots.
	sky::Node nodes[51] = {};
	int current = 0;
	for (int k = 0; k < 25; ++k)
	{
		int left = 2 * k + 1;
		nodes[current].children = left << 2;
		nodes[current].split = float(25 - k);
		nodes[left + 1].children = 3;
		current = left;
	}
	nodes[current].children = 3;
	nodes[2].count = 1;
	const sky::Triangle triangle = {{1, 0, 0}, 24.5f, 7, {0.25f, 0, 0.25f, 0, 0.25f, 0.25f}, 1, 2, 0, 0};
	int index = 0;
	sky::Vec dirs[sky::Directions] = {};
	for (int j = 0; j < sky::Directions; ++j)
		dirs[j].x = (j & 1) ? 1.f : -1.f;
	sky::Scene scene = {{-2, -2, -2}, {36, 2, 2}, 32, 0.001f, 8, dirs, 51, 1, 1, nodes, &index, &triangle};
	bool ok = Segments(dll, scene, api.destroy, sky::Retry) && SplitBlockers(dll, scene, api.destroy)
		&& LargeSegments(dll, scene, api.destroy) && Ambient(dll, scene, api, sky::Retry);

	if (!ok)
	{
		std::fprintf(stderr, "Depth 25 or segment control test failed.\n");
		FreeLibrary(dll);
		return 1;
	}

	// Replace the last split with a leaf. The same ray from x=0.5 now
	// uses exactly 24 pending entries and must see the blocker, even
	// when that ray is only taken during a sky recursion.
	nodes[47].children = 3;
	nodes[47].count = 0;
	scene.nNodes = 49;
	ok = Segments(dll, scene, api.destroy, 0) && Ambient(dll, scene, api, 0);
	if (!ok)
	{
		std::fprintf(stderr, "Depth 24 packet test failed.\n");
		FreeLibrary(dll);
		return 1;
	}
	ok = LeafOrder(dll,scene,api);
	if (!ok)
		std::fprintf(stderr,"Leaf order test failed.\n");
	else
		ok = ParkedSky(api) && PendingSky(api) && Mailboxes(dll,api) && LocalSky(api) && LocalGroups(dll,api) && Ceiling(api) && PendingSegments(dll,api.destroy);
	FreeLibrary(dll);
	if (!ok)
		return 1;
	std::puts("Leaf order passed: lengths 0,1,2,3,17,65 and equal-distance sky/wall.");
	std::puts("Pending segments passed: blocked neighbor, overhang and endpoint.");
	std::puts("Split blockers passed: 4 packets.");
	std::puts("Large segment masks passed: 163840 packets.");
	std::puts("Depth 24 and 25 passed: 2145 segments, 375 sky, 561 local and 561 sun packets per tree.");
	std::puts("Stopped sky packets stayed at their last leaf: primary and recursive masks passed.");
	std::puts("Pending sky passed: stop, empty leaf, resume and nearer sky.");
	std::puts("Mailbox passed: stop, partial mask, bit 63, cold prefix, tie, duplicates and overlap.");
	std::puts("Local sky passed: page switch, partial mask, cold middle and open sky.");
	std::puts("Local groups passed: page switch, bit 31, partial, both ends, duplicate and mixed ID.");
	std::puts("Sky ceiling passed: clear, edge, unvisited leaf and nearer wall.");
	return 0;
}
