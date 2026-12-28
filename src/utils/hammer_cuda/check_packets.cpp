// Independent SDK packet decisions inside a warp: arrivals at different
// depths, Retry, recursion and exits. See README.md for the build command.
#include "module.h"
#include "sky.h"
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace
{
using namespace sky;

bool Segments(HMODULE dll, const Scene &scene, Destroy destroy)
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
	const unsigned char answers[] = {Retry, 0, 1, 15, 15, 15, Retry, 10};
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

bool Direct(HMODULE dll, void *parent, Destroy destroy)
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
	const int faceBits[] = {Retry,0,10,Retry,Retry};
	const int sunBits[] = {Retry,0,10,0,15};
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

bool Ambient(HMODULE dll, const Scene &scene, Destroy destroy)
{
	auto create = reinterpret_cast<Create>(GetProcAddress(dll, "CreateSkyV1"));
	auto trace = reinterpret_cast<Trace>(GetProcAddress(dll, "TraceSkyV2"));
	if (!create || !trace)
		return false;

	const unsigned char answers[] = {Retry, 0, 15, 15, 0, Retry, 10, Skipped};
	void *ctx = create(&scene);
	if (!ctx)
		return false;
	bool ok = Direct(dll,ctx,destroy);
	if (!ok)
	{
		Stats stats = {};
		destroy(ctx,&stats);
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
		ok = trace(ctx, probes, n, out) && out[n * Directions] == 0xff;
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
	return destroy(ctx, &stats) && ok && stats.packets == 375;
}
} // namespace

int main()
{
	HMODULE dll = hammer_cuda::LoadCompanion();
	if (!dll)
		return 1;
	auto destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(dll, "DestroySkyV1"));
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
	bool ok = destroy && Segments(dll, scene, destroy) && Ambient(dll, scene, destroy);
	FreeLibrary(dll);
	if (!ok)
	{
		std::fprintf(stderr, "Mixed-depth packet test failed.\n");
		return 1;
	}
	std::puts("Mixed-depth packets passed: 2145 segments, 375 sky, 561 local and 561 sun packets.");
	return 0;
}
