// Standalone x64 regression test. Put the executable next to hammer_cuda.dll.
// Use one plane at z=0: a ray with dz=-16 hits at start.z / 16.
// Different coordinates identify the worker, submission, point and direction.
#include "module.h"
#include "leaf.h"
#include <atomic>
#include <cstdio>
#include <memory>
#include <thread>

namespace
{
using namespace leafgpu;
constexpr int Workers = 8, Rounds = 32;
bool Run(Trace trace, void *context, bool vertex, int worker, int round, Batch &batch)
{
	const int rays = vertex ? VertexDirections : Directions;
	const int limit = vertex ? MaxVertices : MaxSamples;
	const int count = (round / 2) % 3 == 0 ? 1 : limit - (round / 2) % 2;
	const int row = worker * Rounds + round;
	// The receivers face down. Upward rays miss for leaves, and are culled for vertices.
	Sample samples[MaxVertices];
	for (int i = 0; i < count; ++i)
		samples[i] = { {float(i),float(row),float(1+i%15)}, {0,0,-1} };

	if (round < 2 && (trace(context,samples,0,&batch) || trace(context,samples,limit+1,&batch)))
		return false;
	if (!trace(context,samples,count,&batch))
		return false;
	for (int d = 0; d < rays; ++d)
	{
		for (int i = 0; i < count; ++i)
		{
			const Hit &hit = batch.hits[d * count + i];
			const Impact &p = hit.surface;
			float f = samples[i].point.z / 16.f;
			int face = d % 3 == 0 ? 0 : vertex ? BackFacing : Miss;
			bool good = face == 0 ? p.fraction == f && p.s == i + f*d && p.t == row
								  : p.fraction == 1 && p.s == 0 && p.t == 0;
			if (!good || p.face != face || hit.flags || hit.first.face != Miss)
			{
				std::fprintf(stderr, "Wrong BSP hit: worker %d round %d point %d direction %d\n",
					worker,round,i,d);
				return false;
			}
		}
	}
	return true;
}

bool Exercise(HMODULE dll)
{
	auto create = reinterpret_cast<Create>(GetProcAddress(dll, "CreateLeafV5"));
	auto destroy = reinterpret_cast<Destroy>(GetProcAddress(dll, "DestroyLeafV5"));
	auto leaf = reinterpret_cast<Trace>(GetProcAddress(dll, "TraceLeafV5"));
	auto vertex = reinterpret_cast<Trace>(GetProcAddress(dll, "TraceVertexBspV3"));
	if (!create || !destroy || !leaf || !vertex)
		return false;

	Node node = {{0,0,1},0,2,{-1,-2},0,1};
	Leaf leaves[2] = {};
	Face face = {{0,0,1},0,{1,0,0},0,{0,1,0},0,{0,0},{1024,512},0,0};
	int index = 0;
	Vec offsets[Directions];
	for (int d = 0; d < Directions; ++d)
		offsets[d] = {float(d),0,d%3 == 0 ? -16.f : 16.f};
	Scene scene = {};
	scene.nodes = &node;
	scene.leaves = leaves;
	scene.faces = &face;
	scene.indices = &index;
	scene.offsets = offsets;
	scene.nodeCount = scene.faceCount = scene.indexCount = 1;
	scene.leafCount = 2;
	void *context = create(&scene);
	if (!context)
		return false;

	std::thread workers[Workers];
	std::atomic<int> ready{0}, completed{0};
	for (int w = 0; w < Workers; ++w)
	{
		workers[w] = std::thread([&,w] {
			std::unique_ptr<Batch> result(new Batch);
			++ready;
			while (ready.load() != Workers)
				std::this_thread::yield();
			for (int j = 0; j < Rounds; ++j)
			{
				bool props = (w+j)%2 != 0;
				if (!Run(props ? vertex : leaf,context,props,w,j,*result))
					return;
				++completed;
			}
		});
	}
	for (auto &worker : workers)
		worker.join();
	destroy(context);
	return completed.load() == Workers * Rounds;
}
}

int main()
{
	HMODULE dll = hammer_cuda::LoadCompanion();
	if (!dll)
	{
		std::fprintf(stderr, "Cannot load hammer_cuda.dll next to this test.\n");
		return 1;
	}
	bool ok = Exercise(dll);
	FreeLibrary(dll);
	std::printf("Leaf and vertex BSP %s: %d workers, %d rounds.\n", ok ? "passed" : "FAILED", Workers, Rounds);
	return ok ? 0 : 1;
}
