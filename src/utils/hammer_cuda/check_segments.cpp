// Standalone x64 regression test. Run next to the companion DLL.
// See README.md for the build command. No SDK assets or CUDA headers needed.
#include "module.h"
#include "sky.h"
#include <atomic>
#include <cstdio>
#include <thread>

int main()
{
	HMODULE module = hammer_cuda::LoadCompanion();
	if (!module)
	{
		std::fprintf(stderr, "Cannot load hammer_cuda.dll next to this test.\n");
		return 1;
	}
	auto create = reinterpret_cast<sky::CreateSegments>(GetProcAddress(module, "CreateSegmentsV1"));
	auto trace = reinterpret_cast<sky::TraceSegments>(GetProcAddress(module, "TraceSegmentsV1"));
	auto destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(module, "DestroySkyV1"));
	if (!create || !trace || !destroy)
	{
		std::fprintf(stderr, "Missing segment tracing exports.\n");
		return 1;
	}

	// One leaf. On the +X axis a triangle at x=1 blocks endpoints at
	// x=2 and x=3, but not the coincident endpoint or x=0.5.
	sky::Node leaf = {};
	leaf.children = 3;
	leaf.count = 1;
	int index = 0;
	sky::Triangle triangle = {{1, 0, 0}, 1, 7, {0.25f, 0, 0.25f, 0, 0.25f, 0.25f}, 1, 2, 0, 0};
	sky::Scene scene = {{-4, -4, -4}, {4, 4, 4}, 1, 0, 0, nullptr,
						1, 1, 1, &leaf, &index, &triangle};
	const sky::Vec points[] = {{0, 0, 0}, {0, 0, 0}, {2, 0, 0}, {3, 0, 0}, {0.5f, 0, 0}, {1e-25f, 0, 0}};
	void *context = create(&scene, points, 6);
	if (!context)
	{
		std::fprintf(stderr, "Cannot initialize CUDA segment tracing.\n");
		return 1;
	}

	// The last endpoint has a nonzero delta whose square underflows.
	// Such a packet must still be rejected, not treated as coincident.
	const sky::SegmentPacket cases[] = {
		{0, {1, 2, 3, 4}}, {0, {1, 1, 1, 1}}, {0, {3, 4, 1, 2}}, {0, {2, 2, 4, 5}}};
	const unsigned char expected[] = {9, 15, 6, sky::Retry};
	enum { workers = 8, loops = 64, count = 4 };
	std::atomic<bool> failed{false};
	std::thread threads[workers];
	for (int id = 0; id < workers; ++id)
	{
		threads[id] = std::thread([&, id] {
			for (int i = 0; i < loops; ++i)
			{
				// Vary the request boundary so a swapped reply cannot pass.
				const int first = (i + id) % count;
				unsigned char out[count] = {};
				if (!trace(context, cases + first, count - first, out))
				{
					failed = true;
					return;
				}
				for (int j = first; j < count; ++j)
				{
					if (out[j - first] != expected[j])
					{
						if (!failed.exchange(true))
							std::fprintf(stderr, "Case %d: got %u, expected %u.\n",
										 j, unsigned(out[j - first]), unsigned(expected[j]));
						return;
					}
				}
			}
		});
	}
	for (auto &thread : threads)
		thread.join();
	sky::Stats stats = {};
	bool ok = destroy(context, &stats) != 0;
	FreeLibrary(module);
	if (failed || !ok || !stats.batches || stats.packets != workers * loops * (count + 1) / 2)
	{
		std::fprintf(stderr, "Segment regression failed (%llu packets).\n", stats.packets);
		return 1;
	}
	std::printf("Segment regression passed: %llu packets in %llu batches.\n", stats.packets, stats.batches);
	return 0;
}
