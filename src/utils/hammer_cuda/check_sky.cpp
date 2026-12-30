// Standalone x64 test for SDK sky visibility at a wall/floor contact.
// No BSP, SDK libraries or CUDA headers required. See README.md.
#include "module.h"
#include "sky.h"
#include <atomic>
#include <cmath>
#include <thread>
#include <cstdio>
#include <cstring>

namespace
{
constexpr float Floor = -24.f;
constexpr int Cases = 3;
constexpr int Axes = 4;

// Directions are incoming. Trace up, down, parallel to the floor, or
// away from all four normals. One front-facing lane enables the packet.
const sky::Vec Incoming[Axes] = {{0,0,-1}, {0,0,1}, {1,0,0}, {0,1,0}};
const unsigned char Expected[Cases][Axes] = {
	{0b1110, 0b1011, 0b1111, sky::Skipped}, // below, touching, above, outside
	{0b1100, 0b0011, 0b1111, sky::Skipped}, // also blocked in the sky scene
	{0b1110, sky::Skipped, sky::Skipped, sky::Skipped} // upward normals only
};

sky::Probe MakeProbe(int which)
{
	// The nearest representable points on opposite sides of the triangle.
	// The SDK accepts both tiny positive intersections, but not t == 0.
	const float below = std::nextafter(Floor, Floor - 1);
	const float above = std::nextafter(Floor, Floor + 1);
	sky::Probe p = {};
	p.position[0] = {0,0,below};
	p.position[1] = {0,0,Floor};
	p.position[2] = {0,0,above};
	p.position[3] = {5,0,below};
	for (auto &n : p.normal)
		n = {0,0,1};
	if (which != 2)
	{
		p.normal[1] = {0,0,-1};
		p.normal[2] = {-1,0,0};
	}
	if (which == 1)
	{
		p.recurse = 1;
		p.skyOrigin[0] = p.skyOrigin[2] = {0,0,Floor};
		p.skyOrigin[1] = {0,0,below};
		p.skyOrigin[3] = {0,0,above};
	}
	return p;
}

bool Check(void *context, sky::Trace trace, int count, int phase = 0)
{
	sky::Probe probes[sky::MaxBatch];
	unsigned char out[(sky::MaxBatch + 1) * sky::Directions];
	std::memset(out, 0xff, sizeof(out));
	for (int i = 0; i < count; ++i)
		probes[i] = MakeProbe((i + phase) % Cases);
	if (!trace(context, probes, count, out))
	{
		std::fprintf(stderr, "TraceSkyV2 failed for %d probes.\n", count);
		return false;
	}
	// A padded dispatch must not copy padding into the caller's buffer.
	for (size_t i = count * sky::Directions; i < sizeof(out); ++i)
	{
		if (out[i] != 0xff)
		{
			std::fprintf(stderr, "Batch %d wrote past its output at byte %zu.\n", count, i);
			return false;
		}
	}

	for (int i = 0; i < count; ++i)
	{
		for (int j = 0; j < sky::Directions; ++j)
		{
			const unsigned want = Expected[(i + phase) % Cases][j % Axes];
			const unsigned got = out[i * sky::Directions + j];
			if (got != want)
			{
				std::fprintf(stderr, "Batch %d, probe %d, direction %d: got %u, expected %u.\n",
							 count, i, j, got, want);
				return false;
			}
		}
	}
	return true;
}

// Exercise both sides of the small-stream limit, interleaving
// full calls with short tails. Check the results even on a device
// that could reserve only one stream. No particular schedule is required.
bool Concurrent(void *context, sky::Trace trace, unsigned long long &total)
{
	constexpr int Workers = 6, Rounds = 4;
	const int sizes[] = {1, 7, 2, 8, 3, 6, 4, 5, 1, 7, sky::MaxBatch};
	for (int n : sizes)
		total += Workers * Rounds * n;

	std::thread workers[Workers];
	std::atomic<int> ready{0};
	bool passed[Workers] = {};
	for (int id = 0; id < Workers; ++id)
	{
		workers[id] = std::thread([&,id] {
			++ready;
			while (ready.load() < Workers)
				std::this_thread::yield();
			for (int r = 0; r < Rounds; ++r)
			{
				int phase = id + r;
				for (int n : sizes)
					if (!Check(context, trace, n, phase++))
						return;
			}
			passed[id] = true;
		});
	}
	for (auto &worker : workers)
		worker.join();
	for (bool ok : passed)
		if (!ok)
			return false;
	return true;
}

bool Run(HMODULE module)
{
	auto create = reinterpret_cast<sky::Create>(GetProcAddress(module, "CreateSkyV1"));
	auto trace = reinterpret_cast<sky::Trace>(GetProcAddress(module, "TraceSkyV2"));
	auto destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(module, "DestroySkyV1"));
	if (!create || !trace || !destroy)
	{
		std::fprintf(stderr, "Missing sky tracing exports.\n");
		return false;
	}

	// One leaf. Barycentric coordinates x/8+1/4 and y/8+1/4 place
	// (0,0) inside the triangle and (5,0) just outside it.
	sky::Vec directions[sky::Directions];
	for (int j = 0; j < sky::Directions; ++j)
		directions[j] = Incoming[j % Axes];
	sky::Node leaf = {};
	leaf.children = 3;
	leaf.count = 1;
	int index = 0;
	sky::Triangle triangle = {{0,0,1}, Floor, 7, {.125f,0,.25f,0,.125f,.25f}, 0,1,0,0};
	sky::Scene scene = {{-8,-8,-32}, {8,8,-16}, 64, 0.001f, 8, directions,
						1, 1, 1, &leaf, &index, &triangle};
	void *context = create(&scene);
	if (!context)
	{
		std::fprintf(stderr, "Cannot initialize CUDA sky tracing.\n");
		return false;
	}

	const int sizes[] = {1, sky::Chunk - 1, sky::Chunk, sky::Chunk + 1};
	unsigned long long total = 0;
	bool ok = true;
	for (int count : sizes)
	{
		if (!Check(context, trace, count))
		{
			ok = false;
			break;
		}
		total += count;
	}
	if (ok)
		ok = Concurrent(context, trace, total);
	sky::Stats stats = {};
	const bool closed = destroy(context, &stats) != 0;
	if (!ok)
		return false;
	if (!closed || !stats.batches || stats.packets != total)
	{
		std::fprintf(stderr, "Sky queue: %llu batches, %llu of %llu expected packets.\n",
		             stats.batches, stats.packets, total);
		return false;
	}
	std::printf("Sky contact passed: %llu packets, %llu masks.\n", total, total * sky::Directions);
	return true;
}
} // namespace

int main()
{
	HMODULE module = hammer_cuda::LoadCompanion();
	if (!module)
	{
		std::fprintf(stderr, "Cannot load hammer_cuda.dll next to this test.\n");
		return 1;
	}
	bool ok = Run(module);
	FreeLibrary(module);
	if (!ok)
		std::fprintf(stderr, "Sky contact regression failed.\n");
	return ok ? 0 : 1;
}
