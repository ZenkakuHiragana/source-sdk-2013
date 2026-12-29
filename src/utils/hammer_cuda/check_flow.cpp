// Standalone x64 regression test for RunFlowV1. No game content needed.
#include "module.h"
#include "flow.h"
#include <cstdio>

namespace
{
using namespace portal_flow;
bool Fork(Run run, bool reverse)
{
	// Looking along +X: 0 -> either slit (1, 2) -> common window (3)
	// -> three exits (4, 5, 6). The upper path sees only 4, the lower
	// only 5. No path from 0 sees 6 through either slit. Both clipped
	// openings on 3 lie entirely inside the same 64-unit scout cell.
	Portal p[7] = {};
	V vertices[28];
	auto rect = [&](int i, int leaf, float x, float y, float half)
	{
		p[i] = {{{1, 0, 0}, x}, {x, y, 0}, half + 1, 4 * i, 4, leaf, i};
		V *v = vertices + 4 * i;
		v[0] = {x, y - half, -1};
		v[1] = {x, y + half, -1};
		v[2] = {x, y + half, 1};
		v[3] = {x, y - half, 1};
	};
	rect(0, 1, 0, 0, 0.5f);
	rect(1, 2, 8, 2, 0.5f);
	rect(2, 2, 8, -2, 0.5f);
	rect(3, 3, 16, 0, 9);
	rect(4, 4, 24, 6, 0.5f);
	rect(5, 4, 24, -6, 0.5f);
	rect(6, 4, 24, 0, 0.5f);

	const int order[] = {0, 1, 2, 3, 4, 5, 6};
	const int start[] = {0, 1, 3, 4, 7, 7};
	const int edges[] = {0, reverse ? 2 : 1, reverse ? 1 : 2, 3, 4, 5, 6};
	const unsigned flood[] = {0x7e, 0x78, 0x78, 0x70, 0, 0, 0};
	Map m = {7, 5, 1, p, vertices, start, edges, order, flood};
	Stats stats = {};
	unsigned vis[7] = {};
	int rc = run(m, vis, &stats, nullptr);
	if (rc)
	{
		std::fprintf(stderr, "PortalFlow failed: %d\n", rc);
		return false;
	}
	for (int i = 0; i < m.n; ++i)
	{
		unsigned expected = i ? flood[i] : 0x3e;
		if (vis[i] != expected)
		{
			std::fprintf(stderr, "Order %d, row %d: got %#x, expected %#x\n", int(reverse), i, vis[i], expected);
			return false;
		}
	}
	// In one traversal the seven roots can enqueue two slit states
	// and at most four visits to 3 (two from root 0 and one each from
	// roots 1 and 2). Exits have empty masks and never enqueue. Require
	// the extra traversal within one batch, not a capacity or proof retry.
	constexpr int maxSinglePass = 7 + 2 + 4;
	if (stats.batches != 1 || stats.work <= maxSinglePass)
	{
		std::fprintf(stderr, "Expected a scout restart in one batch, got %d batches and %lld states.\n",
					 stats.batches, stats.work);
		return false;
	}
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
	auto run = reinterpret_cast<portal_flow::Run>(GetProcAddress(module, "RunFlowV1"));
	if (!run)
		std::fprintf(stderr, "Missing RunFlowV1.\n");
	bool ok = run && Fork(run, false) && Fork(run, true);
	FreeLibrary(module);
	if (!ok)
		return 1;
	std::puts("PortalFlow fork: both orders matched.");
	return 0;
}
