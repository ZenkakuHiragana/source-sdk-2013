// Standalone x64 regression test for RunFlowV1. No game content needed.
#include "module.h"
#include "flow.h"
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace
{
using namespace portal_flow;
// Give the fork nonconsecutive IDs. Its two visible exits lie in
// different bands; the hidden exit shares the last band with one of
// them. Every unused portal leads to the empty leaf. The GPU reuses
// frontier slots across the intervening batches of empty rows.
bool WideFork(Run run, const Map &fork, int n)
{
	const int id[] = {0, 1, 2, 1023, 1024, n - 2, n - 1};
	const int words = (n + 31) / 32;
	const int start[] = {0, 1, 3, 4, 7, 7, n};
	std::vector<int> order(n), edges(n);
	std::iota(order.begin(), order.end(), 0);
	std::vector<Portal> p(n, fork.portals[6]);
	std::vector<unsigned> flood(size_t(n) * words), vis(flood.size());
	std::vector<bool> active(n);
	for (int k = 0; k < 7; ++k)
	{
		active[id[k]] = true;
		edges[k] = id[fork.edges[k]];
		p[id[k]] = fork.portals[k];
		for (int j = 0; j < 7; ++j)
			if (fork.flood[k] & (1u << j))
				flood[id[k] * words + id[j] / 32] |= 1u << (id[j] & 31);
	}
	int edge = 7;
	for (int i = 0; i < n; ++i)
	{
		p[i].rank = i;
		if (!active[i])
			edges[edge++] = i;
	}
	Map m = {n, 6, words, p.data(), fork.vertices, start, edges.data(), order.data(), flood.data()};
	Stats stats = {};
	int rc = run(m, vis.data(), &stats, nullptr);
	// Row zero sees both slits, the window and exits 4 and 5, not 6.
	// As in the compact fork, every other row sees its entire flood.
	flood[id[0] * words + id[6] / 32] &= ~(1u << (id[6] & 31));
	if (rc || vis != flood)
	{
		std::fprintf(stderr, "Wide fork failed at %d portals (code %d).\n", n, rc);
		return false;
	}
	std::printf("Wide fork: all %d rows matched.\n", n);
	return true;
}

bool Fork(Run run, bool reverse, int wide = 0)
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
	if (wide)
		return WideFork(run, m, wide);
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

int main(int argc, char **argv)
{
	if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--large")))
	{
		std::fprintf(stderr, "Usage: check_flow [--large]\n");
		return 2;
	}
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
	if (ok)
		ok = Fork(run, false, 8194) && Fork(run, true, 8194);
	if (ok && argc == 2)
		ok = Fork(run, true, 65534);
	FreeLibrary(module);
	if (!ok)
		return 1;
	std::puts("PortalFlow fork: both orders matched.");
	return 0;
}
