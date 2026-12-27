#include "module.h"
#include "flow.h"

enum CudaFlowMode
{
	FlowCPU,
	FlowAuto,
	FlowCUDA,
	FlowCheck
};
static CudaFlowMode g_cudaFlowMode = FlowCPU;

#ifdef _WIN64
// CPU workers independently recompute each row from the proposed *earlier*
// rows, never from the proposed row being tested. Row zero has no inputs;
// matching every row proves equality with serial PortalFlow by induction.
static void CheckOrderedFlow(const unsigned *vis, int n)
{
	CUtlVector<int> rank;
	rank.SetCount(n);
	for (int i = 0; i < n; ++i)
		rank[int(sorted_portals[i] - portals)] = i;
	const OrderedPortalCheck check = {reinterpret_cast<const byte *>(vis), rank.Base()};
	g_pPortalCheck = &check;
	RunThreadsOnIndividual(n, true, PortalFlow);
	g_pPortalCheck = NULL;
	for (int i = 0; i < n; ++i)
	{
		const portal_t &p = *sorted_portals[i];
		const int id = int(&p - portals);
		const byte *expected = check.rows + id * portalbytes;
		if (p.status != stat_done)
			Error("CPU did not complete portal %d", id);
		if (!memcmp(expected, p.portalvis, portalbytes))
			continue;
		for (int j = 0; j < n; ++j)
			if (CheckBit(expected, j) != CheckBit(p.portalvis, j))
				Error("CUDA PortalFlow mismatch: rank %d, portal %d -> %d", i, id, j);
		Error("CUDA PortalFlow padding mismatch on portal %d", id);
	}
	Msg("CUDA verified %d ordered PortalFlow rows.\n", n);
}
static void FlowProgress(int complete, int count)
{
	Msg("CUDA PortalFlow: %d/%d portals complete\n", complete, count);
}
// BasePortalVis has already counted the candidate targets for each source.
// The worker-updated c_flood is neither synchronized nor wide enough. Read
// the completed rows here, before loading the DLL or initializing CUDA.
static bool AutoSelectCuda(int n)
{
	long long pairs = 0;
	for (int i = 0; i < n; ++i)
		pairs += portals[i].nummightsee;

	// Heuristic calibrated on a 2070 SUPER: startup dominates tiny inputs;
	// for mid-sized inputs, sparse portal graphs are often cheap on CPU.
	// Cap the density test so large maps need not be 25% interconnected.
	const int size = clamp(n, 512, 1024);
	const int threshold = size * size / 4;
	const bool useGPU = pairs >= threshold;
	Msg("CUDA auto: %lld candidate pairs, threshold %d; %s\n", pairs, threshold,
		useGPU ? "trying GPU" : "using CPU");
	return useGPU;
}

static bool TryFlow()
{
	using namespace portal_flow;

	int n = g_numportals * 2;
	if (!n || g_cudaFlowMode == FlowCPU)
		return false;
	if (g_cudaFlowMode == FlowAuto && !AutoSelectCuda(n))
		return false;
	HMODULE module = hammer_cuda::LoadCompanion();
	if (!module)
	{
		Warning("CUDA: cannot load DLL, using CPU\n");
		return false;
	}
	Run run = reinterpret_cast<Run>(GetProcAddress(module, "RunFlowV1"));
	if (!run)
	{
		FreeLibrary(module);
		Warning("CUDA: no RunFlow, using CPU\n");
		return false;
	}
	CUtlVector<Portal> item;
	CUtlVector<V> vertices;
	CUtlVector<int> start, edges, order;
	CUtlVector<unsigned> flood, vis;
	item.SetCount(n);
	flood.SetCount(n * portallongs);
	vis.SetCount(n * portallongs);
	for (int i = 0; i < n; ++i)
	{
		const portal_t &p = portals[i];
		Portal &a = item[i];
		a.pl.n = V{p.plane.normal.x, p.plane.normal.y, p.plane.normal.z};
		a.pl.d = p.plane.dist;
		a.origin = V{p.origin.x, p.origin.y, p.origin.z};
		a.radius = p.radius;
		a.target = p.leaf;
		a.start = vertices.Count();
		a.count = p.winding->numpoints;
		for (int j = 0; j < a.count; ++j)
		{
			const Vector &v = p.winding->points[j];
			vertices.AddToTail(V{v.x, v.y, v.z});
		}
		memcpy(flood.Base() + i * portallongs, p.portalflood, portalbytes);
		int id = int(sorted_portals[i] - portals);
		order.AddToTail(id);
		item[id].rank = i;
	}
	for (int i = 0; i < portalclusters; ++i)
	{
		start.AddToTail(edges.Count());
		for (int j = 0; j < leafs[i].portals.Count(); ++j)
			edges.AddToTail(int(leafs[i].portals[j] - portals));
	}
	start.AddToTail(edges.Count());
	if (edges.Count() != n)
		Error("Invalid PRT edge count");
	Map m = {n,
			 portalclusters,
			 portallongs,
			 item.Base(),
			 vertices.Base(),
			 start.Base(),
			 edges.Base(),
			 order.Base(),
			 flood.Base()};
	Stats stats = {};
	double t = Plat_FloatTime();
	int rc = run(m, vis.Base(), &stats, FlowProgress);
	FreeLibrary(module);
	if (rc)
	{
		Warning("CUDA: discarded entire GPU output (code %d), recomputing on CPU\n", rc);
		return false;
	}
	if (g_cudaFlowMode == FlowCheck)
	{
		CheckOrderedFlow(vis.Base(), n);
		return true;
	}
	for (int i = 0; i < n; ++i)
	{
		memcpy(portals[i].portalvis, vis.Base() + i * portallongs, portalbytes);
		portals[i].status = stat_done;
	}
	Msg("CUDA PortalFlow: %.4fs, batches %d, capacity retries %d, proof retries %d, peak %d, jobs %lld, "
		"states %lld\n",
		Plat_FloatTime() - t, stats.batches, stats.overflow, stats.replay, stats.largest, stats.jobs,
		stats.work);
	return true;
}
#else
static bool TryFlow()
{
	return false;
}
#endif
