// Only the geometry query can run ahead. Generate the origins in an ordinary
// SDK pass: CastRayInLeaf uses displacement scratch indexed by SDK thread ID.
// The GPU submitters use neither that scratch nor GetThreadWork.
#ifdef _WIN64
namespace
{
struct LeafLead
{
	HANDLE workers[3]; // two CUDA lanes and a submitter to fill the queue
	int running;
	volatile LONG next;
	double launched;
};
LeafLead lead = {};

void PrepareOrigins(int thread, int leaf)
{
	int start = leafCache.starts[leaf], count = leafCache.starts[leaf+1]-start;
	if (!count)
		return;
	Vector points[leafgpu::MaxSamples];
	AmbientPoints(thread,leaf,count,points);
	for (int i=0; i<count; ++i)
		leafCache.points[start+i] = LeafVec(points[i]);
}

DWORD WINAPI SubmitLeaves(void *)
{
	leafgpu::Batch *scratch = (leafgpu::Batch *)malloc(sizeof(leafgpu::Batch));
	if (!scratch)
		return 0;
	for (;;)
	{
		int leaf = InterlockedIncrement(&lead.next)-1;
		if (leaf>=numleafs)
			break;
		int start = leafCache.starts[leaf], count = leafCache.starts[leaf+1]-start;
		if (!count)
			continue;
		Vector points[leafgpu::MaxSamples];
		for (int i=0; i<count; ++i)
		{
			const leafgpu::Vec &p = leafCache.points[start+i];
			points[i].Init(p.x,p.y,p.z);
		}
		if (!TraceLeafSamples(points,count,scratch,leafgpu::Directions,NULL,leaf))
			break;
	}
	free(scratch);
	return 0;
}

// Drop speculative data, including partial uploads. Never close a handle
// or release the borrowed buffer until all workers have stopped.
void CancelLead()
{
	if (leafCache.slot)
		leafCache.slot->Clear();
	leafCache.slot = NULL;
	FreeLeafPass();
}

bool FinishLead()
{
	if (!lead.running)
		return false;
	double joined = Plat_FloatTime();
	while (lead.running)
	{
		HANDLE handle = lead.workers[--lead.running];
		if (WaitForSingleObject(handle,INFINITE)!=WAIT_OBJECT_0)
			Error("Could not join ambient trace.\n");
		CloseHandle(handle);
	}
	double wait = Plat_FloatTime()-joined;
	const char *reason = NULL;
	if (leafPass.failed)
		reason = "rejected: GPU trace failed";
	else if (leafPass.retries)
		reason = "rejected: CPU retries";
	else if (!leafCache.slot || leafCache.slot!=LeafCache::Buffer())
		reason = "rejected: ambient storage unavailable";
	else if (!leafCache.Complete())
		reason = "rejected: incomplete coverage";
	else if (!PrepareLeafScene(NULL,false))
		reason = "rejected: scene changed or unavailable";
	Msg("Leaf lead: window %.6f wait %.6f rays %lld %s.\n",joined-lead.launched,
		wait,leafCache.snapshotRays,reason ? reason : "ready");
	if (reason)
	{
		CancelLead();
		return false;
	}
	// Count only rays actually requested at normal lighting time.
	leafPass.rays = leafPass.dispRays = leafPass.retries = 0;
	leafCache.StartShading();
	return true;
}
}

void StartLeafLead(size_t transferCommit)
{
	// No speculative work without a checked LDR/HDR slot. Respect small
	// thread budgets and skip strict checks, incremental and VMPI jobs.
	if (g_bHDR || numthreads<4 || !AllowLeafPair() || !LeafCache::Buffer())
		return;
	double start = Plat_FloatTime();
	if (!BeginLeafPass(false,false,transferCommit) || !leafCache.slot)
	{
		Msg("Leaf lead: skipped (%s).\n",leafPass.context ? "no ambient snapshot" : "no GPU scene");
		CancelLead();
		return;
	}
	lead.next = 0;
	RunThreadsOnIndividual(numleafs,true,PrepareOrigins);
	lead.launched = Plat_FloatTime();
	for (HANDLE &worker : lead.workers)
	{
		worker = CreateThread(NULL,0,SubmitLeaves,NULL,0,NULL);
		if (!worker)
			break;
		++lead.running;
	}
	Msg("Leaf lead: setup %.6f workers %d.\n",lead.launched-start,lead.running);
	if (!lead.running)
		CancelLead();
}
#endif
