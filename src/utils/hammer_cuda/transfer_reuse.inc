// Included by vismat.cpp after the patch and displacement enumerators.
#include "scene_key.h"

extern int total_transfer, max_transfer;
extern qboolean IsSky(dface_t *face);

namespace
{
struct TransferKey : SceneKey
{
	using SceneKey::SceneKey;
	void Inputs(const sky::Scene &scene)
	{
		Geometry(scene);
		// CollectVisibleFaces and BuildVisLeafs_Cluster: preserve duplicates
		// and order, which affect the four-wide ray stream.
		Array(dvisdata,visdatasize);
		Array(dleaffaces,numleaffaces);
		Value(numleafs);
		for (int i=0; i<numleafs && ok; ++i)
		{
			Value(dleafs[i].firstleafface);
			Value(dleafs[i].numleaffaces);
		}
		Array(clusterChildren.Base(),dvis->numclusters);
		for (int i=0; i<dvis->numclusters && ok; ++i)
		{
			const clusterlist_t &leaves = g_ClusterLeaves[i];
			Array(leaves.leafs.Base(),leaves.leafCount);
			const CUtlVector<int> &disps = g_ClusterDispFaces[i].dispFaces;
			Array(disps.Base(),disps.Count());
		}
		Array(faceParents.Base(),numfaces);

		// BuildVisRow, TestPatchToPatch and MakeTransfer, including the
		// near-field polygon form factor and IsSky exclusion.
		Value(g_Patches.Count());
		for (int i=0; i<g_Patches.Count() && ok; ++i)
		{
			const CPatch &p = g_Patches[i];
			Value(p.origin);
			Value(p.normal);
			Value(p.planeDist);
			Value(p.area);
			Value(p.faceNumber);
			Value(IsSky(&g_pFaces[p.faceNumber]));
			Value(p.child1);
			Value(p.child2);
			Value(p.ndxNextParent);
			Value(p.ndxNextClusterChild);
			if (p.winding)
				Array(p.winding->p,p.winding->numpoints);
			else
				Value(-1);
		}
		// Row counts and transfer_t both require four-byte alignment.
		used = (used+3) & ~size_t(3);
	}
};
}

void SaveTransferTable()
{
	BothPass *both = CurrentPair();
	PassBuffer *pair = both ? &both->transfers : NULL;
	if (!pair || !pass.complete || total_transfer<=0)
		return;
	pair->Clear();
	RayGeometry geometry;
	if (!geometry.scene.nodes)
		return;
	TransferKey size;
	size.Inputs(geometry.scene);
	const int rows = g_Patches.Count();
	// Limit the persistent geometry key as before. Only the row payload
	// may extend beyond it; the cache never gets more than 1/5 of
	// remaining physical or commit headroom even on a large machine.
	const size_t tableLimit = 4ull*1024*1024*1024;
	const size_t header = size.used+rows*sizeof(int);
	const size_t bytes = header+total_transfer*sizeof(transfer_t);
	MEMORYSTATUSEX mem = {sizeof(mem)};
	if (!size.ok || bytes>tableLimit || !GlobalMemoryStatusEx(&mem) ||
		bytes>mem.ullAvailPhys/5 || bytes>mem.ullAvailPageFile/5)
	{
		Msg("Transfer reuse skipped: memory budget.\n");
		return;
	}

	pair->data = VirtualAlloc(NULL,bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
	if (!pair->data)
		return;
	pair->bytes = bytes;
	TransferKey key(pair->data,size.used);
	key.Inputs(geometry.scene);
	if (!key.ok || key.used!=size.used)
	{
		pair->Clear();
		return;
	}
	int *counts = reinterpret_cast<int *>(key.data+key.used);
	byte *next = key.data+header;
	size_t remaining = total_transfer;
	for (int i=0; i<rows; ++i)
	{
		CPatch &p = g_Patches[i];
		const int count = p.numtransfers;
		counts[i] = count;
		if (!count)
			continue;
		if (count<0 || size_t(count)>remaining || !p.transfers)
		{
			pair->Clear();
			return;
		}
		size_t n = count*sizeof(transfer_t);
		memcpy(next,p.transfers,n);
		next += n;
		remaining -= count;
		// The DLL is unloaded between passes, so no CRT pointer may
		// escape it. Return each row as we populate the launcher's pages.
		// ReleaseTransferRows will handle any unconsumed suffix.
		free(p.transfers);
		p.transfers = NULL;
	}
	if (remaining)
	{
		pair->Clear();
		return;
	}
	Msg("Transfer reuse saved: %d entries, %.1f MiB.\n",total_transfer,bytes/1048576.0);
}

bool RestoreTransferTable()
{
	BothPass *both = CurrentPair();
	PassBuffer *pair = both ? &both->transfers : NULL;
	if (!pair || !pair->data)
		return false;
	RayGeometry geometry;
	TransferKey key(pair->data,pair->bytes,true);
	if (geometry.scene.nodes)
		key.Inputs(geometry.scene);
	const int rows = g_Patches.Count();
	if (!geometry.scene.nodes || !key.ok || key.used+rows*sizeof(int)>pair->bytes)
	{
		Msg("Transfer reuse skipped: different inputs.\n");
		pair->Clear();
		return false;
	}

	// Validate all row lengths before publishing even one pointer.
	const int *counts = reinterpret_cast<const int *>(key.data+key.used);
	transfer_t *table = reinterpret_cast<transfer_t *>(key.data+key.used+rows*sizeof(int));
	size_t entries = 0;
	int largest = 0;
	for (int i=0; i<rows; ++i)
	{
		if (counts[i]<0 || counts[i]>MAX_PATCHES || g_Patches[i].numtransfers)
			return false;
		entries += counts[i];
		largest = max(largest,counts[i]);
	}
	if (key.used+rows*sizeof(int)+entries*sizeof(transfer_t)!=pair->bytes)
		return false;
	for (int i=0; i<rows; ++i)
	{
		CPatch &p = g_Patches[i];
		p.numtransfers = counts[i];
		p.transfers = counts[i] ? table : NULL;
		table += counts[i];
	}
	total_transfer = int(entries);
	max_transfer = largest;
	Msg("Transfer reuse matched: %d entries, %d patches.\n",total_transfer,rows);
	return true;
}

// Only local builds use this path. MakeScales uses calloc; the reused
// rows instead point into the launcher's single VirtualAlloc allocation.
// radial.cpp still needs numtransfers after BounceLight, but not the rows.
void ReleaseTransferRows(bool restored)
{
	for (int i=0; i<g_Patches.Count(); ++i)
	{
		CPatch &p = g_Patches[i];
		if (!restored && p.numtransfers)
			free(p.transfers);
		p.transfers = NULL;
	}
	if (restored)
		CurrentPair()->transfers.Clear();
}
