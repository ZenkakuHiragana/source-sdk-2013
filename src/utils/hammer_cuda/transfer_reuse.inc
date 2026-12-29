// Included by vismat.cpp after the patch and displacement enumerators.
#include "scene_key.h"
#include "transfer_pages.h"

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

namespace
{
TransferPages pages;
const int *receiverOrder = NULL; // set between worker joins, read-only during bounces
}

const int *TransferReceiverOrder()
{
	return receiverOrder;
}

void BeginTransferRows()
{
	BothPass *both = CurrentPair();
	if (!both || !pass.context)
		return;

	RayGeometry geometry;
	if (!geometry.scene.nodes)
	{
		Msg("Transfer reuse skipped: cannot flatten scene.\n");
		return;
	}
	TransferKey size;
	size.Inputs(geometry.scene);
	MEMORYSTATUSEX mem = {sizeof(mem)};
	if (!size.ok || !GlobalMemoryStatusEx(&mem) ||
		!pages.Begin(both->transfers,size.used,g_Patches.Count(),min(mem.ullAvailPhys,mem.ullAvailPageFile)/6))
	{
		Msg("Transfer reuse skipped: cannot reserve rows or scene key.\n");
		return;
	}
	TransferKey key(pages.owner->data,pages.keyBytes);
	key.Inputs(geometry.scene);
	if (!key.ok || key.used != pages.keyBytes)
	{
		Msg("Transfer reuse skipped: scene key changed during setup.\n");
		pages.End();
	}
}

transfer_t *ClaimTransferRow(int id, int count)
{
	return pages.Claim(id,count);
}

// Return the bytes that a speculative ambient pass must protect.
size_t FinishTransferRows()
{
	if (!pages.owner)
		return 0;
	if (pass.complete)
		receiverOrder = pages.Finish(g_Patches.Base(),g_Patches.Count(),total_transfer);
	if (!receiverOrder)
	{
		const char *reason = pages.full ? "row reservation exhausted" :
			!pass.complete ? "incomplete transfer pass" :
			total_transfer <= 0 ? "empty transfer table" : "invalid row directory";
		Msg("Transfer reuse skipped: %s (%d packed rows).\n",reason,pages.issued);
		return 0;
	}
	Msg("Transfer receiver order: %d patches.\n",g_Patches.Count());
	return pages.committed;
}

void SaveTransferTable()
{
	if (!pages.owner || !receiverOrder)
		return;

	MEMORYSTATUSEX mem = {sizeof(mem)};
	if (!GlobalMemoryStatusEx(&mem) || !TransferFits(pages.committed,
		min(mem.ullAvailPhys,mem.ullAvailPageFile)))
	{
		Msg("Transfer reuse skipped: memory budget.\n");
		return;
	}
	// Recheck all inputs at the original save point, after the LDR bounces.
	RayGeometry geometry;
	TransferKey key(pages.owner->data,pages.keyBytes,true);
	if (geometry.scene.nodes)
		key.Inputs(geometry.scene);
	if (!geometry.scene.nodes || !key.ok || key.used != pages.keyBytes)
	{
		Msg("Transfer reuse skipped: changed or unavailable LDR scene.\n");
		return;
	}
	pages.owner->bytes = pages.next;
	Msg("Transfer reuse saved: %d entries, %.1f MiB.\n",total_transfer,pages.next/1048576.0);
	Msg("Transfer rows in place: %d rows, %llu payload bytes.\n",pages.issued,
		static_cast<unsigned long long>(total_transfer) * sizeof(transfer_t));
}

bool RestoreTransferTable()
{
	BothPass *both = CurrentPair();
	PassBuffer *pair = both ? &both->transfers : NULL;
	if (!pair || !pair->data || !pair->bytes)
		return false;

	RayGeometry geometry;
	TransferKey key(pair->data,pair->bytes,true);
	if (geometry.scene.nodes)
		key.Inputs(geometry.scene);
	if (!geometry.scene.nodes || !key.ok)
	{
		Msg("Transfer reuse skipped: different inputs.\n");
		pair->Clear();
		return false;
	}
	const int n = g_Patches.Count();
	receiverOrder = TransferLayout::Attach(*pair,key.used,g_Patches.Base(),n,total_transfer,max_transfer);
	if (!receiverOrder)
	{
		Msg("Transfer reuse skipped: cannot attach row directory.\n");
		pair->Clear();
		return false;
	}
	Msg("Transfer reuse matched: %d entries, %d patches.\n",total_transfer,n);
	return true;
}

// Only local builds use this path. Partial LDR tables can mix arena and
// calloc rows. radial.cpp still needs numtransfers after BounceLight.
void ReleaseTransferRows(bool restored)
{
	receiverOrder = NULL;
	for (int i=0; i<g_Patches.Count(); ++i)
	{
		CPatch &p = g_Patches[i];
		if (!restored && p.numtransfers && !pages.Owns(p.transfers))
			free(p.transfers);
		p.transfers = NULL;
	}
	pages.End();
	if (restored)
		CurrentPair()->transfers.Clear();
}
