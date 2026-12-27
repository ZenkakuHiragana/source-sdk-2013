// Included by vismat.cpp after the patch and displacement enumerators.
#include "transfer_pair.h"

extern int total_transfer, max_transfer;
extern qboolean IsSky(dface_t *face);

namespace
{
TransferPair *CurrentPair()
{
	using GetPair = TransferPair *(*)(int);
	auto get = reinterpret_cast<GetPair>(GetProcAddress(GetModuleHandleW(NULL),"VradTransferPairV1"));
	return get ? get(g_bHDR ? 1 : 0) : NULL;
}

// Enumerate the *inputs*, not a map name, file timestamp or collision-prone
// digest. Keep size, write and compare paths together. Exclude illumination,
// reflectivity and bump mapping: they are used only after MakeAllScales.
struct TransferKey
{
	byte *data;
	size_t capacity, used;
	bool compare, ok;

	TransferKey(void *buffer = NULL, size_t size = 0, bool reading = false) :
		data(static_cast<byte *>(buffer)), capacity(size), used(0), compare(reading), ok(true) {}

	void Bytes(const void *src, size_t n)
	{
		if (!ok || !n)
			return;
		if (!src || n > MaxBytes-used || (data && n > capacity-used))
		{
			ok = false;
			return;
		}
		if (data)
		{
			if (compare)
				ok = !memcmp(data+used,src,n);
			else
				memcpy(data+used,src,n);
		}
		used += n;
	}
	template<class T> void Value(const T &v) { Bytes(&v,sizeof(v)); }
	template<class T> void Array(const T *src, int count)
	{
		Value(count);
		Bytes(src,sizeof(*src)*size_t(count));
	}

	// Per-process bound. Never let the extra LDR snapshot compete for
	// the last physical or committed pages, even on a very large map.
	static constexpr size_t MaxBytes = 1280ull*1024*1024;

	void Inputs(const sky::Scene &scene)
	{
		// Opaque finite rays use this exact tree and primitive order.
		Value(scene.mins);
		Value(scene.maxs);
		Array(scene.nodes,scene.nNodes);
		Array(scene.indices,scene.nIndices);
		Value(scene.nTriangles);
		for (int i=0; i<scene.nTriangles && ok; ++i)
			Bytes(scene.triangles+i,offsetof(sky::Triangle,flags)); // excludes unused flags and padding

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
	TransferPair *pair = CurrentPair();
	if (!pair || !pass.complete || total_transfer<=0)
		return;
	pair->Clear();
	RayGeometry geometry;
	if (!geometry.scene.nodes)
		return;
	TransferKey size;
	size.Inputs(geometry.scene);
	const int rows = g_Patches.Count();
	const size_t bytes = size.used+rows*sizeof(int)+total_transfer*sizeof(transfer_t);
	MEMORYSTATUSEX mem = {sizeof(mem)};
	if (!size.ok || bytes>TransferKey::MaxBytes || !GlobalMemoryStatusEx(&mem) ||
		bytes>mem.ullAvailPhys/5 || bytes>mem.ullAvailPageFile/5)
	{
		Msg("Transfer reuse skipped: memory budget.\n");
		return;
	}

	pair->data = VirtualAlloc(NULL,bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
	if (!pair->data)
		return;
	pair->bytes = bytes;
	TransferKey key(pair->data,bytes);
	key.Inputs(geometry.scene);
	if (!key.ok || key.used!=size.used)
	{
		pair->Clear();
		return;
	}
	int *counts = reinterpret_cast<int *>(key.data+key.used);
	key.used += rows*sizeof(int);
	for (int i=0; i<rows && key.ok; ++i)
	{
		const CPatch &p = g_Patches[i];
		counts[i] = p.numtransfers;
		if (p.numtransfers)
			key.Bytes(p.transfers,p.numtransfers*sizeof(transfer_t));
	}
	if (!key.ok || key.used!=bytes)
	{
		pair->Clear();
		return;
	}
	Msg("Transfer reuse saved: %d entries, %.1f MiB.\n",total_transfer,bytes/1048576.0);
}

bool RestoreTransferTable()
{
	TransferPair *pair = CurrentPair();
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
		CurrentPair()->Clear();
}
