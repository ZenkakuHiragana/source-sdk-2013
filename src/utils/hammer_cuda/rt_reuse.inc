// Included by vrad.cpp. Both passes add triangles independently. Reuse
// only the tree, never the materials, vertex lighting or triangle objects.
#include "scene_key.h"

namespace
{
struct RayTreeHeader
{
	Vector mins, maxs;
	int nodes, indices;

	size_t Bytes() const
	{
		return sizeof(*this) + size_t(nodes)*sizeof(CacheOptimizedKDNode) + size_t(indices)*sizeof(int32);
	}
};

// SetupAccelerationStructure uses the ordered vertices. Include IDs and
// flags too, but not the kd builder's scratch fields or uninitialized padding.
void TreeInputs(SceneKey &key, RayTracingEnvironment &env)
{
	int count = env.OptimizedTriangleList.Count();
	key.Value(count);
	for (int i=0; i<count && key.ok; ++i)
		key.Bytes(&env.OptimizedTriangleList[i].m_Data.m_GeometryData, offsetof(TriGeometryData_t,m_nTmpData0));
}

bool RestoreTree(BothPass &pair, RayTracingEnvironment &env)
{
	if (!pair.treeInputs.data || !pair.tree.data || pair.tree.bytes<sizeof(RayTreeHeader))
		return false;
	SceneKey key(pair.treeInputs.data,pair.treeInputs.bytes,true);
	TreeInputs(key,env);
	if (!key.ok || key.used!=pair.treeInputs.bytes)
		return false;
	const byte *data = static_cast<const byte *>(pair.tree.data);
	RayTreeHeader header;
	memcpy(&header,data,sizeof(header));
	if (header.nodes<=0 || header.indices<=0 || header.Bytes()!=pair.tree.bytes)
		return false;

	env.m_MinBound = header.mins;
	env.m_MaxBound = header.maxs;
	env.OptimizedKDTree.SetCount(header.nodes);
	env.TriangleIndexList.SetCount(header.indices);
	size_t bytes = header.nodes*sizeof(CacheOptimizedKDNode);
	memcpy(env.OptimizedKDTree.Base(),data+sizeof(header),bytes);
	memcpy(env.TriangleIndexList.Base(),data+sizeof(header)+bytes,header.indices*sizeof(int32));
	// As in SetupAccelerationStructure: the vertices are still in the
	// geometry union. Convert this pass's triangles in their original order.
	for (int i=0; i<env.OptimizedTriangleList.Count(); ++i)
		env.OptimizedTriangleList[i].ChangeIntoIntersectionFormat();
	return true;
}

void BuildRayTree(RayTracingEnvironment &env, bool share, bool batch = false)
{
	auto build = [&]()
	{
		if (batch)
			Msg("Batched ray tree: %d nodes. ",env.SetupAccelerationStructureBatched());
		else
			env.SetupAccelerationStructure();
	};
	BothPass *pair = share ? CurrentPair() : NULL;
	if (!pair || env.OptimizedKDTree.Count() || env.TriangleIndexList.Count())
	{
		build();
		return;
	}
	PassBuffer &inputs = pair->treeInputs;
	PassBuffer &tree = pair->tree;
	int count = env.OptimizedTriangleList.Count();
	if (g_bHDR)
	{
		bool matched = RestoreTree(*pair,env);
		inputs.Clear();
		tree.Clear();
		if (matched)
			Msg("Ray tree reuse matched: %d triangles. ",count);
		else
			build();
		return;
	}

	inputs.Clear();
	tree.Clear();
	MEMORYSTATUSEX mem = {sizeof(mem)};
	if (count>0 && GlobalMemoryStatusEx(&mem))
	{
		size_t limit = min(128ull*1024*1024,min(mem.ullAvailPhys,mem.ullAvailPageFile)/32);
		SceneKey size;
		TreeInputs(size,env);
		if (size.ok && size.used<limit)
			inputs.data = VirtualAlloc(NULL,size.used,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
		if (inputs.data)
		{
			inputs.bytes = size.used;
			SceneKey key(inputs.data,inputs.bytes,false);
			TreeInputs(key,env);
			build();
			RayTreeHeader header = { env.m_MinBound,env.m_MaxBound,
				env.OptimizedKDTree.Count(),env.TriangleIndexList.Count() };
			size_t bytes = header.Bytes();
			if (key.ok && bytes<=limit-inputs.bytes)
				tree.data = VirtualAlloc(NULL,bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
			if (!tree.data)
			{
				inputs.Clear();
				return;
			}
			tree.bytes = bytes;
			byte *dst = static_cast<byte *>(tree.data);
			memcpy(dst,&header,sizeof(header));
			size_t nodes = header.nodes*sizeof(CacheOptimizedKDNode);
			memcpy(dst+sizeof(header),env.OptimizedKDTree.Base(),nodes);
			memcpy(dst+sizeof(header)+nodes,env.TriangleIndexList.Base(),header.indices*sizeof(int32));
			Msg("Ray tree reuse saved: %d triangles, %.1f MiB. ",count,(inputs.bytes+tree.bytes)/1048576.0);
			return;
		}
	}
	build();
}
}
