// Included by leaf_ambient_lighting.cpp. No worker accesses the companion
// outside the joined, local ThreadComputeLeafAmbient pass.
#include "module.h"
#include "leaf.h"

void CollectAmbientBoxes(int leaf, CUtlVector<leafgpu::Box> &boxes);

namespace
{
struct LeafPass
{
	HMODULE module;
	void *context;
	leafgpu::Trace trace;
	leafgpu::Destroy destroy;
	bool check;
	volatile LONG failed;
	volatile LONG64 rays, dispRays, retries;
};
LeafPass leafPass = {};

leafgpu::Vec LeafVec(const Vector &v)
{
	return {v.x,v.y,v.z};
}

bool UploadLeaves(leafgpu::Create create)
{
	using namespace leafgpu;
	static_assert(Directions==NUMVERTEXNORMALS && MAX_MAP_LEAFS<=65536, "leaf layout");
	if (numnodes<=0 || numfaces<=0 || numleafs<=0)
		return false;
	CUtlVector<Node> nodes;
	CUtlVector<Leaf> leaves;
	CUtlVector<Face> faces;
	CUtlVector<int> indices;
	CUtlVector<Vec> edges;
	CUtlVector<Box> boxes;
	Vec offsets[Directions];
	for (int i=0; i<Directions; ++i)
		offsets[i]=LeafVec(g_anorms[i]*(COORD_EXTENT * 1.74));

	faces.SetCount(numfaces);
	for (int i=0; i<numfaces; ++i)
	{
		dface_t &face=g_pFaces[i];
		texinfo_t &tx=texinfo[face.texinfo];
		const dplane_t &plane=dplanes[face.planenum];
		Face &f=faces[i];
		f.normal=LeafVec(plane.normal);
		f.distance=plane.dist;
		const float *s=tx.lightmapVecsLuxelsPerWorldUnits[0];
		const float *t=tx.lightmapVecsLuxelsPerWorldUnits[1];
		f.s={s[0],s[1],s[2]};
		f.sOffset=s[3];
		f.t={t[0],t[1],t[2]};
		f.tOffset=t[3];
		for (int j=0; j<2; ++j)
		{
			f.mins[j]=face.m_LightmapTextureMinsInLuxels[j];
			f.size[j]=face.m_LightmapTextureSizeInLuxels[j];
		}
		f.firstEdge=edges.Count();
		f.edges=0;
		if (face.onNode && face.dispinfo==-1 && (tx.flags & SURF_SKY))
		{
			Vector origin(0,0,0);
			winding_t *w=WindingFromFace(&face,origin);
			if (!w)
				return false;
			f.edges=w->numpoints;
			for (int j=0; j<f.edges; ++j)
				edges.AddToTail(LeafVec(w->p[j]));
			FreeWinding(w);
			if (f.edges<3)
				return false;
		}
	}

	nodes.SetCount(numnodes);
	for (int i=0; i<numnodes; ++i)
	{
		const dnode_t &src=dnodes[i];
		const dplane_t &plane=dplanes[src.planenum];
		Node &node=nodes[i];
		node.normal=LeafVec(plane.normal);
		node.distance=plane.dist;
		node.axis=plane.type;
		node.child[0]=src.children[0];
		node.child[1]=src.children[1];
		node.first=indices.Count();
		for (int j=0; j<src.numfaces; ++j)
		{
			int index=src.firstface+j;
			const dface_t &face=g_pFaces[index];
			int flags=texinfo[face.texinfo].flags;
			if (face.onNode && face.dispinfo==-1 && ((flags & SURF_SKY) || !(flags & SURF_NOLIGHT)))
				indices.AddToTail(index);
		}
		node.count=indices.Count()-node.first;
	}
	leaves.SetCount(numleafs);
	for (int i=0; i<numleafs; ++i)
	{
		const dleaf_t &src=dleafs[i];
		Leaf &leaf=leaves[i];
		leaf.firstBox=boxes.Count();
		CollectAmbientBoxes(i,boxes);
		leaf.boxes=boxes.Count()-leaf.firstBox;
		leaf.first=indices.Count();
		for (int j=0; j<src.numleaffaces; ++j)
		{
			int index=dleaffaces[src.firstleafface+j];
			const dface_t &face=g_pFaces[index];
			if (!face.onNode && face.dispinfo==-1 && !(texinfo[face.texinfo].flags & SURF_NOLIGHT))
				indices.AddToTail(index);
		}
		leaf.count=indices.Count()-leaf.first;
	}
	Scene scene={nodes.Base(),leaves.Base(),faces.Base(),indices.Base(),edges.Base(),offsets,boxes.Base(),
		nodes.Count(),leaves.Count(),faces.Count(),indices.Count(),edges.Count(),boxes.Count()};
	leafPass.context=create(&scene);
	return leafPass.context!=NULL;
}

bool BeginLeafPass(bool check)
{
	leafPass.check=check;
	leafPass.failed=0;
	leafPass.rays=leafPass.dispRays=leafPass.retries=0;
	leafPass.module=hammer_cuda::LoadCompanion();
	if (!leafPass.module)
		return false;
	auto create=reinterpret_cast<leafgpu::Create>(GetProcAddress(leafPass.module,"CreateLeafV3"));
	leafPass.trace=reinterpret_cast<leafgpu::Trace>(GetProcAddress(leafPass.module,"TraceLeafV3"));
	leafPass.destroy=reinterpret_cast<leafgpu::Destroy>(GetProcAddress(leafPass.module,"DestroyLeafV3"));
	return create && leafPass.trace && leafPass.destroy && UploadLeaves(create);
}

void EndLeafPass()
{
	if (leafPass.context)
	{
		leafPass.destroy(leafPass.context);
		leafPass.context=NULL;
		if (leafPass.check && (leafPass.failed || leafPass.retries || !leafPass.rays))
			Error("CUDA leaf check incomplete (failure, CPU retries or no rays).\n");
		if (leafPass.failed)
			Warning("CUDA leaf interrupted; affected leaves recomputed on CPU.\n");
		else
			Msg("CUDA leaf %s: %lld rays, %lld with displacement visits, %lld CPU retries.\n",
				leafPass.check ? "verified" : "complete",leafPass.rays,leafPass.dispRays,leafPass.retries);
	}
	if (leafPass.module)
		FreeLibrary(leafPass.module);
	leafPass.module=NULL;
}

// Results are direction-major. Only expose them after a complete
// successful copy. On overflow keep CPU authority for that ray.
bool TraceLeafSamples(const Vector *points, int count, leafgpu::Batch *batch)
{
	if (InterlockedCompareExchange(&leafPass.failed,0,0))
		return false;
	leafgpu::Vec starts[leafgpu::MaxSamples];
	for (int i=0; i<count; ++i)
		starts[i]=LeafVec(points[i]);
	if (!batch || !leafPass.trace(leafPass.context,starts,count,batch))
	{
		InterlockedExchange(&leafPass.failed,1);
		return false;
	}
	const leafgpu::Hit *hits=batch->hits;
	int disp=0, retries=0;
	for (int i=0; i<count*leafgpu::Directions; ++i)
	{
		if (hits[i].face==leafgpu::Retry)
			++retries;
		else if (hits[i].count)
		{
			if (hits[i].count>leafgpu::InlineLeaves && (hits[i].spill<0 || hits[i].spill>=batch->used))
				Error("Invalid CUDA leaf visit list.\n");
			++disp;
		}
	}
	InterlockedAdd64(&leafPass.dispRays,disp);
	InterlockedAdd64(&leafPass.retries,retries);
	InterlockedAdd64(&leafPass.rays,count*leafgpu::Directions-retries);
	return true;
}
}
