// Included by leaf_ambient_lighting.cpp. The leaf and static vertex
// passes are local, sequential, and join all workers before destruction.
#include "mathlib/halton.h"
#include "vertex.h"
#include "module.h"
#include "leaf.h"
#include "leaf_reuse.inc"

bool CollectTerrain(CUtlVector<leafgpu::Terrain> &trees, CUtlVector<leafgpu::Bounds> &bounds,
	CUtlVector<leafgpu::TerrainTriangle> &triangles);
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
	volatile LONG64 rays, dispRays, retries, rewalks;
};
LeafPass leafPass = {};

leafgpu::Vec LeafVec(const Vector &v)
{
	return {v.x,v.y,v.z};
}

// Passing no creator rebuilds only the key for an existing LDR context.
bool PrepareLeafScene(leafgpu::Create create, bool vertices, size_t transferCommit = 0)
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
	Vec offsets[Directions] = {};
	if (vertices)
	{
		DirectionalSampler_t sampler;
		for (int i=0; i<VertexDirections; ++i)
		{
			Vector delta;
			VectorScale(sampler.NextValue(), MAX_TRACE_LENGTH, delta);
			offsets[i]=LeafVec(delta);
		}
	}
	else
	{
		for (int i=0; i<Directions; ++i)
			offsets[i]=LeafVec(g_anorms[i]*(COORD_EXTENT * 1.74));
	}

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
	CUtlVector<Terrain> trees;
	CUtlVector<Bounds> bounds;
	CUtlVector<TerrainTriangle> triangles;
	if (!CollectTerrain(trees,bounds,triangles))
		return false;
	for (int i=0; i<boxes.Count(); ++i)
		if (boxes[i].id<0 || boxes[i].id>=trees.Count())
			return false;
	Scene scene={nodes.Base(),leaves.Base(),faces.Base(),indices.Base(),edges.Base(),offsets,boxes.Base(),
		trees.Base(),bounds.Base(),triangles.Base(),nodes.Count(),leaves.Count(),faces.Count(),
		indices.Count(),edges.Count(),boxes.Count(),trees.Count(),bounds.Count(),triangles.Count()};
	if (!create)
		return leafCache.Matches(scene);
	leafPass.context=create(&scene);
	if (leafPass.context && !vertices)
		leafCache.Begin(scene,transferCommit);
	return leafPass.context!=NULL;
}

bool BeginLeafPass(bool check, bool vertices=false, size_t transferCommit=0)
{
	leafPass.check=check;
	leafPass.failed=0;
	leafPass.rays=leafPass.dispRays=leafPass.retries=leafPass.rewalks=0;
	leafPass.module=hammer_cuda::LoadCompanion();
	if (!leafPass.module)
		return false;
	auto create=reinterpret_cast<leafgpu::Create>(GetProcAddress(leafPass.module,"CreateLeafV5"));
	leafPass.trace=reinterpret_cast<leafgpu::Trace>(GetProcAddress(leafPass.module,vertices ? "TraceVertexBspV3" : "TraceLeafV5"));
	leafPass.destroy=reinterpret_cast<leafgpu::Destroy>(GetProcAddress(leafPass.module,"DestroyLeafV5"));
	return create && leafPass.trace && leafPass.destroy && PrepareLeafScene(create,vertices,transferCommit);
}

void FreeLeafPass()
{
	if (leafPass.context)
		leafPass.destroy(leafPass.context);
	leafPass.context=NULL;
	if (leafPass.module)
		FreeLibrary(leafPass.module);
	leafPass.module=NULL;
}

void EndLeafPass(const char *stage="leaf")
{
	if (leafPass.context)
	{
		leafCache.Finish(!leafPass.failed && !leafPass.retries);

		if (leafPass.check && (leafPass.failed || leafPass.retries || !leafPass.rays))
			Error("CUDA %s check incomplete (failure, CPU retries or no rays).\n",stage);
		if (leafPass.rewalks)
			Msg("CUDA vertex BSP: %lld ambiguous leaf paths resolved on CPU.\n",leafPass.rewalks);
		if (leafPass.failed)
			Warning("CUDA %s interrupted; affected work recomputed on CPU.\n",stage);
		else
			Msg("CUDA %s %s: %lld rays, %lld with displacement visits, %lld CPU retries.\n",stage,
				leafPass.check ? "verified" : "complete",leafPass.rays,leafPass.dispRays,leafPass.retries);
	}
	FreeLeafPass();
}

// Results are direction-major. Only expose them after a complete
// successful copy. On overflow keep CPU authority for that ray.
bool TraceLeafSamples(const Vector *points, int count, leafgpu::Batch *batch, int rays=leafgpu::Directions, const Vector *normals=NULL, int leaf=-1)
{
	if (InterlockedCompareExchange(&leafPass.failed,0,0))
		return false;
	leafgpu::Sample starts[leafgpu::MaxVertices];
	for (int i=0; i<count; ++i)
		starts[i]={LeafVec(points[i]),normals ? LeafVec(normals[i]) : leafgpu::Vec{}};
	const bool ambient = leaf>=0 && !normals && rays==leafgpu::Directions;
	bool loaded = ambient && leafCache.Load(leaf,starts,count,batch);
	if (!batch || (!loaded && !leafPass.trace(leafPass.context,starts,count,batch)))
	{
		InterlockedExchange(&leafPass.failed,1);
		return false;
	}
	if (ambient && !loaded)
		leafCache.Store(leaf,starts,count,*batch);
	const leafgpu::Hit *hits=batch->hits;
	int disp=0, retries=0, culled=0;
	for (int i=0; i<count*rays; ++i)
	{
		if (hits[i].surface.face==leafgpu::Retry)
			++retries;
		else if (hits[i].surface.face==leafgpu::BackFacing)
			++culled;
		else if (hits[i].flags & leafgpu::Visit)
			++disp;
	}
	InterlockedAdd64(&leafPass.dispRays,disp);
	InterlockedAdd64(&leafPass.retries,retries);
	InterlockedAdd64(&leafPass.rays,count*rays-retries-culled);
	return true;
}
}

bool vertex::BeginIndirect(bool check)
{
	if (BeginLeafPass(check,true))
		return true;
	EndLeafPass();
	return false;
}

void vertex::EndIndirect()
{
	EndLeafPass("vertex BSP");
}

void vertex::CountRewalk()
{
	InterlockedIncrement64(&leafPass.rewalks);
}

bool vertex::TraceIndirect(const Vector *points, const Vector *normals, int count, leafgpu::Batch *batch)
{
	return TraceLeafSamples(points,count,batch,leafgpu::VertexDirections,normals);
}
