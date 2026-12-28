#include "leaf.h"
#include "sse_rcp.cuh"
#include <cuda_runtime.h>
#include <cfloat>
#include <new>
#include <cstring>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace leafgpu
{
__device__ inline Vec sub(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ inline Vec add(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ inline Vec mul(Vec v, float c) { return {v.x*c,v.y*c,v.z*c}; }
__device__ inline float dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ inline float axis(Vec v, int n) { return n==0 ? v.x : n==1 ? v.y : v.z; }
__device__ inline Vec normal(Vec a, Vec b)
{
	Vec n = {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
	return mul(n,1.f/(sqrtf(dot(n,n))+FLT_EPSILON));
}

// PointInWinding compares each normalized edge cross product to the
// first one, not a plane normal. The host already removed collinear points.
__device__ bool insideSky(Vec p, const Vec *v, int count)
{
	Vec ref = normal(sub(v[1],v[0]),sub(p,v[0]));
	for (int i=1; i<count; ++i)
	{
		Vec n = normal(sub(v[i+1==count ? 0 : i+1],v[i]),sub(p,v[i]));
		if (dot(n,ref)<0)
			return false;
	}
	return true;
}

__device__ bool rectangle(const Face &face, Vec pt, Hit &out)
{
	float s = dot(pt,face.s) + face.sOffset;
	float t = dot(pt,face.t) + face.tOffset;
	if (s<face.mins[0] || t<face.mins[1])
		return false;
	s -= face.mins[0];
	t -= face.mins[1];
	if (s>face.size[0] || t>face.size[1])
		return false;
	out.surface.s=s;
	out.surface.t=t;
	return true;
}

__device__ bool nodeHit(const Scene &s, const Node &node, Vec pt, float f, Hit &out)
{
	int sky = Miss;
	for (int i=0; i<node.count; ++i)
	{
		int index = s.indices[node.first+i];
		const Face &face = s.faces[index];
		if (face.edges)
		{
			if (insideSky(pt,s.edges+face.firstEdge,face.edges))
				sky=index;
		}
		else if (rectangle(face,pt,out))
		{
			out.surface.face=index;
			out.surface.fraction=f;
			return true;
		}
	}
	// Prefer ordinary surfaces. The last sky winding wins, with no UV.
	if (sky==Miss)
		return false;
	out.surface.face=sky;
	out.flags|=Sky;
	return true;
}

// Equivalent to the SDK's SIMD IsBoxIntersectingRay check at the
// entry to CDispCollTree::AABBTree_Ray. Ignore axes which cross neither
// boundary of the expanded box, including stationary in-box components.
__device__ bool intersects(const Box &box, Vec o, Vec d, Vec inv)
{
	float lo=0, hi=1;
#pragma unroll
	for (int i=0; i<3; ++i)
	{
		float a=(axis(box.mins,i)-axis(o,i))-0.03125f;
		float b=(axis(box.maxs,i)-axis(o,i))+0.03125f;
		float v=axis(d,i);
		if ((0<a && v<a) || (0>b && v>b))
			return false;
		if ((0<a)!=(v<a) || (0>b)!=(v>b))
		{
			float t=a*axis(inv,i), u=b*axis(inv,i);
			lo=fmaxf(lo,fminf(t,u));
			hi=fminf(hi,fmaxf(t,u));
		}
	}
	return lo<=hi;
}

// Same slabs as IntersectRayWithFourBoxes. Ray_t::InvDelta uses
// actual division here (unlike the SIMD top-level bounds test).
__device__ inline bool childHit(const Bounds &box, Vec start, Vec inv)
{
	float lo=0.f, hi=1.f;
#pragma unroll
	for (int j=0; j<3; ++j)
	{
		float a=((axis(box.mins,j)-axis(start,j))-0.03125f)*axis(inv,j);
		float b=((axis(box.maxs,j)-axis(start,j))+0.03125f)*axis(inv,j);
		lo=fmaxf(lo,fminf(a,b));
		hi=fminf(hi,fmaxf(a,b));
	}
	return lo<=hi;
}

__device__ inline Vec cross3(Vec a, Vec b)
{
	return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}

__device__ inline void terrainTriangle(const TerrainTriangle &t, int face, Vec o, Vec d, Hit &out)
{
	Vec e1=sub(t.b.pos,t.a.pos), e2=sub(t.c.pos,t.a.pos);
	Vec x=cross3(d,e2);
	float det=dot(x,e1);
	if (fabsf(det)<1.e-6f)
		return;
	float inv=1.f/det;
	Vec offset=sub(o,t.a.pos);
	float u=dot(x,offset)*inv;
	Vec y=cross3(offset,e1);
	float v=dot(y,d)*inv;
	if (!(u>=0 && v>=0 && u+v<=1.f))
		return;
	float distance=dot(y,e2)*inv;
	if (distance>0 && distance<out.surface.fraction)
	{
		out.surface.fraction=distance;
		out.surface.face=face;
		out.surface.s=(t.a.s+u*(t.b.s-t.a.s))+v*(t.c.s-t.a.s);
		out.surface.t=(t.a.t+u*(t.b.t-t.a.t))+v*(t.c.t-t.a.t);
	}
}

__device__ inline void terrainHit(const Scene &s, const Terrain &tree, Vec o, Vec d, Hit &out)
{
	Vec inv={d.x==0 ? FLT_MAX : 1.f/d.x, d.y==0 ? FLT_MAX : 1.f/d.y, d.z==0 ? FLT_MAX : 1.f/d.z};
	// Every leaf is at the same depth. Walking children in ascending
	// order reproduces the SDK's BFS leaf order and strict tie breaks.
	// Node 0 is the root. Every other node has exactly one parent.
	int node=1;
	for (;;)
	{
		if (childHit(s.bounds[tree.firstBound+node-1],o,inv))
		{
			if (node<tree.nodes)
			{
				node=4*node+1;
				continue;
			}
			int first=tree.firstTriangle+2*(node-tree.nodes);
			terrainTriangle(s.triangles[first],tree.face,o,d,out);
			terrainTriangle(s.triangles[first+1],tree.face,o,d,out);
		}
		while ((node&3)==0)
		{
			node=(node-1)/4;
			if (!node)
				return;
		}
		++node;
	}
}

template<bool Vertex>
__device__ bool leafHit(const Scene &s, int index, Vec o, Vec d, Vec inv, int2 &seen,
                        float lo, float hi, Hit &out)
{
	Leaf leaf = s.leaves[index];
	for (int i=0; i<leaf.count; ++i)
	{
		int faceIndex = s.indices[leaf.first+i];
		const Face &face = s.faces[faceIndex];
		float delta=dot(face.normal,d);
		if (delta>0)
			continue;
		float start=dot(o,face.normal);
		float front=start+lo*delta-face.distance;
		float back=start+hi*delta-face.distance;
		if ((front<0)==(back<0))
			continue;
		float f=front/(front-back);
		float mid=lo*(1.f-f)+hi*f;
		if (mid<out.surface.fraction && rectangle(face,add(o,mul(d,mid)),out))
		{
			out.surface.fraction=mid;
			out.surface.face=faceIndex;
		}
	}
	// All detail brushes precede all displacements within this leaf.
	// Each displacement always tests the entire ray, so a repeated ID
	// cannot improve its own result (strict <) even after eviction.
	for (int j=0; j<leaf.boxes; ++j)
	{
		const Box &box=s.boxes[leaf.firstBox+j];
		if (box.id==seen.x || box.id==seen.y || !intersects(box,o,d,inv))
			continue;
		seen.y=seen.x;
		seen.x=box.id;
		out.flags|=Visit;
		const Terrain &tree=s.terrain[box.id];
		if (tree.face>=0)
			terrainHit(s,tree,o,d,out);
	}
	if (out.surface.face==Miss)
		return false;
	if (!Vertex)
		return true;
	if (out.first.face!=Miss)
	{
		out.flags|=NeedMore;
		return true;
	}
	out.first=out.surface;
	// A later leaf only matters if its hit is strictly closer. The
	// next node surface, on the other hand, may be farther.
	out.surface.face=Miss;
	return false;
}

struct Pending { int node, farChild; float mid, end; };
template<bool Vertex>
__device__ void walk(const Scene &s, Vec o, Vec d, Vec inv, Hit &out)
{
	// Iterative form of bsplib.cpp:EnumerateNodesAlongRay_R. The split
	// fraction is clamped to the original ray, not to the current span.
	const float eps=0.03125f;
	const int depth=48;
	Pending todo[depth];
	int top=0, index=0;
	int2 seen={-1,-1};
	float lo=0, hi=1;
	for (;;)
	{
		while (index>=0)
		{
			const Node &n=s.nodes[index];
			float a = n.axis<=2 ? axis(o,n.axis) : dot(o,n.normal);
			float b = n.axis<=2 ? axis(d,n.axis) : dot(d,n.normal);
			float front=a+lo*b-n.distance;
			float back=a+hi*b-n.distance;
			if (front<=-eps && back<=-eps)
				index=n.child[1];
			else if (front>=eps && back>=eps)
				index=n.child[0];
			else
			{
				if (top==depth)
				{
					out.surface.face=Retry;
					return;
				}
				bool side=front<0;
				float mid=b==0 ? 1.f : fminf(1.f,fmaxf(0.f,(n.distance-a)/b));
				todo[top++]={index,n.child[!side],mid,hi};
				index=n.child[side];
				hi=mid;
			}
		}
		if (leafHit<Vertex>(s,-1-index,o,d,inv,seen,lo,hi,out) || !top)
			return;
		Pending p=todo[--top];
		const Node &n=s.nodes[p.node];
		if (n.count && nodeHit(s,n,add(o,mul(d,p.mid)),p.mid,out))
			return;
		index=p.farChild;
		lo=p.mid;
		hi=p.end;
	}
}

template<int Rays>
__global__ void ambient(Scene scene, const Sample *origins, int count, Batch *out, const unsigned *rcp)
{
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	if (i>=count*Rays)
		return;
	// Adjacent lanes share one direction in one leaf.
	int j=i/count;
	const Sample &sample=origins[i-j*count];
	Vec start=sample.point;
	Vec delta=sub(add(start,scene.offsets[j]),start);
	Hit hit;
	hit.surface={Miss,1.f,0.f,0.f};
	hit.first={Miss,1.f,0.f,0.f};
	hit.flags=0;
	// Offsets are already scaled by MAX_TRACE_LENGTH. Reject only
	// clearly back-facing directions. The host checks actual validity
	// independently and can retrace a disputed sample.
	if (Rays==VertexDirections && dot(sample.normal,scene.offsets[j]) < -1.f)
	{
		hit.surface.face=BackFacing;
		out->hits[i]=hit;
		return;
	}
	Vec inv={sse_rcp::reciprocal(delta.x,rcp),sse_rcp::reciprocal(delta.y,rcp),sse_rcp::reciprocal(delta.z,rcp)};
	walk<Rays==VertexDirections>(scene,start,delta,inv,hit);
	out->hits[i]=hit;
}

// An in-flight call owns its stream and both staging buffers until the
// copy is complete. Only the uploaded scene and reciprocal table are shared.
struct Lane
{
	cudaStream_t stream = nullptr;
	Sample *origins = nullptr;
	Batch *result = nullptr, *staging = nullptr;
	bool busy = false;

	cudaError_t init()
	{
		cudaError_t rc = cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking);
		if (rc == cudaSuccess) rc = cudaMalloc(&origins,sizeof(Sample)*MaxVertices);
		if (rc == cudaSuccess) rc = cudaMalloc(&result,sizeof(Batch));
		if (rc == cudaSuccess) rc = cudaMallocHost(&staging,sizeof(Batch));
		return rc;
	}
	void release()
	{
		if (stream) cudaStreamDestroy(stream);
		if (staging) cudaFreeHost(staging);
		if (result) cudaFree(result);
		if (origins) cudaFree(origins);
		stream = nullptr;
		staging = result = nullptr;
		origins = nullptr;
	}
};

struct Context
{
	Scene scene = {};
	SRWLOCK lock = SRWLOCK_INIT;
	CONDITION_VARIABLE ready = CONDITION_VARIABLE_INIT;
	Lane lanes[2];
	int slots = 0;

	Lane *available()
	{
		for (int i=0; i<slots; ++i)
			if (!lanes[i].busy)
				return &lanes[i];
		return nullptr;
	}
	const unsigned *rcp = nullptr;
	bool failed = false;

	template<class T> bool upload(const T *&to, const T *from, int count)
	{
		if (!count)
			return true;
		T *mem=nullptr;
		if (cudaMalloc(&mem,sizeof(T)*count)!=cudaSuccess)
			return false;
		to=mem;
		return cudaMemcpy(mem,from,sizeof(T)*count,cudaMemcpyHostToDevice)==cudaSuccess;
	}

	bool init(const Scene &s)
	{
		unsigned seeds[sse_rcp::Seeds];
		if (!(sse_rcp::build(seeds)
			&& upload(rcp,seeds,sse_rcp::Seeds)
			&& upload(scene.terrain,s.terrain,s.terrainCount)
			&& upload(scene.bounds,s.bounds,s.boundCount)
			&& upload(scene.triangles,s.triangles,s.triangleCount)
			&& upload(scene.boxes,s.boxes,s.boxCount)
			&& upload(scene.nodes,s.nodes,s.nodeCount)
			&& upload(scene.leaves,s.leaves,s.leafCount)
			&& upload(scene.faces,s.faces,s.faceCount)
			&& upload(scene.indices,s.indices,s.indexCount)
			&& upload(scene.edges,s.edges,s.edgeCount)
			&& upload(scene.offsets,s.offsets,Directions)
			// Nonblocking streams do not wait on default-stream uploads.
			&& cudaStreamSynchronize(nullptr)==cudaSuccess))
			return false;
		for (Lane &lane : lanes)
		{
			cudaError_t rc = lane.init();
			if (rc != cudaSuccess)
			{
				if (!slots || rc != cudaErrorMemoryAllocation)
					return false;
				cudaGetLastError();
				lane.release();
				break;
			}
			++slots;
		}
		return true;
	}

	~Context()
	{
		for (Lane &lane : lanes)
			lane.release();
		if (rcp) cudaFree((void *)rcp);
		if (scene.terrain) cudaFree((void *)scene.terrain);
		if (scene.bounds) cudaFree((void *)scene.bounds);
		if (scene.triangles) cudaFree((void *)scene.triangles);
		if (scene.boxes) cudaFree((void *)scene.boxes);
		if (scene.nodes) cudaFree((void *)scene.nodes);
		if (scene.leaves) cudaFree((void *)scene.leaves);
		if (scene.faces) cudaFree((void *)scene.faces);
		if (scene.indices) cudaFree((void *)scene.indices);
		if (scene.edges) cudaFree((void *)scene.edges);
		if (scene.offsets) cudaFree((void *)scene.offsets);
	}

	template<int Rays>
	bool execute(Lane &lane, const Sample *in, int count, Batch *out)
	{
		cudaStream_t stream = lane.stream;
		Sample *origins = lane.origins;
		Batch *result = lane.result, *staging = lane.staging;
		if (cudaMemcpyAsync(origins,in,sizeof(Sample)*count,cudaMemcpyHostToDevice,stream)!=cudaSuccess)
			return false;
		ambient<Rays><<<(Rays*count+127)/128,128,0,stream>>>(scene,origins,count,result,rcp);
		size_t bytes=sizeof(Hit)*Rays*count;
		if (cudaGetLastError()!=cudaSuccess ||
			cudaMemcpyAsync(staging,result,bytes,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
			cudaStreamSynchronize(stream)!=cudaSuccess)
			return false;
		memcpy(out->hits,staging->hits,bytes);
		return true;
	}
};
}

extern "C" __declspec(dllexport) void *CreateLeafV5(const leafgpu::Scene *s)
{
	auto *c = new(std::nothrow) leafgpu::Context;
	if (c && c->init(*s))
		return c;
	delete c;
	return nullptr;
}

template<int Rays, int Capacity>
static int traceBatch(void *handle, const leafgpu::Sample *in, int count, leafgpu::Batch *out)
{
	if (count<1 || count>Capacity)
		return 0;
	auto *c=static_cast<leafgpu::Context *>(handle);
	AcquireSRWLockExclusive(&c->lock);
	leafgpu::Lane *lane = nullptr;
	while (!c->failed && !(lane=c->available()))
		SleepConditionVariableSRW(&c->ready,&c->lock,INFINITE,0);
	if (c->failed)
	{
		ReleaseSRWLockExclusive(&c->lock);
		return 0;
	}
	lane->busy=true;
	ReleaseSRWLockExclusive(&c->lock);

	// Always drain our own stream on failure: the caller's sample array
	// may be on its stack. Do not release or cancel another driver's lane.
	bool ok=c->execute<Rays>(*lane,in,count,out);
	if (!ok)
		cudaStreamSynchronize(lane->stream);
	AcquireSRWLockExclusive(&c->lock);
	lane->busy=false;
	c->failed |= !ok;
	ok = !c->failed;
	if (ok)
		WakeConditionVariable(&c->ready);
	else
		WakeAllConditionVariable(&c->ready);
	ReleaseSRWLockExclusive(&c->lock);
	return ok;
}

extern "C" __declspec(dllexport) int TraceLeafV5(void *handle, const leafgpu::Sample *in, int count, leafgpu::Batch *out)
{
	return traceBatch<leafgpu::Directions,leafgpu::MaxSamples>(handle,in,count,out);
}

extern "C" __declspec(dllexport) int TraceVertexBspV3(void *handle, const leafgpu::Sample *in, int count, leafgpu::Batch *out)
{
	return traceBatch<leafgpu::VertexDirections,leafgpu::MaxVertices>(handle,in,count,out);
}

extern "C" __declspec(dllexport) void DestroyLeafV5(void *handle)
{
	delete static_cast<leafgpu::Context *>(handle);
}
