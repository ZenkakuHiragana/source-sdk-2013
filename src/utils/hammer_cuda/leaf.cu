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
	out.s=s;
	out.t=t;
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
			out.face=index;
			out.fraction=f;
			return true;
		}
	}
	// Prefer ordinary surfaces. The last sky winding wins, with no UV.
	if (sky==Miss)
		return false;
	out.face=sky;
	out.flags=Sky;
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

__device__ bool leafHit(const Scene &s, int index, Vec o, Vec d, Vec inv, int2 &seen,
                        float lo, float hi, Hit &out, Batch &batch)
{
	Leaf leaf = s.leaves[index];
	// ClipRayToDispInLeaf tests the entire original ray in visit order,
	// not just [lo,hi]. The host resolves these visits before shading.
	// Remembering an ID is safe only after scheduling the entire leaf.
	// Eviction may add redundant visits but never loses a displacement.
	bool visit=false;
	for (int j=0; j<leaf.boxes; ++j)
	{
		const Box &box=s.boxes[leaf.firstBox+j];
		if (box.id!=seen.x && box.id!=seen.y && intersects(box,o,d,inv))
		{
			seen.y=seen.x;
			seen.x=box.id;
			visit=true;
			break;
		}
	}
	if (visit)
	{
		if (out.count==MaxDispLeaves)
		{
			out.face=Retry;
			return true;
		}
		if (out.count<InlineLeaves)
			out.leaves[out.count]=static_cast<unsigned short>(index);
		else
		{
			if (out.count==InlineLeaves)
				out.spill=atomicAdd(&batch.used,1);
			batch.trails[out.spill].leaves[out.count-InlineLeaves]=static_cast<unsigned short>(index);
		}
		++out.count;
	}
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
		if (mid<out.fraction && rectangle(face,add(o,mul(d,mid)),out))
		{
			out.fraction=mid;
			out.face=faceIndex;
		}
	}
	if (out.face!=Miss && visit)
		out.flags=DetailInLastLeaf;
	return out.face!=Miss;
}

struct Pending { int node, farChild; float mid, end; };
__device__ void walk(const Scene &s, Vec o, Vec d, Vec inv, Hit &out, Batch &batch)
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
					out.face=Retry;
					return;
				}
				bool side=front<0;
				float mid=b==0 ? 1.f : fminf(1.f,fmaxf(0.f,(n.distance-a)/b));
				todo[top++]={index,n.child[!side],mid,hi};
				index=n.child[side];
				hi=mid;
			}
		}
		if (leafHit(s,-1-index,o,d,inv,seen,lo,hi,out,batch) || !top)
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

__global__ void ambient(Scene scene, const Vec *origins, int count, Batch *out, const unsigned *rcp)
{
	int i=blockIdx.x*blockDim.x+threadIdx.x;
	if (i>=count*Directions)
		return;
	// Adjacent lanes share one direction in one leaf.
	int j=i/count;
	Vec start=origins[i-j*count];
	Vec delta=sub(add(start,scene.offsets[j]),start);
	Hit &hit=out->hits[i];
	hit.face=Miss;
	hit.fraction=1.f;
	hit.flags=hit.count=0;
	Vec inv={sse_rcp::reciprocal(delta.x,rcp),sse_rcp::reciprocal(delta.y,rcp),sse_rcp::reciprocal(delta.z,rcp)};
	walk(scene,start,delta,inv,hit,*out);
}

// One stream and a fixed staging area per pass. CPU workers perform
// displacement and lightmap work concurrently outside the submission lock.
struct Context
{
	Scene scene = {};
	SRWLOCK lock = SRWLOCK_INIT;
	cudaStream_t stream = nullptr;
	Vec *origins = nullptr;
	const unsigned *rcp = nullptr;
	Batch *result = nullptr, *staging = nullptr;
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
		const int bytes=sizeof(Batch);
		unsigned seeds[sse_rcp::Seeds];
		return sse_rcp::build(seeds) && cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess
			&& upload(rcp,seeds,sse_rcp::Seeds)
			&& upload(scene.boxes,s.boxes,s.boxCount)
			&& upload(scene.nodes,s.nodes,s.nodeCount)
			&& upload(scene.leaves,s.leaves,s.leafCount)
			&& upload(scene.faces,s.faces,s.faceCount)
			&& upload(scene.indices,s.indices,s.indexCount)
			&& upload(scene.edges,s.edges,s.edgeCount)
			&& upload(scene.offsets,s.offsets,Directions)
			// The nonblocking stream does not wait on default-stream uploads.
			&& cudaStreamSynchronize(nullptr)==cudaSuccess
			&& cudaMalloc(&origins,sizeof(Vec)*MaxSamples)==cudaSuccess
			&& cudaMalloc(&result,bytes)==cudaSuccess
			&& cudaMallocHost(&staging,bytes)==cudaSuccess;
	}

	~Context()
	{
		if (stream) cudaStreamDestroy(stream);
		if (staging) cudaFreeHost(staging);
		if (result) cudaFree(result);
		if (origins) cudaFree(origins);
		if (rcp) cudaFree((void *)rcp);
		if (scene.boxes) cudaFree((void *)scene.boxes);
		if (scene.nodes) cudaFree((void *)scene.nodes);
		if (scene.leaves) cudaFree((void *)scene.leaves);
		if (scene.faces) cudaFree((void *)scene.faces);
		if (scene.indices) cudaFree((void *)scene.indices);
		if (scene.edges) cudaFree((void *)scene.edges);
		if (scene.offsets) cudaFree((void *)scene.offsets);
	}

	bool execute(const Vec *in, int count, Batch *out)
	{
		if (cudaMemsetAsync(&result->used,0,sizeof(int),stream)!=cudaSuccess ||
			cudaMemcpyAsync(origins,in,sizeof(Vec)*count,cudaMemcpyHostToDevice,stream)!=cudaSuccess)
			return false;
		ambient<<<(Directions*count+127)/128,128,0,stream>>>(scene,origins,count,result,rcp);
		size_t bytes=offsetof(Batch,hits)+sizeof(Hit)*Directions*count;
		if (cudaGetLastError()!=cudaSuccess ||
			cudaMemcpyAsync(staging,result,bytes,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
			cudaStreamSynchronize(stream)!=cudaSuccess)
			return false;
		if (staging->used<0 || staging->used>count*Directions)
			return false;
		memcpy(out,staging,bytes);
		if (staging->used)
		{
			size_t extra=sizeof(Trail)*staging->used;
			if (cudaMemcpyAsync(staging->trails,result->trails,extra,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
				cudaStreamSynchronize(stream)!=cudaSuccess)
				return false;
			memcpy(out->trails,staging->trails,extra);
		}
		return true;
	}
};
}

extern "C" __declspec(dllexport) void *CreateLeafV3(const leafgpu::Scene *s)
{
	auto *c = new(std::nothrow) leafgpu::Context;
	if (c && c->init(*s))
		return c;
	delete c;
	return nullptr;
}

extern "C" __declspec(dllexport) int TraceLeafV3(void *handle, const leafgpu::Vec *in, int count, leafgpu::Batch *out)
{
	if (count<1 || count>leafgpu::MaxSamples)
		return 0;
	auto *c=static_cast<leafgpu::Context *>(handle);
	AcquireSRWLockExclusive(&c->lock);
	bool ok=!c->failed && c->execute(in,count,out);
	// A launch or download can fail after an asynchronous copy from
	// the caller's input. Drain it before that storage can be reused.
	if (!ok && !c->failed)
		cudaStreamSynchronize(c->stream);
	c->failed=!ok;
	ReleaseSRWLockExclusive(&c->lock);
	return ok;
}

extern "C" __declspec(dllexport) void DestroyLeafV3(void *handle)
{
	delete static_cast<leafgpu::Context *>(handle);
}
