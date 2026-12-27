#include "sky.h"
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <new>
#include <immintrin.h>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace sky
{
// Geometry is the SDK's own optimized tree. The CPU does not intersect each
// ray independently: even an inactive lane may hit a triangle in a leaf
// visited on behalf of another lane. Keep each SSE packet in four CUDA lanes.
enum { MaxBatch = 128, Depth = 24, Radius = 128, Seeds = 4096 };
struct Scale { float length, inverse, rsqrt; };
struct Tables
{
	Scale lengths[2 * Radius + 1];
	unsigned rcp[Seeds];
	unsigned middle;
};
struct Data
{
	Vec mins, maxs;
	float length, epsilon;
	int skyFlag;
	const Tables *math;
	const Vec *directions;
	const Node *nodes;
	const int *indices;
	const Triangle *triangles;
};
__device__ inline float axis(Vec v, int i)
{
	return i == 0 ? v.x : (i == 1 ? v.y : v.z);
}
__device__ inline Vec add(Vec a, Vec b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ inline Vec sub(Vec a, Vec b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ inline Vec mul(Vec v, float f) { return {v.x*f, v.y*f, v.z*f}; }
__device__ inline float dot(Vec a, Vec b) { return (a.x*b.x + a.y*b.y) + a.z*b.z; }

// Match ReciprocalSaturateSIMD, including the host's estimate and its
// Newton step. An ordinary correctly-rounded 1/x is NOT equivalent.
__device__ inline float reciprocal(float a, const Tables *t)
{
	if (a == 0.0f)
		a = copysignf(FLT_EPSILON, a);
	unsigned bits = __float_as_uint(a);
	unsigned exp = (bits >> 23) & 255;
	unsigned seed = t->rcp[(bits >> 11) & (Seeds-1)] + ((127u-exp) << 23);
	float r = __uint_as_float(seed | (bits & 0x80000000u));
	return (r+r) - a*(r*r);
}
__device__ inline bool invalid(float v)
{
	return !(fabsf(v) <= 2.0f && (v == 0 || fabsf(v) > 1.e-15f));
}

struct Pending { int index; float lo, hi; };

__device__ inline void hitTriangle(const Triangle &tri, Vec start, Vec dir,
								 float &distance, int &id)
{
	// raytrace.cpp's FourZeros (also used for both edge tests) is 1e-10.
	const float eps = 1.0e-10f;
	float d = dot(dir, tri.normal);
	if (!(fabsf(d) > eps) || tri.id == -1)
		return;
	float t = (tri.dist - dot(start, tri.normal)) / d;
	if (!(t > eps && t < distance))
		return;
	float x = axis(start, tri.c0) + t * axis(dir, tri.c0);
	float y = axis(start, tri.c1) + t * axis(dir, tri.c1);
	float a = (tri.edge[0]*x + tri.edge[1]*y) + tri.edge[2];
	float b = (tri.edge[3]*x + tri.edge[4]*y) + tri.edge[5];
	if (a >= eps && b >= eps && b+a <= 1.f)
	{
		distance = t;
		id = tri.id;
	}
}

// Return one visibility bit per lane, or Retry for the whole packet. No
// callbacks here: with texture coverage enabled VRAD keeps the CPU path.
__device__ inline int walk(const Data &s, unsigned mask, Vec start, Vec dir,
                           float length, int signs, int allowFlags)
{
	Vec inv = {reciprocal(dir.x,s.math), reciprocal(dir.y,s.math), reciprocal(dir.z,s.math)};
	float lo = 0, hi = length;
#pragma unroll
	for (int i=0; i<3; ++i)
	{
		float a = (axis(s.mins,i)-axis(start,i))*axis(inv,i);
		float b = (axis(s.maxs,i)-axis(start,i))*axis(inv,i);
		lo = fmaxf(lo, fminf(a,b));
		hi = fminf(hi, fmaxf(a,b));
	}
	if (!__any_sync(mask,lo<=hi))
		return 1;
	Pending stack[Depth];
	int top = 0, current = 0, hit = -1;
	float closest = 1.e23f;
	for (;;)
	{
		Node node = s.nodes[current];
		int dim = node.children & 3;
		int left = node.children >> 2;
		if (dim != 3)
		{
			float t = (node.split - axis(start,dim)) * axis(inv,dim);
			int side = (signs >> dim) & 1;
			if (!__any_sync(mask, lo<=hi && t>=lo))
			{
				current = left + (side^1);
				lo = fmaxf(lo,t);
				continue;
			}
			if (__any_sync(mask, lo<=hi && t<=hi))
			{
				if (top == Depth)
					return Retry;
				stack[top++] = {left+(side^1), fmaxf(lo,t), hi};
			}
			current = left + side;
			hi = fminf(hi,t);
			continue;
		}
		// Opaque triangles are idempotent: a repeated hit cannot beat
		// itself (strict less-than). The CPU's mailbox isn't needed.
		for (int i=0; i<node.count; ++i)
			hitTriangle(s.triangles[s.indices[left+i]],start,dir,closest,hit);
		if (node.count && !__any_sync(mask,hi <= closest))
			break;
		if (!top)
			break;
		Pending p = stack[--top];
		current = p.index;
		lo = p.lo;
		hi = p.hi;
	}
	return hit == -1 || !(closest < length) || (hit & allowFlags);
}

__device__ int trace(const Data &s, unsigned mask, Vec start, Vec delta, float &invNorm)
{
	unsigned idx = __float_as_uint(dot(delta,delta)) - s.math->middle + Radius;
	if (__any_sync(mask, idx > 2*Radius))
		return Retry;
	Scale scale = s.math->lengths[idx];
	invNorm = scale.rsqrt;
	Vec dir = mul(delta, scale.inverse);
	int signs = (__float_as_uint(dir.x) >> 31) | ((__float_as_uint(dir.y) >> 31) << 1)
	          | ((__float_as_uint(dir.z) >> 31) << 2);
	int first = __shfl_sync(mask, signs, 0, 4);
	if (__any_sync(mask, signs != first || invalid(dir.x) || invalid(dir.y) || invalid(dir.z)))
		return Retry;
	return walk(s,mask,start,dir,scale.length,signs,s.skyFlag);
}

// Match AddToRayStream + FlushStreamEntry. The sign bucket was chosen
// before normalization (negative zero is in the positive half). In
// particular, hitting a sky triangle does *not* pass a transfer ray.
__global__ void segments(Data s, const Vec *points, const SegmentPacket *packets,
                         int count, unsigned char *output)
{
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	int j = i >> 2;
	if (j >= count)
		return;
	const SegmentPacket &p = packets[j];
	Vec start = points[p.from];
	Vec delta = sub(points[p.to[i&3]],start);
	float length = __fsqrt_rn(dot(delta,delta));
	unsigned mask = 15u << (i&28);
	int signs = (delta.x<0) | ((delta.y<0)<<1) | ((delta.z<0)<<2);
	int result = Retry;
	if (!__any_sync(mask, !(length>=1.e-12f && length<1.e12f)))
	{
		Vec dir = mul(delta,reciprocal(length,s.math));
		if (!__any_sync(mask, invalid(dir.x) || invalid(dir.y) || invalid(dir.z)))
			result = walk(s,mask,start,dir,length,signs,0);
	}
	unsigned bits = __ballot_sync(mask,result != 0);
	if ((i & 3)==0)
		output[j] = result == Retry ? Retry : ((bits & mask) >> (i & 28));
}

__global__ void visibility(Data s, const Probe *input, int count, int stride, unsigned char *output)
{
	int i = blockIdx.x*blockDim.x+threadIdx.x;
	int j = (i>>2)/stride;
	int k = (i>>2)%stride;
	if (k >= count || j >= Directions)
		return;
	int lane = i & 3;
	unsigned mask = 15u << (i & 28);
	const Probe &p = input[k];
	Vec n = s.directions[j];
	int result = Skipped;
	if (__any_sync(mask, -dot(n,p.normal[lane]) > s.epsilon))
	{
		Vec origin = p.position[lane];
		Vec delta = sub(add(mul(n,-s.length),origin),origin);
		float invNorm;
		int sees = trace(s, mask, origin, delta, invNorm);
		if (sees != Retry && p.recurse && __any_sync(mask, sees))
		{
			Vec sky = p.skyOrigin[lane];
			Vec end = add(mul(mul(delta,invNorm),s.length),sky);
			int skySees = trace(s, mask, sky, sub(end,sky), invNorm);
			sees = skySees == Retry ? Retry : (sees & skySees);
		}
		unsigned bits = __ballot_sync(mask, sees != 0);
		result = sees == Retry ? Retry : ((bits & mask) >> (i & 28));
	}
	if (lane == 0)
		output[k*Directions+j] = static_cast<unsigned char>(result);
}

// The probe length is fixed; float roundoff changes its squared length by
// only a few ULPs. Store the exact SSE answers over a bounded window and
// re-run outliers on the CPU instead of extrapolating.
static bool makeTables(Tables &t, float length)
{
	float center = length*length;
	memcpy(&t.middle, &center, sizeof(center));
	for (int j=0; j<=2*Radius; ++j)
	{
		unsigned u = t.middle + j - Radius;
		float f;
		memcpy(&f,&u,sizeof(f));
		__m128 sq = _mm_set1_ps(f);
		__m128 len = _mm_sqrt_ps(sq);
		__m128 r = _mm_rcp_ps(len);
		__m128 inverse = _mm_sub_ps(_mm_add_ps(r,r), _mm_mul_ps(len,_mm_mul_ps(r,r)));
		__m128 q = _mm_rsqrt_ps(sq);
		__m128 factor = _mm_sub_ps(_mm_set1_ps(3), _mm_mul_ps(sq,_mm_mul_ps(q,q)));
		__m128 invNorm = _mm_mul_ps(_mm_set1_ps(.5f), _mm_mul_ps(q,factor));
		t.lengths[j] = {_mm_cvtss_f32(len),_mm_cvtss_f32(inverse),_mm_cvtss_f32(invNorm)};
	}
	// RCPPS is implementation-specific. Prove that the top 12 significand
	// bits suffice on this host before using this representation.
	for (int i=0; i<Seeds; ++i)
	{
		int base = 0x3f800000 + (i<<11);
		__m128 seed = _mm_rcp_ps(_mm_castsi128_ps(_mm_set1_epi32(base)));
		t.rcp[i] = _mm_cvtsi128_si32(_mm_castps_si128(seed));
		for (int k=0; k<2048; k+=4)
		{
			int x = base+k;
			__m128 a = _mm_rcp_ps(_mm_castsi128_ps(_mm_setr_epi32(x,x+1,x+2,x+3)));
			if (_mm_movemask_ps(_mm_cmpeq_ps(seed,a)) != 15)
				return false;
		}
	}
	return true;
}

struct Request
{
	const void *input;
	int count;
	unsigned char *out;
	Request *next = nullptr;
	CONDITION_VARIABLE ready = CONDITION_VARIABLE_INIT;
	bool done = false;
};

struct Context
{
	Data data = {};
	Stats stats = {};
	SRWLOCK lock = SRWLOCK_INIT;
	Request *head = nullptr, *tail = nullptr;
	bool failed = false;
	const Vec *points = nullptr;
	int capacity = MaxBatch, inSize = sizeof(Probe), outSize = Directions;
	unsigned char *in = nullptr, *hostIn = nullptr;
	unsigned char *out = nullptr, *hostOut = nullptr;
	cudaStream_t stream = nullptr;

	template<typename T>
	bool upload(const T *&dst, const T *src, int count)
	{
		T *p = nullptr;
		if (count <= 0 || cudaMalloc(&p, size_t(count)*sizeof(T)) != cudaSuccess)
			return false;
		dst = p;
		return cudaMemcpy(p,src,size_t(count)*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
	}
	bool init(const Scene &s, const Vec *origins = nullptr, int count = 0)
	{
		if (origins)
		{
			if (!upload(points,origins,count))
				return false;
			capacity = MaxSegments;
			inSize = sizeof(SegmentPacket);
			outSize = 1;
		}
		Tables tables;
		if (!makeTables(tables,origins ? 1.f : s.length))
			return false;
		data.mins=s.mins;
		data.maxs=s.maxs;
		data.length=s.length;
		data.epsilon=s.epsilon;
		data.skyFlag=s.skyFlag;
		return cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess
		    && upload(data.nodes,s.nodes,s.nNodes)
		    && upload(data.triangles,s.triangles,s.nTriangles)
		    && upload(data.indices,s.indices,s.nIndices)
		    && (origins || upload(data.directions,s.directions,Directions))
		    && upload(data.math,&tables,1)
		    && cudaMalloc(&in,capacity*inSize)==cudaSuccess
		    && cudaMalloc(&out,capacity*outSize)==cudaSuccess
		    && cudaMallocHost(&hostIn,capacity*inSize)==cudaSuccess
		    && cudaMallocHost(&hostOut,capacity*outSize)==cudaSuccess;
	}
	~Context()
	{
		if (stream)
		{
			cudaStreamSynchronize(stream);
			cudaStreamDestroy(stream);
		}
		if (in) cudaFree(in);
		if (out) cudaFree(out);
		if (hostIn) cudaFreeHost(hostIn);
		if (hostOut) cudaFreeHost(hostOut);
		if (points) cudaFree((void *)points);
		if (data.nodes) cudaFree((void *)data.nodes);
		if (data.triangles) cudaFree((void *)data.triangles);
		if (data.indices) cudaFree((void *)data.indices);
		if (data.directions) cudaFree((void *)data.directions);
		if (data.math) cudaFree((void *)data.math);
	}
	bool execute(int count)
	{
		if (cudaMemcpyAsync(in,hostIn,count*inSize,cudaMemcpyHostToDevice,stream)!=cudaSuccess)
			return false;
		if (points)
			segments<<<(count*4+127)/128,128,0,stream>>>(data,points,
				reinterpret_cast<const SegmentPacket *>(in),count,out);
		else
		{
			int stride = (count+7)&~7;
			visibility<<<(Directions*stride*4+127)/128,128,0,stream>>>(data,
				reinterpret_cast<const Probe *>(in),count,stride,out);
		}
		return cudaGetLastError()==cudaSuccess
		    && cudaMemcpyAsync(hostOut,out,count*outSize,cudaMemcpyDeviceToHost,stream)==cudaSuccess
		    && cudaStreamSynchronize(stream)==cudaSuccess;
	}

	// The head worker is the GPU driver for this batch. Its request stays
	// linked during the launch; arrivals join the next batch, never the
	// in-flight one. Even the last worker on a map can make progress alone.
	bool submit(Request &r)
	{
		AcquireSRWLockExclusive(&lock);
		if (failed)
		{
			ReleaseSRWLockExclusive(&lock);
			return false;
		}
		if (tail) tail->next = &r;
		else head = &r;
		tail = &r;
		while (!r.done && head != &r)
			SleepConditionVariableSRW(&r.ready,&lock,INFINITE,0);
		if (!r.done)
		{
			int n=0;
			for (Request *q=head; q && n+q->count<=capacity; q=q->next)
			{
				memcpy(hostIn+n*inSize,q->input,q->count*inSize);
				n+=q->count;
			}
			ReleaseSRWLockExclusive(&lock);
			bool ok=execute(n);
			AcquireSRWLockExclusive(&lock);
			failed = !ok;
			++stats.batches;
			stats.packets += n;
			for (int i=0; head && (!ok || i<n); )
			{
				Request *q=head;
				head=q->next;
				if (ok) memcpy(q->out,hostOut+i*outSize,q->count*outSize);
				i+=q->count;
				q->done=true;
				if (q!=&r) WakeConditionVariable(&q->ready);
			}
			if (head) WakeConditionVariable(&head->ready);
			else tail=nullptr;
		}
		bool ok=!failed;
		ReleaseSRWLockExclusive(&lock);
		return ok;
	}
};
} // namespace sky

extern "C" __declspec(dllexport) void *CreateSkyV1(const sky::Scene *scene)
{
	auto *c = new(std::nothrow) sky::Context;
	if (c && c->init(*scene)) return c;
	delete c;
	return nullptr;
}
extern "C" __declspec(dllexport) int TraceSkyV2(void *handle, const sky::Probe *probe, int count, unsigned char *out)
{
	if (count <= 0 || count > sky::MaxBatch) return 0;
	sky::Request r;
	r.count=count;
	r.input=probe;
	r.out=out;
	return static_cast<sky::Context *>(handle)->submit(r);
}
extern "C" __declspec(dllexport) int DestroySkyV1(void *handle, sky::Stats *stats)
{
	auto *c = static_cast<sky::Context *>(handle);
	*stats=c->stats;
	bool ok=!c->failed;
	delete c;
	return ok;
}

extern "C" __declspec(dllexport) void *CreateSegmentsV1(const sky::Scene *scene, const sky::Vec *points, int count)
{
	if (!points || count<=0) return nullptr;
	auto *c = new(std::nothrow) sky::Context;
	if (c && c->init(*scene,points,count)) return c;
	delete c;
	return nullptr;
}

extern "C" __declspec(dllexport) int TraceSegmentsV1(void *handle, const sky::SegmentPacket *packets, int count, unsigned char *out)
{
	if (count<=0 || count>sky::MaxSegments) return 0;
	sky::Request r;
	r.count=count;
	r.input=packets;
	r.out=out;
	return static_cast<sky::Context *>(handle)->submit(r);
}
