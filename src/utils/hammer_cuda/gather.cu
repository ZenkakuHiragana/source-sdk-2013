#include <windows.h>
#include "gather.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <new>
namespace bounce
{
struct Table
{
	int n;
	Patch *patch;
	Entry *edges;
	Dots *dots;
	RGB *emit;
	Light *out;
	~Table()
	{
		if (patch)
			cudaFree(patch);
		if (edges)
			cudaFree(edges);
		if (dots)
			cudaFree(dots);
		if (emit)
			cudaFree(emit);
		if (out)
			cudaFree(out);
	}
};
static bool ok(cudaError_t r)
{
	if (r != cudaSuccess)
		fprintf(stderr, "CUDA gather: %s\n", cudaGetErrorString(r));
	return r == cudaSuccess;
}
template <class T> bool alloc(T *&p, size_t n, const T *host = nullptr)
{
	if (!n)
		return true;
	return ok(cudaMalloc(&p, n * sizeof(T))) &&
		   (!host || ok(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice)));
}
// One serial reduction per receiver. No reordering of the CPU transfer list,
// no FMA contraction. CPU CollectLight owns the patch hierarchy and termination.
__device__ RGB scale(RGB a, float b)
{
	return {a.x * b, a.y * b, a.z * b};
}
__device__ RGB add(RGB a, RGB b)
{
	return {a.x + b.x, a.y + b.y, a.z + b.z};
}
__global__ void receive(int n, const Patch *p, const Entry *edges, const Dots *dots, const RGB *emit,
						Light *out)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	Patch row = p[i];
	Light sum = {};
	for (int k = row.first; k < row.last; ++k)
	{
		Entry a = edges[k];
		RGB b = emit[a.src], c = p[a.src].color;
		RGB v = scale({b.x * c.x, b.y * c.y, b.z * c.z}, a.weight);
		if (row.bump < 0)
			sum.value[0] = add(sum.value[0], v);
		else
		{
			Dots d = dots[row.bump + (k - row.first)];
#pragma unroll
			for (int j = 0; j < 4; ++j)
				if (d.dot[j] > 0)
					sum.value[j] = add(sum.value[j], scale(v, d.dot[j]));
		}
	}
	out[i] = sum;
}
extern "C" __declspec(dllexport) void *CreateTableV1(int n, const Patch *p, int count, const Entry *e,
													 int bump, const Dots *d)
{
	Table *t = new (std::nothrow) Table{};
	if (!t)
		return nullptr;
	t->n = n;
	if (alloc(t->patch, n, p) && alloc(t->edges, count, e) && alloc(t->dots, bump, d) && alloc(t->emit, n) &&
		alloc(t->out, n))
		return t;
	delete t;
	return nullptr;
}
extern "C" __declspec(dllexport) bool TransferV1(void *ctx, const RGB *emit, Light *out)
{
	Table *t = static_cast<Table *>(ctx);
	if (!ok(cudaMemcpy(t->emit, emit, sizeof(RGB) * t->n, cudaMemcpyHostToDevice)))
		return false;
	receive<<<(t->n + 127) / 128, 128>>>(t->n, t->patch, t->edges, t->dots, t->emit, t->out);
	return ok(cudaGetLastError()) &&
		   ok(cudaMemcpy(out, t->out, sizeof(Light) * t->n, cudaMemcpyDeviceToHost));
}
extern "C" __declspec(dllexport) void DestroyTableV1(void *ctx)
{
	delete static_cast<Table *>(ctx);
}
extern "C" __declspec(dllexport) DWORD WINAPI WarmupV1(LPVOID)
{
	return unsigned(cudaFree(nullptr));
}
} // namespace bounce
