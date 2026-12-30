// Standalone CUDA checks for the ordered portal separator. No map or DLL required.
#include <cuda_runtime.h>
#include <cstdio>
#include "geometry.cuh"

namespace
{
using namespace portal_flow;

// Endpoints may lie off the test plane: oriented() must skip them.
// Other vertices can disagree or all lie within the tolerance.
__global__ void directions(unsigned *errors)
{
	int count = 3 + blockIdx.x;
	int i = lane(), next = i + 1 == count ? 0 : i + 1;
	int marked = blockIdx.y;
	float sign = blockIdx.z ? 1.f : -1.f;
	for (int trial = 0; trial < 4; ++trial)
	{
		float z = (i == marked ? sign : (i == marked + 1 ? -sign : 0.f));
		if (trial == 1)
			z *= 0.01f;
		if (trial == 2)
			z = i == count - 1 ? sign : 0.f;
		bool active = i < count && (trial != 3 || i % 2 == 0);
		// The offset tests inversion of both n and d. Use zero for
		// the tolerance trial to keep +/-0.01f exact after subtraction.
		float height = trial == 1 ? 0.f : 2.f;
		Poly a = {{0, 0, height + z}, count};
		Plane p = {{0, 0, 1}, height};
		bool ok = oriented(a, i, next, active, p);
		// Reference: original vertex order, with explicit endpoint checks.
		int direction = 0;
		for (int k = 0; k < count; ++k)
		{
			float d = __shfl_sync(ALL, z, k);
			if (active && k != i && k != next && !direction)
				direction = d > 0.01f ? -1 : d < -0.01f ? 1 : 0;
		}
		if (ok != (direction != 0) ||
			(ok && (p.n.z != float(direction) || p.d != height * direction)))
		{
			if (atomicAdd(errors, 1u) == 0)
			{
				printf("Example: count=%d edge=%d marked=%d sign=%d trial=%d active=%d "
					"expected=%d ok=%d normal.z=%.9g d=%.9g\n",
					count, i, marked, int(sign), trial, int(active),
					direction, int(ok), double(p.n.z), double(p.d));
			}
		}
	}
}

bool check(cudaError_t status)
{
	if (status != cudaSuccess)
		std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
	return status == cudaSuccess;
}
} // namespace

int main()
{
	unsigned result, *errors;
	if (!check(cudaMalloc(&errors, sizeof(result))))
		return 1;
	bool ok = check(cudaMemset(errors, 0, sizeof(result)));
	if (ok)
	{
		directions<<<dim3(29, 31, 2), 32>>>(errors);
		ok = check(cudaGetLastError());
	}
	if (ok)
		ok = check(cudaMemcpy(&result, errors, sizeof(result), cudaMemcpyDeviceToHost));
	if (!check(cudaFree(errors)) || !ok)
		return 1;
	if (result)
	{
		std::fprintf(stderr, "Orientation mismatches: %u.\n", result);
		return 1;
	}
	std::puts("PortalFlow orientations matched.");
	return 0;
}
