#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include <immintrin.h>

namespace sse_rcp
{
enum { Seeds = 4096 };
// Match ReciprocalSaturateSIMD, including the host's estimate and its
// Newton step. An ordinary correctly-rounded 1/x is NOT equivalent.
__device__ inline float reciprocal(float a, const unsigned *seeds)
{
	if (a == 0.0f)
		a = copysignf(FLT_EPSILON, a);
	unsigned bits = __float_as_uint(a);
	unsigned exp = (bits >> 23) & 255;
	unsigned seed = seeds[(bits >> 11) & (Seeds-1)] + ((127u-exp) << 23);
	float r = __uint_as_float(seed | (bits & 0x80000000u));
	return (r+r) - a*(r*r);
}

inline bool build(unsigned *seeds)
{
	// RCPPS is implementation-specific. Prove that the top 12 significand
	// bits suffice on this host before using this representation.
	for (int i=0; i<Seeds; ++i)
	{
		int base = 0x3f800000 + (i<<11);
		__m128 seed = _mm_rcp_ps(_mm_castsi128_ps(_mm_set1_epi32(base)));
		seeds[i] = _mm_cvtsi128_si32(_mm_castps_si128(seed));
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
}
