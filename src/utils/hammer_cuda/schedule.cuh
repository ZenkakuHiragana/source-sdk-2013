// Included after sky.cu defines its vector helpers.
// Private to sky.cu. Scheduling never changes the SDK's four-ray packets,
// the positions in the output buffer, or any geometric test.
namespace sky
{
struct SkyOrder
{
	static constexpr int Group = 32 / 4;
	static_assert(Directions % Group == 0, "Whole warps of four-ray packets");
	static_assert(Directions <= 65536, "Direction indices must fit in unsigned short");
	unsigned short indices[Directions];

	void split(const Vec *points, int first, int n)
	{
		if (n <= Group)
			return;
		int axis = 0;
		float largest = -1.f;
		for (int k = 0; k < 3; ++k)
		{
			float lo = FLT_MAX, hi = -FLT_MAX;
			for (int j = first; j < first + n; ++j)
			{
				float v = component(points[indices[j]], k);
				lo = fminf(lo, v);
				hi = fmaxf(hi, v);
			}
			if (hi - lo > largest)
			{
				largest = hi - lo;
				axis = k;
			}
		}
		int half = (n / (2 * Group)) * Group;
		std::nth_element(indices + first, indices + first + half, indices + first + n,
			[&](int a, int b) { return component(points[a], axis) < component(points[b], axis); });
		split(points, first, half);
		split(points, first + half, n - half);
	}

	void init(const Vec *points)
	{
		bool finite = points != nullptr;
		for (int i = 0; i < Directions; ++i)
		{
			indices[i] = static_cast<unsigned short>(i);
			if (!finite)
				continue;
			Vec p = points[i];
			finite &= std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
		}
		if (finite)
			split(points, 0, Directions);
	}

	static float component(Vec v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }
};

__device__ inline Vec unitHint(Vec v)
{
	return mul(v, rsqrtf(fmaxf(dot(v,v), 1.e-12f)));
}

__device__ inline unsigned cellHint(float x)
{
	return unsigned((fminf(1.f, fmaxf(-1.f, x)) + 1.f) * 7.5f);
}

// The normalized mean is just a bin hint; even a zero-length or
// non-finite segment gets an index and goes through the exact tests.
__global__ void packetKeys(const Vec *points, const SegmentPacket *list, int n, unsigned *keys, int *ids)
{
	int j = blockIdx.x*blockDim.x + threadIdx.x;
	if (j >= n)
		return;
	const SegmentPacket &p = list[j];
	Vec start = points[p.from], sum = {};
#pragma unroll
	for (int i = 0; i < 4; ++i)
		sum = add(sum, unitHint(sub(points[p.to[i]], start)));
	Vec hint = unitHint(sum);
	keys[j] = cellHint(hint.x) | (cellHint(hint.y) << 4) | (cellHint(hint.z) << 8);
	ids[j] = j;
}

// One optional allocation per transfer stream. Do not share scratch or
// sort input/output between simultaneous batches.
struct SegmentOrder
{
	enum { MinBatch = 32768, KeyBits = 12 };
	void *storage = nullptr;
	unsigned *keys = nullptr, *bins = nullptr;
	int *ids = nullptr, *sorted = nullptr;
	size_t bytes = 0;
	void *scratch = nullptr;

	cudaError_t init(int capacity, cudaStream_t stream)
	{
		// Use the actual allocation size, not a separate assumption
		// about the two current stream capacities.
		if (capacity <= 0 || capacity > 2 * MaxSegments || capacity % 256 != 0)
			return cudaSuccess;
		cudaError_t rc = cub::DeviceRadixSort::SortPairs(nullptr, bytes,
			keys, bins, ids, sorted, capacity, 0, KeyBits, stream);
		if (rc != cudaSuccess)
			return rc;
		static_assert(sizeof(unsigned) == sizeof(int), "Radix key and value widths");
		size_t pitch = size_t(capacity) * sizeof(unsigned);
		size_t total = pitch * 4 + bytes;
		if (total < bytes)
			return cudaErrorInvalidValue;
		rc = cudaMalloc(&storage, total);
		if (rc == cudaErrorMemoryAllocation)
		{
			cudaGetLastError();
			storage = nullptr;
			return cudaSuccess; // Original order still fits.
		}
		if (rc != cudaSuccess)
			return rc;
		auto first = static_cast<unsigned char *>(storage);
		keys = reinterpret_cast<unsigned *>(first);
		bins = reinterpret_cast<unsigned *>(first + pitch);
		ids = reinterpret_cast<int *>(first + pitch * 2);
		sorted = reinterpret_cast<int *>(first + pitch * 3);
		scratch = first + pitch * 4;
		return cudaSuccess;
	}

	bool prepare(const Vec *points, const SegmentPacket *packets, int n, cudaStream_t stream, const int *&order)
	{
		order = nullptr;
		if (!storage || n < MinBatch)
			return true;
		// CUB can choose a different policy for a smaller problem.
		size_t required = 0;
		if (cub::DeviceRadixSort::SortPairs(nullptr, required, keys, bins, ids, sorted, n, 0, KeyBits, stream) != cudaSuccess)
			return false;
		if (required > bytes)
			return true;
		packetKeys<<<(n+127)/128,128,0,stream>>>(points, packets, n, keys, ids);
		size_t available = bytes;
		if (cudaGetLastError() != cudaSuccess ||
			cub::DeviceRadixSort::SortPairs(scratch, available, keys, bins, ids, sorted, n, 0, KeyBits, stream) != cudaSuccess)
			return false;
		order = sorted;
		return true;
	}

	void release()
	{
		if (storage)
			cudaFree(storage);
		*this = SegmentOrder{};
	}
};
} // namespace sky
