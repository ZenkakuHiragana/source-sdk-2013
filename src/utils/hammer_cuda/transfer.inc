// Included only by vismat.cpp on Win64. The patch geometry and the
// accelerator remain immutable until the last cluster worker has joined.
#include "module.h"
#include "ray_geometry.h"

namespace
{
struct TransferPass
{
	HMODULE module;
	void *context;
	sky::TraceSegments trace;
	sky::Destroy destroy;
	sky::Vec *points;
	bool check, complete;
	volatile LONG failed;
	volatile LONG64 rays, retries;
};
TransferPass pass = {};

bool StartTransfers()
{
	pass.module = hammer_cuda::LoadCompanion();
	if (!pass.module)
		return false;
	auto create = reinterpret_cast<sky::CreateSegments>(GetProcAddress(pass.module, "CreateSegmentsV1"));
	pass.trace = reinterpret_cast<sky::TraceSegments>(GetProcAddress(pass.module, "TraceSegmentsV1"));
	pass.destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(pass.module, "DestroySkyV1"));
	if (!create || !pass.trace || !pass.destroy)
		return false;
	RayGeometry geometry;
	int count = g_Patches.Count();
	if (!geometry.scene.nodes || !count)
		return false;
	pass.points = (sky::Vec *)malloc(sizeof(sky::Vec)*count);
	if (!pass.points)
		return false;
	for (int i=0; i<count; ++i)
	{
		const CPatch &patch = g_Patches[i];
		pass.points[i] = SkyVec(patch.origin + patch.normal);
	}
	pass.context = create(&geometry.scene,pass.points,count);
	return pass.context != NULL;
}

// Replay the original octant packet including replicated padding lanes.
// Even a lane with no useful intersection can affect traversal of its peers.
byte RetryTransferPacket(const sky::SegmentPacket &packet)
{
	const sky::Vec &a = pass.points[packet.from];
	RayStream stream;
	RayTracingSingleResult results[4];
	for (int i=0; i<4; ++i)
	{
		const sky::Vec &b = pass.points[packet.to[i]];
		g_RtEnv.AddToRayStream(stream,Vector(a.x,a.y,a.z),Vector(b.x,b.y,b.z),&results[i]);
	}
	g_RtEnv.FinishRayStream(stream);
	byte mask = 0;
	for (int i=0; i<4; ++i)
		if (results[i].HitID == -1 || results[i].HitDistance >= results[i].ray_length)
			mask |= byte(1 << i);
	return mask;
}

// The CPU fills one four-wide stream per octant, independently per row.
// Store the original lane of each test so form factors can be accumulated
// in their original order, not in dispatch order.
class TransferBatch
{
public:
	TransferBatch()
	{
		if (pass.context)
		{
			// Each row has up to eight partially filled octants.
			const int capacity = (TransferCapacity+3)/4 + 8*MaxRows;
			packets = (sky::SegmentPacket *)malloc(sizeof(*packets)*capacity);
			indices = (int *)malloc(sizeof(*indices)*TransferCapacity);
			masks = (byte *)malloc(capacity);
			if (!packets || !indices || !masks)
				InterlockedExchange(&pass.failed,1);
		}
	}
	~TransferBatch()
	{
		free(packets);
		free(indices);
		free(masks);
	}
	TransferBatch(const TransferBatch &) = delete;
	TransferBatch &operator=(const TransferBatch &) = delete;

	bool Trace(const TransferRange *rows, int count, const int *to)
	{
		int tests = rows[count-1].end;
		if (!pass.context || !tests || InterlockedCompareExchange(&pass.failed,0,0))
			return false;
		int size = 0, first = 0;
		for (int r=0; r<count; ++r)
		{
			int next[8] = {};
			const sky::Vec start = pass.points[rows[r].patch];
			for (int i=first; i<rows[r].end; ++i)
			{
				const sky::Vec end = pass.points[to[i]];
				int octant = (end.x < start.x) | ((end.y < start.y)<<1) | ((end.z < start.z)<<2);
				int &slot = next[octant];
				if (!(slot & 3))
				{
					// FinishRayStream pads each incomplete packet with lane 0.
					slot = 4*size++;
					sky::SegmentPacket &p = packets[slot/4];
					p.from = rows[r].patch;
					p.to[1] = p.to[2] = p.to[3] = to[i];
				}
				packets[slot/4].to[slot & 3] = to[i];
				indices[i] = slot++;
			}
			first = rows[r].end;
		}
		for (int j=0; j<size; j+=sky::MaxSegments)
		{
			int count = min(size-j,int(sky::MaxSegments));
			if (!pass.trace(pass.context,packets+j,count,masks+j))
			{
				InterlockedExchange(&pass.failed,1);
				return false;
			}
		}
		for (int i=0; i<size; ++i)
		{
			if (masks[i] < sky::Retry)
				continue;
			// A per-packet rejection is not a device failure. Unknown
			// replies and strict checks still reject the entire batch.
			if (masks[i] != sky::Retry || pass.check)
			{
				InterlockedExchange(&pass.failed,1);
				return false;
			}
			masks[i] = RetryTransferPacket(packets[i]);
			InterlockedIncrement64(&pass.retries);
		}
		InterlockedAdd64(&pass.rays,tests);
		return true;
	}
	bool Visible(int i) const
	{
		return (masks[indices[i]>>2] & (1 << (indices[i]&3))) != 0;
	}
private:
	sky::SegmentPacket *packets = NULL;
	int *indices = NULL;
	byte *masks = NULL;
};
} // namespace

void BeginTransferRays(bool check)
{
	pass.check = check;
	pass.complete = false;
	pass.rays = pass.retries = pass.failed = 0;
	if (!StartTransfers())
	{
		if (check)
			Error("CUDA transfer check unavailable.\n");
		Warning("CUDA transfers unavailable; using CPU.\n");
	}
}

void EndTransferRays()
{
	if (pass.context)
	{
		sky::Stats stats = {};
		bool ok = pass.destroy(pass.context,&stats) && !pass.failed;
		pass.context = NULL;
		pass.complete = ok && pass.rays != 0 && !pass.retries;
		if (pass.check && (!ok || !pass.rays))
			Error("CUDA transfer check incomplete (failure, CPU retry or no rays).\n");
		if (ok && pass.retries)
			Warning("CUDA transfers mixed: %lld CPU packet retries out of %llu packets; reuse disabled.\n",
				pass.retries,stats.packets);
		else if (ok)
			Msg("CUDA transfers %s: %lld rays, %llu packets, %llu batches.\n",
				pass.check ? "verified" : "complete",pass.rays,stats.packets,stats.batches);
		else
			Warning("CUDA transfers interrupted; affected batches recomputed on CPU.\n");
	}
	free(pass.points);
	pass.points = NULL;
	if (pass.module)
		FreeLibrary(pass.module);
	pass.module = NULL;
}
