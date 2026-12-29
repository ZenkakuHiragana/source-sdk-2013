// Only the non-vertex leaf query. Store surfaces and flags, not the light
// at the surface; HDR must still sample its own lightmaps and select its
// own ambient probes. The launcher owns the storage across DLL unloads.
#include "scene_key.h"

extern bool AllowLeafPair();
static int AmbientPointCount(int leafID);

namespace
{
struct LeafKey : SceneKey
{
	using SceneKey::SceneKey;
	void Inputs(const leafgpu::Scene &s)
	{
		Array(s.nodes,s.nodeCount);
		Array(s.leaves,s.leafCount);
		Array(s.faces,s.faceCount);
		Array(s.indices,s.indexCount);
		Array(s.edges,s.edgeCount);
		Array(s.offsets,leafgpu::Directions);
		Array(s.boxes,s.boxCount);
		Array(s.terrain,s.terrainCount);
		Array(s.bounds,s.boundCount);
		Array(s.triangles,s.triangleCount);
		for (int i=0; i<s.leafCount; ++i)
			Value(AmbientPointCount(i));
	}
};

struct LeafCache
{
	bool prepared = false;
	volatile LONG64 leadRays = 0;
	PassBuffer *slot = nullptr;
	int *starts = nullptr;
	leafgpu::Vec *points = nullptr;
	leafgpu::Impact *surfaces = nullptr;
	byte *flags = nullptr;
	volatile LONG64 snapshotRays = 0;
	LONG64 expectedRays = 0;

	// A separate export avoids changing the launcher's BothPass V2
	// layout. An older launcher can still share trees and sky samples.
	static PassBuffer *Buffer()
	{
		using GetBuffer = PassBuffer *(*)(int);
		auto get = reinterpret_cast<GetBuffer>(GetProcAddress(GetModuleHandleW(NULL),"VradAmbientV1"));
		return get ? get(g_bHDR ? 1 : 0) : NULL;
	}

	static void Discard(const char *reason)
	{
		PassBuffer *b = Buffer();
		if (b && (!g_bHDR || b->data))
		{
			b->Clear();
			Msg("Ambient reuse skipped: %s.\n",reason);
		}
	}

	void Begin(const leafgpu::Scene &s, size_t transferCommit = 0)
	{
		PassBuffer *b = Buffer();
		if (!b || (g_bHDR && !b->data))
			return;
		if (!AllowLeafPair())
		{
			if (g_bHDR)
				Discard("disabled");
			return;
		}
		if (s.leafCount!=numleafs || numleafs<=0 || numleafs>MAX_MAP_LEAFS)
			return Discard("leaf count");
		LeafKey size;
		size.Inputs(s);
		if (!size.ok || size.used%sizeof(int))
			return Discard("scene size");
		const int n = s.leafCount;
		size_t count = 0;
		for (int i=0; i<n; ++i)
			count += AmbientPointCount(i);
		size_t rays = count * leafgpu::Directions;
		size_t bytes = size.used + (n+1)*sizeof(int) + count*sizeof(*points)
			+ rays*(sizeof(*surfaces)+sizeof(*flags));
		// <= 65536 leaves x 128 samples, in direction-major
		// order within a leaf. Non-vertex hits never use Hit::first.
		static_assert(leafgpu::NeedMore<=255 && sizeof(leafgpu::Impact)==16, "leaf snapshot layout");
		if (g_bHDR)
		{
			if (b->bytes!=bytes)
				return Discard("different size");
		}
		else
		{
			b->Clear();
			MEMORYSTATUSEX mem = {sizeof(mem)};
			if (!count || bytes>1024ull*1024*1024 || !GlobalMemoryStatusEx(&mem)
				|| bytes>mem.ullAvailPhys/5 || bytes>mem.ullAvailPageFile/5)
				return Discard("memory budget");
			if (transferCommit)
			{
				SYSTEM_INFO sys;
				GetSystemInfo(&sys);
				const size_t page = sys.dwPageSize;
				const size_t extra = (bytes + page - 1) / page * page;
				if (!TransferFits(transferCommit,min(mem.ullAvailPhys,mem.ullAvailPageFile),extra))
					return Discard("preserving transfer budget");
			}
			b->data = VirtualAlloc(NULL,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
			if (!b->data)
				return Discard("allocation failed");
			b->bytes = bytes;
		}
		LeafKey key(b->data,size.used,g_bHDR!=0);
		key.Inputs(s);
		if (!key.ok || key.used!=size.used)
			return Discard("different scene");
		// All key elements are whole 32-bit words. Every worker owns
		// exactly one disjoint slice at a time, indexed by leaf, not thread.
		starts = reinterpret_cast<int *>(key.data+key.used);
		if (!g_bHDR)
		{
			starts[0] = 0;
			for (int i=0; i<n; ++i)
				starts[i+1] = starts[i] + AmbientPointCount(i);
		}
		points = reinterpret_cast<leafgpu::Vec *>(starts+n+1);
		surfaces = reinterpret_cast<leafgpu::Impact *>(points+count);
		flags = reinterpret_cast<byte *>(surfaces+rays);
		slot = b;
		expectedRays = LONG64(rays);
		snapshotRays = 0;
	}

	bool Complete() const
	{
		// Check the original allocation, not the current map's leaf count.
		return slot && snapshotRays == expectedRays;
	}

	// Rebuild the exact scene key before accepting any earlier hits.
	// No partial results: workers were joined, and each leaf had one owner.
	bool Matches(const leafgpu::Scene &s) const
	{
		if (!slot || !slot->data || slot!=Buffer() || g_bHDR || !AllowLeafPair() ||
			s.leafCount!=numleafs || numleafs<=0 || numleafs>MAX_MAP_LEAFS)
			return false;
		LeafKey key(slot->data,slot->bytes,true);
		key.Inputs(s);
		return key.ok && key.data+key.used==reinterpret_cast<byte *>(starts) && Complete();
	}

	void StartShading()
	{
		// Each actual LDR leaf now either matches the prediction or
		// overwrites its own slice. Finish still requires full coverage.
		snapshotRays = 0;
		prepared = true;
	}

	bool Load(int leaf, const leafgpu::Sample *in, int n, leafgpu::Batch *out)
	{
		if (!slot || (!g_bHDR && !prepared) || !out)
			return false;
		int start = starts[leaf];
		if (starts[leaf+1]-start!=n)
			return false;
		for (int i=0; i<n; ++i)
			if (memcmp(points+start+i,&in[i].point,sizeof(*points)))
				return false;
		size_t at = size_t(start)*leafgpu::Directions;
		for (int i=0; i<n*leafgpu::Directions; ++i)
		{
			out->hits[i].surface = surfaces[at+i];
			out->hits[i].flags = flags[at+i];
		}
		InterlockedAdd64(&snapshotRays,n*leafgpu::Directions);
		if (prepared)
			InterlockedAdd64(&leadRays,n*leafgpu::Directions);
		return true;
	}

	void Store(int leaf, const leafgpu::Sample *in, int n, const leafgpu::Batch &out)
	{
		if (!slot || g_bHDR)
			return;
		int start = starts[leaf];
		if (starts[leaf+1]-start!=n)
			return; // Finish discards incomplete LDR data.
		for (int i=0; i<n; ++i)
			points[start+i] = in[i].point;
		size_t at = size_t(start)*leafgpu::Directions;
		for (int i=0; i<n*leafgpu::Directions; ++i)
		{
			surfaces[at+i] = out.hits[i].surface;
			flags[at+i] = byte(out.hits[i].flags);
		}
		InterlockedAdd64(&snapshotRays,n*leafgpu::Directions);
	}

	void Finish(bool valid)
	{
		if (!slot)
			return;
		if (prepared)
			Msg("Leaf lead: matched %lld rays.\n",leadRays);
		leadRays = 0;
		prepared = false;
		if (!g_bHDR && (!valid || !Complete()))
			Discard("incomplete LDR trace");
		else
			Msg("Ambient reuse %s: %lld rays, %.1f MiB.\n",g_bHDR?"matched":"saved",snapshotRays,slot->bytes/1048576.0);
		if (g_bHDR)
			slot->Clear();
		slot = NULL;
	}
};
LeafCache leafCache;
}
