#include "module.h"
#include "gather.h"
static bool g_useCudaBounces = false;
static bool g_checkCudaBounces = false;
#ifdef _WIN64
// All CUDA state belongs to a single RadWorld pass, including -both.
struct BounceGPU
{
	BounceGPU(const BounceGPU &) = delete;
	BounceGPU &operator=(const BounceGPU &) = delete;
	HMODULE module;
	HANDLE warm;
	bounce::Create create;
	bounce::Gather transfer;
	bounce::Release release;
	void *context;
	BounceGPU() : module(NULL), warm(NULL), create(NULL), transfer(NULL), release(NULL), context(NULL)
	{
	}
	void Start()
	{
		if (!g_useCudaBounces)
			return;
		module = hammer_cuda::LoadCompanion();
		if (!module)
			return;
		create = reinterpret_cast<bounce::Create>(GetProcAddress(module, "CreateTableV1"));
		transfer = reinterpret_cast<bounce::Gather>(GetProcAddress(module, "TransferV1"));
		release = reinterpret_cast<bounce::Release>(GetProcAddress(module, "DestroyTableV1"));
		LPTHREAD_START_ROUTINE init =
			reinterpret_cast<LPTHREAD_START_ROUTINE>(GetProcAddress(module, "WarmupV1"));
		if (init)
			warm = CreateThread(NULL, 0, init, NULL, 0, NULL);
	}
	void Wait()
	{
		if (warm)
		{
			WaitForSingleObject(warm, INFINITE);
			CloseHandle(warm);
			warm = NULL;
		}
	}
	~BounceGPU()
	{
		Wait();
		if (context)
			release(context);
		if (module)
			FreeLibrary(module);
	}
	void Prepare()
	{
		if (!g_useCudaBounces)
			return;
		if (!create || !transfer || !release)
		{
			Warning("CUDA: hammer_cuda.dll unavailable, using CPU bounces.\n");
			return;
		}
		using namespace bounce;
		static_assert(sizeof(RGB) == sizeof(Vector) && sizeof(Light) == sizeof(bumplights_t), "light ABI");
		int n = g_Patches.Count();
		if (!n)
			return;
		long long edges = 0, bumps = 0;
		for (int j = 0; j < n; ++j)
		{
			const CPatch &p = g_Patches[j];
			edges += p.numtransfers;
			if (p.needsBumpmap)
				bumps += p.numtransfers;
		}
		if (!edges)
			return;
		// Do not replicate unbounded transfer lists on the host.
		if (edges * sizeof(Entry) + bumps * sizeof(Dots) > 1024ull * 1024 * 1024)
		{
			Warning("CUDA: transfer table exceeds 1 GiB, using CPU bounces.\n");
			return;
		}
		CUtlVector<Patch> table;
		CUtlVector<Entry> entries;
		CUtlVector<Dots> dots;
		table.SetCount(n);
		entries.SetCount(int(edges));
		dots.SetCount(int(bumps));
		// Only the emitted light varies per bounce. Compute direction factors
		// once using SDK VectorNormalize (SSE approximation, not CUDA rsqrt).
		// Keep the final dot multiplier separate to preserve rounding order.
		int pos = 0, bp = 0;
		for (int j = 0; j < n; ++j)
		{
			CPatch *p = &g_Patches[j];
			Patch &row = table[j];
			row.first = pos;
			row.last = pos + p->numtransfers;
			row.bump = p->needsBumpmap ? bp : -1;
			row.color = {p->reflectivity.x, p->reflectivity.y, p->reflectivity.z};
			Vector normals[NUM_BUMP_VECTS + 1];
			if (p->needsBumpmap && p->numtransfers)
				ReceiverNormals(p, normals);
			for (int k = 0; k < p->numtransfers; ++k)
			{
				const transfer_t &t = p->transfers[k];
				float factor = t.transfer;
				if (p->needsBumpmap)
				{
					Vector delta;
					VectorSubtract(g_Patches[t.patch].origin, p->origin, delta);
					VectorNormalize(delta);
					factor *= 1.0f / DotProduct(delta, p->normal);
					for (int a = 0; a < 4; ++a)
						dots[bp].dot[a] = DotProduct(delta, normals[a]);
					++bp;
				}
				entries[pos++] = {t.patch, factor};
			}
		}
		Wait();
		context = create(n, table.Base(), pos, entries.Base(), bp, dots.Base());
		if (context)
			Msg("CUDA transfer table ready: %d edges\n", pos);
		else
			Warning("CUDA: transfer table unavailable, using CPU bounces.\n");
	}
	bool Step()
	{
		if (!context)
			return false;
		if (transfer(context, reinterpret_cast<const bounce::RGB *>(emitlight.Base()),
					 reinterpret_cast<bounce::Light *>(addlight.Base())))
			return true;
		Warning("CUDA gather failed. Recomputing this bounce on CPU.\n");
		memset(addlight.Base(), 0, sizeof(bumplights_t) * addlight.Count());
		release(context);
		context = NULL;
		return false;
	}
};
#else
struct BounceGPU
{
	void Start()
	{
	}
	void Prepare()
	{
	}
	bool Step()
	{
		return false;
	}
};
#endif
