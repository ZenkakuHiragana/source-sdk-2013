// Included by sky.inc. The ordinary light loop applies PVS, light color
// and styles AFTER this coefficient. Never carry those across to HDR.
#include "scene_key.h"

namespace
{
// These are additional inputs to the 30 sun rays. Intensity, styles,
// PVS, bump normals and exposure affect shading, not this visibility sum.
struct SunKey
{
	sky::Vec direction, camera;
	float spread, scale;
};

struct SunSample
{
	byte sum[sizeof(fltx4)];
	int state; // zero: no result; 1: local only; 2: sky recursion possible

	bool Read(bool recurse, fltx4 &total) const
	{
		if (state != 1 + int(recurse))
			return false;
		memcpy(&total, sum, sizeof(total));
		return true;
	}

	void Save(bool recurse, const fltx4 &total)
	{
		memcpy(sum, &total, sizeof(total));
		state = 1 + int(recurse);
	}
};

struct SkyTerm
{
	sky::Probe probe;
	byte bumps[NUM_BUMP_VECTS*sizeof(FourVectors)];
	byte dots[(NUM_BUMP_VECTS+1)*sizeof(fltx4)];
	// A regular group owns at most one adaptive quartet per luxel.
	// One-based indices, never DLL pointers; VirtualAlloc initializes misses.
	int adaptive[4];
	SunSample sun;
	int sunRows[4];
	int count; // zero until the LDR light loop has actually consumed the masks

	bool Matches(const sky::Probe &p, const FourVectors *normals, int n) const
	{
		return count==n && !memcmp(&probe,&p,sizeof(p)) &&
			!memcmp(bumps,normals+1,(n-1)*sizeof(*normals));
	}
	void SetProbe(const sky::Probe &p, const FourVectors *normals, int n)
	{
		probe=p;
		memcpy(bumps,normals+1,(n-1)*sizeof(*normals));
	}
	void Save(const SSE_sampleLightOutput_t &out, int n)
	{
		memcpy(dots,out.m_flDot,n*sizeof(fltx4));
		count=n;
	}
	void Read(SSE_sampleLightOutput_t &out) const
	{
		// GatherSampleAmbientSkySSE always has unit falloff and no sun.
		memcpy(out.m_flDot,dots,count*sizeof(fltx4));
		out.m_flFalloff=Four_Ones;
		out.m_flSunAmount=Four_Zeros;
	}
};

// Regular and ambient groups use a SkyTerm. Four non-ambient
// supersample rows for a single luxel share one separate arena slot.
struct SunRows
{
	byte points[4][sizeof(FourVectors)];
	SunSample row[4];

	SunSample *Lookup(int i, const FourVectors &p)
	{
		if (!g_bHDR)
			memcpy(points[i], &p, sizeof(p));
		else if (memcmp(points[i], &p, sizeof(p)))
			return NULL;
		return &row[i];
	}
};
static_assert(sizeof(SunRows) <= sizeof(SkyTerm), "sun rows must fit in one sky slot");

struct SkyKey : SceneKey
{
	using SceneKey::SceneKey;
	void Inputs(const sky::Scene &s, const SunKey &sun)
	{
		Geometry(s);
		Value(sun);
		Value(s.length);
		Value(s.epsilon);
		Value(s.skyFlag);
		Array(s.directions,sky::Directions);
		Value(numfaces);
		used=(used+3)&~size_t(3);
	}
};

struct SkyReuse
{
	struct FaceRange { int first, count; };
	PassBuffer *buffer;
	FaceRange *faces;
	SkyTerm *terms;
	volatile LONG64 next;
	volatile LONG hits, adaptiveHits, sunHits;
	int capacity; // initially committed prefix; immutable while workers run
	size_t reserved;
	SRWLOCK growth; // zero-initialized (SRWLOCK_INIT)
	bool growthFailed;

	// Regular and adaptive packets compete for the same arena. Dense
	// displacement gradients can exceed the estimate before the final
	// faces even start. Extend the committed prefix without moving any
	// worker's entries or raising the per-pass memory ceiling.
	bool EnsureSpace(LONG64 end)
	{
		if (end<=capacity)
			return true;
		if (end>LONG64(reserved/sizeof(SkyTerm)))
			return false;
		size_t need=size_t(reinterpret_cast<byte *>(terms)-static_cast<byte *>(buffer->data))
			+size_t(end)*sizeof(SkyTerm);
		if (need>reserved)
			return false;

		AcquireSRWLockExclusive(&growth);
		if (need>buffer->bytes && !growthFailed)
		{
			const size_t step=4*1024*1024;
			size_t target=min(reserved, (need+step-1)&~(step-1));
			MEMORYSTATUSEX mem={sizeof(mem)};
			if (GlobalMemoryStatusEx(&mem) &&
				target<=min(mem.ullAvailPhys,mem.ullAvailPageFile)/10 &&
				VirtualAlloc(static_cast<byte *>(buffer->data)+buffer->bytes,
					target-buffer->bytes,MEM_COMMIT,PAGE_READWRITE))
				buffer->bytes=target;
			else
				growthFailed=true;
		}
		bool ok=need<=buffer->bytes;
		ReleaseSRWLockExclusive(&growth);
		return ok;
	}

	void Begin(const sky::Scene &s, const SunKey &sun = {})
	{
		BothPass *pair=CurrentPair();
		if (!pair || !numfaces)
			return;
		buffer=&pair->sky;
		if (!g_bHDR)
		{
			buffer->Clear();
			SkyKey size;
			size.Inputs(s,sun);
			// Bound the number of regular groups by the lightmap grids.
			// Bigger or denser faces simply miss, never evict other entries.
			size_t groups=0;
			for (int i=0; i<numfaces; ++i)
			{
				const int *dims=g_pFaces[i].m_LightmapTextureSizeInLuxels;
				if (dims[0]>=0 && dims[1]>=0)
					groups+=((size_t(dims[0])+1)*(size_t(dims[1])+1)+3)/4;
			}
			MEMORYSTATUSEX mem={sizeof(mem)};
			if (!size.ok || !GlobalMemoryStatusEx(&mem))
				return;
			size_t limit=min(512ull*1024*1024,min(mem.ullAvailPhys,mem.ullAvailPageFile)/10);
			size_t header=size.used+numfaces*sizeof(FaceRange);
			if (header>=limit || !groups)
				return;
			// Extra space for sparse adaptive samples, within the original cap.
			// Use the same bounded allocator: either kind of miss just retraces.
			groups+=groups/4;
			size_t bytes=header+min(groups,(limit-header)/sizeof(SkyTerm))*sizeof(SkyTerm);
			// Reserve address space only. As before, maps that fit the
			// estimate commit only the initial allocation.
			void *data=VirtualAlloc(NULL,limit,MEM_RESERVE,PAGE_READWRITE);
			if (data && !VirtualAlloc(data,bytes,MEM_COMMIT,PAGE_READWRITE))
			{
				VirtualFree(data,0,MEM_RELEASE);
				return;
			}
			buffer->data=data;
			reserved=limit;
			growthFailed=false;
			if (!buffer->data)
				return;
			buffer->bytes=bytes;
		}
		if (!buffer->data)
			return;
		SkyKey key(buffer->data,buffer->bytes,g_bHDR);
		key.Inputs(s,sun);
		const size_t first=key.used+numfaces*sizeof(FaceRange);
		if (!key.ok || first>=buffer->bytes)
		{
			Msg("Sky reuse skipped: different scene or no capacity.\n");
			buffer->Clear();
			return;
		}
		faces=reinterpret_cast<FaceRange *>(key.data+key.used);
		terms=reinterpret_cast<SkyTerm *>(key.data+first);
		capacity=int((buffer->bytes-first)/sizeof(SkyTerm));
	}

	// Each face is owned by one worker; reserve once per face, not per
	// probe. VirtualAlloc zeroes both the ranges and the valid counts.
	SkyTerm *ForFace(int face, int count)
	{
		if (!faces || !count)
			return NULL;
		FaceRange &range=faces[face];
		if (!g_bHDR)
		{
			LONG64 start=InterlockedExchangeAdd64(&next,count);
			if (!EnsureSpace(start+count))
				return NULL;
			range.first=int(start);
			range.count=count;
		}
		return range.count==count ? terms+range.first : NULL;
	}

	// The same worker owns a face and all its supersampling passes.
	// The set of samples selected by the gradient can change between
	// LDR and HDR: index by luxel, not by visitation order. This locates
	// a candidate only. The caller must still match every probe and normal.
	void *Extra(int &index)
	{
		if (!g_bHDR && !index)
		{
			LONG64 start=InterlockedExchangeAdd64(&next,1);
			if (!EnsureSpace(start+1))
				return NULL;
			index=int(start)+1;
		}
		return index ? terms+index-1 : NULL;
	}

	SkyTerm *Regular(int face, int sample)
	{
		if (!faces || face < 0 || face >= numfaces || sample < 0 || sample/4 >= faces[face].count)
			return NULL;
		return terms + faces[face].first + sample/4;
	}

	SkyTerm *Adaptive(int face, int sample)
	{
		SkyTerm *group = Regular(face,sample);
		return group ? static_cast<SkyTerm *>(Extra(group->adaptive[sample%4])) : NULL;
	}

	SunSample *Sun(int face, int sample, int row, const FourVectors &pos)
	{
		SkyTerm *group = Regular(face,sample);
		if (!group || row < -1 || row >= 4)
			return NULL;
		if (row == -1)
		{
			// FaceSkyBatch already recorded the four regular positions.
			// Compare explicitly: a directional light and ambient sky need
			// not have identical PVS or even be visited in the same order.
			for (int i = 0; i < 4; ++i)
			{
				Vector v = pos.Vec(i);
				if (memcmp(&v, &group->probe.position[i], sizeof(sky::Vec)))
					return NULL;
			}
			return &group->sun;
		}
		// Extra reserves raw, zeroed storage. The two index arrays are
		// disjoint; no SunRows allocation is ever accessed as a SkyTerm.
		void *slot = Extra(group->sunRows[sample%4]);
		return slot ? static_cast<SunRows *>(slot)->Lookup(row,pos) : NULL;
	}

	void End(bool ok)
	{
		if (faces && ok)
			Msg("Sky reuse %s: %ld packets, %.1f MiB.\n",g_bHDR ? "matched" : "saved",hits,buffer->bytes/1048576.0);
		if (faces && ok)
			Msg("Adaptive sky %s: %ld packets (included above).\n",g_bHDR ? "matched" : "saved",adaptiveHits);
		if (faces && ok && sunHits)
			Msg("Sun visibility %s: %ld packets.\n",g_bHDR ? "matched" : "saved",sunHits);
		if (buffer && (g_bHDR || !ok))
			buffer->Clear();
		faces=NULL;
		terms=NULL;
		buffer=NULL;
		next=hits=adaptiveHits=sunHits=0;
	}
};
SkyReuse skyReuse = {};
}
