// Included by sky.inc. The ordinary light loop applies PVS, light color
// and styles AFTER this coefficient. Never carry those across to HDR.
#include "scene_key.h"

namespace
{
struct SkyTerm
{
	sky::Probe probe;
	byte bumps[NUM_BUMP_VECTS*sizeof(FourVectors)];
	byte dots[(NUM_BUMP_VECTS+1)*sizeof(fltx4)];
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

struct SkyKey : SceneKey
{
	using SceneKey::SceneKey;
	void Inputs(const sky::Scene &s)
	{
		Geometry(s);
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
	volatile LONG hits;
	int capacity;

	void Begin(const sky::Scene &s)
	{
		BothPass *pair=CurrentPair();
		if (!pair || !numfaces)
			return;
		buffer=&pair->sky;
		if (!g_bHDR)
		{
			buffer->Clear();
			SkyKey size;
			size.Inputs(s);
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
			size_t bytes=header+min(groups,(limit-header)/sizeof(SkyTerm))*sizeof(SkyTerm);
			buffer->data=VirtualAlloc(NULL,bytes,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
			if (!buffer->data)
				return;
			buffer->bytes=bytes;
		}
		if (!buffer->data)
			return;
		SkyKey key(buffer->data,buffer->bytes,g_bHDR);
		key.Inputs(s);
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
			if (start+count>capacity)
				return NULL;
			range.first=int(start);
			range.count=count;
		}
		return range.count==count ? terms+range.first : NULL;
	}

	void End(bool ok)
	{
		if (faces && ok)
			Msg("Sky reuse %s: %ld packets, %.1f MiB.\n",g_bHDR ? "matched" : "saved",hits,buffer->bytes/1048576.0);
		if (buffer && (g_bHDR || !ok))
			buffer->Clear();
		faces=NULL;
		terms=NULL;
		buffer=NULL;
		next=hits=0;
	}
};
SkyReuse skyReuse = {};
}
