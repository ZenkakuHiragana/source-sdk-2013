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
	// One-based byte offsets, never DLL pointers; VirtualAlloc initializes misses.
	int adaptive[4];
	SunSample sun;
	int shadowRows[4];
	int local; // regular quartet only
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

// Both kinds of direct shadow use the same four positions at each
// adaptive row. The ambient quartet above uses different positions.
// Latch an origin only once, even if multiple light styles visit it.
struct ShadowRows
{
	byte points[4][sizeof(FourVectors)];
	unsigned present;
	SunSample sun[4];
	// Followed by four rows of local masks in emitter-index order.

	bool Match(int row, const FourVectors &pos)
	{
		if (!(present & (1u << row)))
		{
			if (g_bHDR)
				return false;
			memcpy(points[row],&pos,sizeof(pos));
			present |= 1u << row;
			return true;
		}
		return !memcmp(points[row],&pos,sizeof(pos));
	}
};

// An emitter index is a hint, never proof. Match the exact endpoint
// used by TestLine (including a surface emitter's epsilon offset).
// Store bytes, not aligned SIMD objects in the four-byte arena.
struct LocalTargets
{
	enum { MaxLights = 256 };
	byte endpoint[MaxLights][sizeof(FourVectors)];
	int count;

	int Stride() const { return (count+3)&~3; }

	void Set(int i, const FourVectors &end)
	{
		if (i>=0 && i<MaxLights)
		{
			memcpy(endpoint[i],&end,sizeof(end));
			count=max(count,i+1);
		}
	}

	bool Match(int i, const FourVectors &end) const
	{
		return i>=0 && i<count && !memcmp(endpoint[i],&end,sizeof(end));
	}
};

static_assert(alignof(ShadowRows)==4 && alignof(SkyTerm)==4 && alignof(LocalTargets)==4,
	"All records must fit the four-byte alignment of the sky arena");

fltx4 SkyFraction(int bits)
{
	return _mm_setr_ps(float(bits&1),float((bits>>1)&1),float((bits>>2)&1),float((bits>>3)&1));
}
// Zero in storage means absent. Fully blocked is a present mask
// with no visible lanes (encoded as 1).
byte EncodeShadow(fltx4 visible)
{
	return byte(1+TestSignSIMD(CmpEqSIMD(visible,Four_Ones)));
}

fltx4 DecodeShadow(byte stored)
{
	Assert(stored>=1 && stored<=16);
	return SkyFraction(stored-1);
}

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
	// The LDR width determines every allocation and HDR lookup.
	// Publish the snapshotted table as read-only before any face runs.
	const LocalTargets *lights;
	byte *arena; // mixed record types; offsets and allocation sizes are bytes
	volatile LONG64 next, localHits, localMisses;
	volatile LONG hits, adaptiveHits, sunHits;
	size_t initial; // payload bytes initially committed; immutable while workers run
	size_t reserved;
	SRWLOCK growth; // zero-initialized (SRWLOCK_INIT)
	bool growthFailed;

	// Regular and adaptive packets compete for the same arena. Dense
	// displacement gradients can exceed the estimate before the final
	// faces even start. Extend the committed prefix without moving any
	// worker's entries or raising the per-pass memory ceiling.
	bool EnsureSpace(LONG64 end)
	{
		if (end<=LONG64(initial))
			return true;
		if (end>LONG64(reserved))
			return false;
		size_t need=size_t(arena-static_cast<byte *>(buffer->data))
			+size_t(end);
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

	void Begin(const sky::Scene &s, const SunKey &sun = {}, const LocalTargets *targets = NULL)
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
			size_t header=size.used+numfaces*sizeof(FaceRange)+sizeof(LocalTargets);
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
		const size_t first=key.used+numfaces*sizeof(FaceRange)+sizeof(LocalTargets);
		if (!key.ok || first>=buffer->bytes)
		{
			Msg("Sky reuse skipped: different scene or no capacity.\n");
			buffer->Clear();
			return;
		}
		faces=reinterpret_cast<FaceRange *>(key.data+key.used);
		if (!g_bHDR && targets)
			memcpy(faces+numfaces,targets,sizeof(*targets));
		lights=reinterpret_cast<const LocalTargets *>(faces+numfaces);
		arena=key.data+first;
		initial=buffer->bytes-first;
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
			const LONG64 bytes=LONG64(count)*sizeof(SkyTerm);
			LONG64 start=InterlockedExchangeAdd64(&next,bytes);
			if (!EnsureSpace(start+bytes))
				return NULL;
			range.first=int(start);
			range.count=count;
		}
		return range.count==count ? reinterpret_cast<SkyTerm *>(arena+range.first) : NULL;
	}

	// The same worker owns a face and all its supersampling passes.
	// The set of samples selected by the gradient can change between
	// LDR and HDR: index by luxel, not by visitation order. This locates
	// a candidate only. The caller must still match every probe and normal.
	// Mixed records are addressed by byte offset (+1 so that zero is
	// always a miss). No offset is published until the pages are committed.
	void *Extra(int &index, int bytes = sizeof(SkyTerm))
	{
		if (!g_bHDR && !index)
		{
			Assert(bytes>0 && !(bytes&3));
			LONG64 start=InterlockedExchangeAdd64(&next,bytes);
			if (!EnsureSpace(start+bytes))
				return NULL;
			index=int(start)+1;
		}
		return index ? arena+(index-1) : NULL;
	}

	SkyTerm *Regular(int face, int sample)
	{
		if (!faces || face < 0 || face >= numfaces || sample < 0 || sample/4 >= faces[face].count)
			return NULL;
		return reinterpret_cast<SkyTerm *>(arena+faces[face].first) + sample/4;
	}

	SkyTerm *Adaptive(int face, int sample)
	{
		SkyTerm *group = Regular(face,sample);
		return group ? static_cast<SkyTerm *>(Extra(group->adaptive[sample%4])) : NULL;
	}

	static bool RegularOrigin(const SkyTerm &group, const FourVectors &pos)
	{
		// Ambient and directional lights need not have the same PVS.
		for (int i=0; i<4; ++i)
		{
			Vector v=pos.Vec(i);
			if (memcmp(&v,&group.probe.position[i],sizeof(sky::Vec)))
				return false;
		}
		return true;
	}

	ShadowRows *Direct(SkyTerm &group, int sample, int row, const FourVectors &pos)
	{
		if (row<0 || row>=4)
			return NULL;
		const int bytes=sizeof(ShadowRows)+4*lights->Stride();
		auto *rows=static_cast<ShadowRows *>(Extra(group.shadowRows[sample%4],bytes));
		return rows && rows->Match(row,pos) ? rows : NULL;
	}

	SunSample *Sun(int face, int sample, int row, const FourVectors &pos)
	{
		SkyTerm *group=Regular(face,sample);
		if (!group)
			return NULL;
		if (row==-1)
			return RegularOrigin(*group,pos) ? &group->sun : NULL;
		ShadowRows *rows=Direct(*group,sample,row,pos);
		return rows ? &rows->sun[row] : NULL;
	}

	byte *Local(int face, int sample, int row, const FourVectors &pos)
	{
		SkyTerm *group=Regular(face,sample);
		if (!group || !lights->count)
			return NULL;
		if (row==-1)
		{
			if (!RegularOrigin(*group,pos))
				return NULL;
			return static_cast<byte *>(Extra(group->local,lights->Stride()));
		}
		ShadowRows *rows=Direct(*group,sample,row,pos);
		return rows ? reinterpret_cast<byte *>(rows+1)+row*lights->Stride() : NULL;
	}

	void End(bool ok)
	{
		if (faces && ok)
			Msg("Sky reuse %s: %ld packets, %.1f MiB.\n",g_bHDR ? "matched" : "saved",hits,buffer->bytes/1048576.0);
		if (faces && ok)
			Msg("Adaptive sky %s: %ld packets (included above).\n",g_bHDR ? "matched" : "saved",adaptiveHits);
		if (faces && ok && sunHits)
			Msg("Sun visibility %s: %ld packets.\n",g_bHDR ? "matched" : "saved",sunHits);
		if (faces && ok && localHits)
			Msg("Local visibility %s: %lld packets.\n",g_bHDR ? "matched" : "saved",localHits);
		if (faces && ok && g_bHDR && (localHits || localMisses))
			Msg("Local visibility retraced: %lld packets.\n",localMisses);
		if (faces && ok && !g_bHDR &&
			size_t(next)>buffer->bytes-size_t(arena-static_cast<byte *>(buffer->data)))
			Msg("Sky reuse: storage limit reached; uncached samples will be traced again.\n");
		if (buffer && (g_bHDR || !ok))
			buffer->Clear();
		localHits=localMisses=0;
		lights=NULL;
		faces=NULL;
		arena=NULL;
		buffer=NULL;
		next=hits=adaptiveHits=sunHits=0;
	}
};
SkyReuse skyReuse = {};
}
