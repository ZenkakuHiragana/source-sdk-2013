// Included by lightmap.cpp. Attenuation, dot products, ordering and
// accumulation stay in the SDK. Only the binary occlusion tests move.
#include "vertex.h"

namespace vertex
{
namespace
{
struct VertexPass
{
	HMODULE module;
	void *context;
	sky::TraceVertices trace;
	sky::Destroy destroy;
	bool check;
	volatile LONG failed;
	volatile LONG64 fallback;
};
VertexPass pass={};
}

bool BeginDirect(bool check)
{
	static_assert(sky::VertexSky==NUMVERTEXNORMALS/4, "forced fast sky");
	if (g_bTextureShadows || (num_sky_cameras>1 && !g_bNoSkyRecurse))
		return false;
	pass.check=check;
	pass.failed=0;
	pass.fallback=0;
	pass.module=hammer_cuda::LoadCompanion();
	if (!pass.module)
		return false;
	auto create=reinterpret_cast<sky::Create>(GetProcAddress(pass.module,"CreateVertexRaysV1"));
	pass.trace=reinterpret_cast<sky::TraceVertices>(GetProcAddress(pass.module,"TraceVertexRaysV1"));
	pass.destroy=reinterpret_cast<sky::Destroy>(GetProcAddress(pass.module,"DestroySkyV1"));
	if (create && pass.trace && pass.destroy)
		pass.context=UploadRayScene(create,false);
	if (pass.context)
		return true;
	FreeLibrary(pass.module);
	pass.module=NULL;
	return false;
}

void EndDirect()
{
	sky::Stats stats={};
	bool ok=pass.destroy(pass.context,&stats) && !pass.failed;
	pass.context=NULL;
	FreeLibrary(pass.module);
	pass.module=NULL;
	if (pass.check && (!ok || !stats.packets || pass.fallback))
		Error("CUDA vertex shadow check incomplete.\n");
	if (ok)
		Msg("CUDA vertex shadows %s: %llu rays, %llu batches, %lld vertices recomputed on CPU.\n",
			pass.check ? "verified" : "complete",stats.packets,stats.batches,pass.fallback);
	else
		Warning("CUDA vertex shadows interrupted; affected work recomputed on CPU.\n");
}

// A list of contributions in SDK light order. Skip empty terms instead
// of sizing an allocation by the number of lights in the map.
struct Contribution
{
	directlight_t *light;
	int point, ray;
	float scale;
	unsigned long long skyMask;
};

struct DirectScratch
{
	sky::VertexRay rays[sky::MaxVertexRays];
	byte visibility[sky::MaxVertexRays];
	Contribution entries[sky::MaxVertexRays];
	int clusters[leafgpu::MaxVertices];
};

DirectScratch *CreateScratch()
{
	return static_cast<DirectScratch *>(malloc(sizeof(DirectScratch)));
}

void DestroyScratch(DirectScratch *scratch) { free(scratch); }

static int SkyRays(sky::VertexRay *rays, const Vector &pos, int skip, const Vector &normal,
	bool ignoreNormals, unsigned long long &mask)
{
	bool recurse=false;
	sky::Vec skyOrigin={};
	if (num_sky_cameras && !g_bNoSkyRecurse)
	{
		int leaf=PointLeafnum(pos);
		if (leaf>=0)
		{
			int area=dleafs[leaf].area;
			recurse=area>=0 && area<numareas && area_sky_cameras[area]<0;
			if (recurse)
				skyOrigin=SkyVec(sky_cameras[0].origin+pos*sky_cameras[0].world_to_sky);
		}
	}
	// Same replicated normal and dot as GatherSampleAmbientSkySSE.
	// CPU reduction still walks the original, uncompressed sequence.
	static_assert(sky::VertexSky<=64, "sky mask");
	FourVectors n;
	n.DuplicateVector(normal);
	mask=0;
	int used=0;
	for (int j=0; j<sky::VertexSky; ++j)
	{
		FourVectors direction;
		direction.DuplicateVector(skyGPU.normals[j]);
		if (!ignoreNormals && !TestSignSIMD(CmpGtSIMD(NegSIMD(n*direction),ReplicateX4(EQUAL_EPSILON))))
			continue;
		mask|=1ull<<j;
		rays[used++]={SkyVec(pos),skyOrigin,skip,j+(recurse ? sky::VertexSky : 0)};
	}
	return used;
}

static bool Evaluate(DirectScratch &s, const Vector *positions, const Vector *normals,
	int count, int thread, int skip, int flags, Vector *colors)
{
	if (InterlockedCompareExchange(&pass.failed,0,0))
		return false;
	for (int i=0; i<count; ++i)
	{
		colors[i].Init();
		s.clusters[i]=ClusterFromPoint(positions[i]);
	}
	int rays=0, terms=0;
	int ignore=TRACE_ID_STATICPROP | skip;
	flags|=GATHERLFLAGS_FORCE_FAST;
	for (directlight_t *dl=activelights; dl; dl=dl->next)
	{
		if (dl->light.style)
			continue;
		if (!dl->light.intensity.IsValid())
			return false;
		for (int i=0; i<count; ++i)
		{
			if (!PVSCheck(dl->pvs,s.clusters[i]))
				continue;
			if (terms==sky::MaxVertexRays)
				return false;
			Vector pos=Offset(dl,positions[i],normals[i]);
			if (dl->light.type==emit_skyambient)
			{
				if (rays+sky::VertexSky>sky::MaxVertexRays)
					return false;
				Contribution &term=s.entries[terms++];
				term={dl,i,rays,0,0};
				rays+=SkyRays(&s.rays[rays],pos,ignore,normals[i],(flags & GATHERLFLAGS_IGNORE_NORMALS)!=0,term.skyMask);
				continue;
			}
			FourVectors p,n;
			p.DuplicateVector(pos);
			n.DuplicateVector(normals[i]);
			SSE_sampleLightOutput_t sample;
			int ray=-1;
			if (dl->light.type==emit_skylight)
			{
				// The sun can have angular extent. Keep its SDK samples.
				GatherSampleLightSSE(sample,dl,-1,p,&n,1,thread,flags,skip);
			}
			else
			{
				if (dl->light.type!=emit_surface && dl->light.type!=emit_point && dl->light.type!=emit_spotlight)
					return false;
				sample.m_flFalloff=sample.m_flDot[0]=Four_Zeros;
				Vector target(0,0,0);
				GatherSampleStandardLightSSE(sample,dl,-1,p,&n,1,thread,flags,skip,0.f,&target);
				sample.m_flDot[0]=MaxSIMD(sample.m_flDot[0],Four_Zeros);
				if (!IsFinite(sample.m_flFalloff.m128_f32[0]))
					return false;
				if (sample.m_flDot[0].m128_f32[0]==0.f)
					continue;
				if (rays==sky::MaxVertexRays)
					return false;
				ray=rays++;
				s.rays[ray]={SkyVec(pos),SkyVec(target),ignore,-1};
			}
			float scale=sample.m_flFalloff.m128_f32[0]*sample.m_flDot[0].m128_f32[0];
			if (!IsFinite(scale))
				return false;
			s.entries[terms++]={dl,i,ray,scale,0};
		}
	}

	if (rays && !pass.trace(pass.context,s.rays,rays,s.visibility))
	{
		InterlockedExchange(&pass.failed,1);
		return false;
	}
	for (int j=0; j<rays; ++j)
		if (s.visibility[j]>1)
			return false;

	for (int k=0; k<terms; ++k)
	{
		const Contribution &term=s.entries[k];
		int i=term.point;
		directlight_t *dl=term.light;
		float scale=term.scale;
		if (dl->light.type==emit_skyambient)
		{
			FourVectors p,n;
			p.DuplicateVector(Offset(dl,positions[i],normals[i]));
			n.DuplicateVector(normals[i]);
			SSE_sampleLightOutput_t sample;
			byte mask[sky::VertexSky];
			int index=term.ray;
			for (int j=0; j<sky::VertexSky; ++j)
				mask[j]=(term.skyMask & (1ull<<j)) ? s.visibility[index++] : 0;
			GatherSampleAmbientSkySSE(sample,dl,-1,p,&n,1,thread,flags,skip,0.f,NULL,mask);
			scale=sample.m_flFalloff.m128_f32[0]*MaxSIMD(sample.m_flDot[0],Four_Zeros).m128_f32[0];
		}
		else if (term.ray>=0 && !s.visibility[term.ray])
			continue;
		VectorMA(colors[i],scale,dl->light.intensity,colors[i]);
	}
	return true;
}

bool GatherDirect(DirectScratch *scratch, const Vector *positions, const Vector *normals,
	int count, int thread, int skip, int flags, Vector *colors)
{
	if (scratch && Evaluate(*scratch,positions,normals,count,thread,skip,flags,colors))
		return true;
	InterlockedAdd64(&pass.fallback,count);
	return false;
}
}
