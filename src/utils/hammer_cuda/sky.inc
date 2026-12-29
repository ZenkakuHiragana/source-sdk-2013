// Included by lightmap.cpp. Only enabled around the non-incremental,
// local BuildFacelights pass, never while the ray scene is being built.
#include "module.h"
#include "ray_geometry.h"
#include "sky_reuse.inc"

namespace
{
struct FinalSky
{
	HMODULE module;
	void *context;
	sky::Trace trace;
	sky::Destroy destroy;
	bool check;
	volatile LONG failed, retried, checked;
	Vector normals[sky::Directions];
	// RunThreadsOnIndividual assigns a unique index to each live
	// worker. These rows are borrowed only until that worker finishes
	// a face; EndFinalSky runs after all workers have joined.
	byte *wideMasks[MAX_TOOL_THREADS+1];
};
FinalSky skyGPU = {};
#include "direct_pass.inc"

void *UploadRayScene(sky::Create create, bool reuse)
{
	void *context=NULL;
	RayGeometry geometry;
	sky::Scene &scene = geometry.scene;
	if (scene.nodes)
	{
		scene.length = float(MAX_TRACE_LENGTH);
		scene.epsilon = float(EQUAL_EPSILON);
		scene.skyFlag = TRACE_ID_SKY;
		sky::Vec directions[sky::Directions];
		DirectionalSampler_t sampler;
		for (int j=0; j<sky::Directions; ++j)
		{
			skyGPU.normals[j] = sampler.NextValue();
			directions[j] = SkyVec(skyGPU.normals[j]);
		}
		scene.directions = directions;
		context = create(&scene);
		if (context && reuse)
		{
			SunKey sun = {};
			if (gSkyLight)
			{
				sun.direction = SkyVec(gSkyLight->light.normal);
				sun.spread = SunSpread(gSkyLight);
				if (num_sky_cameras && !g_bNoSkyRecurse)
				{
					sun.camera = SkyVec(sky_cameras[0].origin);
					sun.scale = sky_cameras[0].world_to_sky;
				}
			}
			LocalTargets targets={};
			if (!g_bHDR)
			{
				for (directlight_t *dl=activelights; dl; dl=dl->next)
				{
					if (dl->light.type!=emit_point && dl->light.type!=emit_spotlight &&
						dl->light.type!=emit_surface)
						continue;
					FourVectors end;
					LightOrigin(dl,end);
					if (dl->light.type==emit_surface)
						OffsetSurfaceLight(dl,end);
					targets.Set(dl->index,end);
				}
			}
			skyReuse.Begin(scene,sun,&targets);
		}
	}
	return context;
}

bool UploadSky(bool reuse)
{
	static_assert(NUMVERTEXNORMALS*16==sky::Directions, "Final quality");
	skyGPU.module = hammer_cuda::LoadCompanion();
	if (!skyGPU.module)
		return false;
	sky::Create create = reinterpret_cast<sky::Create>(GetProcAddress(skyGPU.module, "CreateSkyV1"));
	skyGPU.trace = reinterpret_cast<sky::Trace>(GetProcAddress(skyGPU.module, "TraceSkyV2"));
	skyGPU.destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(skyGPU.module, "DestroySkyV1"));
	if (!create || !skyGPU.trace || !skyGPU.destroy)
		return false;

	skyGPU.context=UploadRayScene(create,reuse);
	return skyGPU.context!=NULL;
}

bool SkyRecursion(const FourVectors &pos)
{
	// For this path flEpsilon is zero. As in TestLine_DoesHitSky, lane
	// zero's area determines recursion for the entire group of four.
	if (num_sky_cameras && !g_bNoSkyRecurse)
	{
		int leaf = PointLeafnum(pos.Vec(0));
		if (leaf >= 0)
		{
			int area = dleafs[leaf].area;
			return area >= 0 && area < numareas && area_sky_cameras[area] < 0;
		}
	}
	return false;
}

void MakeSkyProbe(const FourVectors &pos, const FourVectors &normal, sky::Probe &probe)
{
	probe = {};
	probe.recurse = SkyRecursion(pos);
	for (int i=0; i<4; ++i)
	{
		Vector p = pos.Vec(i);
		probe.position[i] = SkyVec(p);
		probe.normal[i] = SkyVec(normal.Vec(i));
		if (probe.recurse)
			probe.skyOrigin[i] = SkyVec(sky_cameras[0].origin + p*sky_cameras[0].world_to_sky);
	}
}

bool SkyMasks(const sky::Probe *probes, int count, byte *mask)
{
	if (InterlockedCompareExchange(&skyGPU.failed,0,0))
		return false;
	if (skyGPU.trace(skyGPU.context,probes,count,mask))
		return true;
	InterlockedExchange(&skyGPU.failed,1);
	return false;
}
} // namespace

void BeginFinalSky(bool check, bool reuse, bool direct, bool verifyDirect)
{
	const char *why = NULL;
	skyGPU.check = check;
	skyGPU.retried = skyGPU.failed = skyGPU.checked = 0;
	if (g_pIncremental || do_fast || g_flSkySampleScale != 16.0f)
		why = "requires a full -final pass";
	else if (!gAmbient)
		why = "no ambient sky light";
	else if (g_bTextureShadows)
		why = "texture coverage requires CPU callbacks";
	else if (num_sky_cameras > 1 && !g_bNoSkyRecurse)
		why = "multiple sky cameras";
	else if (!UploadSky(reuse && !check))
		why = "companion, memory or device unavailable";
	if (why)
	{
		if (verifyDirect)
			Error("CUDA direct check unavailable: sky prerequisite: %s.\n",why);
		if (check)
			Error("CUDA sky check unavailable: %s.\n",why);
		Warning("CUDA sky: %s; using CPU.\n",why);
		return;
	}
	if (direct)
		directGPU.Begin(verifyDirect);
	Msg("CUDA sky: %d directions, %d triangles, %d sky cameras%s.\n",
		sky::Directions, g_RtEnv.OptimizedTriangleList.Count(), num_sky_cameras, check ? ", checking each packet" : "");
}

void EndFinalSky()
{
	if (skyGPU.context)
	{
		sky::Stats stats = {};
		bool verifyDirect=directGPU.check;
		directGPU.End();
		for (byte *&masks : skyGPU.wideMasks)
		{
			free(masks);
			masks=NULL;
		}
		bool ok = skyGPU.destroy(skyGPU.context,&stats) && !skyGPU.failed;
		if (verifyDirect && (!ok || skyGPU.retried))
			Error("CUDA direct check incomplete: sky queue interrupted.\n");
		skyGPU.context = NULL;
		skyReuse.End(ok && !skyGPU.retried);
		if (skyGPU.check && (!ok || !stats.packets || skyGPU.retried ||
			stats.packets != static_cast<unsigned long long>(skyGPU.checked)))
			Error("CUDA sky check incomplete (failure, skipped packets or CPU retries).\n");
		if (!ok)
		{
			Warning("CUDA sky failed; affected work recomputed on CPU.\n");
		}
		else
		{
			Msg("CUDA sky %s: %llu packets, %llu batches, %ld CPU retries.\n",
				skyGPU.check ? "verified" : "complete", stats.packets, stats.batches, skyGPU.retried);
		}
	}
	if (skyGPU.module)
	{
		FreeLibrary(skyGPU.module);
		skyGPU.module = NULL;
	}
}
