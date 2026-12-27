// Included by lightmap.cpp. Only enabled around the non-incremental,
// local BuildFacelights pass, never while the ray scene is being built.
#include "module.h"
#include "sky.h"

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
};
FinalSky skyGPU = {};

sky::Vec SkyVec(const Vector &v)
{
	return { v.x, v.y, v.z };
}

bool UploadSky()
{
	static_assert(sizeof(TriIntersectData_t)==sizeof(sky::Triangle), "triangle layout");
	static_assert(offsetof(TriIntersectData_t,m_nCoordSelect0)==offsetof(sky::Triangle,c0), "coordinates");
	static_assert(sizeof(CacheOptimizedKDNode)==sizeof(sky::Node), "node layout");
	static_assert(NUMVERTEXNORMALS*16==sky::Directions, "Final quality");
	skyGPU.module = hammer_cuda::LoadCompanion();
	if (!skyGPU.module)
		return false;
	sky::Create create = reinterpret_cast<sky::Create>(GetProcAddress(skyGPU.module, "CreateSkyV1"));
	skyGPU.trace = reinterpret_cast<sky::Trace>(GetProcAddress(skyGPU.module, "TraceSkyV2"));
	skyGPU.destroy = reinterpret_cast<sky::Destroy>(GetProcAddress(skyGPU.module, "DestroySkyV1"));
	if (!create || !skyGPU.trace || !skyGPU.destroy)
		return false;

	sky::Scene scene = {};
	scene.mins = SkyVec(g_RtEnv.m_MinBound);
	scene.maxs = SkyVec(g_RtEnv.m_MaxBound);
	scene.length = float(MAX_TRACE_LENGTH);
	scene.epsilon = float(EQUAL_EPSILON);
	scene.skyFlag = TRACE_ID_SKY;
	scene.nNodes = g_RtEnv.OptimizedKDTree.Count();
	scene.nTriangles = g_RtEnv.OptimizedTriangleList.Count();
	scene.nIndices = g_RtEnv.TriangleIndexList.Count();
	scene.indices = g_RtEnv.TriangleIndexList.Base();
	// Flatten the SDK's block vector once, not per light or per face.
	sky::Triangle *triangles = (sky::Triangle *)malloc(sizeof(sky::Triangle)*scene.nTriangles);
	sky::Node *nodes = (sky::Node *)malloc(sizeof(sky::Node)*scene.nNodes);
	if (nodes && triangles)
	{
		memcpy(nodes, g_RtEnv.OptimizedKDTree.Base(), sizeof(sky::Node)*scene.nNodes);
		for (int i=0; i<scene.nTriangles; ++i)
			memcpy(&triangles[i], &g_RtEnv.OptimizedTriangleList[i].m_Data.m_IntersectData, sizeof(sky::Triangle));
		scene.nodes = nodes;
		scene.triangles = triangles;
		sky::Vec directions[sky::Directions];
		DirectionalSampler_t sampler;
		for (int j=0; j<sky::Directions; ++j)
		{
			skyGPU.normals[j] = sampler.NextValue();
			directions[j] = SkyVec(skyGPU.normals[j]);
		}
		scene.directions = directions;
		skyGPU.context = create(&scene);
	}
	free(nodes);
	free(triangles);
	return skyGPU.context != NULL;
}

void MakeSkyProbe(const FourVectors &pos, const FourVectors &normal, sky::Probe &probe)
{
	probe = {};
	// For this path flEpsilon is zero. As in TestLine_DoesHitSky, lane
	// zero's area determines recursion for the entire group of four.
	if (num_sky_cameras && !g_bNoSkyRecurse)
	{
		int leaf = PointLeafnum(pos.Vec(0));
		if (leaf >= 0)
		{
			int area = dleafs[leaf].area;
			probe.recurse = area >= 0 && area < numareas && area_sky_cameras[area] < 0;
		}
	}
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

fltx4 SkyFraction(int bits)
{
	return _mm_setr_ps(float(bits&1),float((bits>>1)&1),float((bits>>2)&1),float((bits>>3)&1));
}
} // namespace

void BeginFinalSky(bool check)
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
	else if (!UploadSky())
		why = "companion, memory or device unavailable";
	if (why)
	{
		if (check)
			Error("CUDA sky check unavailable: %s.\n",why);
		Warning("CUDA sky: %s; using CPU.\n",why);
		return;
	}
	Msg("CUDA sky: %d directions, %d triangles, %d sky cameras%s.\n",
		sky::Directions, g_RtEnv.OptimizedTriangleList.Count(), num_sky_cameras, check ? ", checking each packet" : "");
}

void EndFinalSky()
{
	if (skyGPU.context)
	{
		sky::Stats stats = {};
		bool ok = skyGPU.destroy(skyGPU.context,&stats) && !skyGPU.failed;
		skyGPU.context = NULL;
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
