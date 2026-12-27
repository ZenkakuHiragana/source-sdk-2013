#pragma once

// The host has included vrad.h. Own only the temporary flattened copies;
// callers upload them synchronously before the scene goes out of scope.
#include "sky.h"

namespace
{
sky::Vec SkyVec(const Vector &v)
{
	return { v.x, v.y, v.z };
}

struct RayGeometry
{
	sky::Scene scene = {};
	sky::Node *nodes = NULL;
	sky::Triangle *triangles = NULL;

	RayGeometry()
	{
		static_assert(sizeof(TriIntersectData_t)==sizeof(sky::Triangle), "triangle layout");
		static_assert(offsetof(TriIntersectData_t,m_nCoordSelect0)==offsetof(sky::Triangle,c0), "coordinates");
		static_assert(sizeof(CacheOptimizedKDNode)==sizeof(sky::Node), "node layout");
		scene.mins = SkyVec(g_RtEnv.m_MinBound);
		scene.maxs = SkyVec(g_RtEnv.m_MaxBound);
		scene.nNodes = g_RtEnv.OptimizedKDTree.Count();
		scene.nTriangles = g_RtEnv.OptimizedTriangleList.Count();
		scene.nIndices = g_RtEnv.TriangleIndexList.Count();
		scene.indices = g_RtEnv.TriangleIndexList.Base();
		// Flatten the SDK's block vector once, not per light or per face.
		triangles = (sky::Triangle *)malloc(sizeof(sky::Triangle)*scene.nTriangles);
		nodes = (sky::Node *)malloc(sizeof(sky::Node)*scene.nNodes);
		if (nodes && triangles)
		{
			memcpy(nodes, g_RtEnv.OptimizedKDTree.Base(), sizeof(sky::Node)*scene.nNodes);
			for (int i=0; i<scene.nTriangles; ++i)
				memcpy(&triangles[i], &g_RtEnv.OptimizedTriangleList[i].m_Data.m_IntersectData, sizeof(sky::Triangle));
			scene.nodes = nodes;
			scene.triangles = triangles;
		}
	}
	~RayGeometry()
	{
		free(nodes);
		free(triangles);
	}
	RayGeometry(const RayGeometry &) = delete;
	RayGeometry &operator=(const RayGeometry &) = delete;
};
} // namespace
