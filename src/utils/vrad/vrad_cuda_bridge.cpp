//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: Bridge between VRAD and CUDA ray tracing
//         This file handles conversion from RayTracingEnvironment to CUDA structures
//
//=============================================================================//

#include "vrad.h"
#include "vrad_cuda.h"
#include <vector>

// Global flag for CUDA usage
bool g_bUseCUDA = false;
static bool g_bCUDAInitialized = false;

//-----------------------------------------------------------------------------
// Convert RayTracingEnvironment to CUDA structures and initialize
//-----------------------------------------------------------------------------
bool CUDA_InitFromRayTracingEnvironment(const RayTracingEnvironment& env)
{
    if (g_bCUDAInitialized)
        return true;
    
    if (!CUDA_IsAvailable())
    {
        Warning("CUDA is not available on this system\n");
        return false;
    }
    
    Msg("Converting ray tracing data for CUDA...\n");
    
    int numTriangles = env.OptimizedTriangleList.Count();
    int numNodes = env.OptimizedKDTree.Count();
    int numIndices = env.TriangleIndexList.Count();
    
    if (numTriangles == 0 || numNodes == 0)
    {
        Warning("No geometry data available for CUDA\n");
        return false;
    }
    
    // Convert triangles
    std::vector<CUDATriangle> cudaTriangles(numTriangles);
    for (int i = 0; i < numTriangles; i++)
    {
        const CacheOptimizedTriangle& srcTri = env.OptimizedTriangleList[i];
        const TriIntersectData_t& src = srcTri.m_Data.m_IntersectData;
        CUDATriangle& dst = cudaTriangles[i];
        
        dst.nx = src.m_flNx;
        dst.ny = src.m_flNy;
        dst.nz = src.m_flNz;
        dst.d = src.m_flD;
        dst.triangleID = src.m_nTriangleID;
        
        for (int j = 0; j < 6; j++)
            dst.projectedEdgeEquations[j] = src.m_ProjectedEdgeEquations[j];
        
        dst.coordSelect0 = src.m_nCoordSelect0;
        dst.coordSelect1 = src.m_nCoordSelect1;
        dst.flags = src.m_nFlags;
        dst.padding = 0;
    }
    
    // Convert KD nodes
    std::vector<CUDAKDNode> cudaNodes(numNodes);
    for (int i = 0; i < numNodes; i++)
    {
        const CacheOptimizedKDNode& src = env.OptimizedKDTree[i];
        CUDAKDNode& dst = cudaNodes[i];
        
        dst.children = src.Children;
        dst.splittingPlaneValue = src.SplittingPlaneValue;
    }
    
    // Setup bounds
    CUDABounds bounds;
    bounds.minBound.x = env.m_MinBound.x;
    bounds.minBound.y = env.m_MinBound.y;
    bounds.minBound.z = env.m_MinBound.z;
    bounds.maxBound.x = env.m_MaxBound.x;
    bounds.maxBound.y = env.m_MaxBound.y;
    bounds.maxBound.z = env.m_MaxBound.z;
    
    // Initialize CUDA
    bool result = CUDA_Init(
        cudaTriangles.data(), numTriangles,
        cudaNodes.data(), numNodes,
        env.TriangleIndexList.Base(), numIndices,
        &bounds
    );
    
    if (result)
    {
        g_bCUDAInitialized = true;
        Msg("CUDA ray tracing initialized with %d triangles, %d nodes\n", 
            numTriangles, numNodes);
    }
    
    return result;
}

//-----------------------------------------------------------------------------
// Shutdown CUDA
//-----------------------------------------------------------------------------
void CUDA_ShutdownBridge()
{
    if (g_bCUDAInitialized)
    {
        CUDA_Shutdown();
        g_bCUDAInitialized = false;
    }
}

//-----------------------------------------------------------------------------
// Batch ray tracing helpers for VRAD integration
//-----------------------------------------------------------------------------

// Thread-local storage for ray batches
static thread_local std::vector<CUDARay> tls_rayBuffer;
static thread_local std::vector<CUDARayResult> tls_resultBuffer;
static thread_local std::vector<fltx4*> tls_outputPointers;

// Maximum batch size before auto-flush (64K rays = good GPU utilization)
static const int MAX_BATCH_SIZE = 65536;

void CUDA_QueueTestLine(
    const FourVectors& start,
    const FourVectors& stop,
    fltx4* pFractionVisible,
    int staticPropIndexToIgnore)
{
    if (!g_bCUDAInitialized)
        return;
    
    // Queue 4 rays
    for (int i = 0; i < 4; i++)
    {
        CUDARay ray;
        ray.origin.x = start.X(i);
        ray.origin.y = start.Y(i);
        ray.origin.z = start.Z(i);
        
        float3 dir;
        dir.x = stop.X(i) - start.X(i);
        dir.y = stop.Y(i) - start.Y(i);
        dir.z = stop.Z(i) - start.Z(i);
        
        float len = sqrtf(dir.x*dir.x + dir.y*dir.y + dir.z*dir.z);
        if (len > 0.0f)
        {
            float invLen = 1.0f / len;
            ray.direction.x = dir.x * invLen;
            ray.direction.y = dir.y * invLen;
            ray.direction.z = dir.z * invLen;
        }
        else
        {
            ray.direction.x = 0;
            ray.direction.y = 0;
            ray.direction.z = 1;
            len = 0;
        }
        
        ray.tMin = 0.0f;
        ray.tMax = len;
        ray.skipId = (staticPropIndexToIgnore >= 0) ? 
                     (TRACE_ID_STATICPROP | staticPropIndexToIgnore) : -1;
        ray.padding = 0;
        
        tls_rayBuffer.push_back(ray);
    }
    
    tls_outputPointers.push_back(pFractionVisible);
    
    // Auto-flush when batch is full to maintain efficiency
    if ((int)tls_rayBuffer.size() >= MAX_BATCH_SIZE)
    {
        CUDA_FlushTestLines();
    }
}

void CUDA_FlushTestLines()
{
    if (!g_bCUDAInitialized || tls_rayBuffer.empty())
        return;
    
    int numRays = (int)tls_rayBuffer.size();
    tls_resultBuffer.resize(numRays);
    
    // Execute batch
    CUDA_TraceRays(tls_rayBuffer.data(), tls_resultBuffer.data(), numRays);
    
    // Process results back to FourVectors format
    int resultIdx = 0;
    for (size_t i = 0; i < tls_outputPointers.size(); i++)
    {
        fltx4* pOutput = tls_outputPointers[i];
        float visibility[4];
        
        for (int j = 0; j < 4; j++)
        {
            const CUDARayResult& result = tls_resultBuffer[resultIdx++];
            if (result.hitId == -1 || result.hitDistance >= tls_rayBuffer[resultIdx - 1].tMax)
            {
                visibility[j] = 1.0f;  // No occlusion
            }
            else
            {
                visibility[j] = 0.0f;  // Occluded
            }
        }
        
        *pOutput = LoadUnalignedSIMD(visibility);
    }
    
    // Clear buffers for next batch
    tls_rayBuffer.clear();
    tls_resultBuffer.clear();
    tls_outputPointers.clear();
}

int CUDA_GetQueuedRayCount()
{
    return (int)tls_rayBuffer.size();
}

//-----------------------------------------------------------------------------
// Helper for single ray trace (for CalcRayAmbientLighting)
//-----------------------------------------------------------------------------
bool CUDA_TraceSingleRay(
    const Vector& start,
    const Vector& end,
    float& hitFrac,
    int* pHitSurfaceIndex)
{
    if (!g_bCUDAInitialized)
        return false;
    
    CUDARay ray;
    ray.origin.x = start.x;
    ray.origin.y = start.y;
    ray.origin.z = start.z;
    
    Vector dir = end - start;
    float len = dir.Length();
    
    if (len > 0.0f)
    {
        dir /= len;
        ray.direction.x = dir.x;
        ray.direction.y = dir.y;
        ray.direction.z = dir.z;
    }
    else
    {
        return false;
    }
    
    ray.tMin = 0.0f;
    ray.tMax = len;
    ray.skipId = -1;
    ray.padding = 0;
    
    CUDARayResult result;
    CUDA_TraceRays(&ray, &result, 1);
    
    if (result.hitId != -1 && result.hitDistance < len)
    {
        hitFrac = result.hitDistance / len;
        if (pHitSurfaceIndex)
            *pHitSurfaceIndex = result.hitId;
        return true;
    }
    
    hitFrac = 1.0f;
    return false;
}

//-----------------------------------------------------------------------------
// Batch interface for leaf ambient lighting
//-----------------------------------------------------------------------------
class CUDALeafAmbientBatch
{
public:
    void AddRay(const Vector& start, const Vector& end, int outputIndex)
    {
        CUDARay ray;
        ray.origin.x = start.x;
        ray.origin.y = start.y;
        ray.origin.z = start.z;
        
        Vector dir = end - start;
        float len = dir.Length();
        
        if (len > 0.0f)
        {
            dir /= len;
            ray.direction.x = dir.x;
            ray.direction.y = dir.y;
            ray.direction.z = dir.z;
            ray.tMax = len;
        }
        else
        {
            ray.direction.x = 0;
            ray.direction.y = 0;
            ray.direction.z = 1;
            ray.tMax = 0;
        }
        
        ray.tMin = 0.0f;
        ray.skipId = -1;
        ray.padding = 0;
        
        m_rays.push_back(ray);
        m_outputIndices.push_back(outputIndex);
        m_rayLengths.push_back(len);
    }
    
    void Execute()
    {
        if (m_rays.empty())
            return;
        
        m_results.resize(m_rays.size());
        CUDA_TraceRays(m_rays.data(), m_results.data(), (int)m_rays.size());
    }
    
    bool GetResult(int batchIndex, float& hitFrac, int* pHitId = nullptr) const
    {
        if (batchIndex >= (int)m_results.size())
            return false;
        
        const CUDARayResult& result = m_results[batchIndex];
        float rayLen = m_rayLengths[batchIndex];
        
        if (result.hitId != -1 && result.hitDistance < rayLen)
        {
            hitFrac = result.hitDistance / rayLen;
            if (pHitId)
                *pHitId = result.hitId;
            return true;
        }
        
        hitFrac = 1.0f;
        return false;
    }
    
    int GetOutputIndex(int batchIndex) const
    {
        return m_outputIndices[batchIndex];
    }
    
    int GetRayCount() const { return (int)m_rays.size(); }
    
    void Clear()
    {
        m_rays.clear();
        m_results.clear();
        m_outputIndices.clear();
        m_rayLengths.clear();
    }
    
private:
    std::vector<CUDARay> m_rays;
    std::vector<CUDARayResult> m_results;
    std::vector<int> m_outputIndices;
    std::vector<float> m_rayLengths;
};

// Export for use in leaf_ambient_lighting.cpp
CUDALeafAmbientBatch* CUDA_CreateLeafAmbientBatch()
{
    return new CUDALeafAmbientBatch();
}

void CUDA_DestroyLeafAmbientBatch(CUDALeafAmbientBatch* batch)
{
    delete batch;
}
