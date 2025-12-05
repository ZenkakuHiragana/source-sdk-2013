//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: Bridge between VRAD and CUDA ray tracing
//         This file handles conversion from RayTracingEnvironment to CUDA structures
//
//=============================================================================//

#include "vrad.h"
#include "vrad_cuda.h"
#include <vector>
#include <mutex>
#include <atomic>
#include <shared_mutex>
#include <unordered_map>

// Global flag for CUDA usage
bool g_bUseCUDA = false;
static bool g_bCUDAInitialized = false;

//-----------------------------------------------------------------------------
// Mega-batch system for leaf ambient lighting
// C++17 thread-safe implementation
//-----------------------------------------------------------------------------

// Work item for a single leaf's ambient computation
struct LeafAmbientWorkItem
{
    int leafID;
    Vector vStart;
    float extent;
    float tanTheta;
    int rayStartIndex;      // Starting index in the mega ray buffer
    Vector radcolor[NUMVERTEXNORMALS];  // Output storage
    bool completed;
};

// Global mega-batch state
static std::vector<CUDARay> g_megaBatchRays;
static std::vector<CUDARayResult> g_megaBatchResults;
static std::vector<LeafAmbientWorkItem> g_leafWorkItems;
static std::mutex g_megaBatchMutex;
static std::atomic<int> g_nextWorkID{0};
static bool g_megaBatchInitialized = false;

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
    
    // Build 4 rays for immediate execution
    CUDARay rays[4];
    CUDARayResult results[4];
    float rayLengths[4];
    
    for (int i = 0; i < 4; i++)
    {
        rays[i].origin.x = start.X(i);
        rays[i].origin.y = start.Y(i);
        rays[i].origin.z = start.Z(i);
        
        float3 dir;
        dir.x = stop.X(i) - start.X(i);
        dir.y = stop.Y(i) - start.Y(i);
        dir.z = stop.Z(i) - start.Z(i);
        
        float len = sqrtf(dir.x*dir.x + dir.y*dir.y + dir.z*dir.z);
        rayLengths[i] = len;
        
        if (len > 0.0f)
        {
            float invLen = 1.0f / len;
            rays[i].direction.x = dir.x * invLen;
            rays[i].direction.y = dir.y * invLen;
            rays[i].direction.z = dir.z * invLen;
        }
        else
        {
            rays[i].direction.x = 0;
            rays[i].direction.y = 0;
            rays[i].direction.z = 1;
        }
        
        rays[i].tMin = 0.0f;
        rays[i].tMax = len;
        rays[i].skipId = (staticPropIndexToIgnore >= 0) ? 
                     (TRACE_ID_STATICPROP | staticPropIndexToIgnore) : -1;
        rays[i].padding = 0;
    }
    
    // Execute immediately on GPU (synchronous)
    CUDA_TraceRays(rays, results, 4);
    
    // Process results immediately
    float visibility[4];
    for (int i = 0; i < 4; i++)
    {
        if (results[i].hitId == -1 || results[i].hitDistance >= rayLengths[i])
        {
            visibility[i] = 1.0f;  // No occlusion
        }
        else
        {
            visibility[i] = 0.0f;  // Occluded
        }
    }
    
    *pFractionVisible = LoadUnalignedSIMD(visibility);
}

void CUDA_FlushTestLines()
{
    // No longer needed - CUDA_QueueTestLine now executes synchronously
    // Kept for API compatibility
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
// Batched spherical sampling for ComputeAmbientFromSphericalSamples
// Traces NUMVERTEXNORMALS (162) rays in one GPU batch
//-----------------------------------------------------------------------------
#include "mathlib/anorms.h"

void CUDA_BatchTraceSphericalSamples(
    const Vector& vStart,
    float extent,
    float* hitFractions,    // Output: array of NUMVERTEXNORMALS floats
    int* hitTriangles)      // Output: array of NUMVERTEXNORMALS ints (triangle IDs, -1 if no hit)
{
    if (!g_bCUDAInitialized)
    {
        // Fill with "no hit" values
        for (int i = 0; i < NUMVERTEXNORMALS; i++)
        {
            hitFractions[i] = 1.0f;
            if (hitTriangles) hitTriangles[i] = -1;
        }
        return;
    }
    
    // Build ray batch
    std::vector<CUDARay> rays(NUMVERTEXNORMALS);
    std::vector<CUDARayResult> results(NUMVERTEXNORMALS);
    
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        Vector vEnd = vStart + g_anorms[i] * extent;
        Vector dir = vEnd - vStart;
        float len = dir.Length();
        
        rays[i].origin.x = vStart.x;
        rays[i].origin.y = vStart.y;
        rays[i].origin.z = vStart.z;
        
        if (len > 0.0f)
        {
            float invLen = 1.0f / len;
            rays[i].direction.x = dir.x * invLen;
            rays[i].direction.y = dir.y * invLen;
            rays[i].direction.z = dir.z * invLen;
        }
        else
        {
            rays[i].direction.x = 0;
            rays[i].direction.y = 0;
            rays[i].direction.z = 1;
        }
        
        rays[i].tMin = 0.0f;
        rays[i].tMax = len;
        rays[i].skipId = -1;
        rays[i].padding = 0;
    }
    
    // Execute batch on GPU
    CUDA_TraceRays(rays.data(), results.data(), NUMVERTEXNORMALS);
    
    // Extract results
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        if (results[i].hitId != -1 && results[i].hitDistance < rays[i].tMax)
        {
            hitFractions[i] = results[i].hitDistance / rays[i].tMax;
            if (hitTriangles) hitTriangles[i] = results[i].hitId;
        }
        else
        {
            hitFractions[i] = 1.0f;
            if (hitTriangles) hitTriangles[i] = -1;
        }
    }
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

//-----------------------------------------------------------------------------
// Helper to find the skylight for ambient computation
//-----------------------------------------------------------------------------
static directlight_t* FindAmbientSkyLight()
{
    // Search for the skylight
    for (directlight_t* dl = activelights; dl; dl = dl->next)
    {
        if (dl->light.type == emit_skyambient)
            return dl;
    }
    return nullptr;
}

//-----------------------------------------------------------------------------
// Compute lightmap color contribution from a face
// This replicates ComputeLightmapColorFromAverage from vraddetailprops.cpp
//-----------------------------------------------------------------------------
static void ComputeLightmapColorForFace(dface_t* pFace, directlight_t* pSkylight, float scale, Vector& outColor)
{
    if (!pFace)
        return;
        
    texinfo_t* pTex = &texinfo[pFace->texinfo];
    
    // If we hit the sky, use the sky ambient
    if (pTex->flags & SURF_SKY)
    {
        if (pSkylight)
        {
            // Add in sky ambient
            Vector amb = pSkylight->light.intensity / 255.0f;
            outColor += amb * scale;
        }
        return;
    }
    
    // Only process style 0 for leaf ambient (same as CalcRayAmbientLighting)
    if (pFace->styles[0] == 255)
        return;
        
    ColorRGBExp32* pAvgColor = dface_AvgLightColor(pFace, 0);
    
    // Convert from ColorRGBExp32 to linear float
    Vector color;
    color[0] = TexLightToLinear(pAvgColor->r, pAvgColor->exponent);
    color[1] = TexLightToLinear(pAvgColor->g, pAvgColor->exponent);
    color[2] = TexLightToLinear(pAvgColor->b, pAvgColor->exponent);
    
    // Apply surface reflectivity
    VectorMultiply(color, dtexdata[pTex->texdata].reflectivity, color);
    
    outColor += color * scale;
}

//-----------------------------------------------------------------------------
// Full batch ambient lighting computation
// Traces NUMVERTEXNORMALS rays on GPU and computes lightmap colors from hits
//-----------------------------------------------------------------------------
void CUDA_BatchComputeAmbientLighting(
    int iThread,
    const Vector& vStart,
    float extent,
    float tanTheta,
    Vector radcolor[NUMVERTEXNORMALS])
{
    // Initialize output colors to zero
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        radcolor[i].Init();
    }
    
    if (!g_bCUDAInitialized)
        return;
    
    // Build ray batch
    std::vector<CUDARay> rays(NUMVERTEXNORMALS);
    std::vector<CUDARayResult> results(NUMVERTEXNORMALS);
    std::vector<float> rayLengths(NUMVERTEXNORMALS);
    
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        Vector vEnd = vStart + g_anorms[i] * extent;
        Vector dir = vEnd - vStart;
        float len = dir.Length();
        
        rays[i].origin.x = vStart.x;
        rays[i].origin.y = vStart.y;
        rays[i].origin.z = vStart.z;
        
        if (len > 0.0f)
        {
            float invLen = 1.0f / len;
            rays[i].direction.x = dir.x * invLen;
            rays[i].direction.y = dir.y * invLen;
            rays[i].direction.z = dir.z * invLen;
        }
        else
        {
            rays[i].direction.x = 0;
            rays[i].direction.y = 0;
            rays[i].direction.z = 1;
        }
        
        rays[i].tMin = 0.0f;
        rays[i].tMax = len;
        rays[i].skipId = -1;
        rays[i].padding = 0;
        rayLengths[i] = len;
    }
    
    // Execute batch on GPU
    CUDA_TraceRays(rays.data(), results.data(), NUMVERTEXNORMALS);
    
    // Get skylight for ambient contribution
    directlight_t* pSkyLight = FindAmbientSkyLight();
    
    // Process results and compute lighting
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        if (results[i].hitId == -1 || results[i].hitDistance >= rayLengths[i])
        {
            // No hit - no contribution
            continue;
        }
        
        // Get the triangle ID from the hit
        int triangleIndex = results[i].hitId;
        
        // Look up the triangle to get the face index
        int triangleID = g_RtEnv.OptimizedTriangleList[triangleIndex].m_Data.m_IntersectData.m_nTriangleID;
        
        // Check if this is a face with lightmap (TRACE_ID_FACE)
        if (triangleID & TRACE_ID_FACE)
        {
            int faceIndex = triangleID & TRACE_ID_FACE_MASK;
            
            if (faceIndex >= 0 && faceIndex < numfaces)
            {
                dface_t* pFace = &g_pFaces[faceIndex];
                
                // Compute the approximate radius of a circle centered around the intersection point
                // This is used to blend between point sample and average
                float dist = rayLengths[i] * tanTheta * (results[i].hitDistance / rayLengths[i]);
                
                // Until 20" we use point sample weight, then blend in average until 40"
                // Since we don't have luxel coords from GPU, we just use face average
                // with appropriate blending
                float scaleAvg = RemapValClamped(dist, 20.0f, 40.0f, 0.0f, 1.0f);
                
                // For GPU path, always use average (no luxel coords available)
                // This matches the fallback in CalcRayAmbientLighting when m_bHasLuxel is false
                scaleAvg = 1.0f;
                
                ComputeLightmapColorForFace(pFace, pSkyLight, scaleAvg, radcolor[i]);
            }
        }
        else if (triangleID & TRACE_ID_SKY)
        {
            // Hit sky surface - add sky ambient
            if (pSkyLight)
            {
                Vector amb = pSkyLight->light.intensity / 255.0f;
                radcolor[i] += amb;
            }
        }
        // For TRACE_ID_OPAQUE or other types, no contribution (shadow)
    }
}

//-----------------------------------------------------------------------------
// Mega-batch system implementation
// Aggregates rays across multiple leaves before flushing to GPU in one operation
//-----------------------------------------------------------------------------

void CUDA_InitLeafAmbientMegaBatch(int numLeaves)
{
    std::lock_guard<std::mutex> lock(g_megaBatchMutex);
    
    // Pre-allocate for expected workload
    // Each leaf = NUMVERTEXNORMALS (162) rays
    int expectedRays = numLeaves * NUMVERTEXNORMALS;
    g_megaBatchRays.clear();
    g_megaBatchRays.reserve(expectedRays);
    g_megaBatchResults.clear();
    g_megaBatchResults.reserve(expectedRays);
    
    g_leafWorkItems.clear();
    g_leafWorkItems.reserve(numLeaves);
    
    g_nextWorkID.store(0);
    g_megaBatchInitialized = true;
    
    Msg("CUDA mega-batch initialized for %d leaves (%d expected rays)\n", numLeaves, expectedRays);
}

int CUDA_QueueLeafAmbientWork(
    int iThread,
    int leafID,
    const Vector& vStart,
    float extent,
    float tanTheta)
{
    if (!g_bCUDAInitialized || !g_megaBatchInitialized)
        return -1;
    
    std::lock_guard<std::mutex> lock(g_megaBatchMutex);
    
    // Allocate work item
    int workID = g_nextWorkID.fetch_add(1);
    
    LeafAmbientWorkItem work;
    work.leafID = leafID;
    work.vStart = vStart;
    work.extent = extent;
    work.tanTheta = tanTheta;
    work.rayStartIndex = (int)g_megaBatchRays.size();
    work.completed = false;
    
    // Initialize output colors to zero
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        work.radcolor[i].Init();
    }
    
    // Build rays for this leaf
    for (int i = 0; i < NUMVERTEXNORMALS; i++)
    {
        Vector vEnd = vStart + g_anorms[i] * extent;
        Vector dir = vEnd - vStart;
        float len = dir.Length();
        
        CUDARay ray;
        ray.origin.x = vStart.x;
        ray.origin.y = vStart.y;
        ray.origin.z = vStart.z;
        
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
        }
        
        ray.tMin = 0.0f;
        ray.tMax = len;
        ray.skipId = -1;
        ray.padding = 0;
        
        g_megaBatchRays.push_back(ray);
    }
    
    g_leafWorkItems.push_back(work);
    
    return workID;
}

void CUDA_FlushLeafAmbientMegaBatch()
{
    if (!g_bCUDAInitialized || !g_megaBatchInitialized)
        return;
    
    std::lock_guard<std::mutex> lock(g_megaBatchMutex);
    
    int totalRays = (int)g_megaBatchRays.size();
    int numWorkItems = (int)g_leafWorkItems.size();
    
    if (totalRays == 0)
    {
        Msg("CUDA mega-batch: No rays to trace\n");
        return;
    }
    
    Msg("CUDA mega-batch: Tracing %d rays for %d leaves in single GPU operation...\n", totalRays, numWorkItems);
    
    // Resize results buffer
    g_megaBatchResults.resize(totalRays);
    
    // SINGLE GPU call for all rays
    CUDA_TraceRays(g_megaBatchRays.data(), g_megaBatchResults.data(), totalRays);
    
    // Get skylight for ambient contribution
    directlight_t* pSkyLight = FindAmbientSkyLight();
    
    // Process results for each work item
    for (int w = 0; w < numWorkItems; w++)
    {
        LeafAmbientWorkItem& work = g_leafWorkItems[w];
        int rayBase = work.rayStartIndex;
        
        for (int i = 0; i < NUMVERTEXNORMALS; i++)
        {
            const CUDARayResult& result = g_megaBatchResults[rayBase + i];
            const CUDARay& ray = g_megaBatchRays[rayBase + i];
            float rayLen = ray.tMax;
            
            if (result.hitId == -1 || result.hitDistance >= rayLen)
            {
                // No hit - no contribution
                continue;
            }
            
            // Get the triangle ID from the hit
            int triangleIndex = result.hitId;
            int triangleID = g_RtEnv.OptimizedTriangleList[triangleIndex].m_Data.m_IntersectData.m_nTriangleID;
            
            // Check if this is a face with lightmap (TRACE_ID_FACE)
            if (triangleID & TRACE_ID_FACE)
            {
                int faceIndex = triangleID & TRACE_ID_FACE_MASK;
                
                if (faceIndex >= 0 && faceIndex < numfaces)
                {
                    dface_t* pFace = &g_pFaces[faceIndex];
                    
                    // For GPU path, always use average (no luxel coords available)
                    float scaleAvg = 1.0f;
                    
                    ComputeLightmapColorForFace(pFace, pSkyLight, scaleAvg, work.radcolor[i]);
                }
            }
            else if (triangleID & TRACE_ID_SKY)
            {
                // Hit sky surface - add sky ambient
                if (pSkyLight)
                {
                    Vector amb = pSkyLight->light.intensity / 255.0f;
                    work.radcolor[i] += amb;
                }
            }
        }
        
        work.completed = true;
    }
    
    Msg("CUDA mega-batch: Completed processing %d work items\n", numWorkItems);
}

void CUDA_GetLeafAmbientResult(int workID, Vector radcolor[NUMVERTEXNORMALS])
{
    std::lock_guard<std::mutex> lock(g_megaBatchMutex);
    
    if (workID >= 0 && workID < (int)g_leafWorkItems.size())
    {
        const LeafAmbientWorkItem& work = g_leafWorkItems[workID];
        for (int i = 0; i < NUMVERTEXNORMALS; i++)
        {
            radcolor[i] = work.radcolor[i];
        }
    }
    else
    {
        // Invalid work ID - return zeros
        for (int i = 0; i < NUMVERTEXNORMALS; i++)
        {
            radcolor[i].Init();
        }
    }
}

void CUDA_ShutdownLeafAmbientMegaBatch()
{
    std::lock_guard<std::mutex> lock(g_megaBatchMutex);
    
    g_megaBatchRays.clear();
    g_megaBatchResults.clear();
    g_leafWorkItems.clear();
    g_megaBatchInitialized = false;
    
    Msg("CUDA mega-batch shutdown\n");
}

//-----------------------------------------------------------------------------
// BuildFacelights GPU batch system implementation
// Collects visibility rays from ALL faces, executes in single GPU batch
//-----------------------------------------------------------------------------

// Key for visibility lookup: combines face, sampleGroup, and light indices
struct FacelightLookupKey
{
    int faceIdx;
    int sampleGroupIdx;
    int lightIdx;
    
    bool operator==(const FacelightLookupKey& other) const
    {
        return faceIdx == other.faceIdx && 
               sampleGroupIdx == other.sampleGroupIdx && 
               lightIdx == other.lightIdx;
    }
};

// Hash function for lookup key
struct FacelightKeyHash
{
    size_t operator()(const FacelightLookupKey& key) const
    {
        // Combine fields into a single hash
        size_t h1 = std::hash<int>()(key.faceIdx);
        size_t h2 = std::hash<int>()(key.sampleGroupIdx);
        size_t h3 = std::hash<int>()(key.lightIdx);
        return h1 ^ (h2 << 11) ^ (h3 << 22);
    }
};

// Global state for facelights batch system
static std::vector<CUDARay> g_facelightRays;
static std::vector<CUDARayResult> g_facelightResults;
static std::vector<FacelightRayWorkItem> g_facelightWorkItems;
static std::unordered_map<FacelightLookupKey, int, FacelightKeyHash> g_facelightLookup;
static std::mutex g_facelightMutex;
static std::atomic<int> g_facelightNextWorkID{0};
static bool g_facelightBatchInitialized = false;
static bool g_facelightResultsReady = false;  // True after CUDA_FlushFacelightsRays

void CUDA_InitFacelightsBatch(int numFaces, int estimatedRaysPerFace)
{
    std::lock_guard<std::mutex> lock(g_facelightMutex);
    
    // Estimate total rays: faces × samples × lights
    // Each face has ~16 samples average, each sample needs rays for ~35 lights
    // So ~numFaces × 16 × 35 × 4 rays = numFaces × 2240 rays
    int estimatedTotalRays = numFaces * estimatedRaysPerFace;
    
    g_facelightRays.clear();
    g_facelightResults.clear();
    g_facelightWorkItems.clear();
    
    // Pre-allocate with generous estimate (can use up to 2GB per user)
    // Each ray is ~48 bytes, result is ~24 bytes, workitem is ~24 bytes
    // 2GB / 96 bytes = ~22 million rays max
    int maxRays = min(estimatedTotalRays * 2, 20000000);  // Cap at 20M rays
    
    g_facelightRays.reserve(maxRays);
    g_facelightResults.reserve(maxRays);
    g_facelightWorkItems.reserve(numFaces * 50);  // ~50 work items per face
    
    g_facelightNextWorkID = 0;
    g_facelightBatchInitialized = true;
    
    Msg("CUDA Facelights batch initialized: expecting ~%d rays from %d faces\n", 
        estimatedTotalRays, numFaces);
}

int CUDA_QueueFacelightVisibilityRays(
    int faceIdx,
    int sampleGroupIdx,
    int lightIdx,
    const float samplePosX[4],
    const float samplePosY[4],
    const float samplePosZ[4],
    const float lightOriginX,
    const float lightOriginY,
    const float lightOriginZ,
    const float rayLengths[4],
    int numValidRays,
    int skipId)
{
    if (!g_facelightBatchInitialized || !g_bCUDAInitialized)
        return -1;
    
    std::lock_guard<std::mutex> lock(g_facelightMutex);
    
    // Create work item
    FacelightRayWorkItem workItem;
    workItem.faceIdx = faceIdx;
    workItem.sampleGroupIdx = sampleGroupIdx;
    workItem.lightIdx = lightIdx;
    workItem.rayStartIdx = (int)g_facelightRays.size();
    workItem.numRays = numValidRays;
    
    // Add rays to batch
    for (int i = 0; i < numValidRays; i++)
    {
        CUDARay ray;
        
        ray.origin.x = samplePosX[i];
        ray.origin.y = samplePosY[i];
        ray.origin.z = samplePosZ[i];
        
        // Direction from sample to light
        float dx = lightOriginX - samplePosX[i];
        float dy = lightOriginY - samplePosY[i];
        float dz = lightOriginZ - samplePosZ[i];
        
        float len = rayLengths[i];
        if (len > 0.0f)
        {
            float invLen = 1.0f / len;
            ray.direction.x = dx * invLen;
            ray.direction.y = dy * invLen;
            ray.direction.z = dz * invLen;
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
        ray.skipId = skipId;
        ray.padding = 0;
        
        g_facelightRays.push_back(ray);
    }
    
    // Store work item and return ID
    int workID = g_facelightNextWorkID++;
    g_facelightWorkItems.push_back(workItem);
    
    // Add to lookup map for fast Phase 3 queries
    FacelightLookupKey key;
    key.faceIdx = faceIdx;
    key.sampleGroupIdx = sampleGroupIdx;
    key.lightIdx = lightIdx;
    g_facelightLookup[key] = workID;
    
    return workID;
}

void CUDA_FlushFacelightsRays()
{
    if (!g_facelightBatchInitialized || !g_bCUDAInitialized)
        return;
    
    std::lock_guard<std::mutex> lock(g_facelightMutex);
    
    int numRays = (int)g_facelightRays.size();
    if (numRays == 0)
    {
        Msg("CUDA Facelights: No rays to trace\n");
        return;
    }
    
    Msg("CUDA Facelights: Tracing %d visibility rays in single GPU batch...\n", numRays);
    
    // Resize results buffer
    g_facelightResults.resize(numRays);
    
    // Single GPU call for all rays!
    CUDA_TraceRays(g_facelightRays.data(), g_facelightResults.data(), numRays);
    
    // Mark results as ready for lookup
    g_facelightResultsReady = true;
    
    Msg("CUDA Facelights: GPU batch complete. %d work items ready for result retrieval.\n", 
        (int)g_facelightWorkItems.size());
}

void CUDA_GetFacelightVisibility(int workId, float pFractionVisible[4])
{
    // Default to fully visible
    for (int i = 0; i < 4; i++)
        pFractionVisible[i] = 1.0f;
    
    if (!g_facelightBatchInitialized)
        return;
    
    // No lock needed for read access after flush is complete
    if (workId < 0 || workId >= (int)g_facelightWorkItems.size())
        return;
    
    const FacelightRayWorkItem& work = g_facelightWorkItems[workId];
    
    for (int i = 0; i < work.numRays; i++)
    {
        int rayIdx = work.rayStartIdx + i;
        if (rayIdx < (int)g_facelightResults.size())
        {
            const CUDARayResult& result = g_facelightResults[rayIdx];
            const CUDARay& ray = g_facelightRays[rayIdx];
            
            // Check if ray hit something before reaching the light
            if (result.hitId != -1 && result.hitDistance < ray.tMax)
            {
                pFractionVisible[i] = 0.0f;  // Occluded
            }
            else
            {
                pFractionVisible[i] = 1.0f;  // Visible
            }
        }
    }
}

int CUDA_GetFacelightsTotalRayCount()
{
    return (int)g_facelightRays.size();
}

int CUDA_GetFacelightsWorkItemCount()
{
    return (int)g_facelightWorkItems.size();
}

bool CUDA_HasFacelightResults()
{
    return g_facelightResultsReady;
}

bool CUDA_LookupFacelightVisibility(
    int faceIdx,
    int sampleGroupIdx,
    int lightIdx,
    float pFractionVisible[4])
{
    // Default to fully visible
    for (int i = 0; i < 4; i++)
        pFractionVisible[i] = 1.0f;
    
    if (!g_facelightResultsReady)
        return false;
    
    // Build lookup key
    FacelightLookupKey key;
    key.faceIdx = faceIdx;
    key.sampleGroupIdx = sampleGroupIdx;
    key.lightIdx = lightIdx;
    
    // Find in lookup map - no lock needed, read-only after flush
    auto it = g_facelightLookup.find(key);
    if (it == g_facelightLookup.end())
        return false;  // Not found, fall back to CPU
    
    int workId = it->second;
    
    // Get visibility from results
    if (workId < 0 || workId >= (int)g_facelightWorkItems.size())
        return false;
    
    const FacelightRayWorkItem& work = g_facelightWorkItems[workId];
    
    for (int i = 0; i < work.numRays; i++)
    {
        int rayIdx = work.rayStartIdx + i;
        if (rayIdx < (int)g_facelightResults.size())
        {
            const CUDARayResult& result = g_facelightResults[rayIdx];
            const CUDARay& ray = g_facelightRays[rayIdx];
            
            // Check if ray hit something before reaching the light
            if (result.hitId != -1 && result.hitDistance < ray.tMax)
            {
                pFractionVisible[i] = 0.0f;  // Occluded
            }
            else
            {
                pFractionVisible[i] = 1.0f;  // Visible
            }
        }
    }
    
    return true;  // Cache hit
}

void CUDA_ShutdownFacelightsBatch()
{
    std::lock_guard<std::mutex> lock(g_facelightMutex);
    
    Msg("CUDA Facelights batch shutdown: traced %d rays, %d work items\n",
        (int)g_facelightRays.size(), (int)g_facelightWorkItems.size());
    
    g_facelightRays.clear();
    g_facelightResults.clear();
    g_facelightWorkItems.clear();
    g_facelightLookup.clear();
    g_facelightRays.shrink_to_fit();
    g_facelightResults.shrink_to_fit();
    g_facelightWorkItems.shrink_to_fit();
    g_facelightNextWorkID = 0;
    g_facelightBatchInitialized = false;
    g_facelightResultsReady = false;
}

//-----------------------------------------------------------------------------
// Thread-local context for Phase 3 visibility lookups
//-----------------------------------------------------------------------------

// Thread-local storage for current face/sample/light context
static thread_local int tls_currentFaceIdx = -1;
static thread_local int tls_currentSampleGroupIdx = -1;
static thread_local int tls_currentLightIdx = -1;

void CUDA_SetFacelightContext(int faceIdx, int sampleGroupIdx, int lightIdx)
{
    tls_currentFaceIdx = faceIdx;
    tls_currentSampleGroupIdx = sampleGroupIdx;
    tls_currentLightIdx = lightIdx;
}

void CUDA_ClearFacelightContext()
{
    tls_currentFaceIdx = -1;
    tls_currentSampleGroupIdx = -1;
    tls_currentLightIdx = -1;
}

bool CUDA_GetCachedVisibility(fltx4* pFractionVisible)
{
    // Default to fully visible
    *pFractionVisible = Four_Ones;
    
    if (!g_facelightResultsReady)
        return false;
    
    if (tls_currentFaceIdx < 0 || tls_currentSampleGroupIdx < 0 || tls_currentLightIdx < 0)
        return false;  // Context not set
    
    // Look up visibility in cache
    float visibility[4];
    if (!CUDA_LookupFacelightVisibility(
            tls_currentFaceIdx,
            tls_currentSampleGroupIdx,
            tls_currentLightIdx,
            visibility))
    {
        return false;  // Not in cache, fall back to CPU
    }
    
    // Convert to SIMD
    *pFractionVisible = LoadUnalignedSIMD(visibility);
    return true;
}
