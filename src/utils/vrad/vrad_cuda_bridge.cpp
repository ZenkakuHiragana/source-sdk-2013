//=============================================================================
// VRAD CUDA Bridge Implementation
// Provides CPU-side interface to GPU acceleration
//=============================================================================

#include "vrad.h"
#include "vrad_cuda.h"
#include <vector>
#include <mutex>

//-----------------------------------------------------------------------------
// Forward declarations for GPU kernel wrappers (implemented in vrad_cuda.cu)
//-----------------------------------------------------------------------------
extern "C" {
    bool CUDA_GPU_Init();
    void CUDA_GPU_Shutdown();
    bool CUDA_GPU_UploadKDTree(
        const void* kdTree, int numNodes,
        const void* triangles, int numTriangles,
        const void* triangleIndexList, int numIndices,
        const float* minBound, const float* maxBound);
    bool CUDA_GPU_UploadTriangles(const void* triangles, int numTriangles);
    bool CUDA_GPU_UploadLights(const void* lights, int numLights);
    void CUDA_GPU_ComputeLighting(const void* samples, void* results, int numSamples);
    
    // Ambient ray tracing functions
    bool CUDA_GPU_UploadLightmapData(const void* lightdata, int lightdataSize,
                                      const void* faceInfo, int numFaces);
    void CUDA_GPU_TraceAmbientRays(const void* rays, void* results, int numRays);
    
    // Triangle to face mapping for ambient lighting
    bool CUDA_GPU_UploadTriangleToFaceMap(const int* triangleToFaceMap, int numTriangles);
}

//-----------------------------------------------------------------------------
// Global CUDA state
//-----------------------------------------------------------------------------
bool g_bUseCUDA = false;
static bool g_bCUDAInitialized = false;
static bool g_bGPUAvailable = false;

// Scene data cached for GPU
static std::vector<CUDATriangle> g_cudaTriangles;
static std::vector<CUDAKDNode> g_cudaNodes;
static std::vector<CUDALight> g_cudaLights;

// Triangle index to face index mapping for ambient lighting
static std::vector<int> g_triangleToFaceMap;

// Mutex for thread safety
static std::mutex g_cudaMutex;

//-----------------------------------------------------------------------------
// CUDA Initialization
//-----------------------------------------------------------------------------

bool CUDA_Init()
{
    if (g_bCUDAInitialized)
        return true;
    
    Msg("CUDA: Initializing...\n");
    
    // Try to initialize actual GPU
    g_bGPUAvailable = CUDA_GPU_Init();
    
    if (g_bGPUAvailable)
    {
        Msg("CUDA: GPU device found and initialized\n");
    }
    else
    {
        Msg("CUDA: No GPU available, will use CPU fallback\n");
    }
    
    g_bCUDAInitialized = true;
    Msg("CUDA: Initialized successfully\n");
    return true;
}

void CUDA_Shutdown()
{
    if (!g_bCUDAInitialized)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    if (g_bGPUAvailable)
    {
        CUDA_GPU_Shutdown();
    }
    
    g_cudaTriangles.clear();
    g_cudaNodes.clear();
    g_cudaLights.clear();
    
    g_bCUDAInitialized = false;
    g_bGPUAvailable = false;
    Msg("CUDA: Shutdown complete\n");
}

bool CUDA_IsAvailable()
{
    return g_bCUDAInitialized;
}

//-----------------------------------------------------------------------------
// Geometry Upload
//-----------------------------------------------------------------------------

bool CUDA_UploadGeometry(
    const CUDATriangle* triangles, int numTriangles,
    const CUDAKDNode* nodes, int numNodes)
{
    if (!g_bCUDAInitialized)
        return false;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    g_cudaTriangles.assign(triangles, triangles + numTriangles);
    if (nodes && numNodes > 0)
    {
        g_cudaNodes.assign(nodes, nodes + numNodes);
    }
    
    // Upload to GPU if available
    if (g_bGPUAvailable)
    {
        if (!CUDA_GPU_UploadTriangles(triangles, numTriangles))
        {
            Msg("CUDA: Failed to upload triangles to GPU\n");
            g_bGPUAvailable = false;
        }
    }
    
    Msg("CUDA: Uploaded %d triangles, %d nodes\n", numTriangles, numNodes);
    return true;
}

//-----------------------------------------------------------------------------
// Light Upload
//-----------------------------------------------------------------------------

bool CUDA_UploadLights(const CUDALight* lights, int numLights)
{
    if (!g_bCUDAInitialized)
        return false;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    g_cudaLights.assign(lights, lights + numLights);
    
    // Upload to GPU if available
    if (g_bGPUAvailable)
    {
        if (!CUDA_GPU_UploadLights(lights, numLights))
        {
            Msg("CUDA: Failed to upload lights to GPU\n");
            g_bGPUAvailable = false;
        }
    }
    
    Msg("CUDA: Uploaded %d lights\n", numLights);
    return true;
}

//-----------------------------------------------------------------------------
// Ray Tracing (CPU simulation for now)
//-----------------------------------------------------------------------------

// Simple ray-triangle intersection
static bool RayTriangleIntersect(
    const float3& origin, const float3& dir,
    const float3& v0, const float3& v1, const float3& v2,
    float& t, float& u, float& v)
{
    const float EPSILON = 0.000001f;
    
    float3 edge1 = { v1.x - v0.x, v1.y - v0.y, v1.z - v0.z };
    float3 edge2 = { v2.x - v0.x, v2.y - v0.y, v2.z - v0.z };
    
    // Cross product: dir x edge2
    float3 h = { 
        dir.y * edge2.z - dir.z * edge2.y,
        dir.z * edge2.x - dir.x * edge2.z,
        dir.x * edge2.y - dir.y * edge2.x 
    };
    
    float a = edge1.x * h.x + edge1.y * h.y + edge1.z * h.z;
    
    if (a > -EPSILON && a < EPSILON)
        return false;
    
    float f = 1.0f / a;
    float3 s = { origin.x - v0.x, origin.y - v0.y, origin.z - v0.z };
    
    u = f * (s.x * h.x + s.y * h.y + s.z * h.z);
    if (u < 0.0f || u > 1.0f)
        return false;
    
    // Cross product: s x edge1
    float3 q = {
        s.y * edge1.z - s.z * edge1.y,
        s.z * edge1.x - s.x * edge1.z,
        s.x * edge1.y - s.y * edge1.x
    };
    
    v = f * (dir.x * q.x + dir.y * q.y + dir.z * q.z);
    if (v < 0.0f || u + v > 1.0f)
        return false;
    
    t = f * (edge2.x * q.x + edge2.y * q.y + edge2.z * q.z);
    
    return t > EPSILON;
}

void CUDA_TraceRays(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays)
{
    if (!g_bCUDAInitialized || g_cudaTriangles.empty())
    {
        // No geometry - all rays miss
        for (int i = 0; i < numRays; i++)
        {
            results[i].hitId = -1;
            results[i].hitDistance = rays[i].tMax;
        }
        return;
    }
    
    // Process each ray (would be parallel on GPU)
    #pragma omp parallel for
    for (int i = 0; i < numRays; i++)
    {
        const CUDARay& ray = rays[i];
        CUDARayResult& result = results[i];
        
        result.hitId = -1;
        result.hitDistance = ray.tMax;
        result.hitU = 0;
        result.hitV = 0;
        
        // Test against all triangles (brute force for now)
        for (int j = 0; j < (int)g_cudaTriangles.size(); j++)
        {
            if (j == ray.skipId)
                continue;
            
            const CUDATriangle& tri = g_cudaTriangles[j];
            float t, u, v;
            
            if (RayTriangleIntersect(ray.origin, ray.direction, 
                                     tri.v0, tri.v1, tri.v2, t, u, v))
            {
                if (t >= ray.tMin && t < result.hitDistance)
                {
                    result.hitDistance = t;
                    result.hitId = j;
                    result.hitU = u;
                    result.hitV = v;
                }
            }
        }
    }
}

//-----------------------------------------------------------------------------
// Full Lighting Computation - Uses GPU if available, otherwise CPU fallback
//-----------------------------------------------------------------------------

void CUDA_ComputeLighting(
    const CUDASample* samples,
    CUDALightResult* results,
    int numSamples)
{
    if (!g_bCUDAInitialized)
    {
        for (int i = 0; i < numSamples; i++)
        {
            results[i].color = { 0, 0, 0 };
        }
        return;
    }
    
    // Use GPU if available
    if (g_bGPUAvailable)
    {
        Msg("CUDA: Computing %d samples on GPU...\n", numSamples);
        CUDA_GPU_ComputeLighting(samples, results, numSamples);
        Msg("CUDA: GPU lighting computation complete\n");
        return;
    }
    
    // CPU fallback (slow but functional)
    Msg("CUDA: GPU not available, using CPU fallback (this will be slow)...\n");
    
    // Prepare rays for visibility testing
    std::vector<CUDARay> rays;
    std::vector<CUDARayResult> rayResults;
    
    // For each sample, trace rays to all lights
    int numLights = (int)g_cudaLights.size();
    rays.resize(numSamples * numLights);
    rayResults.resize(numSamples * numLights);
    
    // Build visibility rays
    for (int s = 0; s < numSamples; s++)
    {
        const CUDASample& sample = samples[s];
        
        for (int l = 0; l < numLights; l++)
        {
            const CUDALight& light = g_cudaLights[l];
            
            int rayIdx = s * numLights + l;
            CUDARay& ray = rays[rayIdx];
            
            // Direction from sample to light
            float dx = light.origin.x - sample.position.x;
            float dy = light.origin.y - sample.position.y;
            float dz = light.origin.z - sample.position.z;
            float dist = sqrtf(dx*dx + dy*dy + dz*dz);
            
            if (dist > 0.0f)
            {
                float invDist = 1.0f / dist;
                ray.direction.x = dx * invDist;
                ray.direction.y = dy * invDist;
                ray.direction.z = dz * invDist;
            }
            else
            {
                ray.direction = { 0, 0, 1 };
            }
            
            ray.origin = sample.position;
            ray.tMin = 0.1f;  // Offset to avoid self-intersection
            ray.tMax = dist - 0.1f;
            ray.skipId = -1;
        }
    }
    
    // Trace all visibility rays in one batch
    CUDA_TraceRays(rays.data(), rayResults.data(), (int)rays.size());
    
    // Compute lighting for each sample
    #pragma omp parallel for
    for (int s = 0; s < numSamples; s++)
    {
        const CUDASample& sample = samples[s];
        CUDALightResult& result = results[s];
        
        result.color = { 0, 0, 0 };
        
        for (int l = 0; l < numLights; l++)
        {
            int rayIdx = s * numLights + l;
            const CUDARayResult& rayResult = rayResults[rayIdx];
            
            // Skip if occluded
            if (rayResult.hitId != -1)
                continue;
            
            const CUDALight& light = g_cudaLights[l];
            const CUDARay& ray = rays[rayIdx];
            
            // Compute dot product with normal
            float dot = sample.normal.x * ray.direction.x +
                       sample.normal.y * ray.direction.y +
                       sample.normal.z * ray.direction.z;
            
            if (dot <= 0.0f)
                continue;
            
            // Compute distance attenuation
            float dist = ray.tMax + 0.1f;  // Restore original distance
            float falloff = 1.0f;
            
            if (dist > light.falloffStart)
            {
                if (dist >= light.falloffEnd)
                    continue;
                
                float t = (dist - light.falloffStart) / 
                         (light.falloffEnd - light.falloffStart);
                falloff = 1.0f - t;
            }
            
            // Accumulate light contribution
            float scale = dot * falloff;
            result.color.x += light.intensity.x * scale;
            result.color.y += light.intensity.y * scale;
            result.color.z += light.intensity.z * scale;
        }
    }
}

//-----------------------------------------------------------------------------
// High-level CUDA functions for VRAD integration
//-----------------------------------------------------------------------------

#include "lightmap.h"
#include "bsplib.h"

// Forward declarations for VRAD globals
extern RayTracingEnvironment g_RtEnv;

bool CUDA_BuildLightsFromDirectLights()
{
    if (!g_bCUDAInitialized)
        return false;
    
    std::vector<CUDALight> lights;
    
    // Count and convert lights from activelights list
    for (directlight_t* dl = activelights; dl != NULL; dl = dl->next)
    {
        CUDALight cudaLight;
        
        // Position
        cudaLight.origin.x = dl->light.origin.x;
        cudaLight.origin.y = dl->light.origin.y;
        cudaLight.origin.z = dl->light.origin.z;
        
        // Intensity (RGB)
        cudaLight.intensity.x = dl->light.intensity.x;
        cudaLight.intensity.y = dl->light.intensity.y;
        cudaLight.intensity.z = dl->light.intensity.z;
        
        // Light type
        cudaLight.type = (int)dl->light.type;
        
        // Falloff
        cudaLight.falloffStart = dl->m_flStartFadeDistance;
        cudaLight.falloffEnd = dl->m_flEndFadeDistance > 0 ? dl->m_flEndFadeDistance : 1e10f;
        
        // Spotlight parameters
        cudaLight.stopdot = dl->light.stopdot;
        cudaLight.stopdot2 = dl->light.stopdot2;
        
        // Direction for spotlights
        cudaLight.normal.x = dl->light.normal.x;
        cudaLight.normal.y = dl->light.normal.y;
        cudaLight.normal.z = dl->light.normal.z;
        
        // Face number for surface lights
        cudaLight.facenum = dl->facenum;
        
        lights.push_back(cudaLight);
    }
    
    if (lights.empty())
    {
        Msg("CUDA: No lights to upload\n");
        return false;
    }
    
    return CUDA_UploadLights(lights.data(), (int)lights.size());
}

bool CUDA_BuildGeometryFromRtEnv()
{
    if (!g_bCUDAInitialized)
        return false;
    
    // Get KD-tree data from RtEnv
    int numKDNodes = g_RtEnv.OptimizedKDTree.Count();
    int numTris = g_RtEnv.OptimizedTriangleList.Count();
    int numTriIndices = g_RtEnv.TriangleIndexList.Count();
    
    if (numKDNodes == 0 || numTris == 0)
    {
        Msg("CUDA: No KD-tree or geometry in RtEnv\n");
        return false;
    }
    
    Msg("CUDA: KD-tree has %d nodes, %d triangles, %d index entries\n", 
        numKDNodes, numTris, numTriIndices);
    
    // The KD-tree nodes are already in GPU-compatible format (CacheOptimizedKDNode = 8 bytes)
    // We can upload them directly
    
    // For triangles, we need them in intersection format (TriIntersectData_t)
    // The RtEnv triangles should already be in intersection format after SetupRayTracingAccelerationStructure()
    
    // Get bounds
    float minBound[3] = { g_RtEnv.m_MinBound.x, g_RtEnv.m_MinBound.y, g_RtEnv.m_MinBound.z };
    float maxBound[3] = { g_RtEnv.m_MaxBound.x, g_RtEnv.m_MaxBound.y, g_RtEnv.m_MaxBound.z };
    
    // Upload to GPU
    if (g_bGPUAvailable)
    {
        Msg("CUDA: CPU CacheOptimizedTriangle size = %zu bytes\n", sizeof(CacheOptimizedTriangle));
        Msg("CUDA: Attempting to upload KD-tree to GPU (g_bGPUAvailable=%d)...\n", g_bGPUAvailable ? 1 : 0);
        
        // CUtlBlockVector doesn't have contiguous memory, so we need to copy triangles to a buffer
        std::vector<CacheOptimizedTriangle> triangleBuffer(numTris);
        for (int i = 0; i < numTris; i++)
        {
            triangleBuffer[i] = g_RtEnv.OptimizedTriangleList[i];
        }
        Msg("CUDA: Copied %d triangles to contiguous buffer\n", numTris);
        
        // Upload KD-tree, triangles, and index list to GPU
        bool uploadResult = CUDA_GPU_UploadKDTree(
            g_RtEnv.OptimizedKDTree.Base(), numKDNodes,
            triangleBuffer.data(), numTris,
            g_RtEnv.TriangleIndexList.Base(), numTriIndices,
            minBound, maxBound);
        
        Msg("CUDA: Upload result: %s\n", uploadResult ? "SUCCESS" : "FAILED");
        
        if (!uploadResult)
        {
            Msg("CUDA: Failed to upload KD-tree to GPU\n");
            g_bGPUAvailable = false;
            return false;
        }
        Msg("CUDA: Uploaded KD-tree to GPU (%d nodes, %d triangles)\n", numKDNodes, numTris);
    }
    else
    {
        Msg("CUDA: GPU not available, skipping KD-tree upload\n");
    }
    
    // Also keep copies for CPU fallback
    std::vector<CUDATriangle> triangles;
    triangles.reserve(numTris);
    
    for (int i = 0; i < numTris; i++)
    {
        const CacheOptimizedTriangle& srcTri = g_RtEnv.GetTriangle(i);
        CUDATriangle tri;
        
        const Vector& v0 = srcTri.Vertex(0);
        const Vector& v1 = srcTri.Vertex(1);
        const Vector& v2 = srcTri.Vertex(2);
        
        tri.v0.x = v0.x; tri.v0.y = v0.y; tri.v0.z = v0.z;
        tri.v1.x = v1.x; tri.v1.y = v1.y; tri.v1.z = v1.z;
        tri.v2.x = v2.x; tri.v2.y = v2.y; tri.v2.z = v2.z;
        
        Vector edge1 = v1 - v0;
        Vector edge2 = v2 - v0;
        Vector normal = CrossProduct(edge1, edge2);
        VectorNormalize(normal);
        
        tri.normal.x = normal.x;
        tri.normal.y = normal.y;
        tri.normal.z = normal.z;
        
        tri.materialIndex = 0;
        tri.flags = srcTri.m_Data.m_GeometryData.m_nFlags;
        
        triangles.push_back(tri);
    }
    
    // Store for CPU fallback
    CUDA_UploadGeometry(triangles.data(), (int)triangles.size(), nullptr, 0);
    
    Msg("CUDA: Extracted %d triangles from RtEnv\n", (int)triangles.size());
    
    // Build triangle index to face index mapping for ambient lighting
    // The triangle ID in RtEnv may contain:
    // - TRACE_ID_OPAQUE (0x02000000) for brush triangles (not face-indexed)
    // - TRACE_ID_SKY (0x01000000) for sky triangles (not face-indexed)
    // - TRACE_ID_STATICPROP (0x04000000) for static props (not face-indexed)
    // - A valid face index (0 to numfaces-1) if added via AddBSPFace
    // For triangles with marker flags, we set the face index to -1
    
    g_triangleToFaceMap.clear();
    g_triangleToFaceMap.resize(numTris);
    
    int validFaceMappings = 0;
    for (int i = 0; i < numTris; i++)
    {
        const CacheOptimizedTriangle& srcTri = g_RtEnv.OptimizedTriangleList[i];
        int32 triID = srcTri.m_Data.m_IntersectData.m_nTriangleID;
        
        // Check if this is a marker flag or a valid face index
        if (triID & (TRACE_ID_OPAQUE | TRACE_ID_SKY | TRACE_ID_STATICPROP))
        {
            // This triangle has marker flags - not a valid face index
            g_triangleToFaceMap[i] = -1;
        }
        else if (triID >= 0 && triID < numfaces)
        {
            // This is a valid face index
            g_triangleToFaceMap[i] = triID;
            validFaceMappings++;
        }
        else
        {
            // Unknown ID, set to -1
            g_triangleToFaceMap[i] = -1;
        }
    }
    
    Msg("CUDA: Built triangle-to-face map: %d of %d triangles have valid face mappings\n", 
        validFaceMappings, numTris);
    
    // Upload the mapping to GPU
    if (g_bGPUAvailable)
    {
        if (!CUDA_GPU_UploadTriangleToFaceMap(g_triangleToFaceMap.data(), numTris))
        {
            Msg("CUDA: Failed to upload triangle-to-face map\n");
        }
    }
    
    return true;
}

bool CUDA_BuildAllFacelights()
{
    if (!g_bCUDAInitialized || !g_bUseCUDA)
        return false;
    
    Msg("CUDA: Building facelights on GPU...\n");
    
    double startTime = Plat_FloatTime();
    
    // Phase 1: Collect all samples from all faces
    std::vector<CUDASample> allSamples;
    std::vector<int> faceStarts;     // Start index in allSamples for each face
    std::vector<int> faceSampleCounts; // Number of samples for each face
    
    int totalSamples = 0;
    
    // First pass: count samples and prepare face data
    for (int facenum = 0; facenum < numfaces; facenum++)
    {
        faceStarts.push_back(totalSamples);
        
        dface_t* f = &g_pFaces[facenum];
        
        // Skip faces that don't need lighting
        if (!(g_FacesVisibleToLights[facenum >> 3] & (1 << (facenum & 7))))
        {
            faceSampleCounts.push_back(0);
            continue;
        }
        
        if (texinfo[f->texinfo].flags & TEX_SPECIAL)
        {
            faceSampleCounts.push_back(0);
            continue;
        }
        
        if (g_FacePatches.Element(facenum) == g_FacePatches.InvalidIndex())
        {
            faceSampleCounts.push_back(0);
            continue;
        }
        
        facelight_t* fl = &facelight[facenum];
        faceSampleCounts.push_back(fl->numsamples);
        totalSamples += fl->numsamples;
    }
    
    if (totalSamples == 0)
    {
        Msg("CUDA: No samples to process\n");
        return false;
    }
    
    Msg("CUDA: Collecting %d samples from %d faces...\n", totalSamples, numfaces);
    
    // Second pass: collect sample data
    allSamples.reserve(totalSamples);
    
    for (int facenum = 0; facenum < numfaces; facenum++)
    {
        int sampleCount = faceSampleCounts[facenum];
        if (sampleCount == 0)
            continue;
        
        facelight_t* fl = &facelight[facenum];
        
        for (int s = 0; s < sampleCount; s++)
        {
            CUDASample sample;
            sample.position.x = fl->sample[s].pos.x;
            sample.position.y = fl->sample[s].pos.y;
            sample.position.z = fl->sample[s].pos.z;
            sample.normal.x = fl->sample[s].normal.x;
            sample.normal.y = fl->sample[s].normal.y;
            sample.normal.z = fl->sample[s].normal.z;
            sample.faceIndex = facenum;
            sample.sampleIndex = s;
            
            allSamples.push_back(sample);
        }
    }
    
    // Phase 2: Compute lighting on GPU
    std::vector<CUDALightResult> results(totalSamples);
    
    Msg("CUDA: Computing lighting for %d samples...\n", totalSamples);
    
    CUDA_ComputeLighting(allSamples.data(), results.data(), totalSamples);
    
    // Phase 3: Write results back to facelight structures
    Msg("CUDA: Writing results back...\n");
    
    int resultIdx = 0;
    for (int facenum = 0; facenum < numfaces; facenum++)
    {
        int sampleCount = faceSampleCounts[facenum];
        if (sampleCount == 0)
            continue;
        
        dface_t* f = &g_pFaces[facenum];
        facelight_t* fl = &facelight[facenum];
        
        // Allocate light storage for style 0 if needed
        f->styles[0] = 0;
        for (int j = 1; j < MAXLIGHTMAPS; j++)
            f->styles[j] = 255;
        
        // Allocate lighting arrays
        if (!fl->light[0][0])
        {
            fl->light[0][0] = (LightingValue_t*)calloc(fl->numsamples, sizeof(LightingValue_t));
        }
        
        // Copy results
        for (int s = 0; s < sampleCount; s++)
        {
            const CUDALightResult& res = results[resultIdx++];
            
            LightingValue_t& lv = fl->light[0][0][s];
            lv.m_vecLighting.x = res.color.x;
            lv.m_vecLighting.y = res.color.y;
            lv.m_vecLighting.z = res.color.z;
            lv.m_flDirectSunAmount = 0.0f;
        }
    }
    
    double endTime = Plat_FloatTime();
    Msg("CUDA: BuildAllFacelights completed in %.2f seconds\n", endTime - startTime);
    
    return true;
}

//=============================================================================
// GPU Leaf Ambient Lighting
//=============================================================================

// GPU-compatible structures (must match vrad_cuda.cu)
struct GPUFaceInfoAmbient {
    int lightofs;
    int smax, tmax;
    int triangleID;
};

struct AmbientRayGPU {
    float origin[3];
    float direction[3];
    int sampleIdx;
    int rayIdx;
};

struct AmbientRayResultGPU {
    float color[3];
    float hitDist;
};

bool CUDA_UploadLightmapForAmbient()
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return false;
    
    // Prepare face info for GPU
    std::vector<GPUFaceInfoAmbient> faceInfos(numfaces);
    
    for (int i = 0; i < numfaces; i++)
    {
        const dface_t& face = g_pFaces[i];
        GPUFaceInfoAmbient& info = faceInfos[i];
        
        info.lightofs = face.lightofs / sizeof(ColorRGBExp32);  // Convert byte offset to element offset
        info.smax = face.m_LightmapTextureSizeInLuxels[0] + 1;
        info.tmax = face.m_LightmapTextureSizeInLuxels[1] + 1;
        info.triangleID = i;  // Direct mapping for now
    }
    
    // Upload lightmap data and face info
    int lightdataSize = pdlightdata->Count();
    if (lightdataSize == 0)
    {
        Msg("CUDA: No lightmap data available\n");
        return false;
    }
    
    if (!CUDA_GPU_UploadLightmapData(pdlightdata->Base(), lightdataSize,
                                      faceInfos.data(), numfaces))
    {
        Msg("CUDA: Failed to upload lightmap data\n");
        return false;
    }
    
    return true;
}

// External declarations for anorms
extern Vector g_anorms[162];  // NUMVERTEXNORMALS

bool CUDA_ComputeLeafAmbient(
    int numSamples,
    const Vector* samplePositions,  // Array of sample positions
    const int* sampleLeafIDs,       // Which leaf each sample belongs to
    Vector* outLightBoxColors)      // Output: 6 colors per sample (ambient cube)
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return false;
    
    Msg("CUDA: Computing ambient lighting for %d samples...\n", numSamples);
    double startTime = Plat_FloatTime();
    
    // Generate all rays (numSamples * 162 rays per sample)
    const int NUMVERTEXNORMALS = 162;
    int totalRays = numSamples * NUMVERTEXNORMALS;
    
    std::vector<AmbientRayGPU> rays(totalRays);
    
    for (int s = 0; s < numSamples; s++)
    {
        const Vector& pos = samplePositions[s];
        
        for (int r = 0; r < NUMVERTEXNORMALS; r++)
        {
            AmbientRayGPU& ray = rays[s * NUMVERTEXNORMALS + r];
            
            ray.origin[0] = pos.x;
            ray.origin[1] = pos.y;
            ray.origin[2] = pos.z;
            
            // Direction = g_anorms[r] (normalized direction on sphere)
            ray.direction[0] = g_anorms[r].x;
            ray.direction[1] = g_anorms[r].y;
            ray.direction[2] = g_anorms[r].z;
            
            ray.sampleIdx = s;
            ray.rayIdx = r;
        }
    }
    
    Msg("CUDA: Tracing %d ambient rays on GPU...\n", totalRays);
    
    // Trace all rays on GPU
    std::vector<AmbientRayResultGPU> results(totalRays);
    CUDA_GPU_TraceAmbientRays(rays.data(), results.data(), totalRays);
    
    // Accumulate results into ambient cubes
    // Box directions for 6 faces of ambient cube
    static const Vector g_BoxDirections[6] = {
        Vector(1, 0, 0), Vector(-1, 0, 0),
        Vector(0, 1, 0), Vector(0, -1, 0),
        Vector(0, 0, 1), Vector(0, 0, -1)
    };
    
    // Initialize output to zero
    for (int s = 0; s < numSamples; s++)
    {
        for (int box = 0; box < 6; box++)
        {
            outLightBoxColors[s * 6 + box].Init(0, 0, 0);
        }
    }
    
    // Accumulate ray colors into ambient cube
    std::vector<float> boxWeights(numSamples * 6, 0.0f);
    
    for (int rayIdx = 0; rayIdx < totalRays; rayIdx++)
    {
        const AmbientRayGPU& ray = rays[rayIdx];
        const AmbientRayResultGPU& result = results[rayIdx];
        
        if (result.hitDist < 0)
            continue;  // No hit
        
        int s = ray.sampleIdx;
        Vector rayDir(ray.direction[0], ray.direction[1], ray.direction[2]);
        Vector color(result.color[0], result.color[1], result.color[2]);
        
        // Add to each box face based on direction dot product
        for (int box = 0; box < 6; box++)
        {
            float dot = DotProduct(rayDir, g_BoxDirections[box]);
            if (dot > 0)
            {
                VectorMA(outLightBoxColors[s * 6 + box], dot, color, outLightBoxColors[s * 6 + box]);
                boxWeights[s * 6 + box] += dot;
            }
        }
    }
    
    // Normalize by accumulated weights
    for (int s = 0; s < numSamples; s++)
    {
        for (int box = 0; box < 6; box++)
        {
            float weight = boxWeights[s * 6 + box];
            if (weight > 0)
            {
                outLightBoxColors[s * 6 + box] /= weight;
            }
        }
    }
    
    double endTime = Plat_FloatTime();
    Msg("CUDA: Leaf ambient completed in %.2f seconds\n", endTime - startTime);
    
    return true;
}
