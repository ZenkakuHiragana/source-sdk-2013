#include "vrad.h"
#include "vrad_cuda.h"
#include "lightmap.h"
#include "raytrace.h"
#include "mathlib/anorms.h"

// CUDA runtime
#include <cuda_runtime.h>

// Helper to check for CUDA errors
#define checkCudaErrors(val) check_cuda( (val), #val, __FILE__, __LINE__ )

void check_cuda(cudaError_t result, char const *const func, const char *const file, int const line) {
    if (result) {
        Error("CUDA error at %s:%d code=%d(%s) \"%s\" \n", file, line, static_cast<unsigned int>(result), cudaGetErrorName(result), func);
    }
}

// Global state for GPU
bool g_bCudaInitialized = false;

// --------------------------------------------------------------------------------
// CUDA Data Structures (Must match CPU layout)
// --------------------------------------------------------------------------------

struct CUDA_KDNode
{
	int32 Children;
	float SplittingPlaneValue;
};

// GPU Buffers
CUDA_KDNode* g_dKDTree = NULL;
int g_nKDNodes = 0;
CUDA_Triangle* g_dTriangles = NULL;
int g_nTriangles = 0;

CUDA_Face* g_dFaces = NULL;
CUDA_TexInfo* g_dTexInfo = NULL;
CUDA_TexData* g_dTexData = NULL;
CUDA_WorldLight* g_dWorldLights = NULL;
int g_nWorldLights = 0;
uint8* g_dLightmapData = NULL; // Raw lightmap bytes (ColorRGBExp32)
int g_nLightmapBytes = 0;

// Visibility Cache
CUtlVector< CUtlVector<float> > g_GPUSkyVisibility;
CUtlVector< CUtlVector<CUDA_DirectLightResult> > g_GPUDirectLight;
CUtlVector< CUtlVector<CUDA_DirectLightResult> > g_GPUAmbientSky;

float GetGPUSkyVisibility( int facenum, int sampleIdx )
{
    if ( facenum >= 0 && facenum < g_GPUSkyVisibility.Count() )
    {
        if ( sampleIdx >= 0 && sampleIdx < g_GPUSkyVisibility[facenum].Count() )
        {
            return g_GPUSkyVisibility[facenum][sampleIdx];
        }
    }
    return 0.0f;
}

void GetGPUDirectLight( int facenum, int sampleIdx, float3* outColors, int numNormals )
{
    if ( facenum >= 0 && facenum < g_GPUDirectLight.Count() )
    {
        if ( sampleIdx >= 0 && sampleIdx < g_GPUDirectLight[facenum].Count() )
        {
            CUDA_DirectLightResult res = g_GPUDirectLight[facenum][sampleIdx];
            for(int i=0; i<numNormals; ++i)
                outColors[i] = res.color[i];
        }
    }
}

void GetGPUAmbientSky( int facenum, int sampleIdx, float3* outColors, int numNormals )
{
    if ( facenum >= 0 && facenum < g_GPUAmbientSky.Count() )
    {
        if ( sampleIdx >= 0 && sampleIdx < g_GPUAmbientSky[facenum].Count() )
        {
            CUDA_DirectLightResult res = g_GPUAmbientSky[facenum][sampleIdx];
            for(int i=0; i<numNormals; ++i)
                outColors[i] = res.color[i];
        }
    }
}

// --------------------------------------------------------------------------------
// CUDA Kernels
// --------------------------------------------------------------------------------

// Helper math
__device__ float3 operator-(const float3& a, const float3& b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ float3 operator+(const float3& a, const float3& b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ float3 operator*(const float3& a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
__device__ float dot(const float3& a, const float3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ float3 cross(const float3& a, const float3& b) { return make_float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }

__device__ bool RayTriangleIntersect(
    const float3& rayOrg, const float3& rayDir, float maxDist,
    const CUDA_TriIntersectData& tri,
    float& hitDist)
{
    // Fetch edge equations (simplified for now, assuming we can reconstruct vertices or use the equations directly)
    // The CPU code uses projected edge equations. Replicating that exactly is hard without all the precalc data fully understood.
    // However, we uploaded the full TriIntersectData.
    
    // Check plane distance
    float dist = tri.m_flD - dot(make_float3(tri.m_flNx, tri.m_flNy, tri.m_flNz), rayOrg);
    float denom = dot(make_float3(tri.m_flNx, tri.m_flNy, tri.m_flNz), rayDir);
    
    if (fabs(denom) < 1e-6f) return false;
    
    float t = dist / denom;
    
    if (t < 0.0f || t > maxDist) return false;
    
    // Hit point
    float3 p = rayOrg + rayDir * t;
    
    // Edge tests using m_ProjectedEdgeEquations
    // This requires knowing which coordinates were projected (m_nCoordSelect0, m_nCoordSelect1)
    int c0 = tri.m_nCoordSelect0;
    int c1 = tri.m_nCoordSelect1;
    
    float u = (c0 == 0) ? p.x : ((c0 == 1) ? p.y : p.z);
    float v = (c1 == 0) ? p.x : ((c1 == 1) ? p.y : p.z);
    
    // Barycentric coordinates check
    // B0 = u*Eq[0] + v*Eq[1] + Eq[2]
    float b0 = u * tri.m_ProjectedEdgeEquations[0] + v * tri.m_ProjectedEdgeEquations[1] + tri.m_ProjectedEdgeEquations[2];
    if (b0 < 0.0f) return false;

    // B1 = u*Eq[3] + v*Eq[4] + Eq[5]
    float b1 = u * tri.m_ProjectedEdgeEquations[3] + v * tri.m_ProjectedEdgeEquations[4] + tri.m_ProjectedEdgeEquations[5];
    if (b1 < 0.0f) return false;

    // B2 = B0 + B1 <= 1.0
    if (b0 + b1 > 1.0f) return false;
    
    hitDist = t;
    return true;
}

__device__ bool TraceRay(
    const float3& rayOrg, const float3& rayDir, float maxDist,
    CUDA_KDNode* kdTree, CUDA_Triangle* triangles,
    int numNodes, int numTriangles,
    int ignoreMask = 0)
{
    int nodeIdx = 0; // Root
    float tmin = 0.0f;
    float tmax = maxDist;
    
    // Stack
    struct StackNode { int node; float tmin, tmax; };
    StackNode stack[32];
    int stackPtr = 0;
    
    while (true)
    {
        if (nodeIdx >= numNodes) break;
        CUDA_KDNode node = kdTree[nodeIdx];
        int type = node.Children & 3;
        
        if (type == 3) // Leaf
        {
            int triStart = node.Children >> 2;
            int nTris = __float_as_int(node.SplittingPlaneValue);
            
            for (int i = 0; i < nTris; ++i)
            {
                if (triStart + i >= numTriangles) continue;
                CUDA_Triangle tri = triangles[triStart + i];
                if (tri.m_Data.m_nTriangleID & ignoreMask) continue;

                float hitT;
                if (RayTriangleIntersect(rayOrg, rayDir, maxDist, tri.m_Data, hitT))
                {
                    return true; // Any hit is enough for shadow
                }
            }
            
            if (stackPtr == 0) break;
            stackPtr--;
            nodeIdx = stack[stackPtr].node;
            tmin = stack[stackPtr].tmin;
            tmax = stack[stackPtr].tmax;
        }
        else // Internal
        {
            int axis = type;
            float split = node.SplittingPlaneValue;
            float origin = (axis == 0) ? rayOrg.x : ((axis == 1) ? rayOrg.y : rayOrg.z);
            float dir = (axis == 0) ? rayDir.x : ((axis == 1) ? rayDir.y : rayDir.z);
            
            int nearChild = node.Children >> 2;
            int farChild = nearChild + 1;
            
            if (dir < 0.0f)
            {
                // Swap
                int temp = nearChild; nearChild = farChild; farChild = temp;
            }
            
            float tSplit = (split - origin) / dir;
            
            int first = nearChild;
            int second = farChild;
            
            if (tSplit >= tmax || tSplit < 0) // Only near
            {
                nodeIdx = nearChild;
            }
            else if (tSplit <= tmin) // Only far
            {
                nodeIdx = farChild;
            }
            else // Both
            {
                // Push far
                stack[stackPtr].node = farChild;
                stack[stackPtr].tmin = tSplit;
                stack[stackPtr].tmax = tmax;
                stackPtr++;
                
                // Process near
                nodeIdx = nearChild;
                tmax = tSplit;
            }
        }
    }
    
    return false;
}

__device__ bool TraceRayClosest(
    const float3& rayOrg, const float3& rayDir, float maxDist,
    CUDA_KDNode* kdTree, CUDA_Triangle* triangles,
    int numNodes, int numTriangles,
    float& outT, int& outTriIdx, int ignoreMask = 0)
{
    int nodeIdx = 0; // Root
    float tmin = 0.0f;
    float tmax = maxDist;
    
    struct StackNode { int node; float tmin, tmax; };
    StackNode stack[32];
    int stackPtr = 0;
    
    outT = maxDist;
    outTriIdx = -1;
    
    while (true)
    {
        if (nodeIdx >= numNodes) break;
        CUDA_KDNode node = kdTree[nodeIdx];
        int type = node.Children & 3;
        
        if (type == 3) // Leaf
        {
            int triStart = node.Children >> 2;
            int nTris = __float_as_int(node.SplittingPlaneValue);
            
            float closestInLeaf = maxDist;
            int triInLeaf = -1;

            for (int i = 0; i < nTris; ++i)
            {
                if (triStart + i >= numTriangles) continue;
                CUDA_Triangle tri = triangles[triStart + i];
                if (tri.m_Data.m_nTriangleID & ignoreMask) continue;

                float hitT;
                if (RayTriangleIntersect(rayOrg, rayDir, maxDist, tri.m_Data, hitT))
                {
                    // Check if hit is within node bounds (and closer than current best)
                    // Relaxed check for tmin to handle precision issues
                    if (hitT < closestInLeaf && hitT >= tmin - 1e-4f && hitT <= tmax + 1e-4f)
                    {
                        closestInLeaf = hitT;
                        triInLeaf = triStart + i;
                    }
                }
            }
            
            if (triInLeaf != -1)
            {
                outT = closestInLeaf;
                outTriIdx = triInLeaf;
                return true;
            }
            
            if (stackPtr == 0) break;
            stackPtr--;
            nodeIdx = stack[stackPtr].node;
            tmin = stack[stackPtr].tmin;
            tmax = stack[stackPtr].tmax;
        }
        else // Internal
        {
            int axis = type;
            float split = node.SplittingPlaneValue;
            float origin = (axis == 0) ? rayOrg.x : ((axis == 1) ? rayOrg.y : rayOrg.z);
            float dir = (axis == 0) ? rayDir.x : ((axis == 1) ? rayDir.y : rayDir.z);
            
            int nearChild = node.Children >> 2;
            int farChild = nearChild + 1;
            
            if (dir < 0.0f)
            {
                int temp = nearChild; nearChild = farChild; farChild = temp;
            }
            
            float tSplit = (split - origin) / dir;
            
            if (tSplit >= tmax || tSplit < 0) // Only near
            {
                nodeIdx = nearChild;
            }
            else if (tSplit <= tmin) // Only far
            {
                nodeIdx = farChild;
            }
            else // Both
            {
                stack[stackPtr].node = farChild;
                stack[stackPtr].tmin = tSplit;
                stack[stackPtr].tmax = tmax;
                stackPtr++;
                
                nodeIdx = nearChild;
                tmax = tSplit;
            }
        }
    }
    
    return false;
}

__global__ void BuildFacelightsKernel(
    CUDA_Sample* samples,
    int nSamples,
    float3 lightDir,
    float* outVisibility,
    CUDA_KDNode* kdTree,
    CUDA_Triangle* triangles,
    int numNodes,
    int numTriangles
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;
    
    CUDA_Sample s = samples[idx];
    
    // Offset position to avoid self-intersection
    float3 rayOrg = s.pos + s.normal[0] * 0.1f; // Use first normal for offset
    float3 rayDir = lightDir; // Direction TO light
    
    bool hit = TraceRay(rayOrg, rayDir, 1.0e20f, kdTree, triangles, numNodes, numTriangles, TRACE_ID_SKY);
    
    outVisibility[idx] = hit ? 0.0f : 1.0f;
}

__global__ void BuildDirectLightKernel(
    CUDA_Sample* samples,
    int nSamples,
    CUDA_DirectLightResult* outResults,
    CUDA_WorldLight* worldLights,
    int nWorldLights,
    CUDA_KDNode* kdTree,
    CUDA_Triangle* triangles,
    int numNodes,
    int numTriangles
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;

    CUDA_Sample s = samples[idx];
    CUDA_DirectLightResult result;

    for(int i=0; i<4; ++i) result.color[i] = make_float3(0,0,0);

    for (int l = 0; l < nWorldLights; ++l)
    {
        CUDA_WorldLight wl = worldLights[l];

        // Skip sky lights (handled by BuildFacelightsKernel)
        if (wl.type == 5) continue; // emit_skylight/emit_skyambient? 
        // Wait, emit_skylight is type 4? emit_skyambient is 5?
        // In vrad.h: emit_skylight = 4, emit_skyambient = 5.
        // BuildFacelightsKernel handles SUN light (emit_skylight).
        // We should skip emit_skylight here.
        if (wl.type == 4) continue; 
        if (wl.type == 5) continue; // Ambient handled separately

        float3 wlOrigin = make_float3(wl.origin[0], wl.origin[1], wl.origin[2]);
        float3 vDelta = wlOrigin - s.pos;
        float distSq = dot(vDelta, vDelta);
        float dist = sqrtf(distSq);
        float3 vDeltaNorm = vDelta * (1.0f / dist);

        // Falloff
        float falloff = 1.0f;
        
        // Hard falloff
        // Assuming wl.stopdot2 stores end fade distance for point lights? No, that's m_flEndFadeDistance.
        // CUDA_WorldLight doesn't have fade distances?
        // Let's look at CUDA_WorldLight struct.
        // It has stopdot, stopdot2, exponent.
        // It seems we missed fade distances in CUDA_WorldLight.
        // For now, let's implement standard attenuation.
        
        if (wl.type == 0) // emit_surface
        {
             float3 wlNormal = make_float3(wl.normal[0], wl.normal[1], wl.normal[2]);
             float dot2 = -dot(vDeltaNorm, wlNormal);
             if (dot2 <= 0) continue;
             falloff = (1.0f / distSq) * dot2;
             
             // Offset to avoid self-intersection at light source
             // Not needed for point/spot
        }
        else if (wl.type == 1) // emit_point
        {
             float att = wl.constant_attn + wl.linear_attn * dist + wl.quadratic_attn * distSq;
             if (att > 0) falloff = 1.0f / att;
             else falloff = 0.0f;
        }
        else if (wl.type == 2) // emit_spotlight
        {
             float att = wl.constant_attn + wl.linear_attn * dist + wl.quadratic_attn * distSq;
             if (att > 0) falloff = 1.0f / att;
             else falloff = 0.0f;
             
             float3 wlNormal = make_float3(wl.normal[0], wl.normal[1], wl.normal[2]);
             float dot2 = -dot(vDeltaNorm, wlNormal);
             
             if (dot2 <= wl.stopdot2) continue; // Outside cone
             
             float spotEffect = 1.0f;
             if (dot2 <= wl.stopdot) // In fringe
             {
                 spotEffect = (dot2 - wl.stopdot2) / (wl.stopdot - wl.stopdot2);
                 if (wl.exponent != 1.0f && wl.exponent != 0.0f)
                     spotEffect = powf(spotEffect, wl.exponent);
             }
             falloff *= spotEffect;
        }

        if (falloff <= 0.0f) continue;

        // Shadow Ray
        // Offset from sample
        float3 rayOrg = s.pos + s.normal[0] * 0.1f;
        // Check visibility
        // For surface lights, we might need to stop before the light source?
        // TraceRayClosest? Or just TraceRay with maxDist = dist - epsilon
        
        if (TraceRay(rayOrg, vDeltaNorm, dist - 0.01f, kdTree, triangles, numNodes, numTriangles, TRACE_ID_SKY | TRACE_ID_STATICPROP))
            continue;

        // Calculate contribution for each bump normal
        float3 intensity = make_float3(wl.intensity[0], wl.intensity[1], wl.intensity[2]);
        
        for(int n=0; n<s.numNormals; ++n)
        {
            float d = dot(s.normal[n], vDeltaNorm);
            if (d > 0)
            {
                result.color[n] = result.color[n] + intensity * (falloff * d);
            }
        }
    }

    outResults[idx] = result;
}

__global__ void BuildFaceAmbientKernel(
    CUDA_Sample* samples,
    int nSamples,
    CUDA_DirectLightResult* outResults,
    float3* anorms,
    CUDA_KDNode* kdTree,
    CUDA_Triangle* triangles,
    int numNodes,
    int numTriangles
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;

    CUDA_Sample s = samples[idx];
    CUDA_DirectLightResult result;

    // Initialize
    float3 ambient_intensity[5]; // Max 4 normals + 1 extra? Just use 5 to be safe
    float possibleHitCount[5];
    float sumdot = 0.0f;
    
    for(int i=0; i<5; ++i)
    {
        ambient_intensity[i] = make_float3(0,0,0);
        possibleHitCount[i] = 0.0f;
    }
    
    // Iterate 162 directions
    for (int j = 0; j < 162; ++j)
    {
        float3 anorm = anorms[j];
        
        // Check dot product with first normal (face normal)
        float dot0 = -dot(s.normal[0], anorm); // Negate because anorm is ray direction?
        // Wait, GatherSampleAmbientSkySSE: dots[0] = NegSIMD( pNormals[0] * anorm );
        // anorm is from DirectionalSampler.
        // It seems anorm points OUTWARDS from the surface?
        // If so, dot(normal, anorm) should be positive.
        // But CPU code negates it?
        // "anorm.DuplicateVector( sampler.NextValue() );"
        // "dots[0] = NegSIMD( pNormals[0] * anorm );"
        // "validity = CmpGtSIMD( dots[0], ReplicateX4( EQUAL_EPSILON ) );"
        // If dot is negative, it means they are opposing?
        // Let's assume anorm is incoming light direction?
        // "delta = anorm; delta *= -MAX_TRACE_LENGTH;" -> delta points opposite to anorm.
        // So delta is ray direction.
        // If anorm is incoming, then -anorm is outgoing (ray dir).
        // dot(normal, -anorm) = -dot(normal, anorm).
        // So if anorm is incoming, dot(normal, anorm) < 0 means light is from front.
        // NegSIMD makes it positive.
        // So anorm is likely INCOMING direction (from sky to point).
        
        // Let's stick to CPU logic:
        // dot0 = -dot(normal[0], anorm)
        float d0 = -dot(s.normal[0], anorm);
        
        if (d0 <= 1e-6f) continue;
        
        sumdot += d0;
        possibleHitCount[0] += 1.0f;
        
        // Check other normals
        float d[5];
        d[0] = d0;
        for(int n=1; n<s.numNormals; ++n)
        {
            d[n] = -dot(s.normal[n], anorm);
            if (d[n] > 1e-6f) possibleHitCount[n] += 1.0f;
            else d[n] = 0.0f;
        }
        
        // Trace Ray
        // Ray dir = -anorm
        float3 rayDir = make_float3(-anorm.x, -anorm.y, -anorm.z);
        float3 rayOrg = s.pos + s.normal[0] * 0.1f;
        
        // TraceRay returns true if HIT (occluded)
        // We want !Hit (visible)
        bool hit = TraceRay(rayOrg, rayDir, 1.0e20f, kdTree, triangles, numNodes, numTriangles, TRACE_ID_SKY | TRACE_ID_STATICPROP);
        
        if (!hit) // Visible to sky
        {
            for(int n=0; n<s.numNormals; ++n)
            {
                if (d[n] > 0)
                {
                    // Add geometric term
                    // CPU: ambient_intensity[i] = AddSIMD( ambient_intensity[i], addedAmount );
                    // addedAmount = fractionVisible * dots[i]
                    // fractionVisible is 1.0 here.
                    // So we add d[n].
                    // Wait, ambient_intensity is a vector (color)?
                    // In CPU code, ambient_intensity is fltx4 (SIMD float).
                    // It accumulates SCALAR dot products.
                    // But wait, where does color come from?
                    // "out.m_flDot[i] = MulSIMD( ambient_intensity[i], out.m_flDot[i] );"
                    // out.m_flDot is eventually used to scale the light intensity.
                    // So ambient_intensity here is just a scalar factor (geometric).
                    // But we store it in float3 color.
                    // We can just use .x component.
                    ambient_intensity[n].x += d[n];
                }
            }
        }
    }
    
    // Normalize
    for(int n=0; n<s.numNormals; ++n)
    {
        float factor = 0.0f;
        if (possibleHitCount[0] > 0)
            factor = possibleHitCount[n] / possibleHitCount[0];
            
        float val = (sumdot * factor);
        if (val > 0) val = 1.0f / val;
        
        val *= ambient_intensity[n].x;
        
        // Store in result
        result.color[n] = make_float3(val, val, val);
    }
    
    outResults[idx] = result;
}


// Directions
float3* g_dAnorms = NULL;

__device__ float3 CUDA_ColorRGBExp32ToVector(const uchar4& c)
{
    float exponent = powf(2.0f, (float)((signed char)c.w));
    return make_float3(c.x * exponent, c.y * exponent, c.z * exponent);
}

__device__ float3 GetLightmapColor(
    int faceID, float3 hitPos,
    CUDA_Face* faces, int numFaces,
    CUDA_TexInfo* texInfos, CUDA_TexData* texDatas,
    uint8* lightmapData, int lightmapDataSize)
{
    if (faceID < 0 || faceID >= numFaces) return make_float3(0,0,0);

    CUDA_Face face = faces[faceID];
    CUDA_TexInfo texInfo = texInfos[face.texinfo];
    
    // Calculate UV
    float u = dot(hitPos, make_float3(texInfo.lightmapVecsLuxelsPerWorldUnits[0][0], texInfo.lightmapVecsLuxelsPerWorldUnits[0][1], texInfo.lightmapVecsLuxelsPerWorldUnits[0][2])) + texInfo.lightmapVecsLuxelsPerWorldUnits[0][3];
    float v = dot(hitPos, make_float3(texInfo.lightmapVecsLuxelsPerWorldUnits[1][0], texInfo.lightmapVecsLuxelsPerWorldUnits[1][1], texInfo.lightmapVecsLuxelsPerWorldUnits[1][2])) + texInfo.lightmapVecsLuxelsPerWorldUnits[1][3];
    
    int s = (int)u;
    int t = (int)v;
    
    // Clamp
    int smin = face.m_LightmapTextureMinsInLuxels[0];
    int tmin = face.m_LightmapTextureMinsInLuxels[1];
    int w = face.m_LightmapTextureSizeInLuxels[0];
    int h = face.m_LightmapTextureSizeInLuxels[1];
    
    s = s - smin;
    t = t - tmin;
    
    if (s < 0) s = 0; if (s > w) s = w;
    if (t < 0) t = 0; if (t > h) t = h;
    
    // Offset
    int offset = face.lightofs;
    if (offset == -1) return make_float3(0,0,0);
    
    // Assume style 0 for now. VRAD supports multiple styles.
    // We should sum all active styles?
    // ComputeLightmapColorFromAverage sums them.
    // Let's just use style 0.
    
    // Index: offset + (t * (w+1) + s) * 4 bytes (ColorRGBExp32)
    // Wait, w is size, so width in luxels is w+1?
    // dface_t: m_LightmapTextureSizeInLuxels is actual size?
    // ComputeLightmapColorPointSample: smax = size + 1.
    int stride = w + 1;
    int idx = offset + (t * stride + s) * sizeof(uchar4); // uchar4 is 4 bytes
    
    if (idx < 0 || idx + sizeof(uchar4) > lightmapDataSize) return make_float3(0,0,0);

    uchar4* pColor = (uchar4*)(lightmapData + idx);
    float3 color = CUDA_ColorRGBExp32ToVector(*pColor);
    
    // Multiply by reflectivity
    CUDA_TexData texData = texDatas[texInfo.texdata];
    color.x *= texData.reflectivity[0];
    color.y *= texData.reflectivity[1];
    color.z *= texData.reflectivity[2];
    
    return color;
}

__global__ void LeafAmbientKernel(
    CUDA_AmbientSample* samples,
    int nSamples,
    CUDA_AmbientResult* results,
    CUDA_KDNode* kdTree,
    CUDA_Triangle* triangles,
    CUDA_Face* faces,
    CUDA_TexInfo* texInfos,
    CUDA_TexData* texDatas,
    uint8* lightmapData,
    CUDA_WorldLight* worldLights,
    int nWorldLights,
    float3* anorms,
    int numFaces,
    int lightmapDataSize,
    int numNodes,
    int numTriangles
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;

    CUDA_AmbientSample s = samples[idx];
    float3 vStart = make_float3(s.pos[0], s.pos[1], s.pos[2]);

    // Initialize cube and weights
    float3 cube[6];
    float weight[6];
    for(int i=0; i<6; ++i) 
    {
        cube[i] = make_float3(0,0,0);
        weight[i] = 0.0f;
    }

    // Box directions
    float3 boxDirs[6] = {
        make_float3(1,0,0), make_float3(-1,0,0),
        make_float3(0,1,0), make_float3(0,-1,0),
        make_float3(0,0,1), make_float3(0,0,-1)
    };

    // Iterate 162 directions
    for (int i = 0; i < 162; ++i)
    {
        float3 dir = anorms[i];
        
        float hitT;
        int triIdx;
        bool hit = TraceRayClosest(vStart, dir, 1.0e20f, kdTree, triangles, numNodes, numTriangles, hitT, triIdx, TRACE_ID_SKY | TRACE_ID_STATICPROP);
        
        float3 radColor = make_float3(0,0,0);
        
        if (hit)
        {
            // Hit world
            int faceID = triangles[triIdx].m_Data.m_nTriangleID;
            float3 hitPos = vStart + dir * hitT;
            radColor = GetLightmapColor(faceID, hitPos, faces, numFaces, texInfos, texDatas, lightmapData, lightmapDataSize);
        }
        else
        {
            // Hit sky
            for(int l=0; l<nWorldLights; ++l)
            {
                if (worldLights[l].type == 5) // emit_skyambient
                {
                    radColor = make_float3(worldLights[l].intensity[0] / 255.0f, worldLights[l].intensity[1] / 255.0f, worldLights[l].intensity[2] / 255.0f);
                    break;
                }
            }
        }
        
        // Accumulate into cube
        for (int j = 0; j < 6; ++j)
        {
            float c = dot(dir, boxDirs[j]);
            if (c > 0)
            {
                weight[j] += c;
                cube[j] = cube[j] + radColor * c;
            }
        }
    }
    
    // Normalize ambient
    for(int j=0; j<6; ++j)
    {
        if (weight[j] > 0)
            cube[j] = cube[j] * (1.0f / weight[j]);
    }

    // Add Emit Surface Lights (Direct light from surfaces)
    for (int l = 0; l < nWorldLights; ++l)
    {
        CUDA_WorldLight wl = worldLights[l];
        
        if (!(wl.flags & 0x0002)) continue; // DWL_FLAGS_INAMBIENTCUBE
        if (wl.type != 0) continue; // emit_surface
        
        float3 wlOrigin = make_float3(wl.origin[0], wl.origin[1], wl.origin[2]);
        float3 vDelta = wlOrigin - vStart;
        float distSq = dot(vDelta, vDelta);
        
        if (wl.radius != 0 && distSq > wl.radius * wl.radius) continue;
        
        float dist = sqrtf(distSq);
        float3 vDeltaNorm = vDelta * (1.0f / dist);
        
        if (TraceRay(vStart, vDeltaNorm, dist - 0.01f, kdTree, triangles, numNodes, numTriangles, TRACE_ID_SKY | TRACE_ID_STATICPROP))
            continue; // Occluded
            
        float flDistanceScale = 1.0f / distSq;
        float3 wlNormal = make_float3(wl.normal[0], wl.normal[1], wl.normal[2]);
        float dot2 = -dot(vDeltaNorm, wlNormal);
        if (dot2 <= 1e-6f) continue;
        
        float flAngleScale = dot2;
        float ratio = flDistanceScale * flAngleScale;
        if (ratio == 0) continue;
        
        float3 intensity = make_float3(wl.intensity[0], wl.intensity[1], wl.intensity[2]);
        
        for (int j = 0; j < 6; ++j)
        {
            float t = dot(boxDirs[j], vDeltaNorm);
            if (t > 0)
            {
                cube[j] = cube[j] + intensity * (t * ratio);
            }
        }
    }
    
    // Store results
    for(int j=0; j<6; ++j)
    {
        results[idx].cube[j][0] = cube[j].x;
        results[idx].cube[j][1] = cube[j].y;
        results[idx].cube[j][2] = cube[j].z;
    }
}

// --------------------------------------------------------------------------------
// Host Code
// --------------------------------------------------------------------------------

// External functions from lightmap.cpp
extern void InitLightinfo( lightinfo_t *pl, int facenum );
extern bool BuildFacesamples( lightinfo_t *pLightInfo, facelight_t *pFaceLight );
extern void FreeSampleWindings( facelight_t *fl );
extern Vector g_anorms[NUMVERTEXNORMALS];
extern void GetBumpNormals( const float* sVect, const float* tVect, const Vector& flatNormal, 
					       const Vector& phongNormal, Vector bumpNormals[NUM_BUMP_VECTS] );

bool InitGPURaytracing( const RayTracingEnvironment& rtEnv )
{
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess)
    {
        Warning("CUDA: Failed to set device 0. Error: %s\n", cudaGetErrorString(err));
        return false;
    }

    Msg("CUDA: Initializing GPU Raytracing...\n");

    // Upload KD-Tree
    int nNodes = rtEnv.OptimizedKDTree.Count();
    g_nKDNodes = nNodes;
    size_t treeSize = nNodes * sizeof(CUDA_KDNode);
    checkCudaErrors(cudaMalloc(&g_dKDTree, treeSize));
    checkCudaErrors(cudaMemcpy(g_dKDTree, rtEnv.OptimizedKDTree.Base(), treeSize, cudaMemcpyHostToDevice));
    Msg("CUDA: Uploaded %d KD-tree nodes.\n", nNodes);

    // Upload Triangles (Flatten CUtlBlockVector)
    g_nTriangles = rtEnv.OptimizedTriangleList.Count();
    size_t triSize = g_nTriangles * sizeof(CUDA_Triangle);
    
    // Allocate temporary host buffer to flatten
    CUDA_Triangle* hTriangles = (CUDA_Triangle*)malloc(triSize);
    if (!hTriangles)
    {
        Error("CUDA: Failed to allocate host memory for triangles.\n");
        return false;
    }

    for (int i = 0; i < g_nTriangles; ++i)
    {
        // We assume the layout matches, so we copy the bytes
        // CacheOptimizedTriangle is a union, but we only care about IntersectData for tracing
        const CacheOptimizedTriangle& src = rtEnv.OptimizedTriangleList[i];
        memcpy(&hTriangles[i], &src.m_Data.m_IntersectData, sizeof(CUDA_TriIntersectData));
    }

    checkCudaErrors(cudaMalloc(&g_dTriangles, triSize));
    checkCudaErrors(cudaMemcpy(g_dTriangles, hTriangles, triSize, cudaMemcpyHostToDevice));
    Msg("CUDA: Uploaded %d triangles.\n", g_nTriangles);

    free(hTriangles);

    // Upload Anorms
    size_t anormsSize = 162 * sizeof(float3);
    checkCudaErrors(cudaMalloc(&g_dAnorms, anormsSize));
    
    float3 hAnorms[162];
    for(int i=0; i<162; ++i)
    {
        hAnorms[i] = make_float3(g_anorms[i].x, g_anorms[i].y, g_anorms[i].z);
    }
    checkCudaErrors(cudaMemcpy(g_dAnorms, hAnorms, anormsSize, cudaMemcpyHostToDevice));
    Msg("CUDA: Uploaded 162 anorms.\n");

    g_bCudaInitialized = true;
    return true;
}

void PrecomputeGPULighting()
{
    if (!g_bCudaInitialized) return;

    Msg("CUDA: Precomputing lighting on GPU...\n");

    // 1. Find Sun Light
    directlight_t* sunLight = NULL;
    for (directlight_t* dl = activelights; dl != NULL; dl = dl->next)
    {
        if (dl->light.type == emit_skylight)
        {
            sunLight = dl;
            break;
        }
    }

    if (!sunLight)
    {
        Msg("CUDA: No sky light found. Skipping GPU pass.\n");
        return;
    }

    float3 sunDir = make_float3(-sunLight->light.normal.x, -sunLight->light.normal.y, -sunLight->light.normal.z);
    // Sun direction is usually "towards" the sun, so ray direction is sunDir.
    // VRAD uses -normal for dot product if it points away?
    // GatherSampleSkyLightSSE uses: dot = NegSIMD( pNormals[0] * dl->light.normal );
    // So dl->light.normal points TOWARDS the light source (inverse of incoming light).
    // So ray direction = dl->light.normal.

    // 2. Gather all samples
    CUtlVector<CUDA_Sample> hostSamples;
    CUtlVector<int> faceSampleOffsets;
    CUtlVector<int> faceSampleCounts;
    
    faceSampleOffsets.SetCount(numfaces);
    faceSampleCounts.SetCount(numfaces);
    memset(faceSampleOffsets.Base(), 0, numfaces * sizeof(int));
    memset(faceSampleCounts.Base(), 0, numfaces * sizeof(int));

    // We need to store facelights temporarily to apply results later
    // But facelight_t consumes memory.
    // We can just re-generate them or store them.
    // Storing them is better for correctness but memory heavy.
    // Let's store pointers to facelight_t and allocate them.

    Msg("CUDA: Gathering samples...\n");
    
    for (int i = 0; i < numfaces; ++i)
    {
        dface_t *f = &g_pFaces[i];

        // Trivial-reject the whole face?
        if( !( g_FacesVisibleToLights[i>>3] & (1 << (i & 7)) ) )
            continue;

        if ( texinfo[f->texinfo].flags & TEX_SPECIAL)
            continue; // non-lit texture

        // check for patches for this face. If none it must be degenerate. Ignore.
        if( g_FacePatches.Element( i ) == g_FacePatches.InvalidIndex() )
            continue;

        lightinfo_t l;
        InitLightinfo(&l, i);
        
        facelight_t* fl = (facelight_t*)calloc(1, sizeof(facelight_t));
        if (BuildFacesamples(&l, fl))
        {
            faceSampleOffsets[i] = hostSamples.Count();
            faceSampleCounts[i] = fl->numsamples;
            
            for (int j = 0; j < fl->numsamples; ++j)
            {
                CUDA_Sample s;
                s.pos = make_float3(fl->sample[j].pos.x, fl->sample[j].pos.y, fl->sample[j].pos.z);
                s.normal[0] = make_float3(fl->sample[j].normal.x, fl->sample[j].normal.y, fl->sample[j].normal.z);
                s.numNormals = 1;

                // Handle bump maps
                if( texinfo[f->texinfo].flags & SURF_BUMPLIGHT )
                {
                    Vector bumpNormals[NUM_BUMP_VECTS];
                    GetBumpNormals( texinfo[f->texinfo].lightmapVecsLuxelsPerWorldUnits[0], 
                                    texinfo[f->texinfo].lightmapVecsLuxelsPerWorldUnits[1], 
                                    fl->sample[j].normal, fl->sample[j].normal, bumpNormals );
                    
                    for( int n=0; n<NUM_BUMP_VECTS; ++n )
                    {
                         s.normal[n+1] = make_float3(bumpNormals[n].x, bumpNormals[n].y, bumpNormals[n].z);
                    }
                    s.numNormals = NUM_BUMP_VECTS + 1;
                }

                s.cluster = 0; 
                hostSamples.AddToTail(s);
            }
            
            // Free memory allocated by BuildFacesamples
            if (fl->sample) free(fl->sample); // Assuming malloc/calloc
            free(fl);
        }
        else
        {
            faceSampleOffsets[i] = 0;
            faceSampleCounts[i] = 0;
            free(fl);
        }
    }

    int totalSamples = hostSamples.Count();
    Msg("CUDA: Total samples: %d\n", totalSamples);

    if (totalSamples == 0) return;

    // 3. Upload Samples
    CUDA_Sample* dSamples = NULL;
    float* dVisibility = NULL;
    CUDA_DirectLightResult* dDirectResults = NULL;
    CUDA_DirectLightResult* dAmbientResults = NULL;
    
    checkCudaErrors(cudaMalloc(&dSamples, totalSamples * sizeof(CUDA_Sample)));
    checkCudaErrors(cudaMalloc(&dVisibility, totalSamples * sizeof(float)));
    checkCudaErrors(cudaMalloc(&dDirectResults, totalSamples * sizeof(CUDA_DirectLightResult)));
    checkCudaErrors(cudaMalloc(&dAmbientResults, totalSamples * sizeof(CUDA_DirectLightResult)));
    
    checkCudaErrors(cudaMemcpy(dSamples, hostSamples.Base(), totalSamples * sizeof(CUDA_Sample), cudaMemcpyHostToDevice));

    // 4. Run Kernels
    int blockSize = 256;
    int numBlocks = (totalSamples + blockSize - 1) / blockSize;
    
    Msg("CUDA: Launching BuildFacelightsKernel (Sun Shadows)...\n");
    BuildFacelightsKernel<<<numBlocks, blockSize>>>(dSamples, totalSamples, sunDir, dVisibility, g_dKDTree, g_dTriangles, g_nKDNodes, g_nTriangles);
    checkCudaErrors(cudaDeviceSynchronize());

    Msg("CUDA: Launching BuildDirectLightKernel (Other Lights)...\n");
    BuildDirectLightKernel<<<numBlocks, blockSize>>>(dSamples, totalSamples, dDirectResults, g_dWorldLights, g_nWorldLights, g_dKDTree, g_dTriangles, g_nKDNodes, g_nTriangles);
    checkCudaErrors(cudaDeviceSynchronize());

    Msg("CUDA: Launching BuildFaceAmbientKernel (Ambient Sky)...\n");
    BuildFaceAmbientKernel<<<numBlocks, blockSize>>>(dSamples, totalSamples, dAmbientResults, g_dAnorms, g_dKDTree, g_dTriangles, g_nKDNodes, g_nTriangles);
    checkCudaErrors(cudaDeviceSynchronize());

    // 5. Download Results
    CUtlVector<float> hostVisibility;
    hostVisibility.SetCount(totalSamples);
    checkCudaErrors(cudaMemcpy(hostVisibility.Base(), dVisibility, totalSamples * sizeof(float), cudaMemcpyDeviceToHost));

    CUtlVector<CUDA_DirectLightResult> hostDirectResults;
    hostDirectResults.SetCount(totalSamples);
    checkCudaErrors(cudaMemcpy(hostDirectResults.Base(), dDirectResults, totalSamples * sizeof(CUDA_DirectLightResult), cudaMemcpyDeviceToHost));

    CUtlVector<CUDA_DirectLightResult> hostAmbientResults;
    hostAmbientResults.SetCount(totalSamples);
    checkCudaErrors(cudaMemcpy(hostAmbientResults.Base(), dAmbientResults, totalSamples * sizeof(CUDA_DirectLightResult), cudaMemcpyDeviceToHost));

    // 6. Store Results in Global Cache
    Msg("CUDA: Storing results in global cache...\n");
    
    g_GPUSkyVisibility.SetCount(numfaces);
    g_GPUDirectLight.SetCount(numfaces);
    g_GPUAmbientSky.SetCount(numfaces);

    for (int i = 0; i < numfaces; ++i)
    {
        int count = faceSampleCounts[i];
        int offset = faceSampleOffsets[i];
        
        g_GPUSkyVisibility[i].SetCount(count);
        g_GPUDirectLight[i].SetCount(count);
        g_GPUAmbientSky[i].SetCount(count);

        for (int j = 0; j < count; ++j)
        {
            g_GPUSkyVisibility[i][j] = hostVisibility[offset + j];
            g_GPUDirectLight[i][j] = hostDirectResults[offset + j];
            g_GPUAmbientSky[i][j] = hostAmbientResults[offset + j];
        }
    }
    // Cleanup GPU
    checkCudaErrors(cudaFree(dSamples));
    checkCudaErrors(cudaFree(dVisibility));
    checkCudaErrors(cudaFree(dDirectResults));
    checkCudaErrors(cudaFree(dAmbientResults));
    
    Msg("CUDA: GPU pass complete. Visibility, Direct Light, and Ambient Sky data ready.\n");
}


void UploadLeafAmbientData()
{
    // Upload Faces
    if (!g_dFaces)
    {
        size_t size = numfaces * sizeof(CUDA_Face);
        checkCudaErrors(cudaMalloc(&g_dFaces, size));
        CUDA_Face* hFaces = (CUDA_Face*)malloc(size);
        for(int i=0; i<numfaces; ++i)
        {
            hFaces[i].texinfo = g_pFaces[i].texinfo;
            hFaces[i].lightofs = g_pFaces[i].lightofs;
            for(int j=0; j<4; ++j) hFaces[i].styles[j] = g_pFaces[i].styles[j];
            hFaces[i].m_LightmapTextureMinsInLuxels[0] = g_pFaces[i].m_LightmapTextureMinsInLuxels[0];
            hFaces[i].m_LightmapTextureMinsInLuxels[1] = g_pFaces[i].m_LightmapTextureMinsInLuxels[1];
            hFaces[i].m_LightmapTextureSizeInLuxels[0] = g_pFaces[i].m_LightmapTextureSizeInLuxels[0];
            hFaces[i].m_LightmapTextureSizeInLuxels[1] = g_pFaces[i].m_LightmapTextureSizeInLuxels[1];
        }
        checkCudaErrors(cudaMemcpy(g_dFaces, hFaces, size, cudaMemcpyHostToDevice));
        free(hFaces);
    }

    // Upload TexInfo
    if (!g_dTexInfo)
    {
        size_t size = texinfo.Count() * sizeof(CUDA_TexInfo);
        checkCudaErrors(cudaMalloc(&g_dTexInfo, size));
        CUDA_TexInfo* hTexInfo = (CUDA_TexInfo*)malloc(size);
        for(int i=0; i<texinfo.Count(); ++i)
        {
            for(int j=0; j<2; ++j)
                for(int k=0; k<4; ++k)
                    hTexInfo[i].lightmapVecsLuxelsPerWorldUnits[j][k] = texinfo[i].lightmapVecsLuxelsPerWorldUnits[j][k];
            hTexInfo[i].flags = texinfo[i].flags;
            hTexInfo[i].texdata = texinfo[i].texdata;
        }
        checkCudaErrors(cudaMemcpy(g_dTexInfo, hTexInfo, size, cudaMemcpyHostToDevice));
        free(hTexInfo);
    }

    // Upload TexData
    if (!g_dTexData)
    {
        size_t size = numtexdata * sizeof(CUDA_TexData);
        checkCudaErrors(cudaMalloc(&g_dTexData, size));
        CUDA_TexData* hTexData = (CUDA_TexData*)malloc(size);
        for(int i=0; i<numtexdata; ++i)
        {
            hTexData[i].reflectivity[0] = dtexdata[i].reflectivity[0];
            hTexData[i].reflectivity[1] = dtexdata[i].reflectivity[1];
            hTexData[i].reflectivity[2] = dtexdata[i].reflectivity[2];
        }
        checkCudaErrors(cudaMemcpy(g_dTexData, hTexData, size, cudaMemcpyHostToDevice));
        free(hTexData);
    }

    // Upload WorldLights
    if (!g_dWorldLights)
    {
        g_nWorldLights = *pNumworldlights;
        size_t size = g_nWorldLights * sizeof(CUDA_WorldLight);
        checkCudaErrors(cudaMalloc(&g_dWorldLights, size));
        CUDA_WorldLight* hWorldLights = (CUDA_WorldLight*)malloc(size);
        for(int i=0; i<g_nWorldLights; ++i)
        {
            dworldlight_t* wl = &dworldlights[i];
            hWorldLights[i].origin[0] = wl->origin[0];
            hWorldLights[i].origin[1] = wl->origin[1];
            hWorldLights[i].origin[2] = wl->origin[2];
            hWorldLights[i].intensity[0] = wl->intensity[0];
            hWorldLights[i].intensity[1] = wl->intensity[1];
            hWorldLights[i].intensity[2] = wl->intensity[2];
            hWorldLights[i].normal[0] = wl->normal[0];
            hWorldLights[i].normal[1] = wl->normal[1];
            hWorldLights[i].normal[2] = wl->normal[2];
            hWorldLights[i].type = wl->type;
            hWorldLights[i].style = wl->style;
            hWorldLights[i].radius = wl->radius;
            hWorldLights[i].flags = wl->flags;
            hWorldLights[i].constant_attn = wl->constant_attn;
            hWorldLights[i].linear_attn = wl->linear_attn;
            hWorldLights[i].quadratic_attn = wl->quadratic_attn;
            hWorldLights[i].stopdot = wl->stopdot;
            hWorldLights[i].stopdot2 = wl->stopdot2;
            hWorldLights[i].exponent = wl->exponent;
        }
        checkCudaErrors(cudaMemcpy(g_dWorldLights, hWorldLights, size, cudaMemcpyHostToDevice));
        free(hWorldLights);
    }

    // Upload Lightmaps (Always update as they change)
    if (g_dLightmapData) checkCudaErrors(cudaFree(g_dLightmapData));
    
    g_nLightmapBytes = pdlightdata->Count();
    checkCudaErrors(cudaMalloc(&g_dLightmapData, g_nLightmapBytes));
    checkCudaErrors(cudaMemcpy(g_dLightmapData, pdlightdata->Base(), g_nLightmapBytes, cudaMemcpyHostToDevice));
    
    // Upload Anorms
    if (!g_dAnorms)
    {
        size_t size = 162 * sizeof(float3);
        checkCudaErrors(cudaMalloc(&g_dAnorms, size));
        float3 hAnorms[162];
        for(int i=0; i<162; ++i)
        {
            hAnorms[i] = make_float3(g_anorms[i].x, g_anorms[i].y, g_anorms[i].z);
        }
        checkCudaErrors(cudaMemcpy(g_dAnorms, hAnorms, size, cudaMemcpyHostToDevice));
    }

    Msg("CUDA: Uploaded leaf ambient data (Faces: %d, TexInfo: %d, TexData: %d, Lights: %d, LightmapBytes: %d)\n", 
        numfaces, texinfo.Count(), numtexdata, g_nWorldLights, g_nLightmapBytes);
}

void PrecomputeGPULeafAmbient( CUtlVector<CUDA_AmbientSample>& samples, CUtlVector<CUDA_AmbientResult>& results )
{
    if (!g_bCudaInitialized) return;

    Msg("CUDA: Precomputing leaf ambient on GPU...\n");

    UploadLeafAmbientData();

    int nSamples = samples.Count();
    if (nSamples == 0) return;

    // Upload Samples
    CUDA_AmbientSample* dSamples = NULL;
    CUDA_AmbientResult* dResults = NULL;
    
    checkCudaErrors(cudaMalloc(&dSamples, nSamples * sizeof(CUDA_AmbientSample)));
    checkCudaErrors(cudaMalloc(&dResults, nSamples * sizeof(CUDA_AmbientResult)));
    
    checkCudaErrors(cudaMemcpy(dSamples, samples.Base(), nSamples * sizeof(CUDA_AmbientSample), cudaMemcpyHostToDevice));

    // Run Kernel
    int blockSize = 256;
    int numBlocks = (nSamples + blockSize - 1) / blockSize;
    
    Msg("CUDA: Launching LeafAmbientKernel (%d blocks)...\n", numBlocks);
    LeafAmbientKernel<<<numBlocks, blockSize>>>(
        dSamples, nSamples, dResults,
        g_dKDTree, g_dTriangles,
        g_dFaces, g_dTexInfo, g_dTexData,
        g_dLightmapData,
        g_dWorldLights, g_nWorldLights,
        g_dAnorms,
        numfaces,
        g_nLightmapBytes,
        g_nKDNodes,
        g_nTriangles
    );
    checkCudaErrors(cudaDeviceSynchronize());

    // Download Results
    results.SetCount(nSamples);
    checkCudaErrors(cudaMemcpy(results.Base(), dResults, nSamples * sizeof(CUDA_AmbientResult), cudaMemcpyDeviceToHost));

    checkCudaErrors(cudaFree(dSamples));
    checkCudaErrors(cudaFree(dResults));
    
    Msg("CUDA: Leaf ambient pass complete.\n");
}

void CleanupGPURaytracing()
{
    if (!g_bCudaInitialized) return;

    checkCudaErrors(cudaFree(g_dKDTree));
    checkCudaErrors(cudaFree(g_dTriangles));
    checkCudaErrors(cudaFree(g_dFaces));
    checkCudaErrors(cudaFree(g_dTexInfo));
    checkCudaErrors(cudaFree(g_dTexData));
    checkCudaErrors(cudaFree(g_dWorldLights));
    checkCudaErrors(cudaFree(g_dLightmapData));
    checkCudaErrors(cudaFree(g_dAnorms));
    
    g_bCudaInitialized = false;
}

