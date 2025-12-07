//=============================================================================
// VRAD CUDA Kernels - Optimized with KD-tree
// GPU kernels for ray tracing and lighting computation
//=============================================================================

#include <stdio.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

//-----------------------------------------------------------------------------
// GPU Data Structures - Matching CPU structures for direct upload
//-----------------------------------------------------------------------------

// KD-tree node (8 bytes, matches CacheOptimizedKDNode)
struct KDNodeGPU {
    int Children;           // Lower 2 bits = node type, upper bits = child/triangle index
    float SplittingPlaneValue;
};

#define KDNODE_STATE_XSPLIT 0
#define KDNODE_STATE_YSPLIT 1
#define KDNODE_STATE_ZSPLIT 2
#define KDNODE_STATE_LEAF 3

__device__ inline int NodeType(const KDNodeGPU& node) { return node.Children & 3; }
__device__ inline int LeftChild(const KDNodeGPU& node) { return node.Children >> 2; }
__device__ inline int RightChild(const KDNodeGPU& node) { return (node.Children >> 2) + 1; }
__device__ inline int TriangleIndexStart(const KDNodeGPU& node) { return node.Children >> 2; }
__device__ inline int NumberOfTrianglesInLeaf(const KDNodeGPU& node) { return *((int*)&node.SplittingPlaneValue); }

// Triangle in intersection format (matches CacheOptimizedTriangle, 48 bytes)
// CPU struct: Nx,Ny,Nz,D (16) + TriangleID (4) + EdgeEq[6] (24) + CoordSelect (2) + Flags (2) = 48 bytes
struct TriIntersectGPU {
    float Nx, Ny, Nz;       // 12 bytes - Plane normal
    float D;                // 4 bytes  - Plane distance (16 total)
    int TriangleID;         // 4 bytes  - Triangle ID (20 total)
    float EdgeEq[6];        // 24 bytes - Projected edge equations (44 total)
    unsigned char CoordSelect0, CoordSelect1;  // 2 bytes (46 total)
    unsigned char Flags;    // 1 byte (47 total)
    unsigned char unused;   // 1 byte (48 total)
    // No padding - exactly 48 bytes to match CPU
};

// Light structure for GPU
struct CUDALightGPU {
    float3 origin;
    float3 intensity;
    int type;
    float falloffStart;
    float falloffEnd;
    float stopdot;
    float stopdot2;
    float3 normal;
    int facenum;
};

// Sample structure for GPU
struct CUDASampleGPU {
    float3 position;
    float3 normal;
    int faceIndex;
    int sampleIndex;
};

// Lighting result
struct CUDALightResultGPU {
    float3 color;
};

// ColorRGBExp32 format (matches Source Engine)
struct ColorRGBExp32GPU {
    unsigned char r, g, b;
    signed char exponent;
};

// Face info for lightmap lookup
struct GPUFaceInfoAmbient {
    int lightofs;       // offset into lightdata
    int smax, tmax;     // lightmap dimensions
    int triangleID;     // maps from KD-tree triangle to face
};

//-----------------------------------------------------------------------------
// Device memory pointers
//-----------------------------------------------------------------------------

static KDNodeGPU* g_d_kdTree = nullptr;
static TriIntersectGPU* g_d_triangles = nullptr;
static int* g_d_triangleIndexList = nullptr;
static CUDALightGPU* g_d_lights = nullptr;
static float3 g_minBound, g_maxBound;

static int g_numKDNodes = 0;
static int g_numTriangles = 0;
static int g_numTriangleIndices = 0;
static int g_numLights = 0;

// Device pointers for ambient data
static ColorRGBExp32GPU* g_d_lightdata = nullptr;
static GPUFaceInfoAmbient* g_d_faceInfo = nullptr;
static int* g_d_triangleToFaceMap = nullptr;
static int g_numFaces = 0;
static int g_lightdataSize = 0;
static int g_numTrianglesForFaceMap = 0;

//-----------------------------------------------------------------------------
// KD-tree Ray Trace Kernel - Stack-based traversal
//-----------------------------------------------------------------------------

#define MAX_STACK_DEPTH 64

__device__ bool TraceRay_KDTree(
    const float3& origin, const float3& dir, float tMin, float tMax,
    const KDNodeGPU* kdTree, int numNodes,
    const TriIntersectGPU* triangles,
    const int* triangleIndexList,
    const float3& minBound, const float3& maxBound)
{
    // Compute 1/dir for fast intersection
    float invDirX = (fabsf(dir.x) > 1e-10f) ? (1.0f / dir.x) : 1e10f;
    float invDirY = (fabsf(dir.y) > 1e-10f) ? (1.0f / dir.y) : 1e10f;
    float invDirZ = (fabsf(dir.z) > 1e-10f) ? (1.0f / dir.z) : 1e10f;
    
    // Clip ray against bounding box
    float t1 = (minBound.x - origin.x) * invDirX;
    float t2 = (maxBound.x - origin.x) * invDirX;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    t1 = (minBound.y - origin.y) * invDirY;
    t2 = (maxBound.y - origin.y) * invDirY;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    t1 = (minBound.z - origin.z) * invDirZ;
    t2 = (maxBound.z - origin.z) * invDirZ;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    if (tMin > tMax)
        return false;  // Missed bounding box
    
    // Direction signs for traversal order
    int frontIdx[3], backIdx[3];
    frontIdx[0] = (dir.x >= 0) ? 0 : 1;
    backIdx[0] = 1 - frontIdx[0];
    frontIdx[1] = (dir.y >= 0) ? 0 : 1;
    backIdx[1] = 1 - frontIdx[1];
    frontIdx[2] = (dir.z >= 0) ? 0 : 1;
    backIdx[2] = 1 - frontIdx[2];
    
    // Stack for traversal
    struct StackEntry {
        int nodeIdx;
        float tMin, tMax;
    };
    StackEntry stack[MAX_STACK_DEPTH];
    int stackPtr = 0;
    
    int curNodeIdx = 0;
    float curTMin = tMin;
    float curTMax = tMax;
    
    while (true)
    {
        // Traverse until leaf
        while (true)
        {
            const KDNodeGPU& curNode = kdTree[curNodeIdx];
            int nodeType = NodeType(curNode);
            
            if (nodeType == KDNODE_STATE_LEAF)
                break;  // Reached a leaf
            
            int splitPlane = nodeType;
            float splitValue = curNode.SplittingPlaneValue;
            
            float originCoord = (splitPlane == 0) ? origin.x : ((splitPlane == 1) ? origin.y : origin.z);
            float invDirCoord = (splitPlane == 0) ? invDirX : ((splitPlane == 1) ? invDirY : invDirZ);
            
            float distToPlane = (splitValue - originCoord) * invDirCoord;
            
            int leftChildIdx = LeftChild(curNode);
            
            if (distToPlane <= curTMin)
            {
                // Only traverse back child
                curNodeIdx = leftChildIdx + backIdx[splitPlane];
            }
            else if (distToPlane >= curTMax)
            {
                // Only traverse front child
                curNodeIdx = leftChildIdx + frontIdx[splitPlane];
            }
            else
            {
                // Push back child, traverse front
                if (stackPtr < MAX_STACK_DEPTH)
                {
                    stack[stackPtr].nodeIdx = leftChildIdx + backIdx[splitPlane];
                    stack[stackPtr].tMin = distToPlane;
                    stack[stackPtr].tMax = curTMax;
                    stackPtr++;
                }
                curNodeIdx = leftChildIdx + frontIdx[splitPlane];
                curTMax = distToPlane;
            }
        }
        
        // Process leaf node - test triangles
        const KDNodeGPU& leafNode = kdTree[curNodeIdx];
        int numTris = NumberOfTrianglesInLeaf(leafNode);
        int triStart = TriangleIndexStart(leafNode);
        
        for (int i = 0; i < numTris; i++)
        {
            int triIdx = triangleIndexList[triStart + i];
            const TriIntersectGPU& tri = triangles[triIdx];
            
            // Plane intersection
            float DDotN = dir.x * tri.Nx + dir.y * tri.Ny + dir.z * tri.Nz;
            if (fabsf(DDotN) < 1e-10f)
                continue;
            
            float ODotN = origin.x * tri.Nx + origin.y * tri.Ny + origin.z * tri.Nz;
            float t = (tri.D - ODotN) / DDotN;
            
            if (t < 0.01f || t >= curTMax)
                continue;
            
            // Compute hit point in 2D projection
            int c0 = tri.CoordSelect0;
            int c1 = tri.CoordSelect1;
            float hitC0 = ((c0 == 0) ? origin.x : ((c0 == 1) ? origin.y : origin.z)) + 
                          t * ((c0 == 0) ? dir.x : ((c0 == 1) ? dir.y : dir.z));
            float hitC1 = ((c1 == 0) ? origin.x : ((c1 == 1) ? origin.y : origin.z)) + 
                          t * ((c1 == 0) ? dir.x : ((c1 == 1) ? dir.y : dir.z));
            
            // Check edge equations
            float B0 = tri.EdgeEq[0] * hitC0 + tri.EdgeEq[1] * hitC1 + tri.EdgeEq[2];
            if (B0 < 0) continue;
            
            float B1 = tri.EdgeEq[3] * hitC0 + tri.EdgeEq[4] * hitC1 + tri.EdgeEq[5];
            if (B1 < 0) continue;
            
            if (B0 + B1 > 1.0f) continue;
            
            // Hit!
            return true;  // For shadow rays, any hit = occluded
        }
        
        // Pop stack
        if (stackPtr == 0)
            break;
        stackPtr--;
        curNodeIdx = stack[stackPtr].nodeIdx;
        curTMin = stack[stackPtr].tMin;
        curTMax = stack[stackPtr].tMax;
    }
    
    return false;  // No hit
}

//-----------------------------------------------------------------------------
// Main Lighting Kernel with KD-tree
//-----------------------------------------------------------------------------

__global__ void ComputeLightingKernel_KDTree(
    CUDASampleGPU* samples,
    CUDALightResultGPU* results,
    int numSamples,
    KDNodeGPU* kdTree, int numKDNodes,
    TriIntersectGPU* triangles,
    int* triangleIndexList,
    CUDALightGPU* lights, int numLights,
    float3 minBound, float3 maxBound)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples)
        return;
    
    CUDASampleGPU sample = samples[idx];
    float3 color = make_float3(0.0f, 0.0f, 0.0f);
    
    // Offset origin slightly along normal to avoid self-intersection
    float3 shadowOrigin = make_float3(
        sample.position.x + sample.normal.x * 0.1f,
        sample.position.y + sample.normal.y * 0.1f,
        sample.position.z + sample.normal.z * 0.1f
    );
    
    for (int l = 0; l < numLights; l++)
    {
        CUDALightGPU light = lights[l];
        
        // Direction from sample to light
        float dx = light.origin.x - sample.position.x;
        float dy = light.origin.y - sample.position.y;
        float dz = light.origin.z - sample.position.z;
        float dist = sqrtf(dx*dx + dy*dy + dz*dz);
        
        if (dist < 0.01f)
            continue;
        
        float invDist = 1.0f / dist;
        float3 dir = make_float3(dx * invDist, dy * invDist, dz * invDist);
        
        // N dot L
        float dot = sample.normal.x * dir.x + sample.normal.y * dir.y + sample.normal.z * dir.z;
        if (dot <= 0.0f)
            continue;
        
        // Shadow ray using KD-tree
        bool occluded = TraceRay_KDTree(
            shadowOrigin, dir, 0.0f, dist - 0.2f,
            kdTree, numKDNodes, triangles, triangleIndexList,
            minBound, maxBound
        );
        
        if (occluded)
            continue;
        
        // Distance attenuation
        float falloff = 1.0f;
        if (light.falloffEnd > light.falloffStart && dist > light.falloffStart)
        {
            if (dist >= light.falloffEnd)
                continue;
            float t = (dist - light.falloffStart) / (light.falloffEnd - light.falloffStart);
            falloff = 1.0f - t;
        }
        
        // Accumulate
        float scale = dot * falloff;
        color.x += light.intensity.x * scale;
        color.y += light.intensity.y * scale;
        color.z += light.intensity.z * scale;
    }
    
    results[idx].color = color;
}

//-----------------------------------------------------------------------------
// Host-side wrapper functions
//-----------------------------------------------------------------------------

extern "C" {

bool CUDA_GPU_Init()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0)
        return false;
    
    cudaSetDevice(0);
    return true;
}

void CUDA_GPU_Shutdown()
{
    if (g_d_kdTree) { cudaFree(g_d_kdTree); g_d_kdTree = nullptr; }
    if (g_d_triangles) { cudaFree(g_d_triangles); g_d_triangles = nullptr; }
    if (g_d_triangleIndexList) { cudaFree(g_d_triangleIndexList); g_d_triangleIndexList = nullptr; }
    if (g_d_lights) { cudaFree(g_d_lights); g_d_lights = nullptr; }
    if (g_d_lightdata) { cudaFree(g_d_lightdata); g_d_lightdata = nullptr; }
    if (g_d_faceInfo) { cudaFree(g_d_faceInfo); g_d_faceInfo = nullptr; }
    if (g_d_triangleToFaceMap) { cudaFree(g_d_triangleToFaceMap); g_d_triangleToFaceMap = nullptr; }
    g_numKDNodes = g_numTriangles = g_numTriangleIndices = g_numLights = 0;
    g_numFaces = g_lightdataSize = g_numTrianglesForFaceMap = 0;
}

bool CUDA_GPU_UploadKDTree(
    const void* kdTree, int numNodes,
    const void* triangles, int numTriangles,
    const void* triangleIndexList, int numIndices,
    const float* minBound, const float* maxBound)
{
    // Cleanup previous data
    if (g_d_kdTree) cudaFree(g_d_kdTree);
    if (g_d_triangles) cudaFree(g_d_triangles);
    if (g_d_triangleIndexList) cudaFree(g_d_triangleIndexList);
    
    // Upload KD-tree nodes
    size_t kdSize = numNodes * sizeof(KDNodeGPU);
    if (cudaMalloc(&g_d_kdTree, kdSize) != cudaSuccess) {
        printf("CUDA: Failed to allocate memory for KD-tree nodes\n");
        return false;
    }
    if (cudaMemcpy(g_d_kdTree, kdTree, kdSize, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy KD-tree nodes to GPU\n");
        return false;
    }
    
    // Upload triangles
    size_t triSize = numTriangles * sizeof(TriIntersectGPU);
    printf("CUDA: GPU TriIntersectGPU size = %zu bytes, total = %zu bytes\n", sizeof(TriIntersectGPU), triSize);
    
    cudaError_t allocErr = cudaMalloc(&g_d_triangles, triSize);
    if (allocErr != cudaSuccess) {
        printf("CUDA: Failed to allocate memory for triangles: %s\n", cudaGetErrorString(allocErr));
        return false;
    }
    printf("CUDA: Triangle memory allocated at %p\n", g_d_triangles);
    
    cudaError_t copyErr = cudaMemcpy(g_d_triangles, triangles, triSize, cudaMemcpyHostToDevice);
    if (copyErr != cudaSuccess) {
        printf("CUDA: Failed to copy triangles to GPU: %s (error code %d)\n", cudaGetErrorString(copyErr), (int)copyErr);
        printf("CUDA: Source ptr = %p, size = %zu\n", triangles, triSize);
        return false;
    }
    
    // Upload triangle index list
    size_t idxSize = numIndices * sizeof(int);
    if (cudaMalloc(&g_d_triangleIndexList, idxSize) != cudaSuccess) {
        printf("CUDA: Failed to allocate memory for triangle index list\n");
        return false;
    }
    if (cudaMemcpy(g_d_triangleIndexList, triangleIndexList, idxSize, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy triangle index list to GPU\n");
        return false;
    }
    
    g_numKDNodes = numNodes;
    g_numTriangles = numTriangles;
    g_numTriangleIndices = numIndices;
    
    g_minBound = make_float3(minBound[0], minBound[1], minBound[2]);
    g_maxBound = make_float3(maxBound[0], maxBound[1], maxBound[2]);
    
    return true;
}

bool CUDA_GPU_UploadTriangles(const void* triangles, int numTriangles)
{
    // This function is called for brute-force mode, but we use KD-tree now
    // Keep for compatibility, but actual upload happens in CUDA_GPU_UploadKDTree
    return true;
}

bool CUDA_GPU_UploadLights(const void* lights, int numLights)
{
    if (g_d_lights) cudaFree(g_d_lights);
    
    size_t size = numLights * sizeof(CUDALightGPU);
    if (cudaMalloc(&g_d_lights, size) != cudaSuccess) {
        printf("CUDA: Failed to allocate memory for lights\n");
        return false;
    }
    if (cudaMemcpy(g_d_lights, lights, size, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy lights to GPU\n");
        return false;
    }
    
    g_numLights = numLights;
    return true;
}

void CUDA_GPU_ComputeLighting(const void* samples, void* results, int numSamples)
{
    if (g_numKDNodes == 0 || g_numLights == 0 || numSamples == 0)
        return;
    
    // Allocate device memory for samples and results
    CUDASampleGPU* d_samples = nullptr;
    CUDALightResultGPU* d_results = nullptr;
    
    size_t sampleSize = numSamples * sizeof(CUDASampleGPU);
    size_t resultSize = numSamples * sizeof(CUDALightResultGPU);
    
    cudaMalloc(&d_samples, sampleSize);
    cudaMalloc(&d_results, resultSize);
    cudaMemcpy(d_samples, samples, sampleSize, cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threadsPerBlock = 256;
    int numBlocks = (numSamples + threadsPerBlock - 1) / threadsPerBlock;
    
    ComputeLightingKernel_KDTree<<<numBlocks, threadsPerBlock>>>(
        d_samples, d_results, numSamples,
        g_d_kdTree, g_numKDNodes,
        g_d_triangles,
        g_d_triangleIndexList,
        g_d_lights, g_numLights,
        g_minBound, g_maxBound
    );
    
    cudaDeviceSynchronize();
    cudaMemcpy(results, d_results, resultSize, cudaMemcpyDeviceToHost);
    
    cudaFree(d_samples);
    cudaFree(d_results);
}

//=============================================================================
// AMBIENT RAY TRACING WITH LIGHTMAP SAMPLING
//=============================================================================

// Ambient ray input
struct AmbientRayGPU {
    float3 origin;
    float3 direction;
    int sampleIdx;      // which ambient sample this belongs to
    int rayIdx;         // which ray direction (0-161)
};

// Ambient ray result  
struct AmbientRayResultGPU {
    float3 color;       // sampled lightmap color (linear)
    float hitDist;      // hit distance (-1 if no hit)
};

// Convert ColorRGBExp32 to linear float3
__device__ inline float3 ColorRGBExp32ToLinear(const ColorRGBExp32GPU& color)
{
    float scale = powf(2.0f, (float)color.exponent);
    return make_float3(
        (float)color.r * scale / 255.0f,
        (float)color.g * scale / 255.0f,
        (float)color.b * scale / 255.0f
    );
}

// Extended ray trace that returns face ID and hit distance
__device__ int TraceRay_KDTree_FaceID(
    const float3& origin, const float3& dir, float tMin, float tMax,
    const KDNodeGPU* kdTree, int numNodes,
    const TriIntersectGPU* triangles,
    const int* triangleIndexList,
    const float3& minBound, const float3& maxBound,
    float* outHitDist)
{
    *outHitDist = -1.0f;
    
    float invDirX = (fabsf(dir.x) > 1e-10f) ? (1.0f / dir.x) : 1e10f;
    float invDirY = (fabsf(dir.y) > 1e-10f) ? (1.0f / dir.y) : 1e10f;
    float invDirZ = (fabsf(dir.z) > 1e-10f) ? (1.0f / dir.z) : 1e10f;
    
    float t1 = (minBound.x - origin.x) * invDirX;
    float t2 = (maxBound.x - origin.x) * invDirX;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    t1 = (minBound.y - origin.y) * invDirY;
    t2 = (maxBound.y - origin.y) * invDirY;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    t1 = (minBound.z - origin.z) * invDirZ;
    t2 = (maxBound.z - origin.z) * invDirZ;
    tMin = fmaxf(tMin, fminf(t1, t2));
    tMax = fminf(tMax, fmaxf(t1, t2));
    
    if (tMin > tMax)
        return -1;
    
    int frontIdx[3], backIdx[3];
    frontIdx[0] = (dir.x >= 0) ? 0 : 1; backIdx[0] = 1 - frontIdx[0];
    frontIdx[1] = (dir.y >= 0) ? 0 : 1; backIdx[1] = 1 - frontIdx[1];
    frontIdx[2] = (dir.z >= 0) ? 0 : 1; backIdx[2] = 1 - frontIdx[2];
    
    struct StackEntry { int nodeIdx; float tMin, tMax; };
    StackEntry stack[MAX_STACK_DEPTH];
    int stackPtr = 0;
    
    int curNodeIdx = 0;
    float curTMin = tMin;
    float curTMax = tMax;
    
    int bestTriIdx = -1;
    float bestT = tMax;
    
    while (true)
    {
        while (true)
        {
            const KDNodeGPU& curNode = kdTree[curNodeIdx];
            int nodeType = NodeType(curNode);
            
            if (nodeType == KDNODE_STATE_LEAF)
                break;
            
            int splitPlane = nodeType;
            float splitValue = curNode.SplittingPlaneValue;
            float originCoord = (splitPlane == 0) ? origin.x : ((splitPlane == 1) ? origin.y : origin.z);
            float invDirCoord = (splitPlane == 0) ? invDirX : ((splitPlane == 1) ? invDirY : invDirZ);
            float distToPlane = (splitValue - originCoord) * invDirCoord;
            
            int leftChildIdx = LeftChild(curNode);
            
            if (distToPlane <= curTMin)
                curNodeIdx = leftChildIdx + backIdx[splitPlane];
            else if (distToPlane >= curTMax)
                curNodeIdx = leftChildIdx + frontIdx[splitPlane];
            else
            {
                if (stackPtr < MAX_STACK_DEPTH)
                {
                    stack[stackPtr].nodeIdx = leftChildIdx + backIdx[splitPlane];
                    stack[stackPtr].tMin = distToPlane;
                    stack[stackPtr].tMax = curTMax;
                    stackPtr++;
                }
                curNodeIdx = leftChildIdx + frontIdx[splitPlane];
                curTMax = distToPlane;
            }
        }
        
        const KDNodeGPU& leafNode = kdTree[curNodeIdx];
        int numTris = NumberOfTrianglesInLeaf(leafNode);
        int triStart = TriangleIndexStart(leafNode);
        
        for (int i = 0; i < numTris; i++)
        {
            int triIdx = triangleIndexList[triStart + i];
            const TriIntersectGPU& tri = triangles[triIdx];
            
            float DDotN = dir.x * tri.Nx + dir.y * tri.Ny + dir.z * tri.Nz;
            if (fabsf(DDotN) < 1e-10f)
                continue;
            
            float ODotN = origin.x * tri.Nx + origin.y * tri.Ny + origin.z * tri.Nz;
            float t = (tri.D - ODotN) / DDotN;
            
            if (t < 0.01f || t >= bestT)
                continue;
            
            int c0 = tri.CoordSelect0;
            int c1 = tri.CoordSelect1;
            float hitC0 = ((c0 == 0) ? origin.x : ((c0 == 1) ? origin.y : origin.z)) + 
                          t * ((c0 == 0) ? dir.x : ((c0 == 1) ? dir.y : dir.z));
            float hitC1 = ((c1 == 0) ? origin.x : ((c1 == 1) ? origin.y : origin.z)) + 
                          t * ((c1 == 0) ? dir.x : ((c1 == 1) ? dir.y : dir.z));
            
            float B0 = tri.EdgeEq[0] * hitC0 + tri.EdgeEq[1] * hitC1 + tri.EdgeEq[2];
            if (B0 < 0) continue;
            
            float B1 = tri.EdgeEq[3] * hitC0 + tri.EdgeEq[4] * hitC1 + tri.EdgeEq[5];
            if (B1 < 0) continue;
            
            if (B0 + B1 > 1.0f) continue;
            
            bestT = t;
            bestTriIdx = triIdx;  // Return triangle list index, not tri.TriangleID
        }
        
        if (stackPtr == 0)
            break;
        stackPtr--;
        curNodeIdx = stack[stackPtr].nodeIdx;
        curTMin = stack[stackPtr].tMin;
        curTMax = stack[stackPtr].tMax;
    }
    
    *outHitDist = bestT;
    return bestTriIdx;  // Returns triangle list index
}

// Ambient ray tracing kernel with lightmap sampling
__global__ void TraceAmbientRaysKernel(
    AmbientRayGPU* rays,
    AmbientRayResultGPU* results,
    int numRays,
    KDNodeGPU* kdTree, int numKDNodes,
    TriIntersectGPU* triangles,
    int* triangleIndexList, int numTriangles,
    float3 minBound, float3 maxBound,
    ColorRGBExp32GPU* lightdata,
    GPUFaceInfoAmbient* faceInfo, int numFaces,
    int* triangleToFaceMap)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numRays)
        return;
    
    AmbientRayGPU ray = rays[idx];
    AmbientRayResultGPU result;
    result.color = make_float3(0.0f, 0.0f, 0.0f);
    result.hitDist = -1.0f;
    
    float hitDist;
    int triIdx = TraceRay_KDTree_FaceID(
        ray.origin, ray.direction, 0.0f, 1e10f,
        kdTree, numKDNodes, triangles, triangleIndexList,
        minBound, maxBound, &hitDist
    );
    
    // Use triangle-to-face mapping to get face index
    if (triIdx >= 0 && triIdx < numTriangles && triangleToFaceMap != nullptr)
    {
        int faceIdx = triangleToFaceMap[triIdx];
        if (faceIdx >= 0 && faceIdx < numFaces)
        {
            result.hitDist = hitDist;
            
            // Sample lightmap from face
            GPUFaceInfoAmbient face = faceInfo[faceIdx];
            if (face.lightofs >= 0 && face.smax > 0 && face.tmax > 0)
            {
                // Sample center of lightmap for simplicity
                // TODO: Could compute actual UV from hit point
                int luxelIdx = (face.tmax / 2) * face.smax + (face.smax / 2);
                ColorRGBExp32GPU color = lightdata[face.lightofs + luxelIdx];
                result.color = ColorRGBExp32ToLinear(color);
            }
        }
    }
    
    results[idx] = result;
}

// Upload lightmap data to GPU
bool CUDA_GPU_UploadLightmapData(const void* lightdata, int lightdataSize,
                                  const void* faceInfo, int numFaces)
{
    if (g_d_lightdata) cudaFree(g_d_lightdata);
    if (g_d_faceInfo) cudaFree(g_d_faceInfo);
    
    // Upload lightdata
    if (cudaMalloc(&g_d_lightdata, lightdataSize) != cudaSuccess) {
        printf("CUDA: Failed to allocate lightdata\n");
        return false;
    }
    if (cudaMemcpy(g_d_lightdata, lightdata, lightdataSize, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy lightdata\n");
        return false;
    }
    
    // Upload face info
    size_t faceSize = numFaces * sizeof(GPUFaceInfoAmbient);
    if (cudaMalloc(&g_d_faceInfo, faceSize) != cudaSuccess) {
        printf("CUDA: Failed to allocate face info\n");
        return false;
    }
    if (cudaMemcpy(g_d_faceInfo, faceInfo, faceSize, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy face info\n");
        return false;
    }
    
    g_lightdataSize = lightdataSize;
    g_numFaces = numFaces;
    
    printf("CUDA: Uploaded lightmap data (%d bytes) and %d faces\n", lightdataSize, numFaces);
    return true;
}

// Upload triangle-to-face mapping
bool CUDA_GPU_UploadTriangleToFaceMap(const int* triangleToFaceMap, int numTriangles)
{
    if (g_d_triangleToFaceMap) cudaFree(g_d_triangleToFaceMap);
    
    size_t mapSize = numTriangles * sizeof(int);
    if (cudaMalloc(&g_d_triangleToFaceMap, mapSize) != cudaSuccess) {
        printf("CUDA: Failed to allocate triangle-to-face map\n");
        return false;
    }
    if (cudaMemcpy(g_d_triangleToFaceMap, triangleToFaceMap, mapSize, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("CUDA: Failed to copy triangle-to-face map\n");
        return false;
    }
    
    g_numTrianglesForFaceMap = numTriangles;
    printf("CUDA: Uploaded triangle-to-face map (%d triangles)\n", numTriangles);
    return true;
}

// Trace ambient rays on GPU
void CUDA_GPU_TraceAmbientRays(const void* rays, void* results, int numRays)
{
    if (g_numKDNodes == 0 || numRays == 0)
        return;
    
    AmbientRayGPU* d_rays = nullptr;
    AmbientRayResultGPU* d_results = nullptr;
    
    size_t raySize = numRays * sizeof(AmbientRayGPU);
    size_t resultSize = numRays * sizeof(AmbientRayResultGPU);
    
    cudaMalloc(&d_rays, raySize);
    cudaMalloc(&d_results, resultSize);
    cudaMemcpy(d_rays, rays, raySize, cudaMemcpyHostToDevice);
    
    int threadsPerBlock = 256;
    int numBlocks = (numRays + threadsPerBlock - 1) / threadsPerBlock;
    
    TraceAmbientRaysKernel<<<numBlocks, threadsPerBlock>>>(
        d_rays, d_results, numRays,
        g_d_kdTree, g_numKDNodes,
        g_d_triangles,
        g_d_triangleIndexList, g_numTrianglesForFaceMap,
        g_minBound, g_maxBound,
        g_d_lightdata, g_d_faceInfo, g_numFaces,
        g_d_triangleToFaceMap
    );
    
    cudaDeviceSynchronize();
    cudaMemcpy(results, d_results, resultSize, cudaMemcpyDeviceToHost);
    
    cudaFree(d_rays);
    cudaFree(d_results);
}

} // extern "C"

