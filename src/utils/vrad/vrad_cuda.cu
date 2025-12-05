//=============================================================================
// VRAD CUDA Kernels - Optimized with KD-tree
// GPU kernels for ray tracing and lighting computation
//=============================================================================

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

// Triangle in intersection format (matches TriIntersectData_t, 64 bytes)
struct TriIntersectGPU {
    float Nx, Ny, Nz;       // Plane normal
    float D;                // Plane distance
    int TriangleID;         // Triangle ID
    float EdgeEq[6];        // Projected edge equations (A,B,C for 2 edges)
    unsigned char CoordSelect0, CoordSelect1;  // Which axes to use for 2D projection
    unsigned char Flags;
    unsigned char unused;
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
        const KDNodeGPU& curNode = kdTree[curNodeIdx];
        
        // Traverse until leaf
        while (NodeType(curNode) != KDNODE_STATE_LEAF)
        {
            int splitPlane = NodeType(curNode);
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
            
            // Re-fetch current node
            const KDNodeGPU& newNode = kdTree[curNodeIdx];
            if (NodeType(newNode) == KDNODE_STATE_LEAF)
                break;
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
    g_numKDNodes = g_numTriangles = g_numTriangleIndices = g_numLights = 0;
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
    if (cudaMalloc(&g_d_kdTree, kdSize) != cudaSuccess) return false;
    if (cudaMemcpy(g_d_kdTree, kdTree, kdSize, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    
    // Upload triangles
    size_t triSize = numTriangles * sizeof(TriIntersectGPU);
    if (cudaMalloc(&g_d_triangles, triSize) != cudaSuccess) return false;
    if (cudaMemcpy(g_d_triangles, triangles, triSize, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    
    // Upload triangle index list
    size_t idxSize = numIndices * sizeof(int);
    if (cudaMalloc(&g_d_triangleIndexList, idxSize) != cudaSuccess) return false;
    if (cudaMemcpy(g_d_triangleIndexList, triangleIndexList, idxSize, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    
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
    if (cudaMalloc(&g_d_lights, size) != cudaSuccess) return false;
    if (cudaMemcpy(g_d_lights, lights, size, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    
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

} // extern "C"
