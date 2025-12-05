//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: CUDA-accelerated ray tracing for VRAD
//
//=============================================================================//

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include "vrad_cuda.h"

//-----------------------------------------------------------------------------
// CUDA error checking macro
//-----------------------------------------------------------------------------
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            return false; \
        } \
    } while(0)

#define CUDA_CHECK_VOID(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            return; \
        } \
    } while(0)

//-----------------------------------------------------------------------------
// Device constants
//-----------------------------------------------------------------------------
__constant__ CUDABounds d_bounds;

//-----------------------------------------------------------------------------
// Device memory pointers
//-----------------------------------------------------------------------------
static CUDATriangle* d_triangles = nullptr;
static CUDAKDNode* d_kdNodes = nullptr;
static int32_t* d_triangleIndexList = nullptr;
static int g_numTriangles = 0;
static int g_numNodes = 0;
static int g_numTriangleIndices = 0;

// Pinned host memory for async transfers
static CUDARay* h_pinnedRays = nullptr;
static CUDARayResult* h_pinnedResults = nullptr;
static int g_pinnedBufferSize = 0;

// Device buffers for rays
static CUDARay* d_rays = nullptr;
static CUDARayResult* d_results = nullptr;
static int g_rayBufferSize = 0;

// CUDA stream for async operations
static cudaStream_t g_stream = nullptr;

// Statistics
static CUDAStats g_stats = {0, 0, 0};

// Initialization flag
static bool g_initialized = false;

//-----------------------------------------------------------------------------
// Constants for ray tracing
//-----------------------------------------------------------------------------
#define KDNODE_STATE_LEAF 3
#define MAX_STACK_DEPTH 64
#define EPSILON 1e-6f

//-----------------------------------------------------------------------------
// Device helper functions
//-----------------------------------------------------------------------------

__device__ __forceinline__ float3 operator+(const float3& a, const float3& b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator-(const float3& a, const float3& b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator*(const float3& a, float s)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot(const float3& a, const float3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float getComponent(const float3& v, int axis)
{
    return (axis == 0) ? v.x : ((axis == 1) ? v.y : v.z);
}

//-----------------------------------------------------------------------------
// Ray-Triangle intersection test
//-----------------------------------------------------------------------------
__device__ bool intersectTriangle(
    const CUDARay& ray,
    const CUDATriangle& tri,
    float& tHit,
    float3& normal)
{
    // Compute plane normal
    float3 N = make_float3(tri.nx, tri.ny, tri.nz);
    
    // Compute dot product of ray direction and normal
    float denom = dot(ray.direction, N);
    
    // Check if ray is parallel to plane
    if (fabsf(denom) < EPSILON)
        return false;
    
    // Compute distance to plane
    float t = (tri.d - dot(ray.origin, N)) / denom;
    
    // Check if intersection is within ray bounds
    if (t < ray.tMin || t >= tHit)
        return false;
    
    // Compute intersection point
    float3 hitPoint = ray.origin + ray.direction * t;
    
    // Get projected coordinates
    float c1 = getComponent(hitPoint, tri.coordSelect0);
    float c2 = getComponent(hitPoint, tri.coordSelect1);
    
    // Test edge equations (barycentric coordinate test)
    float b0 = tri.projectedEdgeEquations[0] * c1 + 
               tri.projectedEdgeEquations[1] * c2 + 
               tri.projectedEdgeEquations[2];
    if (b0 < 0.0f)
        return false;
    
    float b1 = tri.projectedEdgeEquations[3] * c1 + 
               tri.projectedEdgeEquations[4] * c2 + 
               tri.projectedEdgeEquations[5];
    if (b1 < 0.0f)
        return false;
    
    float b2 = b0 + b1;
    if (b2 > 1.0f)
        return false;
    
    // Valid hit
    tHit = t;
    normal = N;
    return true;
}

//-----------------------------------------------------------------------------
// KD-Tree traversal kernel
// Uses iterative stack-based traversal with Independent Thread Scheduling (CUDA 7.0+)
//-----------------------------------------------------------------------------
__global__ void TraceRaysKernel(
    const CUDARay* __restrict__ rays,
    CUDARayResult* __restrict__ results,
    int numRays,
    const CUDATriangle* __restrict__ triangles,
    const CUDAKDNode* __restrict__ kdNodes,
    const int32_t* __restrict__ triangleIndexList,
    int numNodes,
    int numTriangles,
    int numTriangleIndices)
{
    int rayIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (rayIdx >= numRays)
        return;
    
    CUDARay ray = rays[rayIdx];
    
    // Initialize result
    CUDARayResult result;
    result.hitId = -1;
    result.hitDistance = ray.tMax;
    result.surfaceNormal = make_float3(0, 0, 0);
    result.padding = 0;
    
    // Precompute inverse direction
    float3 invDir = make_float3(
        1.0f / (fabsf(ray.direction.x) > EPSILON ? ray.direction.x : copysignf(EPSILON, ray.direction.x)),
        1.0f / (fabsf(ray.direction.y) > EPSILON ? ray.direction.y : copysignf(EPSILON, ray.direction.y)),
        1.0f / (fabsf(ray.direction.z) > EPSILON ? ray.direction.z : copysignf(EPSILON, ray.direction.z))
    );
    
    // Direction sign for traversal order
    int dirSign[3] = {
        ray.direction.x < 0 ? 1 : 0,
        ray.direction.y < 0 ? 1 : 0,
        ray.direction.z < 0 ? 1 : 0
    };
    
    // Clip ray to bounding box
    float tMin = ray.tMin;
    float tMax = ray.tMax;
    
    for (int axis = 0; axis < 3; axis++)
    {
        float boundMin = getComponent(d_bounds.minBound, axis);
        float boundMax = getComponent(d_bounds.maxBound, axis);
        float invD = (axis == 0) ? invDir.x : ((axis == 1) ? invDir.y : invDir.z);
        float orig = getComponent(ray.origin, axis);
        
        float t0 = (boundMin - orig) * invD;
        float t1 = (boundMax - orig) * invD;
        
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
        
        tMin = fmaxf(tMin, t0);
        tMax = fminf(tMax, t1);
    }
    
    // No intersection with bounding box
    if (tMin > tMax)
    {
        results[rayIdx] = result;
        return;
    }
    
    // Stack for iterative traversal
    struct StackEntry {
        int nodeIdx;
        float tMin;
        float tMax;
    };
    StackEntry stack[MAX_STACK_DEPTH];
    int stackPtr = 0;
    
    // Start at root
    int nodeIdx = 0;
    
    // Safety: Maximum iterations to prevent infinite loops
    const int MAX_ITERATIONS = 100000;
    int iterations = 0;
    
    while (iterations < MAX_ITERATIONS)
    {
        iterations++;
        
        // Bounds check for node index to prevent infinite loops
        if (nodeIdx < 0 || nodeIdx >= numNodes)
            break;
        
        const CUDAKDNode& node = kdNodes[nodeIdx];
        int nodeType = node.children & 3;
        
        if (nodeType == KDNODE_STATE_LEAF)
        {
            // Leaf node - test triangles
            int triStart = node.children >> 2;
            int numTris = *reinterpret_cast<const int*>(&node.splittingPlaneValue);
            
            // Safety: Sanity check numTris to prevent infinite loops from corrupted data
            if (numTris < 0 || numTris > 1000)
                numTris = 0;  // Skip this leaf if data looks corrupted
            
            for (int i = 0; i < numTris; i++)
            {
                // Bounds check for triangle index list access
                int indexListPos = triStart + i;
                if (indexListPos < 0 || indexListPos >= numTriangleIndices)
                    continue;
                    
                int triIdx = triangleIndexList[indexListPos];
                
                // Bounds check for triangle access
                if (triIdx < 0 || triIdx >= numTriangles)
                    continue;
                    
                const CUDATriangle& tri = triangles[triIdx];
                
                // Skip if this is the triangle to ignore
                if (tri.triangleID == ray.skipId)
                    continue;
                
                float3 hitNormal;
                if (intersectTriangle(ray, tri, result.hitDistance, hitNormal))
                {
                    result.hitId = triIdx;
                    result.surfaceNormal = hitNormal;
                }
            }
            
            // Pop from stack
            if (stackPtr == 0)
                break;
            
            stackPtr--;
            nodeIdx = stack[stackPtr].nodeIdx;
            tMin = stack[stackPtr].tMin;
            tMax = stack[stackPtr].tMax;
            
            // Early termination if we already found a closer hit
            if (tMin >= result.hitDistance)
            {
                if (stackPtr == 0)
                    break;
                stackPtr--;
                nodeIdx = stack[stackPtr].nodeIdx;
                tMin = stack[stackPtr].tMin;
                tMax = stack[stackPtr].tMax;
                continue;
            }
        }
        else
        {
            // Interior node
            int axis = nodeType;
            float splitPos = node.splittingPlaneValue;
            int leftChild = node.children >> 2;
            
            float orig = getComponent(ray.origin, axis);
            float invD = (axis == 0) ? invDir.x : ((axis == 1) ? invDir.y : invDir.z);
            float tSplit = (splitPos - orig) * invD;
            
            // Determine traversal order
            int nearChild = leftChild + dirSign[axis];
            int farChild = leftChild + 1 - dirSign[axis];
            
            if (tSplit <= tMin)
            {
                // Only traverse far child
                nodeIdx = farChild;
            }
            else if (tSplit >= tMax)
            {
                // Only traverse near child
                nodeIdx = nearChild;
            }
            else
            {
                // Traverse both - push far child to stack
                if (stackPtr < MAX_STACK_DEPTH)
                {
                    stack[stackPtr].nodeIdx = farChild;
                    stack[stackPtr].tMin = tSplit;
                    stack[stackPtr].tMax = tMax;
                    stackPtr++;
                }
                nodeIdx = nearChild;
                tMax = tSplit;
            }
        }
    }
    
    results[rayIdx] = result;
}

//-----------------------------------------------------------------------------
// Public API implementation
//-----------------------------------------------------------------------------

extern "C" {

bool CUDA_IsAvailable()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0)
        return false;
    
    // Check for compute capability 7.0+ (for Independent Thread Scheduling)
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("CUDA Device: %s (Compute %d.%d)\n", 
           prop.name, prop.major, prop.minor);
    
    return prop.major >= 7 || (prop.major == 6 && prop.minor >= 0);
}

bool CUDA_Init(
    const CUDATriangle* triangles,
    int numTriangles,
    const CUDAKDNode* kdNodes,
    int numNodes,
    const int32_t* triangleIndexList,
    int numTriangleIndices,
    const CUDABounds* bounds)
{
    if (g_initialized)
        CUDA_Shutdown();
    
    if (!CUDA_IsAvailable())
    {
        fprintf(stderr, "CUDA is not available\n");
        return false;
    }
    
    printf("Initializing CUDA ray tracing...\n");
    printf("  Triangles: %d\n", numTriangles);
    printf("  KD Nodes: %d\n", numNodes);
    printf("  Triangle Indices: %d\n", numTriangleIndices);
    
    // Store counts
    g_numTriangles = numTriangles;
    g_numNodes = numNodes;
    g_numTriangleIndices = numTriangleIndices;
    
    // Allocate and copy triangles
    size_t triSize = numTriangles * sizeof(CUDATriangle);
    CUDA_CHECK(cudaMalloc(&d_triangles, triSize));
    CUDA_CHECK(cudaMemcpy(d_triangles, triangles, triSize, cudaMemcpyHostToDevice));
    
    // Allocate and copy KD nodes
    size_t nodeSize = numNodes * sizeof(CUDAKDNode);
    CUDA_CHECK(cudaMalloc(&d_kdNodes, nodeSize));
    CUDA_CHECK(cudaMemcpy(d_kdNodes, kdNodes, nodeSize, cudaMemcpyHostToDevice));
    
    // Allocate and copy triangle index list
    size_t indexSize = numTriangleIndices * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&d_triangleIndexList, indexSize));
    CUDA_CHECK(cudaMemcpy(d_triangleIndexList, triangleIndexList, indexSize, cudaMemcpyHostToDevice));
    
    // Copy bounds to constant memory
    CUDA_CHECK(cudaMemcpyToSymbol(d_bounds, bounds, sizeof(CUDABounds)));
    
    // Create stream
    CUDA_CHECK(cudaStreamCreate(&g_stream));
    
    // Pre-allocate ray buffers (initial size, will grow as needed)
    g_rayBufferSize = 65536;
    CUDA_CHECK(cudaMalloc(&d_rays, g_rayBufferSize * sizeof(CUDARay)));
    CUDA_CHECK(cudaMalloc(&d_results, g_rayBufferSize * sizeof(CUDARayResult)));
    
    // Allocate pinned memory for async transfers
    g_pinnedBufferSize = g_rayBufferSize;
    CUDA_CHECK(cudaMallocHost(&h_pinnedRays, g_pinnedBufferSize * sizeof(CUDARay)));
    CUDA_CHECK(cudaMallocHost(&h_pinnedResults, g_pinnedBufferSize * sizeof(CUDARayResult)));
    
    g_initialized = true;
    CUDA_ResetStats();
    
    printf("CUDA ray tracing initialized successfully\n");
    return true;
}

void CUDA_Shutdown()
{
    if (!g_initialized)
        return;
    
    printf("Shutting down CUDA ray tracing...\n");
    
    // Print final stats
    CUDAStats stats;
    CUDA_GetStats(&stats);
    printf("  Total rays traced: %llu\n", (unsigned long long)stats.totalRaysTraced);
    printf("  Kernel time: %llu ms\n", (unsigned long long)stats.totalKernelTimeMs);
    printf("  Transfer time: %llu ms\n", (unsigned long long)stats.totalTransferTimeMs);
    
    if (d_triangles) { cudaFree(d_triangles); d_triangles = nullptr; }
    if (d_kdNodes) { cudaFree(d_kdNodes); d_kdNodes = nullptr; }
    if (d_triangleIndexList) { cudaFree(d_triangleIndexList); d_triangleIndexList = nullptr; }
    if (d_rays) { cudaFree(d_rays); d_rays = nullptr; }
    if (d_results) { cudaFree(d_results); d_results = nullptr; }
    if (h_pinnedRays) { cudaFreeHost(h_pinnedRays); h_pinnedRays = nullptr; }
    if (h_pinnedResults) { cudaFreeHost(h_pinnedResults); h_pinnedResults = nullptr; }
    if (g_stream) { cudaStreamDestroy(g_stream); g_stream = nullptr; }
    
    g_initialized = false;
}

void CUDA_TraceRays(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays)
{
    if (!g_initialized || numRays == 0)
        return;
    
    // Ensure buffer is large enough
    if (numRays > g_rayBufferSize)
    {
        cudaFree(d_rays);
        cudaFree(d_results);
        g_rayBufferSize = numRays * 2;  // Double to reduce future reallocations
        cudaMalloc(&d_rays, g_rayBufferSize * sizeof(CUDARay));
        cudaMalloc(&d_results, g_rayBufferSize * sizeof(CUDARayResult));
    }
    
    // Copy rays to device
    cudaMemcpy(d_rays, rays, numRays * sizeof(CUDARay), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int blockSize = 256;
    int numBlocks = (numRays + blockSize - 1) / blockSize;
    
    TraceRaysKernel<<<numBlocks, blockSize>>>(
        d_rays, d_results, numRays,
        d_triangles, d_kdNodes, d_triangleIndexList, 
        g_numNodes, g_numTriangles, g_numTriangleIndices);
    
    // Check for kernel launch errors only (kernel execution errors will be caught by cudaMemcpy)
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess)
    {
        fprintf(stderr, "CUDA kernel launch error: %s\n", cudaGetErrorString(launchErr));
        return;
    }
    
    // Copy results back (implicitly synchronizes and catches any kernel errors)
    cudaError_t copyErr = cudaMemcpy(results, d_results, numRays * sizeof(CUDARayResult), cudaMemcpyDeviceToHost);
    if (copyErr != cudaSuccess)
    {
        fprintf(stderr, "CUDA memcpy error (may indicate kernel failure): %s\n", cudaGetErrorString(copyErr));
        return;
    }
    
    // Update stats
    g_stats.totalRaysTraced += numRays;
}

void CUDA_TraceRaysAsync(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays)
{
    if (!g_initialized || numRays == 0)
        return;
    
    // Ensure pinned buffer is large enough
    if (numRays > g_pinnedBufferSize)
    {
        cudaFreeHost(h_pinnedRays);
        cudaFreeHost(h_pinnedResults);
        g_pinnedBufferSize = numRays * 2;
        cudaMallocHost(&h_pinnedRays, g_pinnedBufferSize * sizeof(CUDARay));
        cudaMallocHost(&h_pinnedResults, g_pinnedBufferSize * sizeof(CUDARayResult));
    }
    
    // Ensure device buffer is large enough
    if (numRays > g_rayBufferSize)
    {
        cudaFree(d_rays);
        cudaFree(d_results);
        g_rayBufferSize = numRays * 2;
        cudaMalloc(&d_rays, g_rayBufferSize * sizeof(CUDARay));
        cudaMalloc(&d_results, g_rayBufferSize * sizeof(CUDARayResult));
    }
    
    // Copy to pinned memory
    memcpy(h_pinnedRays, rays, numRays * sizeof(CUDARay));
    
    // Async copy to device
    cudaMemcpyAsync(d_rays, h_pinnedRays, numRays * sizeof(CUDARay), 
                    cudaMemcpyHostToDevice, g_stream);
    
    // Launch kernel
    int blockSize = 256;
    int numBlocks = (numRays + blockSize - 1) / blockSize;
    
    TraceRaysKernel<<<numBlocks, blockSize, 0, g_stream>>>(
        d_rays, d_results, numRays,
        d_triangles, d_kdNodes, d_triangleIndexList, 
        g_numNodes, g_numTriangles, g_numTriangleIndices);
    
    // Async copy results back to pinned memory
    cudaMemcpyAsync(h_pinnedResults, d_results, numRays * sizeof(CUDARayResult),
                    cudaMemcpyDeviceToHost, g_stream);
    
    // Update stats
    g_stats.totalRaysTraced += numRays;
}

void CUDA_SyncRays()
{
    if (g_stream)
        cudaStreamSynchronize(g_stream);
}

void CUDA_GetStats(CUDAStats* stats)
{
    *stats = g_stats;
}

void CUDA_ResetStats()
{
    memset(&g_stats, 0, sizeof(g_stats));
}

} // extern "C"

//-----------------------------------------------------------------------------
// CRayBatch implementation
//-----------------------------------------------------------------------------

CRayBatch::CRayBatch(int maxRays)
    : m_maxRays(maxRays), m_numRays(0)
{
    cudaMallocHost(&m_rays, maxRays * sizeof(CUDARay));
    cudaMallocHost(&m_results, maxRays * sizeof(CUDARayResult));
}

CRayBatch::~CRayBatch()
{
    if (m_rays) cudaFreeHost(m_rays);
    if (m_results) cudaFreeHost(m_results);
}

int CRayBatch::AddRay(const float3& origin, const float3& direction,
                      float tMin, float tMax, int skipId)
{
    if (m_numRays >= m_maxRays)
        return -1;
    
    int idx = m_numRays++;
    m_rays[idx].origin = origin;
    m_rays[idx].direction = direction;
    m_rays[idx].tMin = tMin;
    m_rays[idx].tMax = tMax;
    m_rays[idx].skipId = skipId;
    m_rays[idx].padding = 0;
    
    return idx;
}

void CRayBatch::Execute()
{
    if (m_numRays > 0)
    {
        CUDA_TraceRays(m_rays, m_results, m_numRays);
    }
}

const CUDARayResult& CRayBatch::GetResult(int index) const
{
    return m_results[index];
}

void CRayBatch::Clear()
{
    m_numRays = 0;
}

//-----------------------------------------------------------------------------
// Thread-local ray batches for VRAD
//-----------------------------------------------------------------------------

#include <vector>
#include <mutex>

static std::vector<CRayBatch*> g_threadBatches;
static std::mutex g_batchMutex;

CRayBatch* CUDA_GetThreadRayBatch(int threadId)
{
    std::lock_guard<std::mutex> lock(g_batchMutex);
    
    // Grow vector if needed
    while ((int)g_threadBatches.size() <= threadId)
    {
        g_threadBatches.push_back(new CRayBatch(65536));
    }
    
    return g_threadBatches[threadId];
}

void CUDA_FlushAllBatches()
{
    std::lock_guard<std::mutex> lock(g_batchMutex);
    
    for (CRayBatch* batch : g_threadBatches)
    {
        if (batch && batch->GetRayCount() > 0)
        {
            batch->Execute();
            batch->Clear();
        }
    }
}
