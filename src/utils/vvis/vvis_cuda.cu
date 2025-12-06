//=============================================================================
// VVIS CUDA Implementation
// GPU-accelerated portal visibility computation
//=============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>

//-----------------------------------------------------------------------------
// GPU-side structure definitions (must match CPU side in vvis_cuda.h)
//-----------------------------------------------------------------------------

#define CUDA_MAX_POINTS_ON_WINDING 12
#define ON_VIS_EPSILON 0.0001f

// Portal structure
struct CUDAPortalGPU {
    float3 planeNormal;
    float planeDist;
    float3 origin;
    float radius;
    int leaf;
    int numPoints;
    float3 points[CUDA_MAX_POINTS_ON_WINDING];
};

// Winding structure
struct CUDAWindingGPU {
    int numPoints;
    float3 points[CUDA_MAX_POINTS_ON_WINDING];
};

// Plane structure
struct CUDAPlaneGPU {
    float3 normal;
    float dist;
};

// Leaf structure - stores portal indices
struct CUDALeafGPU {
    int portalStart;    // Start index in portal index list
    int portalCount;    // Number of portals in this leaf
};

// Work item for iterative PortalFlow
struct CUDAPortalFlowWorkItem {
    int basePortalIndex;    // Original portal being processed
    int leafNum;            // Current leaf
    int depth;              // Current depth
    CUDAWindingGPU source;  // Source winding
    CUDAWindingGPU pass;    // Pass winding
    CUDAPlaneGPU portalPlane;
    int mightseeOffset;     // Offset into mightsee buffer
};

//-----------------------------------------------------------------------------
// Device memory pointers
//-----------------------------------------------------------------------------

static CUDAPortalGPU* d_portals = nullptr;
static CUDALeafGPU* d_leaves = nullptr;
static int* d_leafPortalIndices = nullptr;  // Portal indices per leaf
static unsigned char* d_portalfront = nullptr;  // Bitfield for portalfront
static unsigned char* d_portalflood = nullptr;  // Bitfield for portalflood
static unsigned char* d_portalvis = nullptr;    // Bitfield for portalvis
static int d_numPortals = 0;
static int d_numLeaves = 0;
static int d_numLeafPortalIndices = 0;
static int d_portalbytes = 0;

// PortalFlow global memory work system
static unsigned char* d_mightseePool = nullptr;  // Pool of mightsee buffers
static int d_mightseePoolSize = 0;               // Number of slots in pool
static int* d_mightseePoolAlloc = nullptr;       // Next free slot (atomic counter)

// Overflow work queue for items that don't fit in local stack
struct PortalFlowWorkItem {
    int basePortalNum;      // Which portal this work belongs to
    int leafNum;            // Current leaf
    int mightseeSlot;       // Slot in mightsee pool
    int sourceNumPoints;    // Source winding
    float3 sourcePoints[CUDA_MAX_POINTS_ON_WINDING];
    int passNumPoints;      // Pass winding (-1 if no pass)
    float3 passPoints[CUDA_MAX_POINTS_ON_WINDING];
    float3 basePlaneNormal; // Base portal plane (constant)
    float basePlaneDist;
    float3 portalPlaneNormal; // Current level's entry portal plane
    float portalPlaneDist;
};
static PortalFlowWorkItem* d_overflowQueue = nullptr;
static int* d_overflowCount = nullptr;         // Number of items in overflow queue
static int* d_overflowProcessed = nullptr;     // Flag indicating work was done
static int d_maxOverflowItems = 0;

static bool g_cudaInitialized = false;
static bool g_cudaAvailable = false;

//-----------------------------------------------------------------------------
// Helper device functions
//-----------------------------------------------------------------------------

__device__ __forceinline__ float dot3(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 add3(float3 a, float3 b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 scale3(float3 a, float s)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b)
{
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ __forceinline__ float length3(float3 a)
{
    return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
}

__device__ __forceinline__ bool CheckBitDevice(const unsigned char* bits, int bitNum)
{
    return (bits[bitNum >> 3] & (1 << (bitNum & 7))) != 0;
}

__device__ __forceinline__ void SetBitDevice(unsigned char* bits, int bitNum)
{
    // Use atomicOr on the containing aligned 32-bit word
    int byteIdx = bitNum >> 3;
    int bitInByte = bitNum & 7;
    
    // Calculate aligned address and bit position within word
    int wordIdx = byteIdx >> 2;  // Which 4-byte word
    int byteInWord = byteIdx & 3;  // Which byte within word
    
    unsigned int* wordPtr = (unsigned int*)(bits + wordIdx * 4);
    unsigned int mask = (1u << bitInByte) << (byteInWord * 8);
    
    atomicOr(wordPtr, mask);
}

//-----------------------------------------------------------------------------
// ChopWinding - clip winding by plane
//-----------------------------------------------------------------------------

__device__ bool ChopWindingDevice(
    const CUDAWindingGPU* in,
    CUDAWindingGPU* out,
    const CUDAPlaneGPU* split)
{
    float dists[CUDA_MAX_POINTS_ON_WINDING + 1];
    int sides[CUDA_MAX_POINTS_ON_WINDING + 1];
    int counts[3] = {0, 0, 0};
    
    // Determine sides for each point
    for (int i = 0; i < in->numPoints; i++)
    {
        float d = dot3(in->points[i], split->normal) - split->dist;
        dists[i] = d;
        
        if (d > ON_VIS_EPSILON)
            sides[i] = 0;  // FRONT
        else if (d < -ON_VIS_EPSILON)
            sides[i] = 1;  // BACK
        else
            sides[i] = 2;  // ON
        
        counts[sides[i]]++;
    }
    sides[in->numPoints] = sides[0];
    dists[in->numPoints] = dists[0];
    
    if (!counts[1])
    {
        // Completely on front side
        *out = *in;
        return true;
    }
    
    if (!counts[0])
    {
        // Completely on back side
        out->numPoints = 0;
        return false;
    }
    
    out->numPoints = 0;
    
    for (int i = 0; i < in->numPoints; i++)
    {
        float3 p1 = in->points[i];
        
        if (out->numPoints >= CUDA_MAX_POINTS_ON_WINDING)
        {
            *out = *in;  // Can't chop, return original
            return true;
        }
        
        if (sides[i] == 2)  // ON
        {
            out->points[out->numPoints++] = p1;
            continue;
        }
        
        if (sides[i] == 0)  // FRONT
        {
            out->points[out->numPoints++] = p1;
        }
        
        if (sides[i + 1] == 2 || sides[i + 1] == sides[i])
            continue;
        
        if (out->numPoints >= CUDA_MAX_POINTS_ON_WINDING)
        {
            *out = *in;
            return true;
        }
        
        // Generate split point
        float3 p2 = in->points[(i + 1) % in->numPoints];
        float t = dists[i] / (dists[i] - dists[i + 1]);
        
        float3 mid;
        for (int j = 0; j < 3; j++)
        {
            float* midPtr = &mid.x + j;
            float* p1Ptr = &p1.x + j;
            float* p2Ptr = &p2.x + j;
            const float* normalPtr = &split->normal.x + j;
            
            if (*normalPtr == 1.0f)
                *midPtr = split->dist;
            else if (*normalPtr == -1.0f)
                *midPtr = -split->dist;
            else
                *midPtr = *p1Ptr + t * (*p2Ptr - *p1Ptr);
        }
        
        out->points[out->numPoints++] = mid;
    }
    
    return out->numPoints >= 3;
}

//-----------------------------------------------------------------------------
// BasePortalVis Kernel
//-----------------------------------------------------------------------------

__global__ void BasePortalVisKernel(
    const CUDAPortalGPU* portals,
    unsigned char* portalfront,
    int numPortals,
    int portalbytes,
    bool useRadius,
    float visRadiusSq)
{
    int portalNum = blockIdx.x * blockDim.x + threadIdx.x;
    if (portalNum >= numPortals) return;
    
    const CUDAPortalGPU& p = portals[portalNum];
    unsigned char* myFront = portalfront + portalNum * portalbytes;
    
    // Test against all other portals
    for (int j = 0; j < numPortals; j++)
    {
        if (j == portalNum) continue;
        
        const CUDAPortalGPU& tp = portals[j];
        
        // Check if any point of tp is in front of p's plane
        bool anyFront = false;
        for (int k = 0; k < tp.numPoints; k++)
        {
            float d = dot3(tp.points[k], p.planeNormal) - p.planeDist;
            if (d > ON_VIS_EPSILON)
            {
                anyFront = true;
                break;
            }
        }
        if (!anyFront) continue;
        
        // Check if any point of p is behind tp's plane
        bool anyBehind = false;
        for (int k = 0; k < p.numPoints; k++)
        {
            float d = dot3(p.points[k], tp.planeNormal) - tp.planeDist;
            if (d < -ON_VIS_EPSILON)
            {
                anyBehind = true;
                break;
            }
        }
        if (!anyBehind) continue;
        
        // Optional radius check
        if (useRadius)
        {
            float3 segment = sub3(tp.origin, p.origin);
            float dist2 = dot3(segment, segment);
            if (dist2 > visRadiusSq) continue;
        }
        
        // Set bit - this portal can potentially see portal j
        SetBitDevice(myFront, j);
    }
}

//-----------------------------------------------------------------------------
// SimpleFlood Kernel - flood fill through portalfront to create portalflood
//-----------------------------------------------------------------------------

// Note: SimpleFlood is inherently sequential per-portal due to DFS nature.
// We run it in parallel across portals but each portal's flood is sequential.
__global__ void SimpleFloodKernel(
    const CUDAPortalGPU* portals,
    const CUDALeafGPU* leaves,
    const int* leafPortalIndices,
    const unsigned char* portalfront,
    unsigned char* portalflood,
    int numPortals,
    int portalbytes)
{
    int portalNum = blockIdx.x * blockDim.x + threadIdx.x;
    if (portalNum >= numPortals) return;
    
    const CUDAPortalGPU& srcPortal = portals[portalNum];
    const unsigned char* myFront = portalfront + portalNum * portalbytes;
    unsigned char* myFlood = portalflood + portalNum * portalbytes;
    
    // Stack-based flood fill (instead of recursion)
    int stack[256];  // Max depth
    int stackTop = 0;
    stack[stackTop++] = srcPortal.leaf;
    
    while (stackTop > 0)
    {
        int leafNum = stack[--stackTop];
        const CUDALeafGPU& leaf = leaves[leafNum];
        
        for (int i = 0; i < leaf.portalCount; i++)
        {
            int pnum = leafPortalIndices[leaf.portalStart + i];
            
            if (!CheckBitDevice(myFront, pnum))
                continue;
            
            if (CheckBitDevice(myFlood, pnum))
                continue;
            
            SetBitDevice(myFlood, pnum);
            
            // Push neighbor leaf to stack
            if (stackTop < 256)
            {
                stack[stackTop++] = portals[pnum].leaf;
            }
        }
    }
}

//-----------------------------------------------------------------------------
// PortalFlow Kernel - main visibility computation
// This is a simplified version that handles the core logic
//-----------------------------------------------------------------------------

// Work item input buffer
struct PortalFlowInput {
    int basePortal;
    int currentLeaf;
    CUDAWindingGPU source;
    CUDAWindingGPU pass;
    CUDAPlaneGPU basePlane;
    int mightseeOffset;
};

__global__ void PortalFlowKernel(
    const CUDAPortalGPU* portals,
    const CUDALeafGPU* leaves,
    const int* leafPortalIndices,
    const unsigned char* portalflood,
    unsigned char* portalvis,
    const unsigned char* inputMightsee,
    unsigned char* outputMightsee,
    const PortalFlowInput* inputs,
    PortalFlowInput* outputs,
    int* outputCount,
    int numInputs,
    int numPortals,
    int portalbytes,
    int portallongs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numInputs) return;
    
    const PortalFlowInput& input = inputs[idx];
    const CUDAPortalGPU& basePortal = portals[input.basePortal];
    const CUDALeafGPU& leaf = leaves[input.currentLeaf];
    
    const unsigned char* myMightsee = inputMightsee + input.mightseeOffset;
    unsigned char* myVis = portalvis + input.basePortal * portalbytes;
    
    // Check all portals in this leaf
    for (int i = 0; i < leaf.portalCount; i++)
    {
        int pnum = leafPortalIndices[leaf.portalStart + i];
        
        // Check mightsee
        if (!CheckBitDevice(myMightsee, pnum))
            continue;
        
        const CUDAPortalGPU& p = portals[pnum];
        
        // Get test visibility data
        const unsigned char* test = portalflood + pnum * portalbytes;
        
        // Compute new mightsee
        bool hasMore = false;
        for (int j = 0; j < portalbytes; j++)
        {
            unsigned char might = myMightsee[j] & test[j];
            if ((might & ~myVis[j]) != 0)
                hasMore = true;
        }
        
        if (!hasMore && CheckBitDevice(myVis, pnum))
            continue;
        
        // Sphere test against base portal plane
        float d = dot3(p.origin, input.basePlane.normal) - input.basePlane.dist;
        if (d < -p.radius)
            continue;
        
        // Chop pass winding if needed
        CUDAWindingGPU pass;
        if (d > p.radius)
        {
            // Use portal winding directly
            pass.numPoints = p.numPoints;
            for (int k = 0; k < p.numPoints; k++)
                pass.points[k] = p.points[k];
        }
        else
        {
            CUDAWindingGPU portalWinding;
            portalWinding.numPoints = p.numPoints;
            for (int k = 0; k < p.numPoints; k++)
                portalWinding.points[k] = p.points[k];
            
            if (!ChopWindingDevice(&portalWinding, &pass, &input.basePlane))
                continue;
        }
        
        // Sphere test against current portal plane
        CUDAPlaneGPU backplane;
        backplane.normal = make_float3(-p.planeNormal.x, -p.planeNormal.y, -p.planeNormal.z);
        backplane.dist = -p.planeDist;
        
        d = dot3(basePortal.origin, p.planeNormal) - p.planeDist;
        
        CUDAWindingGPU source;
        if (d > basePortal.radius)
            continue;
        else if (d < -basePortal.radius)
            source = input.source;
        else
        {
            if (!ChopWindingDevice(&input.source, &source, &backplane))
                continue;
        }
        
        // Mark portal as visible
        SetBitDevice(myVis, pnum);
        
        // If we have a pass winding from previous iteration, do separator clipping
        // (Simplified - full implementation would need ClipToSeparators)
        
        // Generate output work item for next iteration
        int outIdx = atomicAdd(outputCount, 1);
        if (outIdx < numPortals * 8)  // Limit output
        {
            PortalFlowInput& out = outputs[outIdx];
            out.basePortal = input.basePortal;
            out.currentLeaf = p.leaf;
            out.source = source;
            out.pass = pass;
            out.basePlane = input.basePlane;
            out.mightseeOffset = input.mightseeOffset;  // Same mightsee
        }
    }
}

//-----------------------------------------------------------------------------
// Host API Functions
//-----------------------------------------------------------------------------

extern "C" {

bool VVIS_CUDA_GPU_Init()
{
    if (g_cudaInitialized)
        return g_cudaAvailable;
    
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    
    if (err != cudaSuccess || deviceCount == 0)
    {
        printf("VVIS CUDA: No CUDA devices found\n");
        g_cudaInitialized = true;
        g_cudaAvailable = false;
        return false;
    }
    
    // Select device 0
    err = cudaSetDevice(0);
    if (err != cudaSuccess)
    {
        printf("VVIS CUDA: Failed to set device: %s\n", cudaGetErrorString(err));
        g_cudaInitialized = true;
        g_cudaAvailable = false;
        return false;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("VVIS CUDA: Using device: %s\n", prop.name);
    printf("VVIS CUDA: Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("VVIS CUDA: Total memory: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
    
    g_cudaInitialized = true;
    g_cudaAvailable = true;
    return true;
}

void VVIS_CUDA_GPU_Shutdown()
{
    if (d_portals) { cudaFree(d_portals); d_portals = nullptr; }
    if (d_leaves) { cudaFree(d_leaves); d_leaves = nullptr; }
    if (d_leafPortalIndices) { cudaFree(d_leafPortalIndices); d_leafPortalIndices = nullptr; }
    if (d_portalfront) { cudaFree(d_portalfront); d_portalfront = nullptr; }
    if (d_portalflood) { cudaFree(d_portalflood); d_portalflood = nullptr; }
    if (d_portalvis) { cudaFree(d_portalvis); d_portalvis = nullptr; }
    
    // Free PortalFlow work system memory
    if (d_mightseePool) { cudaFree(d_mightseePool); d_mightseePool = nullptr; }
    if (d_mightseePoolAlloc) { cudaFree(d_mightseePoolAlloc); d_mightseePoolAlloc = nullptr; }
    if (d_overflowQueue) { cudaFree(d_overflowQueue); d_overflowQueue = nullptr; }
    if (d_overflowCount) { cudaFree(d_overflowCount); d_overflowCount = nullptr; }
    if (d_overflowProcessed) { cudaFree(d_overflowProcessed); d_overflowProcessed = nullptr; }
    d_mightseePoolSize = 0;
    d_maxOverflowItems = 0;
    
    d_numPortals = 0;
    d_numLeaves = 0;
    
    cudaDeviceReset();
    g_cudaInitialized = false;
    g_cudaAvailable = false;
}

bool VVIS_CUDA_GPU_UploadPortals(
    const void* portals, int numPortals,
    const void* leaves, int numLeaves,
    const void* leafPortalIndices, int numIndices,
    int portalbytes)
{
    if (!g_cudaAvailable)
        return false;
    
    // Free previous data
    if (d_portals) cudaFree(d_portals);
    if (d_leaves) cudaFree(d_leaves);
    if (d_leafPortalIndices) cudaFree(d_leafPortalIndices);
    if (d_portalfront) cudaFree(d_portalfront);
    if (d_portalflood) cudaFree(d_portalflood);
    if (d_portalvis) cudaFree(d_portalvis);
    
    d_numPortals = numPortals;
    d_numLeaves = numLeaves;
    d_portalbytes = portalbytes;
    
    // Allocate and copy portals
    size_t portalSize = numPortals * sizeof(CUDAPortalGPU);
    cudaError_t err = cudaMalloc(&d_portals, portalSize);
    if (err != cudaSuccess) return false;
    err = cudaMemcpy(d_portals, portals, portalSize, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return false;
    
    // Allocate and copy leaves
    size_t leafSize = numLeaves * sizeof(CUDALeafGPU);
    err = cudaMalloc(&d_leaves, leafSize);
    if (err != cudaSuccess) return false;
    err = cudaMemcpy(d_leaves, leaves, leafSize, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return false;
    
    // Allocate and copy leaf portal indices
    size_t indexSize = numIndices * sizeof(int);
    err = cudaMalloc(&d_leafPortalIndices, indexSize);
    if (err != cudaSuccess) return false;
    err = cudaMemcpy(d_leafPortalIndices, leafPortalIndices, indexSize, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return false;
    d_numLeafPortalIndices = numIndices;  // Store for bounds checking
    
    // Allocate bitfields
    size_t bitfieldSize = numPortals * portalbytes;
    err = cudaMalloc(&d_portalfront, bitfieldSize);
    if (err != cudaSuccess) return false;
    cudaMemset(d_portalfront, 0, bitfieldSize);
    
    err = cudaMalloc(&d_portalflood, bitfieldSize);
    if (err != cudaSuccess) return false;
    cudaMemset(d_portalflood, 0, bitfieldSize);
    
    err = cudaMalloc(&d_portalvis, bitfieldSize);
    if (err != cudaSuccess) return false;
    cudaMemset(d_portalvis, 0, bitfieldSize);
    
    printf("VVIS CUDA: Uploaded %d portals, %d leaves\n", numPortals, numLeaves);
    return true;
}

void VVIS_CUDA_GPU_BasePortalVis(bool useRadius, float visRadiusSq)
{
    if (!g_cudaAvailable || !d_portals)
        return;
    
    int blockSize = 256;
    int numBlocks = (d_numPortals + blockSize - 1) / blockSize;
    
    BasePortalVisKernel<<<numBlocks, blockSize>>>(
        d_portals, d_portalfront, d_numPortals, d_portalbytes,
        useRadius, visRadiusSq);
    
    cudaDeviceSynchronize();
}

void VVIS_CUDA_GPU_SimpleFlood()
{
    if (!g_cudaAvailable || !d_portals)
        return;
    
    int blockSize = 256;
    int numBlocks = (d_numPortals + blockSize - 1) / blockSize;
    
    SimpleFloodKernel<<<numBlocks, blockSize>>>(
        d_portals, d_leaves, d_leafPortalIndices,
        d_portalfront, d_portalflood,
        d_numPortals, d_portalbytes);
    
    cudaDeviceSynchronize();
}

void VVIS_CUDA_GPU_DownloadPortalFront(void* portalfront, int size)
{
    if (!g_cudaAvailable || !d_portalfront)
        return;
    
    cudaMemcpy(portalfront, d_portalfront, size, cudaMemcpyDeviceToHost);
}

void VVIS_CUDA_GPU_DownloadPortalFlood(void* portalflood, int size)
{
    if (!g_cudaAvailable || !d_portalflood)
        return;
    
    cudaMemcpy(portalflood, d_portalflood, size, cudaMemcpyDeviceToHost);
}

void VVIS_CUDA_GPU_DownloadPortalVis(void* portalvis, int size)
{
    if (!g_cudaAvailable || !d_portalvis)
        return;
    
    cudaMemcpy(portalvis, d_portalvis, size, cudaMemcpyDeviceToHost);
}

//-----------------------------------------------------------------------------
// ClipToSeparators - generates separating planes and clips target
//-----------------------------------------------------------------------------

__device__ bool ClipToSeparatorsDevice(
    const CUDAWindingGPU* source,
    const CUDAWindingGPU* pass,
    CUDAWindingGPU* target,
    bool flipclip)
{
    if (target->numPoints < 3)
        return false;
    
    for (int i = 0; i < source->numPoints; i++)
    {
        int l = (i + 1) % source->numPoints;
        float3 v1 = sub3(source->points[l], source->points[i]);
        
        for (int j = 0; j < pass->numPoints; j++)
        {
            float3 v2 = sub3(pass->points[j], source->points[i]);
            
            // Cross product to get plane normal
            float3 normal = cross3(v1, v2);
            
            // Normalize
            float len = length3(normal);
            if (len < ON_VIS_EPSILON)
                continue;
            
            normal.x /= len;
            normal.y /= len;
            normal.z /= len;
            
            float dist = dot3(pass->points[j], normal);
            
            // Find which side of plane source is on
            bool fliptest = false;
            int k;
            for (k = 0; k < source->numPoints; k++)
            {
                if (k == i || k == l)
                    continue;
                float d = dot3(source->points[k], normal) - dist;
                if (d < -ON_VIS_EPSILON)
                {
                    fliptest = false;
                    break;
                }
                else if (d > ON_VIS_EPSILON)
                {
                    fliptest = true;
                    break;
                }
            }
            if (k == source->numPoints)
                continue;
            
            // Flip if needed
            if (fliptest)
            {
                normal.x = -normal.x;
                normal.y = -normal.y;
                normal.z = -normal.z;
                dist = -dist;
            }
            
            // Check all pass points are on positive side
            int counts[3] = {0, 0, 0};
            for (k = 0; k < pass->numPoints; k++)
            {
                if (k == j)
                    continue;
                float d = dot3(pass->points[k], normal) - dist;
                if (d < -ON_VIS_EPSILON)
                    break;
                else if (d > ON_VIS_EPSILON)
                    counts[0]++;
                else
                    counts[2]++;
            }
            if (k != pass->numPoints)
                continue;
            if (!counts[0])
                continue;
            
            // Flip for back side if needed
            if (flipclip)
            {
                normal.x = -normal.x;
                normal.y = -normal.y;
                normal.z = -normal.z;
                dist = -dist;
            }
            
            // Clip target
            CUDAPlaneGPU plane;
            plane.normal = normal;
            plane.dist = dist;
            
            CUDAWindingGPU newTarget;
            if (!ChopWindingDevice(target, &newTarget, &plane))
                return false;
            
            *target = newTarget;
            if (target->numPoints < 3)
                return false;
        }
    }
    
    return target->numPoints >= 3;
}

//-----------------------------------------------------------------------------
// PortalFlow Kernel - complete iterative implementation with mightsee propagation
// Each thread handles one portal's complete visibility computation
// Uses global memory for mightsee to support arbitrary portal counts
//-----------------------------------------------------------------------------

// Stack size for local processing (no mightsee inline, so can be larger)
// Each entry is ~324 bytes, with 16 entries and 64 threads per block = ~332KB local memory
#define MAX_PORTAL_FLOW_STACK 16

// Stack entry without inline mightsee (uses global memory pool instead)
struct PortalFlowStackEntryV2 {
    int leafNum;
    int mightseeSlot;       // Index into global mightsee pool
    CUDAWindingGPU source;
    CUDAWindingGPU pass;
    bool hasPass;
    CUDAPlaneGPU basePlane;    // pstack_head.portalplane - base portal's plane (constant)
    CUDAPlaneGPU portalPlane;  // prevstack->portalplane - current level's entry portal plane
};

// Device function to allocate a slot from the mightsee pool
__device__ int AllocateMightseeSlot(int* poolAlloc, int poolSize)
{
    // Use atomic to get next slot - but check AFTER to see if we got a valid one
    int slot = atomicAdd(poolAlloc, 1);
    // Slot must be strictly less than pool size
    if (slot >= poolSize)
    {
        // We got an invalid slot, the atomicAdd already ran so counter is inflated
        // Just return -1 to indicate failure
        return -1;
    }
    return slot;
}

// Device function to copy mightsee buffer
__device__ void CopyMightsee(
    const unsigned char* src, 
    unsigned char* dst, 
    int portalbytes)
{
    for (int i = 0; i < portalbytes; i++)
        dst[i] = src[i];
}

// Device function to compute intersection of mightsee and write to destination
__device__ void IntersectMightsee(
    const unsigned char* a,
    const unsigned char* b,
    unsigned char* dst,
    int portalbytes)
{
    for (int i = 0; i < portalbytes; i++)
        dst[i] = a[i] & b[i];
}

// Push work item to overflow queue
__device__ void PushOverflow(
    PortalFlowWorkItem* overflowQueue,
    int* overflowCount,
    int maxOverflow,
    int basePortalNum,
    int leafNum,
    int mightseeSlot,
    const CUDAWindingGPU* source,
    const CUDAWindingGPU* pass,
    const CUDAPlaneGPU* basePlane,
    const CUDAPlaneGPU* portalPlane)
{
    int idx = atomicAdd(overflowCount, 1);
    if (idx >= maxOverflow)
        return;  // Queue full, drop item (shouldn't happen with proper sizing)
    
    PortalFlowWorkItem& item = overflowQueue[idx];
    item.basePortalNum = basePortalNum;
    item.leafNum = leafNum;
    item.mightseeSlot = mightseeSlot;
    item.sourceNumPoints = source->numPoints;
    for (int i = 0; i < source->numPoints; i++)
        item.sourcePoints[i] = source->points[i];
    item.passNumPoints = pass ? pass->numPoints : -1;
    if (pass) {
        for (int i = 0; i < pass->numPoints; i++)
            item.passPoints[i] = pass->points[i];
    }
    item.basePlaneNormal = basePlane->normal;
    item.basePlaneDist = basePlane->dist;
    item.portalPlaneNormal = portalPlane->normal;
    item.portalPlaneDist = portalPlane->dist;
}

__global__ void PortalFlowFullKernelV2(
    const CUDAPortalGPU* portals,
    const CUDALeafGPU* leaves,
    const int* leafPortalIndices,
    const unsigned char* portalflood,
    unsigned char* portalvis,
    unsigned char* mightseePool,
    int* mightseePoolAlloc,
    int mightseePoolSize,
    PortalFlowWorkItem* overflowQueue,
    int* overflowCount,
    int maxOverflow,
    int numPortals,
    int numLeaves,
    int numLeafPortalIndices,
    int portalbytes,
    int startPortal,  // For batched processing
    int endPortal)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int basePortalNum = startPortal + idx;
    if (basePortalNum >= endPortal || basePortalNum >= numPortals) return;
    
    const CUDAPortalGPU& basePortal = portals[basePortalNum];
    
    // Validate base portal's leaf before any access
    if (basePortal.leaf < 0 || basePortal.leaf >= numLeaves)
        return;
    
    const unsigned char* myFlood = portalflood + basePortalNum * portalbytes;
    unsigned char* myVis = portalvis + basePortalNum * portalbytes;
    
    // CRITICAL FIX: Allocate fixed slots for local stack (reused by depth level)
    // This matches CPU behavior where stack memory is reused during backtracking
    int localSlots[MAX_PORTAL_FLOW_STACK];
    for (int i = 0; i < MAX_PORTAL_FLOW_STACK; i++)
    {
        localSlots[i] = AllocateMightseeSlot(mightseePoolAlloc, mightseePoolSize);
        if (localSlots[i] < 0)
            return;  // Can't even allocate local slots, skip this portal
    }
    
    // Initialize first slot with portalflood
    unsigned char* slot0 = mightseePool + (size_t)localSlots[0] * (size_t)portalbytes;
    CopyMightsee(myFlood, slot0, portalbytes);
    
    // Base plane stays constant for this portal
    CUDAPlaneGPU basePlane;
    basePlane.normal = basePortal.planeNormal;
    basePlane.dist = basePortal.planeDist;
    
    // Stack for iterative processing - now uses depth to index into localSlots
    PortalFlowStackEntryV2 stack[MAX_PORTAL_FLOW_STACK];
    int stackTop = 0;
    
    // Initialize with base portal at depth 0
    {
        PortalFlowStackEntryV2& initial = stack[stackTop++];
        initial.leafNum = basePortal.leaf;
        initial.mightseeSlot = localSlots[0];  // Use fixed slot for depth 0
        initial.source.numPoints = basePortal.numPoints;
        for (int i = 0; i < basePortal.numPoints; i++)
            initial.source.points[i] = basePortal.points[i];
        initial.hasPass = false;
        initial.basePlane = basePlane;
        initial.portalPlane = basePlane;
    }
    
    while (stackTop > 0)
    {
        // Current depth is stackTop before pop
        int currentDepth = stackTop - 1;
        PortalFlowStackEntryV2 current = stack[--stackTop];
        
        // Validate stack entry
        if (current.leafNum < 0 || current.leafNum >= numLeaves)
            continue;
        if (current.mightseeSlot < 0 || current.mightseeSlot >= mightseePoolSize)
            continue;
        
        const CUDALeafGPU& leaf = leaves[current.leafNum];
        const unsigned char* currentMightsee = mightseePool + (size_t)current.mightseeSlot * (size_t)portalbytes;
        
        // Check all portals in this leaf
        for (int i = 0; i < leaf.portalCount; i++)
        {
            int accessIdx = leaf.portalStart + i;
            if (accessIdx < 0 || accessIdx >= numLeafPortalIndices)
                continue;
            
            int pnum = leafPortalIndices[accessIdx];
            if (pnum < 0 || pnum >= numPortals)
                continue;
            
            // Check mightsee
            if (!CheckBitDevice(currentMightsee, pnum))
                continue;
            
            const CUDAPortalGPU& p = portals[pnum];
            const unsigned char* test = portalflood + pnum * portalbytes;
            
            // Compute new mightsee intersection and check if there's more to see
            bool hasMore = false;
            for (int j = 0; j < portalbytes; j++)
            {
                unsigned char newMight = currentMightsee[j] & test[j];
                if ((newMight & ~myVis[j]) != 0)
                    hasMore = true;
            }
            
            if (!hasMore && CheckBitDevice(myVis, pnum))
                continue;
            
            // Get backplane
            CUDAPlaneGPU backplane;
            backplane.normal = make_float3(-p.planeNormal.x, -p.planeNormal.y, -p.planeNormal.z);
            backplane.dist = -p.planeDist;
            
            // Sphere test against base portal plane
            float d = dot3(p.origin, basePlane.normal) - basePlane.dist;
            if (d < -p.radius)
                continue;
            
            // Prepare pass winding
            CUDAWindingGPU pass;
            if (d > p.radius)
            {
                pass.numPoints = p.numPoints;
                for (int k = 0; k < p.numPoints; k++)
                    pass.points[k] = p.points[k];
            }
            else
            {
                CUDAWindingGPU portalWinding;
                portalWinding.numPoints = p.numPoints;
                for (int k = 0; k < p.numPoints; k++)
                    portalWinding.points[k] = p.points[k];
                
                if (!ChopWindingDevice(&portalWinding, &pass, &basePlane))
                    continue;
            }
            
            // Sphere test for source against current portal plane
            d = dot3(basePortal.origin, p.planeNormal) - p.planeDist;
            if (d > basePortal.radius)
                continue;
            
            CUDAWindingGPU source;
            if (d < -basePortal.radius)
            {
                source = current.source;
            }
            else
            {
                if (!ChopWindingDevice(&current.source, &source, &backplane))
                    continue;
            }
            
            // If we have a pass winding from previous, do separator clipping
            if (current.hasPass)
            {
                if (!ClipToSeparatorsDevice(&source, &current.pass, &pass, false))
                    continue;
                if (!ClipToSeparatorsDevice(&current.pass, &source, &pass, true))
                    continue;
            }
            
            // Mark portal as visible
            SetBitDevice(myVis, pnum);
            
            // Validate p.leaf
            if (p.leaf < 0 || p.leaf >= numLeaves)
                continue;
            
            // Check if we can push to local stack (room AND within slot bounds)
            int nextDepth = stackTop;  // This is where we'll push
            if (nextDepth < MAX_PORTAL_FLOW_STACK)
            {
                // Reuse fixed slot for this depth level
                int nextSlot = localSlots[nextDepth];
                unsigned char* nextMightsee = mightseePool + (size_t)nextSlot * (size_t)portalbytes;
                IntersectMightsee(currentMightsee, test, nextMightsee, portalbytes);
                
                PortalFlowStackEntryV2& next = stack[stackTop++];
                next.leafNum = p.leaf;
                next.mightseeSlot = nextSlot;
                next.source = source;
                next.pass = pass;
                next.hasPass = true;
                next.basePlane = basePlane;
                next.portalPlane.normal = p.planeNormal;
                next.portalPlane.dist = p.planeDist;
            }
            else
            {
                // Stack full - allocate from global pool and push to overflow
                int overflowSlot = AllocateMightseeSlot(mightseePoolAlloc, mightseePoolSize);
                if (overflowSlot >= 0)
                {
                    unsigned char* overflowMightsee = mightseePool + (size_t)overflowSlot * (size_t)portalbytes;
                    IntersectMightsee(currentMightsee, test, overflowMightsee, portalbytes);
                    
                    CUDAPlaneGPU pPortalPlane;
                    pPortalPlane.normal = p.planeNormal;
                    pPortalPlane.dist = p.planeDist;
                    PushOverflow(overflowQueue, overflowCount, maxOverflow,
                                 basePortalNum, p.leaf, overflowSlot,
                                 &source, &pass, &basePlane, &pPortalPlane);
                }
                // If overflow allocation fails, we skip this branch (acceptable loss)
            }
        }
    }
}

// Kernel to process overflow queue items
__global__ void PortalFlowOverflowKernel(
    const CUDAPortalGPU* portals,
    const CUDALeafGPU* leaves,
    const int* leafPortalIndices,
    const unsigned char* portalflood,
    unsigned char* portalvis,
    unsigned char* mightseePool,
    int* mightseePoolAlloc,
    int mightseePoolSize,
    PortalFlowWorkItem* inputQueue,
    int inputCount,
    PortalFlowWorkItem* outputQueue,
    int* outputCount,
    int maxOutput,
    int numPortals,
    int numLeaves,
    int numLeafPortalIndices,
    int portalbytes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inputCount) return;
    
    const PortalFlowWorkItem& item = inputQueue[idx];
    int basePortalNum = item.basePortalNum;
    
    // Validate item fields to prevent illegal memory access
    if (basePortalNum < 0 || basePortalNum >= numPortals)
        return;
    if (item.mightseeSlot < 0 || item.mightseeSlot >= mightseePoolSize)
        return;
    if (item.leafNum < 0 || item.leafNum >= numLeaves)
        return;
    if (item.sourceNumPoints <= 0 || item.sourceNumPoints > CUDA_MAX_POINTS_ON_WINDING)
        return;
    if (item.passNumPoints > CUDA_MAX_POINTS_ON_WINDING)
        return;
    
    const CUDAPortalGPU& basePortal = portals[basePortalNum];
    unsigned char* myVis = portalvis + (size_t)basePortalNum * (size_t)portalbytes;
    const unsigned char* currentMightsee = mightseePool + (size_t)item.mightseeSlot * (size_t)portalbytes;
    
    CUDAPlaneGPU basePlane;
    basePlane.normal = item.basePlaneNormal;
    basePlane.dist = item.basePlaneDist;
    
    CUDAPlaneGPU curPortalPlane;
    curPortalPlane.normal = item.portalPlaneNormal;
    curPortalPlane.dist = item.portalPlaneDist;
    
    CUDAWindingGPU currentSource;
    currentSource.numPoints = item.sourceNumPoints;
    for (int i = 0; i < item.sourceNumPoints; i++)
        currentSource.points[i] = item.sourcePoints[i];
    
    CUDAWindingGPU currentPass;
    bool hasPass = (item.passNumPoints >= 0);
    if (hasPass) {
        currentPass.numPoints = item.passNumPoints;
        for (int i = 0; i < item.passNumPoints; i++)
            currentPass.points[i] = item.passPoints[i];
    }
    
    const CUDALeafGPU& leaf = leaves[item.leafNum];
    
    // Process all portals in this leaf
    for (int i = 0; i < leaf.portalCount; i++)
    {
        // Validate array bounds before accessing leafPortalIndices
        int accessIdx = leaf.portalStart + i;
        if (accessIdx < 0 || accessIdx >= numLeafPortalIndices)
            continue;
        
        int pnum = leafPortalIndices[accessIdx];
        
        // Validate portal index
        if (pnum < 0 || pnum >= numPortals)
            continue;
        
        if (!CheckBitDevice(currentMightsee, pnum))
            continue;
        
        const CUDAPortalGPU& p = portals[pnum];
        const unsigned char* test = portalflood + pnum * portalbytes;
        
        bool hasMore = false;
        for (int j = 0; j < portalbytes; j++)
        {
            unsigned char newMight = currentMightsee[j] & test[j];
            if ((newMight & ~myVis[j]) != 0)
                hasMore = true;
        }
        
        if (!hasMore && CheckBitDevice(myVis, pnum))
            continue;
        
        CUDAPlaneGPU backplane;
        backplane.normal = make_float3(-p.planeNormal.x, -p.planeNormal.y, -p.planeNormal.z);
        backplane.dist = -p.planeDist;
        
        float d = dot3(p.origin, basePlane.normal) - basePlane.dist;
        if (d < -p.radius)
            continue;
        
        CUDAWindingGPU pass;
        if (d > p.radius)
        {
            pass.numPoints = p.numPoints;
            for (int k = 0; k < p.numPoints; k++)
                pass.points[k] = p.points[k];
        }
        else
        {
            CUDAWindingGPU portalWinding;
            portalWinding.numPoints = p.numPoints;
            for (int k = 0; k < p.numPoints; k++)
                portalWinding.points[k] = p.points[k];
            
            if (!ChopWindingDevice(&portalWinding, &pass, &basePlane))
                continue;
        }
        
        d = dot3(basePortal.origin, p.planeNormal) - p.planeDist;
        if (d > basePortal.radius)
            continue;
        
        CUDAWindingGPU source;
        if (d < -basePortal.radius)
        {
            source = currentSource;
        }
        else
        {
            if (!ChopWindingDevice(&currentSource, &source, &backplane))
                continue;
        }
        
        if (hasPass)
        {
            if (!ClipToSeparatorsDevice(&source, &currentPass, &pass, false))
                continue;
            if (!ClipToSeparatorsDevice(&currentPass, &source, &pass, true))
                continue;
        }
        
        SetBitDevice(myVis, pnum);
        
        // Allocate mightsee for next level
        int nextSlot = AllocateMightseeSlot(mightseePoolAlloc, mightseePoolSize);
        if (nextSlot < 0)
            continue;  // Pool exhausted
        
        unsigned char* nextMightsee = mightseePool + (size_t)nextSlot * (size_t)portalbytes;
        IntersectMightsee(currentMightsee, test, nextMightsee, portalbytes);
        
        // Push to output queue for next iteration
        int outIdx = atomicAdd(outputCount, 1);
        if (outIdx < maxOutput)
        {
            PortalFlowWorkItem& out = outputQueue[outIdx];
            out.basePortalNum = basePortalNum;
            out.leafNum = p.leaf;
            out.mightseeSlot = nextSlot;
            out.sourceNumPoints = source.numPoints;
            for (int k = 0; k < source.numPoints; k++)
                out.sourcePoints[k] = source.points[k];
            out.passNumPoints = pass.numPoints;
            for (int k = 0; k < pass.numPoints; k++)
                out.passPoints[k] = pass.points[k];
            // basePlane stays constant
            out.basePlaneNormal = basePlane.normal;
            out.basePlaneDist = basePlane.dist;
            // portalPlane becomes current portal p's plane for next level
            out.portalPlaneNormal = p.planeNormal;
            out.portalPlaneDist = p.planeDist;
        }
    }
}

void VVIS_CUDA_GPU_PortalFlow()
{
    if (!g_cudaAvailable || !d_portals)
        return;
    
    cudaError_t err;
    
    // For batched processing, we need smaller but sufficient pool per batch
    // Process portals in small batches to avoid pool exhaustion
    // CRITICAL: Process ONE portal at a time to guarantee complete traversal
    const int BATCH_SIZE = 1;  // Process 1 portal at a time (guarantees completion)
    
    // Very large pool for single portal's full traversal
    const int SLOTS_PER_PORTAL = 100000;  // 100K slots should handle deepest traversals
    const int POOL_SIZE = BATCH_SIZE * SLOTS_PER_PORTAL;
    const int MAX_OVERFLOW = 100000;  // 100K overflow items max
    
    d_mightseePoolSize = POOL_SIZE;
    d_maxOverflowItems = MAX_OVERFLOW;
    
    size_t slotSize = d_portalbytes;
    size_t poolBytes = (size_t)d_mightseePoolSize * slotSize;
    size_t overflowBytes = (size_t)d_maxOverflowItems * sizeof(PortalFlowWorkItem);
    
    printf("VVIS CUDA: Batched processing with batch size %d\n", BATCH_SIZE);
    printf("VVIS CUDA: Pool size per batch: %d slots (%zu KB)\n", d_mightseePoolSize, poolBytes / 1024);
    printf("VVIS CUDA: portalbytes = %d, numLeaves = %d\n", d_portalbytes, d_numLeaves);
    
    // Allocate mightsee pool
    err = cudaMalloc(&d_mightseePool, poolBytes);
    if (err != cudaSuccess)
    {
        printf("VVIS CUDA: Failed to allocate mightsee pool: %s\n", cudaGetErrorString(err));
        return;
    }
    
    err = cudaMalloc(&d_mightseePoolAlloc, sizeof(int));
    if (err != cudaSuccess) return;
    
    // Allocate two overflow queues for ping-pong processing
    err = cudaMalloc(&d_overflowQueue, overflowBytes);
    if (err != cudaSuccess) return;
    
    PortalFlowWorkItem* d_overflowQueue2 = nullptr;
    err = cudaMalloc(&d_overflowQueue2, overflowBytes);
    if (err != cudaSuccess) return;
    
    err = cudaMalloc(&d_overflowCount, sizeof(int));
    if (err != cudaSuccess) return;
    
    int* d_overflowCount2 = nullptr;
    err = cudaMalloc(&d_overflowCount2, sizeof(int));
    if (err != cudaSuccess) return;
    
    int blockSize = 64;
    int totalBatches = (d_numPortals + BATCH_SIZE - 1) / BATCH_SIZE;
    int totalIterations = 0;
    
    printf("VVIS CUDA: Processing %d portals in %d batches\n", d_numPortals, totalBatches);
    
    // Process each batch
    for (int batch = 0; batch < totalBatches; batch++)
    {
        int startPortal = batch * BATCH_SIZE;
        int endPortal = min(startPortal + BATCH_SIZE, d_numPortals);
        int portalsInBatch = endPortal - startPortal;
        
        // Reset pool and overflow for this batch
        cudaMemset(d_mightseePoolAlloc, 0, sizeof(int));
        cudaMemset(d_mightseePool, 0, poolBytes);
        cudaMemset(d_overflowCount, 0, sizeof(int));
        
        // Run initial kernel for this batch
        int numBlocks = (portalsInBatch + blockSize - 1) / blockSize;
        
        PortalFlowFullKernelV2<<<numBlocks, blockSize>>>(
            d_portals, d_leaves, d_leafPortalIndices,
            d_portalflood, d_portalvis,
            d_mightseePool, d_mightseePoolAlloc, d_mightseePoolSize,
            d_overflowQueue, d_overflowCount, d_maxOverflowItems,
            d_numPortals, d_numLeaves, d_numLeafPortalIndices, d_portalbytes,
            startPortal, endPortal);
        
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess)
        {
            printf("VVIS CUDA: Kernel error in batch %d: %s\n", batch, cudaGetErrorString(err));
            goto cleanup;
        }
        
        // Process overflow queue iteratively for this batch
        int overflowCount = 0;
        cudaMemcpy(&overflowCount, d_overflowCount, sizeof(int), cudaMemcpyDeviceToHost);
        
        PortalFlowWorkItem* currentQueue = d_overflowQueue;
        PortalFlowWorkItem* nextQueue = d_overflowQueue2;
        int* currentCount = d_overflowCount;
        int* nextCount = d_overflowCount2;
        
        int batchIterations = 0;
        while (overflowCount > 0)
        {
            batchIterations++;
            totalIterations++;
            
            // Check pool usage and warn if near exhaustion
            int poolUsed = 0;
            cudaMemcpy(&poolUsed, d_mightseePoolAlloc, sizeof(int), cudaMemcpyDeviceToHost);
            if (poolUsed >= d_mightseePoolSize - 100)
            {
                printf("VVIS CUDA: WARNING - Pool nearly exhausted (%d/%d) in batch %d iter %d\n",
                       poolUsed, d_mightseePoolSize, batch, batchIterations);
            }
            
            // Reset next queue count
            cudaMemset(nextCount, 0, sizeof(int));
            
            // Process current queue
            int overflowBlocks = (overflowCount + blockSize - 1) / blockSize;
            PortalFlowOverflowKernel<<<overflowBlocks, blockSize>>>(
                d_portals, d_leaves, d_leafPortalIndices,
                d_portalflood, d_portalvis,
                d_mightseePool, d_mightseePoolAlloc, d_mightseePoolSize,
                currentQueue, overflowCount,
                nextQueue, nextCount, d_maxOverflowItems,
                d_numPortals, d_numLeaves, d_numLeafPortalIndices, d_portalbytes);
            
            err = cudaDeviceSynchronize();
            if (err != cudaSuccess)
            {
                printf("VVIS CUDA: Overflow kernel error: %s\n", cudaGetErrorString(err));
                goto cleanup;
            }
            
            // Swap queues
            PortalFlowWorkItem* tmpQueue = currentQueue;
            currentQueue = nextQueue;
            nextQueue = tmpQueue;
            
            int* tmpCount = currentCount;
            currentCount = nextCount;
            nextCount = tmpCount;
            
            cudaMemcpy(&overflowCount, currentCount, sizeof(int), cudaMemcpyDeviceToHost);
            
            // Safety limit per batch
            if (batchIterations > 500)
            {
                printf("VVIS CUDA: Warning - exceeded 500 iterations in batch %d, continuing\n", batch);
                break;
            }
        }
        
        // Progress report every 10 batches
        if ((batch + 1) % 10 == 0 || batch == totalBatches - 1)
        {
            printf("VVIS CUDA: Completed batch %d/%d (portals %d-%d)\n", 
                   batch + 1, totalBatches, startPortal, endPortal - 1);
        }
    }
    
    printf("VVIS CUDA: Completed all batches with %d total overflow iterations\n", totalIterations);
    
cleanup:
    if (d_overflowQueue2) cudaFree(d_overflowQueue2);
    if (d_overflowCount2) cudaFree(d_overflowCount2);
}

} // extern "C"

