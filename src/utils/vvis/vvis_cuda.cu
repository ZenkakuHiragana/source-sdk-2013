//=============================================================================
// VVIS CUDA Kernel Implementation V3
// BFS-based parallel work queue for portal visibility computation
//=============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

//-----------------------------------------------------------------------------
// Constants
//-----------------------------------------------------------------------------
#define GPU_MAX_WINDING_POINTS 12
#define ON_VIS_EPSILON 0.015625f
#define MAX_WORK_ITEMS 2000000      // Maximum work items in queue (increased for deep exploration)
#define MAX_ITERATIONS 500          // Maximum BFS iterations (increased for complex maps)

// Side classifications
#define SIDE_FRONT 0
#define SIDE_BACK 1
#define SIDE_ON 2

//-----------------------------------------------------------------------------
// GPU Data Structures
//-----------------------------------------------------------------------------
struct GPUPortal {
    float3 origin;
    float radius;
    float3 planeNormal;
    float planeDist;
    int leafNum;
    int portalIndex;
    int windingStart;
    int windingNumPoints;
    int floodOffset;
    int visOffset;
    int frontOffset;
    int nummightsee;
};

struct GPULeaf {
    int portalStart;
    int portalCount;
};

struct GPUWinding {
    float3 points[GPU_MAX_WINDING_POINTS];
    int numPoints;
};

struct GPUPlane {
    float3 normal;
    float dist;
};

// Work item for BFS processing
struct WorkItem {
    int batchOutputIdx;    // Index in batch output (for portalvis write)
    int actualPortalIdx;   // Actual portal index in global portals array
    int currentLeaf;       // Current leaf being processed
    int mightseeIdx;       // Index into mightsee pool
    GPUPlane basePlane;    // Base portal's plane (constant)
    GPUPlane portalPlane;  // Current entry portal's plane
    int sourceWindingIdx;  // Index into winding pool
    int passWindingIdx;    // Index into winding pool (-1 = no pass)
    int hasPass;           // Whether pass winding is valid
};

//-----------------------------------------------------------------------------
// Host-side device pointers
//-----------------------------------------------------------------------------
static GPUPortal* h_d_portals = nullptr;
static float3* h_d_windingPoints = nullptr;
static GPULeaf* h_d_leafs = nullptr;
static int* h_d_leafPortalIndices = nullptr;
static unsigned char* h_d_portalfront = nullptr;
static unsigned char* h_d_portalflood = nullptr;
static unsigned char* h_d_portalvis = nullptr;

// BFS work queue pools
static WorkItem* h_d_workQueue[2] = {nullptr, nullptr};
static int* h_d_queueSize[2] = {nullptr, nullptr};
static unsigned char* h_d_mightseePool = nullptr;
static GPUWinding* h_d_windingPool = nullptr;
static int* h_d_mightseeAllocator = nullptr;
static int* h_d_windingAllocator = nullptr;

// Pinned Memory for async transfers (reduces CPU-GPU transfer overhead)
static int* h_pinnedQueueSize[2] = {nullptr, nullptr};
static cudaStream_t g_cudaStream = nullptr;

// Per-iteration deduplication: tracks which (batchIdx, portal) pairs have been claimed
// Size: batchSize * numPortals bytes, reset at start of each BFS iteration
static int* h_d_iterVisited = nullptr;
static int g_iterVisitedSize = 0;

// Merged mightsee buffer: accumulates mightsee bits from all threads reaching same (batchIdx, portal)
// Size: batchSize * numPortals * portalbytes, reset at start of each BFS iteration
static unsigned char* h_d_mergedMightsee = nullptr;
static size_t g_mergedMightseeSize = 0;

// Texture Objects for cached read-only access (CUDA 5.0+ bindless textures)
static cudaTextureObject_t g_texPortals = 0;
static cudaTextureObject_t g_texWindingPoints = 0;
static cudaTextureObject_t g_texPortalflood = 0;

static int g_numPortals = 0;
static int g_numLeafs = 0;
static int g_portalbytes = 0;
static int g_maxWorkItems = 0;
static bool g_cudaInitialized = false;
static char g_lastError[512] = {0};

//-----------------------------------------------------------------------------
// Error handling
//-----------------------------------------------------------------------------
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            snprintf(g_lastError, sizeof(g_lastError), \
                "CUDA error in %s: %s", #call, cudaGetErrorString(err)); \
            return false; \
        } \
    } while(0)

extern "C" const char* CUDA_GPU_GetLastError() {
    return g_lastError;
}

//-----------------------------------------------------------------------------
// Device Helper Functions
//-----------------------------------------------------------------------------
__device__ __forceinline__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator*(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}

__device__ __forceinline__ bool CheckBitDevice(const unsigned char* bits, int bitNum) {
    return (bits[bitNum >> 3] & (1 << (bitNum & 7))) != 0;
}

// Atomic bit set using 32-bit atomicOr
// Returns true if bit was already set
__device__ __forceinline__ bool SetBitAtomic(unsigned char* bits, int bitNum) {
    int byteIdx = bitNum >> 3;
    int bitInByte = bitNum & 7;
    
    // Align to 32-bit boundary
    int alignedIdx = byteIdx & ~3;
    int byteOffset = byteIdx & 3;
    
    unsigned int* wordPtr = (unsigned int*)(bits + alignedIdx);
    unsigned int mask = ((unsigned int)1) << (byteOffset * 8 + bitInByte);
    
    unsigned int oldVal = atomicOr(wordPtr, mask);
    return (oldVal & mask) != 0;
}

//-----------------------------------------------------------------------------
// Read-only cache helper using __ldg() intrinsic
// Uses texture/read-only cache for better random access performance
//-----------------------------------------------------------------------------
__device__ __forceinline__ float3 ldg_float3(const float3* __restrict__ ptr) {
    float3 result;
    result.x = __ldg(&ptr->x);
    result.y = __ldg(&ptr->y);
    result.z = __ldg(&ptr->z);
    return result;
}

__device__ __forceinline__ int ldg_int(const int* __restrict__ ptr) {
    return __ldg(ptr);
}

__device__ __forceinline__ float ldg_float(const float* __restrict__ ptr) {
    return __ldg(ptr);
}

//-----------------------------------------------------------------------------
// Load winding from global memory (using read-only cache)
//-----------------------------------------------------------------------------
__device__ void LoadWinding(GPUWinding* winding, const GPUPortal* __restrict__ portal,
                            const float3* __restrict__ windingPoints) {
    int numPoints = __ldg(&portal->windingNumPoints);
    int start = __ldg(&portal->windingStart);
    winding->numPoints = numPoints;
    for (int i = 0; i < numPoints && i < GPU_MAX_WINDING_POINTS; i++) {
        winding->points[i] = ldg_float3(&windingPoints[start + i]);
    }
}

//-----------------------------------------------------------------------------
// ChopWinding - clips winding to front side of plane
//-----------------------------------------------------------------------------
__device__ bool ChopWindingDevice(const GPUWinding* in, const GPUPlane* split, GPUWinding* out) {
    float dists[GPU_MAX_WINDING_POINTS + 1];
    int sides[GPU_MAX_WINDING_POINTS + 1];
    int counts[3] = {0, 0, 0};
    
    for (int i = 0; i < in->numPoints; i++) {
        float d = dot(in->points[i], split->normal) - split->dist;
        dists[i] = d;
        
        if (d > ON_VIS_EPSILON) sides[i] = SIDE_FRONT;
        else if (d < -ON_VIS_EPSILON) sides[i] = SIDE_BACK;
        else sides[i] = SIDE_ON;
        counts[sides[i]]++;
    }
    
    if (counts[SIDE_BACK] == 0) {
        *out = *in;
        return true;
    }
    
    if (counts[SIDE_FRONT] == 0) {
        out->numPoints = 0;
        return false;
    }
    
    sides[in->numPoints] = sides[0];
    dists[in->numPoints] = dists[0];
    
    out->numPoints = 0;
    
    for (int i = 0; i < in->numPoints; i++) {
        float3 p1 = in->points[i];
        
        if (out->numPoints >= GPU_MAX_WINDING_POINTS) {
            *out = *in;
            return true;
        }
        
        if (sides[i] == SIDE_ON) {
            out->points[out->numPoints++] = p1;
            continue;
        }
        
        if (sides[i] == SIDE_FRONT) {
            out->points[out->numPoints++] = p1;
        }
        
        if (sides[i + 1] == SIDE_ON || sides[i + 1] == sides[i]) {
            continue;
        }
        
        if (out->numPoints >= GPU_MAX_WINDING_POINTS) {
            *out = *in;
            return true;
        }
        
        float3 p2 = in->points[(i + 1) % in->numPoints];
        float frac = dists[i] / (dists[i] - dists[i + 1]);
        
        float3 mid;
        mid.x = p1.x + frac * (p2.x - p1.x);
        mid.y = p1.y + frac * (p2.y - p1.y);
        mid.z = p1.z + frac * (p2.z - p1.z);
        
        out->points[out->numPoints++] = mid;
    }
    
    return out->numPoints >= 3;
}

//-----------------------------------------------------------------------------
// ClipToSeparators - generates separating planes and clips target
//-----------------------------------------------------------------------------
__device__ bool ClipToSeparatorsDevice(
    const GPUWinding* source,
    const GPUWinding* pass, 
    GPUWinding* target,
    bool flipclip)
{
    GPUWinding tempIn = *target;
    GPUWinding tempOut;
    
    for (int i = 0; i < source->numPoints; i++) {
        int l = (i + 1) % source->numPoints;
        float3 v1 = source->points[l] - source->points[i];
        
        for (int j = 0; j < pass->numPoints; j++) {
            float3 v2 = pass->points[j] - source->points[i];
            
            float3 normal = cross(v1, v2);
            float lenSq = normal.x * normal.x + normal.y * normal.y + normal.z * normal.z;
            
            if (lenSq < ON_VIS_EPSILON) continue;
            
            float invLen = rsqrtf(lenSq);
            normal.x *= invLen;
            normal.y *= invLen;
            normal.z *= invLen;
            
            float dist = dot(pass->points[j], normal);
            
            bool fliptest = false;
            bool foundSide = false;
            
            for (int k = 0; k < source->numPoints; k++) {
                if (k == i || k == l) continue;
                
                float d = dot(source->points[k], normal) - dist;
                if (d < -ON_VIS_EPSILON) {
                    fliptest = false;
                    foundSide = true;
                    break;
                } else if (d > ON_VIS_EPSILON) {
                    fliptest = true;
                    foundSide = true;
                    break;
                }
            }
            
            if (!foundSide) continue;
            
            if (fliptest) {
                normal = -normal;
                dist = -dist;
            }
            
            bool validSeparator = true;
            int frontCount = 0;
            
            for (int k = 0; k < pass->numPoints; k++) {
                if (k == j) continue;
                
                float d = dot(pass->points[k], normal) - dist;
                if (d < -ON_VIS_EPSILON) {
                    validSeparator = false;
                    break;
                } else if (d > ON_VIS_EPSILON) {
                    frontCount++;
                }
            }
            
            if (!validSeparator || frontCount == 0) continue;
            
            if (flipclip) {
                normal = -normal;
                dist = -dist;
            }
            
            GPUPlane sepPlane;
            sepPlane.normal = normal;
            sepPlane.dist = dist;
            
            if (!ChopWindingDevice(&tempIn, &sepPlane, &tempOut)) {
                target->numPoints = 0;
                return false;
            }
            
            tempIn = tempOut;
        }
    }
    
    *target = tempIn;
    return target->numPoints >= 3;
}

//-----------------------------------------------------------------------------
// BFS Work Item Processing Kernel
//-----------------------------------------------------------------------------
__global__ void ProcessWorkItemsKernel(
    // Input queue
    WorkItem* __restrict__ inQueue,
    int inQueueSize,
    // Output queue
    WorkItem* __restrict__ outQueue,
    int* __restrict__ outQueueSize,
    // Portal and leaf data (read-only, use __restrict__ for optimization)
    const GPUPortal* __restrict__ portals,
    const float3* __restrict__ windingPoints,
    const GPULeaf* __restrict__ leafs,
    const int* __restrict__ leafPortalIndices,
    const unsigned char* __restrict__ portalflood,
    unsigned char* __restrict__ portalvis,
    // Pools
    unsigned char* __restrict__ mightseePool,
    GPUWinding* __restrict__ windingPool,
    int* __restrict__ mightseeAllocator,
    int* __restrict__ windingAllocator,
    // Per-iteration deduplication
    int* __restrict__ iterVisited,  // [batchSize * numPortals] - atomically claim (batchIdx, portal) pairs
    unsigned char* __restrict__ mergedMightsee,  // [batchSize * numPortals * portalbytes] - atomic OR merge
    int batchSize,
    // Parameters
    int numPortals,
    int portalbytes,
    int maxWorkItems)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inQueueSize) return;
    
    WorkItem& work = inQueue[idx];
    const GPULeaf* leaf = &leafs[work.currentLeaf];
    
    // Get my mightsee and portalvis (cast to size_t to prevent overflow)
    unsigned char* myMightsee = mightseePool + (size_t)work.mightseeIdx * portalbytes;
    unsigned char* myVis = portalvis + (size_t)work.batchOutputIdx * portalbytes;
    
    // Get source winding
    GPUWinding sourceWinding = windingPool[work.sourceWindingIdx];
    GPUWinding passWinding;
    if (work.hasPass) {
        passWinding = windingPool[work.passWindingIdx];
    }
    
    // Debug: Track state when queue is small (potential infinite loop)
    int mightseeBits = 0;
    for (int j = 0; j < portalbytes; j++) {
        unsigned char b = myMightsee[j];
        while (b) { mightseeBits += b & 1; b >>= 1; }
    }
    int visBits = 0;
    for (int j = 0; j < portalbytes; j++) {
        unsigned char b = myVis[j];
        while (b) { visBits += b & 1; b >>= 1; }
    }
    
    if (inQueueSize <= 2) {
        printf("DBG: leaf=%d basePortal=%d mightsee=%d vis=%d hasPass=%d leafPortals=%d\n",
               work.currentLeaf, work.actualPortalIdx, mightseeBits, visBits,
               work.hasPass, leaf->portalCount);
    }
    
    // Process all portals in this leaf
    for (int i = 0; i < leaf->portalCount; i++) {
        int pnum = leafPortalIndices[leaf->portalStart + i];
        
        // Skip the base portal itself - cannot see through your own portal
        if (pnum == work.actualPortalIdx) {
            continue;
        }
        
        // Check mightsee
        if (!CheckBitDevice(myMightsee, pnum)) {
            continue;
        }
        
        const GPUPortal* p = &portals[pnum];
        const unsigned char* pFlood = portalflood + (size_t)pnum * portalbytes;
        
        // Quick check: does this portal's flood add anything new to our visibility?
        bool hasMore = false;
        for (int j = 0; j < portalbytes && !hasMore; j++) {
            unsigned char newMight = myMightsee[j] & pFlood[j];
            if (newMight & ~myVis[j]) {
                hasMore = true;
            }
        }
        
        // Early termination: if no new visibility AND already visible, skip
        // This matches CPU logic: !more && CheckBit(portalvis, pnum)
        if (!hasMore && CheckBitDevice(myVis, pnum)) {
            continue;
        }
        
        // Debug: show why this portal passed the checks
        if (inQueueSize <= 2) {
            printf("DBG: pnum=%d hasMore=%d -> nextLeaf=%d\n",
                   pnum, hasMore ? 1 : 0, p->leafNum);
        }
        
        // Sphere test against base portal plane
        float d = dot(p->origin, work.basePlane.normal) - work.basePlane.dist;
        if (d < -p->radius) {
            continue;
        }
        
        // Get pass winding for this portal
        GPUWinding newPassWinding;
        LoadWinding(&newPassWinding, p, windingPoints);
        
        if (d <= p->radius) {
            GPUWinding clipped;
            if (!ChopWindingDevice(&newPassWinding, &work.basePlane, &clipped)) {
                continue;
            }
            newPassWinding = clipped;
        }
        
        // Sphere test for source against this portal's backplane
        const GPUPortal* basePortal = &portals[work.actualPortalIdx];
        d = dot(basePortal->origin, p->planeNormal) - p->planeDist;
        if (d > basePortal->radius) {
            continue;
        }
        
        // Clip source against backplane
        GPUWinding newSourceWinding = sourceWinding;
        if (d >= -basePortal->radius) {
            GPUPlane backPlane;
            backPlane.normal = -p->planeNormal;
            backPlane.dist = -p->planeDist;
            
            GPUWinding clipped;
            if (!ChopWindingDevice(&newSourceWinding, &backPlane, &clipped)) {
                continue;
            }
            newSourceWinding = clipped;
        }
        
        // Clip through separators if we have a pass winding
        if (work.hasPass) {
            GPUWinding temp = newPassWinding;
            if (!ClipToSeparatorsDevice(&newSourceWinding, &passWinding, &temp, false)) {
                continue;
            }
            newPassWinding = temp;
            
            temp = newPassWinding;
            if (!ClipToSeparatorsDevice(&passWinding, &newSourceWinding, &temp, true)) {
                continue;
            }
            newPassWinding = temp;
        }
        
        // Mark portal visible (always do this - matches CPU SetBit behavior)
        SetBitAtomic(myVis, pnum);
        
        // MIGHTSEE MERGING (Option D2 enhanced):
        // Compute newMightsee for this thread = myMightsee & pFlood
        // Then atomically OR it into the merged buffer at (batchIdx, pnum)
        // This preserves mightsee bits from ALL threads that reach this portal
        size_t mergeOffset = ((size_t)work.batchOutputIdx * numPortals + pnum) * portalbytes;
        unsigned char* mergedSlot = mergedMightsee + mergeOffset;
        
        // Atomic OR each byte of newMightsee into merged buffer
        for (int j = 0; j < portalbytes; j++) {
            unsigned char myByte = myMightsee[j] & pFlood[j];
            if (myByte != 0) {
                // Use atomicOr on 32-bit aligned chunks for efficiency
                // But for simplicity, we'll use byte-by-byte atomicOr via casting to int
                // Note: This is a bit inefficient but correct
                atomicOr((unsigned int*)(&mergedSlot[j & ~3]), 
                         ((unsigned int)myByte) << ((j & 3) * 8));
            }
        }
        
        // Deduplication: only the first thread to claim creates the work item
        // But now it will use the MERGED mightsee from all contributing threads
        int visitedIdx = work.batchOutputIdx * numPortals + pnum;
        int wasClaimed = atomicExch(&iterVisited[visitedIdx], 1);
        if (wasClaimed) {
            // Another thread already claimed - they will use the merged mightsee
            continue;
        }
        
        // Wait a bit for other threads to contribute their mightsee
        // (Not perfect, but helps gather more contributions)
        __threadfence();
        
        // Allocate ALL resources atomically FIRST, before any bounds checks
        // This prevents race conditions where partial allocations cause OOB access
        int newMightseeIdx = atomicAdd(mightseeAllocator, 1);
        int newSourceIdx = atomicAdd(windingAllocator, 2);
        int newWorkIdx = atomicAdd(outQueueSize, 1);
        int newPassIdx = newSourceIdx + 1;
        
        // Check ALL bounds AFTER all allocations
        // If any fails, we waste slots but avoid illegal memory access
        if (newMightseeIdx >= maxWorkItems ||
            newSourceIdx + 1 >= maxWorkItems * 2 ||
            newWorkIdx >= maxWorkItems) {
            continue;
        }
        
        // Copy MERGED mightsee (from all contributing threads) to work item's slot
        unsigned char* newMightsee = mightseePool + (size_t)newMightseeIdx * portalbytes;
        for (int j = 0; j < portalbytes; j++) {
            newMightsee[j] = mergedSlot[j];
        }
        
        // Clear the bit for the portal we just visited (pnum) from newMightsee
        // This prevents the child path from revisiting this portal, similar to
        // how CPU's recursive stack naturally prevents backtracking
        int byteIdx = pnum >> 3;
        int bitMask = ~(1 << (pnum & 7));
        newMightsee[byteIdx] &= bitMask;
        
        // Write windings
        windingPool[newSourceIdx] = newSourceWinding;
        windingPool[newPassIdx] = newPassWinding;
        
        // Write work item
        WorkItem& newWork = outQueue[newWorkIdx];
        newWork.batchOutputIdx = work.batchOutputIdx;
        newWork.actualPortalIdx = work.actualPortalIdx;
        newWork.currentLeaf = p->leafNum;
        newWork.mightseeIdx = newMightseeIdx;
        newWork.basePlane = work.basePlane;
        newWork.portalPlane.normal = p->planeNormal;
        newWork.portalPlane.dist = p->planeDist;
        newWork.sourceWindingIdx = newSourceIdx;
        newWork.passWindingIdx = newPassIdx;
        newWork.hasPass = 1;
    }
}

//-----------------------------------------------------------------------------
// BasePortalVis Kernel (unchanged)
//-----------------------------------------------------------------------------
__global__ void BasePortalVisKernel(
    GPUPortal* portals,
    float3* windingPoints,
    unsigned char* portalfront,
    unsigned char* portalflood,
    int numPortals,
    int portalbytes)
{
    int portalnum = blockIdx.x * blockDim.x + threadIdx.x;
    if (portalnum >= numPortals) return;
    
    GPUPortal* p = &portals[portalnum];
    unsigned char* myFront = portalfront + portalnum * portalbytes;
    
    for (int j = 0; j < numPortals; j++) {
        if (j == portalnum) continue;
        
        GPUPortal* tp = &portals[j];
        
        bool anyFront = false;
        for (int k = 0; k < tp->windingNumPoints && !anyFront; k++) {
            float3 point = windingPoints[tp->windingStart + k];
            float d = dot(point, p->planeNormal) - p->planeDist;
            if (d > ON_VIS_EPSILON) anyFront = true;
        }
        if (!anyFront) continue;
        
        bool anyBehind = false;
        for (int k = 0; k < p->windingNumPoints && !anyBehind; k++) {
            float3 point = windingPoints[p->windingStart + k];
            float d = dot(point, tp->planeNormal) - tp->planeDist;
            if (d < -ON_VIS_EPSILON) anyBehind = true;
        }
        if (!anyBehind) continue;
        
        // Set bit atomically
        SetBitAtomic(myFront, j);
    }
}

//-----------------------------------------------------------------------------
// SimpleFlood Kernel (unchanged)
//-----------------------------------------------------------------------------
__global__ void SimpleFloodKernel(
    GPUPortal* portals,
    GPULeaf* leafs,
    int* leafPortalIndices,
    unsigned char* portalfront,
    unsigned char* portalflood,
    int numPortals,
    int portalbytes)
{
    int srcPortalNum = blockIdx.x * blockDim.x + threadIdx.x;
    if (srcPortalNum >= numPortals) return;
    
    GPUPortal* srcPortal = &portals[srcPortalNum];
    unsigned char* myFront = portalfront + srcPortalNum * portalbytes;
    unsigned char* myFlood = portalflood + srcPortalNum * portalbytes;
    
    int stack[256];
    int stackTop = 0;
    
    stack[stackTop++] = srcPortal->leafNum;
    
    while (stackTop > 0 && stackTop < 256) {
        int leafNum = stack[--stackTop];
        GPULeaf* leaf = &leafs[leafNum];
        
        for (int i = 0; i < leaf->portalCount; i++) {
            int pnum = leafPortalIndices[leaf->portalStart + i];
            
            if (!CheckBitDevice(myFront, pnum)) continue;
            if (CheckBitDevice(myFlood, pnum)) continue;
            
            SetBitAtomic(myFlood, pnum);
            
            if (stackTop < 256) {
                stack[stackTop++] = portals[pnum].leafNum;
            }
        }
    }
}

//-----------------------------------------------------------------------------
// CUDA API Implementation
//-----------------------------------------------------------------------------
extern "C" bool CUDA_GPU_Init() {
    if (g_cudaInitialized) return true;
    
    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0) {
        snprintf(g_lastError, sizeof(g_lastError), "No CUDA devices found");
        return false;
    }
    
    CUDA_CHECK(cudaSetDevice(0));
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("VVIS CUDA: Using %s (%.1f GB VRAM)\n", 
           prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    
    // Allocate Pinned Memory for async queue size transfers
    CUDA_CHECK(cudaHostAlloc(&h_pinnedQueueSize[0], sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pinnedQueueSize[1], sizeof(int), cudaHostAllocDefault));
    
    // Create CUDA Stream for async operations
    CUDA_CHECK(cudaStreamCreate(&g_cudaStream));
    
    printf("VVIS CUDA: Pinned memory and stream initialized\n");
    
    g_cudaInitialized = true;
    return true;
}

extern "C" void CUDA_GPU_Shutdown() {
    if (!g_cudaInitialized) return;
    
    // Destroy texture objects first
    if (g_texPortals) cudaDestroyTextureObject(g_texPortals);
    if (g_texWindingPoints) cudaDestroyTextureObject(g_texWindingPoints);
    if (g_texPortalflood) cudaDestroyTextureObject(g_texPortalflood);
    g_texPortals = 0;
    g_texWindingPoints = 0;
    g_texPortalflood = 0;
    
    if (h_d_portals) cudaFree(h_d_portals);
    if (h_d_windingPoints) cudaFree(h_d_windingPoints);
    if (h_d_leafs) cudaFree(h_d_leafs);
    if (h_d_leafPortalIndices) cudaFree(h_d_leafPortalIndices);
    if (h_d_portalfront) cudaFree(h_d_portalfront);
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    if (h_d_portalvis) cudaFree(h_d_portalvis);
    if (h_d_workQueue[0]) cudaFree(h_d_workQueue[0]);
    if (h_d_workQueue[1]) cudaFree(h_d_workQueue[1]);
    if (h_d_queueSize[0]) cudaFree(h_d_queueSize[0]);
    if (h_d_queueSize[1]) cudaFree(h_d_queueSize[1]);
    if (h_d_mightseePool) cudaFree(h_d_mightseePool);
    if (h_d_windingPool) cudaFree(h_d_windingPool);
    if (h_d_mightseeAllocator) cudaFree(h_d_mightseeAllocator);
    if (h_d_windingAllocator) cudaFree(h_d_windingAllocator);
    if (h_d_iterVisited) cudaFree(h_d_iterVisited);
    if (h_d_mergedMightsee) cudaFree(h_d_mergedMightsee);
    
    // Free Pinned Memory
    if (h_pinnedQueueSize[0]) cudaFreeHost(h_pinnedQueueSize[0]);
    if (h_pinnedQueueSize[1]) cudaFreeHost(h_pinnedQueueSize[1]);
    
    // Destroy Stream
    if (g_cudaStream) cudaStreamDestroy(g_cudaStream);
    
    h_d_portals = nullptr;
    h_d_windingPoints = nullptr;
    h_d_leafs = nullptr;
    h_d_leafPortalIndices = nullptr;
    h_d_portalfront = nullptr;
    h_d_portalflood = nullptr;
    h_d_portalvis = nullptr;
    h_d_workQueue[0] = nullptr;
    h_d_workQueue[1] = nullptr;
    h_d_queueSize[0] = nullptr;
    h_d_queueSize[1] = nullptr;
    h_d_mightseePool = nullptr;
    h_d_windingPool = nullptr;
    h_d_mightseeAllocator = nullptr;
    h_d_windingAllocator = nullptr;
    h_d_iterVisited = nullptr;
    g_iterVisitedSize = 0;
    h_d_mergedMightsee = nullptr;
    g_mergedMightseeSize = 0;
    h_pinnedQueueSize[0] = nullptr;
    h_pinnedQueueSize[1] = nullptr;
    g_cudaStream = nullptr;
    
    cudaDeviceReset();
    g_cudaInitialized = false;
}

extern "C" bool CUDA_GPU_IsAvailable() {
    return g_cudaInitialized;
}

extern "C" bool CUDA_GPU_UploadPortals(
    const GPUPortal* portals, int numPortals,
    const float3* windingPoints, int numWindingPoints)
{
    if (!g_cudaInitialized) return false;
    
    g_numPortals = numPortals;
    
    if (h_d_portals) cudaFree(h_d_portals);
    if (h_d_windingPoints) cudaFree(h_d_windingPoints);
    
    size_t portalSize = sizeof(GPUPortal) * numPortals;
    CUDA_CHECK(cudaMalloc(&h_d_portals, portalSize));
    CUDA_CHECK(cudaMemcpy(h_d_portals, portals, portalSize, cudaMemcpyHostToDevice));
    
    size_t windingSize = sizeof(float3) * numWindingPoints;
    CUDA_CHECK(cudaMalloc(&h_d_windingPoints, windingSize));
    CUDA_CHECK(cudaMemcpy(h_d_windingPoints, windingPoints, windingSize, cudaMemcpyHostToDevice));
    
    // Note: __ldg() intrinsic in kernel provides read-only cache benefits
    printf("VVIS CUDA: Uploaded %d portals, %d winding points\n", numPortals, numWindingPoints);
    return true;
}

extern "C" bool CUDA_GPU_UploadLeafs(
    const GPULeaf* leafs, int numLeafs,
    const int* leafPortalIndices, int numIndices)
{
    if (!g_cudaInitialized) return false;
    
    g_numLeafs = numLeafs;
    
    if (h_d_leafs) cudaFree(h_d_leafs);
    if (h_d_leafPortalIndices) cudaFree(h_d_leafPortalIndices);
    
    size_t leafSize = sizeof(GPULeaf) * numLeafs;
    CUDA_CHECK(cudaMalloc(&h_d_leafs, leafSize));
    CUDA_CHECK(cudaMemcpy(h_d_leafs, leafs, leafSize, cudaMemcpyHostToDevice));
    
    size_t indexSize = sizeof(int) * numIndices;
    CUDA_CHECK(cudaMalloc(&h_d_leafPortalIndices, indexSize));
    CUDA_CHECK(cudaMemcpy(h_d_leafPortalIndices, leafPortalIndices, indexSize, cudaMemcpyHostToDevice));
    
    printf("VVIS CUDA: Uploaded %d leafs, %d portal indices\n", numLeafs, numIndices);
    return true;
}

extern "C" bool CUDA_GPU_UploadFlood(
    const unsigned char* portalflood,
    int portalbytes, int numPortals)
{
    if (!g_cudaInitialized) return false;
    
    g_portalbytes = portalbytes;
    
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    
    size_t size = (size_t)portalbytes * numPortals;
    CUDA_CHECK(cudaMalloc(&h_d_portalflood, size));
    CUDA_CHECK(cudaMemcpy(h_d_portalflood, portalflood, size, cudaMemcpyHostToDevice));
    
    printf("VVIS CUDA: Uploaded flood data (%zu bytes)\n", size);
    return true;
}

extern "C" bool CUDA_GPU_BasePortalVis(
    unsigned char* portalfront,
    unsigned char* portalflood,
    int portalbytes, int numPortals)
{
    if (!g_cudaInitialized) return false;
    
    g_portalbytes = portalbytes;
    
    size_t size = (size_t)portalbytes * numPortals;
    
    if (h_d_portalfront) cudaFree(h_d_portalfront);
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    
    CUDA_CHECK(cudaMalloc(&h_d_portalfront, size));
    CUDA_CHECK(cudaMalloc(&h_d_portalflood, size));
    CUDA_CHECK(cudaMemset(h_d_portalfront, 0, size));
    CUDA_CHECK(cudaMemset(h_d_portalflood, 0, size));
    
    int threadsPerBlock = 256;
    int numBlocks = (numPortals + threadsPerBlock - 1) / threadsPerBlock;
    
    BasePortalVisKernel<<<numBlocks, threadsPerBlock>>>(
        h_d_portals, h_d_windingPoints,
        h_d_portalfront, h_d_portalflood,
        numPortals, portalbytes);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    SimpleFloodKernel<<<numBlocks, threadsPerBlock>>>(
        h_d_portals, h_d_leafs, h_d_leafPortalIndices,
        h_d_portalfront, h_d_portalflood,
        numPortals, portalbytes);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(portalfront, h_d_portalfront, size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(portalflood, h_d_portalflood, size, cudaMemcpyDeviceToHost));
    
    return true;
}

// Allocate BFS pools
static bool AllocateBFSPools(int maxWorkItems, int portalbytes) {
    if (g_maxWorkItems >= maxWorkItems && g_portalbytes == portalbytes) {
        return true;
    }
    
    // Free existing pools
    if (h_d_workQueue[0]) cudaFree(h_d_workQueue[0]);
    if (h_d_workQueue[1]) cudaFree(h_d_workQueue[1]);
    if (h_d_queueSize[0]) cudaFree(h_d_queueSize[0]);
    if (h_d_queueSize[1]) cudaFree(h_d_queueSize[1]);
    if (h_d_mightseePool) cudaFree(h_d_mightseePool);
    if (h_d_windingPool) cudaFree(h_d_windingPool);
    if (h_d_mightseeAllocator) cudaFree(h_d_mightseeAllocator);
    if (h_d_windingAllocator) cudaFree(h_d_windingAllocator);
    
    size_t queueSize = (size_t)maxWorkItems * sizeof(WorkItem);
    size_t mightseeSize = (size_t)maxWorkItems * portalbytes;
    size_t windingSize = (size_t)maxWorkItems * 2 * sizeof(GPUWinding);
    
    printf("VVIS CUDA BFS: Allocating pools - queue: %.1f MB x2, mightsee: %.1f MB, winding: %.1f MB\n",
           queueSize / (1024.0 * 1024.0),
           mightseeSize / (1024.0 * 1024.0),
           windingSize / (1024.0 * 1024.0));
    
    CUDA_CHECK(cudaMalloc(&h_d_workQueue[0], queueSize));
    CUDA_CHECK(cudaMalloc(&h_d_workQueue[1], queueSize));
    CUDA_CHECK(cudaMalloc(&h_d_queueSize[0], sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_queueSize[1], sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_mightseePool, mightseeSize));
    CUDA_CHECK(cudaMalloc(&h_d_windingPool, windingSize));
    CUDA_CHECK(cudaMalloc(&h_d_mightseeAllocator, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_windingAllocator, sizeof(int)));
    
    g_maxWorkItems = maxWorkItems;
    
    return true;
}

extern "C" bool CUDA_GPU_PortalFlowBatch(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes)
{
    if (!g_cudaInitialized) return false;
    
    // Allocate pools
    int maxWorkItems = MAX_WORK_ITEMS;
    if (!AllocateBFSPools(maxWorkItems, portalbytes)) {
        return false;
    }
    
    // Allocate and clear output portalvis
    size_t visSize = (size_t)portalbytes * numPortals;
    if (h_d_portalvis) cudaFree(h_d_portalvis);
    CUDA_CHECK(cudaMalloc(&h_d_portalvis, visSize));
    CUDA_CHECK(cudaMemset(h_d_portalvis, 0, visSize));
    
    // Allocate per-iteration deduplication array (Option D2)
    // Size: batchSize * numGlobalPortals integers (for atomicExch)
    size_t iterVisitedSize = (size_t)numPortals * g_numPortals * sizeof(int);
    if (g_iterVisitedSize < (int)(numPortals * g_numPortals)) {
        if (h_d_iterVisited) cudaFree(h_d_iterVisited);
        CUDA_CHECK(cudaMalloc(&h_d_iterVisited, iterVisitedSize));
        g_iterVisitedSize = numPortals * g_numPortals;
        printf("VVIS CUDA: Allocated iterVisited array: %.1f MB\n",
               iterVisitedSize / (1024.0 * 1024.0));
    }
    
    // Allocate merged mightsee buffer for atomic OR merging (Option D2 enhanced)
    // Size: batchSize * numGlobalPortals * portalbytes - can be very large!
    size_t mergedMightseeSize = (size_t)numPortals * g_numPortals * portalbytes;
    if (g_mergedMightseeSize < mergedMightseeSize) {
        if (h_d_mergedMightsee) cudaFree(h_d_mergedMightsee);
        CUDA_CHECK(cudaMalloc(&h_d_mergedMightsee, mergedMightseeSize));
        g_mergedMightseeSize = mergedMightseeSize;
        printf("VVIS CUDA: Allocated mergedMightsee buffer: %.1f MB (WARNING: large!)\n",
               mergedMightseeSize / (1024.0 * 1024.0));
    }
    
    // Create initial work items on host
    std::vector<WorkItem> initialWork(numPortals);
    std::vector<unsigned char> initialMightsee(numPortals * portalbytes);
    std::vector<GPUWinding> initialWindings(numPortals);
    
    // We need portal data on host - download if needed
    std::vector<GPUPortal> hostPortals(g_numPortals);
    CUDA_CHECK(cudaMemcpy(hostPortals.data(), h_d_portals, 
               sizeof(GPUPortal) * g_numPortals, cudaMemcpyDeviceToHost));
    
    std::vector<float3> hostWindingPoints;
    // Count total winding points
    int totalPoints = 0;
    for (int i = 0; i < g_numPortals; i++) {
        totalPoints = max(totalPoints, hostPortals[i].windingStart + hostPortals[i].windingNumPoints);
    }
    hostWindingPoints.resize(totalPoints);
    CUDA_CHECK(cudaMemcpy(hostWindingPoints.data(), h_d_windingPoints,
               sizeof(float3) * totalPoints, cudaMemcpyDeviceToHost));
    
    // Download flood data
    std::vector<unsigned char> hostFlood(g_numPortals * portalbytes);
    CUDA_CHECK(cudaMemcpy(hostFlood.data(), h_d_portalflood,
               g_numPortals * portalbytes, cudaMemcpyDeviceToHost));
    
    for (int i = 0; i < numPortals; i++) {
        int pidx = portalIndices[i];
        GPUPortal& p = hostPortals[pidx];
        
        WorkItem& w = initialWork[i];
        w.batchOutputIdx = i;    // Index in batch output (for portalvis write)
        w.actualPortalIdx = pidx; // Actual portal index in global portals array
        w.currentLeaf = p.leafNum;
        w.mightseeIdx = i;
        w.basePlane.normal = p.planeNormal;
        w.basePlane.dist = p.planeDist;
        w.portalPlane = w.basePlane;
        w.sourceWindingIdx = i;
        w.passWindingIdx = -1;
        w.hasPass = 0;
        
        // Copy initial mightsee from flood
        memcpy(&initialMightsee[i * portalbytes], 
               &hostFlood[pidx * portalbytes], portalbytes);
        
        // Copy initial winding
        GPUWinding& winding = initialWindings[i];
        winding.numPoints = p.windingNumPoints;
        for (int j = 0; j < p.windingNumPoints && j < GPU_MAX_WINDING_POINTS; j++) {
            winding.points[j] = hostWindingPoints[p.windingStart + j];
        }
    }
    
    // Upload initial work items
    CUDA_CHECK(cudaMemcpy(h_d_workQueue[0], initialWork.data(),
               numPortals * sizeof(WorkItem), cudaMemcpyHostToDevice));
    
    int zero = 0;
    int queueSize = numPortals;
    CUDA_CHECK(cudaMemcpy(h_d_queueSize[0], &queueSize, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_queueSize[1], &zero, sizeof(int), cudaMemcpyHostToDevice));
    
    // Upload initial mightsee
    CUDA_CHECK(cudaMemcpy(h_d_mightseePool, initialMightsee.data(),
               numPortals * portalbytes, cudaMemcpyHostToDevice));
    
    // Upload initial windings
    CUDA_CHECK(cudaMemcpy(h_d_windingPool, initialWindings.data(),
               numPortals * sizeof(GPUWinding), cudaMemcpyHostToDevice));
    
    // Initialize allocators (start after initial items)
    int mightseeStart = numPortals;
    int windingStart = numPortals;
    CUDA_CHECK(cudaMemcpy(h_d_mightseeAllocator, &mightseeStart, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_windingAllocator, &windingStart, sizeof(int), cudaMemcpyHostToDevice));
    
    // We also need to map batch index to actual portal index for correct flood lookup
    // Create a mapping array
    int* d_portalMapping;
    CUDA_CHECK(cudaMalloc(&d_portalMapping, numPortals * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_portalMapping, portalIndices, numPortals * sizeof(int), cudaMemcpyHostToDevice));
    
    // BFS loop with async transfers using Pinned Memory and Stream
    int currentQueue = 0;
    int iteration = 0;
    int threadsPerBlock = 128;
    
    // Initialize pinned queue sizes
    *h_pinnedQueueSize[0] = numPortals;
    *h_pinnedQueueSize[1] = 0;
    
    while (iteration < MAX_ITERATIONS) {
        // Read queue size from pinned memory (was copied async in previous iteration)
        queueSize = *h_pinnedQueueSize[currentQueue];
        
        if (queueSize == 0) break;
        
        // Clear output queue size on device (async)
        *h_pinnedQueueSize[1 - currentQueue] = 0;
        cudaMemcpyAsync(h_d_queueSize[1 - currentQueue], h_pinnedQueueSize[1 - currentQueue],
                        sizeof(int), cudaMemcpyHostToDevice, g_cudaStream);
        
        // Reset iterVisited for this iteration (Option D2)
        // This allows each BFS iteration to track its own (batchIdx, portal) claims
        cudaMemsetAsync(h_d_iterVisited, 0, (size_t)numPortals * g_numPortals * sizeof(int), g_cudaStream);
        
        // Reset mergedMightsee buffer for this iteration (Option D2 enhanced)
        // MUST be zeroed so atomic OR starts fresh each iteration
        cudaMemsetAsync(h_d_mergedMightsee, 0, (size_t)numPortals * g_numPortals * portalbytes, g_cudaStream);
        
        // NOTE: Do NOT reset allocators here - work items in queue still reference previous allocations
        
        // Launch kernel (async on stream)
        int numBlocks = (queueSize + threadsPerBlock - 1) / threadsPerBlock;
        
        ProcessWorkItemsKernel<<<numBlocks, threadsPerBlock, 0, g_cudaStream>>>(
            h_d_workQueue[currentQueue], queueSize,
            h_d_workQueue[1 - currentQueue], h_d_queueSize[1 - currentQueue],
            h_d_portals, h_d_windingPoints,
            h_d_leafs, h_d_leafPortalIndices,
            h_d_portalflood, h_d_portalvis,
            h_d_mightseePool, h_d_windingPool,
            h_d_mightseeAllocator, h_d_windingAllocator,
            h_d_iterVisited, h_d_mergedMightsee, numPortals,  // Per-iteration deduplication + mightsee merge
            g_numPortals, portalbytes, maxWorkItems);
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            snprintf(g_lastError, sizeof(g_lastError),
                     "BFS kernel launch failed: %s", cudaGetErrorString(err));
            cudaFree(d_portalMapping);
            return false;
        }
        
        // Async copy next queue size from device to pinned memory
        // This will complete after kernel finishes (stream ordering)
        cudaMemcpyAsync(h_pinnedQueueSize[1 - currentQueue], h_d_queueSize[1 - currentQueue],
                        sizeof(int), cudaMemcpyDeviceToHost, g_cudaStream);
        
        // Synchronize stream (wait for kernel and memcpy to complete)
        err = cudaStreamSynchronize(g_cudaStream);
        if (err != cudaSuccess) {
            snprintf(g_lastError, sizeof(g_lastError),
                     "BFS kernel execution failed: %s", cudaGetErrorString(err));
            cudaFree(d_portalMapping);
            return false;
        }
        
        // Switch queues
        currentQueue = 1 - currentQueue;
        iteration++;
        
        // Progress report every 10 iterations
#ifdef DEBUG
        if (iteration % 10 == 0) {
            printf("  BFS iteration %d: queue size %d\n", iteration, *h_pinnedQueueSize[currentQueue]);
        }
#endif
    }
#ifdef DEBUG
    printf("  BFS completed in %d iterations\n", iteration);
#endif
    
    // Download results
    CUDA_CHECK(cudaMemcpy(portalvis, h_d_portalvis, visSize, cudaMemcpyDeviceToHost));
    
    cudaFree(d_portalMapping);
    return true;
}
