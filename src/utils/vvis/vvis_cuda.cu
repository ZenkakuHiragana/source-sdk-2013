//=============================================================================
// VVIS CUDA Kernel Implementation V4
// BFS-based parallel work queue for portal visibility computation
// Optimizations: 128-bit ops, generation-based reset, warp-level allocation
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
#define MAX_ITERATIONS 500           // Maximum BFS iterations (increased for complex maps)
#define MAX_EPOCHS 100               // Maximum epochs for multi-epoch BFS (convergence iterations)
#define MAX_GEOMETRIES_PER_PORTAL 64 // Maximum geometries to keep per (batchIdx, portal) pair per iteration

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

// Work item for BFS processing - COMPACT VERSION
// Optimized for minimal memory while keeping speed: 36 bytes vs original 64 bytes
struct WorkItem {
    // bool hasPass encoded in currentLeaf sign bit (if negative, hasPass = true, actual leaf = ~currentLeaf)
    int currentLeaf;                 // 4 bytes - Current leaf (sign bit = hasPass flag)
    int mightseeIdx;                 // 4 bytes - Index into mightsee pool
    int sourceWindingIdx;            // 4 bytes - Index into winding pool
    int passWindingIdx;              // 4 bytes - Index into winding pool (-1 = no pass)
    GPUPlane basePlane;              // 16 bytes - Base portal's plane (stored for fast access)
    unsigned short batchOutputIdx;   // 2 bytes - Index in batch output (max 65536 portals)
    unsigned short actualPortalIdx;  // 2 bytes - Actual portal index
};
// Total: 36 bytes (was 64 bytes) - 43.75% reduction!

// Helper functions for hasPass encoding
__device__ __host__ inline bool HasPassWinding(int currentLeaf) {
    return currentLeaf < 0;
}

__device__ __host__ inline int GetActualLeaf(int currentLeaf) {
    return currentLeaf < 0 ? ~currentLeaf : currentLeaf;
}

__device__ __host__ inline int EncodeLeafWithPass(int leaf, bool hasPass) {
    return hasPass ? ~leaf : leaf;
}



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
// Double-buffered mightsee pool: alternate each iteration to reuse memory
static unsigned char* h_d_mightseePool[2] = {nullptr, nullptr};
static int* h_d_mightseeAllocator[2] = {nullptr, nullptr};
// Double-buffered winding pool: alternate each iteration to reuse memory
static GPUWinding* h_d_windingPool[2] = {nullptr, nullptr};
static int* h_d_windingAllocator[2] = {nullptr, nullptr};

// Pinned Memory for async transfers (reduces CPU-GPU transfer overhead)
static int* h_pinnedQueueSize[2] = {nullptr, nullptr};
static cudaStream_t g_cudaStream = nullptr;

// Per-iteration deduplication: tracks which (batchIdx, portal) pairs have been claimed
// Size: batchSize * numPortals bytes, reset at start of each BFS iteration
static int* h_d_iterVisited = nullptr;
static int g_iterVisitedSize = 0;

// Used by cudaMemcpy zero memory
static const int ZERO = 0;

// Merged mightsee buffer: accumulates mightsee bits from all threads reaching same (batchIdx, portal)
// Size: batchSize * numPortals * portalbytes, reset at start of each BFS iteration
// (mergedMightsee and pendingTransitions removed - not needed with single-pass BFSIterationKernel)

// Per-(batchIdx, portal) geometry counter with generation-based reset
// Upper 16 bits = generation, Lower 16 bits = count
// Size: batchSize * numPortals
static unsigned int* h_d_geometryCount = nullptr;
static int* h_d_currentGeneration = nullptr;  // Current generation number (on device)

// Combined flood/vis buffer: starts as portalflood, updated with computed portalvis after each batch
// This allows later batches to use tighter visibility bounds from earlier processed portals
static unsigned char* h_d_combinedFloodVis = nullptr;
static size_t g_combinedFloodVisSize = 0;

// Portal status tracking for multi-epoch: 0=use portalflood, 1=use portalvis
static int* h_d_portalStatus = nullptr;

// Storage for initial work items (to reset BFS queue between epochs)
static WorkItem* h_d_initialWorkItems = nullptr;
static unsigned char* h_d_initialMightsee = nullptr;
static GPUWinding* h_d_initialWindings = nullptr;
static int g_initialWorkItemsCount = 0;

// Texture Objects for cached read-only access (CUDA 5.0+ bindless textures)
static cudaTextureObject_t g_texPortals = 0;
static cudaTextureObject_t g_texWindingPoints = 0;
static cudaTextureObject_t g_texPortalflood = 0;

static int g_numPortals = 0;
static int g_portalbytes = 0;
static int g_portalbytes16 = 0;  // Padded to 16-byte alignment for uint4 operations
static int g_maxWorkItems = 0;
static size_t g_portalvisSize = 0;  // Size of global portalvis buffer (all portals)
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
// 128-bit (uint4) optimized operations for hasMore check and mightsee copy
// Requires portalbytes to be padded to 16-byte alignment (g_portalbytes16)
//-----------------------------------------------------------------------------

// Check if there's any new visibility: (mightsee & test) & ~vis != 0
// Uses 128-bit operations for maximum throughput
__device__ __forceinline__ bool CheckHasMore128(
    const unsigned char* __restrict__ mightsee,
    const unsigned char* __restrict__ test,
    const unsigned char* __restrict__ vis,
    int portalbytes16)
{
    const uint4* mightQ = (const uint4*)mightsee;
    const uint4* testQ = (const uint4*)test;
    const uint4* visQ = (const uint4*)vis;
    int numQuads = portalbytes16 >> 4;  // / 16
    
    for (int i = 0; i < numQuads; i++) {
        uint4 m = mightQ[i];
        uint4 t = testQ[i];
        uint4 v = visQ[i];
        
        // Check each 32-bit component
        if (((m.x & t.x) & ~v.x) | 
            ((m.y & t.y) & ~v.y) | 
            ((m.z & t.z) & ~v.z) | 
            ((m.w & t.w) & ~v.w)) {
            return true;
        }
    }
    return false;
}

// Copy mightsee & test to destination using 128-bit operations
__device__ __forceinline__ void CopyMightseeAnd128(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ mightsee,
    const unsigned char* __restrict__ test,
    int portalbytes16)
{
    uint4* dstQ = (uint4*)dst;
    const uint4* mightQ = (const uint4*)mightsee;
    const uint4* testQ = (const uint4*)test;
    int numQuads = portalbytes16 >> 4;
    
    for (int i = 0; i < numQuads; i++) {
        uint4 m = mightQ[i];
        uint4 t = testQ[i];
        dstQ[i] = make_uint4(m.x & t.x, m.y & t.y, m.z & t.z, m.w & t.w);
    }
}

//-----------------------------------------------------------------------------
// Generation-based geometry counting
// Avoids expensive cudaMemset by encoding generation in upper bits
//-----------------------------------------------------------------------------

// Try to claim a geometry slot for (batchIdx, portal) pair
// Returns slot number (0 to MAX_GEOMETRIES_PER_PORTAL-1) on success, or -1 if limit exceeded
__device__ __forceinline__ int ClaimGeometrySlot(
    unsigned int* __restrict__ geometryCount,
    int geoListIdx,
    int currentGeneration,
    int maxGeometries)
{
    unsigned int expected, desired;
    int slot;
    
    do {
        expected = geometryCount[geoListIdx];
        int entryGen = (int)(expected >> 16);
        int entryCount = (int)(expected & 0xFFFF);
        
        // If generation mismatch, reset count to 0
        if (entryGen != currentGeneration) {
            slot = 0;
            desired = ((unsigned int)currentGeneration << 16) | 1;
        } else {
            slot = entryCount;
            if (slot >= maxGeometries) {
                return -1;  // Limit exceeded
            }
            desired = ((unsigned int)currentGeneration << 16) | (entryCount + 1);
        }
    } while (atomicCAS(&geometryCount[geoListIdx], expected, desired) != expected);
    
    return slot;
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
    
    // Use helper to decode actual leaf from sign-bit encoded currentLeaf
    int actualLeaf = GetActualLeaf(work.currentLeaf);
    bool hasPass = HasPassWinding(work.currentLeaf);
    const GPULeaf* leaf = &leafs[actualLeaf];
    
    // Get my mightsee and portalvis (cast to size_t to prevent overflow)
    unsigned char* myMightsee = mightseePool + (size_t)work.mightseeIdx * portalbytes;
    unsigned char* myVis = portalvis + (size_t)work.batchOutputIdx * portalbytes;
    
    // Get source winding
    GPUWinding sourceWinding = windingPool[work.sourceWindingIdx];
    GPUWinding passWinding;
    if (hasPass) {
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
               actualLeaf, (int)work.actualPortalIdx, mightseeBits, visBits,
               hasPass ? 1 : 0, leaf->portalCount);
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
        
        // Sphere test against base portal plane (stored directly in WorkItem for speed)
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
        if (hasPass) {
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
        newWork.currentLeaf = EncodeLeafWithPass(p->leafNum, true);  // hasPass = true for children
        newWork.mightseeIdx = newMightseeIdx;
        newWork.basePlane = work.basePlane;    // Inherit base plane from parent
        newWork.sourceWindingIdx = newSourceIdx;
        newWork.passWindingIdx = newPassIdx;
    }
}

//-----------------------------------------------------------------------------
// SINGLE-PASS BFS KERNEL - Combines Pass1 (geometry check) and Pass2 (work item creation)
// No longer needs PendingTransition intermediate buffer since mightsee is not merged
//-----------------------------------------------------------------------------

// BFSIterationKernel: Process work items and directly create new work items
// This replaces the 2-pass approach (Pass1WithHasMoreKernel + Pass2CreateWorkItemsKernel)
__global__ void BFSIterationKernel(
    WorkItem* __restrict__ inQueue,
    int inQueueSize,
    WorkItem* __restrict__ outQueue,
    int* __restrict__ outQueueSize,
    const GPUPortal* __restrict__ portals,
    const float3* __restrict__ windingPoints,
    const GPULeaf* __restrict__ leafs,
    const int* __restrict__ leafPortalIndices,
    const unsigned char* __restrict__ combinedFloodVis,
    unsigned char* __restrict__ portalvis,
    const unsigned char* __restrict__ mightseePoolIn,   // Input pool (read from)
    unsigned char* __restrict__ mightseePoolOut,        // Output pool (write to)
    const GPUWinding* __restrict__ windingPoolIn,       // Input winding pool (read from)
    GPUWinding* __restrict__ windingPoolOut,            // Output winding pool (write to)
    int* __restrict__ mightseeAllocator,                // Output mightsee pool's allocator
    int* __restrict__ windingAllocator,                 // Output winding pool's allocator
    unsigned int* __restrict__ geometryCount,  // Changed to unsigned int for generation encoding
    int currentGeneration,                      // Current generation for geometry counting
    int numPortals,
    int portalbytes,
    int portalbytes16,                          // Padded to 16-byte alignment
    int maxGeometriesPerPortal,
    int maxMightseeSlots,
    int maxWorkItems)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inQueueSize) return;
    
    WorkItem& work = inQueue[idx];
    
    // Use helper to decode actual leaf from sign-bit encoded currentLeaf
    int actualLeaf = GetActualLeaf(work.currentLeaf);
    bool hasPass = HasPassWinding(work.currentLeaf);
    const GPULeaf* leaf = &leafs[actualLeaf];
    
    // Use portalbytes16 (padded) for pool offsets to enable 128-bit aligned access
    // Read from INPUT pool
    const unsigned char* myMightsee = mightseePoolIn + (size_t)work.mightseeIdx * portalbytes16;
    unsigned char* myVis = portalvis + (size_t)work.batchOutputIdx * portalbytes16;
    
    // Load source winding from INPUT pool
    GPUWinding sourceWinding = windingPoolIn[work.sourceWindingIdx];
    GPUWinding passWinding;
    if (hasPass) {
        passWinding = windingPoolIn[work.passWindingIdx];
    }
    
    // Process all portals in this leaf
    for (int i = 0; i < leaf->portalCount; i++) {
        int pnum = leafPortalIndices[leaf->portalStart + i];
        
        if (pnum == work.actualPortalIdx) continue;
        if (!CheckBitDevice(myMightsee, pnum)) continue;
        
        const GPUPortal* p = &portals[pnum];
        
        // Use combinedFloodVis which contains portalvis for processed portals
        const unsigned char* test = combinedFloodVis + (size_t)pnum * portalbytes16;
        
        // hasMore check using 128-bit optimized function
        bool hasMore = CheckHasMore128(myMightsee, test, myVis, portalbytes16);
        
        // CPU-matching skip condition
        bool alreadyVisible = CheckBitDevice(myVis, pnum);
        if (!hasMore && alreadyVisible) {
            continue;  // No new info AND already visible -> skip entirely
        }
        
        // Geometry checks (basePlane stored directly in WorkItem for speed)
        float d = dot(p->origin, work.basePlane.normal) - work.basePlane.dist;
        if (d < -p->radius) continue;
        
        GPUWinding newPassWinding;
        LoadWinding(&newPassWinding, p, windingPoints);
        
        if (d <= p->radius) {
            GPUWinding clipped;
            if (!ChopWindingDevice(&newPassWinding, &work.basePlane, &clipped)) continue;
            newPassWinding = clipped;
        }
        
        // Get basePortal for origin/radius check
        const GPUPortal* basePortal = &portals[work.actualPortalIdx];
        d = dot(basePortal->origin, p->planeNormal) - p->planeDist;
        if (d > basePortal->radius) continue;
        
        GPUWinding newSourceWinding = sourceWinding;
        if (d >= -basePortal->radius) {
            GPUPlane backPlane;
            backPlane.normal = -p->planeNormal;
            backPlane.dist = -p->planeDist;
            GPUWinding clipped;
            if (!ChopWindingDevice(&newSourceWinding, &backPlane, &clipped)) continue;
            newSourceWinding = clipped;
        }
        
        if (hasPass) {
            GPUWinding temp = newPassWinding;
            if (!ClipToSeparatorsDevice(&newSourceWinding, &passWinding, &temp, false)) continue;
            newPassWinding = temp;
            temp = newPassWinding;
            if (!ClipToSeparatorsDevice(&passWinding, &newSourceWinding, &temp, true)) continue;
            newPassWinding = temp;
        }
        
        // Geometry passed - mark visible
        SetBitAtomic(myVis, pnum);
        
        // Skip work item generation if !hasMore (no new visibility potential)
        if (!hasMore) {
            continue;
        }
        
        // Try to claim a geometry slot using generation-based counting (no memset needed)
        int geoListIdx = work.batchOutputIdx * numPortals + pnum;
        int geoSlot = ClaimGeometrySlot(geometryCount, geoListIdx, currentGeneration, maxGeometriesPerPortal);
        
        if (geoSlot < 0) {
            // Exceeded geometry limit for this (batchIdx, portal) - skip storing
            continue;
        }
        
        // Allocate INDIVIDUAL mightsee for this geometry
        int newMightseeIdx = atomicAdd(mightseeAllocator, 1);
        if (newMightseeIdx >= maxMightseeSlots) {
            continue;  // Pool exhausted
        }
        
        // Compute and store this geometry's own mightsee using 128-bit operations
        // Write to OUTPUT pool (double-buffered)
        unsigned char* newMightsee = mightseePoolOut + (size_t)newMightseeIdx * portalbytes16;
        CopyMightseeAnd128(newMightsee, myMightsee, test, portalbytes16);
        
        // Clear the target portal bit
        int byteIdx = pnum >> 3;
        int bitMask = ~(1 << (pnum & 7));
        newMightsee[byteIdx] &= bitMask;
        
        // === DIRECT WORK ITEM CREATION (previously in Pass2) ===
        
        // Allocate winding slots
        int newWindingIdx = atomicAdd(windingAllocator, 2);
        if (newWindingIdx + 1 >= maxWorkItems * 2) {
            continue;  // Winding pool exhausted
        }
        
        // Allocate work item slot
        int newWorkIdx = atomicAdd(outQueueSize, 1);
        if (newWorkIdx >= maxWorkItems) {
            continue;  // Work queue full
        }
        
        // Store windings to OUTPUT pool
        windingPoolOut[newWindingIdx] = newSourceWinding;
        windingPoolOut[newWindingIdx + 1] = newPassWinding;
        
        // Create work item directly
        WorkItem& newWork = outQueue[newWorkIdx];
        newWork.batchOutputIdx = work.batchOutputIdx;
        newWork.actualPortalIdx = work.actualPortalIdx;
        newWork.currentLeaf = EncodeLeafWithPass(p->leafNum, true);  // hasPass = true for children
        newWork.mightseeIdx = newMightseeIdx;
        newWork.basePlane = work.basePlane;    // Inherit base plane from parent
        newWork.sourceWindingIdx = newWindingIdx;
        newWork.passWindingIdx = newWindingIdx + 1;
    }
}

//-----------------------------------------------------------------------------
// UpdateCombinedFloodVisKernel - updates combinedFloodVis based on portal status
// For each portal: if status==1 (done), use portalvis; else use portalflood
// This mimics CPU's: if (p->status == stat_done) test = portalvis; else test = portalflood;
//-----------------------------------------------------------------------------
__global__ void UpdateCombinedFloodVisKernel(
    unsigned char* __restrict__ combinedFloodVis,
    const unsigned char* __restrict__ portalflood,
    const unsigned char* __restrict__ batchPortalvis,  // portalvis for current batch
    const int* __restrict__ batchPortalIndices,        // Maps batch index to actual portal index
    const int* __restrict__ portalStatus,               // 0=use flood, 1=use computed vis
    int numBatchPortals,
    int numGlobalPortals,
    int portalbytes)
{
    int batchIdx = blockIdx.x;
    int byteIdx = threadIdx.x;
    
    if (batchIdx >= numBatchPortals || byteIdx >= portalbytes) return;
    
    int actualPortalIdx = batchPortalIndices[batchIdx];
    
    // If this portal has been processed (status==1), use its computed portalvis
    // Otherwise keep using portalflood
    if (portalStatus[actualPortalIdx]) {
        combinedFloodVis[(size_t)actualPortalIdx * portalbytes + byteIdx] = 
            batchPortalvis[(size_t)batchIdx * portalbytes + byteIdx];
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
    
    {
        int deviceCount;
        cudaError_t err = cudaGetDeviceCount(&deviceCount);
        if (err != cudaSuccess || deviceCount == 0) {
            snprintf(g_lastError, sizeof(g_lastError), "No CUDA devices found");
            return false;
        }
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
    if (h_d_mightseePool[0]) cudaFree(h_d_mightseePool[0]);
    if (h_d_mightseePool[1]) cudaFree(h_d_mightseePool[1]);
    if (h_d_mightseeAllocator[0]) cudaFree(h_d_mightseeAllocator[0]);
    if (h_d_mightseeAllocator[1]) cudaFree(h_d_mightseeAllocator[1]);
    if (h_d_windingPool[0]) cudaFree(h_d_windingPool[0]);
    if (h_d_windingPool[1]) cudaFree(h_d_windingPool[1]);
    if (h_d_windingAllocator[0]) cudaFree(h_d_windingAllocator[0]);
    if (h_d_windingAllocator[1]) cudaFree(h_d_windingAllocator[1]);
    if (h_d_iterVisited) cudaFree(h_d_iterVisited);
    if (h_d_geometryCount) cudaFree(h_d_geometryCount);
    if (h_d_currentGeneration) cudaFree(h_d_currentGeneration);
    if (h_d_combinedFloodVis) cudaFree(h_d_combinedFloodVis);
    if (h_d_portalStatus) cudaFree(h_d_portalStatus);
    if (h_d_initialWorkItems) cudaFree(h_d_initialWorkItems);
    if (h_d_initialMightsee) cudaFree(h_d_initialMightsee);
    if (h_d_initialWindings) cudaFree(h_d_initialWindings);
    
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
    h_d_mightseePool[0] = nullptr;
    h_d_mightseePool[1] = nullptr;
    h_d_mightseeAllocator[0] = nullptr;
    h_d_mightseeAllocator[1] = nullptr;
    h_d_windingPool[0] = nullptr;
    h_d_windingPool[1] = nullptr;
    h_d_windingAllocator[0] = nullptr;
    h_d_windingAllocator[1] = nullptr;
    h_d_iterVisited = nullptr;
    g_iterVisitedSize = 0;
    h_d_geometryCount = nullptr;
    h_d_currentGeneration = nullptr;
    h_d_combinedFloodVis = nullptr;
    g_combinedFloodVisSize = 0;
    h_d_portalStatus = nullptr;
    h_d_initialWorkItems = nullptr;
    h_d_initialMightsee = nullptr;
    h_d_initialWindings = nullptr;
    g_initialWorkItemsCount = 0;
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

// Query available VRAM and return optimal MAX_WORK_ITEMS
static int GetOptimalMaxWorkItems(int portalbytes16) {
    size_t freeMem, totalMem;
    cudaMemGetInfo(&freeMem, &totalMem);
    
    // Reserve some memory for other buffers (500 MB)
    size_t reservedMem = 500 * 1024 * 1024;
    size_t availableMem = (freeMem > reservedMem) ? freeMem - reservedMem : 0;
    
    // Calculate memory per work item: WorkItem + mightsee + 2*winding
    size_t perItemMem = sizeof(WorkItem) * 2 + portalbytes16 + sizeof(GPUWinding) * 2;
    
    int optimalItems = (int)(availableMem / perItemMem);
    // Clamp to reasonable range
    if (optimalItems < 500000) optimalItems = 500000;
    if (optimalItems > 8000000) optimalItems = 8000000;
    
    printf("VVIS CUDA: VRAM free=%.1f MB, using MAX_WORK_ITEMS=%d\n",
           freeMem / (1024.0 * 1024.0), optimalItems);
    
    return optimalItems;
}

// Allocate BFS pools - Now uses g_portalbytes16 for comparison
static bool AllocateBFSPools(int maxWorkItems, int portalbytes16) {
    // Free existing pools
    if (h_d_workQueue[0]) cudaFree(h_d_workQueue[0]);
    if (h_d_workQueue[1]) cudaFree(h_d_workQueue[1]);
    if (h_d_queueSize[0]) cudaFree(h_d_queueSize[0]);
    if (h_d_queueSize[1]) cudaFree(h_d_queueSize[1]);
    if (h_d_mightseePool[0]) cudaFree(h_d_mightseePool[0]);
    if (h_d_mightseePool[1]) cudaFree(h_d_mightseePool[1]);
    if (h_d_mightseeAllocator[0]) cudaFree(h_d_mightseeAllocator[0]);
    if (h_d_mightseeAllocator[1]) cudaFree(h_d_mightseeAllocator[1]);
    if (h_d_windingPool[0]) cudaFree(h_d_windingPool[0]);
    if (h_d_windingPool[1]) cudaFree(h_d_windingPool[1]);
    if (h_d_windingAllocator[0]) cudaFree(h_d_windingAllocator[0]);
    if (h_d_windingAllocator[1]) cudaFree(h_d_windingAllocator[1]);
    
    size_t queueSize = (size_t)maxWorkItems * sizeof(WorkItem);
    size_t mightseeSize = (size_t)maxWorkItems * portalbytes16;  // Each pool is full size
    size_t windingSize = (size_t)maxWorkItems * 2 * sizeof(GPUWinding);
    
    printf("VVIS CUDA BFS: Allocating pools - queue: %.1f MB x2, mightsee: %.1f MB x2, winding: %.1f MB x2\n",
           queueSize / (1024.0 * 1024.0),
           mightseeSize / (1024.0 * 1024.0),
           windingSize / (1024.0 * 1024.0));
    
    CUDA_CHECK(cudaMalloc(&h_d_workQueue[0], queueSize));
    CUDA_CHECK(cudaMalloc(&h_d_workQueue[1], queueSize));
    CUDA_CHECK(cudaMalloc(&h_d_queueSize[0], sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_queueSize[1], sizeof(int)));
    // Double-buffered mightsee pools for iteration reuse
    CUDA_CHECK(cudaMalloc(&h_d_mightseePool[0], mightseeSize));
    CUDA_CHECK(cudaMalloc(&h_d_mightseePool[1], mightseeSize));
    CUDA_CHECK(cudaMalloc(&h_d_mightseeAllocator[0], sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_mightseeAllocator[1], sizeof(int)));
    // Double-buffered winding pools for iteration reuse
    CUDA_CHECK(cudaMalloc(&h_d_windingPool[0], windingSize));
    CUDA_CHECK(cudaMalloc(&h_d_windingPool[1], windingSize));
    CUDA_CHECK(cudaMalloc(&h_d_windingAllocator[0], sizeof(int)));
    CUDA_CHECK(cudaMalloc(&h_d_windingAllocator[1], sizeof(int)));
    
    g_maxWorkItems = maxWorkItems;
    
    return true;
}

// Initialize global portalvis buffer for all portals (called once at start)
extern "C" bool CUDA_GPU_InitGlobalPortalvis(int portalbytes, int totalPortals) {
    g_portalbytes = portalbytes;
    g_portalbytes16 = (portalbytes + 15) & ~15;
    
    size_t requiredSize = (size_t)g_portalbytes16 * totalPortals;
    
    if (g_portalvisSize < requiredSize) {
        if (h_d_portalvis) cudaFree(h_d_portalvis);
        CUDA_CHECK(cudaMalloc(&h_d_portalvis, requiredSize));
        g_portalvisSize = requiredSize;
        printf("VVIS CUDA: Allocated global portalvis buffer: %.1f MB for %d portals\n",
               requiredSize / (1024.0 * 1024.0), totalPortals);
    }
    
    // Also allocate combinedFloodVis for all portals
    size_t floodVisSize = (size_t)g_numPortals * g_portalbytes16;
    if (g_combinedFloodVisSize < floodVisSize) {
        if (h_d_combinedFloodVis) cudaFree(h_d_combinedFloodVis);
        CUDA_CHECK(cudaMalloc(&h_d_combinedFloodVis, floodVisSize));
        g_combinedFloodVisSize = floodVisSize;
    }
    
    return true;
}

// Reset portalvis and combinedFloodVis for a new global epoch
extern "C" bool CUDA_GPU_ResetForNewEpoch(int portalbytes) {
    if (!h_d_portalvis || !h_d_combinedFloodVis) return false;
    
    // Clear global portalvis
    CUDA_CHECK(cudaMemset(h_d_portalvis, 0, g_portalvisSize));
    
    // Reset combinedFloodVis from portalflood
    for (int i = 0; i < g_numPortals; i++) {
        CUDA_CHECK(cudaMemcpy(
            h_d_combinedFloodVis + (size_t)i * g_portalbytes16,
            h_d_portalflood + (size_t)i * portalbytes,
            portalbytes, cudaMemcpyDeviceToDevice));
    }
    
    return true;
}

extern "C" bool CUDA_GPU_PortalFlowBatchSinglePass(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes,
    int globalEpoch,
    int* outIterations);

extern "C" bool CUDA_GPU_PortalFlowBatch(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes)
{
    // Wrapper for backward compatibility - calls single pass version
    int iterations;
    return CUDA_GPU_PortalFlowBatchSinglePass(portalIndices, numPortals, portalvis, portalbytes, 0, &iterations);
}

extern "C" bool CUDA_GPU_PortalFlowBatchSinglePass(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes,
    int globalEpoch,
    int* outIterations)
{
    if (!g_cudaInitialized) return false;
    
    // Calculate padded portalbytes for 16-byte (128-bit) aligned access
    g_portalbytes = portalbytes;
    g_portalbytes16 = (portalbytes + 15) & ~15;  // Round up to 16-byte boundary
    
    // Allocate generation counter if not already done
    if (!h_d_currentGeneration) {
        CUDA_CHECK(cudaMalloc(&h_d_currentGeneration, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(h_d_currentGeneration, &ZERO, sizeof(int), cudaMemcpyHostToDevice));
    }
    
    // Use g_portalbytes16 for comparison to avoid false reallocations
    if (h_d_mightseePool[0] == nullptr) {
        // Allocate pools using VRAM-based optimal size
        int maxWorkItems = GetOptimalMaxWorkItems(g_portalbytes16);
        if (g_maxWorkItems <= maxWorkItems) {
            if (!AllocateBFSPools(maxWorkItems, g_portalbytes16)) {
                return false;
            }
        }
    }
    
    // NOTE: h_d_portalvis is now allocated globally via CUDA_GPU_InitGlobalPortalvis
    // and cleared at the start of each global epoch via CUDA_GPU_ResetForNewEpoch
    // Each batch writes to portalvis[actualPortalIdx] which accumulates across batches
    
    // Allocate per-iteration deduplication array (kept for compatibility, but not used in new kernel)
    // Size: batchSize * numGlobalPortals integers (for atomicExch)
    size_t iterVisitedSize = (size_t)numPortals * g_numPortals * sizeof(int);
    if (g_iterVisitedSize < (int)(numPortals * g_numPortals)) {
        if (h_d_iterVisited) cudaFree(h_d_iterVisited);
        CUDA_CHECK(cudaMalloc(&h_d_iterVisited, iterVisitedSize));
        g_iterVisitedSize = numPortals * g_numPortals;
    }
    
    // Allocate geometry count buffer with generation encoding (unsigned int)
    // Size: batchSize * numGlobalPortals * sizeof(unsigned int)
    size_t geometryCountSize = (size_t)numPortals * g_numPortals * sizeof(unsigned int);
    if (!h_d_geometryCount) {
        CUDA_CHECK(cudaMalloc(&h_d_geometryCount, geometryCountSize));
        CUDA_CHECK(cudaMemset(h_d_geometryCount, 0, geometryCountSize));  // Initialize once
        printf("VVIS CUDA: Allocated geometryCount buffer: %.1f MB\n",
               geometryCountSize / (1024.0 * 1024.0));
    }
    
    // Allocate and initialize combinedFloodVis as copy of portalflood (use portalbytes16)
    // This starts with flood visibility and gets updated with computed portalvis after each batch
    size_t floodVisSize = (size_t)g_numPortals * g_portalbytes16;
    if (g_combinedFloodVisSize < floodVisSize) {
        if (h_d_combinedFloodVis) cudaFree(h_d_combinedFloodVis);
        CUDA_CHECK(cudaMalloc(&h_d_combinedFloodVis, floodVisSize));
        g_combinedFloodVisSize = floodVisSize;
        printf("VVIS CUDA: Allocated combinedFloodVis buffer: %.1f MB\n",
               floodVisSize / (1024.0 * 1024.0));
    }
    // Initialize combinedFloodVis - copy portalflood with padding
    CUDA_CHECK(cudaMemset(h_d_combinedFloodVis, 0, floodVisSize));  // Clear first
    // Copy portalflood row by row with proper stride
    for (int i = 0; i < g_numPortals; i++) {
        CUDA_CHECK(cudaMemcpy(
            h_d_combinedFloodVis + (size_t)i * g_portalbytes16,
            h_d_portalflood + (size_t)i * portalbytes,
            portalbytes, cudaMemcpyDeviceToDevice));
    }
    
    // Create initial work items on host (use portalbytes16 for mightsee)
    std::vector<WorkItem> initialWork(numPortals);
    std::vector<unsigned char> initialMightsee(numPortals * g_portalbytes16, 0);  // Zero-padded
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
        w.batchOutputIdx = (unsigned short)i;    // Index in batch output (for portalvis write)
        w.actualPortalIdx = (unsigned short)pidx; // Actual portal index in global portals array
        w.currentLeaf = EncodeLeafWithPass(p.leafNum, false);  // hasPass = false for initial items
        w.mightseeIdx = i;
        w.basePlane.normal = p.planeNormal;  // Base portal plane for fast access
        w.basePlane.dist = p.planeDist;
        w.sourceWindingIdx = i;
        w.passWindingIdx = -1;
        
        // Copy initial mightsee from flood (use portalbytes16 stride, copy portalbytes of data)
        memcpy(&initialMightsee[i * g_portalbytes16], 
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

    int queueSize = numPortals;
    CUDA_CHECK(cudaMemcpy(h_d_queueSize[0], &queueSize, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_queueSize[1], &ZERO, sizeof(int), cudaMemcpyHostToDevice));
    
    // Upload initial mightsee to pool[0] (use portalbytes16 for alignment)
    CUDA_CHECK(cudaMemcpy(h_d_mightseePool[0], initialMightsee.data(),
               numPortals * g_portalbytes16, cudaMemcpyHostToDevice));
    
    // Upload initial windings to pool[0] (we start with currentQueue=0)
    CUDA_CHECK(cudaMemcpy(h_d_windingPool[0], initialWindings.data(),
               numPortals * sizeof(GPUWinding), cudaMemcpyHostToDevice));
    
    // Initialize allocators (start after initial items)
    // Both mightsee and winding pools start at numPortals since initial data is at 0..numPortals-1
    int mightseeStart = numPortals;
    int windingStart = numPortals;
    CUDA_CHECK(cudaMemcpy(h_d_mightseeAllocator[0], &mightseeStart, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_mightseeAllocator[1], &mightseeStart, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_windingAllocator[0], &windingStart, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_windingAllocator[1], &windingStart, sizeof(int), cudaMemcpyHostToDevice));
    
    // We also need to map batch index to actual portal index for correct flood lookup
    // Create a mapping array
    int* d_portalMapping;
    CUDA_CHECK(cudaMalloc(&d_portalMapping, numPortals * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_portalMapping, portalIndices, numPortals * sizeof(int), cudaMemcpyHostToDevice));
    
    // Allocate portal status array (0 = use flood, 1 = use computed vis)
    if (!h_d_portalStatus) {
        CUDA_CHECK(cudaMalloc(&h_d_portalStatus, g_numPortals * sizeof(int)));
    }
    CUDA_CHECK(cudaMemset(h_d_portalStatus, 0, g_numPortals * sizeof(int)));
    
    // Store initial work items on GPU for epoch resets
    if (g_initialWorkItemsCount < numPortals) {
        if (h_d_initialWorkItems) cudaFree(h_d_initialWorkItems);
        if (h_d_initialMightsee) cudaFree(h_d_initialMightsee);
        if (h_d_initialWindings) cudaFree(h_d_initialWindings);
        
        CUDA_CHECK(cudaMalloc(&h_d_initialWorkItems, numPortals * sizeof(WorkItem)));
        CUDA_CHECK(cudaMalloc(&h_d_initialMightsee, numPortals * g_portalbytes16));
        CUDA_CHECK(cudaMalloc(&h_d_initialWindings, numPortals * sizeof(GPUWinding)));
        g_initialWorkItemsCount = numPortals;
    }
    
    // Copy initial data to persistent storage
    CUDA_CHECK(cudaMemcpy(h_d_initialWorkItems, initialWork.data(),
               numPortals * sizeof(WorkItem), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_initialMightsee, initialMightsee.data(),
               numPortals * g_portalbytes16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_initialWindings, initialWindings.data(),
               numPortals * sizeof(GPUWinding), cudaMemcpyHostToDevice));
    
    // Upload initial work to queue 0
    CUDA_CHECK(cudaMemcpy(h_d_workQueue[0], initialWork.data(),
               numPortals * sizeof(WorkItem), cudaMemcpyHostToDevice));
    // Upload initial mightsee to pool[0] (we start with currentQueue=0)
    CUDA_CHECK(cudaMemcpy(h_d_mightseePool[0], initialMightsee.data(),
               numPortals * g_portalbytes16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h_d_windingPool[0], initialWindings.data(),
               numPortals * sizeof(GPUWinding), cudaMemcpyHostToDevice));
    
    int threadsPerBlock = 128;
    
    //==========================================================================
    // SINGLE BFS PASS - no multi-epoch loop, that's handled by the bridge
    //==========================================================================
    int currentQueue = 0;
    int iteration = 0;
    
    // Initialize pinned queue sizes
    *h_pinnedQueueSize[0] = numPortals;
    *h_pinnedQueueSize[1] = 0;
    
    
    while (iteration < MAX_ITERATIONS) {
        queueSize = *h_pinnedQueueSize[currentQueue];
        
        if (queueSize == 0) break;
        
        // Clear output queue size on device (async)
        *h_pinnedQueueSize[1 - currentQueue] = 0;
        cudaMemcpyAsync(h_d_queueSize[1 - currentQueue], h_pinnedQueueSize[1 - currentQueue],
                        sizeof(int), cudaMemcpyHostToDevice, g_cudaStream);
        
        // Reset OUTPUT mightsee and winding allocators to 0 for pool reuse (double-buffering)
        // Input pool = currentQueue, Output pool = 1 - currentQueue
        cudaMemcpyAsync(h_d_mightseeAllocator[1 - currentQueue], &ZERO,
                        sizeof(int), cudaMemcpyHostToDevice, g_cudaStream);
        cudaMemcpyAsync(h_d_windingAllocator[1 - currentQueue], &ZERO,
                        sizeof(int), cudaMemcpyHostToDevice, g_cudaStream);
        
        // Generation-based geometry count reset (no memset needed!)
        // Use globalEpoch passed from bridge for generation counting
        int currentGeneration = globalEpoch * MAX_ITERATIONS + iteration;
        
        // Get current mightsee pool size for limit checking
        int maxMightseeSlots = g_maxWorkItems;  // Use same limit as work items
        
        // =========== SINGLE-PASS BFS ITERATION ===========
        int numBlocks = (queueSize + threadsPerBlock - 1) / threadsPerBlock;
        
        BFSIterationKernel<<<numBlocks, threadsPerBlock, 0, g_cudaStream>>>(
            h_d_workQueue[currentQueue], queueSize,
            h_d_workQueue[1 - currentQueue], h_d_queueSize[1 - currentQueue],
            h_d_portals, h_d_windingPoints,
            h_d_leafs, h_d_leafPortalIndices,
            h_d_combinedFloodVis, h_d_portalvis,
            h_d_mightseePool[currentQueue],      // Input pool (read from)
            h_d_mightseePool[1 - currentQueue],  // Output pool (write to)
            h_d_windingPool[currentQueue],       // Input winding pool (read from)
            h_d_windingPool[1 - currentQueue],   // Output winding pool (write to)
            h_d_mightseeAllocator[1 - currentQueue],  // Output mightsee pool's allocator
            h_d_windingAllocator[1 - currentQueue],   // Output winding pool's allocator
            h_d_geometryCount,
            currentGeneration,  // Pass generation for geometry counting
            g_numPortals, g_portalbytes, g_portalbytes16,  // Pass both portalbytes
            MAX_GEOMETRIES_PER_PORTAL, maxMightseeSlots, g_maxWorkItems);
        
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            snprintf(g_lastError, sizeof(g_lastError),
                        "BFSIterationKernel launch failed: %s", cudaGetErrorString(err));
            cudaFree(d_portalMapping);
            return false;
        }

        
        // Async copy next queue size
        cudaMemcpyAsync(h_pinnedQueueSize[1 - currentQueue], h_d_queueSize[1 - currentQueue],
                        sizeof(int), cudaMemcpyDeviceToHost, g_cudaStream);
        
        err = cudaStreamSynchronize(g_cudaStream);
        if (err != cudaSuccess) {
            snprintf(g_lastError, sizeof(g_lastError),
                        "BFS iteration failed: %s", cudaGetErrorString(err));
            cudaFree(d_portalMapping);
            return false;
        }
        
        currentQueue = 1 - currentQueue;
        iteration++;
        
        // Check for pool exhaustion - warn but continue
        // Note: After queue swap, (1 - currentQueue) is the pool we just WROTE to
        int mightseeUsed, windingUsed;
        cudaMemcpy(&mightseeUsed, h_d_mightseeAllocator[1 - currentQueue], sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&windingUsed, h_d_windingAllocator[1 - currentQueue], sizeof(int), cudaMemcpyDeviceToHost);
        int nextQueueSize = *h_pinnedQueueSize[currentQueue];
        
        // Warn if pools exceeded (only once per batch)
        static bool warnedExhaustion = false;
        if (!warnedExhaustion && (mightseeUsed > g_maxWorkItems || windingUsed > g_maxWorkItems * 2)) {
            printf("    WARNING: Pool exhaustion at iter %d - mightsee=%d/%d, winding=%d/%d\n",
                    iteration - 1, mightseeUsed, g_maxWorkItems, windingUsed, g_maxWorkItems * 2);
            warnedExhaustion = true;
        }
        
        // Minimal debug output - only first and last iterations
        if (iteration == 1 || nextQueueSize == 0) {
            printf("    Iter %d: queueIn=%d -> queueOut=%d, pools: %d%% / %d%%\n",
                    iteration - 1, queueSize, nextQueueSize,
                    mightseeUsed * 100 / g_maxWorkItems,
                    windingUsed * 100 / (g_maxWorkItems * 2));
        }
    }
    
    // Update combinedFloodVis with computed portalvis (for next batch or epoch)
    for (int i = 0; i < numPortals; i++) {
        int actualPortalIdx = portalIndices[i];
        size_t srcOffset = (size_t)i * g_portalbytes16;
        size_t dstOffset = (size_t)actualPortalIdx * g_portalbytes16;
        cudaMemcpyAsync(
            h_d_combinedFloodVis + dstOffset,
            h_d_portalvis + srcOffset,
            g_portalbytes16,
            cudaMemcpyDeviceToDevice,
            g_cudaStream
        );
    }
    cudaStreamSynchronize(g_cudaStream);
    
    // Download results
    for (int i = 0; i < numPortals; i++) {
        CUDA_CHECK(cudaMemcpy(
            portalvis + (size_t)i * portalbytes,
            h_d_portalvis + (size_t)i * g_portalbytes16,
            portalbytes, cudaMemcpyDeviceToHost));
    }
    
    *outIterations = iteration;
    cudaFree(d_portalMapping);
    return true;
}

