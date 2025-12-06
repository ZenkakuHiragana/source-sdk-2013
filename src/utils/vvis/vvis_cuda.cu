//=============================================================================
// VVIS CUDA Kernel Implementation
// GPU-accelerated portal visibility computation
//=============================================================================

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cstring>

//-----------------------------------------------------------------------------
// Include GPU structures (CPU-compatible header)
//-----------------------------------------------------------------------------
// Re-define structures for CUDA compilation
#define GPU_MAX_STACK_DEPTH 256
#define GPU_MAX_WINDING_POINTS 12
#define ON_VIS_EPSILON 0.015625f

// Side classifications
#define SIDE_FRONT 0
#define SIDE_BACK 1
#define SIDE_ON 2

//-----------------------------------------------------------------------------
// GPU Data Structures (must match vvis_cuda.h)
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

struct GPUStackEntry {
    int leafNum;
    int portalIterator;
    GPUPlane portalPlane;
    GPUWinding source;
    GPUWinding pass;
    int hasPass;
};

//-----------------------------------------------------------------------------
// GPU Global Memory Pointers
//-----------------------------------------------------------------------------
__device__ GPUPortal* d_portals = nullptr;
__device__ float3* d_windingPoints = nullptr;
__device__ GPULeaf* d_leafs = nullptr;
__device__ int* d_leafPortalIndices = nullptr;
__device__ unsigned char* d_portalfront = nullptr;
__device__ unsigned char* d_portalflood = nullptr;
__device__ unsigned char* d_portalvis = nullptr;

// Host-side pointers
static GPUPortal* h_d_portals = nullptr;
static float3* h_d_windingPoints = nullptr;
static GPULeaf* h_d_leafs = nullptr;
static int* h_d_leafPortalIndices = nullptr;
static unsigned char* h_d_portalfront = nullptr;
static unsigned char* h_d_portalflood = nullptr;
static unsigned char* h_d_portalvis = nullptr;

static int g_numPortals = 0;
static int g_numLeafs = 0;
static int g_portalbytes = 0;
static int g_portallongs = 0;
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

#define CUDA_CHECK_VOID(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            snprintf(g_lastError, sizeof(g_lastError), \
                "CUDA error in %s: %s", #call, cudaGetErrorString(err)); \
            return; \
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

__device__ __forceinline__ float3 normalize(float3 v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len > 0.0f) {
        float invLen = 1.0f / len;
        return make_float3(v.x * invLen, v.y * invLen, v.z * invLen);
    }
    return v;
}

__device__ __forceinline__ float length(float3 v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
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

//-----------------------------------------------------------------------------
// Bit manipulation (device)
//-----------------------------------------------------------------------------
__device__ __forceinline__ bool CheckBitDevice(const unsigned char* bits, int bitNum) {
    return (bits[bitNum >> 3] & (1 << (bitNum & 7))) != 0;
}

__device__ __forceinline__ void SetBitDevice(unsigned char* bits, int bitNum) {
    atomicOr((unsigned int*)&bits[bitNum >> 3], 1 << (bitNum & 7));
}

__device__ __forceinline__ void SetBitNonAtomic(unsigned char* bits, int bitNum) {
    bits[bitNum >> 3] |= (1 << (bitNum & 7));
}

//-----------------------------------------------------------------------------
// Load winding from global memory
//-----------------------------------------------------------------------------
__device__ void LoadWinding(GPUWinding* winding, const GPUPortal* portal,
                            const float3* windingPoints) {
    winding->numPoints = portal->windingNumPoints;
    for (int i = 0; i < portal->windingNumPoints && i < GPU_MAX_WINDING_POINTS; i++) {
        winding->points[i] = windingPoints[portal->windingStart + i];
    }
}

//-----------------------------------------------------------------------------
// ChopWinding - GPU version
// Clips winding to the front side of the plane
// Returns true if winding is valid after clipping
//-----------------------------------------------------------------------------
__device__ bool ChopWindingDevice(GPUWinding* in, const GPUPlane* split, GPUWinding* out) {
    float dists[GPU_MAX_WINDING_POINTS + 1];
    int sides[GPU_MAX_WINDING_POINTS + 1];
    int counts[3] = {0, 0, 0};
    
    // Classify each point
    for (int i = 0; i < in->numPoints; i++) {
        float d = dot(in->points[i], split->normal) - split->dist;
        dists[i] = d;
        
        if (d > ON_VIS_EPSILON) {
            sides[i] = SIDE_FRONT;
        } else if (d < -ON_VIS_EPSILON) {
            sides[i] = SIDE_BACK;
        } else {
            sides[i] = SIDE_ON;
        }
        counts[sides[i]]++;
    }
    
    // All on front or on the plane - keep original
    if (counts[SIDE_BACK] == 0) {
        *out = *in;
        return true;
    }
    
    // All on back - completely clipped away
    if (counts[SIDE_FRONT] == 0) {
        out->numPoints = 0;
        return false;
    }
    
    // Need to clip
    sides[in->numPoints] = sides[0];
    dists[in->numPoints] = dists[0];
    
    out->numPoints = 0;
    
    for (int i = 0; i < in->numPoints; i++) {
        float3 p1 = in->points[i];
        
        if (out->numPoints >= GPU_MAX_WINDING_POINTS) {
            // Can't add more points, return original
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
        
        // Generate split point
        float3 p2 = in->points[(i + 1) % in->numPoints];
        float frac = dists[i] / (dists[i] - dists[i + 1]);
        
        float3 mid;
        for (int j = 0; j < 3; j++) {
            float* midPtr = (j == 0) ? &mid.x : (j == 1) ? &mid.y : &mid.z;
            const float* normPtr = (j == 0) ? &split->normal.x : (j == 1) ? &split->normal.y : &split->normal.z;
            float* p1Ptr = (j == 0) ? &p1.x : (j == 1) ? &p1.y : &p1.z;
            float* p2Ptr = (j == 0) ? &p2.x : (j == 1) ? &p2.y : &p2.z;
            
            if (*normPtr == 1.0f) {
                *midPtr = split->dist;
            } else if (*normPtr == -1.0f) {
                *midPtr = -split->dist;
            } else {
                *midPtr = *p1Ptr + frac * (*p2Ptr - *p1Ptr);
            }
        }
        
        out->points[out->numPoints++] = mid;
    }
    
    return out->numPoints >= 3;
}

//-----------------------------------------------------------------------------
// ClipToSeparators - GPU version
// Generates separating planes from source and pass, clips target
//-----------------------------------------------------------------------------
__device__ bool ClipToSeparatorsDevice(
    const GPUWinding* source,
    const GPUWinding* pass, 
    GPUWinding* target,
    bool flipclip)
{
    GPUWinding tempIn, tempOut;
    tempIn = *target;
    
    for (int i = 0; i < source->numPoints; i++) {
        int l = (i + 1) % source->numPoints;
        float3 v1 = source->points[l] - source->points[i];
        
        for (int j = 0; j < pass->numPoints; j++) {
            float3 v2 = pass->points[j] - source->points[i];
            
            // Compute plane normal via cross product
            float3 normal = cross(v1, v2);
            float lenSq = normal.x * normal.x + normal.y * normal.y + normal.z * normal.z;
            
            if (lenSq < ON_VIS_EPSILON) {
                continue;  // Degenerate plane
            }
            
            float invLen = rsqrtf(lenSq);
            normal.x *= invLen;
            normal.y *= invLen;
            normal.z *= invLen;
            
            float dist = dot(pass->points[j], normal);
            
            // Find which side source is on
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
            
            if (!foundSide) {
                continue;  // Planar with source
            }
            
            // Flip normal if needed
            if (fliptest) {
                normal = -normal;
                dist = -dist;
            }
            
            // Check that all pass points are on positive side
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
            
            if (!validSeparator || frontCount == 0) {
                continue;
            }
            
            // Flip for back side if needed
            if (flipclip) {
                normal = -normal;
                dist = -dist;
            }
            
            // Clip target by this separator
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
// BasePortalVis Kernel
// Computes portalfront and initiates portalflood for each portal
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
    
    // Get output location
    unsigned char* myFront = portalfront + portalnum * portalbytes;
    
    // Test against all other portals
    for (int j = 0; j < numPortals; j++) {
        if (j == portalnum) continue;
        
        GPUPortal* tp = &portals[j];
        
        // Check if any point of tp's winding is in front of p's plane
        bool anyFront = false;
        for (int k = 0; k < tp->windingNumPoints && !anyFront; k++) {
            float3 point = windingPoints[tp->windingStart + k];
            float d = dot(point, p->planeNormal) - p->planeDist;
            if (d > ON_VIS_EPSILON) {
                anyFront = true;
            }
        }
        if (!anyFront) continue;
        
        // Check if any point of p's winding is behind tp's plane
        bool anyBehind = false;
        for (int k = 0; k < p->windingNumPoints && !anyBehind; k++) {
            float3 point = windingPoints[p->windingStart + k];
            float d = dot(point, tp->planeNormal) - tp->planeDist;
            if (d < -ON_VIS_EPSILON) {
                anyBehind = true;
            }
        }
        if (!anyBehind) continue;
        
        // This portal can potentially see portal j
        SetBitNonAtomic(myFront, j);
    }
}

//-----------------------------------------------------------------------------
// SimpleFlood Kernel - recursive flood fill (iterative on GPU)
// Called after BasePortalVis to compute portalflood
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
    
    // Use a simple BFS with a stack
    int stack[GPU_MAX_STACK_DEPTH];
    int stackTop = 0;
    
    // Start from the portal's target leaf
    stack[stackTop++] = srcPortal->leafNum;
    
    while (stackTop > 0 && stackTop < GPU_MAX_STACK_DEPTH) {
        int leafNum = stack[--stackTop];
        GPULeaf* leaf = &leafs[leafNum];
        
        // Check all portals in this leaf
        for (int i = 0; i < leaf->portalCount; i++) {
            int pnum = leafPortalIndices[leaf->portalStart + i];
            
            // Must be in portalfront
            if (!CheckBitDevice(myFront, pnum)) {
                continue;
            }
            
            // Already flooded?
            if (CheckBitDevice(myFlood, pnum)) {
                continue;
            }
            
            // Mark as flooded
            SetBitNonAtomic(myFlood, pnum);
            
            // Add target leaf to stack
            if (stackTop < GPU_MAX_STACK_DEPTH) {
                stack[stackTop++] = portals[pnum].leafNum;
            }
        }
    }
}

//-----------------------------------------------------------------------------
// PortalFlow Kernel - iterative implementation
// This is the main visibility computation
//-----------------------------------------------------------------------------
__global__ void PortalFlowKernel(
    GPUPortal* portals,
    float3* windingPoints,
    GPULeaf* leafs,
    int* leafPortalIndices,
    unsigned char* portalflood,
    unsigned char* portalvis,
    int* workItems,
    int numWorkItems,
    int numPortals,
    int portalbytes,
    int portallongs)
{
    int workIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (workIdx >= numWorkItems) return;
    
    int basePortalNum = workItems[workIdx];
    GPUPortal* basePortal = &portals[basePortalNum];
    
    // Output portalvis for this portal
    unsigned char* myVis = portalvis + workIdx * portalbytes;
    
    // Base portal's mightsee (from flood)
    unsigned char* baseFlood = portalflood + basePortalNum * portalbytes;
    
    // Thread-local stack
    GPUStackEntry stack[GPU_MAX_STACK_DEPTH];
    int stackTop = 0;
    
    // Thread-local mightsee arrays (one per stack level, simplified to just current)
    // For memory efficiency, we'll use a simplified approach
    unsigned char mightsee[1024];  // Supports up to 8192 portals
    
    // Initialize with base portal's flood
    for (int i = 0; i < portalbytes && i < 1024; i++) {
        mightsee[i] = baseFlood[i];
    }
    
    // Initialize first stack entry
    GPUStackEntry* entry = &stack[0];
    entry->leafNum = basePortal->leafNum;
    entry->portalIterator = 0;
    entry->portalPlane.normal = basePortal->planeNormal;
    entry->portalPlane.dist = basePortal->planeDist;
    LoadWinding(&entry->source, basePortal, windingPoints);
    entry->hasPass = 0;
    stackTop = 1;
    
    // Iterative portal flow
    while (stackTop > 0) {
        entry = &stack[stackTop - 1];
        GPULeaf* leaf = &leafs[entry->leafNum];
        
        // Find next portal to process
        bool foundPortal = false;
        while (entry->portalIterator < leaf->portalCount) {
            int pnum = leafPortalIndices[leaf->portalStart + entry->portalIterator];
            entry->portalIterator++;
            
            // Check if we might see this portal
            if (!CheckBitDevice(mightsee, pnum)) {
                continue;
            }
            
            GPUPortal* p = &portals[pnum];
            
            // Get flooding info for this portal
            unsigned char* pFlood = portalflood + pnum * portalbytes;
            
            // Check if this portal can see anything new
            bool hasMore = false;
            for (int j = 0; j < portallongs && !hasMore; j++) {
                unsigned long* mightPtr = (unsigned long*)&mightsee[j * sizeof(long)];
                unsigned long* floodPtr = (unsigned long*)&pFlood[j * sizeof(long)];
                unsigned long* visPtr = (unsigned long*)&myVis[j * sizeof(long)];
                
                unsigned long newMight = (*mightPtr) & (*floodPtr);
                if (newMight & ~(*visPtr)) {
                    hasMore = true;
                }
            }
            
            if (!hasMore && CheckBitDevice(myVis, pnum)) {
                continue;
            }
            
            // Sphere test against base portal plane
            float d = dot(p->origin, stack[0].portalPlane.normal) - stack[0].portalPlane.dist;
            if (d < -p->radius) {
                continue;
            }
            
            // Get pass winding (portal's winding, potentially clipped)
            GPUWinding passWinding;
            LoadWinding(&passWinding, p, windingPoints);
            
            if (d <= p->radius) {
                // Need to clip portal winding against base plane
                GPUWinding clipped;
                if (!ChopWindingDevice(&passWinding, &stack[0].portalPlane, &clipped)) {
                    continue;
                }
                passWinding = clipped;
            }
            
            // Sphere test against current portal plane (for source)
            d = dot(basePortal->origin, p->planeNormal) - p->planeDist;
            if (d > basePortal->radius) {
                continue;
            }
            
            // Get source winding (potentially clipped)
            GPUWinding sourceWinding = entry->source;
            
            if (d >= -basePortal->radius) {
                // Clip source against back plane
                GPUPlane backPlane;
                backPlane.normal = -p->planeNormal;
                backPlane.dist = -p->planeDist;
                
                GPUWinding clipped;
                if (!ChopWindingDevice(&sourceWinding, &backPlane, &clipped)) {
                    continue;
                }
                sourceWinding = clipped;
            }
            
            // If we have a pass winding from previous level, clip through separators
            if (entry->hasPass) {
                GPUWinding temp = passWinding;
                if (!ClipToSeparatorsDevice(&sourceWinding, &entry->pass, &temp, false)) {
                    continue;
                }
                passWinding = temp;
                
                temp = passWinding;
                if (!ClipToSeparatorsDevice(&entry->pass, &sourceWinding, &temp, true)) {
                    continue;
                }
                passWinding = temp;
            }
            
            // Mark portal as visible
            SetBitNonAtomic(myVis, pnum);
            
            // Push new stack entry if there's room
            if (stackTop < GPU_MAX_STACK_DEPTH) {
                GPUStackEntry* newEntry = &stack[stackTop];
                newEntry->leafNum = p->leafNum;
                newEntry->portalIterator = 0;
                newEntry->portalPlane.normal = p->planeNormal;
                newEntry->portalPlane.dist = p->planeDist;
                newEntry->source = sourceWinding;
                newEntry->pass = passWinding;
                newEntry->hasPass = 1;
                
                stackTop++;
                foundPortal = true;
                break;
            }
        }
        
        // If no more portals in this leaf, pop the stack
        if (!foundPortal) {
            stackTop--;
        }
    }
}

//-----------------------------------------------------------------------------
// CUDA API Implementation
//-----------------------------------------------------------------------------
extern "C" bool CUDA_GPU_Init() {
    if (g_cudaInitialized) {
        return true;
    }
    
    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0) {
        snprintf(g_lastError, sizeof(g_lastError), "No CUDA devices found");
        return false;
    }
    
    // Select first device
    CUDA_CHECK(cudaSetDevice(0));
    
    // Print device info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("VVIS CUDA: Using %s (%.1f GB VRAM)\n", 
           prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    
    g_cudaInitialized = true;
    return true;
}

extern "C" void CUDA_GPU_Shutdown() {
    if (!g_cudaInitialized) return;
    
    // Free all GPU memory
    if (h_d_portals) cudaFree(h_d_portals);
    if (h_d_windingPoints) cudaFree(h_d_windingPoints);
    if (h_d_leafs) cudaFree(h_d_leafs);
    if (h_d_leafPortalIndices) cudaFree(h_d_leafPortalIndices);
    if (h_d_portalfront) cudaFree(h_d_portalfront);
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    if (h_d_portalvis) cudaFree(h_d_portalvis);
    
    h_d_portals = nullptr;
    h_d_windingPoints = nullptr;
    h_d_leafs = nullptr;
    h_d_leafPortalIndices = nullptr;
    h_d_portalfront = nullptr;
    h_d_portalflood = nullptr;
    h_d_portalvis = nullptr;
    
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
    
    // Free existing
    if (h_d_portals) cudaFree(h_d_portals);
    if (h_d_windingPoints) cudaFree(h_d_windingPoints);
    
    // Allocate and copy portals
    size_t portalSize = sizeof(GPUPortal) * numPortals;
    CUDA_CHECK(cudaMalloc(&h_d_portals, portalSize));
    CUDA_CHECK(cudaMemcpy(h_d_portals, portals, portalSize, cudaMemcpyHostToDevice));
    
    // Allocate and copy winding points
    size_t windingSize = sizeof(float3) * numWindingPoints;
    CUDA_CHECK(cudaMalloc(&h_d_windingPoints, windingSize));
    CUDA_CHECK(cudaMemcpy(h_d_windingPoints, windingPoints, windingSize, cudaMemcpyHostToDevice));
    
    printf("VVIS CUDA: Uploaded %d portals, %d winding points\n", numPortals, numWindingPoints);
    return true;
}

extern "C" bool CUDA_GPU_UploadLeafs(
    const GPULeaf* leafs, int numLeafs,
    const int* leafPortalIndices, int numIndices)
{
    if (!g_cudaInitialized) return false;
    
    g_numLeafs = numLeafs;
    
    // Free existing
    if (h_d_leafs) cudaFree(h_d_leafs);
    if (h_d_leafPortalIndices) cudaFree(h_d_leafPortalIndices);
    
    // Allocate and copy leafs
    size_t leafSize = sizeof(GPULeaf) * numLeafs;
    CUDA_CHECK(cudaMalloc(&h_d_leafs, leafSize));
    CUDA_CHECK(cudaMemcpy(h_d_leafs, leafs, leafSize, cudaMemcpyHostToDevice));
    
    // Allocate and copy indices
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
    g_portallongs = portalbytes / sizeof(long);
    
    // Free existing
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    
    // Allocate and copy
    size_t size = portalbytes * numPortals;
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
    g_portallongs = portalbytes / sizeof(long);
    
    // Allocate GPU buffers
    size_t size = portalbytes * numPortals;
    
    if (h_d_portalfront) cudaFree(h_d_portalfront);
    if (h_d_portalflood) cudaFree(h_d_portalflood);
    
    CUDA_CHECK(cudaMalloc(&h_d_portalfront, size));
    CUDA_CHECK(cudaMalloc(&h_d_portalflood, size));
    
    CUDA_CHECK(cudaMemset(h_d_portalfront, 0, size));
    CUDA_CHECK(cudaMemset(h_d_portalflood, 0, size));
    
    // Launch BasePortalVis kernel
    int threadsPerBlock = 256;
    int numBlocks = (numPortals + threadsPerBlock - 1) / threadsPerBlock;
    
    BasePortalVisKernel<<<numBlocks, threadsPerBlock>>>(
        h_d_portals, h_d_windingPoints,
        h_d_portalfront, h_d_portalflood,
        numPortals, portalbytes);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Launch SimpleFlood kernel
    SimpleFloodKernel<<<numBlocks, threadsPerBlock>>>(
        h_d_portals, h_d_leafs, h_d_leafPortalIndices,
        h_d_portalfront, h_d_portalflood,
        numPortals, portalbytes);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(portalfront, h_d_portalfront, size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(portalflood, h_d_portalflood, size, cudaMemcpyDeviceToHost));
    
    return true;
}

extern "C" bool CUDA_GPU_PortalFlowBatch(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes)
{
    if (!g_cudaInitialized) return false;
    
    // Allocate work items on GPU
    int* d_workItems;
    size_t workSize = sizeof(int) * numPortals;
    CUDA_CHECK(cudaMalloc(&d_workItems, workSize));
    CUDA_CHECK(cudaMemcpy(d_workItems, portalIndices, workSize, cudaMemcpyHostToDevice));
    
    // Allocate output buffer
    size_t visSize = portalbytes * numPortals;
    if (h_d_portalvis) cudaFree(h_d_portalvis);
    CUDA_CHECK(cudaMalloc(&h_d_portalvis, visSize));
    CUDA_CHECK(cudaMemset(h_d_portalvis, 0, visSize));
    
    // Launch PortalFlow kernel
    // Use fewer threads due to high register/stack usage
    int threadsPerBlock = 64;
    int numBlocks = (numPortals + threadsPerBlock - 1) / threadsPerBlock;
    
    PortalFlowKernel<<<numBlocks, threadsPerBlock>>>(
        h_d_portals, h_d_windingPoints,
        h_d_leafs, h_d_leafPortalIndices,
        h_d_portalflood, h_d_portalvis,
        d_workItems, numPortals,
        g_numPortals, portalbytes, g_portallongs);
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        snprintf(g_lastError, sizeof(g_lastError), 
                 "PortalFlow kernel launch failed: %s", cudaGetErrorString(err));
        cudaFree(d_workItems);
        return false;
    }
    
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        snprintf(g_lastError, sizeof(g_lastError),
                 "PortalFlow kernel execution failed: %s", cudaGetErrorString(err));
        cudaFree(d_workItems);
        return false;
    }
    
    // Copy results back
    CUDA_CHECK(cudaMemcpy(portalvis, h_d_portalvis, visSize, cudaMemcpyDeviceToHost));
    
    cudaFree(d_workItems);
    return true;
}
