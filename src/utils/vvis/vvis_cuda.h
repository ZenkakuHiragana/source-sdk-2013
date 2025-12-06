//=============================================================================
// VVIS CUDA Acceleration Header
// GPU-accelerated portal visibility computation
//=============================================================================

#ifndef VVIS_CUDA_H
#define VVIS_CUDA_H

#include "mathlib/vector.h"

//-----------------------------------------------------------------------------
// Global CUDA state
//-----------------------------------------------------------------------------
extern bool g_bUseCUDA;

//-----------------------------------------------------------------------------
// CUDA Data Structures (must match GPU-side definitions)
//-----------------------------------------------------------------------------

#ifndef __CUDACC__
// CPU-side float3 compatible with CUDA
struct float3 {
    float x, y, z;
    
    float3() : x(0), y(0), z(0) {}
    float3(float _x, float _y, float _z) : x(_x), y(_y), z(_z) {}
    float3(const Vector& v) : x(v.x), y(v.y), z(v.z) {}
    
    operator Vector() const { return Vector(x, y, z); }
};

inline float3 make_float3(float x, float y, float z) {
    return float3(x, y, z);
}
#endif

//-----------------------------------------------------------------------------
// GPU Portal structure
//-----------------------------------------------------------------------------
struct GPUPortal {
    float3 origin;              // Portal center (for sphere test)
    float radius;               // Bounding sphere radius
    float3 planeNormal;         // Portal plane normal (pointing into neighbor)
    float planeDist;            // Portal plane distance
    int leafNum;                // Target leaf number
    int portalIndex;            // Original portal array index
    int windingStart;           // Start index in winding points array
    int windingNumPoints;       // Number of winding points (max 12)
    int floodOffset;            // Offset into portalflood bitfield array
    int visOffset;              // Offset into portalvis bitfield array
    int frontOffset;            // Offset into portalfront bitfield array
    int nummightsee;            // Bit count for sorting
};

//-----------------------------------------------------------------------------
// GPU Leaf structure - maps leaf to its portals
//-----------------------------------------------------------------------------
struct GPULeaf {
    int portalStart;            // Start index in leaf-portal index array
    int portalCount;            // Number of portals in this leaf
};

//-----------------------------------------------------------------------------
// GPU Stack Entry for iterative portal flow (replaces recursive pstack_t)
//-----------------------------------------------------------------------------
#define GPU_MAX_STACK_DEPTH 256
#define GPU_MAX_WINDING_POINTS 12
#define GPU_WINDING_POOL_SIZE 3  // source, pass, temp per stack level

struct GPUWinding {
    float3 points[GPU_MAX_WINDING_POINTS];
    int numPoints;
};

struct GPUStackEntry {
    int leafNum;                    // Current leaf being processed
    int portalIterator;             // Which portal in leaf we're processing next
    
    // Portal plane for this level
    float3 portalPlaneNormal;
    float portalPlaneDist;
    
    // Source winding for this level
    GPUWinding source;
    
    // Pass winding (the clipped portal winding from previous level)
    GPUWinding pass;
    int hasPass;                    // 0 = no pass winding (first level after base)
    
    // Mightsee bitfield for this level (will be AND-ed as we descend)
    int mightseeOffset;             // Offset into per-thread mightsee pool
};

//-----------------------------------------------------------------------------
// Work item for batch processing
//-----------------------------------------------------------------------------
struct GPUPortalWorkItem {
    int portalIndex;                // Which portal to process PortalFlow on
};

//-----------------------------------------------------------------------------
// Memory size estimation
//-----------------------------------------------------------------------------

// Estimate GPU memory needed for a given number of portals
inline size_t CUDA_VVIS_EstimateMemory(int numPortals, int numLeafs, int portalbytes) {
    size_t portalData = sizeof(GPUPortal) * numPortals * 2;
    size_t leafData = sizeof(GPULeaf) * numLeafs;
    size_t windingData = sizeof(float3) * GPU_MAX_WINDING_POINTS * numPortals * 2;
    size_t bitfieldData = portalbytes * numPortals * 2 * 3; // front, flood, vis
    
    // Per-thread data (assume 1024 threads)
    size_t stackData = sizeof(GPUStackEntry) * GPU_MAX_STACK_DEPTH * 1024;
    size_t mightseeData = portalbytes * GPU_MAX_STACK_DEPTH * 1024;
    
    return portalData + leafData + windingData + bitfieldData + stackData + mightseeData;
}

//-----------------------------------------------------------------------------
// CUDA API Functions
//-----------------------------------------------------------------------------
#ifdef __cplusplus
extern "C" {
#endif

// Initialize CUDA subsystem for VVIS
// Returns true if CUDA is available and initialized
bool CUDA_VVIS_Init();

// Shutdown CUDA subsystem
void CUDA_VVIS_Shutdown();

// Check if CUDA is available and initialized
bool CUDA_VVIS_IsAvailable();

// Upload portal data to GPU
// portals: array of GPUPortal structures
// numPortals: number of portals (g_numportals * 2)
// windings: array of winding points (float3)
// numWindingPoints: total number of winding points
bool CUDA_VVIS_UploadPortals(
    const GPUPortal* portals, int numPortals,
    const float3* windingPoints, int numWindingPoints);

// Upload leaf-portal mapping to GPU
// leafs: array of GPULeaf structures
// numLeafs: number of leafs (portalclusters)
// leafPortalIndices: array of portal indices for each leaf
// numIndices: total number of indices
bool CUDA_VVIS_UploadLeafs(
    const GPULeaf* leafs, int numLeafs,
    const int* leafPortalIndices, int numIndices);

// Upload portalflood bitfields to GPU
// portalflood: array of bitfields (portalbytes * numPortals)
// portalbytes: size of each bitfield
// numPortals: number of portals
bool CUDA_VVIS_UploadFlood(
    const unsigned char* portalflood,
    int portalbytes, int numPortals);

// Process BasePortalVis on GPU (first pass)
// This computes portalfront and portalflood for all portals
bool CUDA_VVIS_BasePortalVis();

// Process PortalFlow on GPU for a batch of portals
// workItems: array of portal indices to process
// numWorkItems: number of portals to process
// portalvis: output buffer for visibility bitfields
bool CUDA_VVIS_PortalFlowBatch(
    const GPUPortalWorkItem* workItems, int numWorkItems,
    unsigned char* portalvis);

// Process all portals using GPU
// This is the main entry point that handles batching internally
bool CUDA_VVIS_ProcessAllPortals();

// Download computed portalvis results
bool CUDA_VVIS_DownloadResults(unsigned char* portalvis, int portalbytes, int numPortals);

// Get last CUDA error message
const char* CUDA_VVIS_GetLastError();

#ifdef __cplusplus
}
#endif

//-----------------------------------------------------------------------------
// Helper functions for data conversion
//-----------------------------------------------------------------------------

// Convert CPU portal_t to GPUPortal
void VVIS_ConvertPortalToGPU(
    const struct portal_t* cpuPortal,
    int portalIndex,
    int windingStartIndex,
    int floodByteOffset,
    int visOffset,
    int frontOffset,
    GPUPortal* gpuPortal);

// Prepare all data for GPU upload
bool VVIS_PrepareGPUData();

#endif // VVIS_CUDA_H
