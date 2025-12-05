//========= Copyright Valve Corporation, All rights reserved. ============//
//
// Purpose: CUDA-accelerated ray tracing for VRAD
//
//=============================================================================//

#ifndef VRAD_CUDA_H
#define VRAD_CUDA_H

#ifdef _WIN32
#pragma once
#endif

#include <stdint.h>
#include "mathlib/anorms.h"

// Forward declarations for CUDA types when not in CUDA compilation
#ifndef __CUDACC__
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
#endif

//-----------------------------------------------------------------------------
// GPU-side data structures (must match CPU structures for data transfer)
//-----------------------------------------------------------------------------

// Matches TriIntersectData_t layout from raytrace.h
struct CUDATriangle
{
    // Plane equation (16 bytes)
    float nx, ny, nz;
    float d;
    
    // Triangle ID (4 bytes)
    int32_t triangleID;
    
    // Projected edge equations for barycentric coords (24 bytes)
    float projectedEdgeEquations[6];
    
    // Coordinate selection for 2D projection (2 bytes)
    uint8_t coordSelect0;
    uint8_t coordSelect1;
    
    // Flags (2 bytes)
    uint8_t flags;
    uint8_t padding;
};

// Matches CacheOptimizedKDNode layout from raytrace.h
struct CUDAKDNode
{
    int32_t children;           // Child index or leaf data
    float splittingPlaneValue;  // Split plane position
};

// Ray for batch processing
struct CUDARay
{
    float3 origin;
    float3 direction;
    float tMin;
    float tMax;
    int32_t skipId;             // Triangle ID to skip (-1 for none)
    int32_t padding;
};

// Result of ray trace
struct CUDARayResult
{
    int32_t hitId;              // -1 = no hit, otherwise triangle index
    float hitDistance;
    float3 surfaceNormal;
    float padding;
};

// Bounding box for scene
struct CUDABounds
{
    float3 minBound;
    float3 maxBound;
};

//-----------------------------------------------------------------------------
// CUDA ray tracing API
//-----------------------------------------------------------------------------

#ifdef __cplusplus
extern "C" {
#endif

// Check if CUDA is available
bool CUDA_IsAvailable();

// Initialize CUDA ray tracing with scene data
// Returns true on success
bool CUDA_Init(
    const CUDATriangle* triangles,
    int numTriangles,
    const CUDAKDNode* kdNodes,
    int numNodes,
    const int32_t* triangleIndexList,
    int numTriangleIndices,
    const CUDABounds* bounds
);

// Shutdown CUDA and free GPU memory
void CUDA_Shutdown();

// Trace a batch of rays
// rays: input array of rays
// results: output array of results (must be pre-allocated)
// numRays: number of rays to trace
void CUDA_TraceRays(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays
);

// Asynchronous ray tracing (returns immediately)
// Call CUDA_SyncRays() to wait for completion
void CUDA_TraceRaysAsync(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays
);

// Wait for async ray tracing to complete
void CUDA_SyncRays();

// Get performance statistics
struct CUDAStats
{
    uint64_t totalRaysTraced;
    uint64_t totalKernelTimeMs;
    uint64_t totalTransferTimeMs;
};

void CUDA_GetStats(CUDAStats* stats);
void CUDA_ResetStats();

#ifdef __cplusplus
}
#endif

//-----------------------------------------------------------------------------
// Global flag for CUDA usage (defined in vrad_cuda_bridge.cpp)
//-----------------------------------------------------------------------------
extern bool g_bUseCUDA;

//-----------------------------------------------------------------------------
// Bridge functions (C++ only)
//-----------------------------------------------------------------------------
#ifdef __cplusplus

// Forward declaration
class RayTracingEnvironment;

// Initialize CUDA from VRAD's RayTracingEnvironment
bool CUDA_InitFromRayTracingEnvironment(const RayTracingEnvironment& env);

// Shutdown the CUDA bridge
void CUDA_ShutdownBridge();

//-----------------------------------------------------------------------------
// Ray batching functions for TestLine optimization
// These queue rays for batch processing instead of immediate execution
// NOTE: Only available in C++ mode, not in CUDA kernel code
//-----------------------------------------------------------------------------

#ifndef __CUDACC__
// Forward declarations for SIMD types (only valid outside CUDA compilation)
class FourVectors;

// Queue 4 rays for batch processing (does NOT execute immediately)
// Call CUDA_FlushTestLines() to execute the queued rays
void CUDA_QueueTestLine(
    const FourVectors& start,
    const FourVectors& stop,
    fltx4* pFractionVisible,
    int staticPropIndexToIgnore);

// Execute all queued rays and write results to output pointers
void CUDA_FlushTestLines();

// Get the current number of queued rays (thread-local)
int CUDA_GetQueuedRayCount();

// Batched spherical sampling for ComputeAmbientFromSphericalSamples
// Traces NUMVERTEXNORMALS (162) rays in one GPU batch
// hitFractions: output array of NUMVERTEXNORMALS floats (0.0-1.0, 1.0 = no hit)
// hitTriangles: optional output array of triangle IDs (-1 if no hit)
void CUDA_BatchTraceSphericalSamples(
    const Vector& vStart,
    float extent,
    float* hitFractions,
    int* hitTriangles = nullptr);

// Full batch ambient lighting computation - traces rays and computes lightmap colors
// This is the optimized replacement for calling CalcRayAmbientLighting per-ray
// radcolor: output array of NUMVERTEXNORMALS vectors with final lighting colors
void CUDA_BatchComputeAmbientLighting(
    int iThread,
    const Vector& vStart,
    float extent,
    float tanTheta,
    Vector radcolor[NUMVERTEXNORMALS]);

//-----------------------------------------------------------------------------
// Mega-batch system for leaf ambient lighting
// Aggregates rays across multiple leaves before flushing to GPU
//-----------------------------------------------------------------------------

// Initialize the mega-batch system (call before threaded computation)
void CUDA_InitLeafAmbientMegaBatch(int numLeaves);

// Queue a leaf's ambient rays to the mega-batch (called from worker threads)
// Returns a work ID for later result retrieval
int CUDA_QueueLeafAmbientWork(
    int iThread,
    int leafID,
    const Vector& vStart,
    float extent,
    float tanTheta);

// Execute all queued rays on GPU and compute lighting (call after all work is queued)
void CUDA_FlushLeafAmbientMegaBatch();

// Get the computed radcolor results for a work ID
void CUDA_GetLeafAmbientResult(int workID, Vector radcolor[NUMVERTEXNORMALS]);

// Shutdown the mega-batch system
void CUDA_ShutdownLeafAmbientMegaBatch();

//-----------------------------------------------------------------------------
// BuildFacelights GPU batch system
// Collects visibility rays from ALL faces, executes in single GPU batch,
// then distributes results for lighting computation
//-----------------------------------------------------------------------------

// Work item structure for tracking visibility ray context
struct FacelightRayWorkItem
{
    int faceIdx;           // Face this ray belongs to
    int sampleGroupIdx;    // Sample group within face (0-based, groups of 4)
    int lightIdx;          // Index in activelights linked list (for result lookup)
    int rayStartIdx;       // Starting index in mega-batch rays array
    int numRays;           // Number of rays (1-4, last group may have fewer)
};

// Initialize facelights batch system (call before ray collection)
// numFaces: total number of faces to process
// estimatedRaysPerFace: rough estimate for memory pre-allocation
void CUDA_InitFacelightsBatch(int numFaces, int estimatedRaysPerFace);

// Queue visibility rays for a light-sample-group pair
// Returns work ID for result retrieval
// samplePositions: 4 sample positions (packed FourVectors style)
// lightOrigin: light source position
// rayLengths: distance from sample to light (4 floats)
int CUDA_QueueFacelightVisibilityRays(
    int faceIdx,
    int sampleGroupIdx,
    int lightIdx,
    const float samplePosX[4],
    const float samplePosY[4],
    const float samplePosZ[4],
    const float lightOriginX,
    const float lightOriginY,
    const float lightOriginZ,
    const float rayLengths[4],
    int numValidRays,
    int skipId);

// Execute all queued visibility rays on GPU
// This is the main GPU call - all rays traced in one batch
void CUDA_FlushFacelightsRays();

// Get visibility results for a work item
// pFractionVisible: output array of 4 floats (0.0 = occluded, 1.0 = visible)
void CUDA_GetFacelightVisibility(int workId, float pFractionVisible[4]);

// Look up pre-computed visibility by face/sampleGroup/light index
// Returns true if visibility cache hit, false if should fall back to CPU
// This is the key function for Phase 3 to use GPU results
bool CUDA_LookupFacelightVisibility(
    int faceIdx,
    int sampleGroupIdx,
    int lightIdx,
    float pFractionVisible[4]);

// Check if facelights batch results are available for lookup
bool CUDA_HasFacelightResults();

// Thread-local context for Phase 3 visibility lookups
// Set before calling GatherSampleLightSSE, used by TestLine to look up cached visibility
void CUDA_SetFacelightContext(int faceIdx, int sampleGroupIdx, int lightIdx);
void CUDA_ClearFacelightContext();

// Get cached visibility for TestLine replacement (uses thread-local context)
// Returns true if visibility was found in cache, false to fall back to CPU
bool CUDA_GetCachedVisibility(fltx4* pFractionVisible);

// Get statistics about the batch
int CUDA_GetFacelightsTotalRayCount();
int CUDA_GetFacelightsWorkItemCount();

// Shutdown facelights batch system
void CUDA_ShutdownFacelightsBatch();

#endif // __CUDACC__

//-----------------------------------------------------------------------------
// Helper class for batch ray accumulation (C++ only)
//-----------------------------------------------------------------------------
class CRayBatch
{
public:
    CRayBatch(int maxRays = 65536);
    ~CRayBatch();
    
    // Add a ray to the batch
    // Returns the index where results will be stored
    int AddRay(const float3& origin, const float3& direction, 
               float tMin, float tMax, int skipId = -1);
    
    // Execute all queued rays on GPU
    void Execute();
    
    // Get result for a specific ray index
    const CUDARayResult& GetResult(int index) const;
    
    // Clear the batch for reuse
    void Clear();
    
    // Get current ray count
    int GetRayCount() const { return m_numRays; }
    
    // Check if batch is full
    bool IsFull() const { return m_numRays >= m_maxRays; }

private:
    CUDARay* m_rays;
    CUDARayResult* m_results;
    int m_maxRays;
    int m_numRays;
};

//-----------------------------------------------------------------------------
// Thread-local ray batch for VRAD integration
//-----------------------------------------------------------------------------

// Get thread-local ray batch
CRayBatch* CUDA_GetThreadRayBatch(int threadId);

// Flush all thread batches (call at sync points)
void CUDA_FlushAllBatches();

#endif // __cplusplus

#endif // VRAD_CUDA_H
