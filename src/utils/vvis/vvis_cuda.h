//=============================================================================
// VVIS CUDA Acceleration Header
// GPU-accelerated portal visibility computation for VVIS
//=============================================================================

#ifndef VVIS_CUDA_H
#define VVIS_CUDA_H

#include "mathlib/vector.h"

//-----------------------------------------------------------------------------
// Global CUDA state
//-----------------------------------------------------------------------------
extern bool g_bUseCUDAVVIS;

//-----------------------------------------------------------------------------
// CUDA Data Structures (must match GPU-side definitions)
//-----------------------------------------------------------------------------

#ifndef __CUDACC__
// CPU-side float3 compatible with CUDA
struct float3 {
    float x, y, z;
};
#endif

#define CUDA_MAX_POINTS_ON_WINDING 12

// Portal structure for GPU processing
struct CUDAPortalGPU {
    float3 planeNormal;     // Portal plane normal
    float planeDist;        // Portal plane distance
    float3 origin;          // Portal center
    float radius;           // Portal bounding radius
    int leaf;               // Destination leaf
    int numPoints;          // Number of winding points
    float3 points[CUDA_MAX_POINTS_ON_WINDING];  // Winding points
};

// Winding structure for GPU clipping operations
struct CUDAWindingGPU {
    int numPoints;
    float3 points[CUDA_MAX_POINTS_ON_WINDING];
};

// Plane structure for GPU
struct CUDAPlaneGPU {
    float3 normal;
    float dist;
};

// Work item for iterative portal flow
struct CUDAPortalFlowWorkItem {
    int portalIndex;        // Base portal being processed
    int leafNum;            // Current leaf
    int depth;              // Recursion depth
    CUDAWindingGPU source;  // Source winding
    CUDAWindingGPU pass;    // Pass winding (may be empty)
    CUDAPlaneGPU portalPlane; // Current portal plane
    // Mightsee bitfield stored separately
};

//-----------------------------------------------------------------------------
// CUDA API Functions
//-----------------------------------------------------------------------------
#ifdef __cplusplus
extern "C" {
#endif

// Initialize CUDA subsystem for VVIS
// Returns true if CUDA is available and initialized
bool VVIS_CUDA_Init();

// Shutdown CUDA subsystem
void VVIS_CUDA_Shutdown();

// Check if CUDA is available
bool VVIS_CUDA_IsAvailable();

//-----------------------------------------------------------------------------
// Phase 1: BasePortalVis GPU acceleration
//-----------------------------------------------------------------------------

// Upload portal data to GPU
// This reads from the global 'portals' array
bool VVIS_CUDA_UploadPortals(int numPortals);

// Run BasePortalVis on GPU
// Computes portalfront for all portals in parallel
void VVIS_CUDA_BasePortalVis(bool useRadius, double visRadiusSq);

// Download portalfront results from GPU back to portal structures
void VVIS_CUDA_DownloadPortalFront();

//-----------------------------------------------------------------------------
// Phase 2: PortalFlow GPU acceleration  
//-----------------------------------------------------------------------------

// Run PortalFlow on GPU using iterative worklist approach
// Computes portalvis for all portals
void VVIS_CUDA_PortalFlow(int numPortals);

// Download portalvis results from GPU
void VVIS_CUDA_DownloadPortalVis();

//-----------------------------------------------------------------------------
// SimpleFlood - runs on CPU (graph traversal, not parallelizable on GPU)
//-----------------------------------------------------------------------------

#ifdef __cplusplus
}
#endif

#endif // VVIS_CUDA_H
