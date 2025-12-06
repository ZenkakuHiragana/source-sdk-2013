//=============================================================================
// VRAD CUDA Acceleration Header
// GPU-accelerated ray tracing and lighting for VRAD
//=============================================================================

#ifndef VRAD_CUDA_H
#define VRAD_CUDA_H

#include "mathlib/vector.h"
#include "mathlib/ssemath.h"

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
};
#endif

// Triangle for GPU ray tracing
struct CUDATriangle {
    float3 v0, v1, v2;      // Vertices
    float3 normal;           // Face normal
    int materialIndex;       // Material/texture index
    int flags;               // Surface flags
};

// KD-tree node for GPU traversal
struct CUDAKDNode {
    float3 boundsMin;
    float3 boundsMax;
    int leftChild;           // -1 if leaf
    int rightChild;          // -1 if leaf
    int triangleStart;       // First triangle index (for leaves)
    int triangleCount;       // Number of triangles (for leaves)
};

// Ray structure for GPU tracing
struct CUDARay {
    float3 origin;
    float3 direction;
    float tMin;
    float tMax;
    int skipId;              // Triangle to skip (for self-intersection)
    int padding;
};

// Ray tracing result
struct CUDARayResult {
    float hitDistance;
    int hitId;               // Triangle index, -1 if no hit
    float hitU, hitV;        // Barycentric coordinates
};

//-----------------------------------------------------------------------------
// Light structure for GPU
//-----------------------------------------------------------------------------
struct CUDALight {
    float3 origin;
    float3 intensity;        // RGB color * brightness
    int type;                // emit_point, emit_surface, emit_spotlight
    float falloffStart;
    float falloffEnd;
    float stopdot;           // Spotlight inner cone
    float stopdot2;          // Spotlight outer cone
    float3 normal;           // Direction for spotlights
    int facenum;             // Source face (-1 for point lights)
};

//-----------------------------------------------------------------------------
// Sample structure for GPU lighting
//-----------------------------------------------------------------------------
struct CUDASample {
    float3 position;
    float3 normal;
    int faceIndex;
    int sampleIndex;
};

//-----------------------------------------------------------------------------
// Lighting output structure
//-----------------------------------------------------------------------------
struct CUDALightResult {
    float3 color;            // Final accumulated light color
};

//-----------------------------------------------------------------------------
// CUDA API Functions
//-----------------------------------------------------------------------------
#ifdef __cplusplus
extern "C" {
#endif

// Initialize CUDA subsystem
// Returns true if CUDA is available and initialized
bool CUDA_Init();

// Shutdown CUDA subsystem
void CUDA_Shutdown();

// Check if CUDA is available
bool CUDA_IsAvailable();

// Upload scene geometry to GPU
// triangles: array of triangles
// numTriangles: number of triangles
// nodes: KD-tree nodes (optional, NULL for brute force)
// numNodes: number of nodes
bool CUDA_UploadGeometry(
    const CUDATriangle* triangles, int numTriangles,
    const CUDAKDNode* nodes, int numNodes);

// Upload lights to GPU
bool CUDA_UploadLights(const CUDALight* lights, int numLights);

// Batch trace rays on GPU
// rays: input ray array
// results: output result array
// numRays: number of rays to trace
void CUDA_TraceRays(
    const CUDARay* rays,
    CUDARayResult* results,
    int numRays);

// Compute lighting for samples (full GPU path)
// samples: input sample positions and normals
// results: output lighting colors
// numSamples: number of samples
void CUDA_ComputeLighting(
    const CUDASample* samples,
    CUDALightResult* results,
    int numSamples);

//-----------------------------------------------------------------------------
// High-level CUDA functions for VRAD integration
//-----------------------------------------------------------------------------

// Build and upload lights from VRAD's activelights list
// Must be called after CreateDirectLights()
bool CUDA_BuildLightsFromDirectLights();

// Build and upload geometry from VRAD's g_RtEnv
// Must be called after AddBrushesForRayTrace()
bool CUDA_BuildGeometryFromRtEnv();

// GPU-accelerated BuildFacelights
// Processes all faces in a single batch on GPU
// Returns true if GPU path was used, false if CPU fallback needed
bool CUDA_BuildAllFacelights();

// Upload lightmap data for ambient sampling
bool CUDA_UploadLightmapForAmbient();

// GPU-accelerated leaf ambient lighting
// numSamples: number of sample positions
// samplePositions: array of Vector positions
// sampleLeafIDs: which leaf each sample belongs to
// outLightBoxColors: output array of 6 Vectors per sample (ambient cube)
bool CUDA_ComputeLeafAmbient(
    int numSamples,
    const Vector* samplePositions,
    const int* sampleLeafIDs,
    Vector* outLightBoxColors);

#ifdef __cplusplus
}
#endif

#endif // VRAD_CUDA_H
