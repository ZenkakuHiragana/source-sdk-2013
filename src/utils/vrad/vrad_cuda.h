#ifndef VRAD_CUDA_H
#define VRAD_CUDA_H

#ifdef _WIN32
#pragma once
#endif

#ifdef __CUDACC__
#include <vector_types.h>
#else
struct float3 { float x, y, z; };
#endif

class RayTracingEnvironment;

struct CUDA_TriIntersectData
{
	float m_flNx, m_flNy, m_flNz;
	float m_flD;
	int32 m_nTriangleID;
	float m_ProjectedEdgeEquations[6];
	uint8 m_nCoordSelect0, m_nCoordSelect1;
	uint8 m_nFlags;
	uint8 m_unused0;
};

struct CUDA_Triangle
{
	CUDA_TriIntersectData m_Data;
};

struct CUDA_Face
{
	int32 texinfo;
	int32 lightofs;
	int32 styles[4];
	int32 m_LightmapTextureMinsInLuxels[2];
	int32 m_LightmapTextureSizeInLuxels[2];
};

struct CUDA_TexInfo
{
	float lightmapVecsLuxelsPerWorldUnits[2][4];
	int32 flags;
	int32 texdata;
};

struct CUDA_TexData
{
	float reflectivity[3];
};

struct CUDA_WorldLight
{
	float origin[3];
	float intensity[3];
	float normal[3];
	int32 type;
	int32 style;
	float radius;
	int32 flags;
    // Falloff parameters if needed
    float constant_attn;
    float linear_attn;
    float quadratic_attn;
    float stopdot;
    float stopdot2;
    float exponent;
};

struct CUDA_DirectLightResult
{
    float3 color[4];
};

struct CUDA_AmbientSample
{
    float pos[3];
    int leafID;
};

struct CUDA_AmbientResult
{
    float cube[6][3]; // 6 faces, RGB
};

struct CUDA_Sample
{
    float3 pos;
    float3 normal[4];
    int numNormals; // 1 or 4
    int cluster;
};

// Initialize CUDA device and upload static geometry (KD-tree, triangles)
bool InitGPURaytracing( const RayTracingEnvironment& rtEnv );

// Run the BuildFacelights phase on the GPU// Precompute skylight visibility (existing)
void PrecomputeGPULighting();

// Compute leaf ambient lighting on GPU
void PrecomputeGPULeafAmbient( CUtlVector<CUDA_AmbientSample>& samples, CUtlVector<CUDA_AmbientResult>& results );

// Cleanup GPU resources
void CleanupGPURaytracing();

// Get cached visibility
float GetGPUSkyVisibility( int facenum, int sampleIdx );

// Get cached direct light
void GetGPUDirectLight( int facenum, int sampleIdx, float3* outColors, int numNormals );

// Get cached ambient sky
void GetGPUAmbientSky( int facenum, int sampleIdx, float3* outColors, int numNormals );

#define TRACE_ID_SKY           0x01000000
#define TRACE_ID_STATICPROP    0x04000000

#endif // VRAD_CUDA_H
