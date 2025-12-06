//=============================================================================
// VVIS CUDA Bridge Implementation
// Provides CPU-side interface to GPU acceleration
//=============================================================================

#include "vis.h"
#include "vvis_cuda.h"
#include <vector>
#include <mutex>

//-----------------------------------------------------------------------------
// Forward declarations for GPU kernel wrappers (implemented in vvis_cuda.cu)
//-----------------------------------------------------------------------------
extern "C" {
    bool VVIS_CUDA_GPU_Init();
    void VVIS_CUDA_GPU_Shutdown();
    bool VVIS_CUDA_GPU_UploadPortals(
        const void* portals, int numPortals,
        const void* leaves, int numLeaves,
        const void* leafPortalIndices, int numIndices,
        int portalbytes);
    void VVIS_CUDA_GPU_BasePortalVis(bool useRadius, float visRadiusSq);
    void VVIS_CUDA_GPU_SimpleFlood();
    void VVIS_CUDA_GPU_PortalFlow();
    void VVIS_CUDA_GPU_DownloadPortalFront(void* portalfront, int size);
    void VVIS_CUDA_GPU_DownloadPortalFlood(void* portalflood, int size);
    void VVIS_CUDA_GPU_DownloadPortalVis(void* portalvis, int size);
}

//-----------------------------------------------------------------------------
// Global CUDA state
//-----------------------------------------------------------------------------
bool g_bUseCUDAVVIS = false;
static bool g_bCUDAInitialized = false;
static bool g_bGPUAvailable = false;

// Cached GPU data
static std::vector<CUDAPortalGPU> g_cudaPortals;
static std::vector<byte> g_portalfrontBuffer;
static std::vector<byte> g_portalfloodBuffer;
static std::vector<byte> g_portalvisBuffer;

// Leaf structure for GPU
struct CUDALeafGPU {
    int portalStart;
    int portalCount;
};

static std::vector<CUDALeafGPU> g_cudaLeaves;
static std::vector<int> g_leafPortalIndices;

// Mutex for thread safety
static std::mutex g_cudaMutex;

//-----------------------------------------------------------------------------
// CUDA Initialization
//-----------------------------------------------------------------------------

bool VVIS_CUDA_Init()
{
    if (g_bCUDAInitialized)
        return true;
    
    Msg("VVIS CUDA: Initializing...\n");
    
    // Try to initialize actual GPU
    g_bGPUAvailable = VVIS_CUDA_GPU_Init();
    
    if (g_bGPUAvailable)
    {
        Msg("VVIS CUDA: GPU device found and initialized\n");
    }
    else
    {
        Msg("VVIS CUDA: No GPU available, will use CPU fallback\n");
    }
    
    g_bCUDAInitialized = true;
    return true;
}

void VVIS_CUDA_Shutdown()
{
    if (!g_bCUDAInitialized)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    if (g_bGPUAvailable)
    {
        VVIS_CUDA_GPU_Shutdown();
    }
    
    g_cudaPortals.clear();
    g_cudaLeaves.clear();
    g_leafPortalIndices.clear();
    g_portalfrontBuffer.clear();
    g_portalfloodBuffer.clear();
    g_portalvisBuffer.clear();
    
    g_bCUDAInitialized = false;
    g_bGPUAvailable = false;
    Msg("VVIS CUDA: Shutdown complete\n");
}

bool VVIS_CUDA_IsAvailable()
{
    return g_bCUDAInitialized && g_bGPUAvailable;
}

//-----------------------------------------------------------------------------
// Portal Upload
//-----------------------------------------------------------------------------

bool VVIS_CUDA_UploadPortals(int numPortals)
{
    if (!g_bCUDAInitialized)
        return false;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    Msg("VVIS CUDA: Converting %d portals for GPU...\n", numPortals);
    
    // Convert portals to GPU format
    g_cudaPortals.resize(numPortals);
    
    for (int i = 0; i < numPortals; i++)
    {
        portal_t* p = &portals[i];
        CUDAPortalGPU& gp = g_cudaPortals[i];
        
        // Plane
        gp.planeNormal.x = p->plane.normal.x;
        gp.planeNormal.y = p->plane.normal.y;
        gp.planeNormal.z = p->plane.normal.z;
        gp.planeDist = p->plane.dist;
        
        // Origin and radius
        gp.origin.x = p->origin.x;
        gp.origin.y = p->origin.y;
        gp.origin.z = p->origin.z;
        gp.radius = p->radius;
        
        // Leaf
        gp.leaf = p->leaf;
        
        // Winding points
        winding_t* w = p->winding;
        gp.numPoints = min(w->numpoints, CUDA_MAX_POINTS_ON_WINDING);
        for (int j = 0; j < gp.numPoints; j++)
        {
            gp.points[j].x = w->points[j].x;
            gp.points[j].y = w->points[j].y;
            gp.points[j].z = w->points[j].z;
        }
    }
    
    // Convert leaves to GPU format
    g_cudaLeaves.resize(portalclusters);
    g_leafPortalIndices.clear();
    
    for (int i = 0; i < portalclusters; i++)
    {
        leaf_t* l = &leafs[i];
        CUDALeafGPU& gl = g_cudaLeaves[i];
        
        gl.portalStart = (int)g_leafPortalIndices.size();
        gl.portalCount = l->portals.Count();
        
        for (int j = 0; j < l->portals.Count(); j++)
        {
            int pnum = l->portals[j] - portals;
            g_leafPortalIndices.push_back(pnum);
        }
    }
    
    // Allocate buffers for GPU results
    g_portalfrontBuffer.resize(numPortals * portalbytes, 0);
    g_portalfloodBuffer.resize(numPortals * portalbytes, 0);
    g_portalvisBuffer.resize(numPortals * portalbytes, 0);
    
    // Upload to GPU if available
    if (g_bGPUAvailable)
    {
        bool result = VVIS_CUDA_GPU_UploadPortals(
            g_cudaPortals.data(), numPortals,
            g_cudaLeaves.data(), portalclusters,
            g_leafPortalIndices.data(), (int)g_leafPortalIndices.size(),
            portalbytes);
        
        if (!result)
        {
            Msg("VVIS CUDA: Failed to upload portals to GPU\n");
            g_bGPUAvailable = false;
            return false;
        }
    }
    
    Msg("VVIS CUDA: Uploaded %d portals, %d leaves, %d indices\n", 
        numPortals, portalclusters, (int)g_leafPortalIndices.size());
    return true;
}

//-----------------------------------------------------------------------------
// BasePortalVis GPU execution
//-----------------------------------------------------------------------------

void VVIS_CUDA_BasePortalVis(bool useRadius, double visRadiusSq)
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    Msg("VVIS CUDA: Running BasePortalVis on GPU...\n");
    
    VVIS_CUDA_GPU_BasePortalVis(useRadius, (float)visRadiusSq);
    
    // Run SimpleFlood on GPU as well
    Msg("VVIS CUDA: Running SimpleFlood on GPU...\n");
    VVIS_CUDA_GPU_SimpleFlood();
    
    Msg("VVIS CUDA: BasePortalVis complete\n");
}

void VVIS_CUDA_DownloadPortalFront()
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    int numPortals = g_numportals * 2;
    int bufferSize = numPortals * portalbytes;
    
    // Download portalfront
    VVIS_CUDA_GPU_DownloadPortalFront(g_portalfrontBuffer.data(), bufferSize);
    
    // Download portalflood
    VVIS_CUDA_GPU_DownloadPortalFlood(g_portalfloodBuffer.data(), bufferSize);
    
    // Copy back to portal structures
    for (int i = 0; i < numPortals; i++)
    {
        portal_t* p = &portals[i];
        
        // Allocate if not already allocated
        if (!p->portalfront)
        {
            p->portalfront = (byte*)malloc(portalbytes);
        }
        if (!p->portalflood)
        {
            p->portalflood = (byte*)malloc(portalbytes);
        }
        if (!p->portalvis)
        {
            p->portalvis = (byte*)malloc(portalbytes);
            memset(p->portalvis, 0, portalbytes);
        }
        
        memcpy(p->portalfront, g_portalfrontBuffer.data() + i * portalbytes, portalbytes);
        memcpy(p->portalflood, g_portalfloodBuffer.data() + i * portalbytes, portalbytes);
        
        // Count mightsee for sorting
        p->nummightsee = CountBits(p->portalflood, g_numportals * 2);
    }
    
    // Debug: count total bits set
    int totalFrontBits = 0;
    int totalFloodBits = 0;
    int maxMightsee = 0;
    for (int i = 0; i < numPortals; i++)
    {
        totalFrontBits += CountBits(portals[i].portalfront, g_numportals * 2);
        totalFloodBits += CountBits(portals[i].portalflood, g_numportals * 2);
        if (portals[i].nummightsee > maxMightsee)
            maxMightsee = portals[i].nummightsee;
    }
    Msg("VVIS CUDA: portalfront total bits: %d, portalflood total bits: %d, max nummightsee: %d\n", 
        totalFrontBits, totalFloodBits, maxMightsee);
    
    Msg("VVIS CUDA: Downloaded portalfront and portalflood\n");
}

//-----------------------------------------------------------------------------
// PortalFlow GPU execution
//-----------------------------------------------------------------------------

void VVIS_CUDA_PortalFlow(int numPortals)
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    Msg("VVIS CUDA: Running PortalFlow on GPU...\n");
    double startTime = Plat_FloatTime();
    
    VVIS_CUDA_GPU_PortalFlow();
    
    double endTime = Plat_FloatTime();
    Msg("VVIS CUDA: PortalFlow complete in %.2f seconds\n", endTime - startTime);
}

void VVIS_CUDA_DownloadPortalVis()
{
    if (!g_bCUDAInitialized || !g_bGPUAvailable)
        return;
    
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    int numPortals = g_numportals * 2;
    int bufferSize = numPortals * portalbytes;
    
    VVIS_CUDA_GPU_DownloadPortalVis(g_portalvisBuffer.data(), bufferSize);
    
    // Copy back to portal structures
    for (int i = 0; i < numPortals; i++)
    {
        portal_t* p = &portals[i];
        
        if (!p->portalvis)
        {
            p->portalvis = (byte*)malloc(portalbytes);
        }
        
        memcpy(p->portalvis, g_portalvisBuffer.data() + i * portalbytes, portalbytes);
        p->status = stat_done;
    }
    
    Msg("VVIS CUDA: Downloaded portalvis\n");
}

//-----------------------------------------------------------------------------
// High-level function to run entire visibility calculation on GPU
//-----------------------------------------------------------------------------

bool CUDA_CalcVis()
{
    if (!g_bUseCUDAVVIS || !VVIS_CUDA_IsAvailable())
        return false;
    
    Msg("VVIS CUDA: Starting GPU visibility calculation...\n");
    double startTime = Plat_FloatTime();
    
    // Upload portal data
    if (!VVIS_CUDA_UploadPortals(g_numportals * 2))
    {
        Msg("VVIS CUDA: Failed to upload portals\n");
        return false;
    }
    
    // Run BasePortalVis on GPU
    VVIS_CUDA_BasePortalVis(g_bUseRadius, g_VisRadius);
    
    // Download BasePortalVis results
    VVIS_CUDA_DownloadPortalFront();
    
    // Note: PortalFlow is still done on CPU for now due to complexity
    // The GPU path for PortalFlow requires a complete iterative rewrite
    
    double endTime = Plat_FloatTime();
    Msg("VVIS CUDA: GPU phase completed in %.2f seconds\n", endTime - startTime);
    
    return true;
}
