//=============================================================================
// VVIS CUDA Bridge Implementation
// Provides CPU-side interface to GPU acceleration for visibility computation
//=============================================================================

#include "vis.h"
#include "vvis_cuda.h"
#include "tier0/dbg.h"
#include <vector>
#include <mutex>

//-----------------------------------------------------------------------------
// Forward declarations for GPU kernel wrappers (implemented in vvis_cuda.cu)
//-----------------------------------------------------------------------------
extern "C" {
    bool CUDA_GPU_Init();
    void CUDA_GPU_Shutdown();
    bool CUDA_GPU_IsAvailable();
    
    bool CUDA_GPU_UploadPortals(
        const GPUPortal* portals, int numPortals,
        const float3* windingPoints, int numWindingPoints);
    
    bool CUDA_GPU_UploadLeafs(
        const GPULeaf* leafs, int numLeafs,
        const int* leafPortalIndices, int numIndices);
    
    bool CUDA_GPU_UploadFlood(
        const unsigned char* portalflood,
        int portalbytes, int numPortals);
    
    bool CUDA_GPU_BasePortalVis(
        unsigned char* portalfront,
        unsigned char* portalflood,
        int portalbytes, int numPortals);
    
    bool CUDA_GPU_PortalFlowBatch(
        const int* portalIndices, int numPortals,
        unsigned char* portalvis,
        int portalbytes);
    
    const char* CUDA_GPU_GetLastError();
}

//-----------------------------------------------------------------------------
// Global CUDA state
//-----------------------------------------------------------------------------
bool g_bUseCUDA = false;
static bool g_bCUDAInitialized = false;
static bool g_bCUDADataUploaded = false;

// Cached converted data
static std::vector<GPUPortal> g_gpuPortals;
static std::vector<float3> g_gpuWindingPoints;
static std::vector<GPULeaf> g_gpuLeafs;
static std::vector<int> g_gpuLeafPortalIndices;

static std::mutex g_cudaMutex;
static char g_lastError[512] = {0};

//-----------------------------------------------------------------------------
// Error handling
//-----------------------------------------------------------------------------
static void SetLastError(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_lastError, sizeof(g_lastError), fmt, args);
    va_end(args);
}

const char* CUDA_VVIS_GetLastError() {
    return g_lastError;
}

//-----------------------------------------------------------------------------
// CUDA Initialization
//-----------------------------------------------------------------------------
bool CUDA_VVIS_Init() {
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    if (g_bCUDAInitialized) {
        return true;
    }
    
    Msg("Initializing CUDA for VVIS...\n");
    
    if (!CUDA_GPU_Init()) {
        SetLastError("Failed to initialize CUDA: %s", CUDA_GPU_GetLastError());
        Warning("VVIS CUDA: %s\n", g_lastError);
        return false;
    }
    
    g_bCUDAInitialized = true;
    Msg("CUDA initialized successfully for VVIS\n");
    return true;
}

void CUDA_VVIS_Shutdown() {
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    if (!g_bCUDAInitialized) {
        return;
    }
    
    Msg("Shutting down VVIS CUDA...\n");
    
    // Clear cached data
    g_gpuPortals.clear();
    g_gpuWindingPoints.clear();
    g_gpuLeafs.clear();
    g_gpuLeafPortalIndices.clear();
    
    CUDA_GPU_Shutdown();
    
    g_bCUDAInitialized = false;
    g_bCUDADataUploaded = false;
}

bool CUDA_VVIS_IsAvailable() {
    return g_bCUDAInitialized && CUDA_GPU_IsAvailable();
}

//-----------------------------------------------------------------------------
// Data Conversion: CPU portal_t to GPUPortal
//-----------------------------------------------------------------------------
void VVIS_ConvertPortalToGPU(
    const portal_t* cpuPortal,
    int portalIndex,
    int windingStartIndex,
    int floodByteOffset,
    int visOffset,
    int frontOffset,
    GPUPortal* gpuPortal)
{
    gpuPortal->origin = make_float3(cpuPortal->origin.x, cpuPortal->origin.y, cpuPortal->origin.z);
    gpuPortal->radius = cpuPortal->radius;
    gpuPortal->planeNormal = make_float3(cpuPortal->plane.normal.x, cpuPortal->plane.normal.y, cpuPortal->plane.normal.z);
    gpuPortal->planeDist = cpuPortal->plane.dist;
    gpuPortal->leafNum = cpuPortal->leaf;
    gpuPortal->portalIndex = portalIndex;
    gpuPortal->windingStart = windingStartIndex;
    gpuPortal->windingNumPoints = cpuPortal->winding ? cpuPortal->winding->numpoints : 0;
    gpuPortal->floodOffset = floodByteOffset;
    gpuPortal->visOffset = visOffset;
    gpuPortal->frontOffset = frontOffset;
    gpuPortal->nummightsee = cpuPortal->nummightsee;
}

//-----------------------------------------------------------------------------
// Prepare all portal data for GPU
//-----------------------------------------------------------------------------
bool VVIS_PrepareGPUData() {
    std::lock_guard<std::mutex> lock(g_cudaMutex);
    
    int numPortals = g_numportals * 2;
    
    Msg("Preparing VVIS GPU data: %d portals, %d clusters\n", numPortals, portalclusters);
    
    // Clear previous data
    g_gpuPortals.clear();
    g_gpuWindingPoints.clear();
    g_gpuLeafs.clear();
    g_gpuLeafPortalIndices.clear();
    
    g_gpuPortals.reserve(numPortals);
    g_gpuWindingPoints.reserve(numPortals * GPU_MAX_WINDING_POINTS);
    g_gpuLeafs.reserve(portalclusters);
    
    // Convert portals and collect winding points
    int windingPointIndex = 0;
    for (int i = 0; i < numPortals; i++) {
        portal_t* p = &portals[i];
        
        GPUPortal gpuPortal;
        VVIS_ConvertPortalToGPU(
            p, i, windingPointIndex,
            i * portalbytes,    // flood offset
            i * portalbytes,    // vis offset (same layout)
            i * portalbytes,    // front offset
            &gpuPortal);
        
        g_gpuPortals.push_back(gpuPortal);
        
        // Copy winding points
        if (p->winding) {
            for (int j = 0; j < p->winding->numpoints; j++) {
                float3 point = make_float3(
                    p->winding->points[j].x,
                    p->winding->points[j].y,
                    p->winding->points[j].z);
                g_gpuWindingPoints.push_back(point);
                windingPointIndex++;
            }
        }
    }
    
    // Convert leaf-portal associations
    int totalPortalIndices = 0;
    for (int i = 0; i < portalclusters; i++) {
        GPULeaf gpuLeaf;
        gpuLeaf.portalStart = totalPortalIndices;
        gpuLeaf.portalCount = leafs[i].portals.Count();
        g_gpuLeafs.push_back(gpuLeaf);
        
        for (int j = 0; j < leafs[i].portals.Count(); j++) {
            int portalIdx = leafs[i].portals[j] - portals;
            g_gpuLeafPortalIndices.push_back(portalIdx);
            totalPortalIndices++;
        }
    }
    
    Msg("GPU data prepared: %d portals, %d winding points, %d leaf-portal indices\n",
        (int)g_gpuPortals.size(), 
        (int)g_gpuWindingPoints.size(),
        (int)g_gpuLeafPortalIndices.size());
    
    return true;
}

//-----------------------------------------------------------------------------
// Upload Data to GPU
//-----------------------------------------------------------------------------
bool CUDA_VVIS_UploadPortals(
    const GPUPortal* portals, int numPortals,
    const float3* windingPoints, int numWindingPoints)
{
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    return CUDA_GPU_UploadPortals(portals, numPortals, windingPoints, numWindingPoints);
}

bool CUDA_VVIS_UploadLeafs(
    const GPULeaf* leafs, int numLeafs,
    const int* leafPortalIndices, int numIndices)
{
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    return CUDA_GPU_UploadLeafs(leafs, numLeafs, leafPortalIndices, numIndices);
}

bool CUDA_VVIS_UploadFlood(
    const unsigned char* portalflood,
    int portalbytes, int numPortals)
{
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    return CUDA_GPU_UploadFlood(portalflood, portalbytes, numPortals);
}

//-----------------------------------------------------------------------------
// Upload all prepared data to GPU
//-----------------------------------------------------------------------------
static bool UploadAllDataToGPU() {
    if (g_bCUDADataUploaded) {
        return true;
    }
    
    if (!VVIS_PrepareGPUData()) {
        SetLastError("Failed to prepare GPU data");
        return false;
    }
    
    // Upload portal data
    if (!CUDA_GPU_UploadPortals(
            g_gpuPortals.data(), (int)g_gpuPortals.size(),
            g_gpuWindingPoints.data(), (int)g_gpuWindingPoints.size())) {
        SetLastError("Failed to upload portals: %s", CUDA_GPU_GetLastError());
        return false;
    }
    
    // Upload leaf data
    if (!CUDA_GPU_UploadLeafs(
            g_gpuLeafs.data(), (int)g_gpuLeafs.size(),
            g_gpuLeafPortalIndices.data(), (int)g_gpuLeafPortalIndices.size())) {
        SetLastError("Failed to upload leafs: %s", CUDA_GPU_GetLastError());
        return false;
    }
    
    g_bCUDADataUploaded = true;
    return true;
}

//-----------------------------------------------------------------------------
// Collect portalflood data for upload
//-----------------------------------------------------------------------------
static bool UploadFloodData() {
    int numPortals = g_numportals * 2;
    
    // Collect all portalflood bitfields into contiguous buffer
    std::vector<unsigned char> floodData(portalbytes * numPortals);
    
    for (int i = 0; i < numPortals; i++) {
        if (portals[i].portalflood) {
            memcpy(&floodData[i * portalbytes], portals[i].portalflood, portalbytes);
        } else {
            memset(&floodData[i * portalbytes], 0, portalbytes);
        }
    }
    
    return CUDA_GPU_UploadFlood(floodData.data(), portalbytes, numPortals);
}

//-----------------------------------------------------------------------------
// BasePortalVis on GPU
//-----------------------------------------------------------------------------
bool CUDA_VVIS_BasePortalVis() {
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    if (!UploadAllDataToGPU()) {
        return false;
    }
    
    int numPortals = g_numportals * 2;
    
    // Allocate output buffers
    std::vector<unsigned char> portalfront(portalbytes * numPortals, 0);
    std::vector<unsigned char> portalflood(portalbytes * numPortals, 0);
    
    Msg("Running BasePortalVis on GPU for %d portals...\n", numPortals);
    
    if (!CUDA_GPU_BasePortalVis(
            portalfront.data(), portalflood.data(),
            portalbytes, numPortals)) {
        SetLastError("BasePortalVis kernel failed: %s", CUDA_GPU_GetLastError());
        return false;
    }
    
    // Copy results back to CPU portal structures
    for (int i = 0; i < numPortals; i++) {
        portal_t* p = &portals[i];
        
        // Allocate if needed
        if (!p->portalfront) {
            p->portalfront = (byte*)malloc(portalbytes);
        }
        if (!p->portalflood) {
            p->portalflood = (byte*)malloc(portalbytes);
        }
        if (!p->portalvis) {
            p->portalvis = (byte*)malloc(portalbytes);
            memset(p->portalvis, 0, portalbytes);
        }
        
        memcpy(p->portalfront, &portalfront[i * portalbytes], portalbytes);
        memcpy(p->portalflood, &portalflood[i * portalbytes], portalbytes);
        
        // Count bits for sorting
        p->nummightsee = CountBits(p->portalflood, g_numportals * 2);
    }
    
    Msg("BasePortalVis GPU completed\n");
    return true;
}

//-----------------------------------------------------------------------------
// PortalFlow batch processing on GPU
//-----------------------------------------------------------------------------
bool CUDA_VVIS_PortalFlowBatch(
    const GPUPortalWorkItem* workItems, int numWorkItems,
    unsigned char* portalvis)
{
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    // Convert work items to simple indices
    std::vector<int> portalIndices(numWorkItems);
    for (int i = 0; i < numWorkItems; i++) {
        portalIndices[i] = workItems[i].portalIndex;
    }
    
    return CUDA_GPU_PortalFlowBatch(
        portalIndices.data(), numWorkItems,
        portalvis, portalbytes);
}

//-----------------------------------------------------------------------------
// Process all portals - main entry point
//-----------------------------------------------------------------------------
extern "C" bool CUDA_GPU_PortalFlowBatchSinglePass(
    const int* portalIndices, int numPortals,
    unsigned char* portalvis,
    int portalbytes,
    int globalEpoch,
    int* outIterations);

extern "C" bool CUDA_GPU_InitGlobalPortalvis(int portalbytes, int totalPortals);
extern "C" bool CUDA_GPU_ResetForNewEpoch(int portalbytes);

bool CUDA_VVIS_ProcessAllPortals() {
    if (!g_bCUDAInitialized) {
        SetLastError("CUDA not initialized");
        return false;
    }
    
    Msg("Processing portal visibility on GPU (V2)...\n");
    
    // Make sure data is uploaded
    if (!UploadAllDataToGPU()) {
        Warning("Failed to upload data to GPU\n");
        return false;
    }
    
    // Upload flood data (computed by BasePortalVis on CPU)
    if (!UploadFloodData()) {
        Warning("Failed to upload flood data to GPU\n");
        return false;
    }
    
    int numPortals = g_numportals * 2;
    
    // Use smaller batch size due to high per-thread memory usage
    const int BATCH_SIZE = 256;
    const int MAX_GLOBAL_EPOCHS = 100;
    
    int numBatches = (numPortals + BATCH_SIZE - 1) / BATCH_SIZE;
    Msg("Processing %d portals in %d batches (batch size %d)\n", 
        numPortals, numBatches, BATCH_SIZE);
    
    // Initialize global GPU buffers once
    if (!CUDA_GPU_InitGlobalPortalvis(portalbytes, numPortals)) {
        Warning("Failed to initialize global portalvis buffer\n");
        return false;
    }
    
    // Allocate output buffer for all portalvis results
    std::vector<unsigned char> allPortalvis((size_t)portalbytes * numPortals, 0);
    
    // Prepare batch indices
    std::vector<std::vector<int>> batchIndicesList(numBatches);
    for (int batch = 0; batch < numBatches; batch++) {
        int startIdx = batch * BATCH_SIZE;
        int endIdx = min(startIdx + BATCH_SIZE, numPortals);
        
        for (int i = startIdx; i < endIdx; i++) {
            int portalIdx = sorted_portals[i] - portals;
            batchIndicesList[batch].push_back(portalIdx);
            sorted_portals[i]->status = stat_working;
        }
    }
    
    //==========================================================================
    // GLOBAL EPOCH LOOP
    // Each global epoch processes ALL batches once
    // After each epoch, combinedFloodVis is updated with all computed visibility
    // Next epoch benefits from tighter visibility bounds from ALL portals
    //==========================================================================
    int totalIterationsThisEpoch = 0;
    int prevTotalIterations = -1;
    
    for (int globalEpoch = 0; globalEpoch < MAX_GLOBAL_EPOCHS; globalEpoch++) {
        totalIterationsThisEpoch = 0;
        
        // Reset GPU state for new epoch (clears portalvis, resets combinedFloodVis)
        if (!CUDA_GPU_ResetForNewEpoch(portalbytes)) {
            Warning("Failed to reset for new epoch\n");
            return false;
        }
        
        // Process all batches once
        for (int batch = 0; batch < numBatches; batch++) {
            std::vector<int>& batchIndices = batchIndicesList[batch];
            std::vector<unsigned char> batchPortalvis((size_t)portalbytes * batchIndices.size(), 0);
            
            int iterations = 0;
            if (!CUDA_GPU_PortalFlowBatchSinglePass(
                    batchIndices.data(), (int)batchIndices.size(),
                    batchPortalvis.data(), portalbytes,
                    globalEpoch,
                    &iterations)) {
                SetLastError("PortalFlow batch %d failed: %s", batch, CUDA_GPU_GetLastError());
                Warning("CUDA PortalFlow batch %d failed: %s\n", batch, CUDA_GPU_GetLastError());
                return false;
            }
            
            totalIterationsThisEpoch += iterations;
            
            // OR-accumulate results (preserve visibility from previous epochs)
            for (size_t i = 0; i < batchIndices.size(); i++) {
                int portalIdx = batchIndices[i];
                unsigned char* dst = &allPortalvis[(size_t)portalIdx * portalbytes];
                unsigned char* src = &batchPortalvis[i * portalbytes];
                for (int j = 0; j < portalbytes; j++) {
                    dst[j] |= src[j];  // OR to accumulate visibility
                }
            }
        }
        
        Msg("  Global Epoch %d: %d total iterations across %d batches\n", 
            globalEpoch, totalIterationsThisEpoch, numBatches);
        
        // Convergence check: if total iterations equals number of batches (each batch did 1 iteration)
        // or if iterations didn't change from previous epoch
        if (totalIterationsThisEpoch <= numBatches) {
            Msg("  Converged at global epoch %d\n", globalEpoch);
            break;
        }
        
        if (globalEpoch > 0 && totalIterationsThisEpoch >= prevTotalIterations) {
            Msg("  Stabilized at global epoch %d (no improvement)\n", globalEpoch);
            break;
        }
        
        prevTotalIterations = totalIterationsThisEpoch;
    }
    
    // Copy final results back to CPU portal structures
    for (int i = 0; i < numPortals; i++) {
        portal_t* p = &portals[i];
        if (!p->portalvis) {
            p->portalvis = (byte*)malloc(portalbytes);
        }
        memcpy(p->portalvis, &allPortalvis[(size_t)i * portalbytes], portalbytes);
        p->status = stat_done;
    }
    
    Msg("GPU PortalFlow V2 complete for %d portals\n", numPortals);
    return true;
}

//-----------------------------------------------------------------------------
// Download results (alternative to ProcessAllPortals handling)
//-----------------------------------------------------------------------------
bool CUDA_VVIS_DownloadResults(unsigned char* portalvis, int bytes, int numPortals) {
    // Results are downloaded as part of ProcessAllPortals
    return true;
}
