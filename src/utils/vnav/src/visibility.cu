// Optional CUDA pass. The SDK pair order, PVS, special endpoints,
// embedded starts, packing and delta compression remain on the CPU.
#include <cuda_runtime.h>
#include "device.h"
#include "trace_detail.h"
#include <stdexcept>
#include <string>

namespace vnav {
namespace {
using namespace detail;
constexpr Byte pending = 8; // grid left for one warp
constexpr unsigned blockSize = 128;
struct SurfaceView {
    EyeGrid grid;
    Rect rect;
    Vec center, corners[4];
    float invX,invY;
};
// A pair of aligned loads per node. A leaf skips only itself,
// leaving room for both its range and the escape index in 32 bytes.
struct alignas(16) DeviceNode {
    Vec lo;
    int begin;
    Vec hi;
    int endOrSkip; // leaf: exclusive end; branch: negative escape
};
static_assert(sizeof(DeviceNode)==32);

struct Scene {
    const DeviceNode* nodes;
    int count;
    const Collision::Primitive* items;
    const Collision::Triangle* triangles;
    const Halfspace* planes;
    const SurfaceView* areas;
    const Vec* eyes;
};

template<bool line>
__device__ bool blocked(const Scene& scene, int& hint, Vec p, Vec to, Vec half = {}) {
    Vec d = to-p;
    // A hit in the hull pass is not evidence that a point ray is
    // blocked. It only suggests which opaque primitive to test first.
    if (line && hint>=0 && obstructs<true>(p,d,{},scene.items[hint],
                                           scene.planes,scene.triangles)) return true;
    const Sweep sweep(p,d,half);
    for (int i=0; i<scene.count;) {
        const auto n = scene.nodes[i++];
        bool hit = sweep.mayHit({n.lo,n.hi},1);
        if (n.endOrSkip<0) {
            if (!hit) i = -n.endOrSkip;
        } else if (hit) {
            for (int j=n.begin; j<n.endOrSkip; ++j) {
                const auto& item = scene.items[j];
                if ((item.mask & unsigned(Query::Vision)) && sweep.mayHit(item.box,1) &&
                    obstructs<line>(p,d,half,item,scene.planes,scene.triangles)) {
                    hint = j;
                    return true;
                }
            }
        }
    }
    return false;
}

__device__ bool collinear(Vec a,Vec b) {
    float t = a.dot(b);
    return t>0 && t>=.98f*sqrtf(a.lengthSq()*b.lengthSq());
}

__device__ bool visible(const Scene& scene,int& hint,Vec p,const SurfaceView& viewer) {
    Vec center = viewer.grid.center;
    if (!blocked<true>(scene,hint,p,center)) return true;
    for (Vec c : viewer.corners) {
        c.z += eye;
        if (collinear(center-p,c-p)) continue;
        c.z += eye; // SDK uses the offset twice for corner rays only
        if (!blocked<true>(scene,hint,p,c)) return true;
    }
    return false;
}

__device__ float clampCoord(float x,float lo,float hi) {
    return x<lo ? lo : x>hi ? hi : x;
}
__device__ Byte classify(const Scene& scene,int& hint,const SurfaceView& a,const SurfaceView& b) {
    auto& g = a.grid;
    if (!g.eligible) return SightDevice::unresolved;
    const Vec p = g.center;
    const Rect& r = b.rect;
    auto interior = [&](Vec v) {
        return v.x>r.left && v.x<r.right && v.y>r.top && v.y<r.bottom;
    };
    if (interior(p)) return 2;
    float x = clampCoord(p.x,r.left,r.right), y = clampCoord(p.y,r.top,r.bottom);
    float u = clampCoord((x-r.left)*b.invX,0,1), v = clampCoord((y-r.top)*b.invY,0,1);
    const Vec* c = b.corners;
    float north = c[0].z + u*(c[1].z-c[0].z), south = c[3].z + u*(c[2].z-c[3].z);
    Vec target{x,y,north+v*(south-north)+eye};
    // Initial overlap and rounded endpoints require an exact hull,
    // but the independent point rays can still be finished here.
    Byte extra = g.exactHull || (x==p.x && y==p.y) || interior(p+(target-p))
               ? SightDevice::checkHull : 0;
    if (!extra && !blocked<false>(scene,hint,p+g.adjust,target+g.adjust,g.half)) return 2;
    if (g.count>4) return pending|extra;
    bool first = visible(scene,hint,p,b);
    Vec d = a.center-b.center;
    for (unsigned k=0; k<g.count; ++k) {
        Vec q = scene.eyes[g.begin+k];
        if (d.lengthSq()>1000*1000 && collinear(q-p,d)) continue;
        if (visible(scene,hint,q,b)!=first) return extra|1;
    }
    return extra|(first ? 3 : 0);
}

__global__ void boxes(Scene scene,const SightPair* pairs,int* hints,Byte* result,unsigned count) {
    unsigned t = blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=2*count) return;
    // Keep both directions contiguous so neighbouring lanes share
    // an endpoint instead of alternating between opposite rays.
    bool reverse = t>=count;
    unsigned k = reverse ? t-count : t;
    auto pair = pairs[k];
    unsigned index = 2*k+unsigned(reverse);
    int hint = -1;
    result[index] = classify(scene,hint,scene.areas[reverse ? pair.i : pair.j],
                                       scene.areas[reverse ? pair.j : pair.i]);
    hints[index] = hint;
}

// One warp handles all samples of a deferred direction. The first point
// (the centre before snapping) is unconditional. Skipped grid points
// do not vote for "all" or "none".
__global__ void grids(Scene scene,const SightPair* pairs,const int* hints,Byte* result,unsigned count) {
    unsigned t = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (t>=2*count || !(result[t]&pending)) return;
    Byte extra = result[t]&SightDevice::checkHull;
    unsigned lane = threadIdx.x%32;
    int hint = hints[t];
    auto pair = pairs[t/2];
    const auto& a = scene.areas[t&1 ? pair.i : pair.j];
    const auto& b = scene.areas[t&1 ? pair.j : pair.i];
    Vec d = a.center-b.center;
    bool farAway = d.lengthSq()>1000*1000;
    bool seen = false, hidden = false;
    for (unsigned base=0; base<=a.grid.count; base+=32) {
        unsigned k = base+lane;
        bool valid = k<=a.grid.count;
        Vec p = a.grid.center;
        if (valid && k) {
            p = scene.eyes[a.grid.begin+k-1];
            if (farAway && collinear(p-a.grid.center,d)) valid = false;
        }
        bool hit = valid && visible(scene,hint,p,b);
        seen |= __any_sync(0xffffffffu,hit);
        hidden |= __any_sync(0xffffffffu,valid && !hit);
        if (seen && hidden) break;
    }
    if (lane==0) result[t] = extra|(seen ? (hidden ? 1 : 3) : 0);
}

__global__ void combine(const Byte* directions,Byte* flags,unsigned count) {
    unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    Byte a = directions[2*k], b = directions[2*k+1];
    flags[k] = Byte(a|(b<<3));
}

void check(cudaError_t e,const char* where) {
    if (e!=cudaSuccess)
        throw std::runtime_error(std::string("CUDA ")+where+": "+cudaGetErrorString(e));
}
template<class T>
struct Buffer {
    T* ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    void allocate(std::size_t n) {
        if (n) check(cudaMalloc(&ptr,n*sizeof(T)),"allocation");
    }
    void upload(std::span<const T> data) {
        static_assert(std::is_trivially_copyable_v<T>);
        allocate(data.size());
        if (ptr) check(cudaMemcpy(ptr,data.data(),data.size_bytes(),cudaMemcpyHostToDevice),"upload");
    }
};
} // namespace

class CudaScene final : public SightDevice {
    Buffer<DeviceNode> nodes;
    Buffer<int> hints;
    Buffer<Collision::Primitive> items;
    Buffer<Collision::Triangle> triangles;
    Buffer<Halfspace> planes;
    Buffer<SurfaceView> areas;
    Buffer<Vec> eyes;
    Buffer<SightPair> pairs;
    Buffer<Byte> directions,flags;
    Scene scene{};
public:
    CudaScene(const Collision& geometry,const Mesh& mesh,
              std::span<const EyeGrid> gridsIn,std::span<const Vec> samples) {
        std::vector<DeviceNode> tree;
        tree.reserve(geometry.nodes.size());
        for (const auto& n : geometry.nodes)
            tree.push_back({n.box.lo,n.begin,n.box.hi,n.begin==n.end ? -n.skip : n.end});
        nodes.upload(tree);
        hints.allocate(2*capacity);
        items.upload(geometry.items);
        planes.upload(geometry.planes);
        triangles.upload(geometry.triangles);
        std::vector<SurfaceView> surfaces(mesh.size());
        for (std::size_t i=0; i<mesh.size(); ++i) {
            const auto& a = mesh[i];
            auto& view = surfaces[i];
            view.grid = gridsIn[i];
            view.rect = a.bounds;
            view.center = a.center();
            auto corners = a.bounds.corners();
            for (int j=0; j<4; ++j) view.corners[j]=atHeight(corners[j],a.z[j]);
            view.invX=1/a.bounds.width();
            view.invY=1/a.bounds.height();
        }
        areas.upload(surfaces);
        eyes.upload(samples);
        pairs.allocate(capacity);
        flags.allocate(capacity);
        directions.allocate(2*capacity);
        scene = {nodes.ptr,int(geometry.nodes.size()),items.ptr,triangles.ptr,planes.ptr,areas.ptr,eyes.ptr};
    }

    void evaluate(std::span<const SightPair> work,Byte* output) override {
        if (work.empty() || work.size()>capacity) throw std::logic_error("invalid device batch");
        unsigned n = unsigned(work.size());
        check(cudaMemcpy(pairs.ptr,work.data(),work.size_bytes(),cudaMemcpyHostToDevice),"pair upload");
        auto blocks = [](unsigned k){ return (k+blockSize-1)/blockSize; };
        boxes<<<blocks(2*n),blockSize>>>(scene,pairs.ptr,hints.ptr,directions.ptr,n);
        check(cudaGetLastError(),"hull launch");
        grids<<<blocks(64*n),blockSize>>>(scene,pairs.ptr,hints.ptr,directions.ptr,n);
        check(cudaGetLastError(),"grid launch");
        combine<<<blocks(n),blockSize>>>(directions.ptr,flags.ptr,n);
        check(cudaGetLastError(),"combine launch");
        check(cudaMemcpy(output,flags.ptr,n,cudaMemcpyDeviceToHost),"batch result");
    }
};

std::unique_ptr<SightDevice> cudaSight(const Collision& geometry,const Mesh& mesh,
                                      std::span<const EyeGrid> gridsIn,std::span<const Vec> samples) {
    return std::make_unique<CudaScene>(geometry,mesh,gridsIn,samples);
}
} // namespace vnav
