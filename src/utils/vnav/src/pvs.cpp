#include "vnav.h"

#include <stdexcept>

namespace vnav {
int Pvs::clusterAt(Vec p) const {
    if (nodes.empty()) return -1;
    int i = 0;
    while (i>=0) {
        const auto& n = nodes[i];
        float coordinate = n.type<3 ? p.axis(n.type) : p.dot(n.normal);
        i = n.child[coordinate<n.distance];
    }
    return clusters[-(i+1)];
}

void Pvs::boxClusters(Bounds box,std::vector<int>& result) const {
    result.clear();
    if (nodes.empty()) return;
    const Vec center = (box.lo+box.hi)*.5f;
    const Vec extent = box.hi-center;
    // The engine visits the back child first and queues the front
    // child FIFO. A depth-first stack changes results at solid leaves.
    std::array<int,1024> pending;
    unsigned read = 0, write = 0;
    int i = 0;
    for (;;) {
        while (i>=0) {
            const auto& n = nodes[i];
            const float d = n.normal.dot(center)-n.distance;
            const float r = n.normal.abs().dot(extent);
            if (d>=r) i = n.child[0];
            else {
                if (d>=-r) {
                    if (write-read==pending.size())
                        throw std::runtime_error("PVS leaf queue exceeded");
                    pending[write++%pending.size()] = n.child[0];
                }
                i = n.child[1];
            }
        }
        const int cluster = clusters[-(i+1)];
        if (cluster<0) return;
        result.push_back(cluster);
        if (read==write || result.size()==256) return;
        i = pending[read++%pending.size()];
    }
}
}
