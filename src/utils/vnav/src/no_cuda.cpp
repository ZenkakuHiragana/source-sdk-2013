#include "device.h"
#include <stdexcept>

namespace vnav {
std::unique_ptr<SightDevice> cudaSight(const Collision&,const Mesh&,
                                      std::span<const EyeGrid>,std::span<const Vec>) {
    throw std::runtime_error("--cuda-vis requires a CUDA-enabled build (build.cmd cuda)");
}
}
