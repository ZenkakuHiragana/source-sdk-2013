#pragma once

#include "vnav.h"
#include <memory>

namespace vnav {
// A bounded batch of unordered pairs, already filtered by range and
// directional PVS on the CPU. Indices address the original mesh order.
struct SightPair { unsigned i,j; };
struct EyeGrid {
    Vec center,adjust,half;
    unsigned begin,count;
    bool eligible;
};

class SightDevice {
public:
    static constexpr Byte retry = 255;
    static constexpr std::size_t capacity = 65536;
    virtual void evaluate(std::span<const SightPair>,Byte* flags) = 0;
    virtual ~SightDevice() = default;
};

std::unique_ptr<SightDevice> cudaSight(const Collision&,const Mesh&,
                                      std::span<const EyeGrid>,std::span<const Vec>);
}
