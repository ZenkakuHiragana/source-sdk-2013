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
    bool eligible, exactHull;
};

class SightDevice {
public:
    // Device result: two three-bit directions (ab in the low bits).
    // 0..3 final; 4,5,7 grid result awaiting an exact hull. A grid
    // never produces 2 (complete alone), so reserve 6 for full retry.
    static constexpr Byte checkHull = 4, unresolved = 6;
    static constexpr Byte queued = 255, retryTag = 128; // CPU batch only
    static constexpr std::size_t capacity = 65536;
    virtual void evaluate(std::span<const SightPair>,Byte* flags) = 0;
    virtual ~SightDevice() = default;
};

std::unique_ptr<SightDevice> cudaSight(const Collision&,const Mesh&,
                                      std::span<const EyeGrid>,std::span<const Vec>);
}
