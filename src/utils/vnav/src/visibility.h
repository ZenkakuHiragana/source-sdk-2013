#pragma once

#include "vnav.h"
#include <bit>

namespace vnav {
// Targets are ranked in increasing NAV ID order. Actual NAV IDs have
// gaps after merging and subdivision; never allocate up to the max ID.
struct Sight { Id rank; Byte flags; };
using SightList = std::vector<Sight>;

struct SightRow {
    SightList entries;
    std::vector<std::uint64_t> packed;
    std::size_t count = 0;
    Id inherit = 0;

    std::size_t size() const { return packed.empty() ? entries.size() : count; }

    // A full row has nonzero flags (1, 2 or 3), and each target occurs
    // exactly once. Switch when packing costs less than another record.
    void add(Id rank, Byte flags, std::size_t targets) {
        const auto words = (targets+31)/32;
        auto put = [&](Sight s) {
            packed[s.rank/32] |= std::uint64_t(s.flags) << (2*(s.rank%32));
            ++count;
        };
        if (packed.empty()) {
            if (entries.size()<words) {
                entries.push_back({rank,flags});
                return;
            }
            packed.resize(words);
            for (auto s : entries) put(s);
            SightList{}.swap(entries);
        }
        put({rank,flags});
    }

    template<class Visit>
    void each(Visit visit) const {
        for (auto entry : entries) visit(entry);
        for (std::size_t i=0; i<packed.size(); ++i) {
            auto word = packed[i];
            while (word) {
                int shift = std::countr_zero(word)&~1;
                visit(Sight{Id(i*32+shift/2),Byte((word>>shift)&3)});
                word &= ~(std::uint64_t{3}<<shift);
            }
        }
    }
};

struct Visibility {
    std::vector<Id> targets;
    std::vector<SightRow> rows;
    std::uint64_t devicePairs = 0, cpuRetries = 0;
    double batchMs = 0; // calls to evaluate, including copies; not initialization
};
}
