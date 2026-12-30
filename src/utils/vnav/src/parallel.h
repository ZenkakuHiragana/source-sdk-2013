#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <future>
#include <vector>

namespace vnav {
// Each job owns all of its output. The caller participates and may only
// consume other rows after the join. std::future propagates worker errors.
template<class Job>
void parallelFor(std::size_t count, unsigned threads, Job run) {
    if (threads == 1 || count < 2) {
        for (std::size_t i = 0; i < count; ++i) run(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        for (;;) {
            auto i = next.fetch_add(1,std::memory_order_relaxed);
            if (i >= count) return;
            run(i);
        }
    };
    std::vector<std::future<void>> jobs;
    for (unsigned i = 1; i < threads && i < count; ++i)
        jobs.push_back(std::async(std::launch::async,worker));
    worker();
    for (auto& job : jobs) job.get();
}
}
