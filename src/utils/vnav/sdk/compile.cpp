#include "compile.h"
#include "arguments.h"
#include "bridge.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace vnav {
int compileSdk(const Arguments& args) {
    using namespace std::chrono;
    if (std::filesystem::exists(args.output))
        throw std::runtime_error("output already exists; use a new NAV path");
    const auto world = readWorld(args.input,args.options);
    const auto start = steady_clock::now();
    const auto mode = args.options.meshOnly ? reference::Analysis::None :
                      args.fastSpots ? reference::Analysis::FastSpots :
                      args.options.fullSpots ? reference::Analysis::FullSpots : reference::Analysis::Quick;
    const auto sight = args.cudaVis ? reference::SightPass::Cuda :
                       args.fastVis ? reference::SightPass::Fast : reference::SightPass::SDK;
    auto [timings,mesh,ladders,visibility,visibilityMs] = reference::generate(world,mode,sight,args.threads,args.fastMesh);
    const auto done = steady_clock::now();
    if (args.options.autoSeeds)
        std::cout << "SDK extra starts: " << timings.hintsUsed << " / " << world.floorHints.size()
                  << " ground-checked hints\n";
    if (timings.unexaminedSeeds)
        std::cerr << "Warning: SDK stopped at an already sampled seed; "
                  << timings.unexaminedSeeds << " subsequent seed(s) not examined.\n";
    std::size_t links = 0, spots = 0, paths = 0;
    for (const auto& area : mesh) {
        for (const auto& side : area.adjacent) links += side.size();
        spots += area.spots.size();
        paths += area.encounters.size();
    }
    std::cout << "SDK: " << mesh.size() << " areas, " << links << " directed links, "
              << spots << " hiding spots, " << paths << " encounters, "
              << duration<double,std::milli>(done-start).count()
              << (args.options.meshOnly ? " ms (mesh only)\n" : " ms including analysis\n");
    auto workers = timings.parallelSightThreads;
    if (workers)
        std::cout << "  Encounters (" << args.threads-workers << " threads) overlap visibility; both teams share sniper work; times are not additive\n";
    auto report = [](const char* label,reference::StageStats stage) {
        std::cout << "  " << label << ": " << stage.ms << " ms, " << stage.traces << " traces\n";
    };
    report(args.fastMesh ? "Window sampling" : "Sampling",timings.sampling);
    report(args.fastMesh ? "Filtered cover" : "Initial cover",timings.cover);
    report("Connections + fixups",timings.graph);
    for (const auto& pass : timings.passes)
        std::cout << "    " << pass.name << ": " << pass.stats.ms << " ms, "
                  << pass.areas << " areas, " << pass.stats.traces << " traces\n";
    if (!args.options.meshOnly) {
        report("Hiding",timings.hiding);
        if (args.options.fullSpots) {
            report(args.fastSpots ? "Fast encounters" : "Encounters",timings.encounters);
            report(args.fastSpots ? "Fast sniper" : "Sniper",timings.sniper);
        }
        std::cout << (args.cudaVis ? "CUDA+CPU" : args.fastVis ? "VNAV" : "SDK") << " visibility (" << (workers ? workers : args.fastVis ? args.threads : 1)
                  << " threads): " << visibilityMs << " ms\n";
    }
    if (visibility.devicePairs)
        std::cout << "CUDA: " << visibility.devicePairs << " candidate pairs, " << visibility.cpuRetries
                  << " CPU retries, " << visibility.batchMs << " ms including batch copies\n";
    if (!ladders.empty()) std::cout << ladders.size() << " connected ladder(s)\n";
    save(args.output,world,mesh,ladders,visibility);
    std::cout << "Wrote NAV v16" << (args.options.meshOnly ? " (unanalysed)" : "") << "\n";
    return 0;
}
} // namespace vnav
