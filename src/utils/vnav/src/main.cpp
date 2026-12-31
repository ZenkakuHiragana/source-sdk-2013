#include "arguments.h"
#include "analysis.h"
#include "visibility.h"
#ifdef VNAV_SDK
#include "compile.h"
#endif

#include <chrono>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
try {
    using namespace vnav;
    using namespace std::chrono;
    Arguments request;
    if (!parseArguments(request,argc,argv,Program::Compiler)) return 0;
#ifdef VNAV_SDK
    if (request.useSdk) return compileSdk(request);
#endif
    const auto& options = request.options;
    const auto& input = request.input;
    const auto& output = request.output;
    const auto threads = request.threads;
    auto start = steady_clock::now();
    auto report = [&](const char* stage) {
        auto now = steady_clock::now();
        std::cout << stage << ": " << duration<double, std::milli>(now - start).count() << " ms\n" << std::flush;
        start = now;
    };

    if (std::filesystem::exists(output))
        throw std::runtime_error("output already exists; use a new NAV path");
    auto world = readWorld(input,options);
    report("BSP");
    auto mesh = buildMesh(world,threads);
    auto ladders = connectClimbs(world,mesh);
    report("Sampling + areas");
    if (!ladders.empty()) std::cout << ladders.size() << " connected ladder(s)\n";
    std::size_t links = 0;
    for (const auto& area : mesh)
        for (const auto& side : area.adjacent) links += side.size();
    std::cout << mesh.size() << " areas, " << links << " directed links\n" << std::flush;
    Visibility visibility;
    if (!options.meshOnly) {
        analyzeHiding(world,mesh);
        report("Hiding");
        if (options.fullSpots) {
            FullStats stats;
            visibility = analyzeFull(world,mesh,threads,request.cudaVis,stats);
            std::cout << "Encounters: " << stats.encounters.ms << " ms, Sniper: " << stats.sniper.ms
                      << " ms, Visibility: " << stats.visibilityMs << " ms\n";
            report(stats.sightThreads ? "Full analysis (overlapped)" : "Full analysis");
        } else {
            visibility = analyzeVisibility(world,mesh,threads,request.cudaVis);
            report("Visibility");
        }
    }
    if (visibility.devicePairs)
        std::cout << "CUDA: " << visibility.devicePairs << " candidate pairs, " << visibility.cpuRetries
                  << " CPU retries, " << visibility.batchMs << " ms including batch copies\n";
    save(output,world,mesh,ladders,visibility);
    report("Save");
    std::cout << "Wrote " << mesh.size() << " areas, " << std::filesystem::file_size(output)
              << " bytes (NAV v16" << (options.meshOnly ? ", not analyzed" : "") << ")\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "vnav: " << e.what() << '\n';
    return 1;
}
