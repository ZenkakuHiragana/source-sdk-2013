#include "arguments.h"
#include "bridge.h"
#include "sampling.h"
#include "visibility.h"
#include "compile.h"

#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using namespace vnav;
using reference::InitialArea;

std::vector<InitialArea> optimized(const World& world) {
    std::vector<InitialArea> result;
    sampleWorld(world,1,[&](Grid& grid,std::vector<int> cells) {
        for (const auto& patch : cover(grid,std::move(cells))) {
            std::array<float,4> z;
            bool jump = false;
            if (grid.nodes.empty()) z.fill(grid.flatZ);
            else {
                auto shape = grid.shape(patch.r);
                z = shape.z;
                jump = isJump(world.collision,patch.r,shape);
            }
            result.push_back({patch.r,z,patch.crouch ? 1 : 0,jump});
        }
    });
    return result;
}

void emit(const InitialArea& area) {
    const auto& [r,z,flags,jump] = area;
    std::cout << '[' << r.left << ',' << r.top << ',' << r.right << ',' << r.bottom;
    for (float v : z) std::cout << ',' << v;
    std::cout << ',' << flags << ',' << int(jump) << ']';
}
void emit(std::span<const InitialArea> areas) {
    std::cout << '[';
    for (std::size_t i=0; i<areas.size(); ++i) {
        if (i) std::cout << ',';
        emit(areas[i]);
    }
    std::cout << ']';
}
void emit(const reference::Stage& stage) {
    std::cout << '"' << stage.name << "\":[";
    bool comma = false;
    for (const auto& [id,shape,center,exits] : stage.graph) {
        if (comma) std::cout << ',';
        std::cout << '[' << id << ',';
        emit(shape);
        std::cout << ',' << center;
        for (const auto& side : exits) {
            std::cout << ",[";
            for (std::size_t i=0; i<side.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << side[i];
            }
            std::cout << ']';
        }
        std::cout << ']';
        comma = true;
    }
    std::cout << ']';
}
} // namespace

int wmain(int argc, wchar_t** argv)
try {
    if ((argc==2 || (argc==3 && std::filesystem::path(argv[2])=="--cuda-vis")) &&
        std::filesystem::path(argv[1])=="--self-test") {
        reference::selfTest(argc==3);
        return 0;
    }
    const bool stages = argc>=2 && std::filesystem::path(argv[1])=="--stages";
    const bool write = argc>=2 && std::filesystem::path(argv[1])=="--compile";
    if (write || stages) { --argc; ++argv; }
    Arguments args;
    const auto mode = write ? Program::ReferenceOutput : Program::Reference;
    if (!parseArguments(args,argc,argv,mode)) return 0;
    if (write) return compileSdk(args);
    const World world = readWorld(args.input,args.options);
    auto sdk = reference::sample(world,stages,args.fastMesh);
    auto fast = optimized(world);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    std::cout << R"({"stage":"initial-cover","sdkNodes":)" << sdk.nodes
              << R"(,"sdkNodeLinks":)" << sdk.links << R"(,"sdkClosedCells":)" << sdk.closed
              << R"(,"sdkTraces":)" << sdk.traces << R"(,"sdkSeeds":)" << sdk.usedSeeds
              << R"(,"sdkExaminedSeeds":)" << sdk.examinedSeeds
              << R"(,"seeds":[)";
    bool comma = false;
    for (const auto& seed : world.seeds) {
        if (comma) std::cout << ',';
        auto [x,y,z] = seed.pos;
        std::cout << '[' << x << ',' << y << ',' << z << ']';
        comma = true;
    }
    std::cout << R"(],"sdkObstacles":[)";
    comma = false;
    for (const auto& [p,d,h,start,end] : sdk.obstacles) {
        if (comma) std::cout << ',';
        std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ',' << d << ','
                  << h << ',' << start << ',' << end << ']';
        comma = true;
    }
    std::cout << ']';
    if (stages) {
        std::cout << R"(,"sdkLadderEnds":[)";
        comma = false;
        for (auto [bottom,forward,left,right,behind] : sdk.ladderEnds) {
            if (comma) std::cout << ',';
            std::cout << '[' << bottom << ',' << forward << ',' << left << ',' << right << ',' << behind << ']';
            comma = true;
        }
        std::cout << R"(],"sdkStages":{)";

        for (std::size_t i=0; i<sdk.stages.size(); ++i) {
            if (i) std::cout << ',';
            emit(sdk.stages[i]);
        }
        std::cout << '}';
    } else {
        std::cout << R"(,"sdkIsolatedTops":[)";
        comma = false;
        for (const auto& [index,area] : sdk.isolatedTops) {
            if (comma) std::cout << ',';
            std::cout << '[' << index << ',';
            emit(area);
            std::cout << ']';
            comma = true;
        }
        std::cout << ']';
    }
    std::cout << R"(,"sdk":)";
    emit(sdk.areas);
    std::cout << R"(,"optimized":)";
    emit(fast);
    std::cout << "}\n";
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "vnav_ref: " << e.what() << '\n';
    return 1;
}
