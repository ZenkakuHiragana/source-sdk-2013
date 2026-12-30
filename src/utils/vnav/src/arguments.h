#pragma once

#include "vnav.h"

namespace vnav {
struct Arguments {
    Input options;
    std::filesystem::path input, output;
    unsigned threads = 1;
    bool useSdk = false; // integrated compiler, accelerated SDK pipeline
    bool fastMesh = false; // SDK sampling window + closed-cell width filter
    bool fastSpots = false; // accelerate encounters + snipers on the SDK mesh
    bool cudaVis = false; // explicit opt-in, never used for the reference pass
    bool fastVis = false; // use the optimized pass on the SDK graph
};
enum class Program { Compiler, Reference, ReferenceOutput };
// Returns false for a successful help request.
bool parseArguments(Arguments& result, int argc, std::filesystem::path::value_type** argv, Program program);
}
