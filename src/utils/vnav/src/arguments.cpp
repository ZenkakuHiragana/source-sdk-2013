#include "arguments.h"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
namespace fs = std::filesystem;
constexpr auto usage =
    "Usage: vnav "
#ifdef VNAV_SDK
    "[--sdk] "
#endif
    "[-game garrysmod] [-threads N] [--mesh-only | --full-spots] [--walk-stairs] [--cuda-vis]\n"
    "            [--mount root ...] [--vpk path ...] [--approx-props]\n"
    "            [--static-scene | --world-only] [--auto-seeds | --seed X Y Z ...]\n"
    "            input.bsp [new-output.nav]\n"
#ifdef VNAV_SDK
    "--sdk uses accelerated SDK generation. Auto mode visits extra supported floors after the initial search.\n"
    "--full-spots adds accelerated encounters + snipers. --walk-stairs requires the standard mesh.\n"
#else
    "SDK mode is not built (use build.cmd sdk or build.cmd cuda).\n"
#endif
    "With -game, a bare map name reads garrysmod/maps/NAME.bsp and defaults to\n"
    "NAME.nav in the current directory. No existing output is replaced.\n";

constexpr auto probeUsage =
    "Usage: vnav_ref [--stages] [--fast-mesh] [-game garrysmod] [--mount root ...] [--vpk path ...] [--approx-props]\n"
    "                [--static-scene | --world-only] [--seed X Y Z ...] input.bsp\n"
    "Emit initial covers as JSON, never a NAV. --stages adds SDK graph snapshots instead of isolated tops.\n"
    "Usage: vnav_ref --compile [--fast-mesh] [--mesh-only | --full-spots | --fast-spots] [--fast-vis | --cuda-vis] [-threads N] [same input options] input.bsp new-output.nav\n"
    "SDK geometry, VNAV save. --fast-mesh: SDK sampling, cover + graph acceleration. --full-spots: SDK encounters + snipers. --fast-spots: use accelerated encounters + snipers instead. --fast-vis: accelerate visibility. --cuda-vis: use CUDA (optional build) with CPU retries for individual pairs. No device is an error. -threads affects only accelerated passes. Output path required. Vertical GMod ladders with a forward exit.\n"
    "Use --self-test [--cuda-vis] for the bridge checks.\n";

void gameContent(vnav::Input& options, const fs::path& dir) {
    const auto mainPack = dir/"garrysmod_dir.vpk";
    if (!fs::is_regular_file(mainPack)) throw std::runtime_error("expected -game path to garrysmod/");
    // Only explicitly mounted addons. Don't enumerate workshop files
    // or execute game configuration to identify search paths.
    if (fs::is_directory(dir/"models")) options.mounts.push_back(dir);
    const auto shared = dir.parent_path()/"sourceengine";
    for (const auto& path : {mainPack,shared/"hl2_misc_dir.vpk",shared/"content_hl2_dir.vpk",
                             shared/"content_cstrike_dir.vpk",dir/"fallbacks_dir.vpk"})
        if (fs::is_regular_file(path)) options.vpks.push_back(path);
}
}

namespace vnav {
bool parseArguments(Arguments& result, int argc, fs::path::value_type** argv, Program program) {
    const bool probe = program == Program::Reference;
    const bool sdk = program != Program::Compiler;
    result.threads = sdk ? 1u : std::clamp(std::thread::hardware_concurrency(),1u,4u);
    bool customThreads = false;
    int arg = 1;
    Input& options = result.options;
    fs::path game;
    auto number = [&](auto& n) {
        if (arg >= argc) throw std::runtime_error("missing option value");
        const auto text = std::filesystem::path(argv[arg++]).string();
        auto [end,err] = std::from_chars(text.data(),text.data()+text.size(),n);
        if (err != std::errc{} || end != text.data()+text.size())
            throw std::runtime_error("invalid number: " + text);
    };
    while (arg < argc && argv[arg][0] == '-') {
        const std::filesystem::path option(argv[arg++]);
        if (option == "--help" || option == "-h") {
            std::cout << (sdk ? probeUsage : usage);
            return false;
        } else if (option == "-game" || option == "--game") {
            if (arg == argc || !game.empty()) throw std::runtime_error("expected one -game directory");
            game = fs::canonical(argv[arg++]);
        } else if (option == "-threads" || option == "--threads") {
            customThreads = true;
            auto& threads = result.threads;
            number(threads);
            if (!threads || threads > 128) throw std::runtime_error("expected 1..128 threads");
        } else if (option == "--seed") {
            Vec p{};
            number(p.x); number(p.y); number(p.z);
            options.seeds.push_back(p);
        } else if (option == "--vpk") {
            if (arg == argc) throw std::runtime_error("missing *_dir.vpk path");
            options.vpks.emplace_back(argv[arg++]);
        } else if (option == "--mount") {
            if (arg == argc) throw std::runtime_error("missing content root");
            options.mounts.emplace_back(argv[arg++]);
        } else if (option == "--approx-props") options.approximateProps = true;
        else if (option == "--world-only") options.worldOnly = true;
        else if (option == "--static-scene") options.staticScene = true;
        else if (option == "--walk-stairs") options.walkStairs = true;
        else if (option == "--sdk" && !sdk) {
#ifdef VNAV_SDK
            if (result.useSdk) throw std::runtime_error("duplicate --sdk");
            result.useSdk = true;
#else
            throw std::runtime_error("SDK mode not built; use build.cmd sdk or build.cmd cuda");
#endif
        }
        else if (option == "--fast-mesh" && sdk) result.fastMesh = true;
        else if ((option == "--cuda-vis" && !probe) ||
                 (option == "--fast-vis" && program == Program::ReferenceOutput)) {
            if (result.fastVis) throw std::runtime_error("choose only one visibility mode");
            result.fastVis = true;
            result.cudaVis = option == "--cuda-vis";
        }
        else if ((option == "--full-spots" && !probe) ||
                 (option == "--fast-spots" && program == Program::ReferenceOutput)) {
            if (options.fullSpots) throw std::runtime_error("choose only one spot analysis mode");
            result.fastSpots = option == "--fast-spots";
            options.fullSpots = true;
        }
        else if (option == "--mesh-only") options.meshOnly = true;
        else if (option == "--auto-seeds") options.autoSeeds = true;
        else throw std::runtime_error("unknown option: " + option.string());
    }
    if (arg >= argc || argc-arg > (probe ? 1 : 2) || (sdk && !probe && argc-arg != 2)) {
        throw std::runtime_error(sdk ? probeUsage : usage);
    }
    auto& input = result.input;
    input = argv[arg++];
    auto& output = result.output;
    output = input;
    if (!game.empty()) {
        if (options.worldOnly) throw std::runtime_error("--world-only cannot be combined with -game");
        gameContent(options,game);
        if (!input.has_parent_path() && !input.has_extension() && input != "." && input != "..") {
            input += ".bsp";
            input = game/"maps"/input;
        }
    }
    if (options.meshOnly && (options.fullSpots || result.fastVis))
        throw std::runtime_error("spot and visibility analysis cannot be combined with --mesh-only");
    if (result.useSdk) {
        if (options.walkStairs) throw std::runtime_error("--walk-stairs requires the standard mesh");
        result.fastMesh = true;
        result.fastSpots = options.fullSpots;
        result.fastVis = !options.meshOnly;
    }
    if (sdk) {
        if (options.autoSeeds || options.walkStairs || (probe && options.meshOnly))
            throw std::runtime_error("vnav_ref accepts spawn or explicit seeds; --mesh-only requires --compile");
        if (customThreads && !result.fastVis && !result.fastSpots)
            throw std::runtime_error("-threads requires --fast-vis, --cuda-vis or --fast-spots");
    }
    if (probe) {
        options.meshOnly = true;
        output.clear();
    } else {
        if (arg < argc) output = argv[arg];
        else output.replace_extension(".nav");
        if (output.extension() != ".nav")
            throw std::runtime_error("output must have .nav extension");
    }
    if (options.autoSeeds && !options.seeds.empty())
        throw std::runtime_error("--auto-seeds and --seed are mutually exclusive");
    if (options.staticScene && options.worldOnly)
        throw std::runtime_error("--static-scene and --world-only are mutually exclusive");
    if (options.staticScene)
        std::cerr << "Warning: static scene only; moving entities are not simulated.\n";
    if (options.worldOnly && (!options.vpks.empty() || !options.mounts.empty() || options.approximateProps))
        throw std::runtime_error("--world-only omits props; cannot combine with model options");
    if (options.worldOnly) std::cerr << "Warning: world geometry only, ignoring props and brush entities.\n";
    return true;
}
}
