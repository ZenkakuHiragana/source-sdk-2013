// Local Full VIS + Final LDR/HDR driver for matching Windows x64 tools.
#define NOMINMAX
#include <windows.h>
#include <objbase.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <memory>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <string>
#include "vbuild_options.h"
#include "vbuild_process.h"
#include "vbuild_wire.h"
#include "vbuild_env.h"
#pragma comment(lib, "ole32.lib")

namespace {
namespace files = std::filesystem;
using Path = files::path;
using Text = std::string;
using Command = std::vector<std::wstring>;
using Clock = std::chrono::steady_clock;

void Require(bool ok, const Text &why)
{
    if (!ok) throw std::runtime_error(why);
}

double Seconds(Clock::time_point t)
{
    return std::chrono::duration<double>(Clock::now() - t).count();
}

Text Unique()
{
    GUID id{};
    Require(CoCreateGuid(&id) == S_OK, "Cannot create job ID");
    std::ostringstream s;
    for (auto c : id.Data4) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
    return s.str();
}

Text Read(const Path &p)
{
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    auto size = f.tellg();
    Require(size >= 0 && size <= INT_MAX, "Cannot read " + Utf8(p.wstring()));
    Text data(size_t(size), 0);
    f.seekg(0);
    Require(bool(f.read(data.data(), size)), "Short read: " + Utf8(p.wstring()));
    return data;
}

// FILE_SHARE_READ excludes even a writer that allowed others to read.
Text Portals(const Path &p)
{
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
    {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_SHARING_VIOLATION) return {};
        throw std::runtime_error("Cannot open PRT");
    }
    std::unique_ptr<void, decltype(&CloseHandle)> guard(h, CloseHandle);
    Text data = Read(p);
    std::istringstream input(data);
    Text magic;
    int clusters = 0, portals = 0;
    Require(!data.empty() && data.back() == '\n' && (input >> magic >> clusters >> portals)
            && magic == "PRT1" && clusters > 0 && clusters <= 65536
            && portals >= 0 && portals <= 65536, "Incomplete PRT header");
    for (int i = 0; i < portals; ++i)
    {
        int n, a, b;
        Require((input >> n >> a >> b) && n >= 3 && n <= 64 &&
                a >= 0 && a < clusters && b >= 0 && b < clusters, "Bad portal");
        for (int j = 0; j < n; ++j)
        {
            char l, r;
            float x,y,z;
            Require((input >> l >> x >> y >> z >> r) && l == '(' && r == ')' &&
                    std::isfinite(x) && std::isfinite(y) && std::isfinite(z), "Bad portal vertex");
        }
    }
    input >> std::ws;
    Require(input.eof(), "Unexpected portal data");
    return data;
}

unsigned LumpSize(const Text &data, unsigned index)
{
    Require(data.size() >= 1036 && data.compare(0,4,"VBSP") == 0, "Missing BSP header");
    unsigned pos, size;
    memcpy(&pos, data.data()+8+16*index, 4);
    memcpy(&size, data.data()+12+16*index, 4);
    Require(pos <= data.size() && size <= data.size()-pos && (!size || pos >= 1036), "Invalid BSP lump");
    return size;
}

struct Folder
{
    Path root;
    Folder() {
        wchar_t temp[32768];
        DWORD n = GetEnvironmentVariableW(L"PI_SCRATCHPAD", temp, 32768);
        Require(n < 32768, "Invalid scratch path");
        root = (n ? files::absolute(temp) : files::temp_directory_path()) / ("vb-" + Unique());
        Require(files::create_directory(root), "Cannot reserve private job");
    }
    ~Folder() {
        std::error_code ec;
        files::remove_all(root, ec);
        if (ec) std::cerr << "vbuild: temporary job cleanup failed\n";
    }
};

Text Lower(Text s)
{
    for (char &c : s) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    return s;
}

struct Stage
{
    Text name, mode;
    Command args;
    double seconds = 0;
    int code = -1;
    std::vector<Text> warnings;
    Text cache;
};

struct Report
{
    bool json = false, verbose = false, dry = false;
    Text fallback, output, error, probe = "off";
    int fixedEnv = -1, fixedListed = 0;
    std::vector<std::unique_ptr<Stage>> stages;
    Clock::time_point start = Clock::now();

    Stage &add(Text name, Text mode, Command args) {
        stages.push_back(std::make_unique<Stage>());
        auto &s = *stages.back();
        s.name = name;
        s.mode = mode;
        s.args = std::move(args);
        if (!json) {
            std::cerr << "[" << mode << "] " << name << (dry ? " plan" : " start") << "\n";
            if (dry || verbose) {
                for (auto &arg : s.args) std::cerr << std::quoted(Utf8(arg)) << " ";
                std::cerr << "\n";
            }
        }
        return s;
    }
    void finish(int rc) const {
        if (!json) {
            if (rc) std::cerr << "vbuild failed: " << error << "\n";
            else std::cerr << (dry ? "Planned: " : "Built: ") << output << " (" << Seconds(start) << " s)\n";
            return;
        }
        std::ostringstream o;
        o << "{\"exit\":" << rc << ",\"dryrun\":" << (dry?"true":"false")
          << ",\"seconds\":" << std::fixed << std::setprecision(6) << Seconds(start)
          << ",\"output\":" << Json(output)
          << ",\"probe\":" << Json(probe) << ",\"fallback\":" << Json(fallback)
          << ",\"fixedenv\":" << fixedEnv << ",\"fixedenvListed\":" << fixedListed
          << ",\"error\":" << Json(error) << ",\"stages\":[";
        bool first = true;
        for (auto &s : stages) {
            if (!first) o << ',';
            first = false;
            o << "{\"name\":" << Json(s->name) << ",\"mode\":" << Json(s->mode)
              << ",\"exit\":" << s->code << ",\"seconds\":" << s->seconds << ",\"argv\":[";
            for (size_t i=0;i<s->args.size();++i) o << (i?",":"") << Json(Utf8(s->args[i]));
            o << ']';
            if (!s->cache.empty()) o << ",\"viscache\":" << Json(s->cache);
            o << ",\"warnings\":[";
            for (size_t i=0;i<s->warnings.size();++i) o << (i?",":"") << Json(s->warnings[i]);
            o << "]}";
        }
        std::cout << o.str() << "]}\n";
    }
};

// Child tools use the system code page. Convert only diagnostic lines.
Text Diagnostic(const Text &s)
{
    int n = MultiByteToWideChar(CP_ACP,0,s.data(),int(s.size()),nullptr,0);
    std::wstring wide(n,0);
    if (n) MultiByteToWideChar(CP_ACP,0,s.data(),int(s.size()),wide.data(),n);
    return Utf8(wide);
}

struct Running
{
    Stage &stage;
    Report &report;
    Path log;
    Clock::time_point start = Clock::now();
    Child child;
    Running(Stage &s, Report &r, Path cwd, bool input)
        : stage(s), report(r), log(cwd/"console.txt"), child(s.args,cwd,input) {}
    ~Running() { if (stage.code == -1) stage.seconds = Seconds(start); }

    Text finish(int passes = 1) {
        // A real-time heartbeat even for a child with buffered output.
        double next = 10;
        while (!child.done()) {
            if (!report.json && Seconds(start) >= next) {
                std::cerr << "[" << stage.name << "] waiting (" << int(Seconds(start)) << " s)\n";
                next = Seconds(start) + 10;
            }
            Sleep(15);
        }
        stage.code = child.wait();
        stage.seconds = Seconds(start);
        Text data = Read(log);
        std::istringstream lines(data);
        Text line;
        int completed = 0;
        bool fatal = false;
        while (std::getline(lines,line)) {
            Text lower = Lower(line);
            if (lower.find(" elapsed") != Text::npos) ++completed;
            bool warning = lower.find("warning") != Text::npos || lower.find("error") != Text::npos ||
                           lower.find("incomplete bsp material") != Text::npos ||
                           (lower.find("material ") != Text::npos && lower.find("not found") != Text::npos) ||
                           lower.find("missing material") != Text::npos || lower.find("unable to load model") != Text::npos;
            // VVIS emits these warnings without a "Warning:" prefix. Ordinary
            // cache hits and misses are status messages, not diagnostics.
            if (stage.name == "VVIS" &&
                (lower.find("portalflow cache: could not publish rows") != Text::npos ||
                 lower.find("portalflow cache: unavailable") != Text::npos ||
                 lower.find("portalflow cache: ignored") != Text::npos))
                warning = true;
            if (warning) stage.warnings.push_back(Diagnostic(line));
            if (warning || report.verbose) std::cerr << "[" << stage.name << "] " << line << "\n";
            for (auto word : {"leaked!", "no vis information", "mismatch", "discarded", "interrupted"})
                if (lower.find(word) != Text::npos) fatal = true;
        }
        if (stage.code || completed != passes || fatal) {
            Text tail = data.substr(data.size()>1200 ? data.size()-1200 : 0);
            throw std::runtime_error(stage.name + " failed (exit " + std::to_string(stage.code) + "): " + Diagnostic(tail));
        }
        if (!report.json) std::cerr << stage.name << " finished in " << stage.seconds << " s\n";
        if (stage.name == "VVIS" && !stage.cache.empty()) {
            if (data.find("PortalFlow cache: hit, reused ") != Text::npos) stage.cache = "hit";
            else if (data.find("PortalFlow cache: miss;") != Text::npos) stage.cache = "miss";
            if (!report.json) std::cerr << "[VVIS] cache: " << stage.cache << "\n";
        }
        return data;
    }
};

// The low-DX pass can produce a useful PRT before costly cubemap assignments.
// It is NEVER a source of BSP data. The original VBSP owns the commit decision.
Command ProbeCommand(const Command &normal, const Path &dir)
{
    Command args = normal;
    args.back() = (dir / Path(args.back()).filename()).wstring();
    args.insert(args.begin()+1, {L"-dxlevel", L"60"});
    return args;
}

Path FirstPortals(Running &geometry, const Path &prt, const Path &probeDir,
                  const Path &vmf, bool probe, Text &snapshot)
{
    Report &report = geometry.report;
    std::unique_ptr<Running> helper;
    const Path hint = probeDir / prt.filename();
    auto skip = [&](const char *why) {
        helper.reset();
        report.probe = "skipped";
        std::cerr << "[probe] Using normal PRT: " << why << "\n";
    };
    if (probe) {
        try {
            files::create_directory(probeDir);
            files::create_hard_link(vmf, probeDir / vmf.filename());
            Stage &stage = report.add("PRT","probe",ProbeCommand(geometry.stage.args,probeDir));
            helper = std::make_unique<Running>(stage,report,probeDir,false);
        } catch (const std::exception &e) {
            skip(e.what());
        }
    }
    for (;;) {
        snapshot = Portals(prt);
        if (!snapshot.empty()) {
            if (helper) skip("normal VBSP won the race");
            return prt;
        }
        if (geometry.child.done()) {
            snapshot = Portals(prt);
            if (snapshot.empty()) { geometry.finish(); throw std::runtime_error("Missing PRT"); }
            if (helper) skip("normal VBSP finished first");
            return prt;
        }
        if (helper) {
            try {
                snapshot = Portals(hint);
                if (!snapshot.empty()) {
                    report.probe = "pending";
                    if (!report.json) std::cerr << "[probe] PRT ready; awaiting normal VBSP confirmation\n";
                    // Stop the private helper (including any children) before
                    // rechecking its PRT. Its final BSP is never needed.
                    helper.reset();
                    if (Read(hint)==snapshot) return hint;
                    skip("probe changed");
                } else if (helper->child.done()) {
                    skip("no probe PRT");
                }
            } catch (const std::exception &e) {
                skip(e.what());
            }
        }
        Sleep(20);
    }
}

void Build(const Options &opt, Report &report, const Path &root, const Path &bspGame, bool parallel)
{
    Path geom = root/"geometry", vis = root/"visibility", rad = root/"lighting";
    const auto base = opt.map.stem().wstring();
    Path source = geom/(base+L".bsp"), target = vis/source.filename();
    Path prt = geom/(base+L".prt"), copy = vis/prt.filename();
    const Text tag = Unique(), mode = parallel ? "overlap" : "serial";
    Command vb{opt.vbsp.wstring(),L"-game",bspGame.wstring(),(geom/base).wstring()};
    Command vi{(opt.bin/"vvis.exe").wstring(),L"-cuda_auto",L"-radius_bounds"};
    Command vr{(opt.bin/"vrad.exe").wstring(),L"-both",L"-final",L"-gmod_lights",L"-cuda_auto",L"-disp_extra"};
    // Explicit directory mode keeps its old synchronization contract.
    // Automatic sidecars may start early; VVIS waits for B before saving.
    const bool waitForBsp = !opt.visCache.empty();
    const bool adjacent = !waitForBsp && !opt.noCache && !opt.probePrt;
    if (waitForBsp) vi.insert(vi.end(),{L"-viscache",opt.visCache.wstring()});
    if (adjacent) {
        Path cache = opt.map;
        cache.replace_extension(L".vviscache");
        vi.insert(vi.end(),{L"-viscachefile",cache.wstring()});
    }
    if (parallel) {
        if (!waitForBsp) vi.push_back(L"-early_prt");
        vr.insert(vr.end(),{L"-early_vis",std::wstring(tag.begin(),tag.end())});
    }
    vi.insert(vi.end(),{L"-game",opt.game.wstring(),((parallel?vis:geom)/base).wstring()});
    vr.insert(vr.end(),{L"-game",opt.radGame.wstring(),(geom/base).wstring()});
    auto visStage = [&]() -> Stage & {
        Stage &stage = report.add("VVIS",mode,vi);
        if (waitForBsp || adjacent) stage.cache = report.dry ? "planned" : "unused";
        return stage;
    };
    Stage &a = report.add("VBSP",mode,vb);
    const Path probeDir = root/"probe";
    if (report.dry) {
        if (opt.probePrt) {
            report.probe = "planned";
            report.add("PRT","probe",ProbeCommand(vb,probeDir));
        }
        visStage();
        report.add("VRAD",mode,vr);
        return;
    }
    vbuild_options_detail::CheckAnsi(source,"job path");
    for (auto &p : {root,geom,vis,rad}) files::create_directory(p);
    files::copy_file(opt.map,geom/opt.map.filename());
    Path lights = opt.map;
    lights.replace_extension(L".rad");
    if (files::exists(lights)) files::copy_file(lights,geom/lights.filename());
    Running geometry(a,report,geom,false);
    if (!parallel) {
        geometry.finish();
        Require(!Portals(prt).empty() && !LumpSize(Read(source),4), "Expected fresh BSP and PRT");
        Running visibility(visStage(),report,vis,false);
        visibility.finish();
        Require(LumpSize(Read(source),4)>0, "No visibility output");
        Running lighting(report.add("VRAD",mode,vr),report,rad,false);
        lighting.finish(2);
    } else {
        Text snapshot;
        Path chosen = prt;
        if (waitForBsp) {
            geometry.finish();
            snapshot = Portals(prt);
            Require(!snapshot.empty(), "Missing normal PRT");
        } else {
            chosen = FirstPortals(geometry,prt,probeDir,geom/opt.map.filename(),opt.probePrt,snapshot);
        }
        files::copy_file(chosen,copy);
        Require(Read(copy)==snapshot, "Private PRT copy differs");
        auto startVis = [&] {
            return std::make_unique<Running>(visStage(),report,vis,!waitForBsp);
        };
        std::unique_ptr<Running> visibility;
        if (!waitForBsp) {
            visibility = startVis();
            geometry.finish();
        }
        if (chosen!=prt) {
            if (Read(prt)!=snapshot) {
                // No B has been sent. Discard every byte of the speculative
                // solve and start again in another empty directory.
                visibility.reset();
                report.probe = "rejected";
                std::cerr << "[probe] Different PRT; restarting VVIS from normal VBSP\n";
                vis = root/"confirmed";
                files::create_directory(vis);
                copy = vis/prt.filename();
                target = vis/source.filename();
                vi.back() = (vis/base).wstring();
                snapshot = Portals(prt);
                Require(!snapshot.empty(), "Missing normal PRT");
                files::copy_file(prt,copy);
                visibility = startVis();
            } else {
                report.probe = "matched";
                if (!report.json) std::cerr << "[probe] Normal PRT matched\n";
            }
        }
        Require(Read(prt)==snapshot && Read(copy)==snapshot, "PRT changed during VBSP");
        Text raw = Read(source);
        Require(!LumpSize(raw,4), "Expected geometry without VIS");
        files::copy_file(source,target);
        Require(Read(target)==raw,"BSP copy differs");
        if (waitForBsp) visibility = startVis();
        else visibility->child.send("B");
        Running lighting(report.add("VRAD",mode,vr),report,rad,true);
        Text confirmation = visibility->finish();
        Require(waitForBsp || confirmation.find("Early PRT: confirmed")!=Text::npos, "VVIS did not confirm geometry");
        Require(Read(source)==raw, "VRAD geometry changed before handoff");
        Text visible = Read(target);
        lighting.child.send(EarlyMessage(tag,raw,visible));
        Text result = lighting.finish(2);
        Require(result.find("Early VIS: joined")!=Text::npos,"VRAD did not join");
    }
    Text bsp = Read(source);
    for (unsigned i=0;i<64;++i) LumpSize(bsp,i);
    Require(LumpSize(bsp,4) && LumpSize(bsp,8) && LumpSize(bsp,53), "Missing VIS or LDR/HDR lighting");
    files::rename(source,root/"ready.bsp");
}

void Execute(const Options &opt, Report &report)
{
    Path out = opt.map;
    out.replace_extension(L".bsp");
    report.output = Utf8(out.wstring());
    for (auto &p : {opt.map,opt.game/"gameinfo.txt",opt.radGame/"gameinfo.txt",opt.vbsp,
                    opt.bin/"vvis.exe",opt.bin/"vrad.exe",opt.bin/"vvis_dll.dll",opt.bin/"vrad_dll.dll",opt.bin/"hammer_cuda.dll"})
        Require(files::is_regular_file(p), "Missing input: " + Utf8(p.wstring()));
    for (auto redirect : {"vrad.redirect","vvis.redirect"})
        Require(!files::exists(opt.bin/redirect), "Unexpected tool redirect");
    Require(opt.visCache.empty() || files::is_directory(opt.visCache), "Missing private -viscache directory");
    const auto stem = opt.map.stem().wstring();
    Require(!stem.empty() && stem.find(L'.') == std::wstring::npos && stem.size()<120,
            "Use a short map name without extra dots");
    Text input = Read(opt.map);
    Require(!input.empty(), "Empty VMF");
    Require(Lower(input).find("func_instance")==Text::npos,"VMF instances not supported");
    Path lights = opt.map;
    lights.replace_extension(L".rad");
    const bool hasLights = files::exists(lights);
    const Text definition = hasLights ? Read(lights) : Text();
    vbuild_env::Overlay overlay;
    auto prepare = [&](const Path &job) {
        if (!opt.fixedEnv) return opt.game;
        const Path toolGame = job/"fixedenv";
        vbuild_options_detail::CheckAnsi(toolGame,"fixedenv profile path");
        report.fixedEnv = overlay.prepare(opt.game,opt.vbsp,toolGame,opt.dryrun);
        report.fixedListed = overlay.entries();
        if (!report.json) std::cerr << "[VBSP] fixedenv: " << report.fixedEnv << "/"
                                    << report.fixedListed << " materials\n";
        return toolGame;
    };
    if (opt.dryrun) {
        Build(opt, report, L"<job>", prepare(L"<job>"), !opt.serial);
        return;
    }
    // Exclusive per-output marker, removed by Windows even on forced exit.
    Path lock = out.wstring()+L".vbuild-lock";
    HANDLE h = CreateFileW(lock.c_str(),DELETE,0,nullptr,CREATE_NEW,
                           FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    Require(h!=INVALID_HANDLE_VALUE,"Cannot reserve output (busy or read-only directory)");
    std::unique_ptr<void,decltype(&CloseHandle)> guard(h,CloseHandle);

    Folder job;
    const Path bspGame = prepare(job.root);
    Path root = job.root/"first";
    if (opt.serial) Build(opt,report,root,bspGame,false);
    else {
        try { Build(opt,report,root,bspGame,true); }
        catch (const std::exception &e) {
            if (report.stages.size()<2 || report.stages.front()->code!=0) throw;
            report.fallback=e.what();
            std::cerr << "Overlap rejected: " << e.what() << "\nRetrying serially\n";
            root = job.root/"retry";
            Build(opt,report,root,bspGame,false);
        }
    }
    Require(Read(root/"geometry"/opt.map.filename())==input && Read(opt.map)==input,
            "VMF changed during compile");
    const Path staged = root/"geometry"/lights.filename();
    Require(files::exists(lights)==hasLights && files::exists(staged)==hasLights &&
            (!hasLights || (Read(lights)==definition && Read(staged)==definition)),
            "Lighting file changed during compile");
    overlay.check();
    Path ready = root/"ready.bsp";
    // The job can be on another drive. Never copy over the last good BSP.
    Path next = out.wstring()+L".pending-"+Path(Unique()).wstring();
    Require(CopyFileW(ready.c_str(), next.c_str(), TRUE)!=0, "Cannot stage BSP beside VMF");
    if (!MoveFileExW(next.c_str(),out.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(next.c_str());
        throw std::runtime_error("Cannot publish BSP: close any open copy");
    }
}
} // namespace

int wmain(int argc, wchar_t **argv)
{
    Report report;
    for (int i=1;i<argc;++i)
        if (!_wcsicmp(argv[i],L"-json")) report.json=true;
    int rc = 2;
    try {
        Options options = Parse(argc,argv);
        if (options.help) {
            if (options.json) std::cout << "{\"help\":" << Json(Usage()) << "}\n";
            else std::cout << Usage();
            return 0;
        }
        report.verbose=options.verbose;
        report.dry=options.dryrun;
        rc=1;
        Execute(options,report);
        rc=0;
    } catch (const std::exception &e) {
        report.error=e.what();
    }
    report.finish(rc);
    return rc;
}
