"""Run from an x64 MSVC prompt: python check_probe.py path/to/vbuild.exe.

No game or content needed. The real driver coordinates fake compilers. Event
files force the probe to win; VVIS always fails before any BSP can be accepted.
A separate serial test checks which VVIS cache messages reach the caller.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CHILD = r'''
#include <windows.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int wmain(int argc, wchar_t **argv)
{
    std::vector<std::wstring> args(argv + 1, argv + argc);
    auto has = [&](const wchar_t *s) {
        for (auto &a : args) if (a == s) return true;
        return false;
    };
    if (!_wgetenv(L"PROBE_CHECK") || !std::getenv("PROBE_MODE")) return 5;
    fs::path root = _wgetenv(L"PROBE_CHECK");
    auto wait = [&](fs::path path) {
        ULONGLONG start = GetTickCount64();
        while (!fs::exists(root / path)) {
            if (GetTickCount64() - start > 15000) return false;
            Sleep(5);
        }
        return true;
    };
    auto mark = [&](const std::string &tag) { std::ofstream(root / tag).put('1'); };
    auto prt = fs::path(args.back() + L".prt");
    auto exe = fs::path(argv[0]).filename();
    std::string mode = std::getenv("PROBE_MODE");
    if (exe == L"vbsp.exe") {
        const bool probe = has(L"-dxlevel");
        const bool retry = fs::current_path().parent_path().filename() == L"retry";
        if (retry) { mark("serial.retry"); return 9; }
        if (!probe && mode != "cache" && !wait("visibility.started")) return 8;
        if (!probe && mode == "failure") { mark("normal.failed"); return 1; }
        auto pending = prt.wstring() + L".tmp";
        std::ofstream(pending) << "PRT1\n2\n1\n3 0 1 (0 0 "
                               << (probe && mode == "different" ? 1 : 2)
                               << ") (1 0 0) (0 1 0)\n";
        fs::rename(pending, prt);
        if (probe) { wait("never"); return 7; }  // Parent retires this child.
        std::string data(1036, 0);
        data.replace(0, 4, "VBSP");
        data[4] = 20;
        std::ofstream(fs::path(args.back() + L".bsp"), std::ios::binary) << data;
        std::cout << "1 second elapsed\n";
        return 0;
    }
    if (exe == L"vvis.exe" && has(L"-viscache")) {
        std::cout << "PortalFlow cache: miss; solving normally.\n"
                     "PortalFlow cache: could not publish rows; keeping the computed result.\n";
        return 3;
    }
    if (exe == L"vvis.exe" && has(L"-early_prt")) {
        auto dir = fs::current_path().filename().string();
        std::string row;
        std::ifstream input(prt);
        for (int i=0; i<4; ++i) if (!std::getline(input,row)) return 6;
        mark(dir + (row.find("(0 0 1)") == std::string::npos ? ".normal" : ".hint"));
        mark(dir + ".started");
        char c;
        if (std::cin.get(c) && c == 'B') mark(dir + ".released");
    }
    return 3;
}
'''


def check(binary, fake, root, mode):
    case = root / mode
    case.mkdir()
    vmf, bsp = case / "test.vmf", case / "test.bsp"
    vmf.write_bytes(b"fixture")
    bsp.write_bytes(b"previous")
    env = dict(os.environ, PROBE_CHECK=str(case), PROBE_MODE=mode, PI_SCRATCHPAD=str(case))
    args = [binary, "-json", "-probeprt", "-game", root, "-bin", root,
            "-vbsp", fake, vmf]
    result = subprocess.run(args, env=env, capture_output=True, timeout=45)
    try:
        doc = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError(mode, result.stdout[-500:], result.stderr[-500:]) from exc
    expected = {"test.vmf", "test.bsp", "visibility.started"}
    if mode == "different":
        expected.update(("visibility.hint", "confirmed.started", "confirmed.normal",
                         "confirmed.released"))
        state = "rejected"
    else:
        expected.add("visibility.normal")
        expected.add("normal.failed" if mode == "failure" else "visibility.released")
        state = "pending" if mode == "failure" else "matched"
    if mode != "failure":
        expected.add("serial.retry")
    observed = {path.name for path in case.iterdir()}
    if not (doc["exit"] == result.returncode == 1 and doc["probe"] == state
            and observed == expected and bsp.read_bytes() == b"previous"):
        raise RuntimeError(mode, doc, observed, expected)
    print("PASS", mode)


def check_cache_warning(binary, root):
    # Fail deliberately after the diagnostics. The miss itself is not a warning.
    case = root / "cache"
    case.mkdir()
    vmf = case / "test.vmf"
    vmf.write_bytes(b"fixture")
    env = dict(os.environ, PROBE_CHECK=str(case), PROBE_MODE="cache", PI_SCRATCHPAD=str(case))
    args = [binary, "-serial", "-json", "-viscache", case, "-game", root,
            "-bin", root, "-vbsp", root / "vbsp.exe", vmf]
    result = subprocess.run(args, env=env, capture_output=True, timeout=45)
    doc = json.loads(result.stdout)
    stage = doc["stages"][-1]
    marker = "PortalFlow cache: could not publish rows;"
    if not (doc["exit"] == result.returncode == 1 and stage["name"] == "VVIS"
            and stage["exit"] == 3 and len(stage["warnings"]) == 1
            and stage["warnings"][0].startswith(marker)
            and b"[VVIS] " + marker.encode() in result.stderr):
        raise RuntimeError("cache warning", stage, result.stderr[-500:])
    print("PASS cache warning")


def main(binary):
    with tempfile.TemporaryDirectory(prefix="probe test ", dir=os.getenv("PI_SCRATCHPAD")) as d:
        root = Path(d).resolve()
        (root / "child.cpp").write_text(CHILD, encoding="ascii")
        subprocess.run(["cl", "/nologo", "/EHsc", "/std:c++17", "/MT", "child.cpp"],
                       cwd=root, check=True, timeout=60)
        for name in ("vbsp", "vvis", "vrad"):
            (root / (name + ".exe")).hardlink_to(root / "child.exe")
        for name in ("gameinfo.txt", "vvis_dll.dll", "vrad_dll.dll", "hammer_cuda.dll"):
            (root / name).touch()
        for mode in ("different", "same", "failure"):
            check(binary, root / "vbsp.exe", root, mode)
        check_cache_warning(binary, root)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
