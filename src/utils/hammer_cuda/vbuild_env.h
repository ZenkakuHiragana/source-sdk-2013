// Private GMod VBSP view of a vetted tool-only profile. The manifest
// pins the exact binaries and mount order tested by the profile author.
// It is not a VMT parser. Only list plain fixed reflections; reserve
// materials/__vbuild_fixed exclusively for these temporary aliases.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vbuild_env {
namespace fs = std::filesystem;

inline void fail(const std::string &what) { throw std::runtime_error("fixedenv: " + what); }

inline bool read(const fs::path &p, std::string &data) {
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(p, ec))) return false;
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    const auto n = f.tellg();
    if (n < 0 || n > (16 << 20)) return false;
    data.resize(size_t(n));
    f.seekg(0);
    return bool(f.read(data.data(), n));
}

inline std::string sha256(const std::string &data) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    UCHAR h[32];
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) throw std::runtime_error("fixedenv: BCrypt unavailable");
    NTSTATUS s = BCryptHash(alg, nullptr, 0, reinterpret_cast<PUCHAR>(const_cast<char *>(data.data())), ULONG(data.size()), h, sizeof h);
    BCryptCloseAlgorithmProvider(alg, 0);
    if (s < 0) throw std::runtime_error("fixedenv: SHA-256 failed");
    std::string hex;
    for (UCHAR c : h) { hex += "0123456789abcdef"[c >> 4]; hex += "0123456789abcdef"[c & 15]; }
    return hex;
}
inline std::vector<std::string> lines(const std::string &s) {
    std::vector<std::string> out(1);
    for (char c : s) {
        if (c == '\n') out.emplace_back();
        else if (c != '\r') out.back() += c;
    }
    if (out.back().empty()) out.pop_back();
    return out;
}
// Restrict the allowlist to short, two-component portable names.
inline bool validName(const std::string &name) {
    static const std::regex path("([a-z0-9_-]+)/([a-z0-9_-]+)");
    static const std::regex device("con|nul|prn|aux|com[0-9]|lpt[0-9]");
    std::smatch m;
    return name.size() <= 80 && std::regex_match(name, m, path) &&
        m[1] != "__vbuild_fixed" && !std::regex_match(m[1].str(), device) &&
        !std::regex_match(m[2].str(), device);
}

class Overlay {
public:
    int prepare(const fs::path &game, const fs::path &vbsp, const fs::path &output, bool dry) {
        inputs.clear();
        const char *files[] = {"vbsp.exe", "gameinfo.txt", "cfg/mount.cfg",
                               "bin/win64/game_shader_generic_garrysmod.dll"};
        // Unlike a game installation, a template has no local assets or
        // extra configuration that would be lost in the private job.
        constexpr size_t pins = sizeof(files) / sizeof(files[0]);
        constexpr size_t firstMaterial = pins + 1;
        constexpr size_t hashWidth = 64;
        std::set<std::string> want = {"vbuild-env.txt", "cfg", "bin", "bin/win64"};
        want.insert(files + 1, files + pins);
        for (auto &e : fs::recursive_directory_iterator(game)) {
            auto name = e.path().lexically_relative(game).generic_string();
            if (!want.erase(name) || fs::is_symlink(e.symlink_status()))
                fail("unexpected template entry " + name);
        }
        if (!want.empty()) fail("incomplete template");
        const auto list = lines(snapshot(game / "vbuild-env.txt"));
        if (list.size() <= firstMaterial || list.size() > firstMaterial + 4096)
            fail("expected profile pins, root and material list");
        listed = int(list.size() - firstMaterial);
        if (!dry && !fs::create_directory(output)) fail("expected a new job directory");
        for (size_t i = 0; i < pins; ++i) {
            const auto data = snapshot(i ? game / files[i] : vbsp);
            if (list[i] != inputs.back().hash + " " + files[i])
                fail(std::string(files[i]) + " changed; remove -fixedenv or revalidate the profile");
            if (!dry && i) write(output / files[i], data);
        }
        const auto &root = list[pins];
        if (root.size() > 220 || !std::regex_match(root, std::regex(R"([A-Za-z]:[/\\][ -~]+)")) ||
            !fs::is_directory(root))
            fail("expected absolute ASCII materials path");
        std::set<std::string> names;
        int count = 0;
        for (size_t i = firstMaterial; i < list.size(); ++i) {
            const auto &line = list[i];
            const auto name = line.size() > hashWidth + 1 ? line.substr(hashWidth + 1) : std::string();
            if (!validName(name) || line[hashWidth] != ' ' || !names.insert(name).second ||
                line.find_first_not_of("0123456789abcdef") != hashWidth)
                fail("bad or duplicate material at line " + std::to_string(i + 1));
            const auto path = fs::path(root) / (name + ".vmt");
            const auto hash = line.substr(0, hashWidth);
            std::string text;
            if (!read(path, text) || sha256(text) != hash) continue;
            inputs.push_back({path, hash});
            ++count;
            if (dry) continue;
            const auto alias = "materials/__vbuild_fixed/" + name + ".vmt";
            write(output / alias, text);
            write(output / ("materials/" + name + ".vmt"),
                  "\"patch\"\n{\n \"include\" \"" + alias + "\"\n}\n");
        }
        return count;
    }

    int entries() const { return listed; }

    void check() const {
        for (const auto &input : inputs) {
            std::string now;
            if (!read(input.source, now) || sha256(now) != input.hash)
                fail("input changed during build: " + input.source.string());
        }
    }

private:
    struct Input { fs::path source; std::string hash; };
    int listed = 0;
    std::vector<Input> inputs;

    std::string snapshot(const fs::path &file) {
        std::string text;
        if (!read(file, text)) fail("cannot read " + file.string());
        inputs.push_back({file, sha256(text)});
        return text;
    }

    static void write(const fs::path &p, const std::string &s) {
        if (p.native().size() >= MAX_PATH) fail("shorten the temporary job path");
        fs::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), (std::streamsize)s.size());
        f.close();
        if (!f) fail("cannot write " + p.string());
    }
};
} // namespace vbuild_env
