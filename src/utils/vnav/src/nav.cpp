#include "vnav.h"
#include "visibility.h"

#include <bit>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace vnav {
namespace {
// Serialize each field separately: no compiler padding in .nav files.
struct Writer {
    std::FILE* file;
    std::array<Byte,64*1024> data;
    std::size_t used = 0;
    bool failed = false;
    explicit Writer(std::FILE* f) : file(f) {}
    void flush() {
        if (used && !failed) failed = std::fwrite(data.data(),1,used,file) != used;
        used = 0;
    }
    void u8(Byte n) {
        if (used == data.size()) flush();
        data[used++] = n;
    }
    void u16(std::uint16_t n) { u8(Byte(n)); u8(Byte(n >> 8)); }
    void u32(std::uint32_t n) { u16(std::uint16_t(n)); u16(std::uint16_t(n >> 16)); }
    void number(float x) { u32(std::bit_cast<std::uint32_t>(x)); }
    void position(Point p, float z) { number(p.x); number(p.y); number(z); }

    void area(std::size_t index, const Mesh& mesh, const Visibility& visibility) {
        const auto& a = mesh[index];
        u32(a.id);
        u32(a.attributes);
        position({a.bounds.left, a.bounds.top}, a.z[0]);
        position({a.bounds.right, a.bounds.bottom}, a.z[2]);
        number(a.z[1]); number(a.z[3]); // NE and SW
        for (const auto& side : a.adjacent) {
            u32(Id(side.size()));
            for (auto i : side) u32(mesh[i].id);
        }
        u8(Byte(a.spots.size()));
        for (auto spot : a.spots) {
            u32(spot.id);
            position(spot.pos, spot.z);
            u8(spot.flags);
        }
        u32(Id(a.encounters.size()));
        for (const auto& path : a.encounters) {
            u32(path.from); u8(path.fromDir);
            u32(path.to); u8(path.toDir);
            u8(Byte(path.order.size()));
            for (const auto& sight : path.order) {
                u32(sight.spot);
                u8(sight.t);
            }
        }
        u16(0); // unnamed place
        for (auto& way : a.ladders) {
            u32(Id(way.size()));
            for (Id id : way) u32(id);
        }
        number(0); number(0); // no team-specific arrival times
        for (int i = 0; i < 4; ++i) number(1); // GMod default lighting
        if (visibility.rows.empty()) {
            u32(0); u32(0);
        } else {
            const auto& row = visibility.rows[index];
            u32(Id(row.size()));
            row.each([&](Sight entry) {
                u32(visibility.targets[entry.rank]);
                u8(entry.flags);
            });
            u32(row.inherit);
        }
    }
};
} // namespace

void save(const std::filesystem::path& output, const World& world, const Mesh& mesh,
          std::span<const Ladder> ladders, const Visibility& visibility) {
    // Exclusive create, not an exists()/open() pair. A reference NAV may be
    // beside the input BSP and must never be overwritten, even on reruns.
#ifdef _WIN32
    std::FILE* f = nullptr;
    auto err = _wfopen_s(&f, output.c_str(), L"wbx");
#else
    auto* f = std::fopen(output.c_str(), "wbx");
    int err = errno;
#endif
    if (!f) throw std::system_error(err, std::generic_category(), "cannot create new NAV");
    Writer w(f);
    w.u32(0xfeedface);
    w.u32(16); w.u32(0);
    w.u32(world.bspSize);
    w.u8(!visibility.rows.empty());
    w.u16(0); w.u8(1); // empty place directory with unnamed areas
    w.u32(Id(mesh.size()));
    for (std::size_t i=0; i<mesh.size(); ++i) w.area(i,mesh,visibility);
    w.u32(Id(ladders.size()));
    Id id = 0;
    for (const auto& ladder : ladders) {
        // CNavLadder::Save, v16. Only a forward top exit is supported.
        const auto& path = ladder.path;
        w.u32(++id);
        w.number(path.width);
        w.position(path.face,path.exit.z);
        w.position(path.face,path.approach.z);
        w.number(path.exit.z-path.approach.z);
        w.u32(path.facing);
        w.u32(ladder.top);
        w.u32(0); w.u32(0); w.u32(0); // left, right, behind
        w.u32(ladder.bottom);
    }

    w.flush();
    if (std::fclose(f) || w.failed) {
        std::error_code ec;
        std::filesystem::remove(output, ec);
        throw std::runtime_error("unable to write NAV");
    }
}
}
