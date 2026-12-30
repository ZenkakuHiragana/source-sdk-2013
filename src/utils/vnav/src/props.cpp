#include "props.h"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace vnav {
namespace {
using Path = std::filesystem::path;
using Buffer = std::vector<Byte>;
using View = std::span<const Byte>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// BSP, VPK and PHY structures are all little endian. Some records have
// two-byte or even byte alignment and cannot be reinterpreted in place.
template<typename T> T field(View data, std::size_t at) {
    check(at <= data.size() && sizeof(T) <= data.size()-at,"truncated prop data");
    T value;
    std::memcpy(&value,data.data()+at,sizeof(value));
    return value;
}

struct Reader {
    View bytes;
    View take(std::size_t n) {
        check(n <= bytes.size(),"truncated prop record");
        View start = bytes.first(n);
        bytes = bytes.subspan(n);
        return start;
    }
    template<class T> T get() { return field<T>(take(sizeof(T)),0); }
    std::string_view name() {
        auto end = std::find(bytes.begin(),bytes.end(),0);
        check(end != bytes.end(),"unterminated prop name");
        auto s = take(std::size_t(end-bytes.begin())+1);
        return {reinterpret_cast<const char*>(s.data()),s.size()-1};
    }
};

std::string key(std::string path) {
    for (char& ch : path) {
        if (ch >= 'A' && ch <= 'Z') ch += 'a'-'A';
        if (ch == '\\') ch = '/';
    }
    return path;
}

Buffer read(const Path& path, std::uint64_t offset, std::size_t n) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if (!f) throw std::runtime_error("cannot read model source: "+path.string());
    const std::streamoff end = f.tellg();
    check(end >= 0 && offset+n <= std::uint64_t(end),"invalid model source range");
    Buffer b(n);
    f.seekg(std::streamoff(offset));
    check(bool(f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n))),"short model source read");
    return b;
}

// The only filenames opened are the specified directory VPK and its
// numbered siblings. A model name from an untrusted BSP is just a key.
using Assets = std::map<std::string,Buffer,std::less<>>;
void collect(const Path& path, Assets& wanted) {
    const auto filename = path.filename().string();
    check(filename.ends_with("_dir.vpk"),"expected a *_dir.vpk file");
    auto header = read(path,0,12);
    auto version = field<Id>(header,4), length = field<Id>(header,8);
    check(field<Id>(header,0)==0x55aa1234 && (version==1 || version==2) &&
          length <= 128*1024*1024, "unsupported VPK header");
    unsigned base = version==1 ? 12 : 28;
    auto tree = read(path,base,length);
    Reader r{tree};
    for (;;) {
        auto ext = r.name();
        if (ext.empty()) break;
        for (;;) {
            auto dir = r.name();
            if (dir.empty()) break;
            for (;;) {
                auto stem = r.name();
                if (stem.empty()) break;
                r.take(4); // CRC
                auto preload = r.get<std::uint16_t>(), part = r.get<std::uint16_t>();
                auto offset = r.get<Id>(), size = r.get<Id>();
                check(r.get<std::uint16_t>() == 0xffff,"invalid VPK directory entry");
                auto prefix = r.take(preload);
                if (ext != "phy" && ext != "mdl") continue;
                auto it = wanted.find(key(std::string(dir)+"/"+std::string(stem)+"."+std::string(ext)));
                if (it == wanted.end() || !it->second.empty()) continue;
                // Only the fixed hull fields from the MDL header are needed.
                if (ext == "mdl") {
                    prefix = prefix.first(std::min<std::size_t>(prefix.size(),128));
                    size = std::min(size,128u-unsigned(prefix.size()));
                }
                check(size <= 32*1024*1024, "PHY too large");
                Path source = path;
                std::uint64_t start = offset;
                if (part == 0x7fff) start += base+length;
                else {
                    std::ostringstream s;
                    s << filename.substr(0,filename.size()-7) << std::setfill('0')
                      << std::setw(3) << part << ".vpk";
                    source.replace_filename(s.str());
                }
                auto& data = it->second;
                data.assign(prefix.begin(),prefix.end());
                if (size) {
                    auto tail = read(source,start,size);
                    data.insert(data.end(),tail.begin(),tail.end());
                }
            }
        }
    }
}

// Resolve only model keys beneath an explicitly supplied content root.
// Never follow a link outside the root; BSP names do not select a drive,
// a network share, a parent directory or an alternate data stream.
void loose(const Path& mount, Assets& wanted) {
    const Path base = std::filesystem::canonical(mount);
    check(std::filesystem::is_directory(base),"expected a content directory");
    for (auto& [model,bytes] : wanted) {
        if (!bytes.empty()) continue;
        auto path = base/Path(model);
        if (!std::filesystem::exists(path)) continue;
        path = std::filesystem::canonical(path);
        const auto relative = path.lexically_relative(base);
        check(!relative.empty() && *relative.begin() == "models" && std::filesystem::is_regular_file(path),
              "model outside the mounted models directory");
        auto size = std::filesystem::file_size(path);
        if (model.ends_with(".mdl")) size = std::min<std::uintmax_t>(128,size);
        check(size && size <= 32*1024*1024,"invalid model size");
        bytes = read(path,0,std::size_t(size));
    }
}

struct Transform {
    Vec origin, forward, left, up;
    explicit Transform(const Prop& p) : origin(p.origin) {
        // Source QAngle: yaw about Z, pitch about Y, roll about X.
        Vec angles = p.angles*(std::numbers::pi_v<float>/180);
        float cy = std::cos(angles.y), sy = std::sin(angles.y);
        float cp = std::cos(angles.x), sp = std::sin(angles.x);
        float cr = std::cos(angles.z), sr = std::sin(angles.z);
        forward = {cp*cy,cp*sy,-sp};
        left = {sr*sp*cy-cr*sy,sr*sp*sy+cr*cy,sr*cp};
        up = {cr*sp*cy+sr*sy,cr*sp*sy-sr*cy,cr*cp};
    }
    Vec rotate(Vec p) const { return forward*p.x+left*p.y+up*p.z; }
    Vec point(Vec p) const { return origin+rotate(p); }
};

// Form normals in model space. Translating first can round distinct
// vertices together (e.g. a thin cabinet panel thousands of units away)
// and turn a valid ledge into a degenerate or apparently concave one.
void addConvex(Collision& scene, const std::vector<Vec>& points, const Transform& place) {
    const Vec anchor = points.front();
    Vec center{};
    Bounds box{place.point(anchor),place.point(anchor)};
    for (auto p : points) {
        center = center+(p-anchor);
        box.include(place.point(p));
    }
    center = center*(1.f/float(points.size()));
    std::vector<Halfspace> planes;
    auto plane = [&](Vec n, Vec point, bool bevel, bool outline = false) {
        if (n.lengthSq() < 1e-10f) return;
        n = n.unit();
        if (n.dot((point-anchor)-center) < 0) n = n*(-1);
        for (auto p : points) {
            if (n.dot(p-point) > epsilon) {
                if (bevel || outline) return; // internal diagonal or non-silhouette edge
                throw std::runtime_error("invalid non-convex PHY ledge");
            }
        }
        n = place.rotate(n);
        float d = n.dot(place.point(point));
        for (const auto& h : planes)
            if ((n-h.normal).lengthSq() < 1e-10f && std::abs(d-h.distance) < .002f) return;
        planes.push_back({n,d,bevel});
    };
    // Face normals before bevels: rays must still see a shared plane.
    for (std::size_t i = 0; i < points.size(); i += 3)
        plane((points[i+1]-points[i]).cross(points[i+2]-points[i]),points[i],false);
    if (planes.size() < 4 && !planes.empty()) {
        // Some valid IVPS leaves are zero-thickness panels: triangles
        // on both sides, but no triangles along the rim. Keep the panel
        // and construct supporting side planes from its external edges.
        Vec worldNormal = planes.front().normal;
        Vec normal{place.forward.dot(worldNormal), place.left.dot(worldNormal),
                   place.up.dot(worldNormal)};
        for (auto point : points)
            check(std::abs(normal.dot(point-anchor)) < .0005f,"degenerate PHY convex");
        float d = worldNormal.dot(place.point(anchor));
        planes = {{worldNormal,d,false},{worldNormal*(-1),-d,false}};
        for (std::size_t i = 0; i < points.size(); i += 3)
            for (int j = 0; j < 3; ++j) {
                Vec a = points[i+j], b = points[i+(j+1)%3];
                plane((b-a).cross(normal),a,false,true);
            }
        check(planes.size() >= 5,"invalid PHY panel");
    }
    check(planes.size() >= 4,"degenerate PHY convex");
    // Sweep bevels are perpendicular to world axes in this local frame.
    const Vec axes[] = {{place.forward.x,place.left.x,place.up.x},
                        {place.forward.y,place.left.y,place.up.y},
                        {place.forward.z,place.left.z,place.up.z}};
    for (std::size_t i = 0; i < points.size(); i += 3) {
        for (int j = 0; j < 3; ++j) {
            Vec p = points[i+j], q = points[i+(j+1)%3];
            for (auto axis : axes) plane((q-p).cross(axis),p,true);
        }
    }
    scene.addBrush(box,allQueries,planes);
}

void convex(Collision& scene, View bytes, std::size_t offset, const Transform& place) {
    // Compact ledge: point table (relative), client data, flags, triangle count.
    const std::int64_t start = std::int64_t(offset)+field<int>(bytes,offset);
    auto count = field<std::uint16_t>(bytes,offset+12);
    check(start >= 0 && count >= 4 && count <= 2048,"invalid PHY convex");
    std::vector<Vec> points;
    points.reserve(3*count);
    for (int i = 0; i < count; ++i) {
        auto tri = offset+16+16*i;
        for (int e = 0; e < 3; ++e) {
            auto k = field<std::uint16_t>(bytes,tri+4+4*e);
            Vec v = field<Vec>(bytes,std::size_t(start)+16*k);
            Vec p = Vec{v.x,v.z,-v.y}*(1/.0254f); // IVP metres -> Source inches
            check(p.lengthSq() <= 3.0f*32768*32768,"invalid PHY point");
            points.push_back(p);
        }
    }
    addConvex(scene,points,place);
}

void physics(Collision& scene, View bytes, const Prop& prop) {
    check(field<int>(bytes,0)==16 && field<int>(bytes,8)==1,"expected a single PHY solid");
    auto length = field<Id>(bytes,16);
    check(length >= 48 && length <= bytes.size()-20,"invalid PHY solid length");
    // Older models store the compact IVPS surface directly, without
    // the 28-byte VPHY envelope. Validate the same tree in both cases.
    View surface = bytes.subspan(20,length);
    if (field<Id>(surface,0)==0x59485056) {
        check(length >= 76 && field<std::uint16_t>(surface,4)==0x100 &&
              field<std::uint16_t>(surface,6)==0,"unsupported VPHY surface");
        auto payload = field<Id>(surface,8);
        check(payload >= 48 && payload <= length-28,"invalid PHY data size");
        surface = surface.subspan(28,payload);
    }
    const auto size = surface.size();
    check(field<Id>(surface,44)==0x53505649,"expected IVPS collision data");
    auto root = field<Id>(surface,32);
    check(root >= 48 && root < size,"invalid PHY root");
    const Transform place(prop);
    // Internal nodes may also carry a coarse hull. Using it would block
    // space between independent convex pieces, e.g. under an arch.
    std::vector<std::size_t> pending{root};
    std::vector<bool> visited((size-root)/28);
    while (!pending.empty()) {
        auto node = pending.back();
        pending.pop_back();
        auto index = (node-root)/28;
        check((node-root)%28 == 0 && index < visited.size() && !visited[index],"invalid PHY tree");
        visited[index] = true;
        auto right = field<Id>(surface,node);
        if (right) {
            pending.push_back(node+right);
            pending.push_back(node+28);
        } else {
            auto offset = std::int64_t(node)+field<int>(surface,node+4);
            check(offset >= 48 && offset < root,"invalid PHY ledge offset");
            convex(scene,surface.first(root),std::size_t(offset),place);
        }
    }
}
void hull(Collision& scene, View data, const Prop& p) {
    check(field<Id>(data,0) == 0x54534449 && field<int>(data,4) >= 44 &&
          field<int>(data,4) <= 49,"unsupported studio model header");
    const Vec lo = field<Vec>(data,104), hi = field<Vec>(data,116);
    check(lo.x<hi.x && lo.y<hi.y && lo.z<hi.z &&
          lo.lengthSq() < 1e9f && hi.lengthSq() < 1e9f,"invalid MDL hull");
    if (p.bbox || p.angles.lengthSq() == 0) {
        // SOLID_BBOX remains axis-aligned. A non-rotated fallback has
        // the same geometry but was explicitly requested as approximation.
        scene.addBrush({p.origin+lo,p.origin+hi},allQueries,{});
        return;
    }
    const Transform t(p);
    std::array<Vec,8> corners;
    for (int k = 0; k < 8; ++k) {
        corners[k] = {k&1 ? hi.x : lo.x,k&2 ? hi.y : lo.y,k&4 ? hi.z : lo.z};
    }
    // Keep the rotated box, not its much larger axis-aligned enclosure.
    std::vector<Vec> points;
    for (auto i : {0,1,3,0,3,2, 4,5,7,4,7,6, 0,1,5,0,5,4,
                   2,3,7,2,7,6, 0,2,6,0,6,4, 1,3,7,1,7,5}) {
        points.push_back(corners[i]);
    }
    addConvex(scene,points,t);
}
} // namespace

std::vector<Prop> readProps(View data, unsigned version) {
    Reader r{data};
    auto count = r.get<Id>();
    check(count <= 65536,"invalid prop dictionary size");
    auto names = r.take(std::size_t(count)*128);
    auto leaves = r.get<Id>();
    r.take(std::size_t(leaves)*2);
    auto instances = r.get<Id>();
    if (instances == 0 && r.bytes.empty()) return {};
    // Source 2013 sprp record sizes, not the similarly numbered CS:GO variant.
    unsigned stride = version==4 ? 56 : version==5 ? 60 : version==6 ? 64 : version==10 ? 72 : 0;
    check(stride && instances <= 65536 && instances*stride==r.bytes.size(),"unsupported sprp layout");
    std::vector<Prop> result;
    for (Id i = 0; i < instances; ++i) {
        auto record = r.take(stride);
        auto model = field<std::uint16_t>(record,24);
        auto first = field<std::uint16_t>(record,26);
        auto length = field<std::uint16_t>(record,28);
        check(model < count && unsigned(first)+length <= leaves,"invalid prop record");
        if (!record[30]) continue; // SOLID_NONE
        check(record[30]==6 || record[30]==2,"unsupported static prop solid type");
        Reader entry{names.subspan(128*model,128)};
        auto name = key(std::string(entry.name()));
        check(name.starts_with("models/") && name.ends_with(".mdl"),"unexpected prop model name");
        check(name.find("..")==std::string::npos && name.find(':')==std::string::npos &&
              name.find("//")==std::string::npos,"invalid model key");
        Vec pos = field<Vec>(record,0), angles = field<Vec>(record,12);
        check(pos.lengthSq() <= 3.f*16384*16384 && angles.lengthSq() <= 1e12f,"invalid prop pose");
        result.push_back({name,pos,angles,record[30]==2});
    }
    return result;
}

void addProps(Collision& scene, const std::vector<Prop>& props, const Input& options) {
    Assets assets;
    auto phy = [](const Prop& p) { return p.model.substr(0,p.model.size()-4)+".phy"; };
    for (const auto& p : props) {
        if (!p.bbox) assets.try_emplace(phy(p));
        if (p.bbox || options.approximateProps) assets.try_emplace(p.model);
    }
    for (const auto& mount : options.mounts) loose(mount,assets);
    for (const auto& path : options.vpks) {
        if (std::all_of(assets.begin(),assets.end(),[](const auto& item) {
            return !item.second.empty();
        })) break;
        collect(path,assets);
    }
    std::set<std::string> approximations;
    for (const auto& p : props) {
        if (!p.bbox) {
            const auto& data = assets.at(phy(p));
            if (!data.empty()) {
                try { physics(scene,data,p); }
                catch (const std::runtime_error& error) {
                    throw std::runtime_error(phy(p)+": "+error.what());
                }
                continue;
            }
            if (!options.approximateProps)
                throw std::runtime_error("missing "+phy(p)+"; supply -game garrysmod, --mount root or --vpk *_dir.vpk");
            approximations.insert(p.model);
        }
        const auto& model = assets.at(p.model);
        if (model.empty()) throw std::runtime_error("missing MDL for prop hull: "+p.model);
        hull(scene,model,p);
    }
    for (const auto& name : approximations)
        std::cerr << "Warning: no PHY; approximating collision with MDL hull: " << name << '\n';
}
}
