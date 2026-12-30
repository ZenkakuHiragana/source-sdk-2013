// Included only in the SDK translation unit after CNavArea and CNavMesh.
// No engine singleton or thread pool is required by this standalone build.
constexpr int MAX_MAP_CLUSTERS = 65536;
class EnginePvs;
EnginePvs* engine = nullptr;
class EnginePvs {
    const vnav::Pvs& pvs;
    vnav::Byte* current = nullptr;
    std::vector<int> clusters;
public:
    explicit EnginePvs(const vnav::Pvs& data) : pvs(data) {
        if (engine) unsupported();
        engine = this;
    }
    EnginePvs(const EnginePvs&) = delete;
    ~EnginePvs() { engine = nullptr; }
    void ResetPVS(vnav::Byte* dest,int bytes) {
        if (bytes<int(pvs.stride)) throw std::logic_error("short SDK PVS mask");
        current = dest;
        std::fill_n(current,pvs.stride,vnav::Byte{0});
    }
    void AddOriginToPVS(const Vector& point) {
        int k = pvs.clusterAt(vec(point));
        if (k<0) return;
        const auto* row = pvs.bits.data()+std::size_t(k)*pvs.stride;
        for (unsigned j=0; j<pvs.stride; ++j) current[j] |= row[j];
    }
    bool CheckBoxInPVS(const Vector& lo,const Vector& hi,const vnav::Byte* bits,int bytes) {
        if (bits!=current || bytes<int(pvs.stride)) unsupported();
        if (pvs.bits.empty()) return true;
        pvs.boxClusters({vec(lo),vec(hi)},clusters);
        for (int k : clusters) if (bits[k/8] & (1u<<(k%8))) return true;
        return false;
    }
};

// NavVisPair_t selects an unordered pair by pointer. Equivalence is
// unchanged; use the two stable area IDs to select a CUtlHash bucket.
struct CVisPairHashFuncs {
    CVisPairHashFuncs(int) {}
    bool operator()(const NavVisPair_t& a,const NavVisPair_t& b) const {
        return a.pAreas[0]==b.pAreas[0] && a.pAreas[1]==b.pAreas[1];
    }
    unsigned operator()(const NavVisPair_t& pair) const {
        return HashIntAlternate(pair.pAreas[0]->GetID()) ^
               (HashIntAlternate(pair.pAreas[1]->GetID())*16777619u);
    }
};

struct {
    std::vector<CNavArea::AreaBindInfo> items;
    void PushItem(const CNavArea::AreaBindInfo& item) { items.push_back(item); }
    void PopItem(CNavArea::AreaBindInfo* to) { *to = items.back(); items.pop_back(); }
    int Count() const { return int(items.size()); }
} g_ComputedVis;

void ParallelProcess(const char*,CNavArea** data,int count,void (*worker)(CNavArea*&)) {
    for (int i=0; i<count; ++i) worker(data[i]);
}

void UTIL_TraceLine(const Vector& start,const Vector& end,unsigned mask,
                    CTraceFilterNoNPCsOrPlayer* filter,trace_t* result) {
    UTIL_TraceHull(start,end,vec3_origin,vec3_origin,mask,filter,result);
}
