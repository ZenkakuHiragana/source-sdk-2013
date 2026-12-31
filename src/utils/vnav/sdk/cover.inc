// Pre-filter only. SDK TestArea/BuildArea still determine all accepted
// shapes, marks, IDs and node ownership. See nav_generate.cpp:2907-3328.
void CNavMesh::filteredCover() {
    const int limit = nav_area_max_size.GetInt();
    if (limit<1 || limit>255) return CreateNavAreasFromNodes();

    // In the SDK list, IDs start at 1. A closed cell's EAST edge is
    // reciprocal. Thus each row is a chain, even at coincident XYs on
    // multiple floors. Store its remaining free width, capped at limit.
    std::vector<vnav::Byte> width(CNavNode::GetListLength()+1);
    std::vector<CNavNode*> active;
    for (auto* cell=CNavNode::GetFirst(); cell; cell=cell->GetNext()) {
        if (!cell->IsClosedCell() || cell->IsCovered()) continue;
        width.at(cell->GetID()) = 1;
        active.push_back(cell);
    }
    for (auto* cell : active) {
        if (width[cell->GetConnectedNode(EAST)->GetID()]) continue;
        int count = 0;
        for (;;) {
            width[cell->GetID()] = vnav::Byte(std::min(++count,limit));
            if (!cell->IsBiLinked(WEST)) break;
            cell = cell->GetConnectedNode(WEST);
            if (!width[cell->GetID()]) break;
        }
    }

    // BuildArea only covers the w*h cells (not their east/south rim).
    // The only other widths that shrink are directly to their west.
    auto occupy = [&](CNavNode* row,int w,int h) {
        for (int y=0; y<h; ++y, row=row->GetConnectedNode(SOUTH)) {
            auto* cell = row;
            for (int x=0; x<w; ++x, cell=cell->GetConnectedNode(EAST))
                width[cell->GetID()] = 0;
            cell = row;
            for (int n=1; n<limit && cell->IsBiLinked(WEST); ++n) {
                cell = cell->GetConnectedNode(WEST);
                auto& left = width[cell->GetID()];
                if (left<=n) break;
                left = vnav::Byte(n);
            }
        }
    };

    // The SDK tries rank = w+h in descending order: 50x50, 49x50,
    // 49x49, ... A row y with a free run of n requires h<=y OR w<=n:
    // rank <= max(2*y,2*n+1). Tighten this bound on the same walk,
    // without rechecking every row for each intermediate size.
    auto maxRank = [&](CNavNode* row,int cap) {
        const Vector normal = *row->GetNormal();
        const float d = -DotProduct(normal,*row->GetPosition());
        for (int y=0; 2*y<cap; ++y) {
            int run = width[row->GetID()];
            cap = std::min(cap,std::max(2*y,2*run+1));
            if (!run || cap<=2) break;
            row = row->GetConnectedNode(SOUTH);
            // TestArea (nav_generate.cpp:3069-3079) checks the west
            // edge after each full row, including the final SW point.
            // A failed step to y+1 forbids h>y except for a 1x1 area.
            if (std::abs(DotProduct(*row->GetPosition(),normal)+d)>5.f)
                return std::max(2,2*y);
        }
        return cap;
    };

    // One bit per closed cell per pass, in SDK list order. A candidate
    // appears again only at its next possible size. Earlier placements
    // can still invalidate it, but can never increase a free width.
    using Word = std::uint64_t;
    const auto stride = (active.size()+63)/64;
    std::vector<Word> due((2*limit+1)*stride);
    auto defer = [&](std::size_t i,int rank) {
        if (rank>=2) due[rank*stride+i/64] |= Word{1}<<(i%64);
    };
    // TestArea rejects a blocked SE corner even for a 1x1 area.
    for (std::size_t i=0; i<active.size(); ++i)
        if (!active[i]->m_isBlocked[SOUTH_EAST]) defer(i,2*limit);

    for (int rank=2*limit; rank>=2; --rank) {
        int w = rank/2, h = rank-w;
        for (std::size_t k=0; k<stride; ++k) {
            for (Word bits=due[rank*stride+k]; bits; bits &= bits-1) {
                auto i = k*64+std::countr_zero(bits);
                auto* cell = active[i];
                if (!width[cell->GetID()]) continue;
                int cap = maxRank(cell,rank);
                if (cap<rank) {
                    defer(i,cap);
                    continue;
                }
                // An SDK failure at (x,y) persists while the cell is
                // interior on its east and south sides. Retry when it
                // could reach either rim. Other failures skip no sizes.
                nextCoverRank = rank-1;
                if (!TestArea(cell,w,h)) {
                    defer(i,std::min(rank-1,nextCoverRank));
                    continue;
                }
                if (BuildArea(cell,w,h)!=w*h)
                    throw std::logic_error("unexpected SDK rectangle size");
                occupy(cell,w,h);
            }
        }
    }
}
