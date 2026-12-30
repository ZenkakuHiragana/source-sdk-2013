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
    std::vector<unsigned short> possible(width.size(),static_cast<unsigned short>(2*limit));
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

    // 50x50, 49x50, 49x49, ... Preserve the original linked-list
    // order within each pass, even when a later cell covers an earlier
    // one. A rejected candidate can still succeed at a smaller size.
    for (int rank=2*limit; rank>=2 && !active.empty(); --rank) {
        int w = rank/2, h = rank-w;
        std::size_t keep = 0;
        for (auto* cell : active) {
            unsigned id = cell->GetID();
            if (!width[id]) continue;
            if (possible[id]<rank) {
                active[keep++] = cell;
                continue;
            }
            auto* row = cell;
            int y = 0;
            for (; y<h && width[row->GetID()]>=w; ++y)
                row = row->GetConnectedNode(SOUTH);
            if (y<h) {
                // Even later passes cannot occupy this rectangle until
                // height <= y or width <= this row's remaining run.
                possible[id] = static_cast<unsigned short>(std::max(2*y,2*width[row->GetID()]+1));
                active[keep++] = cell;
                continue;
            }
            // If TestArea failed at (x,y) inside the loop then every
            // smaller candidate retaining x<w-1 AND y<h-1 must also
            // fail. Corner flags, neighbour pointers, the starting plane
            // and obstacle tests are the same; coverage can only grow.
            // Revisit as soon as this cell could touch a rim. Failures
            // outside that loop make no such inference.
            nextCoverRank = rank-1;
            if (!TestArea(cell,w,h)) {
                possible[id] = static_cast<unsigned short>(std::min(rank-1,nextCoverRank));
                active[keep++] = cell;
                continue;
            }
            if (BuildArea(cell,w,h)!=w*h)
                throw std::logic_error("unexpected SDK rectangle size");
            occupy(cell,w,h);
        }
        active.resize(keep);
    }
}
