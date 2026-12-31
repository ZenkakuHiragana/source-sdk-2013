// Only fresh, ladder-free generation. ConnectTo is the sole writer adding
// an exit. Incoming-only entries also originate from such an exit. Keep
// both endpoints until either retires: Disconnect can leave an incoming
// reference on either side, and links need not be reciprocal.
void CNavArea::remember(CNavArea* other) {
    const auto it = std::lower_bound(contacts.begin(),contacts.end(),other,
        [](auto* a, auto* b) { return a->GetID() < b->GetID(); });
    if (it==contacts.end() || *it!=other) contacts.insert(it,other);
}

std::span<CNavArea* const> CNavArea::referrers() const {
    if (TheNavMesh->indexed) return contacts;
    return {TheNavAreas.Base(),std::size_t(TheNavAreas.Count())};
}

// The merge and jump deletion loops do not iterate the master list;
// the square-up cursor skips tombstones. DestroyArea still retires and
// updates its contacts and the spatial grid at the original instant.
void CNavMesh::compactAreas() {
    int live = 0;
    FOR_EACH_VEC(TheNavAreas,i) {
        auto* area = TheNavAreas[i];
        if (!area->retired) TheNavAreas[live++] = area;
    }
    TheNavAreas.RemoveMultipleFromTail(TheNavAreas.Count()-live);
}

void CNavMesh::mergeLocal() {
    // Same order as TheNavAreas: initial IDs strictly increase, merge
    // erases without reordering and never allocates a new area.
    std::set<unsigned> pending;
    FOR_EACH_VEC(TheNavAreas,i) {
        auto id = TheNavAreas[i]->GetID();
        if (id!=unsigned(i+1)) throw std::logic_error("unexpected initial SDK area order");
        pending.emplace_hint(pending.end(),id);
    }
    while (!pending.empty()) {
        auto* area = &areas[*pending.begin()-1];
        pending.erase(pending.begin());
        if (area->retired || !tryMerge(area)) continue;
        // Only the survivor changed shape. Every source redirected from
        // the removed area now references the survivor too. Earlier IDs
        // get another chance BEFORE later ones, even across a one-way drop.
        pending.insert(area->GetID());
        for (auto* adj : area->contacts)
            if (!adj->retired) pending.insert(adj->GetID());
    }
    compactAreas();
}
