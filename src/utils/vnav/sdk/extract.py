"""Select SDK 2013 source verbatim, never edit or copy the game tree.

Ranges are inclusive in 390fc4cd. Pin the entire inputs (including code
outside the ranges) so an SDK update cannot silently move a cut point.
"""
from hashlib import sha256
from pathlib import Path
import sys


DIGESTS = {
    "nav_ladder.cpp": "185a84c2ce9cbef092e2bd88ae213a13d8997faa74ed9824d2f55329c9ca3a30",
    "nav_ladder.h": "8a34caeec7e4b5fcc90c0fb2420ad3a6d8a9f218ff660cd4d45feba7556d253b",
    "nav.h": "61131cd6c28b06579cf1e894b969f4394e39627ae9b37ebf8be80a7f585c4095",
    "nav_node.h": "ad9cfc07c1ade8c13347db608ea72d26c73309aeaeb177c7960d88a2af58a78f",
    "nav_node.cpp": "378d1ef49445fb37020ed6a25a16f83bb9229f4552f124bbf0edd07889edfde8",
    "nav_area.h": "b4aba138710c5f93475e2e1c72037ada5f427f7a6ec25f9c3327b14f329fbac3",
    "nav_area.cpp": "acc096cf559095c7ff91015d55e6f9f579ee69ccba3a8f57b63c5c059163d1ab",
    "nav_mesh.cpp": "3ac45090362a18582fb7b91fb08d60f506659ac25a1cc6c4d99ce3767bc7d977",
    "nav_mesh.h": "e8c829eb3bc018c5cd1fc7544023090c184e3e1209b80a1c83d0283dc1fdf36f",
    "nav_generate.cpp": "df1b037ce161d23cf7c5032516f94ebce2f8b2fd6d8a77401b209688f45a263c",
    "nav_edit.cpp": "43f89aeb4bf789936bc78a215f24261c30557fa9aab4e1f5d5c5728abbfb77cc",
}


def read(server):
    files = {}
    for name, expected in DIGESTS.items():
        data = (server / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            raise SystemExit(f"{name} is not the pinned SDK source (390fc4cd); review the ranges first")
        files[name] = data.splitlines(keepends=True)
    return files


def extract(server, dest):
    files = read(server)

    def select(name, *spans):
        result = [b"// Generated from SDK 2013, see sdk/extract.py.\n", *files[name][:6]]
        for first, last in spans:
            result.append(f'#line {first} "game/server/{name}"\n'.encode())
            result.extend(files[name][first-1:last])
            result.append(b"\n")
        return b"".join(result)

    # nav_node.h itself is included directly. Supply only the independent
    # parts of nav.h, not its doors.h / modelentities.h dependency tree.
    types = select("nav.h", (22, 55), (63, 64), (78, 116), (138, 146), (239, 281),
                   (284, 294), (333, 387), (391, 395), (402, 407))
    types += select("nav.h", (160, 162), (175, 194), (212, 217), (226, 231))
    types += select("nav_area.h", (44, 48), (67, 89), (96, 106), (762, 762))
    # Omit CUtlBuffer declarations; the VNAV writer handles serialization.
    types += select("nav_area.h", (113, 131), (137, 167), (176, 200))
    types += select("nav_mesh.h", (41, 59), (174, 185))
    members = select("nav_mesh.h", (528, 540), (562, 621), (685, 744))
    members += select("nav_mesh.h", (972, 984))
    # Engine entity discovery differs in GMod. Use only validated, static
    # func_useableladder paths, then run the SDK searches and fixups.
    types += b"class CNavLadder { public:\n"
    types += select("nav_ladder.h", (48, 57), (63, 67), (71, 71), (74, 76), (100, 100), (103, 114))
    types += b"NavDirType GetDir() const { return m_dir; } };\n"
    # Use the existing plain CUtlVector branch: the other one asks the game allocator for allocation sizes.
    visibility = select("nav_area.h", (492, 517), (520, 520), (740, 742), (747, 747), (750, 754))
    # At zero lift the SDK sets all four ground offsets to zero if
    # every corner has room to stand. Otherwise use the full tests.
    body = select("nav_node.cpp", (23, 93))
    body += b"""if (auto slot = TheNavMesh->gridSlot(m_pos)) {
        m_nextAtXY = *slot;
        *slot = this;
        return;
    }
"""
    body += select("nav_node.cpp", (94, 133), (136, 143), (259, 283))
    # Only the corner checks use mins/maxs. The upward hull uses the
    # same node and NavTrace bounds in all four calls. Its nonnegative
    # result is only needed when the height-zero crouch box was solid.
    body += b"auto measureLift = [&] {\n"
    body += select("nav_node.cpp", (284, 288))
    body += b"""return maxHeight;
    };
    float maxHeight = TheNavMesh->window ? 0.f : measureLift();
"""
    body += select("nav_node.cpp", (289, 325))
    body += b"""if (TheNavMesh->window && height==0.f) {
        auto& lift = TheNavMesh->crouchLift;
        if (!lift) lift = measureLift();
        maxHeight = *lift;
    }
"""
    # This corner was solid. As with horizontal climb sweeps, repeat
    # the test only when the set of overlapping prisms could change.
    body += b"""if (TheNavMesh->window && height+1<=maxHeight) {
        auto offset = (vec(mins)+vec(realMaxs))*.5f;
        auto half = (vec(realMaxs)-vec(mins))*.5f;
        offset.z = 0;
        auto base = vec(m_pos)+offset;
        height = float(TheNavMesh->window->sameClimbThrough(base,base,half,int(height),int(maxHeight)));
    }
"""
    body += select("nav_node.cpp", (326, 336))
    body += b"""TheNavMesh->crouchLift.reset();
    if (TheNavMesh->window &&
        TheNavMesh->window->standingSpace(vec(m_pos),HalfHumanWidth,HumanCrouchHeight,HumanHeight)) {
        for (float& ground : m_groundHeightAboveNode) ground = 0;
        return;
    }
"""
    body += select("nav_node.cpp", (337, 414))
    # Same newest-first Z search and strict tolerance as lines 423-431.
    body += b"""if (auto slot = TheNavMesh->gridSlot(pos)) {
        for (pNode = *slot; pNode; pNode=pNode->m_nextAtXY)
"""
    body += select("nav_node.cpp", (424, 431))
    body += b"} else\n"
    body += select("nav_node.cpp", (415, 488))
    body += select("nav_mesh.h", (1328, 1353), (1357, 1360))
    # During fresh generation spatial queries use only the grid, not
    # the ID hash, transient list or blocked-area cache.
    body += select("nav_mesh.cpp", (454, 475), (481, 505), (532, 532),
                   (538, 556), (532, 532), (712, 757), (1391, 1411))
    body += select("nav_mesh.cpp", (48, 48), (3031, 3033), (3040, 3066), (3073, 3081))
    body += select("nav_area.cpp", (3613, 3967), (3995, 4130))
    body += select("nav_edit.cpp", (123, 133))
    body += select("nav_area.h", (816, 821), (1017, 1058))
    body += select("nav_mesh.cpp", (1349, 1382), (848, 1015))
    body += select("nav_ladder.cpp", (56, 98), (193, 215))
    body += select("nav_area.cpp", (826, 840), (877, 908), (2203, 2270))
    # The visibility state cleared by OnDestroyNotify does not exist yet.
    body += select("nav_area.cpp", (53, 55), (308, 331), (338, 369), (374, 388), (393, 470),
                   (740, 751), (759, 767), (773, 773), (791, 807))
    # Hook successful ConnectTo before creation of a possible one-way
    # entry. Do not change the SDK's incoming/outgoing list semantics.
    body += b"if (TheNavMesh->indexed) { remember(area); area->remember(this); }\n"
    body += select("nav_area.cpp", (808, 819), (846, 870), (916, 945))
    # Compact after the indexed merge and jump removal batches.
    # SplitEdit must remove immediately except during SquareUpAreas,
    # which accounts for the SDK's index shift below.
    body += b"if (!TheNavMesh->indexed)\n"
    body += select("nav_area.cpp", (946, 1014))
    # Replace just the enumeration at 1015-17 in MergeAdjacentConnections.
    # referrers() returns TheNavAreas verbatim for the oracle.
    body += b"for (CNavArea* area : adjArea->referrers()) { if (area->retired) continue;\n"
    body += select("nav_area.cpp", (1018, 1063), (1070, 1083), (1087, 1106), (1115, 1245))
    body += b"if (!TheNavMesh->deferSplitRemoval)\n"
    body += select("nav_area.cpp", (1246, 1251),
                   (1279, 1328), (1363, 1373), (1380, 1525), (1790, 1826),
                   (1853, 1889), (1907, 2038), (2045, 2060),
                   (2067, 2086), (2093, 2175), (2183, 2197), (2313, 2389))
    # Settings, CheckCliff, AddNode, trace helpers, SampleStep, seeds,
    # jump/crouch validity, TestArea, CheckObstacles, BuildArea and the
    # full greedy loop. Stop BEFORE grid registration and post-processing.
    body += select("nav_generate.cpp", (34, 49), (52, 53), (104, 139), (370, 492), (496, 1234),
                   (1249, 1451), (1480, 1504))
    body += b"if (!indexed)\n"
    body += select("nav_generate.cpp", (1505, 1507))
    body += b"if (indexed) compactAreas();\n"
    body += select("nav_generate.cpp", (1508, 1513),
                   (1534, 1601))
    # The SDK increments its cursor BEFORE splitting, so deleting the
    # current area also skips one live successor. Recursion only removes
    # newly appended children. Retired descendants never count as a skip.
    body += b"deferSplitRemoval = indexed; bool skipLive = false;\n"
    body += select("nav_generate.cpp", (1602, 1607))
    body += b"""if (deferSplitRemoval) {
        if (area->retired) continue;
        if (skipLive) { skipLive = false; continue; }
    }
"""
    body += select("nav_generate.cpp", (1608, 1616))
    body += b"if (deferSplitRemoval) skipLive = area->retired;\n"
    body += select("nav_generate.cpp", (1617, 1617))
    body += b"if (deferSplitRemoval) { compactAreas(); deferSplitRemoval = false; }\n"
    body += select("nav_generate.cpp", (1618, 1618), (1696, 1703), (1740, 1819), (1903, 1933),
                   (1940, 2702),
                   (4092, 4129))
    # Crouch uses the immutable node position, not the arrival direction.
    # Root seeds are allocated outside AddNode, so check those even on reentry.
    body += b"if (!window || useNew || !node->GetParent())\n"
    body += select("nav_generate.cpp", (4130, 4144), (4147, 4190), (4194, 4538))
    # At the end of a failed horizontal step the SDK has already tested
    # the reverse direction and updated both distances. Keep its first
    # representative per identical-height run; never skip an open step.
    body += b"""if (window && height<ClimbUpHeight)
        height = float(window->sameClimbThrough(vec(from),vec(pos),
            (vec(NavTraceMaxs)-vec(NavTraceMins))*.5f,int(height),int(ClimbUpHeight)));
"""
    # All non-root nodes passed static landing checks when created.
    # GetNode alone has a Z tolerance: do not reuse that result for a
    # slightly different landing. Keep the source-specific tests above.
    body += select("nav_generate.cpp", (4539, 4554), (4588, 4588))
    body += b"""CNavNode* earlier = window ? CNavNode::GetNode(to) : nullptr;
    if (!earlier || !earlier->GetParent() || *earlier->GetPosition()!=to) {
"""
    # Only the conjunction matters, so a single open corner suffices.
    body += b"""if (window) {
        if (IsNodeOverlapped(to,Vector( 1, 1,HalfHumanHeight)) &&
            IsNodeOverlapped(to,Vector(-1, 1,HalfHumanHeight)) &&
            IsNodeOverlapped(to,Vector( 1,-1,HalfHumanHeight)) &&
            IsNodeOverlapped(to,Vector(-1,-1,HalfHumanHeight))) return true;
    } else {
"""
    body += select("nav_generate.cpp", (4555, 4563))
    body += b"}\n"
    body += select("nav_generate.cpp", (4565, 4587), (4589, 4613))
    body += b"}\n"
    body += select("nav_generate.cpp", (4614, 4674), (2706, 2814), (2907, 2934))
    # Observe (but never alter) the SDK's failure inside a row. Discard
    # the bound on reaching its east rim or later validation passes.
    body += b"if (indexed) nextCoverRank = std::max(2*x+3,2*y+2);\n"
    body += select("nav_generate.cpp", (2935, 3063))
    body += b"if (indexed) nextCoverRank = width+height-1;\n"
    body += select("nav_generate.cpp", (3064, 3328))
    body += b"} // end of the initial cover in CreateNavAreasFromNodes\n"
    # One iteration of the original greedy pass, including N/S/W/E order.
    # The do block binds its outer continue/break to this single candidate.
    body += b"bool CNavMesh::tryMerge(CNavArea* area) { bool merged=false; do {\n"
    body += select("nav_generate.cpp", (2119, 2251))
    body += b"} while(false); return merged; }\n"
    # Resume the original function from the same state.
    body += b"void CNavMesh::postProcess(Snapshot* out) {\n"
    body += b"""auto tick = std::chrono::steady_clock::now();
    auto calls = traces;
    auto finish = [&](const char* name) {
        auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double,std::milli>(now-tick).count();
        timings.passes.push_back({name,std::size_t(TheNavAreas.Count()),{ms,traces-calls}});
        if (out) capture(*out,name);
        tick = std::chrono::steady_clock::now();
        calls = traces;
    };
"""
    body += select("nav_generate.cpp", (3330, 3371))
    body += b'finish("connected");\n'
    for line, label in [(3372, "merged"), (3373, "overhangs"), (3374, "squared"),
                        (3375, "stairs"), (3376, "jumpsRemoved"), (3377, "obstacles"),
                        (3378, "fixed")]:
        if label == "merged":
            body += b"if (indexed) mergeLocal(); else\n"
        body += select("nav_generate.cpp", (line, line))
        if label == "fixed":
            body += b"if (m_ladders.Count()) addDismounts();\n"
        body += f'finish("{label}");\n'.encode()
    body += b"if (m_ladders.Count()) resetSearchMarkers();\n"
    body += select("nav_generate.cpp", (3381, 3389))
    # The parallel worker scheduling and the LIFO output queue are
    # supplied by the single-thread adapter. Keep the worker itself.
    body += select("nav_area.cpp", (62, 63), (65, 65), (5240, 5276), (5283, 5298),
                   (5305, 5437), (5444, 5518), (5528, 5528), (5531, 5627), (5667, 5706))
    body += select("nav_mesh.cpp", (55, 55), (3455, 3471), (3478, 3564))
    (dest / "sdk_visibility.inc").write_bytes(visibility)
    (dest / "sdk_members.inc").write_bytes(members)
    (dest / "sdk_types.inc").write_bytes(types)
    (dest / "sdk_body.inc").write_bytes(body)


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
