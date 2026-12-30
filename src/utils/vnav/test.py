"""End-to-end checks against the GMod captures, without launching the game."""
import argparse
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import tempfile


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


@dataclass
class Area:
    flags: int
    bounds: tuple
    z: tuple
    links: list
    visible: list
    inherit: int
    spots: int
    ladders: list


@dataclass
class Ladder:
    width: float
    top: tuple
    bottom: tuple
    length: float
    direction: int
    forward: int
    base: int


@dataclass
class SpotData:
    positions: dict = field(default_factory=dict)  # spot ID -> (x,y,z,flags)
    paths: dict = field(default_factory=dict)      # area -> [(fromSide,toSide,order)]


def normalized(nav, heights=None, *, graph=None, expect_analyzed=True, ladders=None, geometry_only=False,
               details=None):
    """Sort only the 5-byte (area ID, attribute) records within each area.
    If requested, extract corner and spot Z floats for a separate tolerance
    check. Preserve all other bytes, record multiplicities and area order.
    """
    data = bytearray(nav)
    offset = 0

    def take(fmt):
        nonlocal offset
        item = struct.Struct("<" + fmt)
        fields = item.unpack_from(data, offset)
        offset += item.size
        return fields

    def count():
        return take("I")[0]

    def height():
        pos = offset
        z, = take("f")
        if heights is not None:
            heights.append(z)
            struct.pack_into("<f", data, pos, 0)
        return z

    magic, version, sub, size, analyzed, places, unnamed, areas = take("4IBHBI")
    check((magic, version, sub, analyzed, places, unnamed) == (0xfeedface, 16, 0, int(expect_analyzed), 0, 1),
          "unexpected NAV v16 header")
    for _ in range(areas):
        area_id, flags, x0, y0 = take("II2f")
        nw = height()
        x1, y1 = take("2f")
        se = height()
        ne, sw = height(), height()
        links = [take("I" * count()) for _ in range(4)]
        spots, = take("B")
        for _ in range(spots):
            k,x,y = take("I2f")
            z = height()
            flags_spot, = take("B")
            if details is not None:
                check(k not in details.positions, "duplicate hiding spot ID")
                details.positions[k] = (x,y,z,flags_spot)
        encounters = count()
        check(geometry_only or details is not None or not encounters, "unexpected encounter")
        if details is not None:
            paths = details.paths[area_id] = []
        for _ in range(encounters):
            a,d,b,e,spots_on_path = take("IBIBB")
            if details is not None:
                order = tuple(take("IB") for _ in range(spots_on_path))
                paths.append(((a,d),(b,e),order))
            else:
                offset += 5*spots_on_path
        take("H")
        vertical = [take("I" * count()) for _ in range(2)]
        take("6f")
        n = count()
        begin = offset
        if geometry_only:  # only for sampling the distributed reference mesh
            records = []
            offset += 5*n
        else:
            records = sorted(take("IB") for _ in range(n))
            data[begin:offset] = b"".join(struct.pack("<IB", *r) for r in records)
        inherit = count()
        if graph is not None:
            check(area_id and area_id not in graph, "duplicate/zero area ID")
            graph[area_id] = Area(flags, (x0,y0,x1,y1), (nw,ne,se,sw), links, records, inherit, spots, vertical)
    for _ in range(count()):
        k, width, x,y,z, X,Y,Z, length, direction, forward,left,right,behind,base = take("I8f6I")
        check(ladders is not None and k and k not in ladders, "unexpected or duplicate ladder")
        check(width > 0 and 0 <= direction < 4 and z>Z and (x,y)==(X,Y) and abs(z-Z-length)<.001,
              "invalid vertical ladder")
        check(not (left or right or behind), "unexpected additional ladder exits")
        ladders[k] = Ladder(width,(x,y,z),(X,Y,Z),length,direction,forward,base)
    check(offset == len(data), "trailing data")
    return data


def validate_encounters(graph, details):
    """With nav_quicksave=0 each ordered pair of distinct exits has one record.
    Spot ID 0 is real, including when it is the first item in an encounter.
    """
    check(details.paths.keys()==graph.keys(), "encounter area IDs")
    check(len(details.positions)==sum(a.spots for a in graph.values()), "hiding spot count")
    for i,area in graph.items():
        exits = [(k,d) for d,side in enumerate(area.links) for k in side]
        paths = details.paths[i]
        check(len(paths)==len(exits)*(len(exits)-1), f"encounter count at {i}")
        for (a,b,order),pair in zip(paths,itertools.permutations(exits,2),strict=True):
            check((a,b)==pair, f"wrong encounter endpoints or order at {i}")
            check(len({k for k,t in order})==len(order), f"duplicate spot at {i}")
            check(all(k in details.positions and details.positions[k][3]&1 for k,t in order),
                  f"encounter spot missing or exposed at {i}")
            check(all(t<=u for (_,t),(_,u) in zip(order,order[1:])), f"unsorted encounter at {i}")


def decode(data, analyzed=True, *, ladders=None, details=None):
    graph = {}
    if ladders is None:
        ladders = {}
    normalized(data, graph=graph, expect_analyzed=analyzed, ladders=ladders, details=details)
    check(graph, "empty mesh")
    for k, ladder in ladders.items():
        check(ladder.base in graph and ladder.forward in graph and ladder.base != ladder.forward,
              "missing ladder endpoint")
        check(k in graph[ladder.base].ladders[0] and k in graph[ladder.forward].ladders[1],
              "missing reverse ladder link")
    for k, a in graph.items():
        for way, ids in enumerate(a.ladders):
            check(len(set(ids)) == len(ids), "duplicate ladder reference")
            for lid in ids:
                check(lid in ladders and k == (ladders[lid].forward if way else ladders[lid].base),
                      "incorrect ladder reference")
        for side in a.links:
            check(len(set(side)) == len(side) and all(t in graph and t != k for t in side),
                  f"bad links at {k}")
        check(all(n in graph and 0 <= flags <= 3 for n, flags in a.visible), "visibility target")
        if a.inherit:
            check(a.inherit != k and a.inherit in graph and not graph[a.inherit].inherit,
                  "invalid visibility inheritance")
        if not analyzed:
            check(not (a.inherit or a.visible or a.spots), "analysis data in mesh-only output")
    if analyzed:
        expanded = {}
        for k,a in graph.items():
            row = dict(graph[a.inherit].visible) if a.inherit else {}
            check(len(dict(a.visible))==len(a.visible), "duplicate visibility target")
            for ident,flags in a.visible:
                if flags:
                    row[ident] = flags
                else:
                    check(a.inherit and ident in row,"invalid visibility cancellation")
                    del row[ident]
            check(row.get(k)==2, "missing self visibility")
            expanded[k] = row
        check(all(k in expanded[j] for k,row in expanded.items() for j in row),
              "one-sided visibility target after inheritance")
    return graph


def run(*args, fail=False):
    result = subprocess.run([EXE, *args], capture_output=True, timeout=20)
    check(result.returncode == int(fail), (args, result.returncode, result.stderr, result.stdout))
    return result.stderr


def reference(name):
    stem = REF / name / name
    bsp = stem.with_suffix(".bsp")
    meta = MANIFEST[name]
    check(hashlib.sha256(bsp.read_bytes()).hexdigest() == meta["bsp_sha256"], name)
    captures = []
    for suffix, record in zip((".nav", ".repeat.nav"), meta["runs"], strict=True):
        raw = stem.with_suffix(suffix).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == record["sha256"], name + suffix)
        captures.append(raw)
    check(normalized(captures[0]) == normalized(captures[1]), name + " ambiguous reference")
    output = BUILD / (name + ".nav")
    output.unlink(missing_ok=True)
    run(bsp, output)
    compare_capture(name,output.read_bytes(),captures[0])


def compare_capture(name, data, capture, prefix=""):
    decode(data)
    if name == "dev_2_displacement":
        expected, actual = [], []
        check(normalized(data, actual) == normalized(capture, expected),
              name + " mismatch outside heights and visibility ordering")
        # Held to 1/512 of Source's collision margin (1/32 unit), including
        # every hiding spot. A different area, attribute or link still fails.
        errors = [abs(x-y) for x,y in zip(actual, expected, strict=True)]
        check(all(e <= 1/16384 for e in errors), f"terrain height errors: {errors}")
        print(prefix+name, len(data), "bytes, max Z error", max(errors))
        return

    check(normalized(data) == normalized(capture), name + " content mismatch")
    exact = data == capture
    check(exact or name == "corridor", name + " byte mismatch")
    print(prefix+name, len(data), "bytes,", "identical" if exact else "identical after visibility sort")


def with_box(original, lo, hi, contents=1):
    """Append one axial solid without changing any of the source data on disk."""
    data = bytearray(original)

    def lump(i):
        offset, size = struct.unpack_from("<II", data, 8 + i*16)
        return data[offset:offset+size]

    planes, brushes, sides = lump(1), lump(18), lump(19)
    brushes.extend(struct.pack("<iii", len(sides)//8, 6, contents))
    for axis in range(3):
        for sign, distance in [(-1,-lo[axis]),(1,hi[axis])]:
            normal = [0,0,0]
            normal[axis] = sign
            sides.extend(struct.pack("<Hhhh",len(planes)//20,0,0,0))
            planes.extend(struct.pack("<4fi",*normal,distance,axis))
    for i, b in [(1,planes),(18,brushes),(19,sides)]:
        struct.pack_into("<II",data,8+i*16,len(data),len(b))
        data.extend(b)
    return data


def coverage(graph):
    """Compare exact 25-unit cell masks, not just total surface or area counts."""
    rows = {}
    for a in graph.values():
        check(len(set(a.z)) == 1, "expected horizontal areas")
        check(all(v % 25 == 0 for v in a.bounds), "non-grid area")
        x,y,right,bottom = (int(v/25) for v in a.bounds)
        check(-660 <= x < right <= 660 and -660 <= y < bottom <= 660, "invalid rectangle")
        bits = ((1 << (right-x))-1) << (x+660)
        for row in range(y,bottom):
            key = (a.z[0],row)
            check(not rows.get(key,0) & bits, "duplicate walkable surface")
            rows[key] = rows.get(key,0) | bits
    return rows


def reachable(mesh, k):
    visited, todo = set(), [k]
    while todo:
        i = todo.pop()
        if i in visited:
            continue
        visited.add(i)
        for side in mesh[i].links:
            todo.extend(side)
    return visited


def levels(graph):
    for z in {a.z[0] for a in graph.values()}:
        ids = {i for i,a in graph.items() if a.z[0] == z}
        seen = reachable(graph, min(ids))
        check(seen == ids, f"missing path or unexpected floor transition at {z}")


def real_maps(game, nav):
    maps, vpk = game/"maps", game/"garrysmod_dir.vpk"
    flat = maps/"gm_flatgrass.bsp"
    reference_nav = decode(flat.with_suffix(".nav").read_bytes())
    args = ["--vpk",vpk,"--auto-seeds"]
    run(flat, nav, fail=True)
    check(not nav.exists(), "solid props silently omitted")
    run(*args, "--threads","1",flat,nav)
    serial = nav.read_bytes()
    nav.unlink()
    run(*args, "--threads","4",flat,nav)
    check(nav.read_bytes() == serial, "threads changed final NAV")
    nav.unlink()
    run("-game",game,"--auto-seeds","gm_flatgrass",nav)
    check(nav.read_bytes()==serial,"-game name lookup changed output")
    nav.unlink()
    graph = decode(serial)
    mask = coverage(graph)
    check(mask == coverage(reference_nav), "different flatgrass coverage")
    levels(graph)
    print("gm_flatgrass: exact coverage",sum(row.bit_count() for row in mask.values()),
          "cells,",len(graph),"areas vs",len(reference_nav),"distributed; -threads 1 == 4")

    # A rotated prop above a continuous floor. The lower surface must
    # occur only once, and reaching the floor by a drop is not reversible.
    block = maps/"dev_6_single_sprp.bsp"
    floor = ["--seed","64","448","0"]
    top = ["--seed","512","512","345"]
    run("--vpk",vpk,*floor,*top,block,nav)
    raw = nav.read_bytes()
    nav.unlink()
    run("--vpk",vpk,*top,*floor,block,nav)
    check(nav.read_bytes() == raw, "overlapping seeds depend on height order")
    nav.unlink()
    graph = decode(raw)
    rows = coverage(graph)
    check(sum(mask.bit_count() for (z,_),mask in rows.items() if z < 1) == 39*39,
          "floor under raised block lost")
    high = {k for k,a in graph.items() if a.z[0] > 300}
    exits = lambda k: {j for side in graph[k].links for j in side}
    check(high and any(exits(k)-high for k in high), "no valid downward path")
    check(all(not exits(k) & high for k in graph.keys()-high), "impossible upward link")
    print("rotated VPK/PHY, stacked floors and one-way drops OK")


def ladder_bsp(raw, gap):
    # An 80-unit ledge with 48 units of headroom. The player fits
    # crouched (36) but the ordinary NAV probe (55) does not.
    raw = with_box(raw,(-128,40,0),(128,128,80))
    raw = with_box(raw,(-20,38,0),(20,40,80),0x30000008)
    if gap:
        raw = with_box(raw,(-128,40,80+gap),(128,128,144+gap))
    pos,n = struct.unpack_from("<II",raw,8)
    ents = raw[pos:pos+n-1] + (
        b'{\n"classname" "func_useableladder"\n"point0" "0 20 0"\n"point1" "0 20 80"\n}\n\x00')
    struct.pack_into("<II",raw,8,len(raw),len(ents))
    raw.extend(ents)
    return raw


def ladder_cases(bsp,nav):
    raw = ladder_bsp((REF/"map/map.bsp").read_bytes(),48)
    bsp.write_bytes(raw)
    run(bsp,nav)
    ladders = {}
    graph = decode(nav.read_bytes(), ladders=ladders)
    nav.unlink()
    check(len(ladders)==1, "unobstructed ladder not generated")
    ladder = ladders[1]
    check(ladder.direction==0 and ladder.width==40 and ladder.length==80,
          "ladder orientation or extent")
    check(graph[ladder.forward].flags & 1 and not graph[ladder.base].flags & 1,
          "low exit not marked crouch")
    # The entry and the exit still exist but a beam blocks the ascent.
    bsp.write_bytes(with_box(raw,(-30,10,60),(30,38,64)))
    msg = run(bsp,nav)
    blocked = {}
    decode(nav.read_bytes(), ladders=blocked)
    check(not blocked and b"obstructed ladder" in msg, "climbed through a solid beam")
    nav.unlink()
    print("ladder direction, reciprocal links, crouched exit and blocked ascent OK")


def stacked_routes(bsp, nav):
    """One broad deck crosses the entire room. Walking underneath
    must not collect the deck; falling off it must reach both sides."""
    def generate(*opts):
        run(*opts,bsp)
        result = decode(nav.read_bytes())
        nav.unlink()
        return result

    raw = (REF/"map/map.bsp").read_bytes()
    for gap in (64, 96):
        bsp.write_bytes(with_box(raw,(10,-128,gap),(90,128,gap+16)))
        lower = generate()
        mask = coverage(lower)
        check(sum(bits.bit_count() for bits in mask.values())==100 and
              all(z<1 for z,row in mask), "walked on deck instead of under it")
        check(any(a.flags&1 for a in lower.values())==(gap==64), "underpass crouch")
        check(all(reachable(lower,i)==lower.keys() for i in lower), "broken through route")
        upper = ["--seed","50","0",str(gap+16)]
        both = generate(*upper)
        combined = coverage(both)
        check({key:bits for key,bits in combined.items() if key[0]<1}==mask,
              "lost floor beneath a deck")
        check(sum(bits.bit_count() for (z,_),bits in combined.items() if z>1)==20,
              "missing deck cells")
        high = {i for i,a in both.items() if a.z[0]>1}
        low = both.keys()-high
        check(all(reachable(both,i)==low for i in low), "reverse drop or split floor")
        check(all(reachable(both,i)==both.keys() for i in high), "incomplete descent")
        check(coverage(generate(*upper,"--seed","0","0","0"))==combined,
              "redundant lower seed changed reachable surface")
    print("stacked deck, crouched and standing passages, one-way drops OK")


def ledge_cases(bsp, nav):
    """Sampling limits (nav.h), not the physical capabilities of a particular bot."""
    cube = (REF/"dev_1_simple_cube/dev_1_simple_cube.bsp").read_bytes()
    bottom = ("--seed","50","250","0")

    def sample(*args):
        run("--mesh-only",*args,bsp,nav)
        graph = decode(nav.read_bytes(),analyzed=False)
        nav.unlink()
        return graph

    # A wall above eye level was wrongly treated as infinitely tall.
    # Three climbs can get much higher than a single step from the seed.
    steps = cube
    for i in range(1,4):
        steps = with_box(steps,(110*i,0,0),(512,512,125*i))
    bsp.write_bytes(steps)
    lower = sample(*bottom)
    upper = sample("--seed","450","250","375")
    check(coverage(lower)==coverage(upper) and {round(a.z[0]) for a in lower.values()}=={0,125,250,375},
          "step chain depends on height of origin")
    check(all(reachable(lower,i)==lower.keys() for i in lower), "missed step-chain link")

    for h in (200,201,399,400):
        bsp.write_bytes(with_box(cube,(110,0,0),(512,512,h)))
        top = ("--seed","450","250",str(h))
        below, above, both = sample(*bottom), sample(*top), sample(*bottom,*top)
        floors = coverage(both)
        low = {key:v for key,v in floors.items() if key[0]<1}
        high = {key:v for key,v in floors.items() if round(key[0])==h}
        check(low and high and floors==low|high, ("ledge geometry",h))
        check(coverage(below)==(floors if h<=200 else low), ("climb limit",h))
        check(coverage(above)==(floors if h<400 else high), ("drop limit",h))
        for k,a in both.items():
            climbs = a.z[0]<1
            should_cross = h<=200 if climbs else h<400
            reached = reachable(both,k)
            expected = {i for i,b in both.items() if should_cross or (b.z[0]<1)==climbs}
            check(reached==expected, ("ledge link direction",h,k))
    print("three steps, climb 200/201 and drop 399/400: coverage and direction OK")


def stair_cases(bsp, nav):
    """Both flights have identical 25-unit samples: 200 -> 224.
    One has three 8-unit rises between them, the other one 24-unit lip.
    """
    cube = (REF/"dev_1_simple_cube/dev_1_simple_cube.bsp").read_bytes()

    def generate(*args):
        run(*args,"--mesh-only",bsp,nav)
        graph = decode(nav.read_bytes(),analyzed=False)
        nav.unlink()
        return graph

    def shape(g):
        return {k:(a.bounds,a.z,a.flags) for k,a in g.items()}

    for axis in (0,1):
        for continuous in (True,False):
            flight = cube
            for i in range(32):
                toe = 76+12*i
                if not continuous and toe in (376,388):
                    continue
                lo = (toe,0,0) if axis==0 else (0,toe,0)
                flight = with_box(flight,lo,(512,512,8*(i+1)))
            bsp.write_bytes(flight)
            sdk, walk = generate(), generate("--walk-stairs")
            check(shape(sdk)==shape(walk), "stair option must only affect links")
            if continuous:
                expected = shape(sdk)
            else:
                check(shape(sdk)==expected, "test is not isolating between-grid treads")
            low = next(k for k,a in sdk.items() if max(a.z)<1)
            high = next(k for k,a in sdk.items() if min(a.z)>255)
            check(sum(a.flags==0x1000 for a in sdk.values())>=2, "missing stair flags")
            check(high not in reachable(sdk,low) and low in reachable(sdk,high),
                  "SDK forbids jumping up from stairs, not down")
            check((high in reachable(walk,low))==continuous and low in reachable(walk,high),
                  "stair walk must prove the intervening treads")
    print("stairs in both axes: SDK direction, three 8-unit steps vs one 24-unit lip OK")


def modes(bsp, nav):
    base = (REF/"map/map.bsp").read_bytes()
    bsp.write_bytes(with_box(base,(8,-128,0),(16,128,192)))
    run("--seed","0","0","0","--seed","-50","0","0",bsp)
    g = decode(nav.read_bytes())
    check(len(g) == 1 and g[1].bounds[2] == 0 and max(g[1].z) < 1,
          "crossed thin wall, duplicated floor or walked on roof")
    nav.unlink()
    for ceiling,flag in [(85,0),(64,1)]:
        bsp.write_bytes(with_box(base,(-128,-128,ceiling),(128,128,ceiling+11)))
        run(bsp)
        g = decode(nav.read_bytes())
        check(len(g)==1 and max(g[1].z)<1 and g[1].flags==flag, "low ceiling classification")
        nav.unlink()

    corridor = REF/"corridor/corridor.bsp"
    for flags in [("--full-spots","--mesh-only"),("--fast-spots",),("--fast-mesh",)]:
        run(*flags,corridor,nav,fail=True)
        check(not nav.exists(),"invalid analysis mode produced a NAV")
    run("--full-spots","-threads","1",corridor,nav)
    tactical = nav.read_bytes()
    nav.unlink()
    details = SpotData()
    graph = decode(tactical,details=details)
    validate_encounters(graph,details)
    paths = [p for group in details.paths.values() for p in group]
    check((len(paths),sum(len(order) for _,_,order in paths))==(12,4), "lost encounter data")
    check(len(details.positions)==7 and all(p[3]==5 for p in details.positions.values()),"sniper bits")
    run("--full-spots","-threads","4",corridor,nav)
    check(nav.read_bytes()==tactical,"thread-dependent encounter data")
    nav.unlink()
    print("VNAV --full-spots: 12 paths, 4 appearances, 7 ideal sniper spots, 1/4 threads identical")
    run("--auto-seeds","--threads","1",corridor,nav)
    raw = nav.read_bytes()
    full = decode(raw)
    check(len(full) == 16 and sum(len(s) for a in full.values() for s in a.links)==28,
          "second corridor not discovered")
    nav.unlink()
    run("--auto-seeds","--threads","4",corridor,nav)
    check(nav.read_bytes() == raw, "nondeterministic visibility")
    nav.unlink()
    run("--auto-seeds","--mesh-only",corridor,nav)
    fast = decode(nav.read_bytes(),analyzed=False)
    for k,a in fast.items():
        b = full[k]
        check((a.flags,a.bounds,a.z,a.links)==(b.flags,b.bounds,b.z,b.links),"fast mesh mismatch")
    check(fast.keys() == full.keys(), "fast mesh area IDs")
    nav.unlink()

    for options in [("--threads","0"),("-threads","129"),("--seed","nan","1","1"),
                    ("--auto-seeds","--seed","0","0","0"),("--not-an-option",),("-game",REF)]:
        run(*options,bsp,nav,fail=True)
        check(not nav.exists(), "option failure created output")
    invalid = bytearray(base)
    vis, = struct.unpack_from("<I",invalid,8+4*16)
    struct.pack_into("<I",invalid,vis+4,0x7fffffff)
    bsp.write_bytes(invalid)
    run(bsp,fail=True)
    check(not nav.exists(),"corrupt PVS produced output")
    # A world-only map with no submodels did not previously need the
    # split tree. Validate it before PVS traversal, even on a flat map.
    nodes, = struct.unpack_from("<I",base,8+5*16)
    for field,bad in ((0,-1),(4,0),(8,0x7fffffff),(8,-0x80000000)):
        invalid = bytearray(base)
        struct.pack_into("<i",invalid,nodes+field,bad)
        bsp.write_bytes(invalid)
        run(bsp,fail=True)
        check(not nav.exists(),"invalid PVS plane, node or leaf produced output")
    # Absence is different from corruption: without VVIS use actual rays.
    no_vis = bytearray(base)
    struct.pack_into("<II",no_vis,8+4*16,0,0)
    bsp.write_bytes(no_vis)
    run(bsp)
    check(nav.read_bytes()==(BUILD/"map.nav").read_bytes(),"no-VIS fallback changed room")
    nav.unlink()
    print("thin wall, headroom, auto/explicit seeds, mesh-only, threads and PVS OK")


def probes(game, use_corpus, vpks, use_stress, use_sdk, stress_spots, sdk_field, cuda):
    # One reusable scratch location, independent of the original BSP/NAV pairs.
    scratch = Path(os.environ.get("PI_SCRATCHPAD", tempfile.gettempdir())) / "vnav-check"
    scratch.mkdir(exist_ok=True)
    bsp, nav = scratch / "probe.bsp", scratch / "probe.nav"
    check(not bsp.exists() and not nav.exists(), f"occupied test paths under {scratch}")
    try:
        raw = bytearray((REF / "map/map.bsp").read_bytes())
        # Move just one collision plane, not the model bounds or the file size.
        planes, = struct.unpack_from("<I", raw, 8 + 16)
        sides, = struct.unpack_from("<I", raw, 8 + 19 * 16)
        nside = struct.unpack_from("<I", raw, 8 + 19 * 16 + 4)[0] // 8
        for side in range(nside):
            index, = struct.unpack_from("<H", raw, sides + side * 8)
            pos = planes + 20 * index
            if struct.unpack_from("<4f", raw, pos) == (-1, 0, 0, -128):
                struct.pack_into("<f", raw, pos + 12, -109)
                break
        else:
            raise AssertionError("test wall not found")
        bsp.write_bytes(raw)
        run(bsp)
        generated = nav.read_bytes()
        check(struct.unpack_from("<f", generated, 44)[0] == 100, "moved wall ignored")
        sentinel = b"hand-edited NAV must survive"
        nav.write_bytes(sentinel)
        run(bsp, fail=True)
        check(nav.read_bytes() == sentinel, "overwrote prior work")
        nav.unlink()
        run(bsp)
        check(nav.read_bytes() == generated, "unstable rerun")
        nav.unlink()

        for bad in (raw[:128], raw[:1036], raw.replace(b"info_player_start", b"x" * 17)):
            bsp.write_bytes(bad)
            run(bsp, fail=True)
            check(not nav.exists(), "invalid BSP left partial NAV")
        print("moved wall, repeatability, overwrite protection and invalid inputs OK")

        # Both corridors are present, but only the first spawn supplies a seed.
        data = (REF / "corridor/corridor.bsp").read_bytes()
        start, length = struct.unpack_from("<II", data, 8)
        entities = data[start:start + length]
        a, b = re.finditer(rb'\{[^{}]*"info_player_start"[^{}]*\}', entities)
        swapped = (entities[:a.start()] + b.group() + entities[a.end():b.start()]
                   + a.group() + entities[b.end():])
        bsp.write_bytes(data[:start] + swapped + data[start + length:])
        run(bsp)
        nw_y, = struct.unpack_from("<f", nav.read_bytes(), 36)
        check(nw_y > 2000, "did not switch to second corridor")
        print("swapping player starts selects the other corridor")
        nav.unlink()

        terrain = bytearray((REF / "dev_2_displacement/dev_2_displacement.bsp").read_bytes())
        bsp.write_bytes(terrain)
        run(bsp)
        check(nav.read_bytes() == (BUILD / "dev_2_displacement.nav").read_bytes(),
              "terrain generation depends on name or run")
        nav.unlink()
        info, = struct.unpack_from("<I", terrain, 8 + 26*16)
        for field, value in [(20, 31), (12, -1), (16, 0x7fffffff), (36, 65535)]:
            invalid = bytearray(terrain)
            struct.pack_into("<i", invalid, info + field, value)
            bsp.write_bytes(invalid)
            run(bsp, fail=True)
            check(not nav.exists(), "malformed displacement produced output")
        # A translucent grate still supports a hull. Only the sight
        # mask changes. An unknown contents mask must not silently pass.
        for contents in (0x30000008, 0):
            changed = bytearray(terrain)
            struct.pack_into("<I",changed,info+32,contents)
            bsp.write_bytes(changed)
            run("--mesh-only",bsp,fail=not contents)
            if contents:
                mesh = decode(nav.read_bytes(),analyzed=False)
                check(len(mesh)==15, "grated displacement support lost")
                nav.unlink()
            else:
                check(not nav.exists(), "invalid displacement accepted")
        print("renamed terrain, grate collision and invalid displacement records OK")
        modes(bsp,nav)
        stacked_routes(bsp,nav)
        ledge_cases(bsp,nav)
        stair_cases(bsp,nav)
        ladder_cases(bsp,nav)
        if use_sdk:
            from check_sdk import sdk_checks
            sdk_checks(BUILD/"vnav_ref.exe",REF,bsp,with_box,compare_capture,cuda)
        if game:
            real_maps(game,nav)
            if use_corpus:
                from suite import corpus, construct
                corpus(EXE,game,nav,decode,vpks)
                construct(EXE,game,nav,decode,normalized)
                if use_sdk:
                    from check_sdk import compare_analysis_corpus
                    compare_analysis_corpus(BUILD/"vnav_ref.exe",game,nav,cuda)
            if use_stress or stress_spots or sdk_field:
                from stress import stress
                stress(EXE,game,nav,stress_spots or sdk_field,sdk_field,cuda)
    finally:
        nav.unlink(missing_ok=True)
        bsp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="directory containing build/ and reference/")
    parser.add_argument("--sdk",action="store_true",help="compare SDK covers, graph stages and NAV output (build.cmd sdk)")
    parser.add_argument("--gmod",type=Path,help="optional local garrysmod/ with maps and VPKs")
    parser.add_argument("--corpus",action="store_true",help="mesh-only checks of local maps and testmaps addon")
    parser.add_argument("--cuda",action="store_true",help="add byte-exact CUDA comparison (build.cmd cuda)")
    bench = parser.add_mutually_exclusive_group()
    bench.add_argument("--sdk-field",action="store_true",help="time and validate 3 full accelerated SDK maps")
    bench.add_argument("--stress",action="store_true",help="default analysis and streaming checks of 3 large maps")
    bench.add_argument("--stress-spots",action="store_true",help="same maps with --full-spots and encounter checks")
    parser.add_argument("--vpk",action="append",type=Path,default=[],
                        help="extra model VPK for --corpus (repeatable)")
    args = parser.parse_args()
    if args.cuda and not (args.sdk or args.sdk_field or args.stress or args.stress_spots):
        parser.error("--cuda requires --sdk or a stress/field run")
    if args.vpk and not args.corpus:
        parser.error("--vpk requires --corpus")
    for path in args.vpk:
        if not path.is_file():
            parser.error(f"no such VPK: {path}")
    if (args.corpus or args.stress or args.stress_spots or args.sdk_field) and not args.gmod:
        parser.error("corpus and stress tests require --gmod")
    ROOT = args.workspace.resolve()
    REF = ROOT / "reference"
    BUILD = ROOT / "build"
    EXE = BUILD / ("vnav.exe" if os.name == "nt" else "vnav")
    MANIFEST = json.loads((REF / "manifest.json").read_bytes())

    for name in ("map", "dev_1_simple_cube", "corridor", "dev_2_displacement"):
        reference(name)
    probes(args.gmod,args.corpus,args.vpk,args.stress,args.sdk,args.stress_spots,args.sdk_field,args.cuda)
