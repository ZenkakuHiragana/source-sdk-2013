"""Optional GMod map corpus. Read inputs in place and reuse one scratch NAV."""
import hashlib
import math
from pathlib import Path
import struct
import subprocess
from collections import Counter


def check(value, message):
    if not value:
        raise AssertionError(message)


def box_tops():
    # Independent oracle for addons/testmaps/mapsrc/maps/isolated.py.
    # A 64x64 rotated square and the 0.9-wide sampling hull overlap iff
    # they overlap on the two axes of EACH square. No BSP/PHY code used.
    result, owners = set(), set()
    for i in range(50):
        for j in range(50):
            x, y = 96*i-2400, 96*j-2400
            angle = math.radians((7*i+13*j) % 360)
            c, s = math.cos(angle), math.sin(angle)
            reach = abs(c)+abs(s)

            def contact(u, v):
                dx, dy = 25*u-x, 25*v-y
                return (max(abs(dx), abs(dy)) <= 32*reach+.45 and
                        max(abs(dx*c+dy*s), abs(dy*c-dx*s)) <= 32+.45*reach)

            for col in range(x//25-1, x//25+2):
                for row in range(y//25-1, y//25+2):
                    if all(contact(col+p, row+q) for p,q in ((0,0),(1,0),(0,1),(1,1))):
                        result.add((col,row))
                        owners.add((i,j))
    check(len(owners) == 2474, "bad rotation/position assumptions for the 2500 boxes")
    return result


def verify_case(name, graph, message, mode):
    def heights(x, y):
        return {round(a.z[0]) for a in graph.values()
                if a.bounds[0] <= x <= a.bounds[2] and a.bounds[1] <= y <= a.bounds[3]}

    if name == "gm_blackberry_skatepark":
        check(mode=="static" and len(graph)>10000, "loose PHY models under -game not loaded")
    elif name == "splashtest_manyprops":
        check(mode == "standard", "manyprops must use exact PHY, not a fallback")
        top = set()
        for a in graph.values():
            if min(a.z) <= 60:
                continue
            check(all(abs(z-64.03125) < .01 for z in a.z), "rotated box height")
            x,y,right,bottom = [int(v/25) for v in a.bounds]
            for i in range(x,right):
                for j in range(y,bottom):
                    check((i,j) not in top, "overlapping box top cells")
                    top.add((i,j))
        expected = box_tops()
        check(top == expected, f"box top cells: missing {len(expected-top)}, extra {len(top-expected)}")
    elif name == "splashtest_sprp":
        check(heights(160,160)=={64} and heights(480,160)=={0} and heights(800,160)=={64},
              "SOLID_VPHYSICS/NONE/BBOX produced wrong elevations")
        check("nophys.mdl" in message and "approx" in mode, "missing PHY not identified")
    elif name == "splashtest_hugeprop":
        check(not heights(0,2048) and heights(0,-512)=={64} and heights(0,-2000)=={0},
              "giant block was ignored or the floor was lost")
        check("huge_rod.mdl" in message and "huge_block.mdl" in message, "missing hull warning")
    elif name == "splashtest_disp":
        check("Skipped 64 degenerate displacement triangles" in message, "collapsed faces not counted")
        check(any(max(a.z)-min(a.z)>1 for a in graph.values()), "terrain lost its slope")
    elif name in ("splashtest_world", "splashtest_world_ldr", "splashtest_hugeface"):
        check(mode == "standard", "unexpected fallback: "+name)


def sources(game):
    args = ["-game",game]
    for root in [game/"addons/testmaps", game/"addons/map_assets"]:
        if (root/"models").is_dir():
            args.extend(["--mount",root])
    return args


def exercise(exe, bsp, output, mounts, decode):
    # Fallbacks are explicit and reported. Never turn an arbitrary failure
    # (bad input, bad physics, crash, timeout) into a successful test.
    modes, flags = [], []
    while True:
        check(not output.exists(), f"occupied: {output}")
        use = [] if "--world-only" in flags else mounts
        run = subprocess.run([exe,"--mesh-only","-threads","4",*use,*flags,bsp,output],
                             capture_output=True,timeout=35)
        message = run.stderr.decode(errors="replace").strip()
        if run.returncode == 0:
            data = output.read_bytes()
            output.unlink()
            check(struct.unpack_from("<I",data,12)[0] == bsp.stat().st_size, "wrong BSP size")
            graph = decode(data,analyzed=False)
            mode = "+".join(modes) or "standard"
            verify_case(bsp.stem,graph,message,mode)
            # Only the BSP-size header field may vary across lighting builds.
            digest = hashlib.sha256(data[:12]+data[16:]).hexdigest()
            return mode,len(graph),digest
        check(run.returncode == 1 and not output.exists(), (bsp,run.returncode,message))
        if "try --static-scene" in message and "--static-scene" not in flags:
            flags.append("--static-scene")
            modes.append("static")
        elif "no seeds;" in message and "--auto-seeds" not in flags:
            flags.append("--auto-seeds")
            modes.append("auto")
        elif "vnav: missing models/" in message and "--approx-props" not in flags:
            flags.append("--approx-props")
            modes.append("approx")
        elif "missing MDL for prop hull:" in message and "--world-only" not in flags:
            print(f"  {bsp.stem}: {message.splitlines()[-1]}")
            flags = ["--world-only"] + (["--auto-seeds"] if "--auto-seeds" in flags else [])
            modes = ["world-only"]
        else:
            raise AssertionError((bsp,message))


def corpus(exe, game, output, decode, vpks):
    mounts = sources(game)
    for vpk in vpks:
        mounts.extend(["--vpk",vpk])
    counts, hashes = Counter(), {}
    addon = game/"addons/testmaps/maps"
    check(addon.is_dir(), "expected the local testmaps addon")
    for group in (game/"maps",addon):
        for bsp in sorted(group.glob("*.bsp")):
            mode,n,digest = exercise(exe,bsp,output,mounts,decode)
            print(f"{bsp.stem:32s} {mode:20s} {n:6d} areas", flush=True)
            if bsp.stem=="prop" and any(p.name=="tf2_misc_dir.vpk" for p in vpks):
                check(mode=="standard" and n>27, "TF2 bridge not resolved from mounted VPK")
            counts[mode] += 1
            hashes[(group,bsp.stem)] = digest
    check(hashes[addon,"splashtest_world"] == hashes[addon,"splashtest_world_ldr"],
          "HDR and LDR geometry differ")
    print("Mesh-only corpus (not reference NAV equivalence):",sum(counts.values()),dict(counts))


def stacked_cells(graph):
    """Sample each half-open rectangle on the same XY grid, including off-grid edits."""
    rows = {}
    for a in graph.values():
        x,y,right,bottom = a.bounds
        nw,ne,se,sw = a.z
        x0,y0,x1,y1 = [math.ceil((v-12.5)/25) for v in a.bounds]
        check(x<right and y<bottom and -660<=x0<=x1<=660 and -660<=y0<=y1<=660,
              "invalid area bounds")
        for i in range(x0,x1):
            u = (25*i+12.5-x)/(right-x)
            top_z, bottom_z = nw+(ne-nw)*u, sw+(se-sw)*u
            for j in range(y0,y1):
                t = (25*j+12.5-y)/(bottom-y)
                z = top_z+(bottom_z-top_z)*t
                rows.setdefault((i,j),[]).append(z)
    return rows


def compare_floors(reference, generated):
    def misses(a,b):
        return sum(not any(abs(other-z)<=18 for other in b.get(k,()))
                   for k,row in a.items() for z in row)

    ref = stacked_cells(reference)
    got = stacked_cells(generated)
    total = sum(map(len,ref.values()))
    actual = sum(map(len,got.values()))
    missing, extra = misses(ref,got), misses(got,ref)
    check(all(abs(z-zz)>=55 for row in got.values()
              for i,z in enumerate(row) for zz in row[:i]), "overlapping floor cells")
    print(f"gm_construct: reference {total}, generated {actual}, missing {missing}, extra {extra}"
          " at cell centres, 18-unit vertical tolerance")
    # Quality floors, not goals. A single metric would reward paving
    # every plausible altitude, or deleting hard-to-match surfaces.
    check(total>150_000 and missing<total*.005 and extra<actual*.01,
          "stacked coverage outside reference tolerances")
    check(all(z>-950 for row in got.values() for z in row), "walked on the sky under the lake")


def construct(exe, game, output, decode, normalized):
    bsp = game/"maps/gm_construct.bsp"
    reference, old_ladders = {}, {}
    ref = bsp.with_suffix(".nav").read_bytes()
    check(struct.unpack_from("<I",ref,12)[0]==bsp.stat().st_size, "reference/BSP size mismatch")
    normalized(ref,graph=reference,ladders=old_ladders,geometry_only=True)
    args = ["--auto-seeds","--static-scene","--mesh-only"]
    exact = ["--vpk",game/"garrysmod_dir.vpk","--vpk",game.parent/"sourceengine/hl2_misc_dir.vpk",bsp]
    for threads in ("4","1"):
        check(not output.exists(), f"occupied: {output}")
        source = exact if threads=="1" else ["-game",game,bsp.stem]
        run = subprocess.run([exe,"-threads",threads,*args,*source,output],
                             capture_output=True,timeout=60)
        check(run.returncode==0,run.stderr)
        data = output.read_bytes()
        output.unlink()
        if threads=="4":
            first = data
        else:
            check(data==first, "multi-layer mesh changed with thread count or -game")
    ladders = {}
    graph = decode(first,analyzed=False,ladders=ladders)
    check(len(ladders)==len(old_ladders)==1, "expected exactly one vertical ladder")
    ladder, old = ladders[1], old_ladders[1]
    check(ladder.direction==old.direction and abs(ladder.width-old.width)<=1 and
          math.dist(ladder.top,old.top)<1 and math.dist(ladder.bottom,old.bottom)<1,
          "ladder is not at the distributed ladder")
    check(graph[ladder.forward].flags&1, "missing crouch on the ladder exit")
    compare_floors(reference,graph)

    def at(x,y,z):
        matches = [k for k,a in graph.items() if a.bounds[0]<=x<a.bounds[2]
                   and a.bounds[1]<=y<a.bounds[3] and min(a.z)-18<=z<=max(a.z)+18]
        check(len(matches)==1,(x,y,z,matches))
        return matches[0]

    def walk(k):
        seen, pending = set(), [k]
        while pending:
            i = pending.pop()
            if i in seen:
                continue
            seen.add(i)
            for side in graph[i].links:
                pending.extend(side)
        return seen

    shallow, deep = at(12,1990,-148), at(12,4075,-840)
    check(shallow in walk(deep) and deep in walk(shallow), "broken lake slope")
    check(ladder.forward in walk(shallow) and shallow in walk(ladder.forward),
          "ladder dismount is isolated")
    check(ladder.base not in walk(ladder.forward) and ladder.forward not in walk(ladder.base),
          "path through the ladder wall without climbing")
    print("gm_construct: connected lake slope and crouch landing, 1 ladder, -threads 1 == 4")
