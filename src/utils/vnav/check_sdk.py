"""In-memory SDK graph checks and NAV v16 comparisons against GMod captures."""
import json
import math
import os
import struct
import subprocess

from test import check, decode, validate_encounters, SpotData, normalized, ladder_bsp, coverage


def cells(areas):
    return sum((r[2]-r[0])*(r[3]-r[1])//625 for r in areas)


def check_accelerated(expected, actual):
    # Trace count is work, not a mesh attribute. The oracle still scans
    # each height; no other field (including the obstacle widths) may differ.
    a, b = expected["sdkTraces"], actual["sdkTraces"]
    check(0 < b <= a, ("invalid trace count",a,b))
    check(expected==dict(actual,sdkTraces=a), "accelerated stages differ")
    return a,b


def checked_stages(data):
    stages = data["sdkStages"]
    check(list(stages)==["connected","merged","overhangs","squared","stairs","jumpsRemoved",
                         "obstacles","fixed"],"missing SDK stage")
    for name,graph in stages.items():
        ids = {r[0] for r in graph}
        check(len(graph)==len(ids) and 0 not in ids, f"invalid IDs at {name}")
        for i,shape,center,*sides in graph:
            check(len(shape)==10 and shape[0]<shape[2] and shape[1]<shape[3] and
                  all(math.isfinite(x) for x in [*shape,center]), (name,i,shape))
            check(len(sides)==4 and all(len(side)==len(set(side)) and i not in side and
                  ids.issuperset(side) for side in sides), ("invalid exit",name,i))
            check(bool(shape[8]&2)==bool(shape[9]),("jump mark",name,i))
        if name in ("jumpsRemoved","obstacles","fixed"):
            check(not any(r[1][9] for r in graph), f"jump survived at {name}")
    check([r[0] for r in stages["connected"]]==list(range(1,len(data["sdk"])+1)), "initial IDs")
    for (_,shape,*_),original in zip(stages["connected"],data["sdk"],strict=True):
        check(shape[:8]==original[:8] and shape[8]==(original[8]|(0x2002 if original[9] else 0)),
              "initial cover changed when connected")
    return stages


def check_graph(rows, graph):
    """Independent JSON and serialized paths must agree down to binary32."""
    check([r[0] for r in rows]==list(graph), "SDK ID order lost in NAV")
    for i,shape,_,*ways in rows:
        a = graph[i]
        check(shape[8]==a.flags and [tuple(w) for w in ways]==a.links, ("attributes or links",i))
        check(struct.pack("<8f",*shape[:8])==struct.pack("<8f",*a.bounds,*a.z),("shape",i))


def sdk_checks(exe, ref, bsp, with_box, compare_capture, cuda=False):
    check(exe.is_file(), "build vnav_ref with build.cmd sdk first")
    subprocess.run([exe,"--self-test"]+(["--cuda-vis"] if cuda else []),check=True,timeout=30)

    nav = bsp.with_suffix(".nav")

    # Disabled device and CPU-only builds must fail before committing a
    # NAV, not silently fall back and falsely pass the GPU comparison.
    main = exe.with_name("vnav.exe")
    for command in ([exe,"--compile"], [main], [main,"--sdk"]):
        check(not nav.exists(),"occupied CUDA test output")
        p = subprocess.run([*command,"--cuda-vis",ref/"corridor/corridor.bsp",nav],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1"),
                           capture_output=True,timeout=30)
        check(p.returncode==1 and b"CUDA" in p.stderr and not nav.exists(),
              ("expected CUDA error and no output",command,p.returncode,p.stderr))
    print("CUDA unavailable: standard, --sdk and --compile reject it without saving")

    def compile_nav(path, *args, integrated=False):
        check(not nav.exists(), "occupied SDK test output")
        cmd = [main,"--sdk"] if integrated else [exe,"--compile"]
        r = subprocess.run([*cmd,*args,path,nav],capture_output=True,timeout=30)
        check(not r.returncode, (path, r.returncode, r.stderr))
        raw = nav.read_bytes()
        nav.unlink()
        return raw

    def run(path, *args):
        r = subprocess.run([exe,*args,path],capture_output=True,timeout=30)
        check(not r.returncode, (path, r.returncode, r.stderr))
        data = json.loads(r.stdout)
        accelerated = subprocess.run([exe,*args,"--fast-mesh",path],capture_output=True,timeout=30)
        check(not accelerated.returncode, (path,accelerated.returncode,accelerated.stderr))
        check_accelerated(data,json.loads(accelerated.stdout))
        check(data["stage"]=="initial-cover" and data["sdkTraces"]>0,"no SDK pass")
        for area in data["sdk"]+data["optimized"]:
            check(len(area)==10 and all(math.isfinite(x) for x in area) and
                  all(x%25==0 for x in area[:4]) and area[0]<area[2] and area[1]<area[3],
                  ("bad initial rectangle",area))
        return data

    # These are *pre-merge* counts, independent of the final game captures.
    cases = {"map":(121,440,100,1), "dev_1_simple_cube":(400,1520,361,1),
             "corridor":(4882,18918,4578,51), "dev_2_displacement":(394,1457,327,125)}
    for name,expected in cases.items():
        data = run(ref/name/(name+".bsp"))
        sdk,fast = data["sdk"],data["optimized"]
        measured = (data["sdkNodes"],data["sdkNodeLinks"],data["sdkClosedCells"],len(sdk))
        check(measured==expected,(name,measured,expected))
        check(cells(sdk)==cells(fast)==expected[2],name+" initial grid coverage")
        if name!="dev_2_displacement":
            check(sdk==fast,name+" initial rectangle order, bounds, heights or attributes")
        else:
            # Do not bless all differences on the ground that they are transient.
            # Only two known steep jump cells may differ; all ordinary rectangles
            # must agree in order, XY, flags and heights within the usual tolerance.
            def footprints(rows):
                return {tuple(r[:4]) for r in rows}
            delta = footprints(sdk)^footprints(fast)
            check(delta in (set(),{(175,175,200,200),(25,175,50,200)}),("terrain XY delta",delta))
            for rows in (sdk,fast):
                check(len(footprints(rows))==len(rows)==125,"duplicate or missing terrain rectangle")
                check(sum(r[9] for r in rows)==13,"terrain jump marks")
                check(all(r[9] for r in rows if tuple(r[:4]) in delta),"non-jump terrain mismatch")
            def keep(rows):
                return [r for r in rows if not r[9]]
            for a,b in zip(keep(sdk),keep(fast),strict=True):
                check(a[:4]+a[8:]==b[:4]+b[8:] and max(abs(a[i]-b[i]) for i in range(4,8))<=1/16384,
                      ("non-jump terrain area",a,b))
        path = ref/name/(name+".bsp")
        staged = run(path,"--stages")
        check(staged["sdk"]==sdk and staged["optimized"]==fast, "stage diagnostics changed cover")
        stages = checked_stages(staged)
        summary = [(len(rows),sum(len(side) for r in rows for side in r[3:])) for rows in stages.values()]
        if name=="corridor":
            check(summary==[(51,188)]+[(8,14)]*7, ("corridor merge",summary))
        if name=="dev_2_displacement":
            check(summary==[(125,467),(23,100),(23,100),(28,116),(28,116)]+[(15,48)]*3,
                  ("terrain merge/split/jump",summary))
        actual = compile_nav(path)
        fast_vis = compile_nav(path,"--fast-vis","-threads","4")
        check(normalized(actual)==normalized(fast_vis), name+" SDK / threaded visibility")
        compare_capture(name,actual,path.with_suffix(".nav").read_bytes(),"SDK NAV ")
        check_graph(stages["fixed"],decode(actual))
        full_raw = compile_nav(path,"--full-spots")
        tactical = compile_nav(path,"--fast-spots","-threads","4")
        check(tactical==full_raw, name+" accelerated spots changed SDK data")
        combined = compile_nav(path,"--fast-mesh","--fast-spots","--fast-vis","-threads","4")
        check(combined==compile_nav(path,"--full-spots","-threads","4",integrated=True),
              name+" integrated SDK changed full output")
        check(fast_vis==compile_nav(path,integrated=True), name+" integrated quick mode")
        check(compile_nav(path,"--mesh-only")==compile_nav(path,"--mesh-only",integrated=True),
              name+" integrated mesh-only mode")
        if cuda:
            check(combined==compile_nav(path,"--full-spots","--cuda-vis",integrated=True),
                  name+" integrated CUDA mismatch")
            check(combined==compile_nav(path,"--fast-mesh","--fast-spots","--cuda-vis","-threads","4"),
                  name+" CUDA NAV mismatch")
        check(normalized(full_raw,details=SpotData())==normalized(combined,details=SpotData()),
              name+" accelerated SDK compilation changed analysis")
        if name in ("corridor","dev_2_displacement"):
            details = SpotData()
            full = decode(full_raw,details=details)
            check_graph(stages["fixed"],full)
            validate_encounters(full,details)
            paths = [p for group in details.paths.values() for p in group]
            counts = (len(paths),sum(len(order) for _,_,order in paths))
            check(counts==((12,4) if name=="corridor" else (122,46)), (name,counts))
            if name=="corridor":
                check(all(p[3]==5 for p in details.positions.values()), "SDK long-range sniper flags")
        print(f"SDK {name}: nodes={measured[0]}, closed cells={measured[2]}, initial rectangles={len(sdk)}")

    raw = (ref/"map/map.bsp").read_bytes()
    corridor = ref/"corridor/corridor.bsp"
    auto = compile_nav(corridor,"--auto-seeds","-threads","1",integrated=True)
    check(auto==compile_nav(corridor,"--auto-seeds","-threads","4",integrated=True),
          "SDK auto-seeds not deterministic")
    graph = decode(auto)
    check(len(graph)==16 and sum(len(x) for a in graph.values() for x in a.links)==28,
          "SDK auto-seeds failed to discover the separate corridor")
    check(coverage(graph)==coverage(decode(compile_nav(
        corridor,"--auto-seeds","--mesh-only",integrated=True),analyzed=False)),
        "SDK auto-seeds mesh and analyzed geometry differ")
    print("SDK auto-seeds: two separate corridors, 16 areas, 28 links, 1/4 threads identical")
    for conflict in ("--walk-stairs","--sdk","--fast-mesh"):
        r = subprocess.run([main,conflict,"--sdk",path,nav],capture_output=True,timeout=10)
        check(r.returncode==1 and not nav.exists(), ("ignored conflicting option",conflict))
    for gap in (48,56,80,0):
        bsp.write_bytes(ladder_bsp(raw,gap))
        probe = run(bsp,"--stages")
        stage = checked_stages(probe)["fixed"]
        ends, = probe["sdkLadderEnds"]
        check(ends[0] and not any(ends[2:]), ("unexpected ladder sides",ends))
        data = compile_nav(bsp,integrated=True)
        check(data==compile_nav(bsp,"--fast-vis"), "ladder acceleration changed NAV")
        ladders = {}
        graph = decode(data,ladders=ladders)
        check_graph(stage,graph)
        ladder, = ladders.values()
        top = graph[ladder.forward]
        check(ladder.base==ends[0] and (not ends[1] or ladder.forward==ends[1]),"different SDK endpoints")
        check(bool(ends[1])==(gap==0),"expected native SDK attachment only at open top")
        check(ladder.width==40 and ladder.length==80 and ladder.direction==0,"ladder geometry")
        check(bool(top.flags&1)==(gap in (48,56)) and not graph[ladder.base].flags&1,"ladder headroom")
        check(all(abs(z-80.03125)<.001 for z in top.z),"ladder attached to wrong floor")
    for enclosed in (ladder_bsp(raw,32),with_box(ladder_bsp(raw,48),(-30,10,60),(30,38,64))):
        bsp.write_bytes(enclosed)
        ladders = {}
        decode(compile_nav(bsp,integrated=True),ladders=ladders)
        check(not ladders and not run(bsp,"--stages")["sdkLadderEnds"], "ladder through solid")
    print("Integrated --sdk, native and crouched exits, insufficient clearance, blocked ladder OK")
    for height,flag in [(64,1),(72,0)]:
        bsp.write_bytes(with_box(raw,(-128,-128,height),(128,128,height+12)))
        data = run(bsp)
        check(data["sdk"]==data["optimized"] and len(data["sdk"])==1 and data["sdk"][0][8]==flag,
              "SDK crouch threshold")

    # The last step on the west edge belongs to TestArea's plane
    # test, even if the SW node isn't covered by the rectangle.
    for height in (5,6,18):
        for y in (-82,19,91):
            bsp.write_bytes(with_box(raw,(-128,y,0),(128,128,height)))
            checked_stages(run(bsp,"--stages","--seed","0","-100","0"))

    for axis in (0,1):
        for height in (18,19,48):
            lo,hi = [35,-136,0],[41,136,height]
            if axis:
                lo[:2],hi[:2] = lo[:2][::-1],hi[:2][::-1]
            bsp.write_bytes(with_box(raw,lo,hi))
            data = run(bsp)
            raised = [a for a in data["sdk"] if a[8] & 0x2000]
            hits = data["sdkObstacles"]
            check(data["sdkClosedCells"]==cells(data["sdk"])==100,"sampled fence coverage")
            tops = data["sdkIsolatedTops"]
            if height==18:
                check(not hits and not raised and not tops,"traversable step marked as obstacle")
                continue
            # 11 node pairs straddle the fence. The physical 6-unit width
            # expands by the sampling hull and entry backoff on both sides.
            check(len(hits)==22 and len(raised)==10,"wrong obstacle edges or NO_MERGE areas")
            check(all(a[axis]==25 and a[axis+2]==50 and cells([a])==1 for a in raised),
                  "NO_MERGE escaped fence strip")
            check(len(tops)==len({i for i,a in tops})==10,"isolated obstacle count")
            for i,a in tops:
                before = data["sdk"][i]
                check(before in raised and a[8]==0x6000 and not a[9],"wrong raised attributes")
                check(a[axis+2]-a[axis]==10 and before[axis]<=a[axis]<a[axis+2]<=before[axis+2] and
                      a[1-axis]==before[1-axis] and a[3-axis]==before[3-axis],"minimum obstacle width")
                check(all(abs(z-height-1/32)<.0001 for z in a[4:8]),"wrong raised height")
            stage = checked_stages(run(bsp,"--stages"))
            mesh = decode(compile_nav(bsp,"--mesh-only"),analyzed=False)
            check_graph(stage["fixed"],mesh)
            # Thin raised tops have no 25-unit PVS samples. Running the
            # reverse direction first can create spurious visibility.
            original = compile_nav(bsp)
            fast_vis = compile_nav(bsp,"--fast-vis")
            check(normalized(original)==normalized(fast_vis),"thin fence visibility")
            decode(original)
            check(sum(a.flags==0x6000 for a in mesh.values())==10,"lost SDK fence bits")
            check(all(not r[1][8]&0x4000 for r in stage["jumpsRemoved"]), "premature fence")
            for x,y,z,d,h,start,end in hits:
                check(d in ((1,3) if not axis else (0,2)) and h==height,"wrong obstacle axis/height")
                sign = 1 if d in (1,2) else -1
                edges = sorted((x,y)[axis]+sign*v for v in (start,end))
                check(abs(edges[0]-(35-.45-1/32))<.0001 and abs(edges[1]-(41+.45+1/32))<.0001,
                      ("bad obstacle extents",edges))
    print("SDK headroom, fence widths, reverse directions and 18/19 NO_MERGE threshold OK")

    # A second mark at a different but already reached point can terminate
    # the SDK walk before a third mark. The optimized sampler skips it instead.
    bsp.write_bytes(with_box(raw,(8,-128,0),(16,128,252)))
    for marks,roots,read,area in [((-25,-75,75),1,2,50),((-25,75,-75),2,3,90)]:
        data = run(bsp,*[arg for x in marks for arg in ("--seed",str(x),"0","0")])
        check([p[0] for p in data["seeds"]]==list(marks),"unexpected seed order")
        check((data["sdkSeeds"],data["sdkExaminedSeeds"],cells(data["sdk"]))==(roots,read,area),
              "SDK next seed semantics")
        check(cells(data["optimized"])==90,"VNAV must visit both isolated rooms")
        args = [arg for x in marks for arg in ("--seed",str(x),"0","0")]
        r = subprocess.run([main,"--sdk","--mesh-only",*args,bsp,nav],capture_output=True,timeout=20)
        check(r.returncode==0 and (b"not examined" in r.stderr)==(read<3),
              ("unreported SDK seed early stop",marks,r.stderr))
        check(sum(row.bit_count() for row in coverage(decode(nav.read_bytes(),analyzed=False)).values())==area,
              "SDK explicit seed order changed")
        nav.unlink()
    # With the ceiling at 192, the initial SDK horizontal trace uses
    # deck top + 35.5 + 55. At 101.03125 it fits, at 102.03125 it hits.
    # A real split of the overlapping floor only happens in the first case.
    for gap in (85,86):
        bsp.write_bytes(with_box(raw,(10,-128,gap),(90,128,gap+16)))
        stages = checked_stages(run(bsp,"--stages","--seed","50","0",str(gap+16)))
        options = ("--seed","50","0",str(gap+16))
        original = compile_nav(bsp,*options)
        fast = compile_nav(bsp,"--fast-vis","-threads","4",*options)
        check(normalized(original)==normalized(fast),"bridge visibility")
        check(len(stages["merged"])==2 and len(stages["overhangs"])==(4 if gap==85 else 2),
              "SDK overhang split")
        for stage,rows in stages.items():
            high = {r[0] for r in rows if r[1][4]>1}
            drops = [(r[0],k) for r in rows for side in r[3:] for k in side if (r[0] in high)!=(k in high)]
            check(high and bool(drops)==(gap==85) and all(i in high for i,j in drops),
                  ("SDK ceiling/drop boundary",gap,stage,drops))
    print("SDK ordered graph, mesh-only round trip, overhang/drop, encounter paths and sniper flags OK")
    nav.write_bytes(b"existing reference")
    r = subprocess.run([exe,"--compile",bsp,nav],capture_output=True,timeout=10)
    check(r.returncode==1 and nav.read_bytes()==b"existing reference","SDK overwrote a NAV")
    nav.unlink()
    for args in (["--compile","--fast-vis","--mesh-only",bsp,nav],
                 ["--compile","-threads","4",bsp,nav],["--fast-vis",bsp],["--fast-spots",bsp],
                 ["--cuda-vis",bsp],["--compile","--cuda-vis","--mesh-only",bsp,nav],
                 ["--compile","--fast-vis","--cuda-vis",bsp,nav],
                 ["--compile","--fast-spots","--mesh-only",bsp,nav],
                 ["--compile","--fast-spots","--full-spots",bsp,nav],
                 ["--compile","--full-spots","--fast-spots",bsp,nav],
                 ["--compile",bsp],["--compile","--full-spots","--mesh-only",bsp,nav],
                 ["--full-spots",bsp],["--stages",bsp,nav],[bsp,nav],["--auto-seeds",bsp],["--walk-stairs",bsp]):
        result = subprocess.run([exe,*args],capture_output=True,timeout=10)
        check(result.returncode==1 and not nav.exists(),"probe accepted unsupported output or mode")
    print("SDK visited-seed early termination, independent rooms, invalid modes and output protection OK")


def compare_analysis_corpus(exe, game, nav, cuda=False):
    """Separate opt-in set, not a claim about the correctness of a shipped NAV."""
    from suite import sources
    groups = [(game/"maps",["dev_5_sprp","dev_8_many_materials","dev_9_vvis","inclined","lighting",
                            "positivez","room","gm_concretesilence_d","gm_waters_d"]),
              (game/"addons/testmaps/maps",["splashtest_sprp","splashtest_disp","splashtest_world",
                                           "splashtest_hugeface","splashtest_brushent","splashtest_hugeprop"])]
    options = [*sources(game),"--static-scene","--approx-props"]

    def generate(bsp, *args):
        check(not nav.exists(), "occupied SDK corpus output")
        p = subprocess.run([exe,"--compile",*options,*args,bsp,nav],capture_output=True,timeout=120,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        check(not p.returncode,(bsp,p.returncode,p.stderr[-500:]))
        try:
            return nav.read_bytes()
        finally:
            nav.unlink()

    pairs = tests = paths = events = spots = 0
    for root,names in groups:
        for name in names:
            bsp = root/(name+".bsp")
            original = generate(bsp,"--full-spots")
            details = SpotData()
            graph = decode(original,details=details)
            validate_encounters(graph,details)
            n = len(graph)
            fast = generate(bsp,"--fast-mesh","--fast-spots","--fast-vis","-threads","4")
            check(normalized(original,details=SpotData())==normalized(fast,details=SpotData()),
                  name+" SDK vs accelerated NAV mismatch beyond visibility order")
            if cuda:
                check(fast==generate(bsp,"--fast-mesh","--fast-spots","--cuda-vis","-threads","4"),
                      name+" CPU vs CUDA byte mismatch")
            routes = [seq for group in details.paths.values() for _,_,seq in group]
            print("SDK / accelerated",name,n,"areas,",len(routes),"paths, NAV identical after sorting",flush=True)
            spots += len(details.positions)
            paths += len(routes)
            events += sum(map(len,routes))
            pairs += n*n
            tests += 1
    if cuda:
        print("CPU / CUDA byte-identical:",tests,"maps")
    print("SDK / accelerated:",tests,"static-scene maps (approximations allowed),",pairs,
          "ordered pairs including self,",spots,"hiding spots,",paths,"paths,",events,"appearances")
