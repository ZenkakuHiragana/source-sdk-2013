"""Opt-in full analysis runs; the validator keeps only one NAV row at a time."""
import ctypes
import hashlib
import itertools
import os
import struct
import subprocess
import time

from suite import check


def peak_memory(job):
    # Query the compiler, not the much longer-lived Python interpreter.
    handle = getattr(job, "_handle", None)
    if os.name != "nt" or handle is None:
        return "n/a"

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t*7)]

    stats = ProcessMemoryCounters()
    stats.cb = ctypes.sizeof(stats)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(int(handle)), ctypes.byref(stats), stats.cb)
    return f"{stats.peak/2**20:.2f} MiB" if ok else "n/a"


def validate(f, size, full_spots):
    def take(fmt):
        st = struct.Struct("<"+fmt)
        return st.unpack(f.read(st.size))

    magic,ver,sub,bsp,an,places,unnamed,count = take("4IBHBI")
    check((magic,ver,sub,bsp,an,places,unnamed)==(0xfeedface,16,0,size,1,0,1),
          "unexpected analyzed NAV header")
    parents, used, up, down = {}, set(), {}, {}
    links = records = paths = events = snipers = 0
    flags_by_spot = {}
    seen_spots = set()
    for _ in range(count):
        i,flags = take("II")
        check(i and i not in parents, "duplicate area")
        f.seek(32,1)
        exits = []
        for d in range(4):
            n, = take("I")
            check(n<=count,"invalid neighbour count")
            side = take("I"*n)
            links += n
            used.update(side)
            exits.extend((target,d) for target in side)
            check(i not in side and len(set(side))==n, "invalid adjacency")
        spots, = take("B")
        for _ in range(spots):
            spot, attr = take("I12xB")
            check(spot not in flags_by_spot and (attr&9) in (1,8) and (attr&6)!=6,
                  "invalid hiding spot")
            check(full_spots or not (attr&6), "unexpected sniper bit")
            flags_by_spot[spot] = attr
            snipers += bool(attr&6)
        count_paths, = take("I")
        expected = len(exits)*(len(exits)-1) if full_spots else 0
        check(count_paths==expected, "missing or extra encounters")
        paths += count_paths
        if count_paths:
            for start,end in itertools.permutations(exits,2):
                a,d,b,e,n = take("IBIBB")
                check((a,d)==start and (b,e)==end, "wrong encounter order")
                order = list(struct.iter_unpack("<IB", f.read(5*n)))
                check(len(order)==n and len({k for k,t in order})==n, "truncated or duplicate spot")
                check(all(t<=u for (_,t),(_,u) in zip(order,order[1:])), "unsorted path")
                seen_spots.update(k for k,t in order)
                events += n
        check(take("H")== (0,), "unexpected place")
        for direction in up,down:
            n, = take("I")
            for _ in range(n):
                k, = take("I")
                check(k and k not in direction, "duplicate ladder link")
                direction[k] = i
        f.seek(24,1)
        n, = take("I")
        check(n<=count,"invalid visibility count")
        records += n
        prev = 0
        self_visible = cancels = False
        for target, attr in struct.iter_unpack("<IB",f.read(5*n)):
            check(target>prev and attr<=3,"unsorted or invalid visibility")
            used.add(target)
            prev = target
            self_visible |= target==i and attr==2
            cancels |= attr==0
        parents[i], = take("I")
        check(parents[i] or (self_visible and not cancels), "invalid full visibility row")
    check(all(flags_by_spot.get(k,0)&1 for k in seen_spots),"missing or exposed encounter target")
    check(used<=parents.keys() and all(not j or (j in parents and not parents[j]) for j in parents.values()),
          "unresolved IDs or inherited chain")
    ladders, = take("I")
    check(len(up)==len(down)==ladders, "ladder link count")
    for _ in range(ladders):
        k,w,x,y,Z,X,Y,z,length,d,top,l,r,h,bottom = take("I8f6I")
        check(up.pop(k,None)==bottom and down.pop(k,None)==top and top!=bottom and not (l or r or h)
              and 0<=d<=3 and w>0 and (x,y)==(X,Y) and Z>z and abs(Z-z-length)<.001,
              "invalid ladder")
    check(not f.read(1) and count and records, "trailing data or empty result")
    return count,links,records,ladders,len(flags_by_spot),snipers,paths,events


def stress(exe,game,nav,full_spots=False,field=False,cuda=False):
    addon = game/"addons/testmaps"
    cases = [(addon/"maps/splashtest_manyprops.bsp",["--mount",addon]),
             (game/"maps/gm_construct.bsp",["-game",game,"--static-scene","--auto-seeds"]),
             (game/"maps/gm_blackberry_skatepark.bsp",["-game",game,"--static-scene"])]
    if field:
        # Same map, but the SDK starts at the first spawn instead of automatic hints.
        cases[1] = game/"maps/gm_construct.bsp",["-game",game,"--static-scene"]
    for bsp,options in cases:
        measure_map(exe,bsp,nav,options,name=bsp.stem,full_spots=full_spots,field=field,cuda=cuda)


def measure_map(exe,bsp,nav,options,*,name,full_spots,field,cuda):
    """Measure compiler wall time only. Caller owns the scratch slot on failure."""
    check(not field or full_spots, "SDK field comparisons require full spot validation")
    priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
    print("SDK field:" if field else "Extended analysis:" if full_spots else "Default analysis:",
          name,flush=True)
    if field:
        options = ["--sdk","--full-spots",*options]
    elif full_spots:
        options = [*options,"--full-spots"]
    previous = None
    for gpu in ([False,True] if cuda else [False]):
        check(not nav.exists(), f"occupied: {nav}")
        mode = ["--cuda-vis"] if gpu else []
        print("  CUDA+CPU" if gpu else "  CPU",flush=True)
        start = time.monotonic()
        with subprocess.Popen([exe,*options,*mode,"-threads","4",bsp,nav],creationflags=priority) as job:
            try:
                status = job.wait(timeout=600)
            except BaseException:
                job.kill()
                job.wait()
                raise
            elapsed = time.monotonic()-start
            check(status==0, (bsp,status))
            peak = peak_memory(job)
        with nav.open("rb") as f:
            areas,links,visibility,ladders,spots,snipers,paths,events = validate(f,bsp.stat().st_size,full_spots)
            f.seek(0)
            digest = hashlib.sha256()
            for part in iter(lambda: f.read(1024*1024), b""):
                digest.update(part)
        print("  NAV bytes",nav.stat().st_size)
        nav.unlink()
        check(ladders==int(name=="gm_construct"),"unexpected ladder count")
        if full_spots:
            print(f"  {spots} hiding spots, {snipers} sniper flags, {paths} paths, {events} appearances")
        print(f"{elapsed:.4f}s, peak working set {peak}, {areas} areas, {links} links, "
              f"{visibility} stored visibility records, {ladders} ladders\n"
              f"SHA-256 {digest.hexdigest()}",flush=True)

        if previous is not None:
            check(digest.digest()==previous, f"CUDA changed the NAV: {name}")
            print("  CPU / CUDA: identical SHA-256",flush=True)
        previous = digest.digest()
