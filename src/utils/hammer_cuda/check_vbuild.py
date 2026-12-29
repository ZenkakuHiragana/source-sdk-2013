"""Windows smoke test. Use a small known-good self-contained VMF."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "game", "vmf"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--radgame", type=Path)
    args = parser.parse_args()
    cmd = [args.exe.resolve(), "-json", "-game", args.game.resolve()]
    if args.radgame:
        cmd.extend(["-radgame", args.radgame.resolve()])

    with tempfile.TemporaryDirectory(prefix="vbuild smoke ", dir=os.getenv("PI_SCRATCHPAD")) as job:
        root = Path(job).absolute()
        vmf = root / args.vmf.name
        bsp = vmf.with_suffix(".bsp")
        shutil.copyfile(args.vmf, vmf)
        lights = args.vmf.with_suffix(".rad")
        if lights.exists():
            shutil.copyfile(lights, root / lights.name)
        bsp.write_bytes(b"original")
        expected = set(root.iterdir())

        def run(*flags, status=0, cache_state=None):
            verbose = ["-verbose"] if cache_state else []
            result = subprocess.run([*cmd, *verbose, *flags, vmf.with_suffix("")], cwd=root,
                                    capture_output=True, timeout=180)
            doc = json.loads(result.stdout)
            require(doc["exit"] == result.returncode == status, doc)
            if cache_state:
                # Observe selection independently for each run. Small CPU fixtures
                # cannot demonstrate a cache hit; check_sidecar uses a GPU fixture.
                selections = [line for line in result.stderr.splitlines()
                              if line.startswith(b"[VVIS] CUDA auto:")]
                gpu = bool(selections and b"trying GPU" in selections[-1])
                expected_cache = cache_state if gpu else "unused"
                require(doc["stages"][-2]["viscache"] == expected_cache, (selections, doc))
            return doc

        sidecar = vmf.with_suffix(".vviscache")
        plan = run("-dryrun")
        vis = plan["stages"][1]
        require(plan["dryrun"] and vis["viscache"] == "planned" and "-early_prt" in vis["argv"]
                and vis["argv"][vis["argv"].index("-viscachefile") + 1] == str(sidecar), plan)
        cold = run("-dryrun", "-nocache")["stages"][1]
        require("-early_prt" in cold["argv"] and "-viscachefile" not in cold["argv"]
                and "viscache" not in cold, cold)
        run("-nocache", "-viscache", root, "-dryrun", status=2)
        run("-not-an-option", status=2)
        run("-probeprt", "-serial", "-dryrun", status=2)
        run("-probeprt", "-viscache", root, "-dryrun", status=2)
        run("-viscache", root / "absent", "-dryrun", status=1)
        plan = run("-probeprt", "-dryrun")
        require(plan["probe"] == "planned" and plan["stages"][1]["name"] == "PRT", plan)
        require("-viscachefile" not in plan["stages"][2]["argv"], "probe used a sidecar")
        plan = run("-viscache", root, "-dryrun")
        vis = plan["stages"][1]
        require(vis["viscache"] == "planned" and "-early_prt" not in vis["argv"]
                and "-viscache" in vis["argv"], plan)
        require(set(root.iterdir()) == expected, "dry run left files behind")
        lock = bsp.with_suffix(".bsp.vbuild-lock")
        lock.touch()
        run(status=1)
        require(lock.exists(), "removed another job's lock")
        lock.unlink()
        require(bsp.read_bytes() == b"original", "overwrote old BSP")
        auto = run("-both", "-final", "-cuda_auto", cache_state="miss")
        require([s["name"] for s in auto["stages"][-3:]] == ["VBSP", "VVIS", "VRAD"], auto)
        miss = auto["stages"][-2]["viscache"]
        require(miss in ("miss", "unused") and sidecar.exists() == (miss == "miss"), auto)
        if sidecar.exists():
            expected.add(sidecar)
        before = bsp.read_bytes()
        require(before.startswith(b"VBSP"), "expected BSP")
        serial = run("-serial", cache_state="hit")["stages"]
        require(len(serial) == 3 and serial[1]["viscache"] == ("hit" if miss == "miss" else "unused"),
                serial)
        require(bsp.read_bytes() == before, "use a deterministic small fixture; BSP bytes differ")
        probe = run("-probeprt")
        require(probe["probe"] in ("matched", "skipped", "rejected"), probe)
        require(bsp.read_bytes() == before, "probe changed output")
        with tempfile.TemporaryDirectory(dir=root) as cache:
            for state in ("miss", "hit"):
                row = run("-viscache", cache, cache_state=state)
                vis = [s for s in row["stages"] if s["name"] == "VVIS"][-1]
                stored = (Path(cache) / "vvis-flow-v1.bin").exists()
                require(stored == (vis["viscache"] != "unused"), vis)
                require(bsp.read_bytes() == before, "cache changed output")
        vmf.write_bytes(b"broken")
        run("-serial", status=1)
        require(bsp.read_bytes() == before and set(root.iterdir()) == expected, "unsafe failure")
        print("PASS", len(before), "bytes, fallback:", bool(auto["fallback"]), "cache:", miss)


if __name__ == "__main__":
    main()
