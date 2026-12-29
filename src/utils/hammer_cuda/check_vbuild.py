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

        def run(*flags, status=0):
            result = subprocess.run([*cmd, *flags, vmf.with_suffix("")], cwd=root,
                                    capture_output=True, timeout=180)
            doc = json.loads(result.stdout)
            require(doc["exit"] == result.returncode == status, doc)
            return doc

        require(run("-dryrun")["dryrun"], "no plan")
        run("-not-an-option", status=2)
        run("-probeprt", "-serial", "-dryrun", status=2)
        run("-probeprt", "-viscache", root, "-dryrun", status=2)
        run("-viscache", root / "absent", "-dryrun", status=1)
        plan = run("-probeprt", "-dryrun")
        require(plan["probe"] == "planned" and plan["stages"][1]["name"] == "PRT", plan)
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
        auto = run("-both", "-final", "-cuda_auto")
        require([s["name"] for s in auto["stages"][-3:]] == ["VBSP", "VVIS", "VRAD"], auto)
        before = bsp.read_bytes()
        require(before.startswith(b"VBSP"), "expected BSP")
        require(len(run("-serial", "-verbose")["stages"]) == 3, "bad serial stages")
        require(bsp.read_bytes() == before, "use a deterministic small fixture; BSP bytes differ")
        probe = run("-probeprt")
        require(probe["probe"] in ("matched", "skipped", "rejected"), probe)
        require(bsp.read_bytes() == before, "probe changed output")
        with tempfile.TemporaryDirectory(dir=root) as cache:
            for state in ("miss", "hit"):
                row = run("-viscache", cache)
                vis = [s for s in row["stages"] if s["name"] == "VVIS"][-1]
                require(vis["viscache"] in (state, "unused"), vis)
                require(bsp.read_bytes() == before, "cache changed output")
        vmf.write_bytes(b"broken")
        run("-serial", status=1)
        require(bsp.read_bytes() == before and set(root.iterdir()) == expected, "unsafe failure")
        print("PASS", len(before), "bytes, fallback:", bool(auto["fallback"]))


if __name__ == "__main__":
    main()
