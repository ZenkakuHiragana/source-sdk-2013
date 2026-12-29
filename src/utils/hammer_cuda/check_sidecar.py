"""Use a disposable job and a radius-free auto-GPU fixture. Never edits the inputs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def require(value, message):
    if not value:
        raise RuntimeError(message)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bin", "game", "fresh_bsp", "prt", "expected_vis_bsp"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    exe = args.bin.resolve() / "vvis.exe"
    expected = args.expected_vis_bsp.read_bytes()
    with tempfile.TemporaryDirectory(prefix="sidecar ", dir=os.getenv("PI_SCRATCHPAD")) as tmp:
        root = Path(tmp).resolve()
        side = root / "fixture.vviscache"

        def solve(label, outcome, *, early=True, signal=b"B", stale=False, path=side, warn=False):
            with tempfile.TemporaryDirectory(dir=root) as wd:
                prt = Path(wd) / args.prt.name
                bsp = prt.with_suffix(".bsp")
                shutil.copyfile(args.prt, prt)
                shutil.copyfile(args.expected_vis_bsp if stale else args.fresh_bsp, bsp)
                before = bsp.read_bytes()
                command = [exe, "-cuda_auto", "-radius_bounds", "-viscachefile", path]
                if early:
                    command.append("-early_prt")
                command.extend(["-game", args.game.resolve(), bsp.with_suffix("")])
                result = subprocess.run(command, cwd=wd, input=signal, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, timeout=180)
                output = result.stdout
                if outcome == "reject":
                    why = b"radius or existing VIS" if stale else b"VBSP did not confirm"
                    require(result.returncode and why in output and bsp.read_bytes() == before,
                            (label, result.returncode, output[-600:]))
                else:
                    marker = b"PortalFlow cache: " + outcome.encode()
                    require(not result.returncode and marker in output and
                            (b"Early PRT: confirmed" in output) == early and
                            (b"could not publish rows" in output) == warn and
                            (b"proof retries" in output) == (outcome == "miss") and
                            bsp.read_bytes() == expected, (label, result.returncode, output[-600:]))
                if warn:
                    require(b"leaving unrecognized or linked sidecar untouched" in output,
                            (label, output[-600:]))
                print("PASS", label, outcome, flush=True)

        for flag in ("-viscache", "-viscachefile"):
            conflict = [exe, "-cuda_auto", "-viscachefile", side, flag, root, "-game",
                        args.game.resolve(), root / "missing"]
            r = subprocess.run(conflict, cwd=root, input=b"", stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=20)
            require(r.returncode and b"Expected one visibility cache location" in r.stdout, r.stdout[-500:])
            print("PASS conflicting", flag, flush=True)

        solve("no confirmation", "reject", signal=b"")
        require(not side.exists(), "published speculative rows")
        solve("early", "miss")
        previous = (side.read_bytes(), side.stat().st_mtime_ns)
        solve("ordinary", "hit", early=False)
        solve("early", "hit")
        solve("wrong byte", "reject", signal=b"X")
        solve("stale geometry", "reject", stale=True)
        require((side.read_bytes(), side.stat().st_mtime_ns) == previous, "rewrote on hit or rejection")
        for index in (-1, 20):
            with side.open("r+b") as stream:
                stream.seek(index, 2 if index == -1 else 0)
                value = stream.read(1)[0]
                stream.seek(-1, 1)
                stream.write(bytes([value ^ 1]))
            solve("corrupt row" if index == -1 else "corrupt protected header", "miss")
            solve("repaired", "hit")
        other = root / "other.vviscache"
        os.link(side, other)
        with other.open("r+b") as f:
            f.seek(-1, 2)
            value = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([value ^ 1]))
        saved = (side.read_bytes(), side.stat().st_mtime_ns)
        solve("linked miss", "miss", path=other, warn=True)
        require(other.samefile(side) and (side.read_bytes(), side.stat().st_mtime_ns) == saved,
                "modified a linked file")
        other.unlink()
        other.write_bytes(b"not ours")
        solve("unrelated file", "miss", path=other, warn=True)
        require(other.read_bytes() == b"not ours" and set(root.iterdir()) == {side, other},
                "overwrote another file or leaked a temporary file")


if __name__ == "__main__":
    main()
