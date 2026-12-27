"""Run the ordered VVIS check and/or per-bounce VRAD check on a private BSP copy."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess


def run(tool, options, args):
    log = args.output / (tool + ".txt")
    command = [str(args.bin / (tool + ".exe")), "-cuda_check", "-threads", str(args.threads),
               "-game", str(args.game), *options, args.bsp.name]
    print(f"Running {tool}; log: {log}", flush=True)
    with log.open("xb") as stream:
        subprocess.run(command, cwd=args.output, stdout=stream, stderr=subprocess.STDOUT, check=True)
    data = log.read_bytes()
    if tool == "vvis":
        match = re.search(rb"CUDA verified ([1-9][0-9]*) ordered PortalFlow rows", data)
        if not match:
            raise RuntimeError(f"No verified PortalFlow rows: {log}")
        print(f"Verified {int(match[1])} directed portals")
    else:
        # VRAD can exit successfully even if a prop was absent from both solves.
        if b"Error! Unable to load model " in data:
            raise RuntimeError(f"Missing model: check the mod search paths in {log}")
        counts = []
        for part in data.split(b"CUDA transfer table ready:")[1:]:
            verified = re.findall(rb"CUDA verified bounce ([0-9]+)", part)
            if not verified or len(verified) != part.count(b"Bounce #"):
                raise RuntimeError(f"Missing bounce verification: {log}")
            counts.append(len(verified))
        if len(counts) != 2:
            raise RuntimeError(f"Expected two lit passes with bounces (-both): {log}")
        print(f"Verified {sum(counts)} bounces across LDR and HDR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path, help="x64 compiler directory")
    parser.add_argument("--game", required=True, type=Path, help="mod with gameinfo.txt")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--gmod-lights", action="store_true",
                        help="enable VRAD light_directional entities (does not mount game assets)")
    parser.add_argument("--only", choices=("vvis", "vrad"))
    parser.add_argument("bsp", type=Path, help="input BSP (needs matching PRT for VVIS)")
    parser.add_argument("output", type=Path, help="new, non-existing directory for copies and logs")
    args = parser.parse_args()
    if args.gmod_lights and args.only == "vvis":
        parser.error("--gmod-lights requires VRAD")
    args.bin = args.bin.resolve(strict=True)
    args.game = args.game.resolve(strict=True)
    if args.bsp.suffix.lower() != ".bsp" or not args.bsp.is_file() or args.bsp.name.startswith("-"):
        parser.error("expected an existing .bsp input with a non-option filename")
    prt = args.bsp.with_suffix(".prt")
    if args.only != "vrad" and not prt.is_file():
        parser.error(f"missing {prt}")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.bsp, args.output / args.bsp.name)
    if args.only != "vrad":
        shutil.copyfile(prt, args.output / prt.name)
        run("vvis", [], args)
    if args.only != "vvis":
        options = ["-both"]
        if args.gmod_lights:
            options.append("-gmod_lights")
        run("vrad", options, args)


if __name__ == "__main__":
    main()
