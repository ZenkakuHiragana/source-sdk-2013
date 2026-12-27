"""Run the ordered VVIS and/or VRAD bounce, sky, leaf, static prop or transfer checks on a private BSP copy."""
import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess


def check_leaf_ambient(path):
    """Validate this VRAD writer's uncompressed, sequential -both output."""
    data = path.read_bytes()
    if len(data) < 1036 or data[:4] != b"VBSP":
        raise RuntimeError(f"Missing BSP header: {path}")

    def table(index, version, stride):
        start, size, actual, compressed = struct.unpack_from("<4I", data, 8 + 16 * index)
        if (actual != version or compressed or not size or size % stride
                or start < 1036 or start + size > len(data)):
            raise RuntimeError(f"Unexpected BSP lump {index}: {path}")
        return memoryview(data)[start:start + size]

    leaves = len(table(10, 1, 32)) // 32
    for mode, index in (("LDR", 52), ("HDR", 51)):
        refs = list(struct.iter_unpack("<HH", table(index, 0, 4)))
        samples = len(table(index + 4, 1, 28)) // 28
        if len(refs) != leaves or samples > 65536:
            raise RuntimeError(f"{mode} ambient table: {len(refs)} entries for {leaves} leaves, "
                               f"{samples} samples (limit 65536): {path}")
        cursor = 0
        for leaf, (count, first) in enumerate(refs):
            if count:
                if first != cursor or cursor + count > samples:
                    raise RuntimeError(f"{mode} ambient sample range at leaf {leaf}: {path}")
                cursor += count
            # Empty entries can name another leaf. Zero or self means no lit neighbor.
            elif first and first != leaf and (first >= leaves or not refs[first][0]):
                raise RuntimeError(f"{mode} ambient leaf reference at leaf {leaf}: {path}")
        if cursor != samples:
            raise RuntimeError(f"{mode} unreferenced ambient samples: {path}")
        print(f"Checked {mode} ambient indices: {leaves} leaves, {samples} samples")


def vertex_passes(log, data, status):
    """Do not count an automatic CPU fallback as a verified GPU run."""
    records = []
    # Require one complete set of reports per pass, not two copies of one report.
    passes = data.split(b"elapsed")
    if len(passes) != 3:
        raise RuntimeError(f"Expected both VRAD passes: {log}")
    for part in passes[:2]:
        def report(stage, suffix):
            pattern = rb"CUDA vertex " + stage + b" " + status + rb": ([1-9][0-9]*) " + suffix
            hits = re.findall(pattern, part)
            if len(hits) != 1:
                raise RuntimeError(f"Missing or incomplete vertex {stage.decode()} report: {log}")
            return int(hits[0])
        records.append((report(b"lighting", rb"non-solid vertices\."),
                        report(b"shadows", rb"rays, [1-9][0-9]* batches, 0 vertices recomputed on CPU\."),
                        report(b"BSP", rb"rays, [0-9]+ with displacement visits, 0 CPU retries\.")))
    return records


def check_vertex_flags(path):
    with path.open("rb") as stream:
        header = stream.read(1036)
        if len(header) != 1036 or header[:4] != b"VBSP":
            raise RuntimeError(f"Missing BSP header: {path}")
        start, size, _, compressed = struct.unpack_from("<4I", header, 8 + 16 * 59)
        if start < len(header) or size != 4 or compressed:
            raise RuntimeError(f"Invalid map flags: {path}")
        stream.seek(start)
        flags = stream.read(4)
        if len(flags) != 4 or (flags[0] & 3) != 3:
            raise RuntimeError(f"Expected LDR and HDR static prop lighting flags: {path}")


def run(tool, options, args):
    log = args.output / (tool + ".txt")
    sky = tool == "vrad" and args.final_sky
    transfers = tool == "vrad" and args.transfers
    leaf = tool == "vrad" and args.leaf
    flags = []
    if sky:
        flags.append("-cuda_sky_check")
    if transfers:
        flags.append("-cuda_transfers_check")
    if leaf:
        flags.append("-cuda_leaf_check")
    if tool == "vrad" and args.static_props:
        flags.append("-cuda_props_check")
    if not flags:
        flags.append("-cuda_check")
    command = [str(args.bin / (tool + ".exe")), *flags, "-threads", str(args.threads),
               "-game", str(args.game), *options, args.bsp.name]
    print(f"Running {tool}; log: {log}", flush=True)
    with log.open("xb") as stream:
        subprocess.run(command, cwd=args.output, stdout=stream, stderr=subprocess.STDOUT, check=True)
    data = log.read_bytes()
    if tool == "vvis":
        match = re.search(rb"CUDA verified ([1-9][0-9]*) ordered PortalFlow rows", data)
        if not match:
            raise RuntimeError(f"No verified PortalFlow rows: {log}")
        if args.radius_bounds and b"Portal radius bounds: active at" not in data:
            raise RuntimeError(f"No active visibility radius: {log}")
        print(f"Verified {int(match[1])} directed portals")
    else:
        # VRAD can exit successfully even if a prop was absent from both solves.
        if b"Error! Unable to load model " in data:
            raise RuntimeError(f"Missing model: check the mod search paths in {log}")
        if sky:
            packets = re.findall(rb"CUDA sky verified: ([1-9][0-9]*) packets, [1-9][0-9]* batches, 0 CPU retries\.", data)
            if len(packets) != 2:
                raise RuntimeError(f"Expected two verified Final sky passes (-both): {log}")
            print(f"Verified {sum(map(int, packets))} sky packets across LDR and HDR")
        if transfers:
            rays = re.findall(rb"CUDA transfers verified: ([1-9][0-9]*) rays, [1-9][0-9]* packets, [1-9][0-9]* batches\.", data)
            if len(rays) != 2:
                raise RuntimeError(f"Expected two verified transfer passes (-both): {log}")
            print(f"Verified {sum(map(int, rays))} transfer rays across LDR and HDR")
        if leaf:
            rays = re.findall(rb"CUDA leaf verified: ([1-9][0-9]*) rays, [0-9]+ with displacement visits, 0 CPU retries\.", data)
            if len(rays) != 2:
                raise RuntimeError(f"Expected two verified leaf passes (-both): {log}")
            check_leaf_ambient(args.output / args.bsp.name)
            print(f"Verified {sum(map(int, rays))} ambient rays across LDR and HDR")
        if args.static_props:
            counts = vertex_passes(log, data, b"verified")
            check_vertex_flags(args.output / args.bsp.name)
            print(f"Verified {sum(row[0] for row in counts)} non-solid prop vertices across LDR and HDR")
        if sky or transfers or leaf or args.static_props:
            return
        counts = []
        for part in data.split(b"CUDA transfer table ready:")[1:]:
            verified = re.findall(rb"CUDA verified bounce ([0-9]+)", part)
            if not verified or len(verified) != part.count(b"Bounce #"):
                raise RuntimeError(f"Missing bounce verification: {log}")
            counts.append(len(verified))
        if len(counts) != 2:
            raise RuntimeError(f"Expected two lit passes with bounces (-both): {log}")
        print(f"Verified {sum(counts)} bounces across LDR and HDR")


def check_viscache(prt, args, options):
    # Never seed the cache with the verifier's result. Exercise the actual
    # automatic solver, hit, corruption recovery and subsequent hit.
    slot = (args.output / "viscache").resolve()
    slot.mkdir()
    record = slot / "vvis-flow-v1.bin"
    checked = (args.output / args.bsp.name).read_bytes()
    for case, hit in (("cold", False), ("warm", True), ("damaged", False), ("repaired", True)):
        if case == "damaged":
            with record.open("r+b") as file:
                file.seek(-1, 2)
                flipped = file.read(1)[0] ^ 1
                file.seek(-1, 2)
                file.write(bytes([flipped]))
        directory = slot / case
        directory.mkdir()
        shutil.copyfile(args.bsp, directory / args.bsp.name)
        shutil.copyfile(prt, directory / prt.name)
        command = [str(args.bin / "vvis.exe"), "-cuda_auto", *options, "-viscache", str(slot),
                   "-threads", str(args.threads), "-game", str(args.game), args.bsp.name]
        log = directory / "vvis.txt"
        with log.open("xb") as stream:
            subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT, check=True)
        data = log.read_bytes()
        if args.radius_bounds and b"Portal radius bounds: active at" not in data:
            raise RuntimeError(f"Inactive radius bounds in automatic run: {log}")
        if b"trying GPU" not in data:
            raise RuntimeError(f"Use a map large enough for automatic CUDA selection: {log}")
        if (data.count(b"PortalFlow cache: hit,") != int(hit)
                or data.count(b"PortalFlow cache: miss;") != int(not hit)
                or data.count(b"proof retries") != int(not hit)
                or b"could not publish" in data or b"discarded entire GPU" in data):
            raise RuntimeError(f"Unexpected PortalFlow cache behavior: {log}")
        if not record.is_file() or (directory / args.bsp.name).read_bytes() != checked:
            raise RuntimeError(f"Missing cache or output differs from ordered verification: {log}")
    print("Verified PortalFlow cache hit and corruption recovery")


def check_reuse(options, args):
    # The normal *_check modes deliberately bypass their own reuse path.
    # Re-run the same input without checks and require evidence of real hits.
    output = args.output / "reuse"
    flags = [switch for enabled, switch in (
        (args.final_sky, "-cuda_sky"),
        (args.transfers, "-cuda_transfers"),
        (args.leaf, "-cuda_leaf"),
    ) if enabled]
    if args.final_sky and args.transfers and args.leaf:
        # Exercise the everyday preset against the individual strict checks.
        flags = ["-cuda_auto"]
    command = [str(args.bin / "vrad.exe"), *flags, "-threads", str(args.threads),
               "-game", str(args.game), *options, args.bsp.name]
    log = output / "vrad.txt"
    print(f"Checking reuse against the independent passes; log: {log}", flush=True)
    with log.open("xb") as stream:
        subprocess.run(command, cwd=output, stdout=stream, stderr=subprocess.STDOUT, check=True)
    data = log.read_bytes()
    reference = (args.output / "vrad.txt").read_bytes()
    if b"Error! Unable to load model " in data or data.count(b"elapsed") != 2:
        raise RuntimeError(f"Incomplete VRAD build or missing model: {log}")
    if args.final_sky:
        hits = re.findall(rb"Sky reuse matched: ([1-9][0-9]*) packets", data)
        traced = re.findall(rb"CUDA sky complete: ([0-9]+) packets, [0-9]+ batches, 0 CPU retries\.", data)
        expected = re.findall(rb"CUDA sky verified: ([0-9]+) packets", reference)
        if (len(hits) != 1 or len(traced) != 2 or traced[0] != expected[0] or
                int(traced[1]) + int(hits[0]) != int(expected[1])):
            raise RuntimeError(f"Missing HDR sky reuse or packet count mismatch: {log}")
        print(f"Reused {int(hits[0])} HDR sky packets")
    if args.transfers:
        saved = re.findall(rb"Transfer reuse saved: ([1-9][0-9]*) entries", data)
        hits = re.findall(rb"Transfer reuse matched: ([1-9][0-9]*) entries", data)
        traced = re.findall(rb"CUDA transfers complete: ([1-9][0-9]*) rays", data)
        expected = re.findall(rb"CUDA transfers verified: ([1-9][0-9]*) rays", reference)
        if len(hits) != 1 or saved != hits or len(traced) != 1 or traced * 2 != expected:
            raise RuntimeError(f"Missing transfer reuse or ray count mismatch: {log}")
        print(f"Reused {int(hits[0])} HDR transfers")
    if args.leaf:
        traced = re.findall(rb"CUDA leaf complete: ([1-9][0-9]*) rays, [0-9]+ with displacement visits, 0 CPU retries\.", data)
        expected = re.findall(rb"CUDA leaf verified: ([1-9][0-9]*) rays", reference)
        if traced != expected:
            raise RuntimeError(f"Leaf ambient count mismatch or fallback: {log}")
    if args.static_props:
        verified = vertex_passes(args.output / "vrad.txt", reference, b"verified")
        if vertex_passes(log, data, b"complete") != verified:
            raise RuntimeError(f"Static prop check and reuse counts differ: {log}")
    if (output / args.bsp.name).read_bytes() != (args.output / args.bsp.name).read_bytes():
        raise RuntimeError(f"Reused BSP differs from independent checks: {log}")
    print("Reused and independently checked BSPs match byte for byte")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path, help="x64 compiler directory")
    parser.add_argument("--game", required=True, type=Path, help="mod with gameinfo.txt")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--disp-extra", action="store_true",
                        help="supersample displacement lighting in VRAD")
    parser.add_argument("--gmod-lights", action="store_true",
                        help="enable VRAD GMod directional lights and sun bump response (does not mount game assets)")
    parser.add_argument("--final-sky", action="store_true",
                        help="check -both -final sky visibility instead of bounces (needs light_environment)")
    parser.add_argument("--transfers", action="store_true",
                        help="check transfer rays instead of bounces; combine with --final-sky to check both")
    parser.add_argument("--leaf", action="store_true",
                        help="check Final leaf ambient hits instead of bounces; can combine with sky or transfers")
    parser.add_argument("--static-props", action="store_true",
                        help="enable -staticproplighting and compare non-solid vertex colors on CPU")
    parser.add_argument("--reuse", action="store_true",
                        help="also require cache hits and byte-identical VRAD output from a second copy")
    parser.add_argument("--radius-bounds", action="store_true",
                        help="require active VVIS bounds on a map with a fog visibility radius")
    parser.add_argument("--viscache", action="store_true",
                        help="also check VVIS cache reuse and corruption recovery on an auto-CUDA map")
    parser.add_argument("--only", choices=("vvis", "vrad"))
    parser.add_argument("bsp", type=Path, help="input BSP (needs matching PRT for VVIS)")
    parser.add_argument("output", type=Path, help="new, non-existing directory for copies and logs")
    args = parser.parse_args()
    if args.radius_bounds and args.only == "vrad":
        parser.error("--radius-bounds requires VVIS")
    if args.viscache and args.only == "vrad":
        parser.error("--viscache requires VVIS")
    if args.reuse and not (args.final_sky or args.transfers):
        parser.error("--reuse requires --final-sky or --transfers")
    if args.static_props and args.only == "vvis":
        parser.error("--static-props requires VRAD")
    if args.static_props and args.reuse and not (args.final_sky and args.transfers and args.leaf):
        parser.error("--static-props with --reuse requires --final-sky, --transfers and --leaf")
    if args.leaf and args.only == "vvis":
        parser.error("--leaf requires VRAD")
    if args.transfers and args.only == "vvis":
        parser.error("--transfers requires VRAD")
    if args.final_sky and args.only == "vvis":
        parser.error("--final-sky requires VRAD")
    if args.disp_extra and args.only == "vvis":
        parser.error("--disp-extra requires VRAD")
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
        options = ["-radius_bounds"] if args.radius_bounds else []
        run("vvis", options, args)
        if args.viscache:
            check_viscache(prt, args, options)
    if args.only != "vvis":
        options = ["-both"]
        if args.final_sky or args.transfers or args.leaf or args.static_props:
            options.append("-final")
        if args.static_props:
            options.append("-staticproplighting")
        if args.disp_extra:
            options.append("-disp_extra")
        if args.gmod_lights:
            options.append("-gmod_lights")
        if args.reuse:
            other = args.output / "reuse"
            other.mkdir()
            shutil.copyfile(args.output / args.bsp.name, other / args.bsp.name)
        run("vrad", options, args)
        if args.reuse:
            check_reuse(options, args)


if __name__ == "__main__":
    main()
