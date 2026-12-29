"""Integration check for the private early-VIS contract, with trusted BSPs."""
import argparse
import hashlib
from pathlib import Path
import secrets
import struct
import subprocess
import tempfile
import zlib

from early_vis import HEADER, PAYLOAD_START, TAG_SIZE, early_vis_message


def check(vrad, game, raw, visible, folder):
    geometry = raw.read_bytes()
    if not geometry or raw.suffix.lower() != ".bsp":
        raise ValueError("Use a fresh .bsp as RAW_BSP")
    final = visible.read_bytes()
    tag = secrets.token_hex(8)
    message = early_vis_message(tag, geometry, final)
    bsp = folder / raw.name
    args = [str(vrad), "-both", "-final", "-cuda_auto", "-game", str(game), str(bsp)]
    early = [*args[:1], "-early_vis", tag, *args[1:]]

    def run(command, source, payload=None, error=None):
        bsp.write_bytes(source)
        proc = subprocess.run(
            command, cwd=folder, timeout=300, input=payload,
            stdin=subprocess.DEVNULL if payload is None else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        log = proc.stdout.decode(errors="replace")
        if error:
            if (not proc.returncode or "Early VIS: " + error not in log
                    or bsp.read_bytes() != source):
                raise RuntimeError(f"Expected rejection: {error}\n{log[-800:]}")
            print("Rejected:", error)
            return None
        if (proc.returncode or log.count("elapsed") != 2
                or log.count("Early VIS: joined ") != int(payload is not None)
                or "No vis information" in log):
            raise RuntimeError(f"Lighting failed\n{log[-800:]}")
        return bsp.read_bytes()

    # The helper must reject non-VIS changes before sending anything.
    # Exercise block equality at the very end of a nonempty lump,
    # including a later chunk if any unchanged lump exceeds 256 KiB.
    map_revision = 1032
    leaf_version = 8 + 16 * 10 + 8
    unchanged = (struct.unpack_from("<II", final, 8 + 16 * i)
                 for i in range(64) if i not in (4, 10, 35, 46, 51, 52, 55, 56))
    off, size = max(unchanged, key=lambda span: span[1])
    if not size:
        raise ValueError("Expected nonempty geometry")
    for pos in (map_revision, leaf_version, off + size - 1):
        changed = bytearray(final)
        changed[pos] ^= 1
        try:
            early_vis_message(tag, geometry, changed)
        except ValueError:
            continue
        raise RuntimeError(f"Accepted a changed BSP field at {pos}")

    run(early, geometry, None, "private")
    run(early, geometry, b"", "incomplete data")
    run(early, geometry, b"!" + message[1:], "wrong job")
    run(early, geometry, message[:-1], "incomplete data")
    run(early, geometry, message + b"!", "trailing data")
    run(early, final, message, "expected fresh geometry")
    damaged = bytearray(message)
    damaged[-1] ^= 1
    run(early, geometry, damaged, "damaged data")

    wrong_leaf_crc = bytearray(message)
    wrong_leaf_crc[PAYLOAD_START - 8] ^= 1  # penultimate uint32
    run(early, geometry, wrong_leaf_crc, "wrong header or geometry")

    def mutate(start, value, error):
        damaged = bytearray(message)
        damaged[start:start + len(value)] = value
        crc = zlib.crc32(damaged[PAYLOAD_START:])
        damaged[PAYLOAD_START - 4:PAYLOAD_START] = crc.to_bytes(4, "little")
        run(early, geometry, damaged, error)

    # Invalid first PVS offset and fog byte, with valid payload checksums.
    mutate(PAYLOAD_START + 4, bytes(4), "invalid PVS/PAS rows")
    vis_size = HEADER.unpack_from(message, TAG_SIZE)[3]
    mutate(PAYLOAD_START + vis_size, bytes([2]), "bad fog flag")

    normal = run(args, final)
    actual = run(early, geometry, message)
    if normal != actual:
        first = next((i for i, (x, y) in enumerate(zip(normal, actual)) if x != y),
                     min(len(normal), len(actual)))
        raise RuntimeError(f"BSPs differ at byte {first}, sizes {len(normal)} / {len(actual)}")
    print("Exact BSP:", hashlib.sha256(normal).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vrad", "game", "raw", "visible"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(opts.vrad.resolve(strict=True), opts.game.resolve(strict=True),
              opts.raw.resolve(strict=True), opts.visible.resolve(strict=True),
              Path(directory))
