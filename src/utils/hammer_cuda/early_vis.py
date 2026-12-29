"""Private x64 driver helper. Not a general BSP parser or a job manager.

Use only with trusted, uncompressed VBSP v20 output and its own completed
Full VVIS run. The caller must check both child exits and logs, the PRT,
and that the isolated VRAD input still equals the original geometry.
"""
import re
import struct
import zlib

# Wire layout shared with early_vis.inc. Both ends reject unknown versions.
TAG_SIZE = 16
HEADER = struct.Struct("<4s5I")
PAYLOAD_START = TAG_SIZE + HEADER.size


def _require(ok, reason):
    if not ok:
        raise ValueError("Early VIS: " + reason)


def _game_lump(data, start):
    # dgamelump directory entries use absolute file offsets. Ignore the
    # relocation only: same IDs, versions, sizes, ordering and payload.
    if not data:
        return data
    _require(len(data) >= 4, "short game lump")
    count, = struct.unpack_from("<I", data)
    first = 4 + 16 * count
    _require(first <= len(data), "short game directory")
    normal = bytearray(data)
    for offset in range(4, first, 16):
        flags, _, absolute, size = struct.unpack_from("<HHII", data, offset + 4)
        relative = absolute - start
        _require(not flags and first <= relative <= len(data) - size, "game entry")
        struct.pack_into("<I", normal, offset + 8, relative)
    return normal


def _lumps(bsp):
    _require(len(bsp) >= 1036 and bsp[:8] == b"VBSP\x14\0\0\0", "expected BSP v20")
    view = memoryview(bsp)
    spans = []
    blocks = []
    for i in range(64):
        start, size, version, packed = struct.unpack_from("<4I", bsp, 8 + 16 * i)
        end = start + size
        _require(not packed and end <= len(bsp), f"packed or truncated lump {i}")
        if size:
            _require(start >= 1036 and not start % 4, f"invalid offset for lump {i}")
            spans.append((start, end))
        data = view[start:end]
        blocks.append((version, _game_lump(data, start) if i == 35 else data))
    spans.sort()
    _require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlapping lumps")
    return blocks


def _same(a, b):
    # memoryview equality walks individual elements. Compare bounded
    # chunks as bytes without duplicating both entire BSPs.
    block = 256 * 1024
    return len(a) == len(b) and all(
        bytes(a[i:i + block]) == bytes(b[i:i + block])
        for i in range(0, len(a), block)
    )


def early_vis_message(tag, geometry, visible):
    """Return the sole message for a fresh job, or raise before releasing it.

    Generate a new tag (secrets.token_hex(8)) per job. Only the receiving
    DLL decodes and bounds-checks the PVS and PAS rows. A successful write
    to the pipe does not imply the child accepted the result.
    """
    _require(len(tag) == TAG_SIZE and re.fullmatch("[0-9a-f]+", tag), "invalid job tag")
    raw, final = _lumps(geometry), _lumps(visible)
    _require(geometry[1032:1036] == visible[1032:1036], "map revision changed")
    versions = {4: 0, 10: 1, 46: 0, 51: 0, 52: 0, 55: 1, 56: 1}
    for i, (old, new) in enumerate(zip(raw, final)):
        if i in versions:
            _require(old[0] == new[0] == versions[i], f"unsupported version of lump {i}")
        else:
            _require(old[0] == new[0] and _same(old[1], new[1]), f"unexpected change in lump {i}")

    # v1 leaf: only CONTENTS_TESTFOGVOLUME (0x100) may change.
    leaves, target = raw[10][1], final[10][1]
    n, remainder = divmod(len(leaves), 32)
    _require(0 < n <= 65536 and not remainder and len(leaves) == len(target), "leaf count")
    fog = bytes(v & 1 for v in target[1::32])
    patched = bytearray(leaves)
    patched[1::32] = bytes((v & 254) | f for v, f in zip(leaves[1::32], fog))
    _require(patched == target, "non-fog leaf change")

    # With no VBSP ambient data, bsplib::LoadLeafs synthesizes the same
    # one zero sample per leaf for both processes.
    index = b"".join(struct.pack("<HH", 1, i) for i in range(n))
    for i in (51, 52, 55, 56):
        expected = index if i in (51, 52) else bytes(n * 28)
        _require(not raw[i][1] and final[i][1] == expected, f"ambient lump {i}")

    vis, water = final[4][1], final[46][1]
    _require(not raw[4][1] and 4 <= len(vis) <= 0x1000000, "VIS length")
    clusters, = struct.unpack_from("<I", vis)
    _require(0 < clusters <= 65536 and 4 + 8 * clusters <= len(vis), "cluster count")
    _require(len(water) == n * 2, "water length")
    payload = b"".join((vis, fog, water))
    header = HEADER.pack(b"VIS1", n, clusters, len(vis), zlib.crc32(leaves), zlib.crc32(payload))
    return b"".join((tag.encode("ascii"), header, payload))
