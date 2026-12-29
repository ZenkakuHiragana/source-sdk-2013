// Early VIS wire message for vbuild.exe. Exact port of
// early_vis.py::early_vis_message; layout shared with early_vis.inc.
// Use only with trusted, uncompressed VBSP v20 output and its own
// completed Full VVIS run. Throws std::runtime_error before any byte of
// the message exists if early release is not allowed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static const std::size_t EarlyVisTagSize = 16;

inline void EarlyVisRequire(bool ok, const std::string &reason)
{
	if (!ok)
		throw std::runtime_error("Early VIS: " + reason);
}

inline std::uint32_t EarlyVisU32(const std::string &s, std::size_t at)
{
	return std::uint32_t(static_cast<unsigned char>(s[at])) |
	       std::uint32_t(static_cast<unsigned char>(s[at + 1])) << 8 |
	       std::uint32_t(static_cast<unsigned char>(s[at + 2])) << 16 |
	       std::uint32_t(static_cast<unsigned char>(s[at + 3])) << 24;
}

inline std::uint16_t EarlyVisU16(const std::string &s, std::size_t at)
{
	return std::uint16_t(static_cast<unsigned char>(s[at]) |
	                     static_cast<unsigned char>(s[at + 1]) << 8);
}

inline void EarlyVisPutU32(std::string &s, std::uint32_t v)
{
	for (int i = 0; i < 4; ++i)
		s.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

inline void EarlyVisSetU32(std::string &s, std::size_t at, std::uint32_t v)
{
	for (int i = 0; i < 4; ++i)
		s[at + std::size_t(i)] = static_cast<char>((v >> (8 * i)) & 0xFFu);
}

// zlib.crc32 (reflected, polynomial 0xEDB88320, init/final ~0).
inline std::uint32_t EarlyVisCrc32(const std::string &data)
{
	static const std::vector<std::uint32_t> table = [] {
		std::vector<std::uint32_t> t(256);
		for (std::uint32_t n = 0; n < 256; ++n)
		{
			std::uint32_t c = n;
			for (int k = 0; k < 8; ++k)
				c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
			t[n] = c;
		}
		return t;
	}();
	std::uint32_t crc = 0xFFFFFFFFu;
	for (char ch : data)
		crc = table[(crc ^ static_cast<unsigned char>(ch)) & 0xFFu] ^ (crc >> 8);
	return crc ^ 0xFFFFFFFFu;
}

struct EarlyVisLump
{
	std::uint32_t version;
	std::string data; // lump 35 holds the relocation-normalized copy
};

// dgamelump directory entries use absolute file offsets. Ignore the
// relocation only: same IDs, versions, sizes, ordering and payload.
inline std::string EarlyVisGameLump(std::string data, std::uint64_t start)
{
	if (data.empty())
		return data;
	EarlyVisRequire(data.size() >= 4, "short game lump");
	const std::uint64_t count = EarlyVisU32(data, 0);
	const std::uint64_t first = 4 + 16 * count;
	EarlyVisRequire(first <= data.size(), "short game directory");
	const std::int64_t length = static_cast<std::int64_t>(data.size());
	std::string normal = data;
	for (std::size_t offset = 4; offset < first; offset += 16)
	{
		const std::uint16_t flags = EarlyVisU16(data, offset + 4);
		const std::uint32_t absolute = EarlyVisU32(data, offset + 8);
		const std::uint32_t size = EarlyVisU32(data, offset + 12);
		const std::int64_t relative =
		    static_cast<std::int64_t>(absolute) - static_cast<std::int64_t>(start);
		EarlyVisRequire(!flags && static_cast<std::int64_t>(first) <= relative &&
		                    relative <= length - static_cast<std::int64_t>(size),
		                "game entry");
		EarlyVisSetU32(normal, offset + 8, static_cast<std::uint32_t>(relative));
	}
	return normal;
}

inline std::vector<EarlyVisLump> EarlyVisLumps(const std::string &bsp)
{
	static const char magic[8] = {'V', 'B', 'S', 'P', '\x14', '\0', '\0', '\0'};
	EarlyVisRequire(bsp.size() >= 1036 && bsp.compare(0, 8, magic, 8) == 0,
	                "expected BSP v20");
	std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
	std::vector<EarlyVisLump> blocks;
	blocks.reserve(64);
	for (int i = 0; i < 64; ++i)
	{
		const std::size_t at = 8 + 16 * std::size_t(i);
		const std::uint64_t start = EarlyVisU32(bsp, at);
		const std::uint64_t size = EarlyVisU32(bsp, at + 4);
		const std::uint32_t version = EarlyVisU32(bsp, at + 8);
		const std::uint32_t packed = EarlyVisU32(bsp, at + 12);
		const std::uint64_t end = start + size;
		EarlyVisRequire(!packed && end <= bsp.size(),
		                "packed or truncated lump " + std::to_string(i));
		if (size)
		{
			EarlyVisRequire(start >= 1036 && !(start % 4),
			                "invalid offset for lump " + std::to_string(i));
			spans.emplace_back(start, end);
		}
		std::string data = bsp.substr(static_cast<std::size_t>(start),
		                              static_cast<std::size_t>(size));
		if (i == 35)
			data = EarlyVisGameLump(std::move(data), start);
		blocks.push_back(EarlyVisLump{version, std::move(data)});
	}
	std::sort(spans.begin(), spans.end());
	bool disjoint = true;
	for (std::size_t k = 1; k < spans.size(); ++k)
		disjoint = disjoint && spans[k - 1].second <= spans[k].first;
	EarlyVisRequire(disjoint, "overlapping lumps");
	return blocks;
}

// Return the sole message for a fresh job, or throw before releasing it.
// Generate a new 16-digit lowercase hex tag per job. Only the receiving
// DLL decodes and bounds-checks the PVS and PAS rows. A successful write
// to the pipe does not imply the child accepted the result.
inline std::string EarlyMessage(const std::string &tag, const std::string &geometry,
                                const std::string &visible)
{
	EarlyVisRequire(tag.size() == EarlyVisTagSize &&
	                    tag.find_first_not_of("0123456789abcdef") == std::string::npos,
	                "invalid job tag");
	const std::vector<EarlyVisLump> raw = EarlyVisLumps(geometry);
	const std::vector<EarlyVisLump> final_ = EarlyVisLumps(visible);
	EarlyVisRequire(geometry.compare(1032, 4, visible, 1032, 4) == 0, "map revision changed");
	for (int i = 0; i < 64; ++i)
	{
		const EarlyVisLump &oldLump = raw[std::size_t(i)];
		const EarlyVisLump &newLump = final_[std::size_t(i)];
		int expected = -1;
		switch (i)
		{
		case 4: case 46: case 51: case 52: expected = 0; break;
		case 10: case 55: case 56: expected = 1; break;
		default: break;
		}
		if (expected >= 0)
			EarlyVisRequire(oldLump.version == newLump.version &&
			                    newLump.version == std::uint32_t(expected),
			                "unsupported version of lump " + std::to_string(i));
		else
			EarlyVisRequire(oldLump.version == newLump.version && oldLump.data == newLump.data,
			                "unexpected change in lump " + std::to_string(i));
	}

	// v1 leaf: only CONTENTS_TESTFOGVOLUME (0x100) may change.
	const std::string &leaves = raw[10].data;
	const std::string &target = final_[10].data;
	const std::size_t n = leaves.size() / 32;
	const std::size_t remainder = leaves.size() % 32;
	EarlyVisRequire(0 < n && n <= 65536 && !remainder && leaves.size() == target.size(),
	                "leaf count");
	std::string fog(n, '\0');
	for (std::size_t k = 0; k < n; ++k)
		fog[k] = static_cast<char>(static_cast<unsigned char>(target[32 * k + 1]) & 1u);
	std::string patched = leaves;
	for (std::size_t k = 0; k < n; ++k)
		patched[32 * k + 1] = static_cast<char>(
		    (static_cast<unsigned char>(leaves[32 * k + 1]) & 254u) |
		    static_cast<unsigned char>(fog[k]));
	EarlyVisRequire(patched == target, "non-fog leaf change");

	// With no VBSP ambient data, bsplib::LoadLeafs synthesizes the same
	// one zero sample per leaf for both processes.
	std::string index;
	index.reserve(n * 4);
	for (std::size_t k = 0; k < n; ++k)
	{
		index.push_back('\x01');
		index.push_back('\0');
		index.push_back(static_cast<char>(k & 0xFFu));
		index.push_back(static_cast<char>((k >> 8) & 0xFFu));
	}
	const std::string zeros(n * 28, '\0');
	for (int i : {51, 52, 55, 56})
	{
		const std::string &expected = (i == 51 || i == 52) ? index : zeros;
		EarlyVisRequire(raw[std::size_t(i)].data.empty() &&
		                    final_[std::size_t(i)].data == expected,
		                "ambient lump " + std::to_string(i));
	}

	const std::string &vis = final_[4].data;
	const std::string &water = final_[46].data;
	EarlyVisRequire(raw[4].data.empty() && 4 <= vis.size() && vis.size() <= 0x1000000,
	                "VIS length");
	const std::uint64_t clusters = EarlyVisU32(vis, 0);
	EarlyVisRequire(0 < clusters && clusters <= 65536 && 4 + 8 * clusters <= vis.size(),
	                "cluster count");
	EarlyVisRequire(water.size() == n * 2, "water length");

	std::string payload;
	payload.reserve(vis.size() + fog.size() + water.size());
	payload += vis;
	payload += fog;
	payload += water;

	// "<4s5I": magic, leaves, clusters, VIS bytes, leaf CRC, payload CRC.
	std::string message = tag;
	message.reserve(EarlyVisTagSize + 24 + payload.size());
	message.append("VIS1", 4);
	EarlyVisPutU32(message, static_cast<std::uint32_t>(n));
	EarlyVisPutU32(message, static_cast<std::uint32_t>(clusters));
	EarlyVisPutU32(message, static_cast<std::uint32_t>(vis.size()));
	EarlyVisPutU32(message, EarlyVisCrc32(leaves));
	EarlyVisPutU32(message, EarlyVisCrc32(payload));
	message += payload;
	return message;
}
